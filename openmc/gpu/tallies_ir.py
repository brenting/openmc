"""Compile OpenMC Tallies and Filters into GPU scoring descriptors and buffers."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import torch

import openmc
from .geometry_ir import CompiledGeometry
from .mgxs_ir import CompiledMGXS

# Score codes
SCORE_FLUX = 0
SCORE_FISSION = 1
SCORE_NU_FISSION = 2
SCORE_ABSORPTION = 3
SCORE_SCATTER = 4
SCORE_TOTAL = 5

SCORE_NAME_TO_CODE = {
    "flux": SCORE_FLUX,
    "fission": SCORE_FISSION,
    "nu-fission": SCORE_NU_FISSION,
    "absorption": SCORE_ABSORPTION,
    "scatter": SCORE_SCATTER,
    "total": SCORE_TOTAL,
}

# Filter type codes
FILT_NONE = 0
FILT_MESH = 1
FILT_ENERGY = 2
FILT_CELL = 3
FILT_MATERIAL = 4
FILT_UNIVERSE = 5

# Estimator codes
EST_TRACKLENGTH = 0
EST_COLLISION = 1


@dataclass
class CompiledTallySpec:
    """Metadata and GPU accumulators for a single OpenMC Tally."""

    tally_id: int
    name: str
    estimator: str  # 'tracklength' or 'collision'
    estimator_code: int
    scores: list[str]
    score_codes: list[int]
    nuclides: list[str]
    filters: list[openmc.Filter]
    n_filter_bins: int
    n_score_bins: int

    # Per-filter compiled attributes (up to 2 filters supported per tally on GPU)
    mesh_idx: int = -1  # index into CompiledTallies.meshes
    mesh_stride: int = 0
    energy_lut_idx: int = -1  # index into CompiledTallies.energy_luts
    energy_stride: int = 0
    cell_lut_idx: int = -1
    cell_stride: int = 0
    mat_lut_idx: int = -1
    mat_stride: int = 0
    univ_lut_idx: int = -1
    univ_stride: int = 0

    # Offset into the flat GPU batch buffer: shape [n_stripes, n_filter_bins * n_score_bins]
    buf_offset: int = 0
    n_stripes: int = 1

    # Active-batch running sums on GPU (float64): shape [n_filter_bins, n_score_bins]
    sum_buf: torch.Tensor | None = None
    sum_sq_buf: torch.Tensor | None = None
    n_realizations: int = 0


@dataclass
class CompiledMesh:
    """Flat RegularMesh geometry for 3D DDA traversal on GPU."""

    mesh_id: int
    nx: int
    ny: int
    nz: int
    llx: float
    lly: float
    llz: float
    urx: float
    ury: float
    urz: float
    wx: float
    wy: float
    wz: float
    z_unbounded: bool


@dataclass
class CompiledTallies:
    """All compiled tallies and GPU buffers for a simulation."""

    specs: list[CompiledTallySpec]
    meshes: list[CompiledMesh]

    # Flat GPU batch scoring buffer (float64) zeroed at start of each active batch
    batch_buf: torch.Tensor

    # Flat GPU descriptor tables read inside Triton kernels
    n_tallies: int
    tally_est: torch.Tensor          # int32 [T]
    tally_buf_offset: torch.Tensor   # int32 [T]
    tally_n_vals: torch.Tensor       # int32 [T]
    tally_stripes: torch.Tensor      # int32 [T]
    tally_n_scores: torch.Tensor     # int32 [T]
    tally_score_start: torch.Tensor  # int32 [T]
    tally_score_codes: torch.Tensor  # int32 [total_scores]

    tally_mesh_idx: torch.Tensor     # int32 [T] (-1 if no MeshFilter)
    tally_mesh_stride: torch.Tensor  # int32 [T]
    tally_energy_idx: torch.Tensor   # int32 [T] (-1 if no EnergyFilter)
    tally_energy_stride: torch.Tensor
    tally_cell_idx: torch.Tensor     # int32 [T] (-1 if no CellFilter)
    tally_cell_stride: torch.Tensor
    tally_mat_idx: torch.Tensor      # int32 [T] (-1 if no MaterialFilter)
    tally_mat_stride: torch.Tensor
    tally_univ_idx: torch.Tensor     # int32 [T] (-1 if no UniverseFilter)
    tally_univ_stride: torch.Tensor

    # Mesh parameter arrays [max(1, n_meshes)]
    mesh_nx: torch.Tensor
    mesh_ny: torch.Tensor
    mesh_nz: torch.Tensor
    mesh_llx: torch.Tensor
    mesh_lly: torch.Tensor
    mesh_llz: torch.Tensor
    mesh_urx: torch.Tensor
    mesh_ury: torch.Tensor
    mesh_urz: torch.Tensor
    mesh_wx: torch.Tensor
    mesh_wy: torch.Tensor
    mesh_wz: torch.Tensor
    mesh_inv_wx: torch.Tensor
    mesh_inv_wy: torch.Tensor
    mesh_inv_wz: torch.Tensor
    mesh_z_unbounded: torch.Tensor

    # Lookup tables for Energy / Cell / Material / Universe filters
    energy_lut: torch.Tensor  # int32 [max(1, n_eluts), G] -> ebin or -1
    cell_lut: torch.Tensor    # int32 [max(1, n_cluts), n_cells] -> cbin or -1
    mat_lut: torch.Tensor     # int32 [max(1, n_mluts), n_mats] -> mbin or -1
    univ_lut: torch.Tensor    # int32 [max(1, n_uluts), n_univs] -> ubin or -1

    # Fast-path flags for Triton constexpr specialization
    has_any_tally: bool = False
    has_mesh_tally: bool = False
    has_collision_tally: bool = False

    def reset_batch(self) -> None:
        if self.has_any_tally:
            self.batch_buf.zero_()

    def accumulate_batch(self, n_particles: int) -> None:
        """Accumulate completed active batch into sum / sum_sq (normalized per particle)."""
        if not self.has_any_tally:
            return
        inv_n = 1.0 / float(n_particles)
        for spec in self.specs:
            n_vals = spec.n_filter_bins * spec.n_score_bins
            total_len = spec.n_stripes * n_vals
            raw = self.batch_buf[spec.buf_offset : spec.buf_offset + total_len]
            if spec.n_stripes > 1:
                batch_vals = raw.view(spec.n_stripes, spec.n_filter_bins, spec.n_score_bins).sum(dim=0) * inv_n
            else:
                batch_vals = raw.view(spec.n_filter_bins, spec.n_score_bins) * inv_n
            spec.sum_buf.add_(batch_vals)
            spec.sum_sq_buf.add_(batch_vals * batch_vals)
            spec.n_realizations += 1


def _build_energy_lut(filt: openmc.EnergyFilter, mgxs_ir: CompiledMGXS) -> np.ndarray:
    """Map each MG group index g (0=fast..G-1=thermal) to its EnergyFilter bin."""
    bins = np.asarray(filt.bins, dtype=np.float64)
    # OpenMC EnergyFilter.bins has shape (n_bins, 2)
    if bins.ndim == 2:
        edges = np.concatenate([bins[:, 0], [bins[-1, 1]]])
    else:
        edges = bins
    n_ebins = len(edges) - 1
    G = mgxs_ir.n_groups
    lut = np.full(G, -1, dtype=np.int32)

    # Exact match shortcut (matches OpenMC EnergyFilter::set_bins)
    if n_ebins == G and np.allclose(edges, mgxs_ir.group_edges_asc, rtol=1e-12, atol=0.0):
        for g in range(G):
            lut[g] = G - 1 - g
        return lut

    for g in range(G):
        E = float(mgxs_ir.energy_bin_avg[g])
        if edges[0] <= E <= edges[-1]:
            idx = int(np.searchsorted(edges, E, side="right")) - 1
            idx = min(max(idx, 0), n_ebins - 1)
            lut[g] = idx
    return lut


def compile_tallies(
    model: openmc.Model,
    geom_ir: CompiledGeometry,
    mgxs_ir: CompiledMGXS,
    device: torch.device,
    float_dtype: torch.dtype,
) -> CompiledTallies:
    """Compile model.tallies into GPU scoring tables and buffers."""
    specs: list[CompiledTallySpec] = []
    meshes: list[CompiledMesh] = []
    mesh_id_to_idx: dict[int, int] = {}

    energy_luts: list[np.ndarray] = []
    cell_luts: list[np.ndarray] = []
    mat_luts: list[np.ndarray] = []
    univ_luts: list[np.ndarray] = []

    score_codes_flat: list[int] = []
    buf_offset = 0

    for tally in model.tallies:
        if tally.nuclides and tally.nuclides != ["total"]:
            raise NotImplementedError(
                f"Tally {tally.id} nuclide-specific scoring ({tally.nuclides}) is not supported on GPU."
            )
        if tally.derivative is not None:
            raise NotImplementedError(f"Tally {tally.id} derivatives are not supported on GPU.")

        est = tally.estimator or "tracklength"
        if est == "tracklength":
            est_code = EST_TRACKLENGTH
        elif est == "collision":
            est_code = EST_COLLISION
        else:
            raise NotImplementedError(
                f"Tally {tally.id} estimator '{est}' is not supported on GPU (use 'tracklength' or 'collision')."
            )

        sc_codes = []
        for sc in tally.scores:
            if sc not in SCORE_NAME_TO_CODE:
                raise NotImplementedError(
                    f"Tally {tally.id} score '{sc}' is not yet supported on GPU."
                )
            sc_codes.append(SCORE_NAME_TO_CODE[sc])

        filters = list(tally.filters)
        # Compute filter strides (row-major, matching OpenMC Tally::set_strides)
        bin_counts = [int(f.num_bins) for f in filters]
        strides = [1] * len(filters)
        for i in range(len(filters) - 2, -1, -1):
            strides[i] = strides[i + 1] * bin_counts[i + 1]
        n_filter_bins = int(np.prod(bin_counts)) if bin_counts else 1
        n_score_bins = len(sc_codes)

        mesh_idx = -1
        mesh_stride = 0
        energy_idx = -1
        energy_stride = 0
        cell_idx = -1
        cell_stride = 0
        mat_idx = -1
        mat_stride = 0
        univ_idx = -1
        univ_stride = 0

        for filt, stride in zip(filters, strides):
            if isinstance(filt, openmc.MeshFilter):
                if mesh_idx != -1:
                    raise NotImplementedError("Multiple MeshFilters on one tally are not supported on GPU.")
                if getattr(filt, "translation", None) is not None or getattr(filt, "rotation", None) is not None:
                    raise NotImplementedError("Translated/rotated MeshFilter is not supported on GPU.")
                m = filt.mesh
                if not isinstance(m, openmc.RegularMesh):
                    raise NotImplementedError(f"Mesh type {type(m).__name__} is not supported on GPU.")
                if m.id not in mesh_id_to_idx:
                    dim = list(m.dimension)
                    ll = list(m.lower_left)
                    ur = list(m.upper_right)
                    if len(dim) == 2:
                        nx, ny, nz = int(dim[0]), int(dim[1]), 1
                        llx, lly, llz = float(ll[0]), float(ll[1]), -1.0e30
                        urx, ury, urz = float(ur[0]), float(ur[1]), 1.0e30
                        z_unbounded = True
                    else:
                        nx, ny, nz = int(dim[0]), int(dim[1]), int(dim[2])
                        llx, lly, llz = float(ll[0]), float(ll[1]), float(ll[2])
                        urx, ury, urz = float(ur[0]), float(ur[1]), float(ur[2])
                        z_unbounded = (nz == 1) and ((urz - llz) > 1.0e20)
                    wx = (urx - llx) / nx
                    wy = (ury - lly) / ny
                    wz = 1.0 if z_unbounded else (urz - llz) / nz
                    mesh_id_to_idx[m.id] = len(meshes)
                    meshes.append(
                        CompiledMesh(
                            mesh_id=m.id,
                            nx=nx, ny=ny, nz=nz,
                            llx=llx, lly=lly, llz=llz,
                            urx=urx, ury=ury, urz=urz,
                            wx=wx, wy=wy, wz=wz,
                            z_unbounded=z_unbounded,
                        )
                    )
                mesh_idx = mesh_id_to_idx[m.id]
                mesh_stride = stride
            elif isinstance(filt, openmc.EnergyFilter):
                if energy_idx != -1:
                    raise NotImplementedError("Multiple EnergyFilters on one tally are not supported on GPU.")
                energy_idx = len(energy_luts)
                energy_luts.append(_build_energy_lut(filt, mgxs_ir))
                energy_stride = stride
            elif isinstance(filt, openmc.CellFilter):
                if cell_idx != -1:
                    raise NotImplementedError("Multiple CellFilters on one tally are not supported on GPU.")
                lut = np.full(geom_ir.n_cells, -1, dtype=np.int32)
                for b, cid in enumerate(filt.bins):
                    cid_int = int(cid)
                    if cid_int in geom_ir.cell_id_to_idx:
                        lut[geom_ir.cell_id_to_idx[cid_int]] = b
                cell_idx = len(cell_luts)
                cell_luts.append(lut)
                cell_stride = stride
            elif isinstance(filt, openmc.MaterialFilter):
                if mat_idx != -1:
                    raise NotImplementedError("Multiple MaterialFilters on one tally are not supported on GPU.")
                lut = np.full(mgxs_ir.n_materials, -1, dtype=np.int32)
                for b, mid in enumerate(filt.bins):
                    mid_int = int(mid)
                    if mid_int in mgxs_ir.material_id_to_idx:
                        lut[mgxs_ir.material_id_to_idx[mid_int]] = b
                mat_idx = len(mat_luts)
                mat_luts.append(lut)
                mat_stride = stride
            elif isinstance(filt, openmc.UniverseFilter):
                if univ_idx != -1:
                    raise NotImplementedError("Multiple UniverseFilters on one tally are not supported on GPU.")
                lut = np.full(geom_ir.n_universes, -1, dtype=np.int32)
                for b, uid in enumerate(filt.bins):
                    uid_int = int(uid)
                    if uid_int in geom_ir.universe_id_to_idx:
                        lut[geom_ir.universe_id_to_idx[uid_int]] = b
                univ_idx = len(univ_luts)
                univ_luts.append(lut)
                univ_stride = stride
            else:
                raise NotImplementedError(
                    f"Filter type {type(filt).__name__} on tally {tally.id} is not supported on GPU."
                )

        n_vals_this = n_filter_bins * n_score_bins
        props = torch.cuda.get_device_properties(device)
        target_stripes = 1 << max(6, (2 * props.multi_processor_count - 1).bit_length())
        target_stripes = min(512, target_stripes)
        n_stripes = target_stripes if n_vals_this <= 512 else 1

        spec = CompiledTallySpec(
            tally_id=int(tally.id),
            name=str(tally.name or ""),
            estimator=est,
            estimator_code=est_code,
            scores=list(tally.scores),
            score_codes=sc_codes,
            nuclides=list(tally.nuclides) if tally.nuclides else ["total"],
            filters=filters,
            n_filter_bins=n_filter_bins,
            n_score_bins=n_score_bins,
            mesh_idx=mesh_idx,
            mesh_stride=mesh_stride,
            energy_lut_idx=energy_idx,
            energy_stride=energy_stride,
            cell_lut_idx=cell_idx,
            cell_stride=cell_stride,
            mat_lut_idx=mat_idx,
            mat_stride=mat_stride,
            univ_lut_idx=univ_idx,
            univ_stride=univ_stride,
            buf_offset=buf_offset,
            n_stripes=n_stripes,
            sum_buf=torch.zeros((n_filter_bins, n_score_bins), dtype=torch.float64, device=device),
            sum_sq_buf=torch.zeros((n_filter_bins, n_score_bins), dtype=torch.float64, device=device),
        )
        specs.append(spec)
        score_codes_flat.extend(sc_codes)
        buf_offset += n_stripes * n_vals_this

    n_tallies = len(specs)
    t_alloc = max(1, n_tallies)
    t_est = np.zeros(t_alloc, dtype=np.int32)
    t_off = np.zeros(t_alloc, dtype=np.int32)
    t_nvals = np.zeros(t_alloc, dtype=np.int32)
    t_stripes = np.ones(t_alloc, dtype=np.int32)
    t_nsc = np.zeros(t_alloc, dtype=np.int32)
    t_scs = np.zeros(t_alloc, dtype=np.int32)
    t_midx = np.full(t_alloc, -1, dtype=np.int32)
    t_mstr = np.zeros(t_alloc, dtype=np.int32)
    t_eidx = np.full(t_alloc, -1, dtype=np.int32)
    t_estr = np.zeros(t_alloc, dtype=np.int32)
    t_cidx = np.full(t_alloc, -1, dtype=np.int32)
    t_cstr = np.zeros(t_alloc, dtype=np.int32)
    t_matidx = np.full(t_alloc, -1, dtype=np.int32)
    t_matstr = np.zeros(t_alloc, dtype=np.int32)
    t_uidx = np.full(t_alloc, -1, dtype=np.int32)
    t_ustr = np.zeros(t_alloc, dtype=np.int32)

    sc_pos = 0
    for i, sp in enumerate(specs):
        t_est[i] = sp.estimator_code
        t_off[i] = sp.buf_offset
        t_nvals[i] = sp.n_filter_bins * sp.n_score_bins
        t_stripes[i] = sp.n_stripes
        t_nsc[i] = sp.n_score_bins
        t_scs[i] = sc_pos
        sc_pos += sp.n_score_bins
        t_midx[i] = sp.mesh_idx
        t_mstr[i] = sp.mesh_stride
        t_eidx[i] = sp.energy_lut_idx
        t_estr[i] = sp.energy_stride
        t_cidx[i] = sp.cell_lut_idx
        t_cstr[i] = sp.cell_stride
        t_matidx[i] = sp.mat_lut_idx
        t_matstr[i] = sp.mat_stride
        t_uidx[i] = sp.univ_lut_idx
        t_ustr[i] = sp.univ_stride

    if not score_codes_flat:
        score_codes_flat = [0]

    # Mesh arrays
    m_alloc = max(1, len(meshes))
    m_nx = np.ones(m_alloc, dtype=np.int32)
    m_ny = np.ones(m_alloc, dtype=np.int32)
    m_nz = np.ones(m_alloc, dtype=np.int32)
    m_llx = np.zeros(m_alloc, dtype=np.float64)
    m_lly = np.zeros(m_alloc, dtype=np.float64)
    m_llz = np.zeros(m_alloc, dtype=np.float64)
    m_urx = np.ones(m_alloc, dtype=np.float64)
    m_ury = np.ones(m_alloc, dtype=np.float64)
    m_urz = np.ones(m_alloc, dtype=np.float64)
    m_wx = np.ones(m_alloc, dtype=np.float64)
    m_wy = np.ones(m_alloc, dtype=np.float64)
    m_wz = np.ones(m_alloc, dtype=np.float64)
    m_iwx = np.ones(m_alloc, dtype=np.float64)
    m_iwy = np.ones(m_alloc, dtype=np.float64)
    m_iwz = np.ones(m_alloc, dtype=np.float64)
    m_zunb = np.zeros(m_alloc, dtype=np.int32)

    for i, cm in enumerate(meshes):
        m_nx[i], m_ny[i], m_nz[i] = cm.nx, cm.ny, cm.nz
        m_llx[i], m_lly[i], m_llz[i] = cm.llx, cm.lly, cm.llz
        m_urx[i], m_ury[i], m_urz[i] = cm.urx, cm.ury, cm.urz
        m_wx[i], m_wy[i], m_wz[i] = cm.wx, cm.wy, cm.wz
        m_iwx[i], m_iwy[i], m_iwz[i] = 1.0 / cm.wx, 1.0 / cm.wy, 1.0 / cm.wz
        m_zunb[i] = 1 if cm.z_unbounded else 0

    def _ti(arr):
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.int32, device=device)

    def _tf(arr):
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=float_dtype, device=device)

    elut_arr = np.stack(energy_luts, axis=0) if energy_luts else np.full((1, mgxs_ir.n_groups), -1, dtype=np.int32)
    clut_arr = np.stack(cell_luts, axis=0) if cell_luts else np.full((1, max(1, geom_ir.n_cells)), -1, dtype=np.int32)
    mlut_arr = np.stack(mat_luts, axis=0) if mat_luts else np.full((1, max(1, mgxs_ir.n_materials)), -1, dtype=np.int32)
    ulut_arr = np.stack(univ_luts, axis=0) if univ_luts else np.full((1, max(1, geom_ir.n_universes)), -1, dtype=np.int32)

    return CompiledTallies(
        specs=specs,
        meshes=meshes,
        batch_buf=torch.zeros(max(1, buf_offset), dtype=torch.float64, device=device),
        n_tallies=n_tallies,
        tally_est=_ti(t_est),
        tally_buf_offset=_ti(t_off),
        tally_n_vals=_ti(t_nvals),
        tally_stripes=_ti(t_stripes),
        tally_n_scores=_ti(t_nsc),
        tally_score_start=_ti(t_scs),
        tally_score_codes=_ti(np.array(score_codes_flat, dtype=np.int32)),
        tally_mesh_idx=_ti(t_midx),
        tally_mesh_stride=_ti(t_mstr),
        tally_energy_idx=_ti(t_eidx),
        tally_energy_stride=_ti(t_estr),
        tally_cell_idx=_ti(t_cidx),
        tally_cell_stride=_ti(t_cstr),
        tally_mat_idx=_ti(t_matidx),
        tally_mat_stride=_ti(t_matstr),
        tally_univ_idx=_ti(t_uidx),
        tally_univ_stride=_ti(t_ustr),
        mesh_nx=_ti(m_nx),
        mesh_ny=_ti(m_ny),
        mesh_nz=_ti(m_nz),
        mesh_llx=_tf(m_llx),
        mesh_lly=_tf(m_lly),
        mesh_llz=_tf(m_llz),
        mesh_urx=_tf(m_urx),
        mesh_ury=_tf(m_ury),
        mesh_urz=_tf(m_urz),
        mesh_wx=_tf(m_wx),
        mesh_wy=_tf(m_wy),
        mesh_wz=_tf(m_wz),
        mesh_inv_wx=_tf(m_iwx),
        mesh_inv_wy=_tf(m_iwy),
        mesh_inv_wz=_tf(m_iwz),
        mesh_z_unbounded=_ti(m_zunb),
        energy_lut=_ti(elut_arr),
        cell_lut=_ti(clut_arr),
        mat_lut=_ti(mlut_arr),
        univ_lut=_ti(ulut_arr),
        has_any_tally=(n_tallies > 0),
        has_mesh_tally=(len(meshes) > 0),
        has_collision_tally=any(sp.estimator_code == EST_COLLISION for sp in specs),
    )
