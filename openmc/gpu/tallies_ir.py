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
SCORE_HEATING_LOCAL = 6
SCORE_KAPPA_FISSION = 7
SCORE_CURRENT = 8

SCORE_NAME_TO_CODE = {
    "flux": SCORE_FLUX,
    "fission": SCORE_FISSION,
    "nu-fission": SCORE_NU_FISSION,
    "absorption": SCORE_ABSORPTION,
    "scatter": SCORE_SCATTER,
    "total": SCORE_TOTAL,
    "heating-local": SCORE_HEATING_LOCAL,
    "kappa-fission": SCORE_KAPPA_FISSION,
    "current": SCORE_CURRENT,
}

# Filter type codes
FILT_NONE = 0
FILT_MESH = 1
FILT_ENERGY = 2
FILT_CELL = 3
FILT_MATERIAL = 4
FILT_UNIVERSE = 5
FILT_SURFACE = 6

# Mesh type codes
MESH_NONE = 0
MESH_REGULAR = 1
MESH_CYLINDRICAL = 2

# Estimator codes
EST_TRACKLENGTH = 0
EST_COLLISION = 1
EST_SURFACE = 2

# EnergyFunctionFilter interpolation codes (matches OpenMC Interpolation enum)
EFUNC_INTERP_TO_CODE = {
    "histogram": 1,
    "linear-linear": 2,
    "linear-log": 3,
    "log-linear": 4,
    "log-log": 5,
}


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

    # Per-filter compiled attributes
    mesh_idx: int = -1  # index into CompiledTallies.meshes or cyl_meshes
    mesh_stride: int = 0
    mesh_type: int = MESH_NONE
    energy_lut_idx: int = -1  # MG: index into CompiledTallies.energy_lut
    ce_energy_idx: int = -1   # CE: index into CompiledTallies.ce_efilt_*
    energy_stride: int = 0
    efunc_idx: int = -1       # CE: index into CompiledTallies.efunc_*
    pfilt_bin: int = -1       # -1=no filter, >=0=neutron bin idx, -2=no neutron bin
    pfilt_stride: int = 0
    cell_lut_idx: int = -1
    cell_stride: int = 0
    mat_lut_idx: int = -1
    mat_stride: int = 0
    univ_lut_idx: int = -1
    univ_stride: int = 0
    surf_lut_idx: int = -1
    surf_stride: int = 0

    # Offset into the flat GPU batch buffer: shape [n_stripes, n_filter_bins * n_score_bins]
    buf_offset: int = 0
    n_stripes: int = 1
    is_internal: bool = False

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
class CompiledCylMesh:
    """Flat CylindricalMesh geometry for exact r-phi-z ray traversal on GPU."""

    mesh_id: int
    nr: int
    nphi: int
    nz: int
    ox: float
    oy: float
    oz: float
    r_grid: np.ndarray
    phi_grid: np.ndarray
    z_grid: np.ndarray


@dataclass
class CompiledTallies:
    """All compiled tallies and GPU buffers for a simulation."""

    specs: list[CompiledTallySpec]
    meshes: list[CompiledMesh]
    cyl_meshes: list[CompiledCylMesh]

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
    tally_mesh_type: torch.Tensor    # int32 [T] (0=none, 1=regular, 2=cylindrical)
    tally_energy_idx: torch.Tensor   # int32 [T] (-1 if no MG EnergyFilter)
    tally_ce_e_idx: torch.Tensor     # int32 [T] (-1 if no CE EnergyFilter)
    tally_energy_stride: torch.Tensor
    tally_efunc_idx: torch.Tensor    # int32 [T] (-1 if no EnergyFunctionFilter)
    tally_pfilt_bin: torch.Tensor    # int32 [T] (-1=none, >=0=neutron bin, -2=never match)
    tally_pfilt_stride: torch.Tensor
    tally_cell_idx: torch.Tensor     # int32 [T] (-1 if no CellFilter)
    tally_cell_stride: torch.Tensor
    tally_mat_idx: torch.Tensor      # int32 [T] (-1 if no MaterialFilter)
    tally_mat_stride: torch.Tensor
    tally_univ_idx: torch.Tensor     # int32 [T] (-1 if no UniverseFilter)
    tally_univ_stride: torch.Tensor
    tally_surf_idx: torch.Tensor     # int32 [T] (-1 if no SurfaceFilter)
    tally_surf_stride: torch.Tensor

    # RegularMesh parameter arrays [max(1, n_meshes)]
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

    # CylindricalMesh parameter arrays [max(1, n_cyl_meshes)]
    cyl_nr: torch.Tensor
    cyl_nphi: torch.Tensor
    cyl_nz: torch.Tensor
    cyl_ox: torch.Tensor
    cyl_oy: torch.Tensor
    cyl_oz: torch.Tensor
    cyl_r_start: torch.Tensor
    cyl_phi_start: torch.Tensor
    cyl_z_start: torch.Tensor
    cyl_r_grid: torch.Tensor
    cyl_phi_grid: torch.Tensor
    cyl_z_grid: torch.Tensor

    # CE EnergyFilter & EnergyFunctionFilter tables (float64)
    ce_efilt_start: torch.Tensor
    ce_efilt_count: torch.Tensor
    ce_efilt_edges: torch.Tensor
    efunc_start: torch.Tensor
    efunc_count: torch.Tensor
    efunc_interp: torch.Tensor
    efunc_e: torch.Tensor
    efunc_y: torch.Tensor

    # Lookup tables for Energy (MG) / Cell / Material / Universe filters
    energy_lut: torch.Tensor  # int32 [max(1, n_eluts), G] -> ebin or -1
    cell_lut: torch.Tensor    # int32 [max(1, n_cluts), n_cells] -> cbin or -1
    mat_lut: torch.Tensor     # int32 [max(1, n_mluts), n_mats] -> mbin or -1
    univ_lut: torch.Tensor    # int32 [max(1, n_uluts), n_univs] -> ubin or -1
    surf_lut: torch.Tensor    # int32 [max(1, n_sluts), n_surfs] -> sbin or -1

    # Fast-path flags for Triton constexpr specialization
    has_any_tally: bool = False
    has_mesh_tally: bool = False
    has_cyl_mesh_tally: bool = False
    has_collision_tally: bool = False
    has_surface_tally: bool = False
    has_efunc_filter: bool = False
    has_heating_local_tally: bool = False
    has_kappa_fission_tally: bool = False

    def reset_batch(self) -> None:
        if self.has_any_tally:
            self.batch_buf.zero_()

    def accumulate_batch(self, n_particles: int, *, include_internal_only: bool = False) -> None:
        """Accumulate completed active batch into sum / sum_sq (normalized per particle)."""
        if not self.has_any_tally:
            return
        inv_n = 1.0 / float(n_particles)
        for spec in self.specs:
            if include_internal_only and not spec.is_internal:
                continue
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
    if bins.ndim == 2:
        edges = np.concatenate([bins[:, 0], [bins[-1, 1]]])
    else:
        edges = bins
    n_ebins = len(edges) - 1
    G = mgxs_ir.n_groups
    lut = np.full(G, -1, dtype=np.int32)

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


def _extract_energy_edges(filt: openmc.EnergyFilter) -> np.ndarray:
    bins = np.asarray(filt.bins, dtype=np.float64)
    if bins.ndim == 2:
        return np.concatenate([bins[:, 0], [bins[-1, 1]]])
    return bins


def compile_tallies(
    model: openmc.Model,
    geom_ir: CompiledGeometry,
    mgxs_ir: CompiledMGXS | None,
    device: torch.device,
    float_dtype: torch.dtype,
    *,
    material_id_to_idx: dict[int, int] | None = None,
    extra_tallies: list[openmc.Tally] | None = None,
) -> CompiledTallies:
    """Compile model.tallies (and optional internal tallies) into GPU scoring tables and buffers."""
    is_ce = mgxs_ir is None
    if material_id_to_idx is None:
        material_id_to_idx = mgxs_ir.material_id_to_idx if mgxs_ir is not None else {}
    n_materials = max(1, len(material_id_to_idx))

    specs: list[CompiledTallySpec] = []
    meshes: list[CompiledMesh] = []
    mesh_id_to_idx: dict[int, int] = {}
    cyl_meshes: list[CompiledCylMesh] = []
    cyl_mesh_id_to_idx: dict[int, int] = {}

    energy_luts: list[np.ndarray] = []
    ce_efilt_start_list: list[int] = []
    ce_efilt_count_list: list[int] = []
    ce_efilt_edges_list: list[float] = []

    efunc_start_list: list[int] = []
    efunc_count_list: list[int] = []
    efunc_interp_list: list[int] = []
    efunc_e_list: list[float] = []
    efunc_y_list: list[float] = []

    cell_luts: list[np.ndarray] = []
    mat_luts: list[np.ndarray] = []
    univ_luts: list[np.ndarray] = []
    surf_luts: list[np.ndarray] = []

    score_codes_flat: list[int] = []
    buf_offset = 0

    all_tallies: list[tuple[openmc.Tally, bool]] = [(t, False) for t in model.tallies]
    if extra_tallies:
        all_tallies.extend((t, True) for t in extra_tallies)

    for tally, is_internal in all_tallies:
        if tally.nuclides and tally.nuclides != ["total"]:
            raise NotImplementedError(
                f"Tally {tally.id} nuclide-specific scoring ({tally.nuclides}) is not supported on GPU."
            )
        if tally.derivative is not None:
            raise NotImplementedError(f"Tally {tally.id} derivatives are not supported on GPU.")

        sc_codes = []
        for sc in tally.scores:
            if sc not in SCORE_NAME_TO_CODE:
                raise NotImplementedError(
                    f"Tally {tally.id} score '{sc}' is not yet supported on GPU."
                )
            sc_codes.append(SCORE_NAME_TO_CODE[sc])

        filters = list(tally.filters)
        has_surf_filter = any(isinstance(f, openmc.SurfaceFilter) for f in filters)
        is_surface_tally = has_surf_filter or (SCORE_CURRENT in sc_codes)

        if is_surface_tally:
            for sc_code in sc_codes:
                if sc_code not in (SCORE_CURRENT, SCORE_FLUX):
                    raise ValueError(
                        f"Tally {tally.id}: surface tallies only support 'current' and 'flux' scores."
                    )
            est = "analog"
            est_code = EST_SURFACE
        else:
            est = tally.estimator or "tracklength"
            if est == "tracklength":
                est_code = EST_TRACKLENGTH
            elif est == "collision":
                est_code = EST_COLLISION
            else:
                raise NotImplementedError(
                    f"Tally {tally.id} estimator '{est}' is not supported on GPU (use 'tracklength' or 'collision')."
                )
        # Compute filter strides (row-major, matching OpenMC Tally::set_strides)
        bin_counts = [int(f.num_bins) for f in filters]
        strides = [1] * len(filters)
        for i in range(len(filters) - 2, -1, -1):
            strides[i] = strides[i + 1] * bin_counts[i + 1]
        n_filter_bins = int(np.prod(bin_counts)) if bin_counts else 1
        n_score_bins = len(sc_codes)

        mesh_idx = -1
        mesh_stride = 0
        mesh_type = MESH_NONE
        energy_idx = -1
        ce_energy_idx = -1
        energy_stride = 0
        efunc_idx = -1
        pfilt_bin = -1
        pfilt_stride = 0
        cell_idx = -1
        cell_stride = 0
        mat_idx = -1
        mat_stride = 0
        univ_idx = -1
        univ_stride = 0
        surf_idx = -1
        surf_stride = 0

        for filt, stride in zip(filters, strides):
            if isinstance(filt, openmc.MeshFilter):
                if mesh_idx != -1:
                    raise NotImplementedError("Multiple MeshFilters on one tally are not supported on GPU.")
                if getattr(filt, "translation", None) is not None or getattr(filt, "rotation", None) is not None:
                    raise NotImplementedError("Translated/rotated MeshFilter is not supported on GPU.")
                m = filt.mesh
                if isinstance(m, openmc.RegularMesh):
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
                    mesh_type = MESH_REGULAR
                    mesh_stride = stride
                elif isinstance(m, openmc.CylindricalMesh):
                    if m.id not in cyl_mesh_id_to_idx:
                        r_grid = np.asarray(m.r_grid, dtype=np.float64)
                        phi_grid = np.asarray(m.phi_grid, dtype=np.float64)
                        z_grid = np.asarray(m.z_grid, dtype=np.float64)
                        orig = np.asarray(m.origin, dtype=np.float64)
                        cyl_mesh_id_to_idx[m.id] = len(cyl_meshes)
                        cyl_meshes.append(
                            CompiledCylMesh(
                                mesh_id=m.id,
                                nr=len(r_grid) - 1,
                                nphi=len(phi_grid) - 1,
                                nz=len(z_grid) - 1,
                                ox=float(orig[0]),
                                oy=float(orig[1]),
                                oz=float(orig[2]),
                                r_grid=r_grid,
                                phi_grid=phi_grid,
                                z_grid=z_grid,
                            )
                        )
                    mesh_idx = cyl_mesh_id_to_idx[m.id]
                    mesh_type = MESH_CYLINDRICAL
                    mesh_stride = stride
                else:
                    raise NotImplementedError(f"Mesh type {type(m).__name__} is not supported on GPU.")
            elif isinstance(filt, openmc.EnergyFilter):
                if energy_idx != -1 or ce_energy_idx != -1:
                    raise NotImplementedError("Multiple EnergyFilters on one tally are not supported on GPU.")
                if is_ce:
                    edges = _extract_energy_edges(filt)
                    ce_energy_idx = len(ce_efilt_start_list)
                    ce_efilt_start_list.append(len(ce_efilt_edges_list))
                    ce_efilt_count_list.append(len(edges))
                    ce_efilt_edges_list.extend(edges.tolist())
                else:
                    energy_idx = len(energy_luts)
                    energy_luts.append(_build_energy_lut(filt, mgxs_ir))
                energy_stride = stride
            elif isinstance(filt, openmc.EnergyFunctionFilter):
                if efunc_idx != -1:
                    raise NotImplementedError("Multiple EnergyFunctionFilters on one tally are not supported on GPU.")
                ef_e = np.asarray(filt.energy, dtype=np.float64)
                ef_y = np.asarray(filt.y, dtype=np.float64)
                interp_str = str(getattr(filt, "interpolation", "linear-linear"))
                interp_code = EFUNC_INTERP_TO_CODE.get(interp_str, 2)
                efunc_idx = len(efunc_start_list)
                efunc_start_list.append(len(efunc_e_list))
                efunc_count_list.append(len(ef_e))
                efunc_interp_list.append(interp_code)
                efunc_e_list.extend(ef_e.tolist())
                efunc_y_list.extend(ef_y.tolist())
            elif isinstance(filt, openmc.ParticleFilter):
                if pfilt_bin != -1:
                    raise NotImplementedError("Multiple ParticleFilters on one tally are not supported on GPU.")
                bins_p = [str(b).lower() for b in filt.bins]
                if "neutron" in bins_p:
                    pfilt_bin = bins_p.index("neutron")
                else:
                    pfilt_bin = -2
                pfilt_stride = stride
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
                lut = np.full(n_materials, -1, dtype=np.int32)
                for b, mid in enumerate(filt.bins):
                    mid_int = int(mid)
                    if mid_int in material_id_to_idx:
                        lut[material_id_to_idx[mid_int]] = b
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
            elif isinstance(filt, openmc.SurfaceFilter):
                if surf_idx != -1:
                    raise NotImplementedError("Multiple SurfaceFilters on one tally are not supported on GPU.")
                lut = np.full(max(1, geom_ir.n_surfaces), -1, dtype=np.int32)
                for b, sid in enumerate(filt.bins):
                    sid_int = int(sid)
                    if sid_int in geom_ir.surface_id_to_idx:
                        lut[geom_ir.surface_id_to_idx[sid_int]] = b
                surf_idx = len(surf_luts)
                surf_luts.append(lut)
                surf_stride = stride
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
            mesh_type=mesh_type,
            energy_lut_idx=energy_idx,
            ce_energy_idx=ce_energy_idx,
            energy_stride=energy_stride,
            efunc_idx=efunc_idx,
            pfilt_bin=pfilt_bin,
            pfilt_stride=pfilt_stride,
            cell_lut_idx=cell_idx,
            cell_stride=cell_stride,
            mat_lut_idx=mat_idx,
            mat_stride=mat_stride,
            univ_lut_idx=univ_idx,
            univ_stride=univ_stride,
            surf_lut_idx=surf_idx,
            surf_stride=surf_stride,
            buf_offset=buf_offset,
            n_stripes=n_stripes,
            is_internal=is_internal,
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
    t_mtype = np.full(t_alloc, MESH_NONE, dtype=np.int32)
    t_eidx = np.full(t_alloc, -1, dtype=np.int32)
    t_ceeidx = np.full(t_alloc, -1, dtype=np.int32)
    t_estr = np.zeros(t_alloc, dtype=np.int32)
    t_efidx = np.full(t_alloc, -1, dtype=np.int32)
    t_pfbin = np.full(t_alloc, -1, dtype=np.int32)
    t_pfstr = np.zeros(t_alloc, dtype=np.int32)
    t_cidx = np.full(t_alloc, -1, dtype=np.int32)
    t_cstr = np.zeros(t_alloc, dtype=np.int32)
    t_matidx = np.full(t_alloc, -1, dtype=np.int32)
    t_matstr = np.zeros(t_alloc, dtype=np.int32)
    t_uidx = np.full(t_alloc, -1, dtype=np.int32)
    t_ustr = np.zeros(t_alloc, dtype=np.int32)
    t_sidx = np.full(t_alloc, -1, dtype=np.int32)
    t_sstr = np.zeros(t_alloc, dtype=np.int32)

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
        t_mtype[i] = sp.mesh_type
        t_eidx[i] = sp.energy_lut_idx
        t_ceeidx[i] = sp.ce_energy_idx
        t_estr[i] = sp.energy_stride
        t_efidx[i] = sp.efunc_idx
        t_pfbin[i] = sp.pfilt_bin
        t_pfstr[i] = sp.pfilt_stride
        t_cidx[i] = sp.cell_lut_idx
        t_cstr[i] = sp.cell_stride
        t_matidx[i] = sp.mat_lut_idx
        t_matstr[i] = sp.mat_stride
        t_uidx[i] = sp.univ_lut_idx
        t_ustr[i] = sp.univ_stride
        t_sidx[i] = sp.surf_lut_idx
        t_sstr[i] = sp.surf_stride

    if not score_codes_flat:
        score_codes_flat = [0]

    # RegularMesh arrays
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

    # CylindricalMesh arrays
    cm_alloc = max(1, len(cyl_meshes))
    c_nr = np.ones(cm_alloc, dtype=np.int32)
    c_nphi = np.ones(cm_alloc, dtype=np.int32)
    c_nz = np.ones(cm_alloc, dtype=np.int32)
    c_ox = np.zeros(cm_alloc, dtype=np.float64)
    c_oy = np.zeros(cm_alloc, dtype=np.float64)
    c_oz = np.zeros(cm_alloc, dtype=np.float64)
    c_r_start = np.zeros(cm_alloc, dtype=np.int32)
    c_phi_start = np.zeros(cm_alloc, dtype=np.int32)
    c_z_start = np.zeros(cm_alloc, dtype=np.int32)
    c_r_list: list[float] = []
    c_phi_list: list[float] = []
    c_z_list: list[float] = []

    for i, cm in enumerate(cyl_meshes):
        c_nr[i], c_nphi[i], c_nz[i] = cm.nr, cm.nphi, cm.nz
        c_ox[i], c_oy[i], c_oz[i] = cm.ox, cm.oy, cm.oz
        c_r_start[i] = len(c_r_list)
        c_phi_start[i] = len(c_phi_list)
        c_z_start[i] = len(c_z_list)
        c_r_list.extend(cm.r_grid.tolist())
        c_phi_list.extend(cm.phi_grid.tolist())
        c_z_list.extend(cm.z_grid.tolist())
    if not c_r_list:
        c_r_list = [0.0, 1.0]
        c_phi_list = [0.0, 2.0 * np.pi]
        c_z_list = [-1.0, 1.0]

    def _ti(arr):
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.int32), dtype=torch.int32, device=device)

    def _tf(arr):
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float64), dtype=float_dtype, device=device)

    def _tf64(arr):
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float64), dtype=torch.float64, device=device)

    n_groups_dummy = mgxs_ir.n_groups if mgxs_ir is not None else 1
    elut_arr = np.stack(energy_luts, axis=0) if energy_luts else np.full((1, n_groups_dummy), -1, dtype=np.int32)
    clut_arr = np.stack(cell_luts, axis=0) if cell_luts else np.full((1, max(1, geom_ir.n_cells)), -1, dtype=np.int32)
    mlut_arr = np.stack(mat_luts, axis=0) if mat_luts else np.full((1, n_materials), -1, dtype=np.int32)
    ulut_arr = np.stack(univ_luts, axis=0) if univ_luts else np.full((1, max(1, geom_ir.n_universes)), -1, dtype=np.int32)
    slut_arr = np.stack(surf_luts, axis=0) if surf_luts else np.full((1, max(1, geom_ir.n_surfaces)), -1, dtype=np.int32)

    return CompiledTallies(
        specs=specs,
        meshes=meshes,
        cyl_meshes=cyl_meshes,
        batch_buf=torch.zeros(max(1, buf_offset), dtype=torch.float64, device=device),
        n_tallies=n_tallies,
        tally_est=_ti(t_est),
        tally_buf_offset=_ti(t_off),
        tally_n_vals=_ti(t_nvals),
        tally_stripes=_ti(t_stripes),
        tally_n_scores=_ti(t_nsc),
        tally_score_start=_ti(t_scs),
        tally_score_codes=_ti(score_codes_flat),
        tally_mesh_idx=_ti(t_midx),
        tally_mesh_stride=_ti(t_mstr),
        tally_mesh_type=_ti(t_mtype),
        tally_energy_idx=_ti(t_eidx),
        tally_ce_e_idx=_ti(t_ceeidx),
        tally_energy_stride=_ti(t_estr),
        tally_efunc_idx=_ti(t_efidx),
        tally_pfilt_bin=_ti(t_pfbin),
        tally_pfilt_stride=_ti(t_pfstr),
        tally_cell_idx=_ti(t_cidx),
        tally_cell_stride=_ti(t_cstr),
        tally_mat_idx=_ti(t_matidx),
        tally_mat_stride=_ti(t_matstr),
        tally_univ_idx=_ti(t_uidx),
        tally_univ_stride=_ti(t_ustr),
        tally_surf_idx=_ti(t_sidx),
        tally_surf_stride=_ti(t_sstr),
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
        cyl_nr=_ti(c_nr),
        cyl_nphi=_ti(c_nphi),
        cyl_nz=_ti(c_nz),
        cyl_ox=_tf64(c_ox),
        cyl_oy=_tf64(c_oy),
        cyl_oz=_tf64(c_oz),
        cyl_r_start=_ti(c_r_start),
        cyl_phi_start=_ti(c_phi_start),
        cyl_z_start=_ti(c_z_start),
        cyl_r_grid=_tf64(c_r_list),
        cyl_phi_grid=_tf64(c_phi_list),
        cyl_z_grid=_tf64(c_z_list),
        ce_efilt_start=_ti(ce_efilt_start_list if ce_efilt_start_list else [0]),
        ce_efilt_count=_ti(ce_efilt_count_list if ce_efilt_count_list else [2]),
        ce_efilt_edges=_tf64(ce_efilt_edges_list if ce_efilt_edges_list else [0.0, 2.0e7]),
        efunc_start=_ti(efunc_start_list if efunc_start_list else [0]),
        efunc_count=_ti(efunc_count_list if efunc_count_list else [2]),
        efunc_interp=_ti(efunc_interp_list if efunc_interp_list else [2]),
        efunc_e=_tf64(efunc_e_list if efunc_e_list else [0.0, 2.0e7]),
        efunc_y=_tf64(efunc_y_list if efunc_y_list else [1.0, 1.0]),
        energy_lut=_ti(elut_arr),
        cell_lut=_ti(clut_arr),
        mat_lut=_ti(mlut_arr),
        univ_lut=_ti(ulut_arr),
        surf_lut=_ti(slut_arr),
        has_any_tally=(n_tallies > 0),
        has_mesh_tally=(len(meshes) > 0),
        has_cyl_mesh_tally=(len(cyl_meshes) > 0),
        has_collision_tally=any(sp.estimator_code == EST_COLLISION for sp in specs),
        has_surface_tally=any(sp.estimator_code == EST_SURFACE for sp in specs),
        has_efunc_filter=(len(efunc_start_list) > 0),
        has_heating_local_tally=any(SCORE_HEATING_LOCAL in sp.score_codes for sp in specs),
        has_kappa_fission_tally=any(SCORE_KAPPA_FISSION in sp.score_codes for sp in specs),
    )
