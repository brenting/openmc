"""Weight windows compilation, on-the-fly MAGIC generator, and HDF5 export for GPU transport."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

import openmc
from .tallies_ir import CompiledTallies, MESH_CYLINDRICAL, MESH_NONE, MESH_REGULAR


@dataclass
class WWGeneratorSpec:
    """Tracks one WeightWindowGenerator and its internal flux tally."""

    ww_id: int
    ww_index: int  # index in CompiledWeightWindows
    mesh: openmc.MeshBase
    energy_bounds: np.ndarray
    particle_type: str
    method: str  # 'magic' or 'fw_cadis'
    max_realizations: int
    update_interval: int
    on_the_fly: bool
    ratio: float
    threshold: float
    value: str  # 'mean' or 'rel_err'
    internal_tally: openmc.Tally
    tally_spec_idx: int = -1
    mesh_volumes: np.ndarray | None = None
    active: bool = False  # becomes True once bounds are populated (and on_the_fly=True)


@dataclass
class CompiledWeightWindows:
    """GPU-resident weight window bounds and mesh geometry for variance reduction."""

    has_ww: bool
    is_active: bool  # True when bounds should be enforced during transport

    # Active weight window (currently supports the primary neutron WW object)
    ww_id: int
    mesh: openmc.MeshBase | None
    mesh_type: int
    mesh_idx: int  # index into CompiledTallies.meshes or cyl_meshes (or standalone below)
    n_mesh: int
    n_ebins: int

    # Standalone mesh geometry tensors on GPU (so WW works even if no user tally uses same mesh)
    # RegularMesh fields
    reg_nx: int
    reg_ny: int
    reg_nz: int
    reg_llx: float
    reg_lly: float
    reg_llz: float
    reg_inv_wx: float
    reg_inv_wy: float
    reg_inv_wz: float
    reg_z_unbounded: bool

    # CylindricalMesh fields
    cyl_nr: int
    cyl_nphi: int
    cyl_nz: int
    cyl_ox: float
    cyl_oy: float
    cyl_oz: float
    cyl_r_grid: torch.Tensor    # float64 [nr + 1]
    cyl_phi_grid: torch.Tensor  # float64 [nphi + 1]
    cyl_z_grid: torch.Tensor    # float64 [nz + 1]

    # Energy bounds & WW bounds on GPU (float64)
    e_bounds: torch.Tensor      # float64 [n_ebins + 1]
    lower_bounds: torch.Tensor  # float64 [n_ebins * n_mesh] (row-major [e, m])
    upper_bounds: torch.Tensor  # float64 [n_ebins * n_mesh]

    # Parameters
    survival_ratio: float
    max_lower_bound_ratio: float
    max_split: int
    weight_cutoff: float

    # Optional on-the-fly generators
    generators: list[WWGeneratorSpec]

    def update_after_batch(self, tallies_ir: CompiledTallies) -> bool:
        """Update MAGIC/FW-CADIS weight windows from internal tallies after a batch.

        Matches OpenMC WeightWindows::update_weights() in src/weight_windows.cpp verbatim.
        Returns True if any weight window bounds were updated.
        """
        updated = False
        for gen in self.generators:
            spec = tallies_ir.specs[gen.tally_spec_idx]
            n = spec.n_realizations
            if n <= 0 or n > gen.max_realizations:
                continue
            if (n % gen.update_interval) != 0:
                continue

            # Extract sum & sum_sq: filter order is [MeshFilter, EnergyFilter, ParticleFilter]
            # so shape is (n_mesh * n_ebins, 1) -> reshape (n_mesh, n_ebins) -> transpose (n_ebins, n_mesh)
            n_e = len(gen.energy_bounds) - 1
            n_m = self.n_mesh
            s_np = spec.sum_buf.detach().cpu().numpy().reshape(n_m, n_e).T.astype(np.float64)
            sq_np = spec.sum_sq_buf.detach().cpu().numpy().reshape(n_m, n_e).T.astype(np.float64)

            new_bounds = s_np / float(n)
            rel_err = np.full_like(new_bounds, np.inf)
            pos = s_np > 0.0
            if n == 1:
                # Matches C++ IEEE 754: (sum_sq/1 - mean^2) / 0 = NaN, and NaN > threshold is False
                rel_err[pos] = np.nan
            else:
                var = (sq_np[pos] / float(n) - new_bounds[pos] ** 2) / float(n - 1)
                var = np.maximum(var, 0.0)
                rel_err[pos] = np.sqrt(var) / new_bounds[pos]

            if gen.value == "rel_err":
                with np.errstate(divide="ignore", invalid="ignore"):
                    new_bounds = np.where(rel_err > 0.0, 1.0 / rel_err, 0.0)

            vols = gen.mesh_volumes
            new_bounds = new_bounds / vols[np.newaxis, :]

            if gen.method == "magic":
                for e in range(n_e):
                    gmax = float(np.nanmax(new_bounds[e])) if n_m > 0 else 0.0
                    if gmax > 0.0:
                        new_bounds[e] *= 1.0 / (2.0 * gmax)
            else:
                # FW-CADIS: inverse flux normalized globally
                new_bounds = np.where(new_bounds != 0.0, 1.0 / np.where(new_bounds != 0.0, new_bounds, 1.0), 0.0)
                gmax = float(np.nanmax(new_bounds)) if new_bounds.size > 0 else 0.0
                if gmax > 0.0:
                    new_bounds *= 1.0 / (2.0 * gmax)

            # Final masking (matches src/weight_windows.cpp:665-677)
            ignore = (s_np <= 0.0) | (rel_err > gen.threshold)
            new_bounds = np.where(ignore, -1.0, new_bounds)
            upper_bounds = gen.ratio * new_bounds

            # Copy updated bounds to GPU
            self.lower_bounds.copy_(
                torch.as_tensor(np.ascontiguousarray(new_bounds.ravel()), dtype=torch.float64, device=self.lower_bounds.device)
            )
            self.upper_bounds.copy_(
                torch.as_tensor(np.ascontiguousarray(upper_bounds.ravel()), dtype=torch.float64, device=self.upper_bounds.device)
            )
            if gen.on_the_fly:
                gen.active = True
                self.is_active = True
            updated = True
        return updated

    def write_hdf5(self, filepath: str | Path) -> Path:
        """Write OpenMC v1.0 weight_windows.h5 readable by openmc.hdf5_to_wws()."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        if not self.has_ww or self.mesh is None:
            return filepath

        n_e = self.n_ebins
        n_m = self.n_mesh
        lb = self.lower_bounds.detach().cpu().numpy().reshape(n_e, n_m).astype(np.float64)
        ub = self.upper_bounds.detach().cpu().numpy().reshape(n_e, n_m).astype(np.float64)
        eb = self.e_bounds.detach().cpu().numpy().astype(np.float64)

        def _wstr(grp: h5py.Group, name: str, val: str) -> None:
            b = val.encode("ascii")
            grp.create_dataset(name, data=np.bytes_(b), dtype=np.dtype(f"|S{max(1, len(b))}"))

        with h5py.File(filepath, "w") as f:
            f.attrs["filetype"] = np.bytes_(b"weight_windows")
            f.attrs["version"] = np.array([1, 0], dtype=np.int32)

            # Meshes group
            mg = f.create_group("meshes")
            mg.attrs["n_meshes"] = np.uint64(1)
            mg.attrs["ids"] = np.array([self.mesh.id], dtype=np.int32)

            m_sub = mg.create_group(f"mesh {self.mesh.id}")
            m_sub.attrs["id"] = np.int32(self.mesh.id)
            if getattr(self.mesh, "name", None):
                _wstr(m_sub, "name", str(self.mesh.name))
            if isinstance(self.mesh, openmc.CylindricalMesh):
                _wstr(m_sub, "type", "cylindrical")
                m_sub.create_dataset("origin", data=np.asarray(self.mesh.origin, dtype=np.float64))
                m_sub.create_dataset("r_grid", data=np.asarray(self.mesh.r_grid, dtype=np.float64))
                m_sub.create_dataset("phi_grid", data=np.asarray(self.mesh.phi_grid, dtype=np.float64))
                m_sub.create_dataset("z_grid", data=np.asarray(self.mesh.z_grid, dtype=np.float64))
            elif isinstance(self.mesh, openmc.RegularMesh):
                _wstr(m_sub, "type", "regular")
                dim = np.asarray(self.mesh.dimension, dtype=np.int32)
                ll = np.asarray(self.mesh.lower_left, dtype=np.float64)
                ur = np.asarray(self.mesh.upper_right, dtype=np.float64)
                m_sub.create_dataset("dimension", data=dim)
                m_sub.create_dataset("lower_left", data=ll)
                m_sub.create_dataset("upper_right", data=ur)
                m_sub.create_dataset("width", data=(ur - ll) / dim.astype(np.float64))

            # Weight windows group
            wwg = f.create_group("weight_windows")
            wwg.attrs["n_weight_windows"] = np.uint64(1)
            wwg.attrs["ids"] = np.array([self.ww_id], dtype=np.int32)

            w_sub = wwg.create_group(f"weight_windows_{self.ww_id}")
            w_sub.create_dataset("mesh", data=np.int32(self.mesh.id))
            _wstr(w_sub, "particle_type", "neutron")
            w_sub.create_dataset("energy_bounds", data=eb)
            w_sub.create_dataset("lower_ww_bounds", data=lb)
            w_sub.create_dataset("upper_ww_bounds", data=ub)
            w_sub.create_dataset("survival_ratio", data=np.float64(self.survival_ratio))
            if self.max_lower_bound_ratio >= 1.0:
                w_sub.create_dataset("max_lower_bound_ratio", data=np.float64(self.max_lower_bound_ratio))
            w_sub.create_dataset("max_split", data=np.int32(self.max_split))
            w_sub.create_dataset("weight_cutoff", data=np.float64(self.weight_cutoff))

        return filepath


def compute_mesh_volumes(mesh: openmc.MeshBase) -> np.ndarray:
    """Compute flat voxel volumes in OpenMC linear mesh order."""
    if isinstance(mesh, openmc.CylindricalMesh):
        r = np.asarray(mesh.r_grid, dtype=np.float64)
        phi = np.asarray(mesh.phi_grid, dtype=np.float64)
        z = np.asarray(mesh.z_grid, dtype=np.float64)
        dr2 = 0.5 * (r[1:] ** 2 - r[:-1] ** 2)   # (nr,)
        dphi = phi[1:] - phi[:-1]                # (nphi,)
        dz = z[1:] - z[:-1]                      # (nz,)
        # Linear bin order: mbin = (iz * n_phi + iphi) * n_r + ir
        vols = dz[:, None, None] * dphi[None, :, None] * dr2[None, None, :]
        return vols.ravel()
    elif isinstance(mesh, openmc.RegularMesh):
        dim = list(mesh.dimension)
        ll = list(mesh.lower_left)
        ur = list(mesh.upper_right)
        if len(dim) == 2:
            nx, ny, nz = int(dim[0]), int(dim[1]), 1
            vol = ((ur[0] - ll[0]) / nx) * ((ur[1] - ll[1]) / ny)
        else:
            nx, ny, nz = int(dim[0]), int(dim[1]), int(dim[2])
            vol = ((ur[0] - ll[0]) / nx) * ((ur[1] - ll[1]) / ny) * ((ur[2] - ll[2]) / nz)
        return np.full(nx * ny * nz, float(vol), dtype=np.float64)
    raise NotImplementedError(f"Unsupported mesh type for weight windows: {type(mesh).__name__}")


def prepare_ww_generators(model: openmc.Model) -> tuple[list[WWGeneratorSpec], list[openmc.Tally]]:
    """Build internal flux tallies for any WeightWindowGenerators in model.settings."""
    wwgs = getattr(model.settings, "weight_window_generators", None) or []
    if not isinstance(wwgs, (list, tuple)):
        wwgs = [wwgs]
    specs: list[WWGeneratorSpec] = []
    extra_tallies: list[openmc.Tally] = []

    next_tid = max([int(t.id) for t in model.tallies], default=0) + 1000
    for idx, wwg in enumerate(wwgs):
        ptype = str(getattr(wwg, "particle_type", "neutron")).lower()
        if ptype != "neutron":
            raise NotImplementedError(f"WeightWindowGenerator particle_type='{ptype}' not supported on GPU.")
        eb = getattr(wwg, "energy_bounds", None)
        if eb is None or len(eb) < 2:
            eb_arr = np.array([0.0, 1.0e100], dtype=np.float64)
        else:
            eb_arr = np.asarray(eb, dtype=np.float64)

        mesh = wwg.mesh
        vols = compute_mesh_volumes(mesh)
        params = dict(getattr(wwg, "update_parameters", None) or {})
        ratio = float(params.get("ratio", 5.0))
        threshold = float(params.get("threshold", 1.0))
        value = str(params.get("value", "mean"))

        # Internal tally: [MeshFilter, EnergyFilter, ParticleFilter]
        t = openmc.Tally(tally_id=next_tid + idx, name=f"__wwg_internal_{idx}")
        t.filters = [
            openmc.MeshFilter(mesh),
            openmc.EnergyFilter(eb_arr),
            openmc.ParticleFilter(["neutron"]),
        ]
        t.scores = ["flux"]
        t.estimator = "tracklength"
        extra_tallies.append(t)

        specs.append(
            WWGeneratorSpec(
                ww_id=idx + 1,
                ww_index=idx,
                mesh=mesh,
                energy_bounds=eb_arr,
                particle_type=ptype,
                method=str(getattr(wwg, "method", "magic")).lower(),
                max_realizations=int(getattr(wwg, "max_realizations", 1)),
                update_interval=int(getattr(wwg, "update_interval", 1)),
                on_the_fly=bool(getattr(wwg, "on_the_fly", True)),
                ratio=ratio,
                threshold=threshold,
                value=value,
                internal_tally=t,
                mesh_volumes=vols,
                active=False,
            )
        )
    return specs, extra_tallies


def compile_weight_windows(
    model: openmc.Model,
    gen_specs: list[WWGeneratorSpec],
    tallies_ir: CompiledTallies,
    device: torch.device,
) -> CompiledWeightWindows:
    """Compile static WeightWindows or WeightWindowGenerators into GPU tensors."""
    # Link each generator to its compiled internal tally spec
    tid_to_idx = {sp.tally_id: i for i, sp in enumerate(tallies_ir.specs)}
    for g in gen_specs:
        g.tally_spec_idx = tid_to_idx[int(g.internal_tally.id)]

    static_wws = getattr(model.settings, "weight_windows", None) or []
    if not isinstance(static_wws, (list, tuple)):
        static_wws = [static_wws]

    def _tf64(arr) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float64), dtype=torch.float64, device=device)

    # Pick primary WW source: static WW if present, else first WWG
    mesh: openmc.MeshBase | None = None
    ww_id = 1
    eb_arr = np.array([0.0, 2.0e7], dtype=np.float64)
    lower_np = np.array([-1.0], dtype=np.float64)
    upper_np = np.array([-5.0], dtype=np.float64)
    survival_ratio = 3.0
    max_lb_ratio = -1.0
    max_split = 10
    weight_cutoff = 1.0e-38
    has_ww = False
    is_active = False

    if static_wws:
        ww = static_wws[0]
        mesh = ww.mesh
        ww_id = int(getattr(ww, "id", 1))
        eb = getattr(ww, "energy_bounds", None)
        eb_arr = np.asarray(eb, dtype=np.float64) if eb is not None else np.array([0.0, 1.0e100], dtype=np.float64)
        n_e = len(eb_arr) - 1
        n_m = int(np.prod(mesh.dimension))
        # OpenMC WeightWindows.lower_ww_bounds may have shape (nr, nphi, nz, n_e) or (n_m, n_e) or (n_e, n_m)
        lb_raw = np.asarray(ww.lower_ww_bounds, dtype=np.float64)
        ub_raw = np.asarray(ww.upper_ww_bounds, dtype=np.float64)
        if lb_raw.shape == (n_e, n_m):
            lower_np = lb_raw.ravel()
            upper_np = ub_raw.ravel()
        else:
            # OpenMC Python stores (nx, ny, nz, n_e) in Fortran/mesh order -> transpose to (n_e, n_m)
            lower_np = lb_raw.reshape(n_m, n_e, order="F").T.ravel()
            upper_np = ub_raw.reshape(n_m, n_e, order="F").T.ravel()
        survival_ratio = float(getattr(ww, "survival_ratio", 3.0))
        mlbr = getattr(ww, "max_lower_bound_ratio", None)
        max_lb_ratio = float(mlbr) if mlbr is not None else -1.0
        max_split = int(getattr(ww, "max_split", 10))
        weight_cutoff = float(getattr(ww, "weight_cutoff", 1.0e-38))
        has_ww = True
        is_active = bool(getattr(model.settings, "weight_windows_on", True))
    elif gen_specs:
        g0 = gen_specs[0]
        mesh = g0.mesh
        ww_id = g0.ww_id
        eb_arr = g0.energy_bounds
        n_e = len(eb_arr) - 1
        n_m = len(g0.mesh_volumes)
        lower_np = np.full(n_e * n_m, -1.0, dtype=np.float64)
        upper_np = np.full(n_e * n_m, -g0.ratio, dtype=np.float64)
        has_ww = True
        is_active = False  # activates after first batch update

    # Encode mesh geometry
    mesh_type = MESH_NONE
    reg_nx = reg_ny = reg_nz = 1
    reg_llx = reg_lly = reg_llz = 0.0
    reg_iwx = reg_iwy = reg_iwz = 1.0
    reg_zunb = False
    cyl_nr = cyl_nphi = cyl_nz = 1
    cyl_ox = cyl_oy = cyl_oz = 0.0
    cyl_r = np.array([0.0, 1.0], dtype=np.float64)
    cyl_phi = np.array([0.0, 2.0 * np.pi], dtype=np.float64)
    cyl_z = np.array([-1.0, 1.0], dtype=np.float64)
    n_mesh = 1

    if isinstance(mesh, openmc.RegularMesh):
        mesh_type = MESH_REGULAR
        dim = list(mesh.dimension)
        ll = list(mesh.lower_left)
        ur = list(mesh.upper_right)
        if len(dim) == 2:
            reg_nx, reg_ny, reg_nz = int(dim[0]), int(dim[1]), 1
            reg_llx, reg_lly, reg_llz = float(ll[0]), float(ll[1]), -1.0e30
            reg_iwx = reg_nx / (float(ur[0]) - reg_llx)
            reg_iwy = reg_ny / (float(ur[1]) - reg_lly)
            reg_iwz = 1.0
            reg_zunb = True
        else:
            reg_nx, reg_ny, reg_nz = int(dim[0]), int(dim[1]), int(dim[2])
            reg_llx, reg_lly, reg_llz = float(ll[0]), float(ll[1]), float(ll[2])
            reg_iwx = reg_nx / (float(ur[0]) - reg_llx)
            reg_iwy = reg_ny / (float(ur[1]) - reg_lly)
            reg_zunb = (reg_nz == 1) and ((float(ur[2]) - reg_llz) > 1.0e20)
            reg_iwz = 1.0 if reg_zunb else reg_nz / (float(ur[2]) - reg_llz)
        n_mesh = reg_nx * reg_ny * reg_nz
    elif isinstance(mesh, openmc.CylindricalMesh):
        mesh_type = MESH_CYLINDRICAL
        cyl_r = np.asarray(mesh.r_grid, dtype=np.float64)
        cyl_phi = np.asarray(mesh.phi_grid, dtype=np.float64)
        cyl_z = np.asarray(mesh.z_grid, dtype=np.float64)
        orig = np.asarray(mesh.origin, dtype=np.float64)
        cyl_nr = len(cyl_r) - 1
        cyl_nphi = len(cyl_phi) - 1
        cyl_nz = len(cyl_z) - 1
        cyl_ox, cyl_oy, cyl_oz = float(orig[0]), float(orig[1]), float(orig[2])
        n_mesh = cyl_nr * cyl_nphi * cyl_nz

    return CompiledWeightWindows(
        has_ww=has_ww,
        is_active=is_active,
        ww_id=ww_id,
        mesh=mesh,
        mesh_type=mesh_type,
        mesh_idx=0,
        n_mesh=n_mesh,
        n_ebins=len(eb_arr) - 1,
        reg_nx=reg_nx,
        reg_ny=reg_ny,
        reg_nz=reg_nz,
        reg_llx=reg_llx,
        reg_lly=reg_lly,
        reg_llz=reg_llz,
        reg_inv_wx=reg_iwx,
        reg_inv_wy=reg_iwy,
        reg_inv_wz=reg_iwz,
        reg_z_unbounded=reg_zunb,
        cyl_nr=cyl_nr,
        cyl_nphi=cyl_nphi,
        cyl_nz=cyl_nz,
        cyl_ox=cyl_ox,
        cyl_oy=cyl_oy,
        cyl_oz=cyl_oz,
        cyl_r_grid=_tf64(cyl_r),
        cyl_phi_grid=_tf64(cyl_phi),
        cyl_z_grid=_tf64(cyl_z),
        e_bounds=_tf64(eb_arr),
        lower_bounds=_tf64(lower_np),
        upper_bounds=_tf64(upper_np),
        survival_ratio=survival_ratio,
        max_lower_bound_ratio=max_lb_ratio,
        max_split=max_split,
        weight_cutoff=weight_cutoff,
        generators=gen_specs,
    )
