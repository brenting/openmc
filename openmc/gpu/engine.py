"""GPU Monte Carlo transport driver (GPUSimulation) for OpenMC."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import triton

import openmc
from .geometry_ir import CompiledGeometry, compile_geometry
from .kernels import (
    comb_fission_bank_kernel,
    find_cell_batch_kernel,
    init_box_source_kernel,
    seed_rng_kernel,
    transport_chunk_kernel,
    transport_persistent_kernel,
)
from .mgxs_ir import CompiledMGXS, compile_mgxs
from .statepoint_writer import write_statepoint
from .tallies_ir import CompiledTallies, compile_tallies

FP_REL_PRECISION = 1.0e-12


def compute_combined_keff(
    n_realizations: int,
    gt_sum: np.ndarray,
    gt_sum_sq: np.ndarray,
    k_col_abs: float,
    k_col_tra: float,
    k_abs_tra: float,
    k_gen_mean: float,
    k_gen_std: float,
) -> tuple[float, float]:
    """Compute OpenMC's exact Urbatsch (1995) combined k-effective estimator.

    Matches openmc_get_keff() in src/eigenvalue.cpp lines 428-585 verbatim.
    """
    if n_realizations <= 3:
        if n_realizations <= 1:
            return float(k_gen_mean), float("inf")
        return float(k_gen_mean), float(k_gen_std)

    n = float(n_realizations)
    kv = np.array([gt_sum[0] / n, gt_sum[1] / n, gt_sum[2] / n], dtype=np.float64)
    cov = np.zeros((3, 3), dtype=np.float64)
    for idx in range(3):
        cov[idx, idx] = max(0.0, (gt_sum_sq[idx] - n * kv[idx] * kv[idx]) / (n - 1.0))

    cov[0, 1] = cov[1, 0] = (k_col_abs - n * kv[0] * kv[1]) / (n - 1.0)
    cov[0, 2] = cov[2, 0] = (k_col_tra - n * kv[0] * kv[2]) / (n - 1.0)
    cov[1, 2] = cov[2, 1] = (k_abs_tra - n * kv[1] * kv[2]) / (n - 1.0)

    def _same(a: int, b: int) -> bool:
        return (
            abs(kv[a] - kv[b]) / max(abs(kv[a]), 1e-30) < FP_REL_PRECISION
            and abs(cov[a, a] - cov[b, b]) / max(abs(cov[a, a]), 1e-30) < FP_REL_PRECISION
        )

    use_three = False
    if _same(0, 1):
        i, j = 0, 2
    elif _same(0, 2):
        i, j = 0, 1
    elif _same(1, 2):
        i, j = 0, 1
    else:
        use_three = True

    if use_three:
        g = 0.0
        k_comb = 0.0
        S = np.zeros(3, dtype=np.float64)
        perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
        for l, (ii, jj, kk) in enumerate(perms):
            f = (
                cov[jj, jj] * (cov[kk, kk] - cov[ii, kk])
                - cov[kk, kk] * cov[ii, jj]
                + cov[jj, kk] * (cov[ii, jj] + cov[ii, kk] - cov[jj, kk])
            )
            S[0] += f * cov[0, l]
            S[1] += (cov[jj, jj] + cov[kk, kk] - 2.0 * cov[jj, kk]) * kv[l] * kv[l]
            S[2] += (cov[kk, kk] + cov[ii, jj] - cov[jj, kk] - cov[ii, kk]) * kv[l] * kv[jj]
            k_comb += f * kv[l]
            g += f

        S *= (n - 1.0)
        S[0] *= (n - 1.0) * (n - 1.0)
        if abs(g) < 1e-30:
            return float(k_gen_mean), float(k_gen_std)
        k_comb /= g
        g_scaled = g * (n - 1.0) * (n - 1.0)
        var = (S[0] / (g_scaled * n * (n - 3.0))) * (1.0 + n * ((S[1] - 2.0 * S[2]) / g_scaled))
        k_std = math.sqrt(max(0.0, var))
        return float(k_comb), float(k_std)
    else:
        f = kv[i] - kv[j]
        g = cov[i, i] + cov[j, j] - 2.0 * cov[i, j]
        if abs(g) < 1e-30:
            return float(k_gen_mean), float(k_gen_std)
        k_comb = kv[i] - (cov[i, i] - cov[i, j]) / g * f
        var = (
            (cov[i, i] * cov[j, j] - cov[i, j] * cov[i, j])
            * (g + n * f * f)
            / (n * (n - 2.0) * g * g)
        )
        return float(k_comb), float(math.sqrt(max(0.0, var)))


def _resolve_mgxs_path(model: openmc.Model, cwd: Path) -> Path:
    cs = getattr(model.materials, "cross_sections", None)
    if cs:
        p = Path(cs)
        if p.exists():
            return p
        p2 = cwd / cs
        if p2.exists():
            return p2
    default_p = cwd / "mgxs.h5"
    if default_p.exists():
        return default_p
    raise FileNotFoundError(
        f"Could not locate multi-group cross sections HDF5 file (checked '{cs}' and '{default_p}')."
    )


def _extract_source_spec(
    model: openmc.Model,
    geom_ir: CompiledGeometry,
    mgxs_ir: CompiledMGXS,
) -> tuple[tuple[float, ...], tuple[float, ...], bool, np.ndarray | None, np.ndarray | None]:
    """Extract Box/Point bounds, fissionable flag, optional domain cell mask, and MG energy CDF."""
    src = model.settings.source
    if isinstance(src, (list, tuple)):
        if len(src) != 1:
            raise NotImplementedError("Multiple sources are not yet supported on GPU.")
        src = src[0]
    if src is None:
        bbox = model.geometry.bounding_box
        return (
            tuple(float(x) for x in bbox.lower_left),
            tuple(float(x) for x in bbox.upper_right),
            True,
            None,
            None,
        )

    space = getattr(src, "space", None)
    constraints = getattr(src, "constraints", None) or {}
    only_fiss = bool(constraints.get("fissionable", False)) or bool(
        getattr(space, "only_fissionable", False)
    )

    if isinstance(space, openmc.stats.Box):
        ll = tuple(float(x) for x in space.lower_left)
        ur = tuple(float(x) for x in space.upper_right)
    elif isinstance(space, openmc.stats.Point):
        pt = tuple(float(x) for x in space.xyz)
        ll, ur = pt, pt
    else:
        raise NotImplementedError(
            f"Source spatial distribution {type(space).__name__} is not yet supported on GPU (use Box or Point)."
        )

    # Optional spatial domain constraint (Cell / Material / Universe)
    domain_mask: np.ndarray | None = None
    domains = constraints.get("domain_ids") or constraints.get("domains") or []
    domain_type = constraints.get("domain_type")
    if domains:
        domain_mask = np.zeros(max(1, geom_ir.n_cells), dtype=np.int32)
        all_cells = model.geometry.get_all_cells()
        all_univs = model.geometry.get_all_universes()
        for dom in domains:
            if isinstance(dom, openmc.Cell):
                cidx = geom_ir.cell_id_to_idx.get(dom.id)
                if cidx is not None:
                    domain_mask[cidx] = 1
            elif isinstance(dom, openmc.Material):
                for cid, cell in all_cells.items():
                    if isinstance(cell.fill, openmc.Material) and cell.fill.id == dom.id:
                        cidx = geom_ir.cell_id_to_idx.get(cid)
                        if cidx is not None:
                            domain_mask[cidx] = 1
            elif isinstance(dom, openmc.Universe):
                for cid in dom.cells:
                    cidx = geom_ir.cell_id_to_idx.get(cid)
                    if cidx is not None:
                        domain_mask[cidx] = 1
            elif isinstance(dom, (int, np.integer)):
                did = int(dom)
                if domain_type == "cell":
                    cidx = geom_ir.cell_id_to_idx.get(did)
                    if cidx is not None:
                        domain_mask[cidx] = 1
                elif domain_type == "material":
                    for cid, cell in all_cells.items():
                        if isinstance(cell.fill, openmc.Material) and cell.fill.id == did:
                            cidx = geom_ir.cell_id_to_idx.get(cid)
                            if cidx is not None:
                                domain_mask[cidx] = 1
                elif domain_type == "universe":
                    u = all_univs.get(did)
                    if u is not None:
                        for cid in u.cells:
                            cidx = geom_ir.cell_id_to_idx.get(cid)
                            if cidx is not None:
                                domain_mask[cidx] = 1
                else:
                    raise NotImplementedError(
                        f"Unsupported integer source domain constraint with domain_type={domain_type!r}."
                    )
            else:
                raise NotImplementedError(
                    f"Source domain constraint type {type(dom).__name__} is not supported on GPU."
                )

    # Optional energy distribution mapped to multi-group CDF (group 0 = highest energy)
    energy_cdf: np.ndarray | None = None
    energy = getattr(src, "energy", None)
    if energy is not None:
        G = mgxs_ir.n_groups
        edges = mgxs_ir.group_edges_asc
        if isinstance(energy, openmc.stats.Discrete):
            xs = np.asarray(energy.x, dtype=np.float64)
            ps = np.asarray(energy.p, dtype=np.float64)
            g_probs = np.zeros(G, dtype=np.float64)
            for e_val, p_val in zip(xs, ps):
                b_asc = int(np.searchsorted(edges, float(e_val), side="right")) - 1
                b_asc = min(max(b_asc, 0), G - 1)
                g_idx = G - 1 - b_asc
                g_probs[g_idx] += max(0.0, float(p_val))
            psum = float(g_probs.sum())
            if psum > 0.0:
                energy_cdf = np.cumsum(g_probs / psum)
                energy_cdf[-1] = 1.0
        else:
            # Fallback: use mean energy when available, else group 0
            mean_e = getattr(energy, "mean", None)
            if mean_e is not None:
                b_asc = int(np.searchsorted(edges, float(mean_e), side="right")) - 1
                b_asc = min(max(b_asc, 0), G - 1)
                g_idx = G - 1 - b_asc
                g_probs = np.zeros(G, dtype=np.float64)
                g_probs[g_idx] = 1.0
                energy_cdf = np.cumsum(g_probs)
                energy_cdf[-1] = 1.0

    return ll, ur, only_fiss, domain_mask, energy_cdf


class GPUSimulation:
    """Python-native PyTorch + Triton GPU Monte Carlo transport engine."""

    def __init__(
        self,
        model: openmc.Model,
        *,
        particles: int | None = None,
        cwd: str | Path = ".",
        precision: str = "float64",
        transport_mode: str = "persistent",
        steps_per_chunk: int = 32,
        block_size: int = 128,
        blocks_per_sm: int = 4,
        sort_active: bool = False,
        device: str | torch.device = "cuda",
        pid_offset: int = 0,
        source_capacity: int | None = None,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is not available; cannot run OpenMC GPU backend.")

        energy_mode = model.settings.energy_mode or "continuous-energy"
        if energy_mode != "multi-group":
            raise NotImplementedError(
                f"openmc.gpu currently supports multi-group transport (got energy_mode='{energy_mode}')."
            )
        if precision not in ("float64", "mixed"):
            raise ValueError(f"precision must be 'float64' or 'mixed', got '{precision}'")
        if transport_mode not in ("persistent", "chunked"):
            raise ValueError(f"transport_mode must be 'persistent' or 'chunked', got '{transport_mode}'")

        self.model = model
        self.cwd = Path(cwd)
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.precision = precision
        self.use_fp64 = (precision == "float64")
        self.float_dtype = torch.float64 if self.use_fp64 else torch.float32
        self.transport_mode = transport_mode
        self.steps_per_chunk = int(steps_per_chunk)
        self.block_size = int(block_size)
        self.blocks_per_sm = int(blocks_per_sm)
        self.sort_active = bool(sort_active)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.num_sms = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
        self.pid_offset = int(pid_offset)

        self.n_particles = int(particles if particles is not None else model.settings.particles)
        self.source_capacity = (
            max(self.n_particles, int(source_capacity))
            if source_capacity is not None
            else self.n_particles
        )
        self.n_batches = int(model.settings.batches)
        self.run_mode = model.settings.run_mode or "eigenvalue"
        self.is_eigenvalue = (self.run_mode == "eigenvalue")
        self.n_inactive = int(model.settings.inactive) if self.is_eigenvalue else 0
        self.seed = int(model.settings.seed if model.settings.seed is not None else 1)
        self.survival_biasing = bool(model.settings.survival_biasing)
        self.max_particle_events = int(model.settings.max_particle_events or 1_000_000)

        t_init0 = time.perf_counter()
        with torch.cuda.device(self.device):
            t_xs0 = time.perf_counter()
            mgxs_path = _resolve_mgxs_path(model, self.cwd)
            self.mgxs_ir: CompiledMGXS = compile_mgxs(model, mgxs_path, self.device, self.float_dtype)
            self.time_read_xs = time.perf_counter() - t_xs0

            self.geom_ir: CompiledGeometry = compile_geometry(
                model.geometry, self.mgxs_ir.material_id_to_idx, self.device, self.float_dtype
            )
            self.tallies_ir: CompiledTallies = compile_tallies(
                model, self.geom_ir, self.mgxs_ir, self.device, self.float_dtype
            )

            self.entropy_mesh_params = None
            em = model.settings.entropy_mesh
            if self.is_eigenvalue and em is not None and isinstance(em, openmc.RegularMesh):
                dim = list(em.dimension)
                ll = list(em.lower_left)
                ur = list(em.upper_right)
                if len(dim) == 2:
                    nx, ny, nz = int(dim[0]), int(dim[1]), 1
                    llx, lly, llz = float(ll[0]), float(ll[1]), -1e30
                    urx, ury, urz = float(ur[0]), float(ur[1]), 1e30
                    zunb = True
                else:
                    nx, ny, nz = int(dim[0]), int(dim[1]), int(dim[2])
                    llx, lly, llz = float(ll[0]), float(ll[1]), float(ll[2])
                    urx, ury, urz = float(ur[0]), float(ur[1]), float(ur[2])
                    zunb = (nz == 1) and ((urz - llz) > 1.0e20)
                self.entropy_mesh_params = (
                    nx, ny, nz, llx, lly, llz,
                    nx / (urx - llx), ny / (ury - lly),
                    1.0 if zunb else nz / (urz - llz),
                    zunb,
                )

            self._allocate_buffers(self.source_capacity)
            ll, ur, only_fiss, dom_mask, e_cdf = _extract_source_spec(
                model, self.geom_ir, self.mgxs_ir
            )
            self._src_ll = ll
            self._src_ur = ur
            self._src_only_fiss = only_fiss
            self._has_domain_mask = dom_mask is not None
            self._domain_cell_mask = torch.as_tensor(
                dom_mask if dom_mask is not None else np.ones(1, dtype=np.int32),
                dtype=torch.int32,
                device=self.device,
            )
            self._use_src_energy_cdf = e_cdf is not None
            self._src_energy_cdf = torch.as_tensor(
                e_cdf if e_cdf is not None else np.ones(self.mgxs_ir.n_groups, dtype=np.float64),
                dtype=torch.float64,
                device=self.device,
            )
            torch.cuda.synchronize(self.device)
        self.time_init = time.perf_counter() - t_init0

    def _geom_flag_kwargs(self, include_white: bool = False) -> dict[str, bool]:
        g = self.geom_ir
        flags = {
            "HAS_XPLANE": g.has_xplane,
            "HAS_YPLANE": g.has_yplane,
            "HAS_ZPLANE": g.has_zplane,
            "HAS_PLANE": g.has_plane,
            "HAS_XCYL": g.has_xcyl,
            "HAS_YCYL": g.has_ycyl,
            "HAS_ZCYL": g.has_zcyl,
            "HAS_SPHERE": g.has_sphere,
            "HAS_QUAD": g.has_quad,
            "HAS_LATTICE": g.has_lattice,
            "HAS_TRANSLATION": g.has_translation,
            "HAS_NEIGHBOR_LIST": g.has_neighbor_list,
        }
        if include_white:
            flags["HAS_WHITE_BC"] = g.has_white_bc
        return flags

    def _allocate_buffers(self, capacity: int) -> None:
        dev = self.device
        fd = self.float_dtype

        # Source bank SoA
        self.src_rx = torch.empty(capacity, dtype=fd, device=dev)
        self.src_ry = torch.empty(capacity, dtype=fd, device=dev)
        self.src_rz = torch.empty(capacity, dtype=fd, device=dev)
        self.src_ux = torch.empty(capacity, dtype=fd, device=dev)
        self.src_uy = torch.empty(capacity, dtype=fd, device=dev)
        self.src_uz = torch.empty(capacity, dtype=fd, device=dev)
        self.src_g = torch.empty(capacity, dtype=torch.int32, device=dev)
        self.src_wgt = torch.empty(capacity, dtype=fd, device=dev)
        self.rng = torch.empty(capacity, dtype=torch.uint64, device=dev)

        # Persistent mode work-stealing counter
        self.work_counter = torch.zeros(1, dtype=torch.int32, device=dev)

        # Active particle buffers only needed for chunked mode (saves >50% VRAM in persistent mode)
        if self.transport_mode == "chunked":
            self.rx = torch.empty(capacity, dtype=fd, device=dev)
            self.ry = torch.empty(capacity, dtype=fd, device=dev)
            self.rz = torch.empty(capacity, dtype=fd, device=dev)
            self.ux = torch.empty(capacity, dtype=fd, device=dev)
            self.uy = torch.empty(capacity, dtype=fd, device=dev)
            self.uz = torch.empty(capacity, dtype=fd, device=dev)
            self.g = torch.empty(capacity, dtype=torch.int32, device=dev)
            self.wgt = torch.empty(capacity, dtype=fd, device=dev)
            self.alive = torch.empty(capacity, dtype=torch.int8, device=dev)
            self.last_surf = torch.empty(capacity, dtype=torch.int32, device=dev)
            self.n_events = torch.empty(capacity, dtype=torch.int32, device=dev)
            self.all_idx = torch.arange(capacity, dtype=torch.int32, device=dev)

        # Fission bank SoA (3x capacity matching OpenMC src/eigenvalue.cpp)
        self.fiss_capacity = max(4096, 3 * capacity) if self.is_eigenvalue else 1
        self.fiss_rx = torch.empty(self.fiss_capacity, dtype=fd, device=dev)
        self.fiss_ry = torch.empty(self.fiss_capacity, dtype=fd, device=dev)
        self.fiss_rz = torch.empty(self.fiss_capacity, dtype=fd, device=dev)
        self.fiss_ux = torch.empty(self.fiss_capacity, dtype=fd, device=dev)
        self.fiss_uy = torch.empty(self.fiss_capacity, dtype=fd, device=dev)
        self.fiss_uz = torch.empty(self.fiss_capacity, dtype=fd, device=dev)
        self.fiss_g = torch.empty(self.fiss_capacity, dtype=torch.int32, device=dev)
        self.fiss_wgt = torch.empty(self.fiss_capacity, dtype=fd, device=dev)
        self.fiss_count = torch.zeros(1, dtype=torch.int32, device=dev)

        # Global batch tallies [k_col, k_abs, k_tl, leak] (float64)
        self.global_batch = torch.zeros(4, dtype=torch.float64, device=dev)
        # Diagnostics [lost_count, max_event_kills]
        self.diag = torch.zeros(2, dtype=torch.int32, device=dev)

    def _seed_rng(
        self,
        generation_id: int,
        n_particles: int | None = None,
        pid_offset: int | None = None,
    ) -> None:
        """Initialize independent per-particle 64-bit PCG seeds on GPU."""
        n_p = self.n_particles if n_particles is None else int(n_particles)
        p_off = self.pid_offset if pid_offset is None else int(pid_offset)
        grid = (triton.cdiv(n_p, self.block_size),)
        seed_rng_kernel[grid](
            self.rng, n_p, p_off, int(self.seed), int(generation_id), BLOCK=self.block_size
        )

    def _init_source(
        self,
        n_particles: int | None = None,
        pid_offset: int | None = None,
        source_gen_id: int = 0,
    ) -> None:
        n_p = self.n_particles if n_particles is None else int(n_particles)
        p_off = self.pid_offset if pid_offset is None else int(pid_offset)
        ll, ur, only_fiss = self._src_ll, self._src_ur, self._src_only_fiss
        with torch.cuda.device(self.device):
            self._seed_rng(source_gen_id, n_particles=n_p, pid_offset=p_off)
            g = self.geom_ir
            m = self.mgxs_ir
            grid = (triton.cdiv(n_p, self.block_size),)
            init_box_source_kernel[grid](
                self.src_rx, self.src_ry, self.src_rz,
                self.src_ux, self.src_uy, self.src_uz,
                self.src_g, self.src_wgt, self.rng,
                n_p,
                ll[0], ll[1], ll[2], ur[0], ur[1], ur[2],
                1 if only_fiss else 0,
                1 if self._has_domain_mask else 0, self._domain_cell_mask,
                1 if self._use_src_energy_cdf else 0, self._src_energy_cdf,
                g.root_universe_idx,
                g.surf_type, g.surf_bc, g.surf_albedo,
                g.surf_c0, g.surf_c1, g.surf_c2, g.surf_c3,
                g.cell_fill_type, g.cell_fill_idx,
                g.cell_rpn_start, g.cell_rpn_count, g.rpn_tokens,
                g.cell_surf_start, g.cell_surf_count, g.cell_surfs,
                g.cell_trans_x, g.cell_trans_y, g.cell_trans_z,
                g.univ_cell_start, g.univ_cell_count, g.univ_cells,
                g.lat_nx, g.lat_ny, g.lat_nz, g.lat_is_3d,
                g.lat_llx, g.lat_lly, g.lat_llz,
                g.lat_px, g.lat_py, g.lat_pz,
                g.lat_outer_univ, g.lat_univ_offset, g.lat_univs,
                g.surf_nb_start, g.surf_nb_count, g.surf_nb_cells, g.surf_nb_univs,
                m.xs_fissionable, m.xs_chi_cdf,
                N_GROUPS=m.n_groups,
                MAX_LEVELS=g.max_coord_levels,
                BLOCK=self.block_size,
                USE_FP64=self.use_fp64,
                **self._geom_flag_kwargs(include_white=False),
            )

    def _compute_entropy_counts(self, n_fiss: int) -> torch.Tensor | None:
        """Compute local integer fission-site bincount histogram on GPU."""
        if self.entropy_mesh_params is None:
            return None
        nx, ny, nz, llx, lly, llz, iwx, iwy, iwz, zunb = self.entropy_mesh_params
        n_bins = nx * ny * nz
        if n_fiss <= 0:
            return torch.zeros(n_bins, dtype=torch.int64, device=self.device)
        n_avail = min(n_fiss, self.fiss_capacity)
        rx = self.fiss_rx[:n_avail]
        ry = self.fiss_ry[:n_avail]
        ix = torch.floor((rx - llx) * iwx).to(torch.int64)
        iy = torch.floor((ry - lly) * iwy).to(torch.int64)
        if zunb:
            iz = torch.zeros_like(ix)
        else:
            rz = self.fiss_rz[:n_avail]
            iz = torch.floor((rz - llz) * iwz).to(torch.int64)
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        bins = iz[valid] * (nx * ny) + iy[valid] * nx + ix[valid]
        if bins.numel() == 0:
            return torch.zeros(n_bins, dtype=torch.int64, device=self.device)
        return torch.bincount(bins, minlength=n_bins)

    def _compute_shannon_entropy(self, n_fiss: int) -> float:
        """Compute fission source Shannon entropy H = -sum(p_i log2 p_i) on GPU."""
        counts = self._compute_entropy_counts(n_fiss)
        if counts is None:
            return 0.0
        nz_counts = counts[counts > 0].to(torch.float64)
        if nz_counts.numel() == 0:
            return 0.0
        p = nz_counts / nz_counts.sum()
        return float((-p * torch.log2(p)).sum().item())

    def comb_slice_from_bank(
        self,
        n_avail: int,
        n_dst: int,
        teeth_offset: float,
        teeth_distance: float,
        global_dst_start: int,
        bank_prefix_start: int,
        dst_write_offset: int,
        dst_buffers: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        """Comb a contiguous global tooth slice from this GPU's fission bank via 1 Triton kernel."""
        if n_dst <= 0:
            return
        if dst_buffers is None:
            dst_rx, dst_ry, dst_rz = self.src_rx, self.src_ry, self.src_rz
            dst_ux, dst_uy, dst_uz = self.src_ux, self.src_uy, self.src_uz
            dst_g, dst_wgt = self.src_g, self.src_wgt
        else:
            dst_rx, dst_ry, dst_rz, dst_ux, dst_uy, dst_uz, dst_g, dst_wgt = dst_buffers

        blk = 256
        grid = (triton.cdiv(n_dst, blk),)
        comb_fission_bank_kernel[grid](
            self.fiss_rx, self.fiss_ry, self.fiss_rz,
            self.fiss_ux, self.fiss_uy, self.fiss_uz,
            self.fiss_g, self.fiss_wgt,
            dst_rx, dst_ry, dst_rz,
            dst_ux, dst_uy, dst_uz,
            dst_g, dst_wgt,
            int(n_dst), int(n_avail),
            float(teeth_offset), float(teeth_distance),
            int(global_dst_start), int(bank_prefix_start), int(dst_write_offset),
            BLOCK=blk,
        )

    def _comb_fission_bank(self, n_fiss: int, host_rng: np.random.Generator) -> None:
        """Synchronize fission bank -> source bank using fused GPU Uniform Combing."""
        if n_fiss <= 0:
            raise RuntimeError("No fission sites were banked in this generation.")
        n_avail = min(n_fiss, self.fiss_capacity)
        teeth_distance = float(n_avail) / float(self.n_particles)
        teeth_offset = float(host_rng.random()) * teeth_distance
        self.comb_slice_from_bank(
            n_avail=n_avail,
            n_dst=self.n_particles,
            teeth_offset=teeth_offset,
            teeth_distance=teeth_distance,
            global_dst_start=0,
            bank_prefix_start=0,
            dst_write_offset=0,
        )

    def _run_generation_async(
        self,
        gen_idx: int,
        keff: float,
        score_tallies: bool,
        n_particles: int | None = None,
        pid_offset: int | None = None,
    ) -> None:
        """Launch one full generation on self.device (no forced host sync in persistent mode)."""
        n_p = self.n_particles if n_particles is None else int(n_particles)
        p_off = self.pid_offset if pid_offset is None else int(pid_offset)
        g = self.geom_ir
        m = self.mgxs_ir
        t = self.tallies_ir
        do_score = bool(score_tallies and t.has_any_tally)

        with torch.cuda.device(self.device):
            self.global_batch.zero_()
            self.fiss_count.zero_()
            if score_tallies:
                self.tallies_ir.reset_batch()

            if self.transport_mode == "persistent":
                self.work_counter.zero_()
                n_blocks = min(
                    triton.cdiv(n_p, self.block_size),
                    max(1, self.num_sms * self.blocks_per_sm),
                )
                refill_thresh = max(1, self.block_size // 4)
                transport_persistent_kernel[(n_blocks,)](
                    self.work_counter, n_p, p_off, int(self.seed), int(gen_idx + 1),
                    self.src_rx, self.src_ry, self.src_rz,
                    self.src_ux, self.src_uy, self.src_uz,
                    self.src_g, self.src_wgt,
                    float(keff), self.max_particle_events,
                    g.root_universe_idx,
                    self.global_batch,
                    self.diag,
                    self.fiss_rx, self.fiss_ry, self.fiss_rz,
                    self.fiss_ux, self.fiss_uy, self.fiss_uz,
                    self.fiss_g, self.fiss_wgt,
                    self.fiss_count, self.fiss_capacity,
                    g.surf_type, g.surf_bc, g.surf_albedo,
                    g.surf_c0, g.surf_c1, g.surf_c2, g.surf_c3,
                    g.cell_fill_type, g.cell_fill_idx,
                    g.cell_rpn_start, g.cell_rpn_count, g.rpn_tokens,
                    g.cell_surf_start, g.cell_surf_count, g.cell_surfs,
                    g.cell_trans_x, g.cell_trans_y, g.cell_trans_z,
                    g.univ_cell_start, g.univ_cell_count, g.univ_cells,
                    g.lat_nx, g.lat_ny, g.lat_nz, g.lat_is_3d,
                    g.lat_llx, g.lat_lly, g.lat_llz,
                    g.lat_px, g.lat_py, g.lat_pz,
                    g.lat_outer_univ, g.lat_univ_offset, g.lat_univs,
                    g.surf_nb_start, g.surf_nb_count, g.surf_nb_cells, g.surf_nb_univs,
                    m.xs_total, m.xs_absorption, m.xs_fission, m.xs_nu_fission, m.xs_scatter,
                    m.xs_weight_mult, m.xs_scatter_cdf, m.xs_chi_cdf,
                    m.xs_inv_total, m.xs_inv_total64, m.xs_kcol_ratio, m.xs_kabs_ratio, m.xs_abs_prob,
                    t.batch_buf,
                    t.tally_est, t.tally_buf_offset, t.tally_n_vals, t.tally_stripes,
                    t.tally_n_scores, t.tally_score_start, t.tally_score_codes,
                    t.tally_mesh_idx, t.tally_mesh_stride,
                    t.tally_energy_idx, t.tally_energy_stride,
                    t.tally_cell_idx, t.tally_cell_stride,
                    t.tally_mat_idx, t.tally_mat_stride,
                    t.tally_univ_idx, t.tally_univ_stride,
                    t.mesh_nx, t.mesh_ny, t.mesh_nz,
                    t.mesh_llx, t.mesh_lly, t.mesh_llz,
                    t.mesh_urx, t.mesh_ury, t.mesh_urz,
                    t.mesh_wx, t.mesh_wy, t.mesh_wz,
                    t.mesh_inv_wx, t.mesh_inv_wy, t.mesh_inv_wz,
                    t.mesh_z_unbounded,
                    t.energy_lut, t.cell_lut, t.mat_lut, t.univ_lut,
                    N_GROUPS=m.n_groups,
                    N_CELLS=g.n_cells,
                    N_MATS=m.n_materials,
                    N_UNIVS=g.n_universes,
                    N_TALLIES=t.n_tallies,
                    MAX_LEVELS=g.max_coord_levels,
                    BLOCK=self.block_size,
                    REFILL_THRESH=refill_thresh,
                    USE_FP64=self.use_fp64,
                    IS_EIGENVALUE=self.is_eigenvalue,
                    SCORE_TALLIES=do_score,
                    HAS_MESH=t.has_mesh_tally,
                    HAS_COLL_TALLY=t.has_collision_tally,
                    SURVIVAL_BIASING=self.survival_biasing,
                    **self._geom_flag_kwargs(include_white=True),
                )
            else:
                # Chunked mode with explicit compaction & optional group sorting
                self.rx[:n_p].copy_(self.src_rx[:n_p])
                self.ry[:n_p].copy_(self.src_ry[:n_p])
                self.rz[:n_p].copy_(self.src_rz[:n_p])
                self.ux[:n_p].copy_(self.src_ux[:n_p])
                self.uy[:n_p].copy_(self.src_uy[:n_p])
                self.uz[:n_p].copy_(self.src_uz[:n_p])
                self.g[:n_p].copy_(self.src_g[:n_p])
                self.wgt[:n_p].copy_(self.src_wgt[:n_p])
                self.alive[:n_p].fill_(1)
                self.last_surf[:n_p].fill_(-1)
                self.n_events[:n_p].zero_()
                self._seed_rng(gen_idx + 1, n_particles=n_p, pid_offset=p_off)

                active_idx = self.all_idx[:n_p]
                while True:
                    n_act = int(active_idx.numel())
                    if n_act == 0:
                        break
                    grid = (triton.cdiv(n_act, self.block_size),)
                    transport_chunk_kernel[grid](
                        active_idx, n_act,
                        self.rx, self.ry, self.rz,
                        self.ux, self.uy, self.uz,
                        self.g, self.wgt, self.rng,
                        self.alive, self.last_surf, self.n_events,
                        float(keff), self.max_particle_events,
                        g.root_universe_idx,
                        self.global_batch,
                        self.diag,
                        self.fiss_rx, self.fiss_ry, self.fiss_rz,
                        self.fiss_ux, self.fiss_uy, self.fiss_uz,
                        self.fiss_g, self.fiss_wgt,
                        self.fiss_count, self.fiss_capacity,
                        g.surf_type, g.surf_bc, g.surf_albedo,
                        g.surf_c0, g.surf_c1, g.surf_c2, g.surf_c3,
                        g.cell_fill_type, g.cell_fill_idx,
                        g.cell_rpn_start, g.cell_rpn_count, g.rpn_tokens,
                        g.cell_surf_start, g.cell_surf_count, g.cell_surfs,
                        g.cell_trans_x, g.cell_trans_y, g.cell_trans_z,
                        g.univ_cell_start, g.univ_cell_count, g.univ_cells,
                        g.lat_nx, g.lat_ny, g.lat_nz, g.lat_is_3d,
                        g.lat_llx, g.lat_lly, g.lat_llz,
                        g.lat_px, g.lat_py, g.lat_pz,
                        g.lat_outer_univ, g.lat_univ_offset, g.lat_univs,
                        g.surf_nb_start, g.surf_nb_count, g.surf_nb_cells, g.surf_nb_univs,
                        m.xs_total, m.xs_absorption, m.xs_fission, m.xs_nu_fission, m.xs_scatter,
                        m.xs_weight_mult, m.xs_scatter_cdf, m.xs_chi_cdf,
                        m.xs_inv_total, m.xs_inv_total64, m.xs_kcol_ratio, m.xs_kabs_ratio, m.xs_abs_prob,
                        t.batch_buf,
                        t.tally_est, t.tally_buf_offset, t.tally_n_vals, t.tally_stripes,
                        t.tally_n_scores, t.tally_score_start, t.tally_score_codes,
                        t.tally_mesh_idx, t.tally_mesh_stride,
                        t.tally_energy_idx, t.tally_energy_stride,
                        t.tally_cell_idx, t.tally_cell_stride,
                        t.tally_mat_idx, t.tally_mat_stride,
                        t.tally_univ_idx, t.tally_univ_stride,
                        t.mesh_nx, t.mesh_ny, t.mesh_nz,
                        t.mesh_llx, t.mesh_lly, t.mesh_llz,
                        t.mesh_urx, t.mesh_ury, t.mesh_urz,
                        t.mesh_wx, t.mesh_wy, t.mesh_wz,
                        t.mesh_inv_wx, t.mesh_inv_wy, t.mesh_inv_wz,
                        t.mesh_z_unbounded,
                        t.energy_lut, t.cell_lut, t.mat_lut, t.univ_lut,
                        N_GROUPS=m.n_groups,
                        N_CELLS=g.n_cells,
                        N_MATS=m.n_materials,
                        N_UNIVS=g.n_universes,
                        N_TALLIES=t.n_tallies,
                        MAX_LEVELS=g.max_coord_levels,
                        STEPS_PER_CHUNK=self.steps_per_chunk,
                        BLOCK=self.block_size,
                        USE_FP64=self.use_fp64,
                        IS_EIGENVALUE=self.is_eigenvalue,
                        SCORE_TALLIES=do_score,
                        HAS_MESH=t.has_mesh_tally,
                        HAS_COLL_TALLY=t.has_collision_tally,
                        SURVIVAL_BIASING=self.survival_biasing,
                        **self._geom_flag_kwargs(include_white=True),
                    )

                    alive_mask = self.alive.index_select(0, active_idx.to(torch.int64)) != 0
                    active_idx = active_idx[alive_mask]
                    if self.sort_active and active_idx.numel() > self.block_size:
                        groups = self.g.index_select(0, active_idx.to(torch.int64))
                        order = torch.argsort(groups)
                        active_idx = active_idx[order]

    def _run_generation(self, gen_idx: int, keff: float, score_tallies: bool) -> tuple[np.ndarray, int]:
        """Run one full transport generation and return (normalized global_batch, n_fiss)."""
        self._run_generation_async(gen_idx, keff, score_tallies)
        gt_vals = (self.global_batch / float(self.n_particles)).detach().cpu().numpy()
        n_fiss = int(self.fiss_count.item()) if self.is_eigenvalue else 0
        return gt_vals, n_fiss

    def locate_points(self, points: np.ndarray, directions: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Locate (cell_id, material_id, found) on GPU for an (N, 3) array of points."""
        pts = np.asarray(points, dtype=np.float64)
        n = pts.shape[0]
        if directions is None:
            dirs = np.zeros_like(pts)
            dirs[:, 0] = 1.0
        else:
            dirs = np.asarray(directions, dtype=np.float64)

        fd = self.float_dtype
        dev = self.device
        with torch.cuda.device(dev):
            rx = torch.as_tensor(np.ascontiguousarray(pts[:, 0]), dtype=fd, device=dev)
            ry = torch.as_tensor(np.ascontiguousarray(pts[:, 1]), dtype=fd, device=dev)
            rz = torch.as_tensor(np.ascontiguousarray(pts[:, 2]), dtype=fd, device=dev)
            ux = torch.as_tensor(np.ascontiguousarray(dirs[:, 0]), dtype=fd, device=dev)
            uy = torch.as_tensor(np.ascontiguousarray(dirs[:, 1]), dtype=fd, device=dev)
            uz = torch.as_tensor(np.ascontiguousarray(dirs[:, 2]), dtype=fd, device=dev)

            out_cell = torch.empty(n, dtype=torch.int32, device=dev)
            out_mat = torch.empty(n, dtype=torch.int32, device=dev)
            out_found = torch.empty(n, dtype=torch.int32, device=dev)

            g = self.geom_ir
            grid = (triton.cdiv(n, self.block_size),)
            find_cell_batch_kernel[grid](
                rx, ry, rz, ux, uy, uz,
                out_cell, out_mat, out_found,
                n, g.root_universe_idx,
                g.surf_type, g.surf_bc, g.surf_albedo,
                g.surf_c0, g.surf_c1, g.surf_c2, g.surf_c3,
                g.cell_fill_type, g.cell_fill_idx,
                g.cell_rpn_start, g.cell_rpn_count, g.rpn_tokens,
                g.cell_surf_start, g.cell_surf_count, g.cell_surfs,
                g.cell_trans_x, g.cell_trans_y, g.cell_trans_z,
                g.univ_cell_start, g.univ_cell_count, g.univ_cells,
                g.lat_nx, g.lat_ny, g.lat_nz, g.lat_is_3d,
                g.lat_llx, g.lat_lly, g.lat_llz,
                g.lat_px, g.lat_py, g.lat_pz,
                g.lat_outer_univ, g.lat_univ_offset, g.lat_univs,
                g.surf_nb_start, g.surf_nb_count, g.surf_nb_cells, g.surf_nb_univs,
                MAX_LEVELS=g.max_coord_levels,
                BLOCK=self.block_size,
                USE_FP64=self.use_fp64,
                **self._geom_flag_kwargs(include_white=False),
            )
            torch.cuda.synchronize(dev)

        idx_to_cell_id = {v: k for k, v in g.cell_id_to_idx.items()}
        idx_to_mat_id = {v: k for k, v in self.mgxs_ir.material_id_to_idx.items()}

        c_arr = out_cell.cpu().numpy()
        m_arr = out_mat.cpu().numpy()
        f_arr = out_found.cpu().numpy().astype(bool)

        c_ids = np.array([idx_to_cell_id.get(int(x), -1) for x in c_arr], dtype=np.int32)
        m_ids = np.array([idx_to_mat_id.get(int(x), -1) for x in m_arr], dtype=np.int32)
        return c_ids, m_ids, f_arr

    def warmup_kernels(self) -> float:
        """Trigger Triton JIT compilation for both inactive and active kernels (using tiny particle count)."""
        t0 = time.perf_counter()
        warm_n = min(self.n_particles, max(self.block_size * 4, 512))
        with torch.cuda.device(self.device):
            self._init_source(n_particles=warm_n)
            self._run_generation_async(0, 1.0, score_tallies=False, n_particles=warm_n)
            if self.tallies_ir.has_any_tally:
                self._run_generation_async(0, 1.0, score_tallies=True, n_particles=warm_n)
                self.tallies_ir.reset_batch()
            if self.is_eigenvalue:
                n_f = int(self.fiss_count.item())
                if n_f > 0:
                    self.comb_slice_from_bank(min(n_f, self.fiss_capacity), warm_n, 0.0, float(n_f) / warm_n, 0, 0, 0)
            self.diag.zero_()
            torch.cuda.synchronize(self.device)
        return time.perf_counter() - t0

    def run(self, output: bool = True, warmup: bool = False) -> Path:
        """Execute the full GPU simulation and write OpenMC statepoint.<N>.h5."""
        warmup_time = 0.0
        if warmup:
            warmup_time = self.warmup_kernels()

        self.diag.zero_()
        for spec in self.tallies_ir.specs:
            spec.sum_buf.zero_()
            spec.sum_sq_buf.zero_()
            spec.n_realizations = 0

        torch.cuda.synchronize(self.device)
        t_total0 = time.perf_counter()

        if self.is_eigenvalue:
            self._init_source(source_gen_id=0)
            torch.cuda.synchronize(self.device)

        host_rng = np.random.default_rng(self.seed + 987654321)

        keff = 1.0
        k_gen_list: list[float] = []
        entropy_list: list[float] = []

        gt_last = np.zeros(4, dtype=np.float64)
        gt_sum = np.zeros(4, dtype=np.float64)
        gt_sum_sq = np.zeros(4, dtype=np.float64)
        k_col_abs = 0.0
        k_col_tra = 0.0
        k_abs_tra = 0.0
        n_realizations = 0

        time_inactive = 0.0
        time_active = 0.0
        time_transport = 0.0
        time_bank = 0.0
        time_tallies = 0.0

        if output:
            dev_name = torch.cuda.get_device_name(self.device)
            mode_info = (
                f"Mode: persistent ({self.num_sms * self.blocks_per_sm} blks)"
                if self.transport_mode == "persistent"
                else f"Mode: chunked (chunk={self.steps_per_chunk})"
            )
            print(
                f" OpenMC GPU Backend (PyTorch+Triton) | Device: {dev_name} | "
                f"Precision: {self.precision} | {mode_info} | Block: {self.block_size}"
            )
            if self.is_eigenvalue:
                print(" ====================>     K EIGENVALUE SIMULATION (GPU)     <====================")
                print("  Bat./Gen.      k       Entropy         Average k ")
                print("  =========   ========   ========   ====================")
            else:
                print(" ====================>     FIXED SOURCE TRANSPORT (GPU)      <====================")

        for b in range(1, self.n_batches + 1):
            is_active = (b > self.n_inactive)
            torch.cuda.synchronize(self.device)
            tb0 = time.perf_counter()

            if not self.is_eigenvalue:
                tsrc0 = time.perf_counter()
                self._init_source(source_gen_id=1_000_000 + b)
                torch.cuda.synchronize(self.device)
                time_bank += time.perf_counter() - tsrc0

            tt0 = time.perf_counter()
            gt_vals, n_fiss = self._run_generation(b - 1, keff, score_tallies=is_active)
            torch.cuda.synchronize(self.device)
            time_transport += time.perf_counter() - tt0

            gt_last = gt_vals
            k_col, k_abs, k_tl, leak = float(gt_vals[0]), float(gt_vals[1]), float(gt_vals[2]), float(gt_vals[3])

            if self.is_eigenvalue:
                k_gen_list.append(k_tl)

                tbank0 = time.perf_counter()
                if self.entropy_mesh_params is not None:
                    H = self._compute_shannon_entropy(n_fiss)
                    entropy_list.append(H)
                else:
                    H = 0.0
                self._comb_fission_bank(n_fiss, host_rng)
                torch.cuda.synchronize(self.device)
                time_bank += time.perf_counter() - tbank0

            if is_active:
                ttal0 = time.perf_counter()
                n_realizations += 1
                gt_sum += gt_vals
                gt_sum_sq += gt_vals * gt_vals
                if self.is_eigenvalue:
                    k_col_abs += k_col * k_abs
                    k_col_tra += k_col * k_tl
                    k_abs_tra += k_abs * k_tl
                self.tallies_ir.accumulate_batch(self.n_particles)
                torch.cuda.synchronize(self.device)
                time_tallies += time.perf_counter() - ttal0

                if self.is_eigenvalue:
                    k_mean = gt_sum[2] / n_realizations
                    keff = k_mean
                    if n_realizations > 1:
                        k_var = max(0.0, (gt_sum_sq[2] / n_realizations - k_mean * k_mean) / (n_realizations - 1))
                        k_std = math.sqrt(k_var)
                    else:
                        k_std = 0.0
                else:
                    k_mean, k_std = 0.0, 0.0
            else:
                if self.is_eigenvalue:
                    keff = k_tl

            tb_dt = time.perf_counter() - tb0
            if is_active:
                time_active += tb_dt
            else:
                time_inactive += tb_dt

            if output:
                if self.is_eigenvalue:
                    if is_active and n_realizations > 1:
                        print(f"     {b:4d}/1    {k_tl:7.5f}   {H:8.5f}    {k_mean:7.5f} +/- {k_std:7.5f}")
                    else:
                        print(f"     {b:4d}/1    {k_tl:7.5f}   {H:8.5f}")
                else:
                    print(f" Simulating batch {b}")

        diag_cpu = self.diag.detach().cpu().numpy()
        self.lost_particles = int(diag_cpu[0])
        self.max_event_kills = int(diag_cpu[1])

        if self.is_eigenvalue:
            k_tl_mean = gt_sum[2] / max(1, n_realizations)
            if n_realizations > 1:
                k_tl_std = math.sqrt(
                    max(0.0, (gt_sum_sq[2] / n_realizations - k_tl_mean * k_tl_mean) / (n_realizations - 1))
                )
            else:
                k_tl_std = float("inf")
            k_combined = compute_combined_keff(
                n_realizations, gt_sum, gt_sum_sq,
                k_col_abs, k_col_tra, k_abs_tra,
                k_tl_mean, k_tl_std,
            )
        else:
            k_combined = (0.0, 0.0)

        global_tallies = np.stack([gt_last, gt_sum, gt_sum_sq], axis=1)

        tsp0 = time.perf_counter()
        sp_path = self.cwd / f"statepoint.{self.n_batches}.h5"
        time_sim = time_inactive + time_active
        n_p = self.n_particles
        source_bank = {
            "rx": self.src_rx[:n_p].detach().cpu().numpy(),
            "ry": self.src_ry[:n_p].detach().cpu().numpy(),
            "rz": self.src_rz[:n_p].detach().cpu().numpy(),
            "ux": self.src_ux[:n_p].detach().cpu().numpy(),
            "uy": self.src_uy[:n_p].detach().cpu().numpy(),
            "uz": self.src_uz[:n_p].detach().cpu().numpy(),
            "g": self.src_g[:n_p].detach().cpu().numpy(),
            "wgt": self.src_wgt[:n_p].detach().cpu().numpy(),
        }
        runtime_dict = {
            "total initialization": self.time_init,
            "reading cross sections": self.time_read_xs,
            "simulation": time_sim,
            "transport": time_transport,
            "inactive batches": time_inactive,
            "active batches": time_active,
            "synchronizing fission bank": time_bank,
            "sampling source sites": time_bank,
            "SEND-RECV source sites": 0.0,
            "accumulating tallies": time_tallies,
            "writing statepoints": 0.0,
            "total": time.perf_counter() - t_total0 + self.time_init,
            "gpu warmup": warmup_time,
        }
        write_statepoint(
            sp_path,
            self.model,
            n_particles=self.n_particles,
            n_batches=self.n_batches,
            n_inactive=self.n_inactive,
            current_batch=self.n_batches,
            n_realizations=n_realizations,
            seed=self.seed,
            global_tallies=global_tallies,
            k_generation=np.array(k_gen_list, dtype=np.float64),
            k_combined=k_combined,
            k_col_abs=k_col_abs,
            k_col_tra=k_col_tra,
            k_abs_tra=k_abs_tra,
            entropy=np.array(entropy_list, dtype=np.float64) if entropy_list else None,
            tallies_ir=self.tallies_ir,
            runtime=runtime_dict,
            source_bank=source_bank,
            gpu_metadata={
                "device": torch.cuda.get_device_name(self.device),
                "num_gpus": 1,
                "precision": self.precision,
                "transport_mode": self.transport_mode,
                "steps_per_chunk": self.steps_per_chunk,
                "block_size": self.block_size,
                "lost_particles": self.lost_particles,
                "max_event_kills": self.max_event_kills,
            },
        )
        time_sp = time.perf_counter() - tsp0
        runtime_dict["writing statepoints"] = time_sp
        runtime_dict["total"] = time.perf_counter() - t_total0 + self.time_init
        self.last_runtime = runtime_dict

        if output:
            inact_rate = (self.n_particles * self.n_inactive / time_inactive) if time_inactive > 0 else 0.0
            act_rate = (self.n_particles * n_realizations / time_active) if time_active > 0 else 0.0
            print("\n =======================>     GPU TIMING STATISTICS     <=======================")
            print(f" Total time for initialization     = {self.time_init:.4e} seconds")
            print(f" Total time in simulation          = {time_sim:.4e} seconds")
            print(f"   Time in transport only          = {time_transport:.4e} seconds")
            print(f"   Time in inactive batches        = {time_inactive:.4e} seconds")
            print(f"   Time in active batches          = {time_active:.4e} seconds")
            print(f"   Time synchronizing fission bank = {time_bank:.4e} seconds")
            print(f"   Time accumulating tallies       = {time_tallies:.4e} seconds")
            print(f"   Time writing statepoints        = {time_sp:.4e} seconds")
            print(f" Calculation Rate (inactive)       = {inact_rate:,.1f} particles/second")
            print(f" Calculation Rate (active)         = {act_rate:,.1f} particles/second")
            print(f" Lost particles / max-event kills  = {self.lost_particles} / {self.max_event_kills}")
            if self.is_eigenvalue:
                print(f" Combined k-effective              = {k_combined[0]:.5f} +/- {k_combined[1]:.5f}")
            leak_mean = gt_sum[3] / max(1, n_realizations)
            leak_std = (
                math.sqrt(max(0.0, (gt_sum_sq[3] / n_realizations - leak_mean ** 2) / (n_realizations - 1)))
                if n_realizations > 1
                else 0.0
            )
            print(f" Leakage Fraction                  = {leak_mean:.5f} +/- {leak_std:.5f}")

        return sp_path
