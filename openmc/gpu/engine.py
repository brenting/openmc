"""GPU Monte Carlo transport driver (GPUSimulation) for OpenMC."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import triton

import openmc
from .geometry_ir import CompiledGeometry, compile_geometry
from .kernels import (
    find_cell_batch_kernel,
    init_box_source_kernel,
    seed_rng_kernel,
    transport_chunk_kernel,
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


def _extract_box_source(model: openmc.Model) -> tuple[tuple[float, ...], tuple[float, ...], bool]:
    src = model.settings.source
    if isinstance(src, (list, tuple)):
        if len(src) != 1:
            raise NotImplementedError("Multiple sources are not yet supported on GPU.")
        src = src[0]
    if src is None:
        bbox = model.geometry.bounding_box
        return tuple(float(x) for x in bbox.lower_left), tuple(float(x) for x in bbox.upper_right), True
    space = getattr(src, "space", None)
    if isinstance(space, openmc.stats.Box):
        ll = tuple(float(x) for x in space.lower_left)
        ur = tuple(float(x) for x in space.upper_right)
        constraints = getattr(src, "constraints", None) or {}
        only_fiss = bool(constraints.get("fissionable", False)) or bool(
            getattr(space, "only_fissionable", False)
        )
        return ll, ur, only_fiss
    if isinstance(space, openmc.stats.Point):
        pt = tuple(float(x) for x in space.xyz)
        return pt, pt, False
    raise NotImplementedError(
        f"Source spatial distribution {type(space).__name__} is not yet supported on GPU (use Box or Point)."
    )


class GPUSimulation:
    """Python-native PyTorch + Triton GPU Monte Carlo transport engine."""

    def __init__(
        self,
        model: openmc.Model,
        *,
        particles: int | None = None,
        cwd: str | Path = ".",
        precision: str = "float64",
        steps_per_chunk: int = 32,
        block_size: int = 128,
        sort_active: bool = False,
        device: str = "cuda",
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

        self.model = model
        self.cwd = Path(cwd)
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.precision = precision
        self.use_fp64 = (precision == "float64")
        self.float_dtype = torch.float64 if self.use_fp64 else torch.float32
        self.steps_per_chunk = int(steps_per_chunk)
        self.block_size = int(block_size)
        self.sort_active = bool(sort_active)
        self.device = torch.device(device)

        self.n_particles = int(particles if particles is not None else model.settings.particles)
        self.n_batches = int(model.settings.batches)
        self.run_mode = model.settings.run_mode or "eigenvalue"
        self.is_eigenvalue = (self.run_mode == "eigenvalue")
        self.n_inactive = int(model.settings.inactive) if self.is_eigenvalue else 0
        self.seed = int(model.settings.seed if model.settings.seed is not None else 1)
        self.survival_biasing = bool(model.settings.survival_biasing)
        self.max_particle_events = int(model.settings.max_particle_events or 1_000_000)

        t_init0 = time.perf_counter()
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

        # Entropy mesh setup (if configured)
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

        self._allocate_buffers(self.n_particles)
        torch.cuda.synchronize(self.device)
        self.time_init = time.perf_counter() - t_init0

    def _allocate_buffers(self, n_particles: int) -> None:
        dev = self.device
        fd = self.float_dtype

        # Source bank SoA
        self.src_rx = torch.empty(n_particles, dtype=fd, device=dev)
        self.src_ry = torch.empty(n_particles, dtype=fd, device=dev)
        self.src_rz = torch.empty(n_particles, dtype=fd, device=dev)
        self.src_ux = torch.empty(n_particles, dtype=fd, device=dev)
        self.src_uy = torch.empty(n_particles, dtype=fd, device=dev)
        self.src_uz = torch.empty(n_particles, dtype=fd, device=dev)
        self.src_g = torch.empty(n_particles, dtype=torch.int32, device=dev)
        self.src_wgt = torch.empty(n_particles, dtype=fd, device=dev)

        # Active particle state SoA
        self.rx = torch.empty(n_particles, dtype=fd, device=dev)
        self.ry = torch.empty(n_particles, dtype=fd, device=dev)
        self.rz = torch.empty(n_particles, dtype=fd, device=dev)
        self.ux = torch.empty(n_particles, dtype=fd, device=dev)
        self.uy = torch.empty(n_particles, dtype=fd, device=dev)
        self.uz = torch.empty(n_particles, dtype=fd, device=dev)
        self.g = torch.empty(n_particles, dtype=torch.int32, device=dev)
        self.wgt = torch.empty(n_particles, dtype=fd, device=dev)
        self.rng = torch.empty(n_particles, dtype=torch.uint64, device=dev)
        self.alive = torch.empty(n_particles, dtype=torch.int8, device=dev)
        self.last_surf = torch.empty(n_particles, dtype=torch.int32, device=dev)
        self.n_events = torch.empty(n_particles, dtype=torch.int32, device=dev)
        self.all_idx = torch.arange(n_particles, dtype=torch.int32, device=dev)

        # Fission bank SoA (3x capacity matching OpenMC src/eigenvalue.cpp)
        self.fiss_capacity = max(4096, 3 * n_particles) if self.is_eigenvalue else 1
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

    def _seed_rng(self, generation_id: int) -> None:
        """Initialize independent per-particle 64-bit PCG seeds on GPU."""
        grid = (triton.cdiv(self.n_particles, self.block_size),)
        seed_rng_kernel[grid](
            self.rng, self.n_particles, int(self.seed), int(generation_id), BLOCK=self.block_size
        )

    def _init_source(self) -> None:
        ll, ur, only_fiss = _extract_box_source(self.model)
        self._seed_rng(0)
        g = self.geom_ir
        m = self.mgxs_ir
        grid = (triton.cdiv(self.n_particles, self.block_size),)
        init_box_source_kernel[grid](
            self.src_rx, self.src_ry, self.src_rz,
            self.src_ux, self.src_uy, self.src_uz,
            self.src_g, self.src_wgt, self.rng,
            self.n_particles,
            ll[0], ll[1], ll[2], ur[0], ur[1], ur[2],
            1 if only_fiss else 0,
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
            m.xs_fissionable, m.xs_chi_cdf,
            N_GROUPS=m.n_groups,
            MAX_LEVELS=g.max_coord_levels,
            BLOCK=self.block_size,
            USE_FP64=self.use_fp64,
        )

    def _compute_shannon_entropy(self, n_fiss: int) -> float:
        """Compute fission source Shannon entropy H = -sum(p_i log2 p_i) on GPU."""
        if self.entropy_mesh_params is None or n_fiss <= 0:
            return 0.0
        nx, ny, nz, llx, lly, llz, iwx, iwy, iwz, zunb = self.entropy_mesh_params
        rx = self.fiss_rx[:n_fiss]
        ry = self.fiss_ry[:n_fiss]
        ix = torch.floor((rx - llx) * iwx).to(torch.int64)
        iy = torch.floor((ry - lly) * iwy).to(torch.int64)
        if zunb:
            iz = torch.zeros_like(ix)
        else:
            rz = self.fiss_rz[:n_fiss]
            iz = torch.floor((rz - llz) * iwz).to(torch.int64)
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        bins = iz[valid] * (nx * ny) + iy[valid] * nx + ix[valid]
        if bins.numel() == 0:
            return 0.0
        counts = torch.bincount(bins, minlength=nx * ny * nz).to(torch.float64)
        nz_counts = counts[counts > 0]
        p = nz_counts / nz_counts.sum()
        return float((-p * torch.log2(p)).sum().item())

    def _comb_fission_bank(self, n_fiss: int, host_rng: np.random.Generator) -> None:
        """Synchronize fission bank -> source bank using OpenMC Uniform Combing on GPU."""
        if n_fiss <= 0:
            raise RuntimeError("No fission sites were banked in this generation.")
        n_avail = min(n_fiss, self.fiss_capacity)
        teeth_distance = float(n_avail) / float(self.n_particles)
        teeth_offset = float(host_rng.random()) * teeth_distance
        teeth = teeth_offset + torch.arange(
            self.n_particles, dtype=torch.float64, device=self.device
        ) * teeth_distance
        idx = torch.floor(teeth).to(torch.int64).clamp_(0, n_avail - 1)
        self.src_rx.copy_(self.fiss_rx.index_select(0, idx))
        self.src_ry.copy_(self.fiss_ry.index_select(0, idx))
        self.src_rz.copy_(self.fiss_rz.index_select(0, idx))
        self.src_ux.copy_(self.fiss_ux.index_select(0, idx))
        self.src_uy.copy_(self.fiss_uy.index_select(0, idx))
        self.src_uz.copy_(self.fiss_uz.index_select(0, idx))
        self.src_g.copy_(self.fiss_g.index_select(0, idx))
        self.src_wgt.copy_(self.fiss_wgt.index_select(0, idx))

    def _run_generation(self, gen_idx: int, keff: float, score_tallies: bool) -> tuple[np.ndarray, int]:
        """Run one full transport generation (event-based chunked + active compaction)."""
        # Load source bank into active particle arrays
        self.rx.copy_(self.src_rx)
        self.ry.copy_(self.src_ry)
        self.rz.copy_(self.src_rz)
        self.ux.copy_(self.src_ux)
        self.uy.copy_(self.src_uy)
        self.uz.copy_(self.src_uz)
        self.g.copy_(self.src_g)
        self.wgt.copy_(self.src_wgt)
        self.alive.fill_(1)
        self.last_surf.fill_(-1)
        self.n_events.zero_()
        self._seed_rng(gen_idx + 1)

        self.global_batch.zero_()
        self.fiss_count.zero_()
        if score_tallies:
            self.tallies_ir.reset_batch()

        active_idx = self.all_idx
        g = self.geom_ir
        m = self.mgxs_ir
        t = self.tallies_ir
        do_score = bool(score_tallies and t.has_any_tally)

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
                m.xs_total, m.xs_absorption, m.xs_fission, m.xs_nu_fission, m.xs_scatter,
                m.xs_weight_mult, m.xs_fissionable, m.xs_scatter_cdf, m.xs_chi_cdf,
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
            )

            # Compact surviving active particle indices on GPU
            alive_mask = self.alive.index_select(0, active_idx.to(torch.int64)) != 0
            active_idx = active_idx[alive_mask]
            if self.sort_active and active_idx.numel() > self.block_size:
                groups = self.g.index_select(0, active_idx.to(torch.int64))
                order = torch.argsort(groups)
                active_idx = active_idx[order]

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
            MAX_LEVELS=g.max_coord_levels,
            BLOCK=self.block_size,
            USE_FP64=self.use_fp64,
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
        """Trigger Triton JIT compilation for both inactive and active kernels."""
        t0 = time.perf_counter()
        self._init_source()
        self._run_generation(0, 1.0, score_tallies=False)
        if self.tallies_ir.has_any_tally:
            self._run_generation(0, 1.0, score_tallies=True)
            self.tallies_ir.reset_batch()
        self.diag.zero_()
        torch.cuda.synchronize(self.device)
        return time.perf_counter() - t0

    def run(self, output: bool = True, warmup: bool = False) -> Path:
        """Execute the full GPU simulation and write OpenMC statepoint.<N>.h5."""
        warmup_time = 0.0
        if warmup:
            warmup_time = self.warmup_kernels()

        # Reset accumulators & diagnostics cleanly
        self.diag.zero_()
        for spec in self.tallies_ir.specs:
            spec.sum_buf.zero_()
            spec.sum_sq_buf.zero_()
            spec.n_realizations = 0

        torch.cuda.synchronize(self.device)
        t_total0 = time.perf_counter()

        # Initialize initial source
        self._init_source()
        torch.cuda.synchronize(self.device)

        host_rng = np.random.default_rng(self.seed + 987654321)

        keff = 1.0
        k_gen_list: list[float] = []
        entropy_list: list[float] = []

        # global_tallies[:, 0]=last, [:, 1]=sum, [:, 2]=sum_sq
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
            print(
                f" OpenMC GPU Backend (PyTorch+Triton) | Device: {dev_name} | "
                f"Precision: {self.precision} | Chunk: {self.steps_per_chunk} | Block: {self.block_size}"
            )
            if self.is_eigenvalue:
                print(" ====================>     K EIGENVALUE SIMULATION (GPU)     <====================")
                print("  Bat./Gen.      k       Entropy         Average k ")
                print("  =========   ========   ========   ====================")

        for b in range(1, self.n_batches + 1):
            is_active = (b > self.n_inactive)
            torch.cuda.synchronize(self.device)
            tb0 = time.perf_counter()

            # Transport
            tt0 = time.perf_counter()
            gt_vals, n_fiss = self._run_generation(b - 1, keff, score_tallies=is_active)
            torch.cuda.synchronize(self.device)
            time_transport += time.perf_counter() - tt0

            gt_last = gt_vals
            k_col, k_abs, k_tl, leak = float(gt_vals[0]), float(gt_vals[1]), float(gt_vals[2]), float(gt_vals[3])

            if self.is_eigenvalue:
                k_gen_list.append(k_tl)

                # Entropy + fission bank combing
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

            if output and self.is_eigenvalue:
                if is_active and n_realizations > 1:
                    print(f"     {b:4d}/1    {k_tl:7.5f}   {H:8.5f}    {k_mean:7.5f} +/- {k_std:7.5f}")
                else:
                    print(f"     {b:4d}/1    {k_tl:7.5f}   {H:8.5f}")

        # Diagnostics
        diag_cpu = self.diag.detach().cpu().numpy()
        self.lost_particles = int(diag_cpu[0])
        self.max_event_kills = int(diag_cpu[1])

        # Compute combined k-effective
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

        # Write OpenMC-compatible statepoint
        tsp0 = time.perf_counter()
        sp_path = self.cwd / f"statepoint.{self.n_batches}.h5"
        time_sim = time_inactive + time_active
        source_bank = {
            "rx": self.src_rx.detach().cpu().numpy(),
            "ry": self.src_ry.detach().cpu().numpy(),
            "rz": self.src_rz.detach().cpu().numpy(),
            "ux": self.src_ux.detach().cpu().numpy(),
            "uy": self.src_uy.detach().cpu().numpy(),
            "uz": self.src_uz.detach().cpu().numpy(),
            "g": self.src_g.detach().cpu().numpy(),
            "wgt": self.src_wgt.detach().cpu().numpy(),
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
                "precision": self.precision,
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
