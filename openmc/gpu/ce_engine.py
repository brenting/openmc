"""GPU Monte Carlo Continuous-Energy (CE) transport driver (CEGPUSimulation) for OpenMC."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import triton

import openmc
from .ce_kernels import (
    SRC_E_DISCRETE,
    SRC_E_MAXWELL,
    SRC_E_UNIFORM,
    SRC_E_WATT,
    STATE_ACTIVE,
    STATE_COLLIDE,
    ce_advance_kernel,
    ce_collision_kernel,
    ce_comb_fission_bank_kernel,
    ce_comb_slice_kernel,
    ce_init_source_kernel,
    ce_transport_persistent_kernel,
)
from .ce_xs_ir import CompiledCEXS, compile_ce_xs
from .engine import compute_combined_keff
from .geometry_ir import CompiledGeometry, compile_geometry
from .statepoint_writer import write_statepoint
from .tallies_ir import CompiledTallies, compile_tallies
from .weight_windows_ir import (
    CompiledWeightWindows,
    compile_weight_windows,
    prepare_ww_generators,
)


def _extract_ce_source_spec(
    model: openmc.Model,
    geom_ir: CompiledGeometry,
) -> dict[str, Any]:
    """Extract spatial, angular, and continuous energy source specification."""
    src = model.settings.source
    if isinstance(src, (list, tuple)):
        if len(src) != 1:
            raise NotImplementedError("Multiple CE sources are not yet supported on GPU.")
        src = src[0]

    if src is None:
        bbox = model.geometry.bounding_box
        return {
            "ll": tuple(float(x) for x in bbox.lower_left),
            "ur": tuple(float(x) for x in bbox.upper_right),
            "only_fissionable": True,
            "domain_mask": None,
            "e_type": int(SRC_E_WATT),
            "e_p0": 988000.0,
            "e_p1": 2.249e-6,
            "e_vals": np.array([1.0e6], dtype=np.float64),
            "e_cdf": np.array([1.0], dtype=np.float64),
            "angle_mono": False,
            "u": (1.0, 0.0, 0.0),
        }

    space = getattr(src, "space", None)
    constraints = getattr(src, "constraints", None) or {}
    only_fiss = bool(constraints.get("fissionable", False)) or bool(
        getattr(space, "only_fissionable", False)
    )

    if space is None:
        bbox = model.geometry.bounding_box
        ll = tuple(float(x) for x in bbox.lower_left)
        ur = tuple(float(x) for x in bbox.upper_right)
    elif isinstance(space, openmc.stats.Box):
        ll = tuple(float(x) for x in space.lower_left)
        ur = tuple(float(x) for x in space.upper_right)
    elif isinstance(space, openmc.stats.Point):
        pt = tuple(float(x) for x in space.xyz)
        ll, ur = pt, pt
    else:
        raise NotImplementedError(
            f"Source spatial distribution {type(space).__name__} is not yet supported on GPU."
        )

    # Spatial domain constraint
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

    # Energy distribution
    energy = getattr(src, "energy", None)
    e_type = int(SRC_E_WATT)
    e_p0 = 988000.0
    e_p1 = 2.249e-6
    e_vals = np.array([1.0e6], dtype=np.float64)
    e_cdf = np.array([1.0], dtype=np.float64)

    if energy is None:
        pass  # OpenMC default Watt fission spectrum
    elif isinstance(energy, openmc.stats.Discrete):
        xs = np.asarray(energy.x, dtype=np.float64)
        ps = np.maximum(np.asarray(energy.p, dtype=np.float64), 0.0)
        psum = float(ps.sum())
        if psum <= 0.0:
            ps = np.ones_like(xs) / len(xs)
        else:
            ps = ps / psum
        e_type = int(SRC_E_DISCRETE)
        e_vals = xs
        e_cdf = np.cumsum(ps)
        e_cdf[-1] = 1.0
    elif isinstance(energy, openmc.stats.Watt):
        e_type = int(SRC_E_WATT)
        e_p0 = float(energy.a)
        e_p1 = float(energy.b)
    elif isinstance(energy, openmc.stats.Maxwell):
        e_type = int(SRC_E_MAXWELL)
        e_p0 = float(energy.theta)
    elif isinstance(energy, openmc.stats.Uniform):
        e_type = int(SRC_E_UNIFORM)
        e_p0 = float(energy.a)
        e_p1 = float(energy.b)
    else:
        raise NotImplementedError(
            f"Source energy distribution {type(energy).__name__} is not yet supported on GPU."
        )

    # Angle distribution
    angle = getattr(src, "angle", None)
    angle_mono = False
    u_vec = (1.0, 0.0, 0.0)
    if angle is None or isinstance(angle, openmc.stats.Isotropic):
        angle_mono = False
    elif isinstance(angle, openmc.stats.Monodirectional):
        u_arr = np.asarray(angle.reference_uvw, dtype=np.float64)
        un = float(np.linalg.norm(u_arr))
        if un > 0.0:
            u_arr = u_arr / un
        angle_mono = True
        u_vec = (float(u_arr[0]), float(u_arr[1]), float(u_arr[2]))
    else:
        raise NotImplementedError(
            f"Source angle distribution {type(angle).__name__} is not yet supported on GPU."
        )

    return {
        "ll": ll,
        "ur": ur,
        "only_fissionable": only_fiss,
        "domain_mask": domain_mask,
        "e_type": e_type,
        "e_p0": e_p0,
        "e_p1": e_p1,
        "e_vals": e_vals,
        "e_cdf": e_cdf,
        "angle_mono": angle_mono,
        "u": u_vec,
    }


class CEGPUSimulation:
    """Python-native PyTorch + Triton GPU Continuous-Energy Monte Carlo transport engine."""

    def __init__(
        self,
        model: openmc.Model,
        *,
        particles: int | None = None,
        cwd: str | Path = ".",
        transport_mode: str = "persistent",
        block_size: int | None = None,
        blocks_per_sm: int = 4,
        max_surf_steps: int = 16,
        sort_active: bool = False,
        device: str | torch.device = "cuda",
        pid_offset: int = 0,
        source_capacity: int | None = None,
        specialize_kernel: bool = True,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is not available; cannot run OpenMC GPU backend.")

        mode = str(transport_mode).lower().strip()
        if mode == "chunked":
            mode = "event"
        if mode not in ("persistent", "event"):
            raise ValueError(f"Unsupported CE transport_mode '{transport_mode}' (expected 'persistent' or 'event').")

        self.model = model
        self.cwd = Path(cwd)
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.transport_mode = mode
        self._requested_block_size = int(block_size) if block_size is not None else None
        self.blocks_per_sm = max(1, int(blocks_per_sm))
        self.max_surf_steps = int(max_surf_steps)
        self.sort_active = bool(sort_active)
        self.specialize_kernel = bool(specialize_kernel)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.num_sms = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
        self.pid_offset = int(pid_offset)

        self.n_particles = int(particles if particles is not None else model.settings.particles)
        self.source_capacity = max(self.n_particles, int(source_capacity)) if source_capacity is not None else self.n_particles
        self.n_batches = int(model.settings.batches)
        self.run_mode = model.settings.run_mode or "eigenvalue"
        self.is_eigenvalue = self.run_mode == "eigenvalue"
        self.n_inactive = int(model.settings.inactive) if self.is_eigenvalue else 0
        self.gen_per_batch = (
            int(model.settings.generations_per_batch or 1) if self.is_eigenvalue else 1
        )
        self.seed = int(model.settings.seed if model.settings.seed is not None else 1)
        self.survival_biasing = bool(model.settings.survival_biasing)
        self.create_fission_fixed = bool(getattr(model.settings, "create_fission_neutrons", True))
        self.max_particle_events = int(model.settings.max_particle_events or 1_000_000)

        self.trigger_active = bool(getattr(model.settings, "trigger_active", False)) and self.is_eigenvalue
        self.trigger_max_batches = int(getattr(model.settings, "trigger_max_batches", None) or self.n_batches)
        self.trigger_batch_interval = max(
            1, int(getattr(model.settings, "trigger_batch_interval", 1) or 1)
        )
        self.keff_trigger = getattr(model.settings, "keff_trigger", None)

        cutoff_cfg = getattr(model.settings, "cutoff", None) or {}
        self.wgt_cutoff = float(cutoff_cfg.get("weight", 0.25))
        self.wgt_survive = float(cutoff_cfg.get("weight_avg", 1.0))

        t_init0 = time.perf_counter()
        all_t_scores: set[str] = set()
        for t_obj in getattr(model, "tallies", []) or []:
            all_t_scores.update(getattr(t_obj, "scores", []) or [])
        need_hl = "heating-local" in all_t_scores
        need_kf = "kappa-fission" in all_t_scores
        with torch.cuda.device(self.device):
            self.xs_ir: CompiledCEXS = compile_ce_xs(
                model,
                self.device,
                need_heating_local=need_hl,
                need_kappa_fission=need_kf,
            )
            self.geom_ir: CompiledGeometry = compile_geometry(
                model.geometry, self.xs_ir.material_id_to_idx, self.device, torch.float64
            )
            gen_specs, extra_tallies = prepare_ww_generators(model)
            self.tallies_ir: CompiledTallies = compile_tallies(
                model,
                self.geom_ir,
                None,
                self.device,
                torch.float64,
                material_id_to_idx=self.xs_ir.material_id_to_idx,
                extra_tallies=extra_tallies,
            )
            self.ww_ir: CompiledWeightWindows = compile_weight_windows(
                model, gen_specs, self.tallies_ir, self.device
            )
            if self._requested_block_size is None:
                has_ww = bool(self.ww_ir.has_ww or self.ww_ir.generators)
                eff_n = max(self.n_particles * 16, 131_072) if has_ww else self.n_particles
                if eff_n <= self.num_sms * 256:
                    self.block_size = 32
                elif eff_n <= self.num_sms * 512:
                    self.block_size = 64
                else:
                    self.block_size = 128
            else:
                self.block_size = self._requested_block_size
            self.num_warps = max(1, min(4, self.block_size // 32))
            self.src_spec = _extract_ce_source_spec(model, self.geom_ir)

            self._alloc_buffers()
        self.t_init = time.perf_counter() - t_init0

    def _alloc_particle_pool(self, cap: int) -> None:
        dev = self.device
        for attr in (
            "p_rx", "p_ry", "p_rz", "p_ux", "p_uy", "p_uz",
            "p_E", "p_wgt", "p_rng", "p_urr_seed",
            "p_last_surf", "p_events", "p_state", "p_cell", "p_mat", "p_univ",
            "p_sig_t", "p_sig_abs", "p_sig_fiss", "p_sig_nuf", "p_sig_hl", "p_sig_kf",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        self.p_cap = cap
        self.p_rx = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_ry = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_rz = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_ux = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_uy = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_uz = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_E = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_wgt = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_rng = torch.empty(cap, dtype=torch.uint64, device=dev)
        self.p_urr_seed = torch.empty(cap, dtype=torch.uint64, device=dev)
        self.p_last_surf = torch.empty(cap, dtype=torch.int32, device=dev)
        self.p_events = torch.empty(cap, dtype=torch.int32, device=dev)
        self.p_state = torch.empty(cap, dtype=torch.int32, device=dev)
        self.p_cell = torch.empty(cap, dtype=torch.int32, device=dev)
        self.p_mat = torch.empty(cap, dtype=torch.int32, device=dev)
        self.p_univ = torch.empty(cap, dtype=torch.int32, device=dev)
        self.p_sig_t = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_sig_abs = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_sig_fiss = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_sig_nuf = torch.empty(cap, dtype=torch.float64, device=dev)
        self.p_sig_hl = torch.empty(cap if self.xs_ir.has_heating_local else 1, dtype=torch.float64, device=dev)
        self.p_sig_kf = torch.empty(cap if self.xs_ir.has_kappa_fission else 1, dtype=torch.float64, device=dev)

    def _alloc_sec_bank(self, cap: int) -> None:
        dev = self.device
        for attr in (
            "sec_rx", "sec_ry", "sec_rz", "sec_ux", "sec_uy", "sec_uz",
            "sec_E", "sec_wgt", "sec_rng", "sec_last_surf",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        self.sec_cap = cap
        self.sec_rx = torch.empty(cap, dtype=torch.float64, device=dev)
        self.sec_ry = torch.empty(cap, dtype=torch.float64, device=dev)
        self.sec_rz = torch.empty(cap, dtype=torch.float64, device=dev)
        self.sec_ux = torch.empty(cap, dtype=torch.float64, device=dev)
        self.sec_uy = torch.empty(cap, dtype=torch.float64, device=dev)
        self.sec_uz = torch.empty(cap, dtype=torch.float64, device=dev)
        self.sec_E = torch.empty(cap, dtype=torch.float64, device=dev)
        self.sec_wgt = torch.empty(cap, dtype=torch.float64, device=dev)
        self.sec_rng = torch.empty(cap, dtype=torch.uint64, device=dev)
        self.sec_last_surf = torch.empty(cap, dtype=torch.int32, device=dev)
        self.sec_count = torch.zeros(1, dtype=torch.int32, device=dev)

    def _ensure_sec_cap(self, wave_size: int) -> None:
        """Reset secondary bank and grow capacity if the next wave could overflow it."""
        has_ww = bool(self.ww_ir.has_ww or self.ww_ir.generators)
        if has_ww:
            split_factor = max(int(self.ww_ir.max_split), 10)
            needed = max(wave_size * split_factor, 2_097_152)
        else:
            needed = max(2 * wave_size, 262_144)

        if needed > self.sec_cap:
            bytes_per_entry = 76  # 9 * 8B + 1 * 4B
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
            avail_bytes = free_bytes + self.sec_cap * bytes_per_entry
            max_cap = max(self.sec_cap, int(avail_bytes * 0.6 // bytes_per_entry))
            target = min(max(needed, 2 * self.sec_cap), max_cap)
            if target > self.sec_cap:
                self._alloc_sec_bank(target)
                return
        self.sec_count.zero_()

    def _alloc_buffers(self) -> None:
        dev = self.device
        N = self.source_capacity

        # Source bank tensors
        self.src_rx = torch.empty(N, dtype=torch.float64, device=dev)
        self.src_ry = torch.empty(N, dtype=torch.float64, device=dev)
        self.src_rz = torch.empty(N, dtype=torch.float64, device=dev)
        self.src_ux = torch.empty(N, dtype=torch.float64, device=dev)
        self.src_uy = torch.empty(N, dtype=torch.float64, device=dev)
        self.src_uz = torch.empty(N, dtype=torch.float64, device=dev)
        self.src_E = torch.empty(N, dtype=torch.float64, device=dev)
        self.src_wgt = torch.empty(N, dtype=torch.float64, device=dev)
        self.src_rng = torch.empty(N, dtype=torch.uint64, device=dev)
        self.src_last_surf = torch.full((N,), -1, dtype=torch.int32, device=dev)
        self.work_counter = torch.zeros(1, dtype=torch.int32, device=dev)

        self._alloc_particle_pool(max(N, 1024))
        has_ww = bool(self.ww_ir.has_ww or self.ww_ir.generators)
        init_sec_cap = max(32 * N, 2_097_152) if has_ww else max(8 * N, 262_144)
        self._alloc_sec_bank(init_sec_cap)

        # Fission bank (eigenvalue mode)
        fb_cap = max(4 * N, 4096) if self.is_eigenvalue else 16
        self.fb_cap = fb_cap
        self.fb_rx = torch.empty(fb_cap, dtype=torch.float64, device=dev)
        self.fb_ry = torch.empty(fb_cap, dtype=torch.float64, device=dev)
        self.fb_rz = torch.empty(fb_cap, dtype=torch.float64, device=dev)
        self.fb_ux = torch.empty(fb_cap, dtype=torch.float64, device=dev)
        self.fb_uy = torch.empty(fb_cap, dtype=torch.float64, device=dev)
        self.fb_uz = torch.empty(fb_cap, dtype=torch.float64, device=dev)
        self.fb_E = torch.empty(fb_cap, dtype=torch.float64, device=dev)
        self.fb_wgt = torch.empty(fb_cap, dtype=torch.float64, device=dev)
        self.fb_count = torch.zeros(1, dtype=torch.int32, device=dev)

        # Source spec tensors
        dmask = self.src_spec["domain_mask"]
        self.has_domain_mask = dmask is not None
        self.domain_mask = torch.as_tensor(
            dmask if dmask is not None else np.zeros(1, dtype=np.int32),
            dtype=torch.int32,
            device=dev,
        )
        self.src_e_vals = torch.as_tensor(self.src_spec["e_vals"], dtype=torch.float64, device=dev)
        self.src_e_cdf = torch.as_tensor(self.src_spec["e_cdf"], dtype=torch.float64, device=dev)

        self.gt_batch = torch.zeros(4, dtype=torch.float64, device=dev)
        self.lost_count = torch.zeros(1, dtype=torch.int32, device=dev)

    def init_source(
        self,
        *,
        n_particles: int | None = None,
        pid_offset: int | None = None,
        gen_id: int = 0,
    ) -> None:
        g = self.geom_ir
        xs = self.xs_ir
        sp = self.src_spec
        n_p = self.n_particles if n_particles is None else int(n_particles)
        p_off = self.pid_offset if pid_offset is None else int(pid_offset)
        grid = (triton.cdiv(n_p, self.block_size),)
        ce_init_source_kernel[grid](
            n_p, p_off, self.seed, gen_id,
            sp["ll"][0], sp["ll"][1], sp["ll"][2],
            sp["ur"][0], sp["ur"][1], sp["ur"][2],
            sp["only_fissionable"], self.has_domain_mask, self.domain_mask,
            sp["e_type"], sp["e_p0"], sp["e_p1"],
            len(sp["e_vals"]), self.src_e_vals, self.src_e_cdf,
            sp["angle_mono"], sp["u"][0], sp["u"][1], sp["u"][2],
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
            xs.mat_is_fissionable,
            self.src_rx, self.src_ry, self.src_rz,
            self.src_ux, self.src_uy, self.src_uz,
            self.src_E, self.src_wgt, self.src_rng,
            BLOCK_SIZE=self.block_size,
            MAX_LEVELS=g.max_coord_levels,
            INF_DIST=1.0e30,
            SENSE_TOL=1.0e-12,
            COINC_TOL=1.0e-10,
            REL_TOL=1.0e-12,
            HAS_XPLANE=g.has_xplane,
            HAS_YPLANE=g.has_yplane,
            HAS_ZPLANE=g.has_zplane,
            HAS_PLANE=g.has_plane,
            HAS_XCYL=g.has_xcyl,
            HAS_YCYL=g.has_ycyl,
            HAS_ZCYL=g.has_zcyl,
            HAS_SPHERE=g.has_sphere,
            HAS_QUAD=g.has_quad,
            HAS_LATTICE=g.has_lattice,
            HAS_TRANSLATION=g.has_translation,
            HAS_NEIGHBOR_LIST=g.has_neighbor_list,
        )

    def _init_source(self, gen_id: int) -> None:
        self.init_source(n_particles=self.n_particles, pid_offset=self.pid_offset, gen_id=gen_id)

    def _compact_active(self, n_cur: int) -> int:
        """Compact active particles (STATE_ACTIVE) to front of particle pool."""
        idx = torch.nonzero(self.p_state[:n_cur] == int(STATE_ACTIVE), as_tuple=False).squeeze(-1)
        n_new = int(idx.numel())
        if n_new == 0:
            return 0
        if self.sort_active and n_new > self.block_size:
            order = torch.argsort(self.p_E[idx])
            idx = idx[order]
        elif n_new == n_cur:
            return n_new
        self.p_rx[:n_new] = self.p_rx[idx]
        self.p_ry[:n_new] = self.p_ry[idx]
        self.p_rz[:n_new] = self.p_rz[idx]
        self.p_ux[:n_new] = self.p_ux[idx]
        self.p_uy[:n_new] = self.p_uy[idx]
        self.p_uz[:n_new] = self.p_uz[idx]
        self.p_E[:n_new] = self.p_E[idx]
        self.p_wgt[:n_new] = self.p_wgt[idx]
        self.p_rng.view(torch.int64)[:n_new] = self.p_rng.view(torch.int64)[idx]
        self.p_urr_seed.view(torch.int64)[:n_new] = self.p_urr_seed.view(torch.int64)[idx]
        self.p_last_surf[:n_new] = self.p_last_surf[idx]
        self.p_events[:n_new] = self.p_events[idx]
        self.p_state[:n_new] = int(STATE_ACTIVE)
        return n_new

    def _transport_wave_persistent(
        self,
        wave_rx: torch.Tensor,
        wave_ry: torch.Tensor,
        wave_rz: torch.Tensor,
        wave_ux: torch.Tensor,
        wave_uy: torch.Tensor,
        wave_uz: torch.Tensor,
        wave_E: torch.Tensor,
        wave_wgt: torch.Tensor,
        wave_rng: torch.Tensor,
        wave_last_surf: torch.Tensor,
        n_cur: int,
        k_eff: float,
        score_tallies: bool,
    ) -> None:
        """Transport n_cur particles in a single persistent work-stealing kernel launch."""
        if n_cur <= 0:
            return
        g = self.geom_ir
        xs = self.xs_ir
        t = self.tallies_ir
        ww = self.ww_ir
        ww_active_i = 1 if ww.is_active else 0

        self.work_counter.zero_()
        eff_blocks_per_sm = max(
            self.blocks_per_sm, (self.blocks_per_sm * 128) // self.block_size
        )
        n_blocks = min(triton.cdiv(n_cur, self.block_size), self.num_sms * eff_blocks_per_sm)
        refill_thresh = max(1, self.block_size // 2)
        keff_hl = float(k_eff) if self.is_eigenvalue else 1.0
        score_tallies_i = 1 if score_tallies else 0

        ce_transport_persistent_kernel[(n_blocks,)](
            self.work_counter, n_cur,
            wave_rx, wave_ry, wave_rz,
            wave_ux, wave_uy, wave_uz,
            wave_E, wave_wgt, wave_rng, wave_last_surf,
            g.root_universe_idx, g.n_cells, xs.n_materials, g.n_universes, max(1, g.n_surfaces),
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
            keff_hl, score_tallies_i,
            xs.mat_has_macro, xs.mat_e_start, xs.mat_e_count,
            xs.mat_log_e_min, xs.mat_inv_dlog_e, xs.mat_hash_table,
            xs.mat_urr_emin, xs.mat_urr_emax,
            xs.mat_urr_start, xs.mat_urr_count, xs.mat_urr_nuc_idx, xs.mat_urr_density,
            xs.mat_e_grid, xs.mat_xs_total, xs.mat_xs_absorption, xs.mat_xs_fission, xs.mat_xs_nu_fission,
            xs.mat_xs_kappa_fission, xs.mat_xs_hl_901, xs.mat_xs_hl_kfiss,
            xs.mat_nuc_start, xs.mat_nuc_count, xs.mat_kT,
            xs.mat_nuc_idx, xs.mat_nuc_density, xs.mat_nuc_sab_idx, xs.mat_nuc_sab_frac,
            xs.nuc_awr, xs.nuc_kT, xs.nuc_fissionable,
            xs.nuc_e_start, xs.nuc_e_count,
            xs.nuc_log_e_min, xs.nuc_inv_dlog_e, xs.nuc_hash_table,
            xs.nuc_elastic_angle, xs.nuc_rx_start, xs.nuc_rx_count,
            xs.nuc_fiss_rx_start, xs.nuc_fiss_rx_count,
            xs.e_grid, xs.xs_total, xs.xs_elastic, xs.xs_absorption, xs.xs_fission, xs.xs_nu_fission,
            xs.nuc_fiss_q, xs.xs_hl_901, xs.xs_hl_qfiss,
            xs.rx_cm, xs.rx_thresh_idx, xs.rx_xs_start, xs.rx_xs_count,
            xs.rx_prod_start, xs.rx_prod_count, xs.rx_xs_data,
            xs.prod_yield_func, xs.prod_yield_const, xs.prod_dist_start, xs.prod_dist_count,
            xs.pdist_app_func, xs.pdist_type, xs.pdist_idx, xs.pdist_edist_idx,
            xs.func_type, xs.func_interp, xs.func_start, xs.func_count, xs.func_x, xs.func_y,
            xs.ang_e_start, xs.ang_e_count, xs.ang_e,
            xs.ang_tab_start, xs.ang_tab_count, xs.ang_tab_interp,
            xs.ang_mu_x, xs.ang_mu_p, xs.ang_mu_c,
            xs.edist_type, xs.edist_p0, xs.edist_p1, xs.edist_f0, xs.edist_f1, xs.edist_ct_idx,
            xs.ct_e_start, xs.ct_e_count, xs.ct_hist_e, xs.ct_e,
            xs.ct_tab_start, xs.ct_tab_count, xs.ct_tab_interp, xs.ct_tab_ndisc,
            xs.ct_eout, xs.ct_p, xs.ct_c,
            xs.km_e_start, xs.km_e_count, xs.km_hist_e, xs.km_e,
            xs.km_tab_start, xs.km_tab_count, xs.km_tab_interp, xs.km_tab_ndisc,
            xs.km_eout, xs.km_p, xs.km_c, xs.km_r, xs.km_a,
            xs.corr_e_start, xs.corr_e_count, xs.corr_hist_e, xs.corr_e,
            xs.corr_tab_start, xs.corr_tab_count, xs.corr_tab_interp, xs.corr_tab_ndisc,
            xs.corr_eout, xs.corr_p, xs.corr_c,
            xs.corr_mu_start, xs.corr_mu_count, xs.corr_mu_interp,
            xs.corr_mu_x, xs.corr_mu_p, xs.corr_mu_c,
            xs.nbody_n, xs.nbody_mass_ratio, xs.nbody_A, xs.nbody_Q,
            xs.sab_e_max, xs.sab_e_start, xs.sab_e_count, xs.sab_n_eout, xs.sab_n_mu,
            xs.sab_skewed, xs.sab_eout_offset, xs.sab_mu_offset, xs.sab_cont_idx,
            xs.sab_e_in, xs.sab_xs, xs.sab_e_out, xs.sab_mu_out,
            xs.sab_c_e_start, xs.sab_c_e_count, xs.sab_c_e_in,
            xs.sab_c_tab_start, xs.sab_c_tab_count,
            xs.sab_c_tab_mu_start, xs.sab_c_tab_nmu,
            xs.sab_c_eout, xs.sab_c_p, xs.sab_c_c, xs.sab_c_mu,
            xs.sab_el_type, xs.sab_el_start, xs.sab_el_count,
            xs.sab_el_bound, xs.sab_el_dw, xs.sab_el_e, xs.sab_el_s,
            xs.nuc_urr_idx,
            xs.urr_e_start, xs.urr_e_count, xs.urr_n_cdf, xs.urr_interp, xs.urr_mult_smooth,
            xs.urr_e_min, xs.urr_e_max, xs.urr_tab_offset,
            xs.urr_inel_thresh, xs.urr_inel_start, xs.urr_inel_count,
            xs.urr_energy, xs.urr_cdf, xs.urr_el, xs.urr_fiss, xs.urr_ng, xs.urr_inel_xs,
            float(k_eff), self.gt_batch, self.lost_count, self.max_particle_events,
            self.fb_rx, self.fb_ry, self.fb_rz,
            self.fb_ux, self.fb_uy, self.fb_uz,
            self.fb_E, self.fb_wgt, self.fb_count, self.fb_cap,
            t.n_tallies,
            t.tally_est, t.tally_buf_offset, t.tally_n_vals, t.tally_stripes,
            t.tally_n_scores, t.tally_score_start, t.tally_score_codes,
            t.tally_mesh_idx, t.tally_mesh_stride, t.tally_mesh_type,
            t.tally_ce_e_idx, t.tally_energy_stride, t.tally_efunc_idx,
            t.tally_pfilt_bin, t.tally_pfilt_stride,
            t.tally_cell_idx, t.tally_cell_stride,
            t.tally_mat_idx, t.tally_mat_stride,
            t.tally_univ_idx, t.tally_univ_stride,
            t.tally_surf_idx, t.tally_surf_stride,
            t.ce_efilt_start, t.ce_efilt_count, t.ce_efilt_edges,
            t.efunc_start, t.efunc_count, t.efunc_interp, t.efunc_e, t.efunc_y,
            t.cell_lut, t.mat_lut, t.univ_lut, t.surf_lut,
            t.mesh_nx, t.mesh_ny, t.mesh_nz,
            t.mesh_llx, t.mesh_lly, t.mesh_llz,
            t.mesh_urx, t.mesh_ury, t.mesh_urz,
            t.mesh_wx, t.mesh_wy, t.mesh_wz,
            t.mesh_inv_wx, t.mesh_inv_wy, t.mesh_inv_wz, t.mesh_z_unbounded,
            t.cyl_nr, t.cyl_nphi, t.cyl_nz,
            t.cyl_ox, t.cyl_oy, t.cyl_oz,
            t.cyl_r_start, t.cyl_phi_start, t.cyl_z_start,
            t.cyl_r_grid, t.cyl_phi_grid, t.cyl_z_grid,
            t.batch_buf,
            ww_active_i,
            ww.n_mesh, ww.n_ebins,
            ww.reg_nx, ww.reg_ny, ww.reg_nz,
            ww.reg_llx, ww.reg_lly, ww.reg_llz,
            ww.reg_inv_wx, ww.reg_inv_wy, ww.reg_inv_wz,
            ww.cyl_nr, ww.cyl_nphi, ww.cyl_nz,
            ww.cyl_ox, ww.cyl_oy, ww.cyl_oz,
            ww.cyl_r_grid, ww.cyl_phi_grid, ww.cyl_z_grid,
            ww.e_bounds, ww.lower_bounds, ww.upper_bounds,
            ww.survival_ratio, ww.max_split, ww.weight_cutoff,
            self.sec_rx, self.sec_ry, self.sec_rz,
            self.sec_ux, self.sec_uy, self.sec_uz,
            self.sec_E, self.sec_wgt, self.sec_rng, self.sec_last_surf,
            self.sec_count, self.sec_cap,
            self.wgt_cutoff, self.wgt_survive,
            BLOCK_SIZE=self.block_size,
            REFILL_THRESH=refill_thresh,
            MAX_LEVELS=(g.max_coord_levels if self.specialize_kernel else max(4, g.max_coord_levels)),
            INF_DIST=1.0e30,
            SENSE_TOL=1.0e-12,
            COINC_TOL=1.0e-10,
            REL_TOL=1.0e-12,
            IS_EIGENVALUE=self.is_eigenvalue,
            CREATE_FISSION_FIXED=(not self.is_eigenvalue) and self.create_fission_fixed,
            SURVIVAL_BIASING=self.survival_biasing,
            HAS_TALLIES=t.has_any_tally,
            HAS_COLLISION_TALLIES=t.has_collision_tally,
            HAS_SURFACE_TALLIES=t.has_surface_tally,
            HAS_REG_MESH=t.has_mesh_tally,
            HAS_CYL_MESH=t.has_cyl_mesh_tally,
            HAS_EFUNC=t.has_efunc_filter,
            HAS_HEATING_LOCAL=(xs.has_heating_local and t.has_heating_local_tally),
            HAS_KAPPA_FISSION=(xs.has_kappa_fission and t.has_kappa_fission_tally),
            HAS_MAT_MACRO=(xs.has_mat_macro if self.specialize_kernel else True),
            HAS_SAB=(xs.has_sab if self.specialize_kernel else True),
            HAS_SAB_CONT=(xs.has_sab_cont if self.specialize_kernel else True),
            HAS_SAB_EL=(xs.has_sab_el if self.specialize_kernel else True),
            HAS_URR=(xs.has_urr if self.specialize_kernel else True),
            HAS_FISSION=(xs.has_fission if self.specialize_kernel else True),
            HAS_KM=(xs.has_km if self.specialize_kernel else True),
            HAS_CORR=(xs.has_corr if self.specialize_kernel else True),
            HAS_NBODY=(xs.has_nbody if self.specialize_kernel else True),
            HAS_WW=ww.has_ww,
            WW_MESH_TYPE=ww.mesh_type,
            WW_REG_ZUNB=ww.reg_z_unbounded,
            HAS_XPLANE=(g.has_xplane if self.specialize_kernel else True),
            HAS_YPLANE=(g.has_yplane if self.specialize_kernel else True),
            HAS_ZPLANE=(g.has_zplane if self.specialize_kernel else True),
            HAS_PLANE=(g.has_plane if self.specialize_kernel else True),
            HAS_XCYL=(g.has_xcyl if self.specialize_kernel else True),
            HAS_YCYL=(g.has_ycyl if self.specialize_kernel else True),
            HAS_ZCYL=(g.has_zcyl if self.specialize_kernel else True),
            HAS_SPHERE=(g.has_sphere if self.specialize_kernel else True),
            HAS_QUAD=(g.has_quad if self.specialize_kernel else True),
            HAS_WHITE_BC=(g.has_white_bc if self.specialize_kernel else True),
            HAS_LATTICE=(g.has_lattice if self.specialize_kernel else True),
            HAS_TRANSLATION=(g.has_translation if self.specialize_kernel else True),
            HAS_NEIGHBOR_LIST=(g.has_neighbor_list if self.specialize_kernel else True),
            num_warps=self.num_warps,
            num_stages=1,
        )

    def _transport_wave(self, n_cur: int, k_eff: float, score_tallies: bool) -> None:
        """Transport all n_cur particles in the current wave (event-based mode)."""
        g = self.geom_ir
        xs = self.xs_ir
        t = self.tallies_ir
        ww = self.ww_ir
        ww_active_i = 1 if ww.is_active else 0
        keff_hl = float(k_eff) if self.is_eigenvalue else 1.0
        score_tallies_i = 1 if score_tallies else 0

        while n_cur > 0:
            grid_adv = (triton.cdiv(n_cur, self.block_size),)
            ce_advance_kernel[grid_adv](
                n_cur,
                self.p_rx, self.p_ry, self.p_rz,
                self.p_ux, self.p_uy, self.p_uz,
                self.p_E, self.p_wgt, self.p_rng, self.p_urr_seed,
                self.p_last_surf, self.p_events,
                self.p_state, self.p_cell, self.p_mat, self.p_univ,
                self.p_sig_t, self.p_sig_abs, self.p_sig_fiss, self.p_sig_nuf, self.p_sig_hl, self.p_sig_kf,
                g.root_universe_idx, g.n_cells, xs.n_materials, g.n_universes, max(1, g.n_surfaces),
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
                keff_hl, score_tallies_i,
                xs.mat_has_macro, xs.mat_e_start, xs.mat_e_count,
                xs.mat_log_e_min, xs.mat_inv_dlog_e, xs.mat_hash_table,
                xs.mat_urr_emin, xs.mat_urr_emax,
                xs.mat_urr_start, xs.mat_urr_count, xs.mat_urr_nuc_idx, xs.mat_urr_density,
                xs.mat_e_grid, xs.mat_xs_total, xs.mat_xs_absorption, xs.mat_xs_fission, xs.mat_xs_nu_fission,
                xs.mat_xs_kappa_fission, xs.mat_xs_hl_901, xs.mat_xs_hl_kfiss,
                xs.mat_nuc_start, xs.mat_nuc_count,
                xs.mat_nuc_idx, xs.mat_nuc_density, xs.mat_nuc_sab_idx, xs.mat_nuc_sab_frac,
                xs.nuc_e_start, xs.nuc_e_count,
                xs.nuc_log_e_min, xs.nuc_inv_dlog_e, xs.nuc_hash_table,
                xs.e_grid, xs.xs_total, xs.xs_elastic, xs.xs_absorption, xs.xs_fission, xs.xs_nu_fission,
                xs.nuc_fiss_q, xs.xs_hl_901, xs.xs_hl_qfiss,
                xs.sab_e_max, xs.sab_e_start, xs.sab_e_count, xs.sab_e_in, xs.sab_xs,
                xs.sab_el_type, xs.sab_el_start, xs.sab_el_count,
                xs.sab_el_bound, xs.sab_el_dw, xs.sab_el_e, xs.sab_el_s,
                xs.nuc_urr_idx,
                xs.urr_e_start, xs.urr_e_count, xs.urr_n_cdf, xs.urr_interp, xs.urr_mult_smooth,
                xs.urr_e_min, xs.urr_e_max, xs.urr_tab_offset,
                xs.urr_inel_thresh, xs.urr_inel_start, xs.urr_inel_count,
                xs.urr_energy, xs.urr_cdf, xs.urr_el, xs.urr_fiss, xs.urr_ng, xs.urr_inel_xs,
                self.gt_batch, self.lost_count, self.max_particle_events,
                t.n_tallies,
                t.tally_est, t.tally_buf_offset, t.tally_n_vals, t.tally_stripes,
                t.tally_n_scores, t.tally_score_start, t.tally_score_codes,
                t.tally_mesh_idx, t.tally_mesh_stride, t.tally_mesh_type,
                t.tally_ce_e_idx, t.tally_energy_stride, t.tally_efunc_idx,
                t.tally_pfilt_bin, t.tally_pfilt_stride,
                t.tally_cell_idx, t.tally_cell_stride,
                t.tally_mat_idx, t.tally_mat_stride,
                t.tally_univ_idx, t.tally_univ_stride,
                t.tally_surf_idx, t.tally_surf_stride,
                t.ce_efilt_start, t.ce_efilt_count, t.ce_efilt_edges,
                t.efunc_start, t.efunc_count, t.efunc_interp, t.efunc_e, t.efunc_y,
                t.cell_lut, t.mat_lut, t.univ_lut, t.surf_lut,
                t.mesh_nx, t.mesh_ny, t.mesh_nz,
                t.mesh_llx, t.mesh_lly, t.mesh_llz,
                t.mesh_urx, t.mesh_ury, t.mesh_urz,
                t.mesh_wx, t.mesh_wy, t.mesh_wz,
                t.mesh_inv_wx, t.mesh_inv_wy, t.mesh_inv_wz, t.mesh_z_unbounded,
                t.cyl_nr, t.cyl_nphi, t.cyl_nz,
                t.cyl_ox, t.cyl_oy, t.cyl_oz,
                t.cyl_r_start, t.cyl_phi_start, t.cyl_z_start,
                t.cyl_r_grid, t.cyl_phi_grid, t.cyl_z_grid,
                t.batch_buf,
                ww_active_i,
                ww.n_mesh, ww.n_ebins,
                ww.reg_nx, ww.reg_ny, ww.reg_nz,
                ww.reg_llx, ww.reg_lly, ww.reg_llz,
                ww.reg_inv_wx, ww.reg_inv_wy, ww.reg_inv_wz,
                ww.cyl_nr, ww.cyl_nphi, ww.cyl_nz,
                ww.cyl_ox, ww.cyl_oy, ww.cyl_oz,
                ww.cyl_r_grid, ww.cyl_phi_grid, ww.cyl_z_grid,
                ww.e_bounds, ww.lower_bounds, ww.upper_bounds,
                ww.survival_ratio, ww.max_split, ww.weight_cutoff,
                self.sec_rx, self.sec_ry, self.sec_rz,
                self.sec_ux, self.sec_uy, self.sec_uz,
                self.sec_E, self.sec_wgt, self.sec_rng, self.sec_last_surf,
                self.sec_count, self.sec_cap,
                BLOCK_SIZE=self.block_size,
                MAX_SURF_STEPS=self.max_surf_steps,
                MAX_LEVELS=(g.max_coord_levels if self.specialize_kernel else max(4, g.max_coord_levels)),
                INF_DIST=1.0e30,
                SENSE_TOL=1.0e-12,
                COINC_TOL=1.0e-10,
                REL_TOL=1.0e-12,
                IS_EIGENVALUE=self.is_eigenvalue,
                HAS_TALLIES=t.has_any_tally,
                HAS_SURFACE_TALLIES=t.has_surface_tally,
                HAS_REG_MESH=t.has_mesh_tally,
                HAS_CYL_MESH=t.has_cyl_mesh_tally,
                HAS_EFUNC=t.has_efunc_filter,
                HAS_MAT_MACRO=(xs.has_mat_macro if self.specialize_kernel else True),
                HAS_SAB=(xs.has_sab if self.specialize_kernel else True),
                HAS_SAB_EL=(xs.has_sab_el if self.specialize_kernel else True),
                HAS_URR=(xs.has_urr if self.specialize_kernel else True),
                HAS_HEATING_LOCAL=(xs.has_heating_local and t.has_heating_local_tally),
                HAS_KAPPA_FISSION=(xs.has_kappa_fission and t.has_kappa_fission_tally),
                HAS_WW=ww.has_ww,
                WW_MESH_TYPE=ww.mesh_type,
                WW_REG_ZUNB=ww.reg_z_unbounded,
                HAS_XPLANE=(g.has_xplane if self.specialize_kernel else True),
                HAS_YPLANE=(g.has_yplane if self.specialize_kernel else True),
                HAS_ZPLANE=(g.has_zplane if self.specialize_kernel else True),
                HAS_PLANE=(g.has_plane if self.specialize_kernel else True),
                HAS_XCYL=(g.has_xcyl if self.specialize_kernel else True),
                HAS_YCYL=(g.has_ycyl if self.specialize_kernel else True),
                HAS_ZCYL=(g.has_zcyl if self.specialize_kernel else True),
                HAS_SPHERE=(g.has_sphere if self.specialize_kernel else True),
                HAS_QUAD=(g.has_quad if self.specialize_kernel else True),
                HAS_WHITE_BC=(g.has_white_bc if self.specialize_kernel else True),
                HAS_LATTICE=(g.has_lattice if self.specialize_kernel else True),
                HAS_TRANSLATION=(g.has_translation if self.specialize_kernel else True),
                HAS_NEIGHBOR_LIST=(g.has_neighbor_list if self.specialize_kernel else True),
                num_warps=self.num_warps,
                num_stages=1,
            )

            # Dispatch compacted colliding particles to collision physics kernel
            col_idx = torch.nonzero(self.p_state[:n_cur] == int(STATE_COLLIDE), as_tuple=False).squeeze(-1).to(torch.int32)
            n_col = int(col_idx.numel())
            if n_col > 0:
                grid_col = (triton.cdiv(n_col, self.block_size),)
                ce_collision_kernel[grid_col](
                    n_col, col_idx,
                    self.p_rx, self.p_ry, self.p_rz,
                    self.p_ux, self.p_uy, self.p_uz,
                    self.p_E, self.p_wgt, self.p_rng, self.p_urr_seed,
                    self.p_last_surf, self.p_state, self.p_cell, self.p_mat, self.p_univ,
                    self.p_sig_t, self.p_sig_abs, self.p_sig_fiss, self.p_sig_nuf, self.p_sig_hl, self.p_sig_kf,
                    xs.mat_nuc_start, xs.mat_nuc_count, xs.mat_kT,
                    xs.mat_nuc_idx, xs.mat_nuc_density, xs.mat_nuc_sab_idx, xs.mat_nuc_sab_frac,
                    xs.nuc_awr, xs.nuc_kT, xs.nuc_fissionable,
                    xs.nuc_e_start, xs.nuc_e_count,
                    xs.nuc_log_e_min, xs.nuc_inv_dlog_e, xs.nuc_hash_table,
                    xs.nuc_elastic_angle, xs.nuc_rx_start, xs.nuc_rx_count,
                    xs.nuc_fiss_rx_start, xs.nuc_fiss_rx_count,
                    xs.e_grid, xs.xs_total, xs.xs_elastic, xs.xs_absorption, xs.xs_fission, xs.xs_nu_fission,
                    xs.rx_cm, xs.rx_thresh_idx, xs.rx_xs_start, xs.rx_xs_count,
                    xs.rx_prod_start, xs.rx_prod_count, xs.rx_xs_data,
                    xs.prod_yield_func, xs.prod_yield_const, xs.prod_dist_start, xs.prod_dist_count,
                    xs.pdist_app_func, xs.pdist_type, xs.pdist_idx, xs.pdist_edist_idx,
                    xs.func_type, xs.func_interp, xs.func_start, xs.func_count, xs.func_x, xs.func_y,
                    xs.ang_e_start, xs.ang_e_count, xs.ang_e,
                    xs.ang_tab_start, xs.ang_tab_count, xs.ang_tab_interp,
                    xs.ang_mu_x, xs.ang_mu_p, xs.ang_mu_c,
                    xs.edist_type, xs.edist_p0, xs.edist_p1, xs.edist_f0, xs.edist_f1, xs.edist_ct_idx,
                    xs.ct_e_start, xs.ct_e_count, xs.ct_hist_e, xs.ct_e,
                    xs.ct_tab_start, xs.ct_tab_count, xs.ct_tab_interp, xs.ct_tab_ndisc,
                    xs.ct_eout, xs.ct_p, xs.ct_c,
                    xs.km_e_start, xs.km_e_count, xs.km_hist_e, xs.km_e,
                    xs.km_tab_start, xs.km_tab_count, xs.km_tab_interp, xs.km_tab_ndisc,
                    xs.km_eout, xs.km_p, xs.km_c, xs.km_r, xs.km_a,
                    xs.corr_e_start, xs.corr_e_count, xs.corr_hist_e, xs.corr_e,
                    xs.corr_tab_start, xs.corr_tab_count, xs.corr_tab_interp, xs.corr_tab_ndisc,
                    xs.corr_eout, xs.corr_p, xs.corr_c,
                    xs.corr_mu_start, xs.corr_mu_count, xs.corr_mu_interp,
                    xs.corr_mu_x, xs.corr_mu_p, xs.corr_mu_c,
                    xs.nbody_n, xs.nbody_mass_ratio, xs.nbody_A, xs.nbody_Q,
                    xs.sab_e_max, xs.sab_e_start, xs.sab_e_count, xs.sab_n_eout, xs.sab_n_mu,
                    xs.sab_skewed, xs.sab_eout_offset, xs.sab_mu_offset, xs.sab_cont_idx,
                    xs.sab_e_in, xs.sab_xs, xs.sab_e_out, xs.sab_mu_out,
                    xs.sab_c_e_start, xs.sab_c_e_count, xs.sab_c_e_in,
                    xs.sab_c_tab_start, xs.sab_c_tab_count,
                    xs.sab_c_tab_mu_start, xs.sab_c_tab_nmu,
                    xs.sab_c_eout, xs.sab_c_p, xs.sab_c_c, xs.sab_c_mu,
                    xs.sab_el_type, xs.sab_el_start, xs.sab_el_count,
                    xs.sab_el_bound, xs.sab_el_dw, xs.sab_el_e, xs.sab_el_s,
                    xs.nuc_urr_idx,
                    xs.urr_e_start, xs.urr_e_count, xs.urr_n_cdf, xs.urr_interp, xs.urr_mult_smooth,
                    xs.urr_e_min, xs.urr_e_max, xs.urr_tab_offset,
                    xs.urr_inel_thresh, xs.urr_inel_start, xs.urr_inel_count,
                    xs.urr_energy, xs.urr_cdf, xs.urr_el, xs.urr_fiss, xs.urr_ng, xs.urr_inel_xs,
                    float(k_eff), score_tallies_i, self.gt_batch,
                    self.fb_rx, self.fb_ry, self.fb_rz,
                    self.fb_ux, self.fb_uy, self.fb_uz,
                    self.fb_E, self.fb_wgt, self.fb_count, self.fb_cap,
                    g.n_cells, xs.n_materials, g.n_universes, t.n_tallies,
                    t.tally_est, t.tally_buf_offset, t.tally_n_vals, t.tally_stripes,
                    t.tally_n_scores, t.tally_score_start, t.tally_score_codes,
                    t.tally_mesh_idx, t.tally_mesh_stride, t.tally_mesh_type,
                    t.tally_ce_e_idx, t.tally_energy_stride, t.tally_efunc_idx,
                    t.tally_pfilt_bin, t.tally_pfilt_stride,
                    t.tally_cell_idx, t.tally_cell_stride,
                    t.tally_mat_idx, t.tally_mat_stride,
                    t.tally_univ_idx, t.tally_univ_stride,
                    t.ce_efilt_start, t.ce_efilt_count, t.ce_efilt_edges,
                    t.efunc_start, t.efunc_count, t.efunc_interp, t.efunc_e, t.efunc_y,
                    t.cell_lut, t.mat_lut, t.univ_lut,
                    t.mesh_nx, t.mesh_ny, t.mesh_nz,
                    t.mesh_llx, t.mesh_lly, t.mesh_llz,
                    t.mesh_urx, t.mesh_ury, t.mesh_urz,
                    t.mesh_wx, t.mesh_wy, t.mesh_wz,
                    t.mesh_inv_wx, t.mesh_inv_wy, t.mesh_inv_wz, t.mesh_z_unbounded,
                    t.cyl_nr, t.cyl_nphi, t.cyl_nz,
                    t.cyl_ox, t.cyl_oy, t.cyl_oz,
                    t.cyl_r_start, t.cyl_phi_start, t.cyl_z_start,
                    t.cyl_r_grid, t.cyl_phi_grid, t.cyl_z_grid,
                    t.batch_buf,
                    ww_active_i,
                    ww.n_mesh, ww.n_ebins,
                    ww.reg_nx, ww.reg_ny, ww.reg_nz,
                    ww.reg_llx, ww.reg_lly, ww.reg_llz,
                    ww.reg_inv_wx, ww.reg_inv_wy, ww.reg_inv_wz,
                    ww.cyl_nr, ww.cyl_nphi, ww.cyl_nz,
                    ww.cyl_ox, ww.cyl_oy, ww.cyl_oz,
                    ww.cyl_r_grid, ww.cyl_phi_grid, ww.cyl_z_grid,
                    ww.e_bounds, ww.lower_bounds, ww.upper_bounds,
                    ww.survival_ratio, ww.max_split, ww.weight_cutoff,
                    self.sec_rx, self.sec_ry, self.sec_rz,
                    self.sec_ux, self.sec_uy, self.sec_uz,
                    self.sec_E, self.sec_wgt, self.sec_rng, self.sec_last_surf,
                    self.sec_count, self.sec_cap,
                    self.wgt_cutoff, self.wgt_survive,
                    BLOCK_SIZE=self.block_size,
                    INF_DIST=1.0e30,
                    IS_EIGENVALUE=self.is_eigenvalue,
                    CREATE_FISSION_FIXED=(not self.is_eigenvalue) and self.create_fission_fixed,
                    SURVIVAL_BIASING=self.survival_biasing,
                    HAS_COLLISION_TALLIES=t.has_collision_tally,
                    HAS_REG_MESH=t.has_mesh_tally,
                    HAS_CYL_MESH=t.has_cyl_mesh_tally,
                    HAS_EFUNC=t.has_efunc_filter,
                    HAS_HEATING_LOCAL=(xs.has_heating_local and t.has_heating_local_tally),
                    HAS_KAPPA_FISSION=(xs.has_kappa_fission and t.has_kappa_fission_tally),
                    HAS_SAB=(xs.has_sab if self.specialize_kernel else True),
                    HAS_SAB_CONT=(xs.has_sab_cont if self.specialize_kernel else True),
                    HAS_SAB_EL=(xs.has_sab_el if self.specialize_kernel else True),
                    HAS_URR=(xs.has_urr if self.specialize_kernel else True),
                    HAS_FISSION=(xs.has_fission if self.specialize_kernel else True),
                    HAS_KM=(xs.has_km if self.specialize_kernel else True),
                    HAS_CORR=(xs.has_corr if self.specialize_kernel else True),
                    HAS_NBODY=(xs.has_nbody if self.specialize_kernel else True),
                    HAS_WW=ww.has_ww,
                    WW_MESH_TYPE=ww.mesh_type,
                    WW_REG_ZUNB=ww.reg_z_unbounded,
                    num_warps=self.num_warps,
                    num_stages=1,
                )

            # Compact active pool
            n_cur = self._compact_active(n_cur)

    def run_batch_async(
        self,
        gen_id: int,
        k_eff: float,
        score_tallies: bool,
        *,
        n_particles: int | None = None,
        reset_tallies: bool = True,
    ) -> tuple[int, list[int]]:
        """Execute one generation (including secondary waves), leaving gt_batch/tallies on GPU."""
        N = self.n_particles if n_particles is None else int(n_particles)
        self.gt_batch.zero_()
        self.fb_count.zero_()
        self._ensure_sec_cap(N)
        do_tallies = score_tallies or bool(self.ww_ir.generators)
        if do_tallies and reset_tallies:
            self.tallies_ir.reset_batch()
        if self.transport_mode == "persistent":
            # Primary wave reads directly from source bank with zero copy
            self._transport_wave_persistent(
                self.src_rx, self.src_ry, self.src_rz,
                self.src_ux, self.src_uy, self.src_uz,
                self.src_E, self.src_wgt, self.src_rng, self.src_last_surf,
                N, k_eff, do_tallies,
            )
        else:
            if N > self.p_cap:
                self._alloc_particle_pool(N)
            self.p_rx[:N].copy_(self.src_rx[:N])
            self.p_ry[:N].copy_(self.src_ry[:N])
            self.p_rz[:N].copy_(self.src_rz[:N])
            self.p_ux[:N].copy_(self.src_ux[:N])
            self.p_uy[:N].copy_(self.src_uy[:N])
            self.p_uz[:N].copy_(self.src_uz[:N])
            self.p_E[:N].copy_(self.src_E[:N])
            self.p_wgt[:N].copy_(self.src_wgt[:N])
            self.p_rng[:N].copy_(self.src_rng[:N])
            torch.bitwise_xor(
                self.src_rng.view(torch.int64)[:N],
                0x5A17D2E493B8F10D,
                out=self.p_urr_seed.view(torch.int64)[:N],
            )
            self.p_last_surf[:N].fill_(-1)
            self.p_events[:N].zero_()
            self.p_state[:N].fill_(int(STATE_ACTIVE))
            self._transport_wave(N, k_eff, do_tallies)

        # Drain secondary waves (WW splits + (n,2n) + fixed-source fission)
        wave_sizes: list[int] = []
        n_sec = int(self.sec_count.item())
        while n_sec > 0:
            if n_sec > self.sec_cap:
                raise RuntimeError(
                    f"Secondary particle bank overflow ({n_sec} > {self.sec_cap}). "
                    "Reduce weight-window max_split or increase bank capacity."
                )
            wave_sizes.append(n_sec)
            if n_sec > self.p_cap:
                self._alloc_particle_pool(max(n_sec, 2 * self.p_cap))
            self.p_rx[:n_sec].copy_(self.sec_rx[:n_sec])
            self.p_ry[:n_sec].copy_(self.sec_ry[:n_sec])
            self.p_rz[:n_sec].copy_(self.sec_rz[:n_sec])
            self.p_ux[:n_sec].copy_(self.sec_ux[:n_sec])
            self.p_uy[:n_sec].copy_(self.sec_uy[:n_sec])
            self.p_uz[:n_sec].copy_(self.sec_uz[:n_sec])
            self.p_E[:n_sec].copy_(self.sec_E[:n_sec])
            self.p_wgt[:n_sec].copy_(self.sec_wgt[:n_sec])
            self.p_rng[:n_sec].copy_(self.sec_rng[:n_sec])
            self.p_last_surf[:n_sec].copy_(self.sec_last_surf[:n_sec])

            if self.transport_mode != "persistent":
                torch.bitwise_xor(
                    self.sec_rng.view(torch.int64)[:n_sec],
                    0x5A17D2E493B8F10D,
                    out=self.p_urr_seed.view(torch.int64)[:n_sec],
                )
                self.p_events[:n_sec].zero_()
                self.p_state[:n_sec].fill_(int(STATE_ACTIVE))

            # Reset secondary bank for the next wave (grow capacity to absorb splitting)
            self._ensure_sec_cap(n_sec)

            if self.transport_mode == "persistent":
                self._transport_wave_persistent(
                    self.p_rx, self.p_ry, self.p_rz,
                    self.p_ux, self.p_uy, self.p_uz,
                    self.p_E, self.p_wgt, self.p_rng, self.p_last_surf,
                    n_sec, k_eff, do_tallies,
                )
            else:
                self._transport_wave(n_sec, k_eff, do_tallies)
            n_sec = int(self.sec_count.item())

        n_fiss = int(self.fb_count.item()) if self.is_eigenvalue else 0
        return n_fiss, wave_sizes

    def _run_batch(
        self,
        gen_id: int,
        k_eff: float,
        score_tallies: bool,
        *,
        reset_tallies: bool = True,
    ) -> tuple[np.ndarray, int, list[int]]:
        """Execute one generation including wave-based secondary bank draining."""
        n_fiss, wave_sizes = self.run_batch_async(
            gen_id, k_eff, score_tallies, reset_tallies=reset_tallies
        )
        gt = self.gt_batch.detach().cpu().numpy() / float(self.n_particles)
        return gt, n_fiss, wave_sizes

    def warmup_kernels(self) -> float:
        """Warm up Triton JIT kernels before timing."""
        t0 = time.perf_counter()
        with torch.cuda.device(self.device):
            self._init_source(gen_id=999_999)
            self._run_batch(gen_id=999_999, k_eff=1.0, score_tallies=self.tallies_ir.has_any_tally)
            self.tallies_ir.reset_batch()
            self.lost_count.zero_()
            torch.cuda.synchronize(self.device)
        return time.perf_counter() - t0

    def comb_slice_from_bank(
        self,
        *,
        n_avail: int,
        n_dst: int,
        teeth_offset: float,
        teeth_distance: float,
        global_dst_start: int,
        bank_prefix_start: int,
        dst_write_offset: int,
        gen_id: int,
        dst_buffers: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        """Comb a contiguous slice of global Uniform Combing teeth from this worker's fission bank."""
        if n_dst <= 0:
            return
        if dst_buffers is None:
            o_rx, o_ry, o_rz = self.src_rx, self.src_ry, self.src_rz
            o_ux, o_uy, o_uz = self.src_ux, self.src_uy, self.src_uz
            o_E, o_wgt, o_rng = self.src_E, self.src_wgt, self.src_rng
        else:
            o_rx, o_ry, o_rz, o_ux, o_uy, o_uz, o_E, o_wgt, o_rng = dst_buffers
        grid = (triton.cdiv(n_dst, self.block_size),)
        ce_comb_slice_kernel[grid](
            int(n_avail), int(n_dst), float(teeth_offset), float(teeth_distance),
            int(global_dst_start), int(bank_prefix_start), int(dst_write_offset),
            int(self.pid_offset), int(self.seed), int(gen_id),
            self.fb_rx, self.fb_ry, self.fb_rz,
            self.fb_ux, self.fb_uy, self.fb_uz,
            self.fb_E,
            o_rx, o_ry, o_rz,
            o_ux, o_uy, o_uz,
            o_E, o_wgt, o_rng,
            BLOCK_SIZE=self.block_size,
        )

    def compute_entropy_counts(self, n_particles: int | None = None) -> torch.Tensor | None:
        """Return GPU int64 histogram of source bank positions on entropy_mesh (or None)."""
        em = self.model.settings.entropy_mesh
        if em is None or not isinstance(em, openmc.RegularMesh):
            return None
        n_p = self.n_particles if n_particles is None else int(n_particles)
        ll = em.lower_left
        ur = em.upper_right
        dim = em.dimension
        rx = self.src_rx[:n_p]
        ry = self.src_ry[:n_p]
        ix = torch.floor((rx - float(ll[0])) / float(ur[0] - ll[0]) * int(dim[0])).to(torch.int64)
        iy = torch.floor((ry - float(ll[1])) / float(ur[1] - ll[1]) * int(dim[1])).to(torch.int64)
        if len(dim) == 3:
            rz = self.src_rz[:n_p]
            iz = torch.floor((rz - float(ll[2])) / float(ur[2] - ll[2]) * int(dim[2])).to(torch.int64)
            mask = (ix >= 0) & (ix < int(dim[0])) & (iy >= 0) & (iy < int(dim[1])) & (iz >= 0) & (iz < int(dim[2]))
            flat = (iz[mask] * int(dim[1]) + iy[mask]) * int(dim[0]) + ix[mask]
            nbins = int(dim[0]) * int(dim[1]) * int(dim[2])
        else:
            mask = (ix >= 0) & (ix < int(dim[0])) & (iy >= 0) & (iy < int(dim[1]))
            flat = iy[mask] * int(dim[0]) + ix[mask]
            nbins = int(dim[0]) * int(dim[1])
        return torch.bincount(flat, minlength=nbins)

    def _comb_fission_bank(self, n_fiss: int, gen_id: int) -> None:
        n_fiss_eff = min(n_fiss, self.fb_cap)
        grid = (triton.cdiv(self.n_particles, self.block_size),)
        ce_comb_fission_bank_kernel[grid](
            self.n_particles, n_fiss_eff, self.pid_offset, self.seed, gen_id,
            self.fb_rx, self.fb_ry, self.fb_rz,
            self.fb_ux, self.fb_uy, self.fb_uz,
            self.fb_E,
            self.src_rx, self.src_ry, self.src_rz,
            self.src_ux, self.src_uy, self.src_uz,
            self.src_E, self.src_wgt, self.src_rng,
            BLOCK_SIZE=self.block_size,
        )

    def _compute_shannon_entropy(self) -> float | None:
        em = self.model.settings.entropy_mesh
        if em is None or not isinstance(em, openmc.RegularMesh):
            return None
        ll = np.asarray(em.lower_left, dtype=np.float64)
        ur = np.asarray(em.upper_right, dtype=np.float64)
        dim = np.asarray(em.dimension, dtype=np.int32)
        rx = self.src_rx.detach().cpu().numpy()
        ry = self.src_ry.detach().cpu().numpy()
        rz = self.src_rz.detach().cpu().numpy()
        ix = np.floor((rx - ll[0]) / (ur[0] - ll[0]) * dim[0]).astype(np.int64)
        iy = np.floor((ry - ll[1]) / (ur[1] - ll[1]) * dim[1]).astype(np.int64)
        if len(dim) == 3:
            iz = np.floor((rz - ll[2]) / (ur[2] - ll[2]) * dim[2]).astype(np.int64)
            mask = (ix >= 0) & (ix < dim[0]) & (iy >= 0) & (iy < dim[1]) & (iz >= 0) & (iz < dim[2])
            flat = (iz[mask] * dim[1] + iy[mask]) * dim[0] + ix[mask]
            nbins = int(dim[0] * dim[1] * dim[2])
        else:
            mask = (ix >= 0) & (ix < dim[0]) & (iy >= 0) & (iy < dim[1])
            flat = iy[mask] * dim[0] + ix[mask]
            nbins = int(dim[0] * dim[1])
        if flat.size == 0:
            return 0.0
        counts = np.bincount(flat, minlength=nbins).astype(np.float64)
        p = counts[counts > 0] / float(flat.size)
        return float(-np.sum(p * np.log2(p)))

    def run(self, *, output: bool = True, warmup: bool = False) -> Path:
        """Execute full CE GPU simulation, write statepoint (and weight_windows.h5), return path."""
        with torch.cuda.device(self.device):
            if warmup:
                self._init_source(gen_id=999_999)
                self._run_batch(gen_id=999_999, k_eff=1.0, score_tallies=self.tallies_ir.has_any_tally)
                self.tallies_ir.reset_batch()
                self.lost_count.zero_()
                torch.cuda.synchronize(self.device)

            t_sim0 = time.perf_counter()
            self.lost_count.zero_()

            gt_last = np.zeros(4, dtype=np.float64)
            gt_sum = np.zeros(4, dtype=np.float64)
            gt_sum_sq = np.zeros(4, dtype=np.float64)
            k_col_abs = 0.0
            k_col_tra = 0.0
            k_abs_tra = 0.0
            k_generation: list[float] = []
            entropy_list: list[float] = []
            n_realizations = 0
            k_eff = 1.0
            k_act_sum = 0.0
            n_act_gens = 0

            t_inactive = 0.0
            t_active = 0.0

            if self.is_eigenvalue:
                self._init_source(gen_id=0)
                if output:
                    print("  Bat./Gen.      k            Average k", flush=True)
                    print("  =========   ========   ====================", flush=True)

            G = self.gen_per_batch
            has_keff_trig = (
                self.is_eigenvalue
                and self.trigger_active
                and isinstance(self.keff_trigger, dict)
                and ("threshold" in self.keff_trigger)
            )
            max_batches = (
                max(self.n_batches, self.trigger_max_batches)
                if has_keff_trig
                else self.n_batches
            )
            last_batch = 0
            for batch in range(1, max_batches + 1):
                last_batch = batch
                t_b0 = time.perf_counter()
                is_active = batch > self.n_inactive
                gt_batch_acc = np.zeros(4, dtype=np.float64)
                k_gen = 1.0
                wave_sizes: list[int] = []

                for gen in range(1, G + 1):
                    overall_gen = (batch - 1) * G + gen
                    if not self.is_eigenvalue:
                        self._init_source(gen_id=overall_gen)

                    gt_gen, n_fiss, w_sizes = self._run_batch(
                        overall_gen,
                        k_eff,
                        score_tallies=is_active,
                        reset_tallies=(gen == 1),
                    )
                    wave_sizes = w_sizes
                    gt_batch_acc += gt_gen

                    if self.is_eigenvalue:
                        k_gen = float(gt_gen[0]) if gt_gen[0] > 0.0 else float(gt_gen[2])
                        k_generation.append(k_gen)
                        if is_active:
                            k_act_sum += k_gen
                            n_act_gens += 1
                            k_eff = k_act_sum / float(n_act_gens)
                        else:
                            k_eff = k_gen if k_gen > 0.0 else 1.0
                        if output:
                            if is_active and n_act_gens >= 2:
                                k_act_cur = np.array(
                                    k_generation[self.n_inactive * G :], dtype=np.float64
                                )
                                k_m = float(np.mean(k_act_cur))
                                k_s = float(np.std(k_act_cur, ddof=1) / math.sqrt(k_act_cur.size))
                                print(f" {batch:7d}/{gen:<2d}   {k_gen:8.5f}   {k_m:8.5f} +/- {k_s:7.5f}", flush=True)
                            else:
                                print(f" {batch:7d}/{gen:<2d}   {k_gen:8.5f}", flush=True)
                        ent = self._compute_shannon_entropy()
                        if ent is not None:
                            entropy_list.append(ent)
                        if n_fiss > 0:
                            self._comb_fission_bank(n_fiss, gen_id=overall_gen)
                        else:
                            self._init_source(gen_id=overall_gen)

                gt = gt_batch_acc / float(G)
                gt_last[:] = gt

                if is_active:
                    n_realizations += 1
                    gt_sum += gt
                    gt_sum_sq += gt * gt
                    k_col_abs += gt[0] * gt[1]
                    k_col_tra += gt[0] * gt[2]
                    k_abs_tra += gt[1] * gt[2]
                    self.tallies_ir.accumulate_batch(self.n_particles * G)
                elif self.ww_ir.generators:
                    self.tallies_ir.accumulate_batch(
                        self.n_particles * G, include_internal_only=True
                    )

                # On-the-fly MAGIC weight window update
                if self.ww_ir.generators:
                    self.ww_ir.update_after_batch(self.tallies_ir)

                torch.cuda.synchronize(self.device)
                dt_b = time.perf_counter() - t_b0
                if is_active:
                    t_active += dt_b
                else:
                    t_inactive += dt_b

                if output and not self.is_eigenvalue:
                    w_info = f" (sec waves: {wave_sizes})" if wave_sizes else ""
                    print(f" Simulating batch {batch}/{self.n_batches} ... leakage={gt[3]:.5f}{w_info}", flush=True)

                if (
                    has_keff_trig
                    and batch >= self.n_batches
                    and n_realizations >= 2
                    and ((batch - self.n_batches) % self.trigger_batch_interval == 0)
                ):
                    k_act_cur = np.array(
                        k_generation[self.n_inactive * G :], dtype=np.float64
                    )
                    k_gen_m = float(np.mean(k_act_cur))
                    k_gen_s = float(np.std(k_act_cur, ddof=1) / math.sqrt(k_act_cur.size))
                    k_cur_mean, k_cur_std = compute_combined_keff(
                        n_realizations, gt_sum, gt_sum_sq,
                        k_col_abs, k_col_tra, k_abs_tra,
                        k_gen_m, k_gen_s,
                    )
                    trig_type = str(self.keff_trigger.get("type", "std_dev"))
                    thresh = float(self.keff_trigger["threshold"])
                    if trig_type == "std_dev":
                        met = k_cur_std <= thresh
                    elif trig_type == "variance":
                        met = (k_cur_std * k_cur_std) <= thresh
                    elif trig_type == "rel_err":
                        met = (k_cur_mean != 0.0) and ((k_cur_std / abs(k_cur_mean)) <= thresh)
                    else:
                        met = False
                    if met:
                        break

            torch.cuda.synchronize(self.device)
            t_sim = time.perf_counter() - t_sim0
            n_lost = int(self.lost_count.item())

            if self.is_eigenvalue:
                k_act = np.array(k_generation[self.n_inactive * G :], dtype=np.float64)
                k_gen_mean = float(np.mean(k_act)) if k_act.size > 0 else 0.0
                k_gen_std = float(np.std(k_act, ddof=1) / math.sqrt(k_act.size)) if k_act.size > 1 else float("inf")
                k_comb = compute_combined_keff(
                    n_realizations, gt_sum, gt_sum_sq,
                    k_col_abs, k_col_tra, k_abs_tra,
                    k_gen_mean, k_gen_std,
                )
            else:
                k_comb = (0.0, 0.0)

            global_tallies = np.stack([gt_last, gt_sum, gt_sum_sq], axis=1)
            runtime = {
                "total initialization": float(self.t_init),
                "reading cross sections": float(self.t_init),
                "simulation": float(t_sim),
                "transport": float(t_sim),
                "inactive batches": float(t_inactive),
                "active batches": float(t_active),
                "total": float(self.t_init + t_sim),
            }

            if output:
                rate = (self.n_particles * last_batch * G) / max(t_sim, 1e-9)
                print(f"\n =======================>  GPU CE TIMING  <=======================")
                print(f" Simulation time: {t_sim:.4f} s ({rate:,.0f} particles/s), lost={n_lost}")
                if self.is_eigenvalue:
                    print(f" Combined k-effective = {k_comb[0]:.5f} +/- {k_comb[1]:.5f}")
                else:
                    lk_m = gt_sum[3] / max(n_realizations, 1)
                    if n_realizations > 1:
                        lk_var = max(0.0, (gt_sum_sq[3] / n_realizations - lk_m * lk_m) / (n_realizations - 1))
                        lk_s = math.sqrt(lk_var)
                        print(f" Leakage Fraction     = {lk_m:.5f} +/- {lk_s:.5f}")
                    else:
                        print(f" Leakage Fraction     = {lk_m:.5f}")

            sp_path = self.cwd / f"statepoint.{last_batch}.h5"
            write_statepoint(
                sp_path,
                self.model,
                n_particles=self.n_particles,
                n_batches=last_batch,
                n_inactive=self.n_inactive,
                current_batch=last_batch,
                n_realizations=n_realizations,
                seed=self.seed,
                global_tallies=global_tallies,
                k_generation=np.array(k_generation, dtype=np.float64),
                k_combined=k_comb,
                k_col_abs=k_col_abs,
                k_col_tra=k_col_tra,
                k_abs_tra=k_abs_tra,
                entropy=np.array(entropy_list, dtype=np.float64) if entropy_list else None,
                tallies_ir=self.tallies_ir,
                runtime=runtime,
                gpu_metadata={
                    "backend": "triton-ce-fp64",
                    "transport_mode": self.transport_mode,
                    "device": str(self.device),
                    "num_gpus": 1,
                    "lost_particles": np.int64(n_lost),
                },
            )

            # Export weight_windows.h5 if weight window generators were active
            if self.ww_ir.has_ww and self.ww_ir.generators:
                self.ww_ir.write_hdf5(self.cwd / "weight_windows.h5")

            self.last_lost_particles = n_lost
            self.last_runtime = runtime
            self.last_k_combined = k_comb
            return sp_path
