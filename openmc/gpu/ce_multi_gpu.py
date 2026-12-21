"""Multi-GPU (1-4+ GPUs over NVLink) and Distributed (NCCL) CE transport drivers for openmc.gpu.

Provides two transparent Continuous-Energy multi-GPU execution backends:
1. ``MultiCEGPUSimulation``: zero-boilerplate single-process multi-GPU driver using
   one dedicated CUDA stream & worker thread per GPU with direct GPU-to-GPU NVLink
   peer transfers (works from normal ``python`` scripts and Jupyter notebooks).
2. ``DistributedCEGPUSimulation``: SPMD ``torch.distributed`` (NCCL over NVLink)
   driver activated automatically under ``torchrun --nproc_per_node=K``.

Both drivers support eigenvalue mode (exact global Uniform Combing + global Shannon
entropy), fixed-source mode, tallies, and on-the-fly MAGIC WeightWindowGenerator
synchronization across all GPUs.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

import openmc
from .ce_engine import CEGPUSimulation
from .engine import compute_combined_keff
from .multi_gpu import _partition_particles
from .statepoint_writer import write_statepoint


class MultiCEGPUSimulation:
    """Single-process multi-GPU NVLink Continuous-Energy transport engine (1-4+ GPUs)."""

    def __init__(
        self,
        model: openmc.Model,
        *,
        devices: list[torch.device],
        particles: int | None = None,
        cwd: str | Path = ".",
        transport_mode: str = "persistent",
        block_size: int | None = None,
        blocks_per_sm: int = 4,
        max_surf_steps: int = 16,
        sort_active: bool = False,
        load_balance: bool = False,
    ):
        self.model = model
        self.devices = list(devices)
        self.num_gpus = len(self.devices)
        if self.num_gpus < 1:
            raise ValueError("MultiCEGPUSimulation requires at least 1 device.")

        self.cwd = Path(cwd)
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.transport_mode = transport_mode
        self.block_size = int(block_size) if block_size is not None else None
        self.blocks_per_sm = int(blocks_per_sm)
        self.max_surf_steps = int(max_surf_steps)
        self.sort_active = bool(sort_active)
        self.load_balance = bool(load_balance)

        self.n_particles = int(particles if particles is not None else model.settings.particles)
        self.n_batches = int(model.settings.batches)
        self.run_mode = model.settings.run_mode or "eigenvalue"
        self.is_eigenvalue = (self.run_mode == "eigenvalue")
        self.n_inactive = int(model.settings.inactive) if self.is_eigenvalue else 0
        self.gen_per_batch = (
            int(model.settings.generations_per_batch or 1) if self.is_eigenvalue else 1
        )
        self.seed = int(model.settings.seed if model.settings.seed is not None else 1)

        base_counts, base_offsets = _partition_particles(self.n_particles, [1.0] * self.num_gpus)
        self.worker_counts = base_counts
        self.worker_offsets = base_offsets

        if self.load_balance and self.num_gpus > 1:
            self.max_per_worker = min(
                self.n_particles,
                int(math.ceil(2.0 * self.n_particles / self.num_gpus)) + 1024,
            )
        else:
            self.max_per_worker = max(base_counts)

        t_init0 = time.perf_counter()
        self.workers: list[CEGPUSimulation] = []
        self.streams: list[torch.cuda.Stream] = []
        for rank, dev in enumerate(self.devices):
            w = CEGPUSimulation(
                model=model,
                particles=base_counts[rank],
                cwd=self.cwd,
                transport_mode=transport_mode,
                block_size=block_size,
                blocks_per_sm=blocks_per_sm,
                max_surf_steps=max_surf_steps,
                sort_active=sort_active,
                device=dev,
                pid_offset=base_offsets[rank],
                source_capacity=self.max_per_worker,
            )
            self.workers.append(w)
            self.streams.append(torch.cuda.Stream(device=dev))
        self.t_init = time.perf_counter() - t_init0

    def _sync_all_streams(self) -> None:
        for st in self.streams:
            st.synchronize()

    def warmup_kernels(self) -> float:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.num_gpus) as pool:
            futs = [pool.submit(w.warmup_kernels) for w in self.workers]
            for f in futs:
                f.result()
        self._sync_all_streams()
        return time.perf_counter() - t0

    def _distributed_comb_nvlink(
        self,
        fiss_counts: list[int],
        next_counts: list[int],
        next_offsets: list[int],
        gen_id: int,
        host_rng: np.random.Generator,
    ) -> None:
        """Exact global Uniform Combing across all K GPUs with minimal NVLink boundary copies."""
        avail = [min(fiss_counts[k], self.workers[k].fb_cap) for k in range(self.num_gpus)]
        total_fiss = sum(avail)
        if total_fiss <= 0:
            raise RuntimeError("No fission sites were banked across GPUs in this generation.")

        prefixes = [0]
        for a in avail:
            prefixes.append(prefixes[-1] + a)

        teeth_distance = float(total_fiss) / float(self.n_particles)
        teeth_offset = float(host_rng.random()) * teeth_distance

        def _comb_for_dst(k: int) -> None:
            dst_w = self.workers[k]
            dst_dev = dst_w.device
            n_dst = next_counts[k]
            dst_start = next_offsets[k]
            if n_dst <= 0:
                return
            with torch.cuda.device(dst_dev), torch.cuda.stream(self.streams[k]):
                gi = torch.arange(dst_start, dst_start + n_dst, dtype=torch.float64, device=dst_dev)
                g_idx = torch.floor(teeth_offset + gi * teeth_distance).to(torch.int64).clamp_(0, total_fiss - 1)

                for j in range(self.num_gpus):
                    if avail[j] <= 0:
                        continue
                    p_lo = prefixes[j]
                    p_hi = prefixes[j + 1]
                    s0 = int(torch.searchsorted(g_idx, p_lo, side="left").item())
                    s1 = int(torch.searchsorted(g_idx, p_hi, side="left").item())
                    cnt = s1 - s0
                    if cnt <= 0:
                        continue
                    if j == k:
                        dst_w.comb_slice_from_bank(
                            n_avail=avail[j],
                            n_dst=cnt,
                            teeth_offset=teeth_offset,
                            teeth_distance=teeth_distance,
                            global_dst_start=dst_start + s0,
                            bank_prefix_start=p_lo,
                            dst_write_offset=s0,
                            gen_id=gen_id,
                        )
                    else:
                        src_w = self.workers[j]
                        src_dev = src_w.device
                        with torch.cuda.device(src_dev):
                            stage = (
                                torch.empty(cnt, dtype=torch.float64, device=src_dev),
                                torch.empty(cnt, dtype=torch.float64, device=src_dev),
                                torch.empty(cnt, dtype=torch.float64, device=src_dev),
                                torch.empty(cnt, dtype=torch.float64, device=src_dev),
                                torch.empty(cnt, dtype=torch.float64, device=src_dev),
                                torch.empty(cnt, dtype=torch.float64, device=src_dev),
                                torch.empty(cnt, dtype=torch.float64, device=src_dev),
                                torch.empty(cnt, dtype=torch.float64, device=src_dev),
                                torch.empty(cnt, dtype=torch.uint64, device=src_dev),
                            )
                            src_w.comb_slice_from_bank(
                                n_avail=avail[j],
                                n_dst=cnt,
                                teeth_offset=teeth_offset,
                                teeth_distance=teeth_distance,
                                global_dst_start=dst_start + s0,
                                bank_prefix_start=p_lo,
                                dst_write_offset=0,
                                gen_id=gen_id,
                                dst_buffers=stage,
                            )
                            torch.cuda.synchronize(src_dev)
                        dst_w.src_rx[s0:s1].copy_(stage[0], non_blocking=True)
                        dst_w.src_ry[s0:s1].copy_(stage[1], non_blocking=True)
                        dst_w.src_rz[s0:s1].copy_(stage[2], non_blocking=True)
                        dst_w.src_ux[s0:s1].copy_(stage[3], non_blocking=True)
                        dst_w.src_uy[s0:s1].copy_(stage[4], non_blocking=True)
                        dst_w.src_uz[s0:s1].copy_(stage[5], non_blocking=True)
                        dst_w.src_E[s0:s1].copy_(stage[6], non_blocking=True)
                        dst_w.src_wgt[s0:s1].copy_(stage[7], non_blocking=True)
                        dst_w.src_rng.view(torch.int64)[s0:s1].copy_(stage[8].view(torch.int64), non_blocking=True)

        self._sync_all_streams()
        for k in range(self.num_gpus):
            _comb_for_dst(k)
        self._sync_all_streams()

    def _compute_global_entropy(self) -> float | None:
        if self.model.settings.entropy_mesh is None:
            return None
        dev0 = self.workers[0].device
        with torch.cuda.device(dev0):
            total_hist = self.workers[0].compute_entropy_counts(self.worker_counts[0])
            if total_hist is None:
                return None
            for k in range(1, self.num_gpus):
                with torch.cuda.device(self.workers[k].device):
                    hk = self.workers[k].compute_entropy_counts(self.worker_counts[k])
                if hk is not None:
                    total_hist.add_(hk.to(dev0))
            nz = total_hist[total_hist > 0].to(torch.float64)
            if nz.numel() == 0:
                return 0.0
            p = nz / nz.sum()
            return float((-p * torch.log2(p)).sum().item())

    def _broadcast_ww_from_root(self) -> None:
        """Broadcast updated MAGIC weight window bounds from GPU 0 to GPUs 1..K-1."""
        ww0 = self.workers[0].ww_ir
        for k in range(1, self.num_gpus):
            wwk = self.workers[k].ww_ir
            devk = self.workers[k].device
            with torch.cuda.device(devk):
                wwk.lower_bounds.copy_(ww0.lower_bounds.to(devk))
                wwk.upper_bounds.copy_(ww0.upper_bounds.to(devk))
                wwk.is_active = ww0.is_active

    def run(self, *, output: bool = True, warmup: bool = False) -> Path:
        """Execute full multi-GPU CE simulation and write statepoint (and weight_windows.h5)."""
        warmup_time = self.warmup_kernels() if warmup else 0.0

        for w in self.workers:
            w.lost_count.zero_()
        for spec in self.workers[0].tallies_ir.specs:
            spec.sum_buf.zero_()
            spec.sum_sq_buf.zero_()
            spec.n_realizations = 0

        self._sync_all_streams()
        t_sim0 = time.perf_counter()

        if self.is_eigenvalue:
            with ThreadPoolExecutor(max_workers=self.num_gpus) as pool:
                def _init_w(k: int) -> None:
                    with torch.cuda.device(self.workers[k].device), torch.cuda.stream(self.streams[k]):
                        self.workers[k].init_source(
                            n_particles=self.worker_counts[k],
                            pid_offset=self.worker_offsets[k],
                            gen_id=0,
                        )
                for f in [pool.submit(_init_w, k) for k in range(self.num_gpus)]:
                    f.result()
            self._sync_all_streams()

        host_rng = np.random.default_rng(self.seed + 987654321)
        gt_last = np.zeros(4, dtype=np.float64)
        gt_sum = np.zeros(4, dtype=np.float64)
        gt_sum_sq = np.zeros(4, dtype=np.float64)
        k_col_abs = k_col_tra = k_abs_tra = 0.0
        k_generation: list[float] = []
        entropy_list: list[float] = []
        n_realizations = 0
        k_eff = 1.0
        k_act_sum = 0.0
        n_act_gens = 0
        t_inactive = 0.0
        t_active = 0.0
        lb_weights = [1.0] * self.num_gpus

        has_ww_gen = bool(self.workers[0].ww_ir.generators)

        if output:
            dev_names = [f"{d}:{torch.cuda.get_device_name(d)}" for d in self.devices]
            print(
                f" OpenMC CE Multi-GPU Backend (PyTorch+Triton, {self.num_gpus} GPUs) | "
                f"Mode: {self.transport_mode} | LoadBalance: {self.load_balance}",
                flush=True,
            )
            print(f" Devices: {', '.join(dev_names)}", flush=True)
            if self.is_eigenvalue:
                print("  Bat./Gen.      k            Average k", flush=True)
                print("  =========   ========   ====================", flush=True)

        G = self.gen_per_batch
        with ThreadPoolExecutor(max_workers=self.num_gpus) as pool:
            for batch in range(1, self.n_batches + 1):
                is_active = batch > self.n_inactive
                self._sync_all_streams()
                t_b0 = time.perf_counter()
                gt_batch_acc = np.zeros(4, dtype=np.float64)
                k_gen = 1.0

                for gen in range(1, G + 1):
                    overall_gen = (batch - 1) * G + gen
                    if not self.is_eigenvalue:
                        def _src_w(k: int) -> None:
                            w = self.workers[k]
                            st = self.streams[k]
                            with torch.cuda.device(w.device), torch.cuda.stream(st):
                                w.init_source(
                                    n_particles=self.worker_counts[k],
                                    pid_offset=self.worker_offsets[k],
                                    gen_id=overall_gen,
                                )
                            st.synchronize()
                        for f in [pool.submit(_src_w, k) for k in range(self.num_gpus)]:
                            f.result()

                    worker_times = [0.0] * self.num_gpus
                    fiss_counts = [0] * self.num_gpus

                    def _run_w(k: int) -> None:
                        w = self.workers[k]
                        st = self.streams[k]
                        wt0 = time.perf_counter()
                        with torch.cuda.device(w.device), torch.cuda.stream(st):
                            nf, _ = w.run_batch_async(
                                overall_gen,
                                k_eff,
                                score_tallies=is_active,
                                n_particles=self.worker_counts[k],
                                reset_tallies=(gen == 1),
                            )
                        st.synchronize()
                        fiss_counts[k] = nf
                        worker_times[k] = time.perf_counter() - wt0

                    for f in [pool.submit(_run_w, k) for k in range(self.num_gpus)]:
                        f.result()

                    # Reduce global tallies across GPUs for this generation
                    gb_sum = np.zeros(4, dtype=np.float64)
                    for w in self.workers:
                        gb_sum += w.gt_batch.detach().cpu().numpy()
                    gt_gen = gb_sum / float(self.n_particles)
                    gt_batch_acc += gt_gen

                    # Optional adaptive load balancing
                    if self.load_balance and self.num_gpus > 1 and all(t > 1e-6 for t in worker_times):
                        rates = [self.worker_counts[k] / worker_times[k] for k in range(self.num_gpus)]
                        avg_r = sum(rates) / self.num_gpus
                        rel = [min(2.0, max(0.25, r / avg_r)) for r in rates]
                        lb_weights = [0.5 * lb_weights[k] + 0.5 * rel[k] for k in range(self.num_gpus)]
                        next_counts, next_offsets = _partition_particles(
                            self.n_particles, lb_weights, max_per_worker=self.max_per_worker
                        )
                    else:
                        next_counts, next_offsets = self.worker_counts, self.worker_offsets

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
                        ent = self._compute_global_entropy()
                        if ent is not None:
                            entropy_list.append(ent)
                        if sum(fiss_counts) > 0:
                            self._distributed_comb_nvlink(fiss_counts, next_counts, next_offsets, overall_gen, host_rng)
                        else:
                            def _reinit_w(k: int) -> None:
                                with torch.cuda.device(self.workers[k].device), torch.cuda.stream(self.streams[k]):
                                    self.workers[k].init_source(
                                        n_particles=next_counts[k],
                                        pid_offset=next_offsets[k],
                                        gen_id=overall_gen,
                                    )
                            for f in [pool.submit(_reinit_w, k) for k in range(self.num_gpus)]:
                                f.result()
                            self._sync_all_streams()

                    self.worker_counts = next_counts
                    self.worker_offsets = next_offsets

                gt = gt_batch_acc / float(G)
                gt_last[:] = gt

                # Reduce tally batch buffers onto GPU 0 before batch variance accumulation
                if (is_active or has_ww_gen) and self.workers[0].tallies_ir.has_any_tally:
                    dev0 = self.workers[0].device
                    with torch.cuda.device(dev0):
                        buf0 = self.workers[0].tallies_ir.batch_buf
                        for k in range(1, self.num_gpus):
                            buf0.add_(self.workers[k].tallies_ir.batch_buf.to(dev0))
                        if is_active:
                            self.workers[0].tallies_ir.accumulate_batch(self.n_particles * G)
                        elif has_ww_gen:
                            self.workers[0].tallies_ir.accumulate_batch(
                                self.n_particles * G, include_internal_only=True
                            )
                        torch.cuda.synchronize(dev0)

                if is_active:
                    n_realizations += 1
                    gt_sum += gt
                    gt_sum_sq += gt * gt
                    k_col_abs += gt[0] * gt[1]
                    k_col_tra += gt[0] * gt[2]
                    k_abs_tra += gt[1] * gt[2]

                # On-the-fly MAGIC weight window update + broadcast across GPUs
                if has_ww_gen:
                    with torch.cuda.device(self.workers[0].device):
                        self.workers[0].ww_ir.update_after_batch(self.workers[0].tallies_ir)
                    self._broadcast_ww_from_root()

                dt_b = time.perf_counter() - t_b0
                if is_active:
                    t_active += dt_b
                else:
                    t_inactive += dt_b

        self._sync_all_streams()
        t_sim = time.perf_counter() - t_sim0
        n_lost = sum(int(w.lost_count.item()) for w in self.workers)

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
            "gpu warmup": float(warmup_time),
        }

        sp_path = self.cwd / f"statepoint.{self.n_batches}.h5"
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
            k_generation=np.array(k_generation, dtype=np.float64),
            k_combined=k_comb,
            k_col_abs=k_col_abs,
            k_col_tra=k_col_tra,
            k_abs_tra=k_abs_tra,
            entropy=np.array(entropy_list, dtype=np.float64) if entropy_list else None,
            tallies_ir=self.workers[0].tallies_ir,
            runtime=runtime,
            gpu_metadata={
                "backend": "triton-ce-fp64",
                "transport_mode": self.transport_mode,
                "device": ",".join(str(d) for d in self.devices),
                "num_gpus": self.num_gpus,
                "load_balance": int(self.load_balance),
                "lost_particles": np.int64(n_lost),
            },
        )

        if self.workers[0].ww_ir.has_ww and has_ww_gen:
            self.workers[0].ww_ir.write_hdf5(self.cwd / "weight_windows.h5")

        self.last_lost_particles = n_lost
        self.last_runtime = runtime
        self.last_k_combined = k_comb
        return sp_path


class DistributedCEGPUSimulation:
    """SPMD torch.distributed (NCCL over NVLink) CE driver for ``torchrun --nproc_per_node=K``."""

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
    ):
        self._owns_pg = False
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
            self._owns_pg = True

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", self.rank % torch.cuda.device_count()))
        torch.cuda.set_device(local_rank)
        self.device = torch.device(f"cuda:{local_rank}")

        self.model = model
        self.cwd = Path(cwd)
        if self.rank == 0:
            self.cwd.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        self.n_particles = int(particles if particles is not None else model.settings.particles)
        self.n_batches = int(model.settings.batches)
        self.run_mode = model.settings.run_mode or "eigenvalue"
        self.is_eigenvalue = (self.run_mode == "eigenvalue")
        self.n_inactive = int(model.settings.inactive) if self.is_eigenvalue else 0
        self.gen_per_batch = (
            int(model.settings.generations_per_batch or 1) if self.is_eigenvalue else 1
        )
        self.seed = int(model.settings.seed if model.settings.seed is not None else 1)

        counts, offsets = _partition_particles(self.n_particles, [1.0] * self.world_size)
        self.local_n = counts[self.rank]
        self.local_offset = offsets[self.rank]
        self.all_counts = counts
        self.all_offsets = offsets

        self.worker = CEGPUSimulation(
            model=model,
            particles=self.local_n,
            cwd=self.cwd,
            transport_mode=transport_mode,
            block_size=block_size,
            blocks_per_sm=blocks_per_sm,
            max_surf_steps=max_surf_steps,
            sort_active=sort_active,
            device=self.device,
            pid_offset=self.local_offset,
        )

    def _distributed_comb_nccl(
        self,
        local_fiss: int,
        gen_id: int,
        host_rng: np.random.Generator,
    ) -> None:
        """Exact global Uniform Combing across NCCL ranks using P2P boundary exchange."""
        avail_local = min(local_fiss, self.worker.fb_cap)
        cnt_t = torch.tensor([avail_local], dtype=torch.int64, device=self.device)
        all_cnt_t = [torch.zeros(1, dtype=torch.int64, device=self.device) for _ in range(self.world_size)]
        dist.all_gather(all_cnt_t, cnt_t)
        avail = [int(x.item()) for x in all_cnt_t]

        total_fiss = sum(avail)
        if total_fiss <= 0:
            raise RuntimeError("No fission sites were banked across distributed ranks.")

        prefixes = [0]
        for a in avail:
            prefixes.append(prefixes[-1] + a)

        teeth_distance = float(total_fiss) / float(self.n_particles)
        teeth_offset = float(host_rng.random()) * teeth_distance

        def _slice_for(dst_rank: int, src_rank: int) -> tuple[int, int]:
            if avail[src_rank] <= 0:
                return 0, 0
            d0 = self.all_offsets[dst_rank]
            d1 = d0 + self.all_counts[dst_rank]
            p_lo, p_hi = prefixes[src_rank], prefixes[src_rank + 1]
            g_lo = max(d0, int(math.ceil((p_lo - teeth_offset) / teeth_distance)))
            g_hi = min(d1, int(math.ceil((p_hi - teeth_offset) / teeth_distance)))
            while g_lo > d0 and min(total_fiss - 1, int(math.floor(teeth_offset + (g_lo - 1) * teeth_distance))) >= p_lo:
                g_lo -= 1
            while g_lo < d1 and min(total_fiss - 1, int(math.floor(teeth_offset + g_lo * teeth_distance))) < p_lo:
                g_lo += 1
            while g_hi < d1 and min(total_fiss - 1, int(math.floor(teeth_offset + g_hi * teeth_distance))) < p_hi:
                g_hi += 1
            while g_hi > g_lo and min(total_fiss - 1, int(math.floor(teeth_offset + (g_hi - 1) * teeth_distance))) >= p_hi:
                g_hi -= 1
            return g_lo - d0, max(g_lo, g_hi) - d0

        w = self.worker
        ls0, ls1 = _slice_for(self.rank, self.rank)
        if ls1 > ls0:
            w.comb_slice_from_bank(
                n_avail=avail[self.rank],
                n_dst=ls1 - ls0,
                teeth_offset=teeth_offset,
                teeth_distance=teeth_distance,
                global_dst_start=self.local_offset + ls0,
                bank_prefix_start=prefixes[self.rank],
                dst_write_offset=ls0,
                gen_id=gen_id,
            )

        ops = []
        send_bufs = []
        recv_specs = []
        for peer in range(self.world_size):
            if peer == self.rank:
                continue
            os0, os1 = _slice_for(peer, self.rank)
            if os1 > os0:
                cnt = os1 - os0
                stage = (
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.uint64, device=self.device),
                )
                w.comb_slice_from_bank(
                    n_avail=avail[self.rank],
                    n_dst=cnt,
                    teeth_offset=teeth_offset,
                    teeth_distance=teeth_distance,
                    global_dst_start=self.all_offsets[peer] + os0,
                    bank_prefix_start=prefixes[self.rank],
                    dst_write_offset=0,
                    gen_id=gen_id,
                    dst_buffers=stage,
                )
                send_bufs.append(stage)
                for idx_b, buf in enumerate(stage):
                    ops.append(dist.P2POp(dist.isend, buf.view(torch.int64) if idx_b == 8 else buf, peer))

            is0, is1 = _slice_for(self.rank, peer)
            if is1 > is0:
                cnt = is1 - is0
                rbufs = (
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.float64, device=self.device),
                    torch.empty(cnt, dtype=torch.int64, device=self.device),
                )
                recv_specs.append((is0, is1, rbufs))
                for buf in rbufs:
                    ops.append(dist.P2POp(dist.irecv, buf, peer))

        if ops:
            reqs = dist.batch_isend_irecv(ops)
            for req in reqs:
                req.wait()
            for is0, is1, rbufs in recv_specs:
                w.src_rx[is0:is1].copy_(rbufs[0])
                w.src_ry[is0:is1].copy_(rbufs[1])
                w.src_rz[is0:is1].copy_(rbufs[2])
                w.src_ux[is0:is1].copy_(rbufs[3])
                w.src_uy[is0:is1].copy_(rbufs[4])
                w.src_uz[is0:is1].copy_(rbufs[5])
                w.src_E[is0:is1].copy_(rbufs[6])
                w.src_wgt[is0:is1].copy_(rbufs[7])
                w.src_rng.view(torch.int64)[is0:is1].copy_(rbufs[8])

    def run(self, *, output: bool = True, warmup: bool = False) -> Path:
        """Execute distributed NCCL CE simulation; rank 0 writes statepoint (and weight_windows.h5)."""
        warmup_time = self.worker.warmup_kernels() if warmup else 0.0
        dist.barrier()

        self.worker.lost_count.zero_()
        for spec in self.worker.tallies_ir.specs:
            spec.sum_buf.zero_()
            spec.sum_sq_buf.zero_()
            spec.n_realizations = 0

        torch.cuda.synchronize(self.device)
        t_sim0 = time.perf_counter()
        if self.is_eigenvalue:
            self.worker.init_source(n_particles=self.local_n, pid_offset=self.local_offset, gen_id=0)
            torch.cuda.synchronize(self.device)

        host_rng = np.random.default_rng(self.seed + 987654321)
        gt_last = np.zeros(4, dtype=np.float64)
        gt_sum = np.zeros(4, dtype=np.float64)
        gt_sum_sq = np.zeros(4, dtype=np.float64)
        k_col_abs = k_col_tra = k_abs_tra = 0.0
        k_generation: list[float] = []
        entropy_list: list[float] = []
        n_realizations = 0
        k_eff = 1.0
        k_act_sum = 0.0
        n_act_gens = 0
        t_inactive = t_active = 0.0
        has_ww_gen = bool(self.worker.ww_ir.generators)
        G = self.gen_per_batch

        for batch in range(1, self.n_batches + 1):
            is_active = batch > self.n_inactive
            torch.cuda.synchronize(self.device)
            t_b0 = time.perf_counter()
            gt_batch_acc = np.zeros(4, dtype=np.float64)

            for gen in range(1, G + 1):
                overall_gen = (batch - 1) * G + gen
                if not self.is_eigenvalue:
                    self.worker.init_source(n_particles=self.local_n, pid_offset=self.local_offset, gen_id=overall_gen)

                local_fiss, _ = self.worker.run_batch_async(
                    overall_gen, k_eff, score_tallies=is_active, reset_tallies=(gen == 1)
                )
                dist.all_reduce(self.worker.gt_batch, op=dist.ReduceOp.SUM)
                torch.cuda.synchronize(self.device)

                gt_gen = (self.worker.gt_batch / float(self.n_particles)).detach().cpu().numpy()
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
                    hist = self.worker.compute_entropy_counts(self.local_n)
                    if hist is not None:
                        dist.all_reduce(hist, op=dist.ReduceOp.SUM)
                        nz = hist[hist > 0].to(torch.float64)
                        if nz.numel() > 0:
                            p = nz / nz.sum()
                            entropy_list.append(float((-p * torch.log2(p)).sum().item()))
                        else:
                            entropy_list.append(0.0)
                    self._distributed_comb_nccl(local_fiss, overall_gen, host_rng)
                    torch.cuda.synchronize(self.device)

            gt = gt_batch_acc / float(G)
            gt_last[:] = gt

            if (is_active or has_ww_gen) and self.worker.tallies_ir.has_any_tally:
                dist.all_reduce(self.worker.tallies_ir.batch_buf, op=dist.ReduceOp.SUM)
                if self.rank == 0:
                    if is_active:
                        self.worker.tallies_ir.accumulate_batch(self.n_particles * G)
                    elif has_ww_gen:
                        self.worker.tallies_ir.accumulate_batch(
                            self.n_particles * G, include_internal_only=True
                        )

            if is_active:
                n_realizations += 1
                gt_sum += gt
                gt_sum_sq += gt * gt
                k_col_abs += gt[0] * gt[1]
                k_col_tra += gt[0] * gt[2]
                k_abs_tra += gt[1] * gt[2]

            if has_ww_gen:
                if self.rank == 0:
                    self.worker.ww_ir.update_after_batch(self.worker.tallies_ir)
                dist.broadcast(self.worker.ww_ir.lower_bounds, src=0)
                dist.broadcast(self.worker.ww_ir.upper_bounds, src=0)
                act_t = torch.tensor(
                    [1 if self.worker.ww_ir.is_active else 0], dtype=torch.int32, device=self.device
                )
                dist.broadcast(act_t, src=0)
                self.worker.ww_ir.is_active = bool(int(act_t.item()))

            dt_b = time.perf_counter() - t_b0
            if is_active:
                t_active += dt_b
            else:
                t_inactive += dt_b

        dist.all_reduce(self.worker.lost_count, op=dist.ReduceOp.SUM)
        n_lost = int(self.worker.lost_count.item())
        t_sim = time.perf_counter() - t_sim0

        sp_path = self.cwd / f"statepoint.{self.n_batches}.h5"
        if self.rank == 0:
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
                "total initialization": float(self.worker.t_init),
                "reading cross sections": float(self.worker.t_init),
                "simulation": float(t_sim),
                "transport": float(t_sim),
                "inactive batches": float(t_inactive),
                "active batches": float(t_active),
                "total": float(self.worker.t_init + t_sim),
                "gpu warmup": float(warmup_time),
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
                k_generation=np.array(k_generation, dtype=np.float64),
                k_combined=k_comb,
                k_col_abs=k_col_abs,
                k_col_tra=k_col_tra,
                k_abs_tra=k_abs_tra,
                entropy=np.array(entropy_list, dtype=np.float64) if entropy_list else None,
                tallies_ir=self.worker.tallies_ir,
                runtime=runtime,
                gpu_metadata={
                    "backend": "triton-ce-fp64",
                    "transport_mode": self.worker.transport_mode,
                    "device": torch.cuda.get_device_name(self.device),
                    "num_gpus": self.world_size,
                    "distributed": 1,
                    "lost_particles": np.int64(n_lost),
                },
            )
            if self.worker.ww_ir.has_ww and has_ww_gen:
                self.worker.ww_ir.write_hdf5(self.cwd / "weight_windows.h5")

        dist.barrier()
        return sp_path
