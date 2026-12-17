"""Multi-GPU (1-4+ GPUs over NVLink) drivers for openmc.gpu.

Provides two transparent execution backends:
1. ``MultiGPUSimulation``: zero-boilerplate single-process multi-GPU driver using
   one dedicated CUDA stream & worker thread per GPU with direct GPU-to-GPU NVLink
   peer transfers (works from normal ``python`` scripts and Jupyter notebooks).
2. ``DistributedGPUSimulation``: SPMD ``torch.distributed`` (NCCL over NVLink)
   driver activated automatically under ``torchrun --nproc_per_node=K``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import time
from typing import Iterable

import numpy as np
import torch
import torch.distributed as dist

import openmc
from .engine import GPUSimulation, compute_combined_keff
from .statepoint_writer import write_statepoint


def _parse_single_device(spec: int | str | torch.device) -> torch.device:
    if isinstance(spec, torch.device):
        if spec.type != "cuda":
            raise ValueError(f"Expected CUDA device, got '{spec}'")
        return torch.device(f"cuda:{spec.index if spec.index is not None else 0}")
    if isinstance(spec, int):
        return torch.device(f"cuda:{spec}")
    s = str(spec).strip()
    if s.isdigit():
        return torch.device(f"cuda:{int(s)}")
    dev = torch.device(s)
    if dev.type != "cuda":
        raise ValueError(f"Expected CUDA device, got '{spec}'")
    return torch.device(f"cuda:{dev.index if dev.index is not None else 0}")


def resolve_devices(
    devices: str | int | torch.device | Iterable[int | str | torch.device] | None = "auto",
    *,
    num_gpus: int | None = None,
    min_free_memory_gb: float | None = None,
) -> list[torch.device]:
    """Resolve requested GPU devices (handling 1..N available GPUs dynamically).

    Parameters
    ----------
    devices : 'auto', int, str, torch.device, or sequence, optional
        - ``'auto'`` or ``None``: inspect all GPUs visible under ``CUDA_VISIBLE_DEVICES``.
        - ``int``: select that many visible GPUs (preferring the most free VRAM).
        - ``str``: single device (e.g. ``'cuda:0'``) or comma-separated list (``'0,2'``).
        - sequence: explicit list of device indices or ``torch.device`` objects.
    num_gpus : int, optional
        Cap/select exact number of GPUs from the resolved candidate pool.
    min_free_memory_gb : float, optional
        If provided, filter out GPUs with less than this many GiB of free VRAM
        (useful on shared multi-GPU nodes where some GPUs are busy).
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available; cannot resolve GPU devices.")
    avail_count = torch.cuda.device_count()
    if avail_count == 0:
        raise RuntimeError("No CUDA GPUs visible (check CUDA_VISIBLE_DEVICES).")

    auto_order = False
    if devices is None or devices == "auto":
        candidates = [torch.device(f"cuda:{i}") for i in range(avail_count)]
        auto_order = True
    elif isinstance(devices, int):
        if num_gpus is not None and num_gpus != devices:
            raise ValueError(f"Conflicting devices={devices} and num_gpus={num_gpus}")
        num_gpus = devices
        candidates = [torch.device(f"cuda:{i}") for i in range(avail_count)]
        auto_order = True
    elif isinstance(devices, (str, torch.device)):
        if isinstance(devices, str) and "," in devices:
            candidates = [_parse_single_device(tok) for tok in devices.split(",") if tok.strip()]
        else:
            candidates = [_parse_single_device(devices)]
    else:
        candidates = [_parse_single_device(d) for d in devices]

    if not candidates:
        raise ValueError("Resolved device list is empty.")

    for d in candidates:
        if d.index is None or d.index < 0 or d.index >= avail_count:
            raise ValueError(
                f"Requested device '{d}' is out of range for {avail_count} visible CUDA GPU(s)."
            )

    if min_free_memory_gb is not None:
        min_bytes = float(min_free_memory_gb) * (1024.0 ** 3)
        mem_info = []
        for d in candidates:
            free_b, total_b = torch.cuda.mem_get_info(d)
            mem_info.append((d, free_b, total_b))
        filtered = [item for item in mem_info if item[1] >= min_bytes]
        if not filtered:
            summary = ", ".join(
                f"{d}: {fb / (1024**3):.1f}/{tb / (1024**3):.1f} GiB free"
                for d, fb, tb in mem_info
            )
            raise RuntimeError(
                f"No GPUs have >= {min_free_memory_gb:.1f} GiB free VRAM ({summary})."
            )
        if auto_order:
            filtered.sort(key=lambda x: x[1], reverse=True)
        candidates = [item[0] for item in filtered]
    elif auto_order and num_gpus is not None:
        # Pick the freest GPUs first when auto-selecting a subset
        candidates.sort(key=lambda d: torch.cuda.mem_get_info(d)[0], reverse=True)

    if num_gpus is not None:
        if num_gpus < 1:
            raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")
        if num_gpus > len(candidates):
            raise ValueError(
                f"Requested num_gpus={num_gpus}, but only {len(candidates)} eligible GPU(s) available."
            )
        candidates = candidates[:num_gpus]

    return candidates


def _partition_particles(
    total_n: int,
    weights: list[float],
    max_per_worker: int | None = None,
) -> tuple[list[int], list[int]]:
    """Partition total_n particles across K workers according to positive weights."""
    k = len(weights)
    w_sum = sum(weights)
    if w_sum <= 0.0:
        weights = [1.0] * k
        w_sum = float(k)

    raw = [total_n * (w / w_sum) for w in weights]
    counts = [max(1, int(math.floor(x))) for x in raw]
    if max_per_worker is not None:
        counts = [min(c, max_per_worker) for c in counts]

    # Distribute remainder to match total_n exactly
    diff = total_n - sum(counts)
    if diff > 0:
        order = sorted(range(k), key=lambda i: raw[i] - counts[i], reverse=True)
        idx = 0
        while diff > 0:
            wi = order[idx % k]
            if max_per_worker is None or counts[wi] < max_per_worker:
                counts[wi] += 1
                diff -= 1
            idx += 1
    elif diff < 0:
        order = sorted(range(k), key=lambda i: counts[i], reverse=True)
        idx = 0
        while diff < 0:
            wi = order[idx % k]
            if counts[wi] > 1:
                counts[wi] -= 1
                diff += 1
            idx += 1

    offsets = []
    acc = 0
    for c in counts:
        offsets.append(acc)
        acc += c
    return counts, offsets


class MultiGPUSimulation:
    """Single-process multi-GPU NVLink transport engine for 1-4+ GPUs on one node."""

    def __init__(
        self,
        model: openmc.Model,
        *,
        devices: list[torch.device],
        particles: int | None = None,
        cwd: str | Path = ".",
        precision: str = "float64",
        transport_mode: str = "persistent",
        steps_per_chunk: int = 32,
        block_size: int = 128,
        blocks_per_sm: int = 4,
        sort_active: bool = False,
        load_balance: bool = False,
    ):
        self.model = model
        self.devices = list(devices)
        self.num_gpus = len(self.devices)
        if self.num_gpus < 1:
            raise ValueError("MultiGPUSimulation requires at least 1 device.")

        self.cwd = Path(cwd)
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.precision = precision
        self.transport_mode = transport_mode
        self.steps_per_chunk = int(steps_per_chunk)
        self.block_size = int(block_size)
        self.blocks_per_sm = int(blocks_per_sm)
        self.sort_active = bool(sort_active)
        self.load_balance = bool(load_balance)

        self.n_particles = int(particles if particles is not None else model.settings.particles)
        self.n_batches = int(model.settings.batches)
        self.run_mode = model.settings.run_mode or "eigenvalue"
        self.is_eigenvalue = (self.run_mode == "eigenvalue")
        self.n_inactive = int(model.settings.inactive) if self.is_eigenvalue else 0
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
        self.workers: list[GPUSimulation] = []
        self.streams: list[torch.cuda.Stream] = []
        for rank, dev in enumerate(self.devices):
            w = GPUSimulation(
                model=model,
                particles=base_counts[rank],
                cwd=self.cwd,
                precision=precision,
                transport_mode=transport_mode,
                steps_per_chunk=steps_per_chunk,
                block_size=block_size,
                blocks_per_sm=blocks_per_sm,
                sort_active=sort_active,
                device=dev,
                pid_offset=base_offsets[rank],
                source_capacity=self.max_per_worker,
            )
            self.workers.append(w)
            self.streams.append(torch.cuda.Stream(device=dev))
        self.time_init = time.perf_counter() - t_init0
        self.time_read_xs = max(w.time_read_xs for w in self.workers)

    def _sync_all_streams(self) -> None:
        for stream in self.streams:
            stream.synchronize()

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
        host_rng: np.random.Generator,
    ) -> None:
        """Exact global Uniform Combing across all K GPUs with minimal NVLink boundary copies."""
        avail = [min(fiss_counts[k], self.workers[k].fiss_capacity) for k in range(self.num_gpus)]
        total_fiss = sum(avail)
        if total_fiss <= 0:
            raise RuntimeError("No fission sites were banked across GPUs in this generation.")

        prefixes = [0]
        for a in avail:
            prefixes.append(prefixes[-1] + a)

        teeth_distance = float(total_fiss) / float(self.n_particles)
        teeth_offset = float(host_rng.random()) * teeth_distance

        # Stage remote boundary transfers per (src_j -> dst_k) and execute local combs in place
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
                        )
                    else:
                        src_w = self.workers[j]
                        src_dev = src_w.device
                        fd = src_w.float_dtype
                        with torch.cuda.device(src_dev):
                            stage = (
                                torch.empty(cnt, dtype=fd, device=src_dev),
                                torch.empty(cnt, dtype=fd, device=src_dev),
                                torch.empty(cnt, dtype=fd, device=src_dev),
                                torch.empty(cnt, dtype=fd, device=src_dev),
                                torch.empty(cnt, dtype=fd, device=src_dev),
                                torch.empty(cnt, dtype=fd, device=src_dev),
                                torch.empty(cnt, dtype=torch.int32, device=src_dev),
                                torch.empty(cnt, dtype=fd, device=src_dev),
                            )
                            src_w.comb_slice_from_bank(
                                n_avail=avail[j],
                                n_dst=cnt,
                                teeth_offset=teeth_offset,
                                teeth_distance=teeth_distance,
                                global_dst_start=dst_start + s0,
                                bank_prefix_start=p_lo,
                                dst_write_offset=0,
                                dst_buffers=stage,
                            )
                            torch.cuda.synchronize(src_dev)
                        # Direct NVLink peer-to-peer copy into dst_w's source bank slice
                        dst_w.src_rx[s0:s1].copy_(stage[0], non_blocking=True)
                        dst_w.src_ry[s0:s1].copy_(stage[1], non_blocking=True)
                        dst_w.src_rz[s0:s1].copy_(stage[2], non_blocking=True)
                        dst_w.src_ux[s0:s1].copy_(stage[3], non_blocking=True)
                        dst_w.src_uy[s0:s1].copy_(stage[4], non_blocking=True)
                        dst_w.src_uz[s0:s1].copy_(stage[5], non_blocking=True)
                        dst_w.src_g[s0:s1].copy_(stage[6], non_blocking=True)
                        dst_w.src_wgt[s0:s1].copy_(stage[7], non_blocking=True)

        # Ensure all fission banks are visible before cross-GPU reads
        self._sync_all_streams()
        for k in range(self.num_gpus):
            _comb_for_dst(k)
        self._sync_all_streams()

    def _compute_global_entropy(self, fiss_counts: list[int]) -> float:
        if self.workers[0].entropy_mesh_params is None:
            return 0.0
        dev0 = self.workers[0].device
        with torch.cuda.device(dev0):
            total_hist = self.workers[0]._compute_entropy_counts(fiss_counts[0])
            for k in range(1, self.num_gpus):
                with torch.cuda.device(self.workers[k].device):
                    hk = self.workers[k]._compute_entropy_counts(fiss_counts[k])
                total_hist.add_(hk.to(dev0))
            nz = total_hist[total_hist > 0].to(torch.float64)
            if nz.numel() == 0:
                return 0.0
            p = nz / nz.sum()
            return float((-p * torch.log2(p)).sum().item())

    def run(self, output: bool = True, warmup: bool = False) -> Path:
        """Execute full multi-GPU simulation across all assigned GPUs and write statepoint."""
        warmup_time = 0.0
        if warmup:
            warmup_time = self.warmup_kernels()

        for w in self.workers:
            w.diag.zero_()
        for spec in self.workers[0].tallies_ir.specs:
            spec.sum_buf.zero_()
            spec.sum_sq_buf.zero_()
            spec.n_realizations = 0

        self._sync_all_streams()
        t_total0 = time.perf_counter()

        # Parallel initial source sampling with disjoint pid_offsets (eigenvalue only;
        # fixed source resamples fresh independent sites per batch).
        if self.is_eigenvalue:
            with ThreadPoolExecutor(max_workers=self.num_gpus) as pool:
                def _init_worker(k: int) -> None:
                    with torch.cuda.device(self.workers[k].device), torch.cuda.stream(self.streams[k]):
                        self.workers[k]._init_source(
                            n_particles=self.worker_counts[k],
                            pid_offset=self.worker_offsets[k],
                            source_gen_id=0,
                        )
                futs = [pool.submit(_init_worker, k) for k in range(self.num_gpus)]
                for f in futs:
                    f.result()
            self._sync_all_streams()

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

        lb_weights = [1.0] * self.num_gpus

        if output:
            dev_names = [f"{d}:{torch.cuda.get_device_name(d)}" for d in self.devices]
            print(
                f" OpenMC Multi-GPU Backend (PyTorch+Triton, {self.num_gpus} GPUs) | "
                f"Precision: {self.precision} | Mode: {self.transport_mode} | "
                f"LoadBalance: {self.load_balance}"
            )
            print(f" Devices: {', '.join(dev_names)}")
            if self.is_eigenvalue:
                print(" ====================>     K EIGENVALUE SIMULATION (GPU)     <====================")
                print("  Bat./Gen.      k       Entropy         Average k ")
                print("  =========   ========   ========   ====================")

        with ThreadPoolExecutor(max_workers=self.num_gpus) as pool:
            for b in range(1, self.n_batches + 1):
                is_active = (b > self.n_inactive)
                self._sync_all_streams()
                tb0 = time.perf_counter()

                # Launch all K GPUs concurrently on dedicated streams
                if not self.is_eigenvalue:
                    tsrc0 = time.perf_counter()
                    def _resample_worker(k: int) -> None:
                        w = self.workers[k]
                        st = self.streams[k]
                        with torch.cuda.device(w.device), torch.cuda.stream(st):
                            w._init_source(
                                n_particles=self.worker_counts[k],
                                pid_offset=self.worker_offsets[k],
                                source_gen_id=1_000_000 + b,
                            )
                        st.synchronize()
                    rfuts = [pool.submit(_resample_worker, k) for k in range(self.num_gpus)]
                    for f in rfuts:
                        f.result()
                    time_bank += time.perf_counter() - tsrc0

                tt0 = time.perf_counter()
                worker_times = [0.0] * self.num_gpus

                def _run_worker(k: int) -> None:
                    w = self.workers[k]
                    st = self.streams[k]
                    wt0 = time.perf_counter()
                    with torch.cuda.device(w.device), torch.cuda.stream(st):
                        w._run_generation_async(
                            b - 1,
                            keff,
                            score_tallies=is_active,
                            n_particles=self.worker_counts[k],
                            pid_offset=self.worker_offsets[k],
                        )
                    st.synchronize()
                    worker_times[k] = time.perf_counter() - wt0

                futs = [pool.submit(_run_worker, k) for k in range(self.num_gpus)]
                for f in futs:
                    f.result()
                time_transport += time.perf_counter() - tt0

                # Reduce global tallies [4] and fission counts across GPUs
                gb_sum = np.zeros(4, dtype=np.float64)
                fiss_counts = [0] * self.num_gpus
                for k, w in enumerate(self.workers):
                    gb_sum += w.global_batch.detach().cpu().numpy()
                    if self.is_eigenvalue:
                        fiss_counts[k] = int(w.fiss_count.item())
                gt_vals = gb_sum / float(self.n_particles)
                gt_last = gt_vals
                k_col, k_abs, k_tl, leak = (
                    float(gt_vals[0]), float(gt_vals[1]), float(gt_vals[2]), float(gt_vals[3])
                )

                # Optional adaptive load balancing for next generation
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
                    k_gen_list.append(k_tl)
                    tbank0 = time.perf_counter()
                    H = self._compute_global_entropy(fiss_counts)
                    if self.workers[0].entropy_mesh_params is not None:
                        entropy_list.append(H)
                    self._distributed_comb_nvlink(fiss_counts, next_counts, next_offsets, host_rng)
                    time_bank += time.perf_counter() - tbank0

                self.worker_counts = next_counts
                self.worker_offsets = next_offsets

                if is_active:
                    ttal0 = time.perf_counter()
                    n_realizations += 1
                    gt_sum += gt_vals
                    gt_sum_sq += gt_vals * gt_vals
                    if self.is_eigenvalue:
                        k_col_abs += k_col * k_abs
                        k_col_tra += k_col * k_tl
                        k_abs_tra += k_abs * k_tl

                    # Reduce all K active batch buffers onto GPU 0 BEFORE updating sum/sum_sq
                    if self.workers[0].tallies_ir.has_any_tally:
                        dev0 = self.workers[0].device
                        with torch.cuda.device(dev0):
                            buf0 = self.workers[0].tallies_ir.batch_buf
                            for k in range(1, self.num_gpus):
                                buf0.add_(self.workers[k].tallies_ir.batch_buf.to(dev0))
                            self.workers[0].tallies_ir.accumulate_batch(self.n_particles)
                            torch.cuda.synchronize(dev0)
                    time_tallies += time.perf_counter() - ttal0

                    if self.is_eigenvalue:
                        k_mean = gt_sum[2] / n_realizations
                        keff = k_mean
                        if n_realizations > 1:
                            k_var = max(
                                0.0, (gt_sum_sq[2] / n_realizations - k_mean * k_mean) / (n_realizations - 1)
                            )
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

        # Sum diagnostics across all workers
        self.lost_particles = sum(int(w.diag[0].item()) for w in self.workers)
        self.max_event_kills = sum(int(w.diag[1].item()) for w in self.workers)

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

        # Concatenate final source bank from all K GPUs
        source_bank = {}
        for attr, key in [
            ("src_rx", "rx"), ("src_ry", "ry"), ("src_rz", "rz"),
            ("src_ux", "ux"), ("src_uy", "uy"), ("src_uz", "uz"),
            ("src_g", "g"), ("src_wgt", "wgt"),
        ]:
            parts = [
                getattr(self.workers[k], attr)[: self.worker_counts[k]].detach().cpu().numpy()
                for k in range(self.num_gpus)
            ]
            source_bank[key] = np.concatenate(parts, axis=0)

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
            tallies_ir=self.workers[0].tallies_ir,
            runtime=runtime_dict,
            source_bank=source_bank,
            gpu_metadata={
                "device": ",".join(str(d) for d in self.devices),
                "device_name": torch.cuda.get_device_name(self.devices[0]),
                "num_gpus": self.num_gpus,
                "precision": self.precision,
                "transport_mode": self.transport_mode,
                "steps_per_chunk": self.steps_per_chunk,
                "block_size": self.block_size,
                "load_balance": int(self.load_balance),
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
            print("\n =======================>  MULTI-GPU TIMING STATISTICS  <=======================")
            print(f" Active GPUs                       = {self.num_gpus} ({', '.join(str(d) for d in self.devices)})")
            print(f" Total time in simulation          = {time_sim:.4e} seconds")
            print(f"   Time in transport only          = {time_transport:.4e} seconds")
            print(f"   Time synchronizing fission bank = {time_bank:.4e} seconds")
            print(f"   Time accumulating tallies       = {time_tallies:.4e} seconds")
            print(f" Calculation Rate (inactive)       = {inact_rate:,.1f} particles/second")
            print(f" Calculation Rate (active)         = {act_rate:,.1f} particles/second")
            print(f" Lost particles / max-event kills  = {self.lost_particles} / {self.max_event_kills}")
            if self.is_eigenvalue:
                print(f" Combined k-effective              = {k_combined[0]:.5f} +/- {k_combined[1]:.5f}")

        return sp_path


class DistributedGPUSimulation:
    """SPMD torch.distributed (NCCL over NVLink) driver for ``torchrun --nproc_per_node=K``."""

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
        self.seed = int(model.settings.seed if model.settings.seed is not None else 1)

        counts, offsets = _partition_particles(self.n_particles, [1.0] * self.world_size)
        self.local_n = counts[self.rank]
        self.local_offset = offsets[self.rank]
        self.all_counts = counts
        self.all_offsets = offsets

        self.worker = GPUSimulation(
            model=model,
            particles=self.local_n,
            cwd=self.cwd,
            precision=precision,
            transport_mode=transport_mode,
            steps_per_chunk=steps_per_chunk,
            block_size=block_size,
            blocks_per_sm=blocks_per_sm,
            sort_active=sort_active,
            device=self.device,
            pid_offset=self.local_offset,
        )

    def _distributed_comb_nccl(self, local_fiss: int, host_rng: np.random.Generator) -> None:
        """Exact global Uniform Combing across NCCL ranks using P2P boundary exchange."""
        avail_local = min(local_fiss, self.worker.fiss_capacity)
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

        # Compute (src_j -> dst_k) contiguous tooth slice ranges identically on every rank
        def _slice_for(dst_rank: int, src_rank: int) -> tuple[int, int]:
            if avail[src_rank] <= 0:
                return 0, 0
            d0 = self.all_offsets[dst_rank]
            d1 = d0 + self.all_counts[dst_rank]
            p_lo, p_hi = prefixes[src_rank], prefixes[src_rank + 1]
            # floor(teeth_offset + g * teeth_distance) in [p_lo, p_hi)
            g_lo = max(d0, int(math.ceil((p_lo - teeth_offset) / teeth_distance)))
            g_hi = min(d1, int(math.ceil((p_hi - teeth_offset) / teeth_distance)))
            # Exact boundary refinement against float rounding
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
        fd = w.float_dtype

        # Local in-place slice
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
            )

        # Remote slices via NCCL P2P batch_isend_irecv
        ops = []
        send_bufs = []
        recv_specs = []
        for peer in range(self.world_size):
            if peer == self.rank:
                continue
            # Outgoing slice from self.rank -> peer
            os0, os1 = _slice_for(peer, self.rank)
            if os1 > os0:
                cnt = os1 - os0
                stage = (
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=torch.int32, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
                )
                w.comb_slice_from_bank(
                    n_avail=avail[self.rank],
                    n_dst=cnt,
                    teeth_offset=teeth_offset,
                    teeth_distance=teeth_distance,
                    global_dst_start=self.all_offsets[peer] + os0,
                    bank_prefix_start=prefixes[self.rank],
                    dst_write_offset=0,
                    dst_buffers=stage,
                )
                send_bufs.append(stage)
                for buf in stage:
                    ops.append(dist.P2POp(dist.isend, buf, peer))

            # Incoming slice from peer -> self.rank
            is0, is1 = _slice_for(self.rank, peer)
            if is1 > is0:
                cnt = is1 - is0
                rbufs = (
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
                    torch.empty(cnt, dtype=torch.int32, device=self.device),
                    torch.empty(cnt, dtype=fd, device=self.device),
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
                w.src_g[is0:is1].copy_(rbufs[6])
                w.src_wgt[is0:is1].copy_(rbufs[7])

    def run(self, output: bool = True, warmup: bool = False) -> Path:
        """Execute distributed NCCL simulation; rank 0 writes statepoint.<N>.h5."""
        warmup_time = self.worker.warmup_kernels() if warmup else 0.0
        dist.barrier()

        self.worker.diag.zero_()
        for spec in self.worker.tallies_ir.specs:
            spec.sum_buf.zero_()
            spec.sum_sq_buf.zero_()
            spec.n_realizations = 0

        torch.cuda.synchronize(self.device)
        t_total0 = time.perf_counter()
        if self.is_eigenvalue:
            self.worker._init_source(source_gen_id=0)
            torch.cuda.synchronize(self.device)

        # Identical host RNG on every rank so global Uniform Combing teeth match
        host_rng = np.random.default_rng(self.seed + 987654321)
        keff = 1.0
        k_gen_list: list[float] = []
        entropy_list: list[float] = []

        gt_last = np.zeros(4, dtype=np.float64)
        gt_sum = np.zeros(4, dtype=np.float64)
        gt_sum_sq = np.zeros(4, dtype=np.float64)
        k_col_abs = k_col_tra = k_abs_tra = 0.0
        n_realizations = 0
        time_inactive = time_active = time_transport = time_bank = time_tallies = 0.0

        do_print = bool(output and self.rank == 0)
        if do_print:
            print(
                f" OpenMC Distributed GPU Backend (NCCL, {self.world_size} GPUs) | "
                f"Device: {torch.cuda.get_device_name(self.device)} | Precision: {self.worker.precision}"
            )

        for b in range(1, self.n_batches + 1):
            is_active = (b > self.n_inactive)
            torch.cuda.synchronize(self.device)
            tb0 = time.perf_counter()

            if not self.is_eigenvalue:
                tsrc0 = time.perf_counter()
                self.worker._init_source(source_gen_id=1_000_000 + b)
                torch.cuda.synchronize(self.device)
                time_bank += time.perf_counter() - tsrc0

            tt0 = time.perf_counter()
            self.worker._run_generation_async(b - 1, keff, score_tallies=is_active)
            dist.all_reduce(self.worker.global_batch, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize(self.device)
            time_transport += time.perf_counter() - tt0

            gt_vals = (self.worker.global_batch / float(self.n_particles)).detach().cpu().numpy()
            gt_last = gt_vals
            k_col, k_abs, k_tl, leak = (
                float(gt_vals[0]), float(gt_vals[1]), float(gt_vals[2]), float(gt_vals[3])
            )

            if self.is_eigenvalue:
                k_gen_list.append(k_tl)
                tbank0 = time.perf_counter()
                local_fiss = int(self.worker.fiss_count.item())
                H = 0.0
                if self.worker.entropy_mesh_params is not None:
                    hist = self.worker._compute_entropy_counts(local_fiss)
                    dist.all_reduce(hist, op=dist.ReduceOp.SUM)
                    nz = hist[hist > 0].to(torch.float64)
                    if nz.numel() > 0:
                        p = nz / nz.sum()
                        H = float((-p * torch.log2(p)).sum().item())
                    entropy_list.append(H)
                self._distributed_comb_nccl(local_fiss, host_rng)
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
                if self.worker.tallies_ir.has_any_tally:
                    dist.all_reduce(self.worker.tallies_ir.batch_buf, op=dist.ReduceOp.SUM)
                    if self.rank == 0:
                        self.worker.tallies_ir.accumulate_batch(self.n_particles)
                torch.cuda.synchronize(self.device)
                time_tallies += time.perf_counter() - ttal0
                if self.is_eigenvalue:
                    keff = gt_sum[2] / n_realizations
            else:
                if self.is_eigenvalue:
                    keff = k_tl

            tb_dt = time.perf_counter() - tb0
            if is_active:
                time_active += tb_dt
            else:
                time_inactive += tb_dt

            if do_print and self.is_eigenvalue:
                print(f"     {b:4d}/1    {k_tl:7.5f}   {H:8.5f}")

        dist.all_reduce(self.worker.diag, op=dist.ReduceOp.SUM)
        self.lost_particles = int(self.worker.diag[0].item())
        self.max_event_kills = int(self.worker.diag[1].item())

        sp_path = self.cwd / f"statepoint.{self.n_batches}.h5"
        if self.rank == 0:
            k_tl_mean = gt_sum[2] / max(1, n_realizations)
            k_tl_std = (
                math.sqrt(max(0.0, (gt_sum_sq[2] / n_realizations - k_tl_mean ** 2) / (n_realizations - 1)))
                if n_realizations > 1
                else float("inf")
            )
            k_combined = (
                compute_combined_keff(
                    n_realizations, gt_sum, gt_sum_sq,
                    k_col_abs, k_col_tra, k_abs_tra, k_tl_mean, k_tl_std,
                )
                if self.is_eigenvalue
                else (0.0, 0.0)
            )
            global_tallies = np.stack([gt_last, gt_sum, gt_sum_sq], axis=1)
            time_sim = time_inactive + time_active
            runtime_dict = {
                "total initialization": self.worker.time_init,
                "reading cross sections": self.worker.time_read_xs,
                "simulation": time_sim,
                "transport": time_transport,
                "inactive batches": time_inactive,
                "active batches": time_active,
                "synchronizing fission bank": time_bank,
                "sampling source sites": time_bank,
                "SEND-RECV source sites": 0.0,
                "accumulating tallies": time_tallies,
                "writing statepoints": 0.0,
                "total": time.perf_counter() - t_total0 + self.worker.time_init,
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
                tallies_ir=self.worker.tallies_ir,
                runtime=runtime_dict,
                source_bank=None,
                gpu_metadata={
                    "device": torch.cuda.get_device_name(self.device),
                    "num_gpus": self.world_size,
                    "distributed": 1,
                    "precision": self.worker.precision,
                    "transport_mode": self.worker.transport_mode,
                    "block_size": self.worker.block_size,
                    "lost_particles": self.lost_particles,
                    "max_event_kills": self.max_event_kills,
                },
            )
        dist.barrier()
        return sp_path
