"""Python-native GPU acceleration backend for OpenMC using PyTorch and Triton."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable


def is_gpu_available() -> bool:
    """Return True if PyTorch CUDA and Triton are available on this machine."""
    try:
        import torch
        import triton  # noqa: F401
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def get_device_info(device_index: int = 0) -> dict[str, Any]:
    """Return GPU hardware, multi-GPU count, P2P/NVLink matrix, and PyTorch/Triton metadata."""
    import torch
    import triton

    if not torch.cuda.is_available():
        return {"available": False, "device_count": 0}

    count = int(torch.cuda.device_count())
    props = torch.cuda.get_device_properties(device_index)
    info: dict[str, Any] = {
        "available": True,
        "device_count": count,
        "device_index": device_index,
        "name": props.name,
        "compute_capability": (props.major, props.minor),
        "total_memory_bytes": props.total_memory,
        "multi_processor_count": props.multi_processor_count,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "cuda_version": torch.version.cuda,
    }
    if count > 1:
        info["all_devices"] = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "free_memory_bytes": int(torch.cuda.mem_get_info(i)[0]),
                "total_memory_bytes": int(torch.cuda.mem_get_info(i)[1]),
            }
            for i in range(count)
        ]
        info["p2p_matrix"] = [
            [bool(torch.cuda.can_device_access_peer(i, j)) if i != j else True for j in range(count)]
            for i in range(count)
        ]
    return info


def run_model(
    model,
    *,
    particles: int | None = None,
    cwd: str | Path = ".",
    output: bool = True,
    precision: str = "float64",
    transport_mode: str = "persistent",
    steps_per_chunk: int = 32,
    block_size: int | None = None,
    blocks_per_sm: int = 4,
    sort_active: bool = False,
    device: str = "cuda",
    devices: str | int | Iterable[int | str] | None = None,
    num_gpus: int | None = None,
    min_free_memory_gb: float | None = None,
    load_balance: bool = False,
    distributed: bool | None = None,
    warmup: bool = False,
    specialize_kernel: bool = True,
) -> Path:
    """Run an OpenMC Model on 1 or more CUDA GPUs and write an OpenMC-compatible statepoint.

    Parameters
    ----------
    model : openmc.Model
        OpenMC model configured in multi-group mode.
    particles : int, optional
        Override ``model.settings.particles`` if provided.
    cwd : str or Path, optional
        Working directory where outputs (``statepoint.<N>.h5``) are written.
    output : bool, optional
        Print progress and summary tables to stdout.
    precision : {'float64', 'mixed'}, optional
        Transport arithmetic precision (default ``'float64'``, recommended on H200).
    transport_mode : {'persistent', 'chunked'}, optional
        ``'persistent'`` (default) uses a single-launch work-stealing Triton kernel
        with dynamic lane refill and zero host-device syncs per generation.
        ``'chunked'`` runs chunked launches with PyTorch compaction/sorting.
    steps_per_chunk : int, optional
        Maximum transport events per particle per launch in ``'chunked'`` mode.
    block_size : int, optional
        Triton thread block size (power of two, e.g., 128 or 256).
    blocks_per_sm : int, optional
        Persistent grid occupancy multiplier per SM (default 4 -> 528 blocks on H200).
    sort_active : bool, optional
        If True in ``'chunked'`` mode, sort active particles by energy group.
    device : str, optional
        Single CUDA device string (default ``'cuda'``), used when ``devices`` and
        ``num_gpus`` are not specified.
    devices : 'auto', int, str, or sequence, optional
        Multi-GPU device specification (e.g. ``'auto'`` for all visible GPUs,
        ``[0, 1, 2, 3]``, ``'0,2'``, or an integer GPU count).
    num_gpus : int, optional
        Select this many eligible GPUs (1..N, picking freest VRAM first when auto).
    min_free_memory_gb : float, optional
        Minimum free VRAM (GiB) required for a GPU to be selected automatically.
    load_balance : bool, optional
        Adaptively rebalance particle shares across GPUs between generations on shared nodes.
    distributed : bool, optional
        Force ``torch.distributed`` (NCCL) mode; defaults to auto-detecting ``WORLD_SIZE > 1``.
    warmup : bool, optional
        If True, run a tiny warmup before timing so Triton JIT compile is excluded.

    Returns
    -------
    Path
        Path to the generated ``statepoint.<N>.h5`` file.
    """
    energy_mode = model.settings.energy_mode or "continuous-energy"
    if energy_mode == "continuous-energy":
        from .ce_engine import CEGPUSimulation
        from .ce_multi_gpu import DistributedCEGPUSimulation, MultiCEGPUSimulation
        from .multi_gpu import resolve_devices as _resolve_devs

        use_dist = (
            bool(distributed)
            if distributed is not None
            else (int(os.environ.get("WORLD_SIZE", "1")) > 1)
        )
        if use_dist:
            sim = DistributedCEGPUSimulation(
                model=model,
                particles=particles,
                cwd=cwd,
                transport_mode=transport_mode,
                block_size=block_size,
                blocks_per_sm=blocks_per_sm,
                sort_active=sort_active,
            )
            return sim.run(output=output, warmup=warmup)

        if devices is not None or num_gpus is not None or min_free_memory_gb is not None:
            resolved = _resolve_devs(
                devices if devices is not None else "auto",
                num_gpus=num_gpus,
                min_free_memory_gb=min_free_memory_gb,
            )
            if len(resolved) > 1:
                sim = MultiCEGPUSimulation(
                    model=model,
                    devices=resolved,
                    particles=particles,
                    cwd=cwd,
                    transport_mode=transport_mode,
                    block_size=block_size,
                    blocks_per_sm=blocks_per_sm,
                    sort_active=sort_active,
                    load_balance=load_balance,
                )
                return sim.run(output=output, warmup=warmup)
            target_device = resolved[0]
        else:
            target_device = device

        sim = CEGPUSimulation(
            model=model,
            particles=particles,
            cwd=cwd,
            transport_mode=transport_mode,
            block_size=block_size,
            blocks_per_sm=blocks_per_sm,
            sort_active=sort_active,
            device=target_device,
            specialize_kernel=specialize_kernel,
        )
        return sim.run(output=output, warmup=warmup)

    from .engine import GPUSimulation
    from .multi_gpu import DistributedGPUSimulation, MultiGPUSimulation, resolve_devices

    use_dist = (
        bool(distributed)
        if distributed is not None
        else (int(os.environ.get("WORLD_SIZE", "1")) > 1)
    )
    mg_block_size = 128 if block_size is None else int(block_size)
    if use_dist:
        sim = DistributedGPUSimulation(
            model=model,
            particles=particles,
            cwd=cwd,
            precision=precision,
            transport_mode=transport_mode,
            steps_per_chunk=steps_per_chunk,
            block_size=mg_block_size,
            blocks_per_sm=blocks_per_sm,
            sort_active=sort_active,
        )
        return sim.run(output=output, warmup=warmup)

    if devices is not None or num_gpus is not None or min_free_memory_gb is not None:
        resolved = resolve_devices(
            devices if devices is not None else "auto",
            num_gpus=num_gpus,
            min_free_memory_gb=min_free_memory_gb,
        )
        if len(resolved) > 1:
            sim = MultiGPUSimulation(
                model=model,
                devices=resolved,
                particles=particles,
                cwd=cwd,
                precision=precision,
                transport_mode=transport_mode,
                steps_per_chunk=steps_per_chunk,
                block_size=mg_block_size,
                blocks_per_sm=blocks_per_sm,
                sort_active=sort_active,
                load_balance=load_balance,
            )
            return sim.run(output=output, warmup=warmup)
        target_device = resolved[0]
    else:
        target_device = device

    sim = GPUSimulation(
        model=model,
        particles=particles,
        cwd=cwd,
        precision=precision,
        transport_mode=transport_mode,
        steps_per_chunk=steps_per_chunk,
        block_size=mg_block_size,
        blocks_per_sm=blocks_per_sm,
        sort_active=sort_active,
        device=target_device,
    )
    return sim.run(output=output, warmup=warmup)


def resolve_devices(*args, **kwargs):
    from .multi_gpu import resolve_devices as _resolve
    return _resolve(*args, **kwargs)


__all__ = [
    "is_gpu_available",
    "get_device_info",
    "resolve_devices",
    "run_model",
]
