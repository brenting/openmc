"""Python-native GPU acceleration backend for OpenMC using PyTorch and Triton."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def is_gpu_available() -> bool:
    """Return True if PyTorch CUDA and Triton are available on this machine."""
    try:
        import torch
        import triton  # noqa: F401
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def get_device_info(device_index: int = 0) -> dict[str, Any]:
    """Return GPU hardware and PyTorch/Triton version metadata."""
    import torch
    import triton

    if not torch.cuda.is_available():
        return {"available": False}

    props = torch.cuda.get_device_properties(device_index)
    return {
        "available": True,
        "device_index": device_index,
        "name": props.name,
        "compute_capability": (props.major, props.minor),
        "total_memory_bytes": props.total_memory,
        "multi_processor_count": props.multi_processor_count,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "cuda_version": torch.version.cuda,
    }


def run_model(
    model,
    *,
    particles: int | None = None,
    cwd: str | Path = ".",
    output: bool = True,
    precision: str = "float64",
    steps_per_chunk: int = 32,
    block_size: int = 128,
    sort_active: bool = False,
    device: str = "cuda",
    warmup: bool = False,
) -> Path:
    """Run an OpenMC Model on the GPU and write an OpenMC-compatible statepoint.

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
        Transport arithmetic precision. ``'float64'`` uses FP64 everywhere;
        ``'mixed'`` uses FP32 for transport physics with FP64 k-eff/tally
        reductions and geometry coincidence guards.
    steps_per_chunk : int, optional
        Maximum transport events per particle per GPU kernel launch before
        active-particle compaction.
    block_size : int, optional
        Triton thread block size (power of two, e.g., 128 or 256).
    sort_active : bool, optional
        If True, sort surviving active particles by energy group between chunks.
    device : str, optional
        PyTorch CUDA device string (default ``'cuda'``).
    warmup : bool, optional
        If True, run a tiny 1-batch warmup before timing so Triton JIT
        compilation is excluded from steady-state transport timers.

    Returns
    -------
    Path
        Path to the generated ``statepoint.<N>.h5`` file.
    """
    from .engine import GPUSimulation

    sim = GPUSimulation(
        model=model,
        particles=particles,
        cwd=cwd,
        precision=precision,
        steps_per_chunk=steps_per_chunk,
        block_size=block_size,
        sort_active=sort_active,
        device=device,
    )
    return sim.run(output=output, warmup=warmup)


__all__ = [
    "is_gpu_available",
    "get_device_info",
    "run_model",
]
