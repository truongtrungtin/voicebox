"""Measure and release this process's CUDA memory, never creating a CUDA context (#378)."""

from __future__ import annotations

import gc
from types import ModuleType

_MIB = 1024 * 1024


def _initialized_torch() -> ModuleType | None:
    """``torch`` once this process has a CUDA context, else None: measuring must not create one."""
    try:
        import torch  # lazy: heavy import
    except ImportError:
        return None
    return torch if torch.cuda.is_initialized() else None


def _mib(value: int) -> int:
    return round(value / _MIB)


def _device_used_mib(torch: ModuleType) -> int:
    free, total = torch.cuda.mem_get_info()
    return _mib(total - free)


def reset_peak() -> None:
    """Start a new peak for :func:`release`'s ``peak_reserved_mib``."""
    torch = _initialized_torch()
    if torch is not None:
        torch.cuda.reset_peak_memory_stats()


def release() -> dict[str, int] | None:
    """Give the allocator's cached blocks and the cuBLAS workspaces back to the device.

    Call it after the models are unloaded and while no model call runs: freed
    blocks stay reserved, and cuBLAS keeps its workspaces, until emptied. Only
    the CUDA context stays. Returns the numbers in MiB, or None without a context.
    """
    torch = _initialized_torch()
    if torch is None:
        return None
    cuda = torch.cuda
    cuda.synchronize()
    numbers = {
        "peak_reserved_mib": _mib(cuda.max_memory_reserved()),
        "reserved_before_mib": _mib(cuda.memory_reserved()),
        "device_used_before_mib": _device_used_mib(torch),
    }
    gc.collect()
    clear_cublas_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear_cublas_workspaces is not None:
        clear_cublas_workspaces()
    cuda.empty_cache()
    numbers["reserved_after_mib"] = _mib(cuda.memory_reserved())
    numbers["allocated_after_mib"] = _mib(cuda.memory_allocated())
    numbers["device_used_after_mib"] = _device_used_mib(torch)
    return numbers
