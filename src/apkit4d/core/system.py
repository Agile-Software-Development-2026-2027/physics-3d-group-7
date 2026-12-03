"""System hardware helpers for worker process configuration."""

import os

import psutil


def physical_core_count() -> int:
    """Return the number of physical CPU cores (excluding SMT/hyperthreads).

    Falls back to logical CPU count when physical core detection is unavailable,
    and always returns at least 1.
    """
    try:
        cores = psutil.cpu_count(logical=False)
    except Exception:
        cores = None
    if cores is None or cores < 1:
        try:
            cores = psutil.cpu_count(logical=True)
        except Exception:
            cores = None
    if cores is None or cores < 1:
        cores = os.cpu_count()
    return max(1, cores or 1)


def default_worker_count() -> int:
    """Return the default number of parallel workers for this system.

    Leaves one physical core free for the OS/UI where possible, with a minimum of 1.
    """
    return max(1, physical_core_count() - 1)


def clamp_worker_count(workers: int) -> int:
    """Clamp a requested worker count to ``[1, physical_core_count()]``."""
    return max(1, min(workers, physical_core_count()))
