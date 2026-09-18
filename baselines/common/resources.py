"""Host-memory detection and memory-aware worker sizing, shared by the bl_bbs runners.

Each scenario worker is a spawned process that reloads the whole map and rebuilds its own
occupancy grids, FFTs and KD-tree (and run_camera keeps a second copy of the map), so the
pool's footprint scales with the worker count. With the default ``--workers 0`` meaning "all
cores", a map larger than the dev one can exhaust memory and kill the run. `cap_workers`
bounds the count by the host's actual memory ceiling.
"""

import os


def available_memory_bytes():
    """Best-effort ceiling (bytes) on memory this process may use.

    The tightest of any cgroup limit and physical RAM, so a container is bounded by its own
    limit rather than the host's. Returns None when nothing can be read.
    """
    limits = []
    for path in ("/sys/fs/cgroup/memory.max",
                 "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as f:
                value = f.read().strip()
            if value and value != "max":
                limits.append(int(value))
        except (OSError, ValueError):
            continue
    try:
        limits.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        pass
    return min(limits) if limits else None


def cap_workers(requested, n_scenarios, per_worker_bytes, max_fraction=0.6):
    """Bound the scenario-worker count so the pool cannot exhaust memory.

    `per_worker_bytes` estimates one worker; when the host's memory ceiling is known we admit
    only as many workers as `max_fraction` of it allows. `requested` of 0 means "auto" (all
    cores). An explicit count is still clamped: an unbounded default is the failure this
    guards, and an explicit value is not a memory measurement.
    """
    available = available_memory_bytes()
    base = requested if requested and requested > 0 else (os.cpu_count() or 1)
    if available is not None and per_worker_bytes > 0:
        by_memory = max(1, int((available * max_fraction) // per_worker_bytes))
        base = min(base, by_memory)
    return max(1, min(base, n_scenarios))
