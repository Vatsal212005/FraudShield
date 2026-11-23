"""Machine-local resource limits for optional jobs."""

import psutil

MIN_AVAILABLE_GIB = 4
MAX_UTILIZATION = 87.5


def check_headroom(stage: str) -> None:
    memory = psutil.virtual_memory()
    available = memory.available / 2**30
    if available < MIN_AVAILABLE_GIB or memory.percent >= MAX_UTILIZATION:
        raise MemoryError(f"{stage}: {available:.2f} GiB available, {memory.percent:.1f}% used. "
                          f"Requires {MIN_AVAILABLE_GIB} GiB available and below {MAX_UTILIZATION}% utilization.")


if __name__ == "__main__":
    check_headroom("engineering preflight")
