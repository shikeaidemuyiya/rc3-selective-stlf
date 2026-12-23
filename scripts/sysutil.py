"""Shared resource-governance helpers: bind CPU to cores 8-15, BelowNormal priority."""
import os


def govern(cores=range(8, 16)):
    """Bind current process to given logical cores and lower priority to BelowNormal."""
    try:
        import psutil
        p = psutil.Process(os.getpid())
        p.cpu_affinity(list(cores))
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        return {"affinity": list(p.cpu_affinity()), "priority": "below_normal"}
    except Exception as e:  # pragma: no cover
        return {"error": repr(e)}
