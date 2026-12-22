"""Training presets and measurements shared by the terminal and desktop."""

from typing import Any

import numpy as np

from jineta.escuadron.referee import FINISHED
from jineta.picadero.training import endings
from taller.progress import BATCH

PRESETS = {"Quick": 24 * BATCH, "Standard": 96 * BATCH, "Extended": 192 * BATCH}


def measure(
    status: np.ndarray, times: np.ndarray, crossed: np.ndarray, clearance: np.ndarray
) -> dict[str, Any]:
    """Summarise the entire measurement. Times and gaps use successful laps."""
    done = np.asarray(status) == FINISHED
    counts = endings(status, crossed)
    result: dict[str, Any] = dict(counts, n=len(done), seconds=None, clearance=None)
    if np.any(done):
        result["seconds"] = float(np.mean(np.asarray(times)[done]))
        closest = float(np.min(np.asarray(clearance)[done]))
        if np.isfinite(closest):
            result["clearance"] = closest
    return result


def warning(teacher: dict[str, Any], policy: dict[str, Any]) -> str:
    """Compare counts on the same measuring drones, before rounding."""
    if policy["finished"] < teacher["finished"]:
        return (
            "Warning: fewer drones finished and stopped with the policy "
            f"({policy['finished']}) than with the teacher ({teacher['finished']})."
        )
    return ""
