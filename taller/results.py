"""Training presets and measurements shared by the terminal and desktop."""

from typing import Any

import numpy as np

from jineta.escuadron.referee import FINISHED
from jineta.picadero.training import endings, thirds
from taller.progress import BATCH

PRESETS = {"Quick": 24 * BATCH, "Standard": 96 * BATCH, "Extended": 192 * BATCH}


def measure(
    status: np.ndarray,
    times: np.ndarray,
    crossed: np.ndarray,
    clearance: np.ndarray,
    hover_thrust: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarise the entire measurement. Times and gaps use successful laps.
    With the drones' hover thrusts, also by thirds of thrust (phase 20)."""
    done = np.asarray(status) == FINISHED
    counts = endings(status, crossed)
    result: dict[str, Any] = dict(counts, n=len(done), seconds=None, clearance=None)
    if np.any(done):
        result["seconds"] = float(np.mean(np.asarray(times)[done]))
        closest = float(np.min(np.asarray(clearance)[done]))
        if np.isfinite(closest):
            result["clearance"] = closest
    if hover_thrust is not None:
        result["thirds"] = thirds(hover_thrust, status, times)
    return result


def thirds_words(parts: list[dict[str, Any]]) -> str:
    """The thirds of a measurement as one line."""
    words = []
    for name, part in zip(("weakest", "middle", "strongest"), parts, strict=True):
        share = 100 * part["finished"] / part["n"] if part["n"] else 0.0
        lap = "" if part["seconds"] is None else f" in {part['seconds']:.2f} s"
        words.append(f"{name} {share:.0f} %{lap}")
    return "  by thirds of thrust: " + ", ".join(words)


def warning(teacher: dict[str, Any], policy: dict[str, Any]) -> str:
    """Compare counts on the same measuring drones, before rounding."""
    if policy["finished"] < teacher["finished"]:
        return (
            "Warning: fewer drones finished and stopped with the policy "
            f"({policy['finished']}) than with the teacher ({teacher['finished']})."
        )
    return ""
