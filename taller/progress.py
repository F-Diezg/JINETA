"""One small snapshot per stage or PPO update, outside the viewer's laps."""

import json
import math
import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from jineta.picadero.teacher import DEMONSTRATORS, TEACHER_PPO

BATCH = DEMONSTRATORS * TEACHER_PPO.rollout_steps
PROGRESS = Path("jineta/progress.json")


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Readers see either the previous snapshot or the complete new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        # A Windows reader can briefly have the old file open.
        for attempt in range(10):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.02)
    finally:
        temporary.unlink(missing_ok=True)


class Progress:
    """Count work done by PPO, independently of the chosen agent's age."""

    def __init__(self, steps: int, begin: float):
        self.begin = begin
        self.folder: Path | None = None
        updates = -(-steps // BATCH)
        self.data: dict[str, Any] = dict(
            steps=0,
            updates=0,
            total=updates * BATCH,
            total_updates=updates,
            remaining=None,
        )

    def stage(self, stage: str, **values: Any) -> None:
        """Publish the current stage and any fresh measurements."""
        self.data.update(
            stage=stage, elapsed=time.perf_counter() - self.begin, **values
        )
        if self.folder:
            write_json(self.folder / PROGRESS, self.data)

    def update(self, row: dict[str, Any]) -> str:
        """Keep the last validation through updates with no evaluation."""
        i = row["iteration"]
        total = self.data["total_updates"]
        if row.get("eval_status") is not None:
            lap = row.get("eval_lap_time")
            self.data.update(
                validation=row["eval_status"],
                lap=lap if lap is not None and math.isfinite(lap) else None,
            )
        left = row["seconds"] * (total - i) / i if i else None
        self.stage("ppo", steps=row["steps"], updates=i, remaining=left)
        words = f"PPO {i}/{total} ({i / total:.1%}), "
        words += f"{row['steps']:,}/{self.data['total']:,} steps"
        if left is not None:
            words += f", {left:.0f} s of PPO left (estimate)"
        if row.get("eval_status") is not None:
            words += f", {row['eval_status']} drawn drones"
            if self.data["lap"] is not None:
                words += f" in {self.data['lap']:.2f} s"
        return words
