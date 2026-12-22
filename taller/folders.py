"""Own one destination at a time and publish replacements only on success."""

import json
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from taller.progress import PROGRESS, write_json

SUMMARY = Path("jineta/summary.json")


def safe_name(label: str) -> str:
    """A single portable file component, even for a name from a YAML file."""
    name = re.sub(r"[^\w .-]+", "_", label).strip(" .")[:100].rstrip(" .")
    if not name or re.match(r"^(CON|PRN|AUX|NUL|COM\d|LPT\d)(\.|$)", name, re.I):
        name = "run_" + name
    return name


def snapshot(path: Path) -> dict[str, Any]:
    """Read an optional metadata file without treating it as a recording."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def lock_path(out: Path) -> Path:
    """Sibling reservation shared by desktop and terminal writers."""
    return out.with_name(f".{out.name}.jineta-lock")


def numbered(out: Path) -> Path:
    """Suggest a free destination. The writer reserves it independently."""
    candidate = out
    i = 1
    while candidate.exists() or candidate.is_symlink() or lock_path(candidate).exists():
        i += 1
        candidate = out.with_name(f"{out.name}_{i:03d}")
    return candidate


def recognised(out: Path) -> bool:
    """Only completed Jineta runs can be replaced, including phase 17 runs."""
    if out.is_symlink() or out.is_junction() or not out.is_dir():
        return False
    if not (out / "policy.npz").is_file() or not (out / "2_training/log.csv").is_file():
        return False
    if not (out / "1_teacher/laps").is_dir():
        return False
    if (out / PROGRESS).exists():
        return snapshot(out / PROGRESS).get("stage") == "completed"
    return (out / "3_policy/laps").is_dir()


@contextmanager
def destination(out: Path, overwrite: bool):
    """Yield the live folder. Keep the previous run as a unique sibling."""
    if not out.name or out.name == ".." or out.is_symlink() or out.is_junction():
        raise ValueError("Choose an ordinary run folder.")
    out.parent.mkdir(exist_ok=True, parents=True)
    lock = lock_path(out)
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise ValueError(f"{out} is reserved by another training.") from None
    try:
        replacing = out.exists() and (not out.is_dir() or any(out.iterdir()))
        if replacing and (not overwrite or not recognised(out)):
            raise ValueError(
                f"{out} holds an earlier run or unrelated files. "
                "Use a new folder or --overwrite for a completed run."
            )
        work = out.with_name(f"{out.name}.partial-{uuid4().hex}") if replacing else out
        work.mkdir(exist_ok=not replacing)
        yield work
        if replacing:
            if not recognised(out) or not recognised(work):
                raise ValueError("Cannot replace an incomplete run.")
            previous = out.with_name(f"{out.name}.previous-{uuid4().hex}")
            out.rename(previous)
            try:
                work.rename(out)
            except OSError:
                previous.rename(out)
                raise
    finally:
        lock.unlink(missing_ok=True)


def save_summary(out: Path, state: dict[str, Any]) -> None:
    """Keep the final settings, duration and full measurement for reopening."""
    write_json(out / SUMMARY, {"format": "jineta-19", **state})
