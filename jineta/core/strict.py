"""Strict reading of the files a user writes (courses, drones).

A file written by hand is read strictly: an unknown key, a missing key, a value
of the wrong type or size is an error that says where it is (for example
`gates[1].width` or `vehicle.rotors[2].position`). A typo never passes
silently. These helpers take the contents of a YAML file (dicts, lists,
numbers, text) and raise `FileError` with that place in the message; each kind
of file has its own subclass (`CourseError`, `DroneError`).

YAML reads `1e-3` as text, not as a number (its numbers need a dot and a sign
in the exponent: `1.0e-3`); the error says so.
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


class FileError(ValueError):
    """A file that cannot be used as written; the message says where."""


def keys(
    data: Any, where: str, required: Sequence[str], optional: Sequence[str] = ()
) -> dict:
    """`data` as a mapping with every required key and no unknown one."""
    if not isinstance(data, dict):
        raise FileError(f"{where}: must be a mapping of keys to values")
    unknown = [k for k in data if k not in required and k not in optional]
    if unknown:
        allowed = ", ".join([*required, *optional])
        raise FileError(f"{where}: unknown key '{unknown[0]}' (expected: {allowed})")
    missing = [k for k in required if k not in data]
    if missing:
        raise FileError(f"{where}: missing key '{missing[0]}'")
    return data


def shape(data: Any, where: str, shapes: Sequence[str]) -> str:
    """The `shape` key of a mapping, one of `shapes`."""
    if not isinstance(data, dict) or "shape" not in data:
        raise FileError(f"{where}: missing key 'shape' (one of {', '.join(shapes)})")
    value = data["shape"]
    if value not in shapes:
        raise FileError(f"{where}.shape: '{value}' is not one of {', '.join(shapes)}")
    return value


def text(value: Any, where: str) -> str:
    """A non-empty text, without its surrounding spaces."""
    if not isinstance(value, str) or not value.strip():
        raise FileError(f"{where}: must be a non-empty text")
    return value.strip()


def number(value: Any, where: str) -> float:
    """A finite number (not a bool: `true` is not a number in a file)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        hint = ""
        if isinstance(value, str):
            try:
                float(value)
                hint = " (YAML reads a number like 1e-3 as text: write 1.0e-3)"
            except ValueError:
                pass
        raise FileError(f"{where}: must be a number, not {value!r}{hint}")
    if not np.isfinite(value):
        raise FileError(f"{where}: must be finite")
    return float(value)


def positive(value: Any, where: str) -> float:
    """A number > 0."""
    result = number(value, where)
    if not result > 0.0:
        raise FileError(f"{where}: must be > 0")
    return result


def non_negative(value: Any, where: str) -> float:
    """A number >= 0."""
    result = number(value, where)
    if not result >= 0.0:
        raise FileError(f"{where}: must be >= 0")
    return result


def integer(value: Any, where: str, least: int = 0) -> int:
    """A whole number >= `least`."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise FileError(f"{where}: must be a whole number, not {value!r}")
    if value < least:
        raise FileError(f"{where}: must be >= {least}")
    return value


def vector(value: Any, size: int, where: str) -> np.ndarray:
    """A list of `size` numbers."""
    if not isinstance(value, list) or len(value) != size:
        raise FileError(f"{where}: must be a list of {size} numbers")
    return np.array([number(v, f"{where}[{i}]") for i, v in enumerate(value)])


def items(value: Any, where: str, least: int = 0) -> list:
    """A list of at least `least` entries (None, a key left empty, is [])."""
    if value is None:
        value = []
    if not isinstance(value, list) or len(value) < least:
        some = f" of at least {least}" if least else ""
        raise FileError(f"{where}: must be a list{some}")
    return value


def build(make: Callable[[], Any], where: str) -> Any:
    """Call a constructor; its own ValueError becomes a FileError at `where`."""
    try:
        return make()
    except FileError:
        raise
    except ValueError as error:
        raise FileError(f"{where}: {error}") from None
