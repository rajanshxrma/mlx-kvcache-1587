"""Shared validation and I/O helpers for the benchmark harnesses."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Optional

_MISSING = object()


def positive_int(value: str) -> int:
    """Argparse type for strictly positive integer inputs."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {parsed}")
    return parsed


def receipt_validation_error(path: Path, expected: dict) -> Optional[str]:
    """Return a human-readable validation error, or ``None`` for a valid receipt."""
    path = Path(path)
    if not path.exists():
        return "missing"

    try:
        with path.open() as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        return f"unreadable JSON: {exc}"

    if not isinstance(data, dict):
        return f"expected a JSON object, got {type(data).__name__}"

    for key, wanted in expected.items():
        # Three original Phase A receipts predate the explicit ``presize:
        # false`` field. Treat that one missing value as its historical
        # default while still requiring every scientific identity field.
        actual = data.get(key, False if key == "presize" else _MISSING)
        if actual is _MISSING:
            return f"missing identity field {key!r}"
        if type(actual) is not type(wanted) or actual != wanted:
            return f"{key!r} is {actual!r}, expected {wanted!r}"

    peak_bytes = data.get("peak_bytes")
    peak_gb = data.get("peak_gb")
    if (
        not isinstance(peak_bytes, (int, float))
        or isinstance(peak_bytes, bool)
        or not math.isfinite(peak_bytes)
        or peak_bytes <= 0
    ):
        return f"invalid peak_bytes {peak_bytes!r}"
    if (
        not isinstance(peak_gb, (int, float))
        or isinstance(peak_gb, bool)
        or not math.isfinite(peak_gb)
        or peak_gb <= 0
    ):
        return f"invalid peak_gb {peak_gb!r}"
    if not math.isclose(peak_gb, peak_bytes / 1e9, rel_tol=0, abs_tol=1e-12):
        return (
            f"peak_gb {peak_gb!r} does not match "
            f"peak_bytes / 1e9 ({peak_bytes / 1e9!r})"
        )

    for key in ("mlx_version", "mlx_lm_version", "timestamp"):
        if not isinstance(data.get(key), str) or not data[key]:
            return f"missing or invalid provenance field {key!r}"

    return None


def load_valid_receipt(path: Path, expected: dict) -> Optional[dict]:
    """Load a receipt only when it matches the requested scientific cell."""
    if receipt_validation_error(path, expected) is not None:
        return None
    with Path(path).open() as f:
        return json.load(f)


def write_json_atomic(path: Path, data) -> None:
    """Write JSON without leaving a partial receipt if the process is interrupted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output_mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    fd, temp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w") as f:
            os.fchmod(f.fileno(), output_mode)
            json.dump(data, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
