"""
core/io.py — JSON serialization and deserialization of benchmark results.

Enables the "plot-only" workflow: run once, save JSON, then regenerate
any figure in <5 seconds without re-executing the benchmark.

Result files are small (~10–50 KB per experiment) and should be committed
to git so that paper numbers are permanently reproducible.
"""

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from exp.core.types import BenchResult


# ── Serialization helpers ─────────────────────────────────────────────────────

def _serialize(obj):
    """Recursively convert BenchResult instances to JSON-safe dicts."""
    if isinstance(obj, BenchResult):
        return obj.to_dict()
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize(v) for v in obj]
    return obj


def _deserialize(obj):
    """Recursively restore BenchResult from dicts tagged with __bench__."""
    if isinstance(obj, dict):
        if obj.get("__bench__"):
            return BenchResult.from_dict(obj)
        return {k: _deserialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deserialize(v) for v in obj]
    return obj


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


# ── Public API ────────────────────────────────────────────────────────────────

def save_results(
    results: dict,
    path: Path,
    metadata: Optional[dict] = None,
) -> None:
    """Serialize *results* (nested dict with BenchResult leaves) to JSON.

    The file includes a ``_meta`` header recording provenance information
    (timestamp, git SHA, Python version, platform) so that result files
    are self-documenting.

    Args:
        results:  Nested dict as returned by run_* orchestrators.
        path:     Destination file path. Parent directories are created.
        metadata: Optional extra key-value pairs added to ``_meta``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "_meta": {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "git_sha": _git_sha(),
            "python": sys.version,
            "platform": platform.platform(),
            **(metadata or {}),
        },
        "data": _serialize(results),
    }
    path.write_text(json.dumps(payload, indent=2))
    print(f"  Results saved → {path}")


def load_results(path: Path) -> dict:
    """Load a result file written by :func:`save_results`.

    Returns:
        The ``data`` subtree of the JSON file, with BenchResult objects
        fully restored from their serialized form.

    Raises:
        FileNotFoundError: if *path* does not exist.
        KeyError: if the file lacks the expected ``data`` key.
    """
    path = Path(path)
    raw = json.loads(path.read_text())
    meta = raw.get("_meta", {})
    print(f"  Loaded {path.name}  (saved {meta.get('saved_at', '?')}, git {meta.get('git_sha', '?')})")
    return _deserialize(raw["data"])


def list_result_files(json_dir: Path) -> list:
    """Return all ``*.json`` files in *json_dir*, sorted newest-first."""
    json_dir = Path(json_dir)
    if not json_dir.exists():
        return []
    return sorted(json_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
