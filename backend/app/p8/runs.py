"""Read-only access to the PyTorch project's run directory.

Layout this expects under ``P8_RUNS_DIR`` (one sub-directory per run)::

    <run>/history.json            list of eval checkpoints
    <run>/scaling_decisions.json  reference / this_run / reasons
    <run>/model_config.json       the LogoConfig dataclass, serialised
    <run>/checkpoint.pt           optional; only its file metadata is read
    <run>/<name>.json             optional; a scripts/finetune.py --out result

Nothing here writes, and ``checkpoint.pt`` is never deserialised — the web
backend has no torch and must not load model weights. Files are parsed on
request and cached for ``P8_CACHE_SECONDS``, keyed on the path plus the file's
size and mtime, so a run that is still training shows fresh numbers without the
dashboard re-parsing on every poll.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

# path -> (expires_at, size, mtime_ns, parsed JSON)
_cache: dict[Path, tuple[float, int, int, Any]] = {}

# A run is its directory name. Only these characters, so a name from a URL can
# never climb out of the runs directory or name a device.
_SAFE_NAME = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")

HISTORY_FILE = "history.json"
SCALING_FILE = "scaling_decisions.json"
CONFIG_FILE = "model_config.json"
CHECKPOINT_FILE = "checkpoint.pt"

# Files that are part of the run itself, so they are never offered as a
# pretrained-vs-random comparison result.
_RESERVED_JSON = {HISTORY_FILE, SCALING_FILE, CONFIG_FILE}


class RunNotFound(Exception):
    """No such run directory under the configured runs directory."""


def is_safe_run_name(name: str) -> bool:
    return bool(name) and name not in (".", "..") and all(ch in _SAFE_NAME for ch in name)


def read_json(path: Path, cache_seconds: float) -> Any | None:
    """Parsed JSON at ``path``, or None if it is missing or unreadable.

    A cached entry is reused only while it is inside its TTL *and* the file's
    size and mtime are unchanged, so an in-progress run never serves a stale
    history for longer than one write.
    """
    try:
        stat = path.stat()
    except OSError:
        _cache.pop(path, None)
        return None

    now = time.monotonic()
    hit = _cache.get(path)
    if hit and hit[0] > now and hit[1] == stat.st_size and hit[2] == stat.st_mtime_ns:
        return hit[3]

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _cache.pop(path, None)
        return None

    _cache[path] = (now + cache_seconds, stat.st_size, stat.st_mtime_ns, data)
    return data


class RunStore:
    """Lists and reads runs under one directory."""

    def __init__(self, runs_dir: Path, cache_seconds: float = 15.0) -> None:
        self.runs_dir = runs_dir
        self.cache_seconds = cache_seconds

    # ---- discovery ---------------------------------------------------------

    @property
    def exists(self) -> bool:
        return self.runs_dir.is_dir()

    def names(self) -> list[str]:
        """Run directory names, newest first by directory mtime."""
        if not self.exists:
            return []
        try:
            entries = [p for p in self.runs_dir.iterdir() if p.is_dir() and is_safe_run_name(p.name)]
        except OSError:
            return []

        def sort_key(path: Path) -> tuple[float, str]:
            try:
                return (-path.stat().st_mtime, path.name)
            except OSError:
                return (0.0, path.name)

        return [p.name for p in sorted(entries, key=sort_key)]

    def _dir(self, name: str) -> Path:
        if not is_safe_run_name(name):
            raise RunNotFound(name)
        path = self.runs_dir / name
        if not path.is_dir():
            raise RunNotFound(name)
        return path

    # ---- per-run reads -----------------------------------------------------

    def history(self, name: str) -> list[dict[str, Any]]:
        data = read_json(self._dir(name) / HISTORY_FILE, self.cache_seconds)
        if not isinstance(data, list):
            return []
        return [point for point in data if isinstance(point, dict)]

    def scaling_decisions(self, name: str) -> dict[str, Any] | None:
        data = read_json(self._dir(name) / SCALING_FILE, self.cache_seconds)
        return data if isinstance(data, dict) else None

    def model_config(self, name: str) -> dict[str, Any] | None:
        data = read_json(self._dir(name) / CONFIG_FILE, self.cache_seconds)
        return data if isinstance(data, dict) else None

    def checkpoint_info(self, name: str) -> dict[str, Any] | None:
        """File metadata for ``checkpoint.pt``. The weights are never loaded."""
        path = self._dir(name) / CHECKPOINT_FILE
        try:
            stat = path.stat()
        except OSError:
            return None
        return {"bytes": stat.st_size, "modified_at": stat.st_mtime}

    def comparison_files(self, name: str) -> list[str]:
        """Names of candidate ``finetune.py --out`` results in this run directory.

        Only files that actually carry a comparison are listed. A run directory
        also collects benchmark output and other analyses, and offering those in
        the picker would present a choice that renders nothing when taken.
        """
        run_dir = self._dir(name)
        try:
            names = [
                p.name
                for p in run_dir.iterdir()
                if p.is_file() and p.suffix == ".json" and p.name not in _RESERVED_JSON
            ]
        except OSError:
            return []
        found = []
        for candidate in names:
            data = read_json(run_dir / candidate, self.cache_seconds)
            if isinstance(data, dict) and isinstance(data.get("results"), dict):
                found.append(candidate)
        return sorted(found)

    def comparison(self, name: str, filename: str | None = None) -> tuple[str, dict[str, Any]] | None:
        """A pretrained-vs-random result, as ``(filename, parsed)``.

        With no ``filename``, the first file in the run directory that has the
        shape ``finetune.py --out`` writes is used. Anything that does not have
        that shape is skipped rather than shown half-rendered.
        """
        candidates = [filename] if filename else self.comparison_files(name)
        for candidate in candidates:
            if not candidate or not is_safe_run_name(candidate):
                continue
            data = read_json(self._dir(name) / candidate, self.cache_seconds)
            if isinstance(data, dict) and isinstance(data.get("results"), dict):
                return candidate, data
        return None
