"""Minimal ``.env`` loader for the project configuration.

Why hand-rolled instead of python-dotenv: the test suite must stay offline and
dependency-free, so we avoid pulling another package into requirements.txt just
to parse KEY=VALUE lines.  This is not a dotenv clone - it supports what this
project needs and nothing else:

* ``KEY=value`` / ``KEY="quoted value"`` / ``export KEY=value``
* blank lines, ``#`` comment lines (quotes are respected, so an in-line ``#``
  inside a quoted value survives)
* no multi-line values, no variable interpolation

Precedence: **real environment wins** over the file.  The file provides the
session defaults ("don't type them every time"); per-command overrides still
work exactly as before (``RECEIPT_TIME_BUDGET=60 ./run.sh ...``).

Loading happens once, at config import (i.e. whenever the app or CLI starts).
``load_env_file()`` can be called again with ``override=True`` to force the
file's values.  Search order for the default path:

1. ``RECEIPT_DOTENV`` env var (explicit path, real or from an earlier load)
2. ``.env`` next to the project root (the repo checkout) - also found when a
   tool script inserts that root into ``sys.path`` and imports from elsewhere
3. ``.env`` in the current working directory
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import IO, Mapping

DEFAULT_RELPATH = ".env"


def _strip_quotes(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    # unquoted: drop a trailing inline comment (# must follow whitespace)
    for i, ch in enumerate(value):
        if ch == "#" and (i == 0 or value[i - 1] in " \t"):
            return value[:i].rstrip()
    return value


def parse_env_lines(lines) -> dict[str, str]:
    """Parse KEY=VALUE text lines into a dict (skipping comments/blank)."""
    result: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export "):].lstrip()
        key, sep, raw_value = stripped.partition("=")
        if not sep:
            continue
        key = key.strip()
        # only accept identifier-ish keys; prose with an '=' is skipped
        if not key or not all(ch.isalnum() or ch in "_-." for ch in key):
            continue
        result[key] = _strip_quotes(raw_value)
    return result


def candidate_paths(
    start: Path | None = None, environ: Mapping[str, str] | None = None
) -> list[Path]:
    env = os.environ if environ is None else environ
    paths: list[Path] = []
    explicit = env.get("RECEIPT_DOTENV")
    if explicit:
        paths.append(Path(explicit))
    anchors = [Path(start)] if start is not None else _project_anchors()
    for anchor in anchors:
        paths.append(anchor / DEFAULT_RELPATH)
    paths.append(Path.cwd() / DEFAULT_RELPATH)
    # de-duplicate while preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in paths:
        rp = p.resolve() if p.exists() else p
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


PROJECT_ROOT_DEFAULT: Path = Path(__file__).resolve().parent.parent


def _project_anchors() -> list[Path]:
    """Project roots to search for ``.env``.

    The package's own parent first; then any *inserted* sys.path entry that
    looks like a checkout of this project (repo tools add their root with
    ``sys.path.insert(0, ...)`` and may run from another cwd).  Entries already
    on the default import path are skipped so nothing unrelated is picked up.
    """
    import sys

    anchors = [PROJECT_ROOT_DEFAULT]
    try:
        default_pkg = PROJECT_ROOT_DEFAULT / "receipt_extractor"
    except Exception:  # pragma: no cover
        default_pkg = None
    for entry in sys.path:
        try:
            p = Path(entry)
        except Exception:
            continue
        if p.name == "" or not (p / "receipt_extractor" / "config.py").exists():
            continue
        if default_pkg is not None and (p / "receipt_extractor").resolve() == default_pkg.resolve():
            continue
        if p not in anchors:
            anchors.append(p)
    return anchors


def load_env_file(
    path: str | Path | None = None,
    *,
    override: bool = False,
    stream_factory=None,
) -> dict[str, str]:
    """Apply the first existing .env file found to ``os.environ``.

    Returns the parsed pairs (also the ones applied; with ``override=False``
    already-set variables are left alone).  When no file exists this is a quiet
    no-op returning ``{}``.
    """
    resolved: Path | None = None
    if path is not None:
        resolved = Path(path)
        if not resolved.exists():
            return {}
    else:
        for candidate in candidate_paths():
            if candidate.exists():
                resolved = candidate
                break
    if resolved is None:
        return {}

    opener = stream_factory or (lambda p: open(p, "r", encoding="utf-8"))
    with opener(resolved) as handle:  # type: ignore[arg-type]
        pairs = parse_env_lines(handle.readlines())

    for key, value in pairs.items():
        if override or key not in os.environ:
            os.environ[key] = value
    return pairs
