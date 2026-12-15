"""Sibling-checkout roots for the betting builders, on Windows and on the droplets.

The checkouts sit side by side: ``cfbfastR-dev/`` on the Windows box and ``/mnt/sdv_repos/`` on
the droplets. Each root comes from its env var when set (``CFB_RAW_ROOT``, as the daily driver
exports it; ``CFBFASTR_DATA_ROOT`` for the legacy ``cfbfastR-data`` line archive), else from the
directory that holds this repo. :func:`require` is the guard: a missing input or output root
raises naming the env var, instead of reading or creating files under a wrong root (ACC-2026-0309).
"""

from __future__ import annotations

import os
from pathlib import Path

# betting -> python -> this repo -> siblings. Env values are absolute, or relative to python/ (the modules run as
# `cd python && uv run python -m betting.<module>`). Roots resolve at import: set the env var before running.
_SIBLINGS = Path(__file__).resolve().parents[3]


def raw_root() -> Path:
    """The ``cfbfastR-cfb-raw`` checkout: ``$CFB_RAW_ROOT``, else the sibling beside this repo."""
    return Path(os.environ.get("CFB_RAW_ROOT") or _SIBLINGS / "cfbfastR-cfb-raw")


def legacy_data_root() -> Path:
    """The ``cfbfastR-data`` checkout: ``$CFBFASTR_DATA_ROOT``, else the sibling beside this repo."""
    return Path(os.environ.get("CFBFASTR_DATA_ROOT") or _SIBLINGS / "cfbfastR-data")


def require(path: Path, env: str) -> Path:
    """``path`` if it exists; otherwise raise naming ``env``, the variable that sets its root."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist: set {env} to the checkout root"
        )
    return path
