"""xgboost device selection for every cfb-data training stage.

``CFB_XGB_DEVICE`` (e.g. ``cuda``) moves every ``xgb.train`` call here onto that
device; unset (the default, and on the droplet and in CI) leaves params untouched,
so training stays on CPU and reproduces byte-for-byte. A CUDA fit is not
bit-identical to a CPU one (train mlogloss 0.42623 vs 0.42597 on the CFB EP
benchmark, 2026-11-30), so record the device with any artifact trained on GPU.
"""

from __future__ import annotations

import os
from typing import Any


def effective_device() -> str:
    """The device ``with_device`` trains on: ``CFB_XGB_DEVICE``, else xgboost's default ``cpu``.

    Model cards record it as ``xgb_device`` so a GPU-trained artifact is never
    mistaken for a CPU one.
    """
    return os.environ.get("CFB_XGB_DEVICE", "").strip() or "cpu"


def with_device(params: dict[str, Any]) -> dict[str, Any]:
    """Return ``params`` with ``device`` set from ``CFB_XGB_DEVICE`` (unset: unchanged)."""
    device = os.environ.get("CFB_XGB_DEVICE", "").strip()
    if not device or "device" in params:
        return params
    return {**params, "device": device}
