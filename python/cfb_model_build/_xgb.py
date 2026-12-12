"""xgboost device selection for every cfb-data training stage.

``CFB_XGB_DEVICE`` (e.g. ``cuda``) moves every ``xgb.train`` call here onto that
device; unset (the default, and on the droplet and in CI) training stays on CPU. A
CUDA fit is not bit-identical to a CPU one (train mlogloss 0.42623 vs 0.42597 on
the CFB EP benchmark, 2026-11-30), so record the device with any artifact trained
on GPU.

A CPU fit is also not bit-identical across thread counts: with ``subsample`` < 1
xgboost draws the rows per thread, so the trees follow the thread count (the
two-point model's predictions moved by up to 0.058 between 1 and 8 threads).
Unpinned, xgboost takes the OpenMP pool, and ``import sportsdataverse`` defaults
``OMP_NUM_THREADS`` to 1 only if it runs before xgboost starts that pool: the same
fit gave the bundled bytes from ``python -m ...two_pt_gate`` and other bytes from a
script that imported xgboost first (sdv-py #1635). So ``with_device`` pins
``nthread`` to ``TRAIN_NTHREAD`` unless the caller set it.
"""

from __future__ import annotations

import os
from typing import Any

# One thread: what every CLI fit got (its imports set OMP_NUM_THREADS=1), so the bundled CPU
# models (two_pt_model.ubj) reproduce byte for byte. Pass ``nthread`` to trade that for speed.
TRAIN_NTHREAD = 1


def effective_device() -> str:
    """The device ``with_device`` trains on: ``CFB_XGB_DEVICE``, else xgboost's default ``cpu``.

    Model cards record it as ``xgb_device`` so a GPU-trained artifact is never
    mistaken for a CPU one.
    """
    return os.environ.get("CFB_XGB_DEVICE", "").strip() or "cpu"


def with_device(params: dict[str, Any]) -> dict[str, Any]:
    """``params`` with ``device`` from ``CFB_XGB_DEVICE`` and ``nthread`` pinned, unless already set."""
    out = {"nthread": TRAIN_NTHREAD, **params}
    device = os.environ.get("CFB_XGB_DEVICE", "").strip()
    if device and "device" not in params:
        out["device"] = device
    return out
