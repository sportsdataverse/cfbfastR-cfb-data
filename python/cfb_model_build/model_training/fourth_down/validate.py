"""Validation helpers for the fourth-down yards-gained model.

assert_structure: verifies the 6-feat (ordinal era) or 9-feat (one-hot era) / 76-class / multi:softprob contract.
calibration_fd:   builds a predicted first-down probability vs empirical rate table.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb

from .constants import FD_FEATURES, FD_FEATURES_ERA_ONEHOT, FD_NUM_CLASS, FD_NROUNDS


def assert_structure(booster: xgb.Booster) -> None:
    """Assert that a Booster matches the fourth-down model's structural contract.

    Raises:
        AssertionError: if num_features, num_class, or objective does not match.
    """
    cfg = json.loads(booster.save_config())["learner"]
    num_class = int(cfg["learner_model_param"]["num_class"])
    objective = cfg["objective"]["name"]
    n_feats = booster.num_features()

    assert n_feats in (len(FD_FEATURES), len(FD_FEATURES_ERA_ONEHOT)), (
        f"num_features={n_feats}, expected {len(FD_FEATURES)} ({FD_FEATURES}) "
        f"or {len(FD_FEATURES_ERA_ONEHOT)} ({FD_FEATURES_ERA_ONEHOT})."
    )
    names = booster.feature_names
    assert names is None or names in (FD_FEATURES, FD_FEATURES_ERA_ONEHOT), f"feature_names={names}"
    assert num_class == FD_NUM_CLASS, (
        f"num_class={num_class}, expected {FD_NUM_CLASS}. "
        "Model must cover integer gains -10..65 (76 classes)."
    )
    assert objective == "multi:softprob", f"objective={objective!r}, expected 'multi:softprob'."


def assert_structure_full(booster: xgb.Booster) -> None:
    """Full structure assert including tree count (requires the reference nrounds=157)."""
    assert_structure(booster)
    n_trees = booster.num_boosted_rounds()
    assert n_trees == FD_NROUNDS, (
        f"num_boosted_rounds={n_trees}, expected {FD_NROUNDS}. "
        "If this is a retrained model on a wider window, use assert_structure() instead."
    )


def calibration_fd(
    booster: xgb.Booster,
    X: pd.DataFrame,
    y_yards: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Predicted first-down probability vs empirical first-down rate.

    For each play with distance d, first-down occurs when actual yards_gained >= d.
    Predicted P(first down) = sum over classes k where (k - 10) >= d of P(class=k).

    Args:
        booster: Trained fourth-down model.
        X: Feature matrix (must include 'distance' column).
        y_yards: Actual yards gained for each play (-10..65 range, not the class label).
        n_bins: Number of quantile bins for grouping predicted probability.

    Returns:
        pandas DataFrame with columns: bin_center, pred_fd_prob, empirical_fd_rate, n_plays.
    """
    dmat = xgb.DMatrix(X[booster.feature_names or FD_FEATURES])  # the booster's own era encoding
    raw = booster.predict(dmat)
    probs = raw.reshape(-1, FD_NUM_CLASS) if raw.ndim == 1 else raw

    distance = X["distance"].to_numpy()
    n_plays = len(X)

    # gains[k] = k - 10; first down when gain >= distance
    gains = np.arange(FD_NUM_CLASS) - 10  # [-10, -9, ..., 65]
    pred_fd = np.array([probs[i, gains >= distance[i]].sum() for i in range(n_plays)])
    empirical_fd = (y_yards >= distance).astype(float)

    bins = np.quantile(pred_fd, np.linspace(0, 1, n_bins + 1))
    bins = np.unique(bins)
    bin_idx = np.clip(np.searchsorted(bins, pred_fd, side="right") - 1, 0, len(bins) - 2)

    rows = []
    for b in range(len(bins) - 1):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin_center": float((bins[b] + bins[b + 1]) / 2),
                "pred_fd_prob": float(pred_fd[mask].mean()),
                "empirical_fd_rate": float(empirical_fd[mask].mean()),
                "n_plays": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)
