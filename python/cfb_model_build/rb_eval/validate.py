"""Calibration table and metrics for xREPA LOSO validation.

Port of show_calibration_chart() in rb_eval_model.R (lines 119-176), decoupled from plotting.
R calibration:
  bin_pred_epa   = round(exp_rb_epa / bin_size) * bin_size
  bin_actual_epa = mean(target) within each bin
  weighted cal error = weighted.mean(|bin_pred - bin_actual|, total_instances)
  weighted R²    = cor(bin_actual, bin_pred, w=total_instances)^2  (boot::corr method)
"""

from __future__ import annotations

import numpy as np
import polars as pl

from cfb_model_build.rb_eval.constants import (
    RB_EVAL_EPA_MEAN_BAND,
    RB_EVAL_EPA_YDS_CORR_MIN,
    RB_EVAL_LEVEL_MIN_PLAYS,
)


def rush_play_levels(rush_df: pl.DataFrame) -> pl.DataFrame:
    """Per-season rush-play level table for the gate.

    Args:
        rush_df: Rush plays with ``season``, ``epa`` and ``yds_rushed``.

    Returns:
        One row per season: ``n``, ``mean_epa``, ``epa_yds_corr`` and ``ok``. ``ok`` is
        False when the season is null or has too few plays, its mean play EPA is outside
        ``RB_EVAL_EPA_MEAN_BAND``, or its correlation is below the floor or NaN.
    """
    lo, hi = RB_EVAL_EPA_MEAN_BAND
    return (
        rush_df.group_by("season")
        .agg(
            n=pl.len(),
            mean_epa=pl.col("epa").mean(),
            epa_yds_corr=pl.corr("epa", "yds_rushed"),
        )
        .with_columns(
            ok=pl.col("season").is_not_null()
            & (pl.col("n") >= RB_EVAL_LEVEL_MIN_PLAYS)
            & pl.col("mean_epa").is_between(lo, hi, closed="none").fill_null(False)
            # polars orders NaN above every number, so a NaN corr must become null to fail
            & (
                pl.col("epa_yds_corr").fill_nan(None) >= RB_EVAL_EPA_YDS_CORR_MIN
            ).fill_null(False)
        )
        .sort("season")
    )


def assert_rush_play_levels(rush_df: pl.DataFrame) -> pl.DataFrame:
    """Fail loudly when any season's rush-play EPA level is off.

    A correlation-only check cannot see a season whose EPA is shifted: the corrupted
    2016 shards (mean play EPA -0.192) shipped that way.

    Args:
        rush_df: Rush plays with ``season``, ``epa`` and ``yds_rushed``.

    Returns:
        The level table from ``rush_play_levels`` when every season passes.

    Raises:
        ValueError: If the frame is empty or any season fails; the message lists every
            failing season.
    """
    if rush_df.is_empty():
        raise ValueError("rb_eval rush-play level gate failed: no rush plays")
    missing = sorted({"season", "epa", "yds_rushed"} - set(rush_df.columns))
    if missing:
        raise ValueError(f"rb_eval rush-play level gate failed: missing columns {missing}")
    levels = rush_play_levels(rush_df)
    bad = levels.filter(pl.col("ok") == False)  # noqa: E712
    if levels.is_empty() or not bad.is_empty():
        seasons = bad["season"].to_list() if not bad.is_empty() else "no rush plays"
        raise ValueError(
            f"rb_eval rush-play level gate failed for seasons {seasons} (n >= "
            f"{RB_EVAL_LEVEL_MIN_PLAYS}, mean epa in {RB_EVAL_EPA_MEAN_BAND}, "
            f"corr(epa, yds_rushed) >= {RB_EVAL_EPA_YDS_CORR_MIN}; bounds measured on "
            f"2014-2025). For features, narrow the range with `rb_eval --seasons A:B features`; "
            f"a failing blob or shard must be rebuilt or removed.\n{bad}"
        )
    return levels


def calibration_table(cv_results: pl.DataFrame, bin_size: float = 0.05) -> pl.DataFrame:
    """Bin LOSO predictions and compute mean actual EPA per bin."""
    return (
        cv_results.drop_nulls(["exp_rb_epa", "target"])
        .with_columns(
            bin_pred_epa=(pl.col("exp_rb_epa") / bin_size).round(0) * bin_size,
        )
        .group_by("bin_pred_epa")
        .agg(
            total_instances=pl.len(),
            bin_actual_epa=pl.col("target").mean(),
        )
        .sort("bin_pred_epa")
    )


def weighted_cal_error(table: pl.DataFrame) -> float:
    """Weighted mean absolute calibration error: weighted.mean(|bin_pred - bin_actual|, n)."""
    t = table.with_columns(
        cal_diff=(pl.col("bin_pred_epa") - pl.col("bin_actual_epa")).abs(),
    )
    total = t["total_instances"].sum()
    if total == 0:
        return float("nan")
    return float((t["cal_diff"] * t["total_instances"]).sum() / total)


def weighted_r2(table: pl.DataFrame) -> float:
    """Weighted R² of binned actual vs predicted EPA (boot::corr method from R source)."""
    t = table.drop_nulls(["bin_pred_epa", "bin_actual_epa"])
    if t.is_empty():
        return float("nan")
    y = t["bin_actual_epa"].to_numpy()
    y_hat = t["bin_pred_epa"].to_numpy()
    w = t["total_instances"].to_numpy().astype(float)
    w_norm = w / w.sum()
    mu_y = np.sum(w_norm * y)
    mu_yhat = np.sum(w_norm * y_hat)
    cov_yy = np.sum(w_norm * (y - mu_y) ** 2)
    cov_yyhyh = np.sum(w_norm * (y_hat - mu_yhat) ** 2)
    cov_yyh = np.sum(w_norm * (y - mu_y) * (y_hat - mu_yhat))
    denom = np.sqrt(cov_yy * cov_yyhyh)
    if denom < 1e-14:
        return float("nan")
    return float((cov_yyh / denom) ** 2)
