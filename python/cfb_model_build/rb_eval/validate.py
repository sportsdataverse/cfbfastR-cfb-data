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
    RB_EVAL_PRED_COL,
    RB_EVAL_WEEK_MIN_PLAYS,
)


#: Columns ``assert_rush_play_levels`` reads.
LEVEL_COLUMNS: tuple[str, ...] = ("season", "season_type", "week", "epa", "yds_rushed")

#: Columns of the rush plays ``assert_families_agree`` rebuilds the other two families from.
FAMILY_COLUMNS: tuple[str, ...] = (
    "season", "rusher_player_name", "epa", "is_rush_opp", "fo_success", "highlight_yards",
)


def rush_play_levels(
    rush_df: pl.DataFrame, by: tuple[str, ...] = ("season",)
) -> pl.DataFrame:
    """Rush-play level table for the gate, one row per season (or per ``by`` group).

    Args:
        rush_df: Rush plays with ``season``, ``epa`` and ``yds_rushed``.
        by: The grouping columns.

    Returns:
        One row per group: ``n``, ``mean_epa``, ``epa_yds_corr`` and ``ok``. ``ok`` is
        False when the season is null or has too few plays, its mean play EPA is outside
        ``RB_EVAL_EPA_MEAN_BAND``, or its correlation is below the floor or NaN.
    """
    lo, hi = RB_EVAL_EPA_MEAN_BAND
    return (
        rush_df.group_by(by)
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
        .sort(by)
    )


def assert_rush_play_levels(rush_df: pl.DataFrame) -> pl.DataFrame:
    """Fail loudly when any season's, or any full week's, rush-play EPA level is off.

    A correlation-only check cannot see a season whose EPA is shifted: the corrupted
    2016 shards (mean play EPA -0.192) shipped that way. A season pooled whole hides a
    shift in a few of its weeks, so weeks with ``RB_EVAL_WEEK_MIN_PLAYS`` plays are held
    to the same bounds.

    Args:
        rush_df: Rush plays with the ``LEVEL_COLUMNS``.

    Returns:
        The per-season level table from ``rush_play_levels`` when everything passes.

    Raises:
        ValueError: If the frame is empty, or any season or full week fails; the message
            lists every failing one.
    """
    if rush_df.is_empty():
        raise ValueError("rb_eval rush-play level gate failed: no rush plays")
    missing = sorted(set(LEVEL_COLUMNS) - set(rush_df.columns))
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
    weeks = rush_play_levels(rush_df, by=("season", "season_type", "week"))
    bad = weeks.filter((pl.col("n") >= RB_EVAL_WEEK_MIN_PLAYS) & (pl.col("ok") == False))  # noqa: E712
    if not bad.is_empty():
        named = [f"{s} {t} week {w}" for s, t, w in bad.select("season", "season_type", "week").rows()]
        raise ValueError(
            f"rb_eval rush-play level gate failed for {', '.join(named)} (a week of n >= "
            f"{RB_EVAL_WEEK_MIN_PLAYS} is held to the season's bounds: mean epa in "
            f"{RB_EVAL_EPA_MEAN_BAND}, corr(epa, yds_rushed) >= {RB_EVAL_EPA_YDS_CORR_MIN})."
            f"\n{bad}"
        )
    return levels


_ROW_KEY = ["rusher_player_name", "season"]


def _differing_seasons(expected: pl.DataFrame, actual: pl.DataFrame, tol: float = 1e-9) -> list:
    """Seasons where the two frames hold different rusher-seasons or different values."""
    values = [c for c in expected.columns if c not in _ROW_KEY]
    frames = [
        df.select(
            pl.col("rusher_player_name"),
            pl.col("season").cast(pl.Int64),
            *[pl.col(c).cast(pl.Float64).fill_nan(None) for c in values],
            pl.lit(True).alias("_here"),
        )
        for df in (expected, actual)
    ]
    both = frames[0].join(
        frames[1], on=_ROW_KEY, how="full", coalesce=True, suffix="_got", nulls_equal=True
    )
    same = pl.col("_here").is_not_null() & pl.col("_here_got").is_not_null()
    for c in values:
        want, got = pl.col(c), pl.col(f"{c}_got")
        same = same & ((want - got).abs() <= tol).fill_null(want.is_null() & got.is_null())
    return both.filter(~same)["season"].unique().sort().to_list()


def assert_families_agree(
    rush_df: pl.DataFrame,
    rusher_seasons: pl.DataFrame,
    xrepa_loso: pl.DataFrame | None = None,
) -> None:
    """Fail loudly when the rb_eval outputs did not come from the same rush plays.

    ``assert_rush_play_levels`` sees play EPA, which the other two families do not carry,
    so a ``rusher_seasons`` left over from a bad or older build would pass it. This rebuilds
    ``rusher_seasons`` from the plays, and the rows ``xrepa_loso`` predicts from
    ``rusher_seasons``, and compares every value.

    Args:
        rush_df: Rush plays with the ``FAMILY_COLUMNS``.
        rusher_seasons: Output of ``rb_eval aggregate``.
        xrepa_loso: Output of ``rb_eval train``; ``None`` skips that half (before training).

    Raises:
        ValueError: If a column is missing or a rusher-season differs; the message names
            the family and the seasons.
    """
    from cfb_model_build.rb_eval.aggregate import build_model_data, build_rusher_seasons

    checks = [("rusher_seasons", "rush_plays", build_rusher_seasons(rush_df), rusher_seasons, "aggregate")]
    if xrepa_loso is not None:
        checks.append(("xrepa_loso", "rusher_seasons", build_model_data(rusher_seasons), xrepa_loso, "train"))
        if xrepa_loso.is_empty() or RB_EVAL_PRED_COL not in xrepa_loso.columns:
            raise ValueError(f"xrepa_loso has no {RB_EVAL_PRED_COL} predictions; re-run `rb_eval train`")
    for family, source, expected, actual, step in checks:
        missing = sorted(set(expected.columns) - set(actual.columns))
        if missing:
            raise ValueError(f"{family} is missing columns {missing}; re-run `rb_eval {step}`")
        seasons = _differing_seasons(expected, actual)
        if seasons:
            raise ValueError(
                f"{family} was not built from this {source}: seasons {seasons} differ. "
                f"Re-run `rb_eval {step}` on it, or remove the leftover files."
            )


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
