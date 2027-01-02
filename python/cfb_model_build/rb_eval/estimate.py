"""xREPA: what a rusher is expected to gain next season, from his own record and his position.

    estimate = (record EPA x record rushes + K x position mean) / (record rushes + K)

The record is every earlier season of the rusher, however few his rushes, each season counting
``RB_EVAL_DECAY`` as much as the one after it. Few rushes leave him near the average of his position
(quarterback or not), many move him away from it, and a rusher without a record gets that average. So
every rusher has a number, which the published splines and a straight line on the last season of more
than 100 rushes could not give: 45% of the rusher-seasons they were meant for.

It holds for a season in which the rusher gets more than ``RB_EVAL_MIN_PLAYS`` rushes, because only
such seasons are fitted and scored. Rushers who ended below that gained less than their estimate.

Two outputs: ``next_season`` (estimates for the season after the last one played) and ``back_test``
(the same estimate for every season already played, from earlier seasons only, beside what happened).
``fit`` recomputes the constants and ``walk_forward`` scores them on seasons they have not seen. The
numbers are in ``constants.py`` and ``docs/models/rb_eval.md``.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from cfb_model_build.rb_eval.aggregate import (
    RUSHER_ID,
    build_rusher_seasons,
    rusher_season_totals,
)
from cfb_model_build.rb_eval.constants import (
    RB_EVAL_DECAY,
    RB_EVAL_MIN_PLAYS,
    RB_EVAL_POSITION_MEAN,
    RB_EVAL_PRED_COL,
    RB_EVAL_PRIOR_RUSHES,
    RB_EVAL_RANGE,
)

#: The grid ``fit`` searches.
DECAYS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)
PRIOR_RUSHES = ((100, 200, 350, 600, 1000, 1600), (50, 100, 200, 400, 800))


def _by_position(pair: tuple[float, float]) -> pl.Expr:
    """``pair`` is (everyone else, quarterbacks)."""
    return pl.when(pl.col("is_qb")).then(pl.lit(pair[1])).otherwise(pl.lit(pair[0]))


def records(totals: pl.DataFrame, rows: pl.DataFrame, decay: float = RB_EVAL_DECAY) -> pl.DataFrame:
    """Add each row's record before its ``season``: ``record_rushes``, ``record_epa`` and position.

    Args:
        totals: Output of ``rusher_season_totals``.
        rows: ``rusher_player_id``, ``season`` (the season to estimate) and ``is_qb`` (used when the
            rusher has no earlier season).
        decay: Weight of a season against the one after it; the season just before counts in full.

    Returns:
        ``rows`` with ``record_rushes`` (discounted, 0 without a record), ``record_epa`` (their mean,
        null without a record) and ``is_qb`` taken from the last earlier season when there is one.
    """
    past = totals.select(RUSHER_ID, _s="season", _n="n_plays", _e="epa", _q="is_qb")
    record = (
        rows.select(RUSHER_ID, "season")
        .join(past, on=RUSHER_ID)
        .filter(pl.col("_s") < pl.col("season"))
        .with_columns(_w=pl.lit(decay).pow(pl.col("season") - 1 - pl.col("_s")) * pl.col("_n"))
        .sort(RUSHER_ID, "season", "_s")
        .group_by(RUSHER_ID, "season", maintain_order=True)
        .agg(
            record_rushes=pl.col("_w").sum(),
            record_epa=(pl.col("_w") * pl.col("_e")).sum() / pl.col("_w").sum(),
            _q=pl.col("_q").last(),
        )
    )
    return (
        rows.join(record, on=[RUSHER_ID, "season"], how="left", maintain_order="left")
        .with_columns(pl.col("record_rushes").fill_null(0.0), is_qb=pl.coalesce("_q", "is_qb"))
        .drop("_q")
    )


def expected_epa(
    prior_rushes: tuple[float, float] = RB_EVAL_PRIOR_RUSHES,
    position_mean: tuple[float, float] = RB_EVAL_POSITION_MEAN,
) -> pl.Expr:
    """The estimate, from ``record_rushes``, ``record_epa`` and ``is_qb``."""
    k, n = _by_position(prior_rushes), pl.col("record_rushes")
    return (pl.col("record_epa").fill_null(0.0) * n + _by_position(position_mean) * k) / (n + k)


def next_season(rush_df: pl.DataFrame) -> pl.DataFrame:
    """Estimates for the season after each one played, for everyone who rushed in it.

    Returns:
        One row per (rusher, ``season``) with at least one rush. ``next_epa`` is the unadjusted EPA per
        rush expected in ``next_season`` (``season`` + 1) if he then has more than 100 rushes, and
        ``next_epa_low`` and ``next_epa_high`` the 80% range. Who leaves college is not known here.
    """
    totals = rusher_season_totals(rush_df)
    rows = totals.select(RUSHER_ID, "rusher_player_name", "is_qb", "season", next_season="season")
    rows = rows.with_columns(pl.col("next_season") + 1)
    got = records(totals, rows.select(RUSHER_ID, "is_qb", season="next_season"))
    half = _by_position(RB_EVAL_RANGE)
    return (
        got.rename({"season": "next_season"})
        .with_columns(season=pl.col("next_season") - 1, next_epa=expected_epa())
        .with_columns(next_epa_low=pl.col("next_epa") - half, next_epa_high=pl.col("next_epa") + half)
        .join(rows.select(RUSHER_ID, "season", "rusher_player_name"), on=[RUSHER_ID, "season"], how="left")
        .select(
            RUSHER_ID, "rusher_player_name", "season", "next_season", "is_qb", "record_rushes", "record_epa",
            "next_epa", "next_epa_low", "next_epa_high",
        )
        .sort("season", RUSHER_ID)
    )


def back_test(rush_df: pl.DataFrame) -> pl.DataFrame:
    """The estimate for every rusher-season of more than 100 rushes, beside what the rusher gained.

    Each row sees only the rusher's earlier seasons. The first season of ``rush_df`` has none and is
    left out. The constants were fitted on all of 2015-2025, so the score of this table is slightly
    kind: ``walk_forward`` is the strict one.

    Returns:
        ``target`` (the season's unadjusted EPA per rush), ``exp_rb_epa``, its 80% range
        (``exp_rb_epa_low``, ``exp_rb_epa_high``), ``n_plays``, ``record_rushes``, ``record_epa`` and
        ``is_qb``; and ``lseason``, ``epa_per_play``, ``success`` and ``highlight_yards`` of the last
        earlier season of more than 100 rushes, with ``weight``, all null without one.
    """
    totals = rusher_season_totals(rush_df)
    rows = (
        build_rusher_seasons(rush_df)
        .filter(pl.col("season") > totals["season"].min())
        .select(
            RUSHER_ID, "rusher_player_name", "season", "is_qb", "n_plays", "lseason", "weight",
            target="unadjusted_epa", epa_per_play="lepa", success="lsuccess", highlight_yards="lhlite_yds",
        )
    )
    half = _by_position(RB_EVAL_RANGE)
    return (
        records(totals, rows)
        .with_columns(expected_epa().alias(RB_EVAL_PRED_COL))
        .with_columns(
            exp_rb_epa_low=pl.col(RB_EVAL_PRED_COL) - half, exp_rb_epa_high=pl.col(RB_EVAL_PRED_COL) + half
        )
        .sort("season", RUSHER_ID)
    )


def fit(totals: pl.DataFrame, rows: pl.DataFrame) -> dict:
    """The decay, prior rushes and position means with the least squared miss, weighted by rushes.

    Args:
        totals: Output of ``rusher_season_totals``.
        rows: Seasons to fit: ``back_test`` columns ``rusher_player_id``, ``season``, ``is_qb``,
            ``n_plays`` and ``target``.

    Returns:
        ``decay``, ``prior_rushes`` and ``position_mean`` (pairs: everyone else, quarterbacks).
    """
    keys = rows.select(RUSHER_ID, "season", "is_qb", "n_plays", "target")
    by_decay = {decay: records(totals, keys, decay) for decay in DECAYS}
    best = (np.inf, 0.0)
    for decay, frame in by_decay.items():
        # the two positions share only the decay, so each picks its own K and mean
        parts = [_fit_position(frame.filter(pl.col("is_qb") == qb), PRIOR_RUSHES[qb]) for qb in (False, True)]
        loss = sum(p[0] for p in parts)
        if loss < best[0]:
            best = (loss, decay, *parts)
    _, decay, others, qbs = best
    return {"decay": decay, "prior_rushes": (others[1], qbs[1]), "position_mean": (others[2], qbs[2])}


def _fit_position(frame: pl.DataFrame, grid: tuple[int, ...]) -> tuple[float, float, float]:
    """(loss, K, mean) of one position; for a given K the best mean has a closed form."""
    if frame.is_empty():
        return 0.0, float(grid[0]), 0.0
    n = frame["record_rushes"].to_numpy()
    epa = frame["record_epa"].fill_null(0.0).to_numpy()
    y, w = frame["target"].to_numpy(), frame["n_plays"].to_numpy().astype(float)
    best = (np.inf, 0.0, 0.0)
    for k in grid:
        pull, miss = k / (n + k), y - epa * n / (n + k)
        mean = float((w * pull * miss).sum() / (w * pull**2).sum())
        loss = float((w * (miss - pull * mean) ** 2).sum())
        if loss < best[0]:
            best = (loss, float(k), mean)
    return best


def walk_forward(rush_df: pl.DataFrame, first_season: int = 2018) -> pl.DataFrame:
    """``back_test`` rows from ``first_season`` on, with every constant refitted on earlier seasons.

    ``position_average`` is the yardstick under the same rule: the mean ``target`` of the rusher's
    position over those earlier seasons.
    """
    totals, rows = rusher_season_totals(rush_df), back_test(rush_df)
    parts = []
    for season in rows.filter(pl.col("season") >= first_season)["season"].unique().sort().to_list():
        before = rows.filter(pl.col("season") < season)
        c = fit(totals, before)
        average = before.group_by("is_qb").agg(position_average=pl.col("target").mean())
        keep = rows.filter(pl.col("season") == season).drop("record_rushes", "record_epa")
        estimate = expected_epa(c["prior_rushes"], c["position_mean"]).alias(RB_EVAL_PRED_COL)
        scored = records(totals, keep, c["decay"]).with_columns(estimate)
        parts.append(scored.join(average, on="is_qb", how="left", maintain_order="left"))
    return pl.concat(parts)


def misses(scored: pl.DataFrame, share: float = 0.8) -> tuple[float, float]:
    """The ``share`` quantile of the absolute miss, for (everyone else, quarterbacks)."""
    miss = (pl.col("target") - pl.col(RB_EVAL_PRED_COL)).abs().quantile(share, "linear")
    return tuple(scored.filter(pl.col("is_qb") == qb).select(miss).item() for qb in (False, True))


def write_card(path: str | Path, scored: pl.DataFrame) -> Path:
    """Write the model card. The card IS the model: the formula and its constants, no fitted file."""
    card = {
        "model_type": "rb_eval",
        "model_formula": "(record_epa * record_rushes + K * position_mean) / (record_rushes + K)",
        "features": ["record_epa", "record_rushes", "is_qb"],
        "target": "unadjusted_epa",
        "constants": {
            "decay": RB_EVAL_DECAY,
            "position_order": ["non_qb", "qb"],
            "prior_rushes": list(RB_EVAL_PRIOR_RUSHES),
            "position_mean": list(RB_EVAL_POSITION_MEAN),
            "range_80": list(RB_EVAL_RANGE),
            "min_plays": RB_EVAL_MIN_PLAYS,
        },
        "season_range": [int(scored["season"].min()), int(scored["season"].max())],
        "n_rushers": scored.height,
        "trained_date": date.today().isoformat(),
        "note": "xREPA analytical artifact, not bundled into sdv-py.",
    }
    path = Path(path)
    path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return path
