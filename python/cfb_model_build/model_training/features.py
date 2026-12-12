"""Select/rename final.json plays into the exact shipped model input matrices.

Returns pandas DataFrames (xgboost.DMatrix-friendly) with columns in the EXACT shipped
order, plus the label and weight arrays. WP label is win_indicator =
(start.pos_team.name == winner), i.e. the posteam NAME compared to the game winner;
no sample weights for WP (per the cfbscrapR-wpa recipe). EP uses ScoreDiff_W weights.
"""

from __future__ import annotations

import pandas as pd
import polars as pl

from . import constants as C


def _select(df: pl.DataFrame, source: dict[str, str]):
    out = df.select([pl.col(src).alias(name) for name, src in source.items()])
    return out.to_pandas()


def _append_era_onehot(X: pd.DataFrame, df: pl.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Concat row-aligned era0..era3 dummies onto ``X`` and reorder to ``feats``+era.

    ``df`` must be the SAME (already-filtered) frame ``X`` was built from so the
    one-hot columns line up row-for-row.
    """
    ed = df.select(_era_onehot("season")).to_pandas()
    out = pd.concat([X.reset_index(drop=True), ed.reset_index(drop=True)], axis=1)
    return out[C.with_era_onehot(feats)]


def ep_matrix(df: pl.DataFrame, *, era_onehot: bool = False):
    X = _select(df, C.EP_SOURCE)[C.EP_FEATURES]
    if era_onehot:
        X = _append_era_onehot(X, df, C.EP_FEATURES)
    y = df["label"].to_numpy()
    w = df["ScoreDiff_W"].to_numpy()
    return X, y, w


def wp_matrix(df: pl.DataFrame, variant: str = "spread", *, era_onehot: bool = False):
    if variant == "spread":
        feats = C.WP_SPREAD_FEATURES
    elif variant == "naive":
        feats = C.WP_NAIVE_FEATURES
    else:
        raise ValueError(f"Unknown WP variant: {variant!r} (expected 'spread' or 'naive')")
    source = {k: v for k, v in C.WP_SOURCE.items() if k in feats}
    X = _select(df, source)[feats]
    if era_onehot:
        X = _append_era_onehot(X, df, feats)
    y = (df["start.pos_team.name"] == df["winner"]).cast(pl.Int32).to_numpy()
    return X, y, None


def _era(season_col: str = "season") -> pl.Expr:
    """Ordinal CFB rule-era factor derived from the play's season (0..3).

    Cuts (shared with the fourth_down model): <=2006 -> 0, <=2013 -> 1,
    <=2020 -> 2, else 3 (2004-2006 / 2007-2013 / 2014-2020 / 2021+).
    """
    lo, mid, hi = C.ERA_BOUNDS
    return (
        pl.when(pl.col(season_col) <= lo)
        .then(0)
        .when(pl.col(season_col) <= mid)
        .then(1)
        .when(pl.col(season_col) <= hi)
        .then(2)
        .otherwise(3)
        .cast(pl.Int32)
    )


def _era_onehot(season_col: str = "season") -> list[pl.Expr]:
    """One-hot CFB rule-era dummies (era0..era3) derived from the play's season.

    Same ERA_BOUNDS cuts as ``_era`` but emitted as 0/1 indicator columns
    (nflfastR-style) — the encoding evaluated by ``era_experiment.py``. Returns one
    polars expression per bucket, aliased ``era0``..``era3``.
    """
    bounds = C.ERA_BOUNDS
    exprs: list[pl.Expr] = []
    prev: int | None = None
    for i, hi in enumerate((*bounds, None)):
        s = pl.col(season_col)
        if prev is None and hi is not None:
            cond = s <= hi
        elif hi is None:
            cond = s > prev
        else:
            cond = (s > prev) & (s <= hi)
        exprs.append(cond.cast(pl.Int32).alias(f"era{i}"))
        prev = hi
    return exprs


def _posteam_total() -> pl.Expr:
    """Possessing-team game total: (homeTeamSpread+overUnder)/2 if posteam is home,
    else (overUnder-homeTeamSpread)/2."""
    home_total = (pl.col("homeTeamSpread") + pl.col("overUnder")) / 2.0
    away_total = (pl.col("overUnder") - pl.col("homeTeamSpread")) / 2.0
    return (
        pl.when(pl.col("start.is_home").cast(pl.Boolean) == True)  # noqa: E712
        .then(home_total)
        .otherwise(away_total)
    )


def fg_matrix(df: pl.DataFrame, *, era_onehot: bool = False):
    """FG make-probability matrix: filter fg_attempt & yards_to_goal in [1,55].

    Returns (X[1 feat], y=fg_made int, None) — single base feature, no weights.
    With ``era_onehot`` the era0..era3 dummies are appended; the shipped fg_model
    is era-aware (yards_to_goal + era0..era3), so train_fg passes era_onehot=True.
    """
    f = df.filter(
        (pl.col("fg_attempt") == True)  # noqa: E712
        & pl.col("start.yardsToEndzone").is_between(1, 55)
    )
    X = f.select(pl.col("start.yardsToEndzone").alias("yards_to_goal"))[C.FG_FEATURES].to_pandas()
    if era_onehot:
        X = _append_era_onehot(X, f, C.FG_FEATURES)
    y = f["fg_made"].cast(pl.Int32).to_numpy()
    return X, y, None


def xpass_frame(df: pl.DataFrame) -> pl.DataFrame:
    """The xPass row set (rush|pass plays with non-null down/distance/ytg) with the 7
    engineered feature columns attached. ``xpass_matrix`` selects from it; the analysis
    export keeps its ids beside the same features.
    """
    return df.filter(
        ((pl.col("rush") == True) | (pl.col("pass") == True))  # noqa: E712
        & pl.col("start.down").is_not_null()
        & pl.col("start.distance").is_not_null()
        & pl.col("start.yardsToEndzone").is_not_null()
    ).with_columns(
        down=pl.col("start.down"),
        distance=pl.col("start.distance"),
        yards_to_goal=pl.col("start.yardsToEndzone"),
        pos_score_diff=pl.col("pos_score_diff_start"),
        TimeSecsRem=pl.col("start.TimeSecsRem"),
        era=_era("season"),
        period=pl.col("period"),
    )


def xpass_matrix(df: pl.DataFrame, *, era_onehot: bool = False):
    """xPass (pass-vs-rush) matrix: rush|pass plays with non-null down/distance/ytg.

    Returns (X[7 feats, ordered], y=pass int, None). With ``era_onehot`` the ordinal
    ``era`` factor is replaced by the era0..era3 dummies.
    """
    f = xpass_frame(df)
    if era_onehot:
        f = f.with_columns(_era_onehot("season"))
        cols = C.with_era_onehot(C.XPASS_FEATURES)
    else:
        cols = C.XPASS_FEATURES
    X = f.select(cols).to_pandas()
    y = f["pass"].cast(pl.Int32).to_numpy()
    return X, y, None


def _with_two_point_attempt(df: pl.DataFrame) -> pl.DataFrame:
    """``df`` with sdv-py's ``two_point_attempt`` flag, derived when the frame predates it.

    shortcut: frames built before sdv-py #1531 lack the column, so this calls sdv-py's own
    (private) rule rather than restating it; drop it once the stage-10 frame is rebuilt.
    The rule is written for one game, but run per game on the 2026-12 stage-10 frame it
    gave the same flag on all 2,336,419 rows as one call on the whole frame (sorted by
    game; its look-backs stay within a period), at 200 s against 11 s.
    """
    if "two_point_attempt" in df.columns:
        return df
    from sportsdataverse.cfb.cfb_pbp import CFBPlayProcess

    return CFBPlayProcess._CFBPlayProcess__add_two_point_cols(None, df)


def two_pt_rows(df: pl.DataFrame) -> pl.DataFrame:
    """``two_pt_matrix``'s rows, every input column kept, plus the three features."""
    off_td = (
        pl.col("pass_td").cast(pl.Boolean).fill_null(False)
        | pl.col("rush_td").cast(pl.Boolean).fill_null(False)
    ) & pl.col("offense_score_play").cast(pl.Boolean).fill_null(False)
    return (
        _with_two_point_attempt(df)
        .filter(
            off_td
            & pl.col("two_point_attempt").fill_null(False)
            & pl.col("pos_score_pts").cast(pl.Int64).is_in([6, 8])
        )
        .with_columns(
            posteam_spread=pl.col("start.pos_team_spread"),
            posteam_total=_posteam_total(),
            pos_score_diff=pl.col("pos_score_diff_start") + 6,
        )
    )


def two_pt_matrix(df: pl.DataFrame, *, era_onehot: bool = False):
    """Two-point-conversion matrix: every offensive touchdown whose try was a two-point attempt.

    Rows are the ones the decision surface scores (sdv-py ``__add_two_pt_probs``, cfbfastR
    ``.two_pt_decision_rows``): a touchdown by the possessing team, ``(pass_td | rush_td) &
    offense_score_play``, whose try sdv-py flags ``two_point_attempt``. The label is read off
    the scoreboard: ``pos_score_pts`` 8 (touchdown and two) or 6 (touchdown, try failed); any
    other value is dropped. ``two_point_conv_result`` is not the label: it comes from ESPN's
    ``pointAfterAttempt`` alone, which is missing on most 2014-20 tries and on bare
    "(Two-Point Conversion failed)" rows: the previous fit's 1,960 rows read 48.9% success
    against the 42.9% of every try (sdv-py #457; the counts are in the gate record).
    ``pos_score_diff`` is the margin after the touchdown, ``pos_score_diff_start + 6``, as
    both libraries score it. A try ESPN files on its own row (98 of them in 2004, almost none
    since) has no touchdown row of its own and is not a row here.

    Returns (X[ordered ``TWO_PT_FEATURES``], y int, None). With ``era_onehot`` the
    era0..era3 dummies are appended (the hpo search space).
    """
    f = two_pt_rows(df)
    if era_onehot:
        f = f.with_columns(_era_onehot("season"))
        cols = C.with_era_onehot(C.TWO_PT_FEATURES)
    else:
        cols = C.TWO_PT_FEATURES
    X = f.select(cols).to_pandas()
    y = (f["pos_score_pts"].cast(pl.Int64) == 8).cast(pl.Int32).to_numpy()
    return X, y, None
