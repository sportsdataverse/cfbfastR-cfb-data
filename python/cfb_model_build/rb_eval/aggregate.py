"""Per-rusher-season aggregation, lag, and weight derivation.

Port of rb_eval_model.R lines 54-86:
  lrbs block: group by (rusher_player_name, season), summarize, filter n>100, lag 1 season, weight.
  model_data rename: target=unadjusted_epa, epa_per_play=lepa, success=lsuccess.

Three differences from the R source: a rusher is ESPN's player id, not a name (two players can share
a name, and a name can change spelling); kneel-downs are left out; and each rusher-season says
whether the rusher is a quarterback.
"""
from __future__ import annotations

import polars as pl

#: A rusher name that is the team itself: "Team", "- Team", "TEAM", "Georgia TEAM".
TEAM_RUSHER = r"(?i:^\W*team$)|\bTEAM$"

#: What identifies a rusher.
RUSHER_ID = "rusher_player_id"


def summarize_rusher_seasons(rush_df: pl.DataFrame) -> pl.DataFrame:
    """Aggregate rush plays to per-(rusher, season) summary statistics.

    Applies the epa clamp (< -4.5 → -4.5), computes unadjusted_epa (pre-clamp mean),
    epa (clamped mean), success (FO rate), highlight_yards/n_opps (guarded vs zero n_opps),
    and filters to n_plays > 100.

    Left out: kneel-downs, which are no attempt to gain yards (ESPN credits few of them to a player
    before 2022 and 691 in 2025, nearly all to quarterbacks), plays credited to the team (names such
    as "Team" and "- Team"), and the few plays without a player id.

    ``is_qb`` is true when most of the season's plays that list a position list quarterback. A season
    with no position listed takes the rusher's label from the other seasons, and false without one.
    """
    df = rush_df.filter(
        ~pl.col("rusher_player_name").str.contains(TEAM_RUSHER)
        & ~pl.col("kneel_down").fill_null(False)
        & pl.col(RUSHER_ID).is_not_null()
    ).with_columns(
        epa_clamped=pl.when(pl.col("epa") < -4.5).then(-4.5).otherwise(pl.col("epa")),
        _qb=(pl.col("rusher_player_position") == "QB").cast(pl.Float64),
    )
    agg = (
        df.group_by([RUSHER_ID, "season"])
        .agg(
            rusher_player_name=pl.col("rusher_player_name").mode().min(),
            _qb=pl.col("_qb").mean(),
            n_plays=pl.len(),
            n_opps=pl.col("is_rush_opp").sum().cast(pl.Int64),
            unadjusted_epa=pl.col("epa").sum() / pl.len(),
            epa=pl.col("epa_clamped").sum() / pl.len(),
            success=pl.col("fo_success").cast(pl.Int32).sum() / pl.len(),
            highlight_yards_sum=pl.col("highlight_yards").sum(),
        )
        .with_columns(
            highlight_yards=pl.when(pl.col("n_opps") > 0)
            .then(pl.col("highlight_yards_sum") / pl.col("n_opps").cast(pl.Float64))
            .otherwise(0.0),
            is_qb=(pl.col("_qb").fill_null(pl.col("_qb").mean().over(RUSHER_ID)) > 0.5).fill_null(False),
        )
        .drop("highlight_yards_sum", "_qb")
    )
    return agg.filter(pl.col("n_plays") > 100)


def add_season_lag(rusher_seasons: pl.DataFrame) -> pl.DataFrame:
    """Add the last earlier qualifying season (lseason, lepa, lsuccess, ..., lis_qb) and weight.

    Mirrors R `mutate(lepa = lag(epa, n=1), ...)` within a rusher. The earlier season is the last one
    with more than 100 rushes, so it can lie two or more years back: ``lseason`` says which it was.
    """
    lagged = {
        "lseason": "season", "lepa": "epa", "lunad_epa": "unadjusted_epa", "lhlite_yds": "highlight_yards",
        "lsuccess": "success", "lplays": "n_plays", "lis_qb": "is_qb",
    }
    return (
        rusher_seasons.sort([RUSHER_ID, "season"])
        .with_columns(**{new: pl.col(old).shift(1).over(RUSHER_ID) for new, old in lagged.items()})
        .with_columns(
            weight=(
                (pl.col("n_plays").cast(pl.Float64) ** 2
                 + pl.col("lplays").cast(pl.Float64) ** 2) ** 0.5
            ),
        )
    )


def build_rusher_seasons(rush_df: pl.DataFrame) -> pl.DataFrame:
    """Full aggregation pipeline: summarize → lag → weight."""
    return add_season_lag(summarize_rusher_seasons(rush_df))


def build_model_data(rusher_seasons: pl.DataFrame) -> pl.DataFrame:
    """Rename per-rusher-season columns to the model's input contract and drop null-lag rows.

    Model input: target=unadjusted_epa, epa_per_play=lepa, success=lsuccess, is_qb=lis_qb,
                 highlight_yards=lhlite_yds, weight, season; lseason is the season they come from.
    So ``is_qb`` is the earlier season's here and the season's own in ``rusher_seasons``, like
    ``success``.
    """
    return (
        rusher_seasons
        .select(
            RUSHER_ID, "rusher_player_name", "season", "lseason", "weight",
            target="unadjusted_epa", epa_per_play="lepa", success="lsuccess", is_qb="lis_qb",
            highlight_yards="lhlite_yds",
        )
        .drop_nulls(["epa_per_play", "success", "is_qb", "weight"])
    )
