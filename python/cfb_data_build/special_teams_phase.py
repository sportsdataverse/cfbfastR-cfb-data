"""Special teams by phase (stage 70): punt, kickoff, punt and kick return EPA, FG makes over expected.

The model is ``sportsdataverse.cfb.cfb_special_teams_phase``; this module adds no formula.
It runs it on the frame its constants were fitted on: the released pbp of one season's
FBS-vs-FBS games (both schedule divisions ``fbs``), every play type, the corrupt 2024 game
removed. One row per team per season, a ``season`` column first, ids and counts as Int64
(the released summaries' dtype; sdv-py returns Utf8 ids and UInt32 counts).

Kick returns are published with the other three phases although they are the least
reliable: on 2014-2023 the shrunk kick-return value's split-half reliability (.259) is
below the raw value's (.267), the one phase that fails that check.
"""

from __future__ import annotations

import polars as pl
from sportsdataverse.cfb import cfb_special_teams_phase
from sportsdataverse.cfb.cfb_special_teams_phase import PHASES

from cfb_data_build.summaries_input import _BAD_GAME_IDS

_PHASE_SUFFIXES: dict[str, pl.DataType] = {
    "n": pl.Int64,
    "epa_raw": pl.Float64,
    "epa_shrunk": pl.Float64,
    "epa_per_game": pl.Float64,
    "rank": pl.Float64,
}

#: ``cfb_special_teams_phase``, in column order, after ``season``.
OUTPUT_SCHEMA: dict[str, pl.DataType] = {
    "season": pl.Int64,
    "team_id": pl.Int64,
    "pos_team": pl.Utf8,
    "games": pl.Int64,
    **{
        f"{phase}_{suffix}": dtype
        for phase in PHASES
        for suffix, dtype in _PHASE_SUFFIXES.items()
    },
    "st_epa_per_game": pl.Float64,
    "st_rank": pl.Float64,
    "fg_att": pl.Int64,
    "fg_moe_raw": pl.Float64,
    "fg_moe_shrunk": pl.Float64,
    "fg_rank": pl.Float64,
}


def fbs_plays(pbp: pl.DataFrame, schedule: pl.DataFrame) -> pl.DataFrame:
    """The season's pbp rows of FBS-vs-FBS games (schedule divisions), bad games removed.

    Raises:
        KeyError: a non-empty schedule without the division columns.
    """
    if schedule.height == 0:  # no schedule published yet: nothing is FBS-vs-FBS
        return pbp.clear()
    missing = [
        c
        for c in ("game_id", "home_division", "away_division")
        if c not in schedule.columns
    ]
    if missing:  # never read a schema change as "no FBS games"
        raise KeyError(f"special_teams_phase: the schedule lacks {missing}")
    fbs = schedule.filter(
        (pl.col("home_division") == "fbs") & (pl.col("away_division") == "fbs")
    ).select(pl.col("game_id").cast(pl.Int64, strict=True))
    plays = pbp.with_columns(pl.col("game_id").cast(pl.Int64, strict=True))
    assert plays.schema["game_id"] == fbs.schema["game_id"]
    bad = [int(g) for g in _BAD_GAME_IDS]
    return plays.join(fbs, on="game_id", how="semi").filter(
        ~pl.col("game_id").is_in(bad)
    )


def special_teams_table(plays: pl.DataFrame, season: int) -> pl.DataFrame:
    """The published table for one season's FBS-vs-FBS plays.

    Raises:
        ValueError: the sdv-py output lacks a published column.
    """
    out = cfb_special_teams_phase(plays)
    if out.height == 0:  # no kept punt, kickoff or rated FG attempt
        return pl.DataFrame(schema=OUTPUT_SCHEMA)
    missing = [c for c in OUTPUT_SCHEMA if c != "season" and c not in out.columns]
    if missing:  # a renamed sdv-py column must fail the season, not publish as nulls
        raise ValueError(f"special_teams_phase {season}: the output lacks {missing}")
    out = out.with_columns(
        pl.col("team_id").cast(pl.Int64, strict=True),
        season=pl.lit(season, dtype=pl.Int64),
    )
    return out.select(pl.col(c).cast(t) for c, t in OUTPUT_SCHEMA.items())


def build_special_teams_phase(season: int, *, base: str = "cfb") -> pl.DataFrame:
    """``cfb_special_teams_phase`` for one season, from the released pbp and schedule.

    ``base`` is accepted for the derived-builder signature. Returns the empty
    :data:`OUTPUT_SCHEMA` frame for a season with no FBS-vs-FBS plays yet.
    """
    del base  # the inputs are the releases, not a local tree
    from sportsdataverse.cfb import load_cfb_pbp, load_cfb_schedule

    pbp = load_cfb_pbp(seasons=[season])
    if pbp is None or pbp.height == 0:
        return pl.DataFrame(schema=OUTPUT_SCHEMA)
    plays = fbs_plays(pbp, load_cfb_schedule(seasons=[season]))
    if plays.height == 0:  # e.g. only FBS-vs-FCS games so far
        return pl.DataFrame(schema=OUTPUT_SCHEMA)
    return special_teams_table(plays, season)
