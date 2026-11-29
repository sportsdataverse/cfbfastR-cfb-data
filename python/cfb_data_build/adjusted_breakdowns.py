"""Adjusted team breakdowns (stage 69): success, down, half and play-type splits.

The model is ``sportsdataverse.cfb.cfb_adjusted_breakdowns``; this module adds no
formula. It runs it on the frame the breakdowns' tiers and shrinkage constants were
fitted on: the released pbp + schedule through :func:`prepare_plays_input` (the
team-summaries input). One row per team per season, a ``season`` column first, ids as
Int64 (the released summaries' dtype; sdv-py returns Utf8) and play counts as Int64.

Each published breakdown and side carries ``_raw``, ``_adj`` (null when that breakdown
is published raw), ``_shrunk`` (the display value), ``_n`` and ``_rank``. Which
breakdowns are published, and whether adjusted or raw, is sdv-py's: the column list
follows the pinned version, and a season whose output lacks one of them fails.
"""

from __future__ import annotations

import polars as pl
from sportsdataverse.cfb import cfb_adjusted_breakdowns
from sportsdataverse.cfb.cfb_adjusted_breakdowns import _PUBLISHED

from cfb_data_build.summaries_input import prepare_plays_input

_SUFFIXES: dict[str, pl.DataType] = {
    "raw": pl.Float64,
    "adj": pl.Float64,
    "shrunk": pl.Float64,
    "n": pl.Int64,
    "rank": pl.Float64,
}

#: ``cfb_adjusted_breakdowns``, in column order: season, ids, then five columns per
#: published (breakdown, side). DATASETS.md lists the published set by hand: update it on a
#: pin bump that changes sdv-py's published breakdowns (the schema test pins the count).
OUTPUT_SCHEMA: dict[str, pl.DataType] = {
    "season": pl.Int64,
    "team_id": pl.Int64,
    "pos_team": pl.Utf8,
    **{
        f"{metric}_{side}_{suffix}": dtype
        for metric, side in _PUBLISHED
        for suffix, dtype in _SUFFIXES.items()
    },
}


def breakdowns_table(plays: pl.DataFrame, season: int) -> pl.DataFrame:
    """The published breakdowns for one season's ``prepare_plays_input`` frame.

    Raises:
        ValueError: the sdv-py output lacks a published column.
    """
    out = cfb_adjusted_breakdowns(plays)
    if out.height == 0:  # every play garbage time, or no team with two games yet
        return pl.DataFrame(schema=OUTPUT_SCHEMA)
    missing = [c for c in OUTPUT_SCHEMA if c != "season" and c not in out.columns]
    if missing:  # a renamed sdv-py column must fail the season, not publish as nulls
        raise ValueError(f"adjusted_breakdowns {season}: the output lacks {missing}")
    out = out.with_columns(
        pl.col("team_id").cast(pl.Int64, strict=True),
        season=pl.lit(season, dtype=pl.Int64),
    )
    return out.select(pl.col(c).cast(t) for c, t in OUTPUT_SCHEMA.items())


def build_adjusted_breakdowns(season: int, *, base: str = "cfb") -> pl.DataFrame:
    """``cfb_adjusted_breakdowns`` for one season, from ``team_summaries``' inputs.

    ``base`` is accepted for the derived-builder signature; the inputs are the released
    pbp and schedule. Returns the empty :data:`OUTPUT_SCHEMA` frame for a season with
    no plays yet.
    """
    del base  # same inputs as team_summaries: the releases, not a local tree
    from sportsdataverse.cfb import load_cfb_pbp, load_cfb_schedule

    pbp = load_cfb_pbp(seasons=[season])
    if pbp is None or pbp.height == 0:
        return pl.DataFrame(schema=OUTPUT_SCHEMA)
    schedule = load_cfb_schedule(seasons=[season])
    plays = prepare_plays_input(pbp, schedule, season)
    if plays.height == 0:  # e.g. only FBS-vs-FCS games so far: nothing to fit
        return pl.DataFrame(schema=OUTPUT_SCHEMA)
    return breakdowns_table(plays, season)
