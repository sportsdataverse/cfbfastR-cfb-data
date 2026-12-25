"""Special teams by phase (stage 70): punt, kickoff, punt and kick return EPA, FG makes over expected.

The model is ``sportsdataverse.cfb.cfb_special_teams_phase``. It runs on the frame its
constants were fitted on: the released pbp of one season's FBS-vs-FBS games (both schedule
divisions ``fbs``), every play type, the corrupt 2024 game removed. One row per team per
season, a ``season`` column first, ids and counts as Int64 (the released summaries' dtype;
sdv-py returns Utf8 ids and UInt32 counts).

One thing is added while ``uv.lock`` pins an sdv-py older than sportsdataverse-py#2004 (NM-0770):
the pbp stores ``fg_make_prob`` on fourth down only, and that version leaves out the field goals
tried earlier (5 to 9% a season). :func:`with_fg_make_prob`
scores them with the same bundled model, and :data:`FG_KAPPA` is the kicker prior refitted with
them. Both repeat what #2004 does, so on a newer pin they change nothing and can go.

Kick returns are published with the other three phases, labelled noisier: on 2014-2023
the shrunk kick-return value's split-half reliability (.259) is below the raw value's
(.267), the one phase that fails that check. Punt returns are less reliable on both
values (.156 raw, .192 shrunk), but shrinking helps them.
"""

from __future__ import annotations

import polars as pl
from sportsdataverse.cfb import cfb_special_teams_phase
from sportsdataverse.cfb.cfb_special_teams_phase import (
    PHASES,
    _fg_attempts,
    _fg_kicker_values,
    _frame,
    _kept,
    _rank,
)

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
    bad = [int(g) for g in _BAD_GAME_IDS]
    return plays.join(fbs, on="game_id", how="semi").filter(
        ~pl.col("game_id").is_in(bad)
    )


#: Prior strength, in attempts, of a kicker's makes over expected: sportsdataverse-py#2004's value,
#: fitted on 2014-2023 with every attempt rated (118.6 without the ones before fourth down).
FG_KAPPA = 99.1

_FG_SPOT = "start.yardsToEndzone"


def with_fg_make_prob(plays: pl.DataFrame) -> pl.DataFrame:
    """``plays`` with ``fg_make_prob`` on the field goals tried before fourth down too.

    The bundled model reads the spot and the season, as it does on fourth down. An attempt
    with no usable spot stays null, so unrated.

    Raises:
        RuntimeError: the bundled field goal model is missing.
    """
    from sportsdataverse.cfb.cfb_fourth_down import _fg_make_prob

    rows = plays.with_row_index("_i")
    todo = rows.filter(
        pl.col("fg_attempt")
        & pl.col("fg_make_prob").is_null()
        & pl.col(_FG_SPOT).is_between(1, 99)
        & pl.col("season").is_not_null()
    ).select(
        "_i",
        yards_to_goal=pl.col(_FG_SPOT).cast(pl.Float64),
        season=pl.col("season").cast(pl.Float64),
    )
    if todo.is_empty():
        return plays
    prob = pl.Series(_fg_make_prob(todo.drop("_i").to_pandas()), dtype=pl.Float64).fill_nan(None)
    if prob.null_count():
        raise RuntimeError("special_teams_phase: sdv-py's field goal model is missing")
    return plays.with_columns(
        fg_make_prob=plays["fg_make_prob"].cast(pl.Float64).scatter(todo["_i"], prob)
    )


def _fg_shrunk(plays: pl.DataFrame) -> pl.DataFrame:
    """``team_id`` (text, as sdv-py keys teams) and ``fg_moe_shrunk`` under :data:`FG_KAPPA`."""
    attempts = _fg_attempts(_kept(_frame(plays)))
    n = pl.col("n")
    return (
        _fg_kicker_values(attempts, FG_KAPPA)
        .group_by("team_id")
        .agg(fg_moe_shrunk=(pl.col("shrunk") * n).sum() / n.sum())
    )


def special_teams_table(plays: pl.DataFrame, season: int) -> pl.DataFrame:
    """The published table for one season's FBS-vs-FBS plays.

    Raises:
        ValueError: the sdv-py output lacks a published column.
    """
    plays = with_fg_make_prob(plays)
    out = cfb_special_teams_phase(plays)  # zero rows cast to the empty schema below
    missing = [c for c in OUTPUT_SCHEMA if c != "season" and c not in out.columns]
    if missing:  # a renamed sdv-py column must fail the season, not publish as nulls
        raise ValueError(f"special_teams_phase {season}: the output lacks {missing}")
    out = (
        out.drop("fg_moe_shrunk")
        .join(_fg_shrunk(plays), on="team_id", how="left", maintain_order="left")
        .with_columns(fg_rank=_rank("fg_moe_shrunk", descending=True))
    )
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
