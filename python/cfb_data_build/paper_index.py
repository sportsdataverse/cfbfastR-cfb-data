"""Paper Index per game (stage 67) and the season luck columns on ``team_summaries``.

The model is ``sportsdataverse.analytics.paper_index`` (Game on Paper's Paper Index; the
weights were fitted there and are not refitted here). This module adds no formula.
It owns the producer parts only:

* :func:`paper_index_games_table`: the sdv-py rows for a pbp frame, unchanged, plus
  ``paper_index_span``. One row per team per scored game, ids Int64 as the released
  pbp carries them (a float or string id raises). The winner comes from the game's
  final score, not the last play's running score (:func:`with_final_scores`).
* :func:`attach_luck`: the sdv-py ``deserved_wins`` roll-up of those rows joined
  onto a ``team_summaries`` frame: ``deserved_wins``, ``luck_wins``, ``luck_z``,
  their ranks, ``paper_index_games_n``, ``paper_index_span`` and
  ``paper_index_wins``.
* :func:`scored_season`: that table for one season, or an error. Both producers
  (stage 67 and the summaries build) call it, so neither can publish a season with
  games lost to the feed, or a fitted season whose accuracy is over the fit's bar.
* :func:`season_accuracy`: games and Brier per season, the numbers behind the gate
  and behind ``models/paper_index/accuracy.csv``.
* :func:`build_paper_index_games`: the stage-67 builder, one season of the
  committed ``cfb/pbp`` under ``base``.

Games counted are the ones the sdv-py function scores: completed, with a winner,
both sides at 20 or more scrimmage snaps, regular season and postseason, FBS and
FCS opponents alike. That is wider than ``valid_games`` (FBS vs FBS only), so
``paper_index_games_n`` is published beside the sums.

LEAKAGE: every column in :data:`LUCK_COLUMNS` is derived from game OUTCOMES (the
weights were fitted on who won, and ``luck_wins`` subtracts from the real win
count). None of them may be a model feature. The feature and metric lists that
are built by name pattern exclude them by name
(``cfb_higher_models.data.feature_columns``, ``league_averages.metric_columns``);
``tests/cfb_data_build/test_paper_index.py`` fails if either exclusion is removed.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import polars as pl
from sportsdataverse.analytics.paper_index import (
    GAMES_SCHEMA,
    HOLDOUT_SEASONS,
    PBP_COLUMNS,
    TRAIN_SEASONS,
    WEIGHTS,
    deserved_wins,
    paper_index_games,
)

from cfb_data_build.pin_guard import installed_commit
from cfb_data_build.team_summaries import _rank

LEAGUE = "cfb"

#: the released pbp's id columns; all Int64 there, and published unchanged
_ID_COLUMNS = ("game_id", "pos_team_id", "homeTeamId", "awayTeamId")

#: running-score column -> the pbp column holding the game's final score, one value
#: a game on every row (Int64, never null in 2004-2026)
FINAL_SCORES: dict[str, str] = {"homeScore": "homeFinalScore", "awayScore": "awayFinalScore"}

#: how sdv-py's keep-floor UserWarning starts (a regex, matched at the start of
#: the message); stage 67 turns it into an error. The stage test replays the real
#: warning, so a reworded message upstream fails there instead of passing here.
_KEEP_FLOOR_WARNING = r"paper_index_games: inputs computable for"

#: the fit's own Brier gate (sdv-py ``paper_index_oracle.json``); never raised to let a season through
BRIER_CEILING = 0.09

#: spans the gate applies to: the seasons the fit used or was scored on. The others were never
#: evaluated and six of them are over the bar, so ``out_of_span`` is their label, not a failure
GATED_SPANS = ("train", "holdout")

#: ``cfb_paper_index_games``: the sdv-py schema plus the in-sample label
OUTPUT_SCHEMA: dict[str, pl.DataType] = {
    "game_id": pl.Int64,
    "team_id": pl.Int64,
    **GAMES_SCHEMA,
    "paper_index_span": pl.Utf8,
}

#: every column :func:`attach_luck` adds to ``team_summaries`` (and so to
#: ``team_summaries_weekly``), in output order. All outcome-derived: see LEAKAGE.
LUCK_COLUMNS: tuple[str, ...] = (
    "deserved_wins",
    "luck_wins",
    "luck_z",
    "luck_wins_rank",
    "luck_z_rank",
    "paper_index_games_n",
    "paper_index_span",
    # appended last (issue #187) so no column before it moves; a test pins the order
    "paper_index_wins",
)


def _span(season: pl.Expr) -> pl.Expr:
    """``train`` / ``holdout`` / ``out_of_span`` from the sdv-py fit spans (read at call time)."""
    train, holdout = TRAIN_SEASONS[LEAGUE], HOLDOUT_SEASONS[LEAGUE]
    return (
        pl.when(season.is_between(*train))
        .then(pl.lit("train"))
        .when(season.is_between(*holdout))
        .then(pl.lit("holdout"))
        .otherwise(pl.lit("out_of_span"))
    )


def paper_index_span(season: int) -> str:
    """Where ``season`` sits against the Paper Index fit.

    ``train``: the season's shares were part of the fit (in-sample). ``holdout``:
    scored out of sample at fit time, though not fully clean (the EP model behind
    the EPA, success and explosiveness inputs was trained on seasons that include
    the holdout). ``out_of_span``: never seen by the fit, never evaluated.
    """
    return pl.select(_span(pl.lit(season))).item()


def with_final_scores(pbp: pl.DataFrame) -> pl.DataFrame:
    """``pbp`` with each game's final score on every row, for sdv-py's winner rule.

    sdv-py takes the winner from ``homeScore`` / ``awayScore`` on a game's last play.
    Where ESPN's feed stops before the last score, or numbers a play out of order,
    that row holds an earlier score: 22 games from 2007 to 2024 credited the loser,
    and 24 more with a level last row were dropped as ties (ACC-2026-0624). Nothing else in the
    model reads the two columns. A frame without the final columns is returned as is.
    """
    return pbp.with_columns(
        pl.coalesce(final, running).alias(running)
        for running, final in FINAL_SCORES.items()
        if {running, final} <= set(pbp.columns)
    )


def paper_index_games_table(pbp: pl.DataFrame) -> pl.DataFrame:
    """sdv-py ``paper_index_games`` rows for ``pbp``, plus ``paper_index_span``.

    Raises:
        TypeError: an id column is not Int64 (the released pbp's dtype).
        ValueError: ``pbp`` lacks a column the sdv-py function reads.
    """
    for c in _ID_COLUMNS:
        if c in pbp.columns and pbp.schema[c] != pl.Int64:
            raise TypeError(
                f"{c} is {pbp.schema[c]}: the released pbp carries Int64 ids and "
                "cfb_paper_index_games publishes them unchanged"
            )
    pbp = with_final_scores(pbp)
    games = paper_index_games(pbp.select([c for c in PBP_COLUMNS if c in pbp.columns]), LEAGUE)
    return games.with_columns(paper_index_span=_span(pl.col("season"))).select(list(OUTPUT_SCHEMA))


def season_accuracy(games: pl.DataFrame) -> pl.DataFrame:
    """One row per season: games scored, the Brier of the shares, the span, and the gate's verdict.

    ``brier`` is the mean of ``(paper_share - won) ** 2`` over team rows (the two rows of a game
    carry the same error, so it equals the per-game Brier). ``under_ceiling`` is measured for every
    season; only :data:`GATED_SPANS` seasons fail a build on it.
    """
    return (
        games.group_by("season")
        .agg(
            games=pl.col("game_id").n_unique(),
            brier=((pl.col("paper_share") - pl.col("won").cast(pl.Float64)) ** 2).mean(),
        )
        .with_columns(span=_span(pl.col("season")), under_ceiling=pl.col("brier") < BRIER_CEILING)
        .sort("season")
    )


def scored_season(pbp: pl.DataFrame, season: int) -> pl.DataFrame:
    """:func:`paper_index_games_table` for one season, refusing what must not be published.

    Raises:
        ValueError: sdv-py's keep-floor warning fired (inputs computable for fewer than 98% of
            the decided games; a warning there, but here it would publish a season with games
            missing); or a :data:`GATED_SPANS` season scores a Brier at or over
            :data:`BRIER_CEILING`. No released season 2004-2026 trips either.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=_KEEP_FLOOR_WARNING, category=UserWarning)
        try:
            games = paper_index_games_table(pbp)
        except UserWarning as feed_loss:
            raise ValueError(f"paper_index_games {season}: {feed_loss}") from feed_loss
    for row in season_accuracy(games).iter_rows(named=True):
        if row["span"] in GATED_SPANS and not row["under_ceiling"]:
            raise ValueError(
                f"paper_index_games {row['season']}: Brier {row['brier']:.4f} over {row['games']} games "
                f"is not under {BRIER_CEILING}, the bar the weights were fitted to ({row['span']} season)"
            )
    return games


def lineage() -> dict[str, str]:
    """What scored the rows: the installed sdv-py commit and a hash of the weights it holds.

    Written into each season's parquet metadata, because the sdv-py dependency follows ``main``
    and the file alone does not say which weights it was built with.
    """
    weights = json.dumps(WEIGHTS[LEAGUE], sort_keys=True).encode()
    return {
        "sportsdataverse_commit": installed_commit() or "unknown",
        "paper_index_weights_sha256": hashlib.sha256(weights).hexdigest(),
    }


def attach_luck(
    team_data: pl.DataFrame,
    games: pl.DataFrame,
    season: int,
    *,
    through_week: int | None = None,
) -> pl.DataFrame:
    """Join the season's deserved wins and luck onto a ``team_summaries`` frame.

    ``games`` is :func:`paper_index_games_table` output for the games the frame
    covers (a ``through_week`` snapshot passes only that snapshot's games). The
    sums are sdv-py ``deserved_wins``; ``paper_index_wins`` is sdv-py's ``wins``,
    the team's wins over the ``paper_index_games_n`` games counted, so
    ``paper_index_wins == luck_wins + deserved_wins``. A team with no scored game
    gets ``paper_index_games_n = paper_index_wins = 0`` and null luck. Ranks are over
    the frame's teams that have a value, 1 = the luckiest.

    Raises:
        ValueError: ``games`` carries another season; or, on a full-season build
            (``through_week`` is None), no team in the frame matched a scored
            game. An early snapshot can be empty; a season cannot, so that is an
            id that stopped matching, not a team without games.
        TypeError: a float ``team_id`` on either side.
    """
    luck = deserved_wins(games)
    stray = luck.filter(pl.col("season") != season)
    if stray.height:
        raise ValueError(
            f"paper index games for {season} carry other seasons: "
            f"{sorted(stray['season'].unique().to_list())}"
        )
    key = team_data.schema["team_id"]
    src = luck.schema["team_id"]
    if not src.is_integer() or not (key == pl.Utf8 or key.is_integer()):
        raise TypeError(
            f"paper index team_id is {src}, team_summaries team_id is {key}: "
            "ids join through an integer or string parse, never a float"
        )
    luck = luck.select(
        pl.col("team_id").cast(key),
        "deserved_wins",
        "luck_wins",
        "luck_z",
        paper_index_games_n=pl.col("games"),
        paper_index_wins=pl.col("wins"),
    )
    assert team_data.schema["team_id"] == luck.schema["team_id"]
    joined = team_data.join(luck, on="team_id", how="left", validate="1:1")
    if through_week is None and joined.height and joined["luck_wins"].count() == 0:
        # the left join and the zero fill below would publish this as a table
        # of zero counts and null luck, with nothing saying the ids missed
        raise ValueError(
            f"{season}: none of the {joined.height} team_summaries rows matched a "
            f"Paper Index game ({luck.height} teams scored): the team_id formats "
            "no longer agree"
        )
    return joined.with_columns(
        paper_index_games_n=pl.col("paper_index_games_n").fill_null(0),
        paper_index_wins=pl.col("paper_index_wins").fill_null(0),
        luck_wins_rank=_rank("luck_wins", descending=True),
        luck_z_rank=_rank("luck_z", descending=True),
        paper_index_span=pl.lit(paper_index_span(season)),
    ).select(*team_data.columns, *LUCK_COLUMNS)


def build_paper_index_games(season: int, *, base: str = "cfb") -> pl.DataFrame:
    """``cfb_paper_index_games`` for one season of the committed pbp under ``base``.

    Reads only ``{base}/pbp/parquet`` (no release fallback). Returns the empty
    :data:`OUTPUT_SCHEMA` frame when the season's pbp is missing.

    Raises:
        ValueError: :func:`scored_season` refused the season.
    """
    path = Path(base) / "pbp" / "parquet" / f"play_by_play_{season}.parquet"
    if not path.is_file():
        return pl.DataFrame(schema=OUTPUT_SCHEMA)
    return scored_season(pl.read_parquet(path, columns=[*PBP_COLUMNS, *FINAL_SCORES.values()]), season)
