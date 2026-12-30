"""Rebuild past seasons of a few datasets from their released files, after a producer fix.

The daily build writes the current season alone, so these fixes reach an older season only
when somebody rebuilds it. None of them needs the game finals: each table follows from
files that are already released, plus the banked odds files for ``betting``.

* ``adv_defensive_players`` (ACC-2026-0621): interceptions and breakups from ``player_box``
  where the play text names nobody (:mod:`cfb_data_build.defensive_box_fill`).
* ``cfb_rosters`` (ACC-2026-0620): the new ``details_season`` column
  (:func:`cfb_data_build.rosters_espn.with_details_season`).
* ``paper_index_games`` (ACC-2026-0624): the winner from the final score
  (:func:`cfb_data_build.paper_index.with_final_scores`), rebuilt from the released pbp.
* ``betting`` (ACC-2026-0338): the spreads and totals of 2012 to 2023 that
  cfbfastR-cfb-raw banked as text (``"[-7.5]"``) and an older reader took for null, plus the
  three columns the current season already has (:func:`cfb_data_build.reshapers.reshape_betting`
  over ``cfb/betting/json``). From 2023 the line is also picked again from the banked books'
  quotes in the same files (sdv-py issue 1612): the close, with its book and line type, and
  no line where only an in-game one was banked (:func:`pregame_quote`).
* ``cfb_schedules`` (ACC-2026-0338): no points and no winner for a game nobody played
  (:func:`cfb_data_build.schedules_unified.without_unplayed_scores`), and one row for a game
  listed under two ids (ACC-2026-0121,
  :func:`cfb_data_build.schedules_unified.without_repeated_games`).
* ``schedules`` (ACC-2026-0338), ESPN's own schedule: no score for a game nobody played
  (:func:`cfb_data_build.reshapers.reshape_schedules` leaves it empty from now on).
* ``special_teams_phase`` (NM-0770): the field goals tried before fourth down count for
  the kickers (:func:`cfb_data_build.special_teams_phase.with_fg_make_prob`), rebuilt from
  the released pbp and schedule.
* ``coach_tendencies`` (ACC-2026-0575): each head coach has the games they coached, not the
  team's season (:mod:`cfb_data_build.coach_games`), rebuilt from the released pbp and
  schedule. Commit the rebuilt parquets under ``cfb/`` too: ``coach_careers`` sums those.

Every rebuilt table is held against the released one: a difference its fix does not explain
is a problem, and one problem stops the upload of every season. ``release_tree`` lays the
downloaded assets out as the build's own ``{dataset}/parquet`` tree.

    python -m cfb_data_build.past_season_fixes build --released DIR --base OUT -s 2004 -e 2025
    python -m cfb_data_build.past_season_fixes publish --base OUT -s 2004 -e 2025

``--datasets betting cfb_schedules`` takes some of them; both actions need the same list.

``team_summaries`` carries the season sums of ``paper_index_games``: republish it afterwards
with :mod:`cfb_data_build.summaries_republish`. The poll fix re-reads ESPN instead:
``python -m cfb_data_build --dataset poll_analytics -s 2025 -e 2025 --publish``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import polars as pl

from sportsdataverse.cfb.cfb_pbp import _pregame_line

from cfb_data_build.build import _resolve_team_names
from cfb_data_build.coach_games import game_coaches
from cfb_data_build.config import REGISTRY, DatasetSpec
from cfb_data_build.defensive_box_fill import STATS, fill_from_box
from cfb_data_build.derived import METADATA
from cfb_data_build.derived import SPECS as DERIVED_SPECS
from cfb_data_build.io import dataset_stem, gzip_csv, write_dataset
from cfb_data_build.paper_index import FINAL_SCORES, build_paper_index_games
from cfb_data_build.publish import publish_dataset
from cfb_data_build.reshapers import CALLED_OFF, reshape_betting
from cfb_data_build.rosters_espn import SPEC as ROSTERS_SPEC
from cfb_data_build.rosters_espn import with_details_season
from cfb_data_build.schedules_unified import SPEC as SCHEDULES_SPEC
from cfb_data_build.schedules_unified import (
    repeated_games,
    without_repeated_games,
    without_unplayed_scores,
)
from cfb_data_build.special_teams_phase import OUTPUT_SCHEMA as SPECIAL_TEAMS_SCHEMA
from cfb_data_build.special_teams_phase import fbs_plays, special_teams_table
from cfb_data_build.summaries_republish import _moved
from cfb_data_build.tendencies import coach_tendencies, counted_plays, require_coaches
from cfb_data_ingest import RAW_BASE

SPECS: dict[str, DatasetSpec] = {
    "adv_defensive_players": REGISTRY["adv_defensive_players"],
    "cfb_rosters": ROSTERS_SPEC,
    "paper_index_games": DERIVED_SPECS["paper_index_games"],
    "betting": REGISTRY["betting"],
    "cfb_schedules": SCHEDULES_SPEC,
    "schedules": REGISTRY["schedules"],
    "special_teams_phase": DERIVED_SPECS["special_teams_phase"],
    "coach_tendencies": REGISTRY["coach_tendencies"],
}
#: Datasets whose release carries ``.csv.gz`` and no plain ``.csv``.
GZIPPED = ("cfb_rosters", "cfb_schedules")

_PLAYER_KEY = ["game_id", "def_pos_team_id", "player_name"]


def _same(old: pl.DataFrame, new: pl.DataFrame) -> bool:
    """Equal row for row; floats may differ by summation noise."""
    if old.schema != new.schema or old.height != new.height:
        return False
    return not any(_moved(old[c], new[c]).any() for c in old.columns)


def rosters_problems(old: pl.DataFrame, new: pl.DataFrame) -> list[str]:
    """Anything but the added ``details_season`` column."""
    problems = []
    if not _same(old.drop("details_season", strict=False), new.drop("details_season")):
        problems.append("a column other than details_season moved")
    early = new.filter(pl.col("details_season") < pl.col("season")).height
    if early or new["details_season"].null_count():
        problems.append("details_season is null or before the row's season")
    return problems


def defensive_problems(old: pl.DataFrame, new: pl.DataFrame) -> list[str]:
    """Anything but interceptions and breakups that went up to the box's count."""
    if old.schema != new.schema:
        return ["schema differs"]
    problems = []
    if new.select(_PLAYER_KEY).is_duplicated().any():
        problems.append("a player has two rows in one game")
    filled = {c for s in STATS for c in s.fills}
    ids = {*_PLAYER_KEY, "def_pos_team", "season", "week"}
    kept = [c for c in old.columns if c not in filled | ids]
    team_game = ["game_id", "def_pos_team_id"]

    def total(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
        return df.group_by(team_game).agg(pl.col(cols).sum())

    both = total(old, kept).join(
        total(new, kept), on=team_game, how="full", suffix="_new", coalesce=True
    )
    for c in kept:
        gap = pl.col(c).fill_null(0) - pl.col(f"{c}_new").fill_null(0)
        if n := both.filter(gap.abs() > 1e-6).height:
            problems.append(f"{c}: {n} team-games moved")
    counts = [s.count for s in STATS if s.count in old.columns]  # 2004 has no breakups
    both = total(old, counts).join(total(new, counts), on=team_game, how="left", suffix="_new")
    for c in counts:
        less = pl.col(f"{c}_new").fill_null(0) < pl.col(c).fill_null(0)
        if n := both.filter(less).height:
            problems.append(f"{c}: {n} team-games lost some")
    return problems


def paper_index_problems(
    old: pl.DataFrame, new: pl.DataFrame, pbp: pl.DataFrame
) -> list[str]:
    """Anything outside the games whose last play does not hold the final score."""
    if old.schema != new.schema:
        return ["schema differs"]
    last = pbp.group_by("game_id", maintain_order=True).agg(
        pl.col([*FINAL_SCORES, *FINAL_SCORES.values()]).last()
    )
    stale = last.filter(
        pl.any_horizontal(pl.col(r) != pl.col(f) for r, f in FINAL_SCORES.items())
    )["game_id"]
    rest = ~pl.col("game_id").is_in(stale.implode())
    by = ["game_id", "team_id"]
    if not _same(old.filter(rest).sort(by), new.filter(rest).sort(by)):
        return ["a game whose last play holds the final score moved"]
    problems = []
    if lost := set(old["game_id"]) - set(new["game_id"]):
        problems.append(f"{len(lost)} games lost: {sorted(lost)[:5]}")
    winners = (
        new.select("game_id", "team_id", "won")
        .join(last.select("game_id", *FINAL_SCORES.values()), on="game_id")
        .join(
            pbp.select("game_id", "homeTeamId", "awayTeamId").unique("game_id"),
            on="game_id",
        )
    )
    home, away = (pl.col(c) for c in FINAL_SCORES.values())
    margin = pl.when(pl.col("team_id") == pl.col("homeTeamId")).then(home - away)
    margin = margin.otherwise(away - home)
    if n := winners.filter((margin > 0) != pl.col("won").cast(pl.Boolean)).height:
        problems.append(f"{n} rows credit a team that did not win")
    return problems


#: ESPN's summary lists no odds from here on, so the line comes from its core odds endpoint.
CLOSING_LINES_FROM = 2023
#: What the pick does to 2023 to 2025 (December 30, 2026): at most 75 of 911 spreads move, by 7
#: points at most, and at most 36 of 966 games lose an in-game line.
MAX_LINE_MOVE = 7.0
MAX_MOVED = 0.1


def banked_odds(game_id: int) -> dict[str, Any]:
    """The odds cfbfastR-cfb-raw banked for a game. Raises when the file cannot be read."""
    from sportsdataverse.dl_utils import download  # pooled session + retry/backoff

    resp = download(f"{RAW_BASE}/betting/json/{game_id}.json")
    if resp.status_code != 200:
        raise RuntimeError(f"betting/json/{game_id}.json answered {resp.status_code}")
    return json.loads(resp.text)


def pregame_quote(odds: dict[str, Any]) -> dict[str, Any]:
    """The banked odds with the line sdv-py picks today: a named book's close, current or open.

    Until December 2026 the processor took ESPN BET's current line, or whatever came first when
    it was missing, which for 37 games is ESPN's in-game line. Those get no line at all.
    """
    full = odds.get("odds_full")
    items = full.get("items") if isinstance(full, dict) else None
    if odds.get("odds_source") != "core_odds_api" or odds.get("odds_provider") or not items:
        return odds
    line = _pregame_line(items)
    if line is None:
        none = dict.fromkeys(("game_spread", "home_team_spread", "over_under", "home_favorite"))
        return odds | none | {"game_spread_available": False, "over_under_available": False}
    spread, total, home_favorite, line_type, book = line
    return odds | {
        "game_spread": spread,
        "home_team_spread": spread,
        "over_under": total,
        "over_under_available": total is not None,
        "home_favorite": home_favorite,
        "game_spread_available": True,
        "odds_provider": book,
        "odds_line_type": line_type,
    }


def rebuild_betting(
    old: pl.DataFrame, read: Callable[[int], dict[str, Any]] | None = None
) -> pl.DataFrame:
    """The released games, in their order, read again from the banked odds."""
    with ThreadPoolExecutor(8) as pool:
        odds = list(pool.map(read or banked_odds, old["game_id"]))
    keys = old.select("game_id", "season", "week").rows()
    new = pl.concat(
        (
            reshape_betting(
                {
                    "id": g,
                    "season": s,
                    "week": w,
                    "betting": pregame_quote(b) if s >= CLOSING_LINES_FROM else b,
                }
            )
            for (g, s, w), b in zip(keys, odds, strict=True)
        ),
        how="vertical_relaxed",  # a game without a line has untyped nulls
    )
    return new.cast({c: t for c, t in old.schema.items() if c in new.columns})


def betting_problems(old: pl.DataFrame, new: pl.DataFrame) -> list[str]:
    """Anything but a null line that got its number, and the three newer columns.

    The favorite may move only with a spread that was null, and a total only from ESPN's 0 or
    -1 to null. From 2023 a released line may also move to a named book's quote, or go when no
    book had one, by at most ``MAX_LINE_MOVE`` points and in at most ``MAX_MOVED`` of the games.
    """
    lines = ["game_spread", "over_under", "home_team_spread"]
    added = {"over_under_available", "odds_provider", "odds_line_type"}
    if set(new.columns) != set(old.columns) | added:
        return ["columns differ"]
    if old["game_id"].to_list() != new["game_id"].to_list():
        return ["games differ"]
    problems = []
    late = new["season"] >= CLOSING_LINES_FROM
    named = late & new["odds_provider"].is_not_null() & new["odds_line_type"].is_not_null()
    dropped = (
        late
        & (new["odds_source"] == "core_odds_api")
        & new["odds_provider"].is_null()
        & new["game_spread"].is_null()
        & new["over_under"].is_null()
        & (new["game_spread_available"] == False)  # noqa: E712
    )
    picked = {*lines, "home_favorite", "game_spread_available", "over_under_available"}
    for c in old.columns:
        moved = pl.Series(~old[c].eq_missing(new[c]))
        if c in picked:
            moved &= ~(named | dropped)
        if c in ("odds_provider", "odds_line_type"):  # a label may be added, never changed
            moved &= old[c].is_not_null()
        if c in lines:
            moved &= old[c].is_not_null()
        if c == "home_favorite":
            moved &= old["game_spread"].is_not_null()
        if c == "over_under":
            moved &= ~((old[c] <= 0) & new[c].is_null()).fill_null(False)
        if n := int(moved.sum()):
            problems.append(f"{c}: {n} released values moved")
    for c in ("game_spread", "over_under"):
        if n := int(((old[c] - new[c]).abs() > MAX_LINE_MOVE).sum()):
            problems.append(f"{c}: {n} lines moved by more than {MAX_LINE_MOVE} points")
    if (n := int((old["game_spread"] != new["game_spread"]).sum())) > MAX_MOVED * new.height:
        problems.append(f"game_spread: {n} lines moved, too many for a close beside a current line")
    if int(dropped.sum()) > MAX_MOVED * new.height:
        problems.append(f"{int(dropped.sum())} games lost their line")
    quoted = new.filter(pl.col("game_spread_available") == True)  # noqa: E712
    if n := quoted.filter(pl.any_horizontal(pl.col(lines[0], lines[2]).is_null())).height:
        problems.append(f"{n} games with a spread available still have none")
    # home-relative: negative is a home favorite, and the two spread columns agree
    spread = pl.col("game_spread")
    wrong = (spread != pl.col("home_team_spread")) | ((spread < 0) != pl.col("home_favorite"))
    if n := quoted.filter(wrong).height:
        problems.append(f"{n} spreads disagree with the favorite")
    if n := new.filter(pl.col("over_under") <= 0).height:
        problems.append(f"{n} totals are not a total")
    return problems


def schedules_problems(old: pl.DataFrame, new: pl.DataFrame) -> list[str]:
    """Anything but the two schedule fixes.

    Points and winners may go null on a game scored 0-0. A row may go when a row that stays
    lists the same game (:func:`repeated_games`), and that row may then take the venue of a
    row it replaces, where it had none.
    """
    if old.schema != new.schema:
        return ["schema differs"]
    kept_ids = set(new["game_id"])
    if len(kept_ids) < new.height or not kept_ids <= set(old["game_id"]):
        return ["a game appeared"]
    # as the build does: a 0-0 nobody played doesn't contradict the other row's score
    twins = repeated_games(without_unplayed_scores(old)).filter(
        ~pl.col("game_id").is_in(list(kept_ids)), pl.col("game_id_kept").is_in(list(kept_ids))
    )
    if lost := sorted(set(old["game_id"]) - kept_ids - set(twins["game_id"])):
        return [f"games dropped with no other row: {lost}"]
    old = old.join(new, on="game_id", how="semi", maintain_order="left")
    venue = ["venue", "venue_id"]
    moved = ~pl.Series(
        [a == b for a, b in zip(old.select(venue).iter_rows(), new.select(venue).iter_rows(), strict=True)],
        dtype=pl.Boolean,
    )
    # a venue may only come from a row that went, into a row that had none
    given = set(twins.select("game_id_kept", *venue).iter_rows())
    if not old.filter(moved).select(pl.all_horizontal(pl.col(venue).is_null()).all()).item() or not (
        set(new.filter(moved).select("game_id", *venue).iter_rows()) <= given
    ):
        return ["a venue moved that no dropped row gave"]
    result = ["home_points", "away_points", "home_winner", "away_winner"]
    if not _same(old.drop(result + venue), new.drop(result + venue)):
        return ["a column other than points and winners moved"]
    zero = (old["home_points"] == 0) & (old["away_points"] == 0)
    zero = zero.fill_null(False)
    if not _same(old.filter(~zero).select(result), new.filter(~zero).select(result)):
        return ["a game with points on the board moved"]
    left = new.filter(zero).select(pl.any_horizontal(pl.col(result).is_not_null()).sum())
    return [f"{n} games are still 0-0"] if (n := left.item()) else []


_ESPN_SCORES = ["home_score", "away_score"]


def _never_played(games: pl.DataFrame) -> pl.Series:
    """Games called off with no points on the board."""
    return games.select(
        (pl.col("status").is_in(CALLED_OFF) & (pl.col("home_score") == 0) & (pl.col("away_score") == 0)).fill_null(False)
    ).to_series()


def espn_schedules_problems(old: pl.DataFrame, new: pl.DataFrame) -> list[str]:
    """Anything but the 0-0 of a canceled or postponed game that went empty."""
    if old.schema != new.schema:
        return ["schema differs"]
    if not _same(old.drop(_ESPN_SCORES), new.drop(_ESPN_SCORES)):
        return ["a column other than the scores moved"]
    unplayed = _never_played(old)
    if not _same(old.filter(~unplayed), new.filter(~unplayed)):
        return ["a game that was played moved"]
    left = new.filter(unplayed).select(pl.any_horizontal(pl.col(_ESPN_SCORES).is_not_null()).sum()).item()
    return [f"{left} games are still 0-0"] if left else []


def special_teams_problems(
    old: pl.DataFrame, new: pl.DataFrame, plays: pl.DataFrame
) -> list[str]:
    """Anything but field goals added from the attempts the pbp gives no make probability.

    ``plays`` are the season's FBS-vs-FBS plays as released.
    """
    fg = [c for c in SPECIAL_TEAMS_SCHEMA if c.startswith("fg_")]
    if old.schema != new.schema:
        return ["schema differs"]
    if not _same(old.drop(fg), new.drop(fg)):
        return ["a column other than the field goals moved"]
    unrated = (
        plays.filter(pl.col("fg_attempt") & pl.col("fg_make_prob").is_null())
        .group_by(team_id=pl.col("pos_team_id").cast(pl.Int64))
        .agg(unrated=pl.len())
    )
    both = (
        old.select("team_id", "fg_att", "fg_moe_raw")
        .join(new.select("team_id", "fg_att", "fg_moe_raw"), on="team_id", suffix="_new")
        .join(unrated, on="team_id", how="left")
        .with_columns(
            pl.col("fg_att", "fg_att_new").fill_null(0), pl.col("unrated").fill_null(0)
        )
        .with_columns(added=pl.col("fg_att_new") - pl.col("fg_att"))
    )
    problems = []
    if n := both.filter(pl.col("added") < 0).height:
        problems.append(f"{n} teams lost field goals")
    if n := both.filter(pl.col("added") > pl.col("unrated")).height:
        problems.append(f"{n} teams gained more field goals than were left out")
    same = both.filter(pl.col("added") == 0)
    if n := int(_moved(same["fg_moe_raw"], same["fg_moe_raw_new"]).sum()):
        problems.append(f"{n} teams with the same field goals have another raw value")
    return problems


def coach_problems(
    old: pl.DataFrame, new: pl.DataFrame, teams: pl.DataFrame, named: pl.DataFrame
) -> list[str]:
    """Anything but games that moved from one head coach to another, or to one from none.

    ``teams`` is the season's ``team_tendencies``: a team whose every game has a coach
    (``named``: ``pos_team_id``, ``all_named``) splits its games and plays among them exactly,
    and no team gives out more than it has.
    """
    if set(old.columns) != set(new.columns):
        return [f"columns differ: {sorted(set(old.columns) ^ set(new.columns))[:5]}"]
    new = new.select(old.columns)
    if moved := [c for c in old.columns if old.schema[c] != new.schema[c]]:
        return [f"types differ: {moved[:5]}"]
    by = ["pos_team_id", "coach"]
    if new.select(by).is_duplicated().any():
        return ["a coach has two rows for one team"]
    problems = []
    if lost := sorted(set(old["pos_team_id"]) - set(new["pos_team_id"])):
        problems.append(f"teams lost: {lost[:5]}")
    # a coach who kept every game keeps the row
    kept = new.join(old.select(*by, "games", "plays"), on=[*by, "games", "plays"], how="semi")
    before = old.join(kept.select(by), on=by, how="semi").sort(by)
    if not _same(before, kept.sort(by)):
        problems.append("a coach with the same games and plays has other values")
    count = ["games", "plays"]
    split = (
        new.group_by("pos_team_id")
        .agg(pl.col(count).sum())
        .join(teams.select("pos_team_id", *count), on="pos_team_id", how="left", suffix="_team")
        .join(named, on="pos_team_id", how="left")
    )
    for c in count:
        have, whole = pl.col(c), pl.col(f"{c}_team")
        wrong = (have > whole) | ((have != whole) & pl.col("all_named"))
        if n := split.filter(wrong.fill_null(True)).height:
            problems.append(f"{c}: {n} teams' coaches do not add up to the team")
    return problems


def _path(tree: Path, dataset: str, stem: str, season: int) -> Path:
    return tree / dataset / "parquet" / f"{dataset_stem(stem, season)}.parquet"


def _defenders(season: int, released: Path) -> tuple[pl.DataFrame, list[str]]:
    def read(d: str) -> pl.DataFrame:
        return pl.read_parquet(_path(released, d, d, season))

    old = read("adv_defensive_players")
    new = fill_from_box(old, read("player_box"), read("adv_team"))
    return new, defensive_problems(old, new)


def _rosters(season: int, released: Path) -> tuple[pl.DataFrame, list[str]]:
    old = pl.read_parquet(_path(released, "cfb_rosters", "cfb_rosters", season))
    new = with_details_season(old, season, released)
    return new, rosters_problems(old, new)


def _paper_index(season: int, released: Path) -> tuple[pl.DataFrame, list[str]]:
    stem = SPECS["paper_index_games"].stem
    old = pl.read_parquet(_path(released, "paper_index_games", stem, season))
    scores = [*FINAL_SCORES, *FINAL_SCORES.values()]
    pbp = pl.read_parquet(
        _path(released, "pbp", "play_by_play", season),
        columns=["game_id", "homeTeamId", "awayTeamId", *scores],
    )
    new = build_paper_index_games(season, base=str(released))
    return new, paper_index_problems(old, new, pbp)


def _betting(season: int, released: Path) -> tuple[pl.DataFrame, list[str]]:
    old = pl.read_parquet(_path(released, "betting", "betting", season))
    new = rebuild_betting(old)
    return new, betting_problems(old, new)


def _schedules(season: int, released: Path) -> tuple[pl.DataFrame, list[str]]:
    old = pl.read_parquet(_path(released, "cfb_schedules", "cfb_schedules", season))
    new = without_repeated_games(without_unplayed_scores(old))
    return new, schedules_problems(old, new)


def _espn_schedules(season: int, released: Path) -> tuple[pl.DataFrame, list[str]]:
    old = pl.read_parquet(_path(released, "schedules", "cfb_schedule", season))
    unplayed = _never_played(old)
    new = old.with_columns(pl.when(~unplayed).then(pl.col(c)).alias(c) for c in _ESPN_SCORES)
    return new, espn_schedules_problems(old, new)


def _special_teams(season: int, released: Path) -> tuple[pl.DataFrame, list[str]]:
    def read(d: str, stem: str) -> pl.DataFrame:
        return pl.read_parquet(_path(released, d, stem, season))

    old = read("special_teams_phase", SPECS["special_teams_phase"].stem)
    plays = fbs_plays(read("pbp", "play_by_play"), read("cfb_schedules", "cfb_schedules"))
    new = special_teams_table(plays, season)
    return new, special_teams_problems(old, new, plays)


def unlisted_games(plays: pl.DataFrame, master: pl.DataFrame) -> list[str]:
    """Released games the schedule lacks: no coach can be given them, so their plays would leave the table."""
    ids = plays.select(pl.col("game_id").cast(pl.Int64)).unique()
    gone = ids.join(master.select(pl.col("game_id").cast(pl.Int64)), on="game_id", how="anti")["game_id"].sort().to_list()
    return [f"{len(gone)} released games are not in the schedule master: {gone[:5]}"] if gone else []


def _coaches(season: int, released: Path) -> tuple[pl.DataFrame, list[str]]:
    def read(d: str, stem: str) -> pl.DataFrame:
        return pl.read_parquet(_path(released, d, stem, season))

    master = released / "cfb_schedule_master.parquet"  # cfbfastR-cfb-raw's, which has the scores
    # the release names the teams; the build groups by their ids, as the game finals have them
    pbp = read("pbp", "play_by_play")
    plays = pbp.drop("pos_team", "def_pos_team").rename(
        {"pos_team_id": "pos_team", "def_pos_team_id": "def_pos_team"}
    )
    coaches = require_coaches(game_coaches(season, master), season)
    new = coach_tendencies(plays, coaches, read("cfb_schedules", "cfb_schedules"))
    new = _resolve_team_names(new, season, master)
    named = (
        counted_plays(plays)
        .select(pl.col("game_id").cast(pl.Int64), team_id=pl.col("pos_team").cast(pl.Int64))
        .drop_nulls()
        .unique()
        .join(coaches, on=["game_id", "team_id"], how="left")
        .group_by(pos_team_id="team_id")
        .agg(all_named=pl.col("coach").is_not_null().all())
    )
    old = read("coach_tendencies", "coach_tendencies")
    teams = read("team_tendencies", "team_tendencies")
    return new, [*unlisted_games(plays, pl.read_parquet(master, columns=["game_id"])), *coach_problems(old, new, teams, named)]


#: dataset -> its rebuild: the new table and what the fix does not explain.
REBUILDS: dict[str, Callable[[int, Path], tuple[pl.DataFrame, list[str]]]] = {
    "adv_defensive_players": _defenders,
    "cfb_rosters": _rosters,
    "paper_index_games": _paper_index,
    "betting": _betting,
    "cfb_schedules": _schedules,
    "schedules": _espn_schedules,
    "special_teams_phase": _special_teams,
    "coach_tendencies": _coaches,
}


def build_season(
    season: int, released: Path, base: Path, datasets: Sequence[str] = tuple(SPECS)
) -> dict[str, list[str]]:
    """Rebuild and write the season's tables; returns the problems per dataset."""
    problems = {}
    for dataset in datasets:
        spec = SPECS[dataset]
        new, problems[dataset] = REBUILDS[dataset](season, released)
        metadata = METADATA[dataset]() if dataset in METADATA else None
        paths = write_dataset(
            new, spec.dataset, season, spec.stem, base=base, metadata=metadata
        )
        if dataset in GZIPPED:
            gzip_csv(paths)
        print(f"{season} {dataset}: {new.height} rows rebuilt", flush=True)
        for p in problems[dataset]:
            print(f"::error::{season} {dataset}: {p}", flush=True)
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("build", "publish"))
    ap.add_argument("-s", "--start-year", type=int, required=True)
    ap.add_argument("-e", "--end-year", type=int, required=True)
    ap.add_argument("--base", type=Path, required=True, help="the rebuilt tree")
    ap.add_argument("--released", type=Path, help="build: the released parquets")
    ap.add_argument("--datasets", nargs="+", choices=tuple(SPECS), default=tuple(SPECS))
    ap.add_argument("--dry-run", action="store_true", help="publish: name the uploads only")
    args = ap.parse_args(argv)
    seasons = range(args.start_year, args.end_year + 1)
    if args.action == "build":
        if args.released is None:
            ap.error("build needs --released")
        bad = [
            p
            for season in seasons
            for found in build_season(
                season, args.released, args.base, args.datasets
            ).values()
            for p in found
        ]
        return 1 if bad else 0
    for season in seasons:
        for dataset in args.datasets:
            publish_dataset(SPECS[dataset], season, base=args.base, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
