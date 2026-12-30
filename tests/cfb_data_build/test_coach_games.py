"""Which games each head coach has, on real schedules and CFBD's own records.

``coach_games_schedule.parquet`` holds the games of eight team-seasons from the ESPN schedule
master (cfbfastR-cfb-raw, copied 2026-12-30). The expected coaches are the public record of
each season: who was fired when, and who coached the bowl.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cfb_data_build import coach_games as cg
from cfb_data_build.coaches import load_coach_seasons

SCHEDULE = Path(__file__).parent / "fixtures" / "coach_games_schedule.parquet"
NO_RUNS = pl.DataFrame(schema=cg.RUN_SCHEMA)


def _coaches(season: int, team_id: int, runs: pl.DataFrame | None = None) -> list[tuple[str, int]]:
    """``(coach, games)`` per run of games in play order; a game nobody is named for is ``None``."""
    named = cg.game_coaches(season, SCHEDULE, runs=runs)
    games = cg.team_results(SCHEDULE, season).filter((pl.col("team_id") == team_id) & pl.col("played"))
    out: list[tuple[str, int]] = []
    for coach in games.join(named, on=["game_id", "team_id"], how="left", maintain_order="left")["coach"]:
        if out and out[-1][0] == coach:
            out[-1] = (coach, out[-1][1] + 1)
        else:
            out.append((coach, 1))
    return out


@pytest.mark.parametrize(
    ("season", "team_id", "expected"),
    [
        # fired after six games: both records are listed, and one cut gives them
        (2011, 12, [("Mike Stoops", 6), ("Tim Kish", 6)]),
        # CFBD lists only the coach of the bowl, who stayed; the twelve games before it are nobody's
        (2011, 2649, [(None, 12), ("Matt Campbell", 1)]),
        # and here only the coach who was fired
        (2011, 213, [("Joe Paterno", 9), (None, 4)]),
        # one coach all season
        (2024, 249, [("Eric Morris", 13)]),
        # ESPN lists Wisconsin's conference title game under two ids; both rows are the same coach's
        (2012, 275, [("Bret Bielema", 14), ("Barry Alvarez", 1)]),
    ],
)
def test_the_records_place_each_coach(season, team_id, expected):
    assert _coaches(season, team_id, NO_RUNS) == expected


@pytest.mark.parametrize(
    ("season", "team_id", "expected"),
    [
        (2011, 2649, [("Tim Beckman", 12), ("Matt Campbell", 1)]),
        (2011, 213, [("Joe Paterno", 9), ("Tom Bradley", 4)]),
        # suspended for the first three games, then back
        (2018, 194, [("Ryan Day", 3), ("Urban Meyer", 11)]),
        # three coaches, two games apart from CFBD's records
        (2013, 30, [("Lane Kiffin", 5), ("Ed Orgeron", 8), ("Clay Helton", 1)]),
        # CFBD credits the bowl to the coach who had left for another job
        (2017, 2483, [("Willie Taggart", 12), ("Mario Cristobal", 1)]),
    ],
)
def test_the_checked_runs_name_the_rest(season, team_id, expected):
    assert _coaches(season, team_id) == expected


def _person(record, before=False, after=False) -> dict:
    return {"record": record, "before": before, "after": after}


def test_a_game_goes_to_a_coach_only_when_every_cut_agrees():
    # W L W L with a 1-1 record each: either could be first, so nobody is named
    assert cg.assign_games(list("WLWL"), [_person((1, 1)), _person((1, 1))]) == [None] * 4
    # the coach who was there last season went first
    assert cg.assign_games(list("WLWL"), [_person((1, 1)), _person((1, 1), before=True)]) == [1, 1, 0, 0]


def test_a_season_in_progress_keeps_its_coach():
    # CFBD has counted 3 of 5 games, or none yet
    assert cg.assign_games(list("WWLWL"), [_person((2, 1))], live=True) == [0] * 5
    assert cg.assign_games(list("WWLWL"), [_person(None)]) == [0] * 5
    # changed hands after game 2, and the last two games are not counted yet
    two = [_person((2, 0), before=True), _person((0, 1))]
    assert cg.assign_games(list("WWLWL"), two, live=True) == [0, 0, 1, 1, 1]
    # an interim with no counted game waits for the first one
    named = [_person((3, 2)), _person(None)]
    assert cg.assign_games(list("WWLWL"), named, live=True) == [0] * 5
    assert cg.assign_games(list("WWLWLW"), named) == [0, 0, 0, 0, 0, 1]


def test_the_checked_runs_are_dated_games_of_listed_schools():
    runs = cg.load_coach_runs()
    assert runs.height > 70 and runs.filter(pl.col("last_date") < pl.col("first_date")).height == 0
    schools = load_coach_seasons().select("season", "school").unique()
    assert runs.join(schools, on=["season", "school"], how="anti").height == 0
    # no game of a team is in two runs
    ordered = runs.sort("season", "school", "first_date")
    before = pl.col("last_date").shift(1).over("season", "school")
    assert ordered.filter(pl.col("first_date") <= before).height == 0
