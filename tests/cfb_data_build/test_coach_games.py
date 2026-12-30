"""Which games each head coach has, on real schedules and CFBD's own records.

``coach_games_schedule.parquet`` holds the games of sixteen team-seasons from the ESPN schedule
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
        # CFBD has Dan Mullen at 5-6 and Greg Knox at 1-0 of a 6-7 season: the nearest cut
        (2021, 57, [("Dan Mullen", 11), ("Greg Knox", 2)]),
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
        # two assistants shared the second game of a suspension, and CFBD gives all 15 to Harbaugh
        (2023, 130, [("Jesse Minter", 1), (None, 1), ("Sherrone Moore", 1), ("Jim Harbaugh", 12)]),
        (2025, 130, [("Sherrone Moore", 2), ("Biff Poggi", 2), ("Sherrone Moore", 8), ("Biff Poggi", 1)]),
        # fired after eight games, then two interims at once
        (2026, 2534, [("Phil Longo", 8), (None, 4)]),
    ],
)
def test_the_checked_runs_name_the_rest(season, team_id, expected):
    assert _coaches(season, team_id) == expected


def _roster(season: int, *rows: tuple[str, str, int, int]) -> pl.DataFrame:
    """``(school, coach, wins, losses)`` rows as CFBD had them, so a later refresh moves nothing here."""
    return pl.DataFrame(
        [
            {"season": season, "coach": coach, "school": school, "games": w + l, "wins": w, "losses": l}
            for school, coach, w, l in rows
        ]
    )


def test_a_bowl_cfbd_has_not_counted_goes_to_the_interim():
    # UTSA on 2026-12-30: 13 of 14 games counted, all of them the coach's who left
    roster = _roster(2026, ("UTSA", "Jeff Traylor", 11, 2), ("UTSA", "Jess Loepp", 0, 0))
    named = cg.game_coaches(2026, SCHEDULE, roster, NO_RUNS)
    order = cg.team_results(SCHEDULE, 2026).filter(pl.col("team_id") == 2636)
    who = order.join(named, on=["game_id", "team_id"], maintain_order="left")["coach"].to_list()
    assert who == ["Jeff Traylor"] * 13 + ["Jess Loepp"]


def test_the_newest_season_is_read_as_still_being_played():
    # the same records in the newest season and in one that has another after it
    now = _roster(2026, ("UTSA", "Jess Loepp", 9, 2))
    assert cg.game_coaches(2026, SCHEDULE, now, NO_RUNS).height == 14
    later = pl.concat([now, _roster(2027, ("Rice", "Someone Else", 0, 0))])
    assert cg.game_coaches(2026, SCHEDULE, later, NO_RUNS).height < 14


def _until(tmp_path, last: str) -> Path:
    """The schedule as it stood after ``last``: every later game is listed and not finished."""
    path = tmp_path / "schedule.parquet"
    done = pl.col("status_type_completed") & (pl.col("date").str.slice(0, 10) <= last)
    pl.read_parquet(SCHEDULE).with_columns(
        status_type_completed=done,
        status_type_name=pl.when(done).then("status_type_name").otherwise(pl.lit("STATUS_SCHEDULED")),
    ).write_parquet(path)
    return path


def test_games_not_finished_keep_the_coach_who_has_the_team(tmp_path):
    sole = _roster(2026, ("UTSA", "Jeff Traylor", 0, 0))
    pair = _roster(2026, ("UTSA", "Jeff Traylor", 0, 0), ("UTSA", "Jess Loepp", 0, 0))
    before = _until(tmp_path, "2026-08-01")
    named = cg.game_coaches(2026, before, sole, NO_RUNS)
    assert named.height == 14 and named["coach"].unique().to_list() == ["Jeff Traylor"]
    # two coaches and no result yet: nobody is guessed
    assert cg.game_coaches(2026, before, pair, NO_RUNS).height == 0
    # the bowl is under way: it is the interim's, listed with no game yet
    during = _until(tmp_path, "2026-12-06")
    order = cg.team_results(during, 2026).filter(pl.col("team_id") == 2636)
    assert order["played"].to_list() == [True] * 13 + [False]
    left = _roster(2026, ("UTSA", "Jeff Traylor", 11, 2), ("UTSA", "Jess Loepp", 0, 0))
    # and so it is once he has a game: he coached the last finished one
    began = _roster(2026, ("UTSA", "Jeff Traylor", 10, 2), ("UTSA", "Jess Loepp", 1, 0))
    for roster, first in ((left, 13), (began, 12)):
        held = pl.concat([_roster(2025, ("UTSA", "Jeff Traylor", 7, 6)), roster])
        named = cg.game_coaches(2026, during, held, NO_RUNS)
        who = order.join(named, on=["game_id", "team_id"], how="left", maintain_order="left")["coach"]
        assert who.to_list() == ["Jeff Traylor"] * first + ["Jess Loepp"] * (14 - first)


def test_a_new_coach_who_stays_keeps_a_season_one_game_past_the_record():
    # Iowa State 2009: 7-6 on the field, 7-5 at CFBD, and Paul Rhoads came back in 2010
    assert _coaches(2009, 66, NO_RUNS) == [("Paul Rhoads", 13)]


def test_a_canceled_game_is_not_a_game():
    """Liberty at App State, 2024. It would make the season look unfinished."""
    listed = pl.read_parquet(SCHEDULE).filter(
        (pl.col("season") == 2024) & (pl.col("home_id") == "2026") & (pl.col("away_id") == "2335")
    )
    assert listed["status_type_name"].to_list() == ["STATUS_CANCELED"]
    games = cg.team_results(SCHEDULE, 2024).filter(pl.col("team_id") == 2026)
    assert games.height == 11 and games["played"].all()


def test_a_school_is_matched_by_the_name_of_its_season(capsys):
    # 2026 is "Appalachian State" in the 2020 schedule and "App State" in 2024's
    both = _roster(
        2024, ("Appalachian State", "Older Name", 5, 6), ("App State", "Season Name", 5, 6), ("Unseen", "X", 1, 0)
    )
    named = cg.game_coaches(2024, SCHEDULE, both, NO_RUNS)
    assert named.schema == cg.GAME_COACH_SCHEMA
    assert named["team_id"].unique().to_list() == [2026] and named["coach"].unique().to_list() == ["Season Name"]
    assert "no team in the schedule for ['Unseen']" in capsys.readouterr().out
    assert cg.game_coaches(1999, SCHEDULE, both, NO_RUNS).height == 0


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
    # nobody is named for a game two assistants shared
    assert runs.filter(pl.col("coach").is_null()).select("season", "school").rows() == [
        (2023, "Michigan"),
        (2026, "Sam Houston"),
    ]
    schools = load_coach_seasons().select("season", "school").unique()
    assert runs.join(schools, on=["season", "school"], how="anti").height == 0
    # no game of a team is in two runs
    ordered = runs.sort("season", "school", "first_date")
    before = pl.col("last_date").shift(1).over("season", "school")
    assert ordered.filter(pl.col("first_date") <= before).height == 0
