"""A transfer counts in ``cfb_team_portal`` at the stars he had for that move (NM-1060)."""

from __future__ import annotations

import polars as pl
import pytest
from cfb_data_build import matchup_portal_ratings as republish
from cfb_data_build import transfer_ratings as T
from cfb_data_build.recruiting import build_team_portal

TEAMS = [
    {"school": s, "id": i}
    for s, i in (("Michigan", 130), ("Georgia", 61), ("Ohio", 195))
]
POINTS = {5: 100.0, 4: 70.0, 3: 45.0, 2: 25.0, 1: 10.0, 0: 20.0}


def _rosters(*rows: tuple) -> pl.DataFrame:
    """Rows as the roster release has them: athlete, first name, last name, team."""
    return pl.DataFrame(
        rows, schema=["athlete_id", "first_name", "last_name", "team_id"], orient="row"
    )


def _moves(*rows: tuple) -> pl.DataFrame:
    """Both sides of each move, as ``cfb_transfer_moves`` gives them: athlete, old team, new team, points."""
    sides = [
        (2024, str(team), str(pid), way, str(old), points)
        for pid, old, new, points in rows
        for way, team in (("in", new), ("out", old))
    ]
    columns = ["season", "team_id", "player_id", "direction", "prior_team_id"]
    return pl.DataFrame(sides, schema=[*columns, "talent_points"], orient="row").unique(
        maintain_order=True
    )


def _entry(name: str, origin: str, destination: str | None, stars: int | None) -> dict:
    first, last = name.split(" ", 1)
    school = {"origin": origin, "destination": destination}
    return {"firstName": first, "lastName": last, "stars": stars} | school


ROSTERS = _rosters(
    (1, "D.J.", "Mover Jr.", 130),
    (2, "Ned", "Norating", 130),
    (3, "Will", "Smith", 130),
    (4, "Will", "Smith", 130),
    (5, "Omar", "Otherway", 130),
    (6, "Una", "Unlisted", 130),
    (7, "Tia", "Twice", 130),
    (8, "Stan", "Stayer", 61),
)
MOVES = _moves(
    (1, 61, 130, 45.0),
    (2, 61, 130, 70.0),
    (3, 61, 130, 45.0),
    (4, 61, 130, 25.0),
    (5, 195, 130, 45.0),
    (6, 61, 130, 25.0),
    (7, 61, 130, 45.0),
)
ENTRIES = T.portal_entries(
    [
        _entry("DJ Mover", "Georgia", "Michigan", 5),
        _entry("DJ Mover", "Georgia", None, 5),  # in the portal twice, rated alike
        _entry("Ned Norating", "Georgia", "Michigan", None),
        _entry("Will Smith", "Georgia", "Michigan", 4),  # which of the two?
        _entry("Omar Otherway", "Nowhere State", "Michigan", 2),  # by the new school
        _entry("Una Unlisted", "Ohio", "Georgia", 5),  # another player
        _entry("Tia Twice", "Georgia", "Michigan", 4),  # two ratings: nobody knows
        _entry("Tia Twice", "Georgia", "Ohio", 3),
    ],
    TEAMS,
)


def test_a_mover_takes_the_stars_of_that_move():
    rated = T.rated_movers(MOVES, ROSTERS, ENTRIES)
    assert rated.height == 3
    out = T.with_transfer_ratings(MOVES, rated, POINTS)
    per_side = {
        way: dict(
            out.filter(pl.col("direction") == way)
            .select("player_id", "talent_points")
            .rows()
        )
        for way in ("in", "out")
    }
    expected = {"1": 100.0, "2": 70.0, "3": 45.0, "4": 25.0, "5": 25.0, "6": 25.0}
    # the new school has one rating for Tia, and it is the one of this move
    assert per_side["in"] == per_side["out"] == expected | {"7": 70.0}
    assert out.drop("talent_points").equals(MOVES.drop("talent_points"))
    assert out.schema == MOVES.schema


def test_a_player_on_two_new_rosters_keeps_one_row_per_side():
    both = _moves((1, 61, 130, 45.0), (1, 61, 195, 45.0))
    rated = T.rated_movers(both, ROSTERS, ENTRIES)
    out = T.with_transfer_ratings(both, rated, POINTS)
    assert out.height == both.height == 3
    assert out["talent_points"].to_list() == [100.0] * 3


def test_seasons_without_a_portal_list_are_not_asked_for(monkeypatch):
    monkeypatch.setattr(T, "_cfbd", lambda path: pytest.fail(path))
    assert T.transfer_ratings(MOVES, ROSTERS, 2020).equals(MOVES)


def test_a_season_with_almost_nobody_stops(monkeypatch):
    monkeypatch.setattr(T, "_cfbd", lambda path: [])
    with pytest.raises(ValueError, match="0 portal entries for 2024"):
        T.transfer_ratings(MOVES, ROSTERS, 2024)


def test_the_builder_uses_them(tmp_path, monkeypatch):
    """Through ``build_recruiting``: the table moves, the counts don't."""
    import sportsdataverse.cfb as sdv
    from cfb_data_build import checks, recruiting

    rosters = ROSTERS.with_columns(division=pl.lit("fbs"))
    monkeypatch.setattr(sdv, "load_cfb_rosters", lambda season: rosters)
    monkeypatch.setattr(sdv, "cfb_transfer_moves", lambda season: MOVES)
    monkeypatch.setattr(T, "fetch_portal", lambda season: ENTRIES)
    monkeypatch.setattr(checks, "assert_portal_is_real", lambda *a, **k: None)
    base = tmp_path / "cfb"
    args = {"raw_root": tmp_path, "base": str(base)}
    assert recruiting.build_recruiting("team_portal", 2024, 2024, **args) == []
    new = pl.read_parquet(republish.path(base, republish.PORTAL, 2024))
    old = build_team_portal(MOVES, rosters, 2024)
    assert republish.problems(old, new) == []
    michigan = pl.col("team_id") == 130
    assert old.filter(michigan)["transfer_talent_in"].to_list() == [300.0]
    assert new.filter(michigan)["transfer_talent_in"].to_list() == [360.0]


def test_the_republish_stops_on_anything_but_talent():
    old = build_team_portal(MOVES, ROSTERS, 2024)
    talent = old.with_columns(pl.col("net_transfer_talent") + 5)
    assert republish.problems(old, talent) == []
    count = old.with_columns(pl.col("roster_n") + 1)
    assert republish.problems(old, count) == ["a team or a count changed"]
    text = old.with_columns(pl.col("team_id").cast(pl.Utf8))
    assert republish.problems(old, text) == ["the columns or types changed"]
    assert republish.moves(old, talent)["changed"] == old.height == 2
