"""Offline unit tests for the unified ``cfb_schedules`` build.

``tidy_cfbd`` and ``unify`` are pure, so the whole contract is testable without
a CFBD key or a network hop.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cfb_data_build import schedules_unified
from cfb_data_build.schedules_unified import (
    EXCLUDED_CFBD,
    SCHEMA,
    attach_ranks,
    build_schedules,
    tidy_cfbd,
    unify,
    without_repeated_games,
)


def _cfbd(**over):
    game = {
        "id": 1,
        "season": 2023,
        "week": 1,
        "seasonType": "regular",
        "startDate": "2023-08-26T18:30:00.000Z",
        "startTimeTBD": False,
        "completed": True,
        "neutralSite": False,
        "conferenceGame": True,
        "attendance": 100,
        "venueId": 7,
        "venue": "Stadium",
        "homeId": 10,
        "homeTeam": "Home",
        "homeClassification": "fbs",
        "homeConference": "SEC",
        "homePoints": 21,
        "awayId": 20,
        "awayTeam": "Away",
        "awayClassification": "fbs",
        "awayConference": "SEC",
        "awayPoints": 14,
        "homePregameElo": 1700,
        "excitementIndex": 5.0,
        "playoff": None,
    }
    game.update(over)
    return game


def _espn(**over):
    row = {
        "game_id": 1,
        "season": 2023,
        "week": 1,
        "season_type": 2,
        "game_date": "2023-08-26T18:30Z",
        "neutral_site": False,
        "conference_competition": False,
        "home_id": 10,
        "away_id": 20,
        "home_team": "Home",
        "away_team": "Away",
        "home_abbreviation": "HME",
        "away_abbreviation": "AWY",
        "home_score": 21,
        "away_score": 14,
        "home_winner": True,
        "away_winner": False,
        "venue": "Stadium",
        "attendance": 100,
        "status": "STATUS_FINAL",
    }
    row.update(over)
    return row


def test_schema_is_stable_and_excludes_the_modeling_columns():
    df = unify(tidy_cfbd([_cfbd()]), pl.from_dicts([_espn()]), 2023)
    assert list(df.columns) == list(SCHEMA)
    assert not set(df.columns) & set(EXCLUDED_CFBD)
    assert df.schema["game_id"] == pl.Int64


def test_null_division_reads_false_not_null():
    """The gotcha: division is null for teams outside ESPN's group-80/81
    universe. ``pl.col(x) == 'fbs'`` yields NULL there; the derived flags must
    yield FALSE."""
    games = [
        _cfbd(id=1),
        _cfbd(id=2, awayId=21, awayClassification=None),
        _cfbd(id=3, awayId=22, homeClassification=None, awayClassification=None),
        _cfbd(id=4, awayId=23, homeClassification="fcs", awayClassification="fcs"),
    ]
    df = unify(tidy_cfbd(games), pl.DataFrame(), 2023).sort("game_id")
    assert df["fbs_game"].null_count() == 0
    assert df["fbs_participant"].null_count() == 0
    assert df["fbs_game"].to_list() == [True, False, False, False]
    assert df["fbs_participant"].to_list() == [True, True, False, False]


def test_cfbd_is_canonical_and_espn_only_fallbacks_fill_the_gaps():
    cfbd = tidy_cfbd(
        [_cfbd(homePoints=None, awayPoints=None, completed=None, attendance=None)]
    )
    df = unify(cfbd, pl.from_dicts([_espn()]), 2023)
    row = df.to_dicts()[0]
    assert row["home_points"] == 21 and row["away_points"] == 14  # ESPN fallback
    assert row["completed"] is True  # from STATUS_FINAL
    assert row["attendance"] == 100
    assert row["start_date"] == "2023-08-26T18:30:00.000Z"  # CFBD wins over game_date
    assert row["conference_game"] is True  # CFBD wins over conference_competition
    assert row["conference_competition"] is False  # kept: the two genuinely differ
    assert row["home_abbreviation"] == "HME"
    assert row["season_type"] == "regular" and row["season_type_id"] == 2


def test_espn_only_rows_are_unioned_in_with_their_status():
    """A COVID cancellation CFBD drops is still a schedule fact."""
    espn = pl.from_dicts(
        [
            _espn(),
            _espn(
                game_id=99,
                status="STATUS_CANCELED",
                home_score=0,
                away_score=0,
                home_winner=False,
                away_winner=False,
            ),
        ]
    )
    df = unify(tidy_cfbd([_cfbd()]), espn, 2023).sort("game_id")
    assert df.height == 2
    extra = df.filter(pl.col("game_id") == 99).to_dicts()[0]
    assert extra["status"] == "STATUS_CANCELED"
    assert extra["completed"] is False
    # nobody played it: ESPN's 0-0 is no score (ACC-2026-0338)
    result = ("home_points", "away_points", "home_winner", "away_winner")
    assert [extra[c] for c in result] == [None] * 4
    # `source` does not ship: `status` is what identifies an unplayed game.
    assert extra["season_type"] == "regular" and extra["season_type_id"] == 2
    assert extra["season"] == 2023


def test_a_scoreless_game_in_progress_and_an_abandoned_score_stay():
    """Iowa State 7-0 (2018) was called off in the first quarter: 7-0 is what happened."""
    rows = [
        _espn(game_id=g, status=s, home_score=h, away_score=0, home_winner=False, away_winner=False)
        for g, s, h in ((98, "STATUS_IN_PROGRESS", 0), (99, "STATUS_CANCELED", 7))
    ]
    df = unify(tidy_cfbd([_cfbd()]), pl.from_dicts(rows), 2023).sort("game_id")
    points = df.filter(pl.col("game_id").is_in([98, 99])).select("home_points", "away_points")
    assert points.rows() == [(0, 0), (7, 0)]


def test_winner_is_derived_when_espn_did_not_state_it():
    df = unify(tidy_cfbd([_cfbd()]), pl.DataFrame(), 2023)
    row = df.to_dicts()[0]
    assert row["home_winner"] is True and row["away_winner"] is False


def test_empty_sources_still_ship_the_documented_schema():
    df = unify(tidy_cfbd([]), pl.DataFrame(), 2023)
    assert df.height == 0
    assert list(df.columns) == list(SCHEMA)


# --- rank at kickoff (IF-0) ---------------------------------------------------


def _master(rows, game_id_dtype=pl.Int32):
    """The raw schedule master's rank slice: Int32 ``game_id``, 99 = unranked."""
    return pl.DataFrame(
        rows,
        schema={
            "game_id": game_id_dtype,
            "home_current_rank": pl.Int64,
            "away_current_rank": pl.Int64,
        },
        orient="row",
    )


def _three_games():
    return unify(
        tidy_cfbd([_cfbd(id=i, awayId=20 + i) for i in (1, 2, 3)]), pl.DataFrame(), 2023
    )


def _ranks(df):
    return {r["game_id"]: (r["home_rank"], r["away_rank"]) for r in df.to_dicts()}


def test_rank_at_kickoff_joins_the_master_and_99_reads_unranked():
    # master rows deliberately out of order: the output keeps the unified order
    out = attach_ranks(_three_games(), _master([(2, 99, 12), (1, 3, 1)]))
    assert out["game_id"].to_list() == [1, 2, 3]
    assert list(out.columns) == list(SCHEMA)
    assert out.schema["home_rank"] == pl.Int64
    assert out.schema["away_rank"] == pl.Int64
    # game 3 is absent from the master (2003, FCS-only): null, never a guess
    assert _ranks(out) == {1: (3, 1), 2: (None, 12), 3: (None, None)}


def test_rank_outside_1_to_25_is_null():
    out = attach_ranks(_three_games(), _master([(1, 0, 26), (2, -1, 25), (3, 1, 99)]))
    assert _ranks(out) == {1: (None, None), 2: (None, 25), 3: (1, None)}
    shipped = pl.concat([out["home_rank"], out["away_rank"]]).drop_nulls()
    assert shipped.is_between(1, 25).all()


def test_string_master_game_id_raises_before_the_join():
    """A Utf8 id would join nothing (or cast silently); fail loudly instead."""
    with pytest.raises(AssertionError, match="game_id"):
        attach_ranks(_three_games(), _master([("1", 3, 1)], game_id_dtype=pl.Utf8))


def test_duplicate_master_game_id_raises_instead_of_fanning_out():
    """One row per game: a master listing a game twice must not duplicate it."""
    with pytest.raises(pl.exceptions.ComputeError, match="m:1"):
        attach_ranks(_three_games(), _master([(1, 3, 1), (1, 4, 2)]))


def _offline(monkeypatch):
    monkeypatch.setattr(
        schedules_unified,
        "fetch_cfbd_games",
        lambda season, **_: [_cfbd(id=i, awayId=20 + i) for i in (1, 2, 3)],
    )
    monkeypatch.setattr(
        schedules_unified, "load_espn", lambda season, **_: pl.DataFrame()
    )


def test_build_joins_an_int32_master_found_via_cfb_raw_root(tmp_path, monkeypatch):
    _offline(monkeypatch)
    (tmp_path / "cfb").mkdir()
    _master([(1, 3, 1), (2, 99, 12)]).with_columns(
        season=pl.lit(2023, pl.Int32)  # the real master carries ~80 more columns
    ).write_parquet(tmp_path / "cfb" / "cfb_schedule_master.parquet")
    monkeypatch.setenv("CFB_RAW_ROOT", str(tmp_path))
    out = build_schedules(2023)
    assert list(out.columns) == list(SCHEMA)
    assert _ranks(out) == {1: (3, 1), 2: (None, 12), 3: (None, None)}


def _no_master(tmp_path, monkeypatch):
    """No raw store (CI fetch failed, no sibling checkout): CFB_RAW_ROOT points
    at an empty dir. Unsetting it would fall back to the sibling checkout, which
    exists on the droplet. Returns an empty build base (no prior build)."""
    _offline(monkeypatch)
    monkeypatch.setenv("CFB_RAW_ROOT", str(tmp_path / "raw"))
    return tmp_path / "base"


def _prior_build(base, frame):
    """The season's last build, where the builder writes it (the tracked parquet)."""
    path = base / "cfb_schedules" / "parquet" / "cfb_schedules_2023.parquet"
    path.parent.mkdir(parents=True)
    frame.write_parquet(path)


def _assert_all_null_ranks(out):
    assert list(out.columns) == list(SCHEMA)
    assert out.schema["home_rank"] == pl.Int64
    assert out.schema["away_rank"] == pl.Int64
    assert out.height == 3
    assert out["home_rank"].null_count() == 3
    assert out["away_rank"].null_count() == 3


def test_missing_master_and_no_prior_build_ships_all_null_int64_ranks_and_warns_once(
    tmp_path, monkeypatch
):
    base = _no_master(tmp_path, monkeypatch)
    with pytest.warns(UserWarning, match="schedule master") as caught:
        out = build_schedules(2023, base=base)
    assert len(caught) == 1
    _assert_all_null_ranks(out)


def test_missing_master_carries_ranks_forward_from_the_last_build(
    tmp_path, monkeypatch
):
    """A failed master fetch must not overwrite good ranks with nulls: a
    reprocess or backfill of a past season may never be rebuilt again."""
    base = _no_master(tmp_path, monkeypatch)
    last = attach_ranks(_three_games(), _master([(1, 3, 1), (2, 99, 12)]))
    _prior_build(base, last.filter(pl.col("game_id") != 3))  # game 3 is new since
    with pytest.warns(UserWarning, match="carried forward") as caught:
        out = build_schedules(2023, base=base)
    assert len(caught) == 1
    assert list(out.columns) == list(SCHEMA)
    assert out.schema["home_rank"] == pl.Int64
    assert out["game_id"].to_list() == [1, 2, 3]
    assert _ranks(out) == {1: (3, 1), 2: (None, 12), 3: (None, None)}


def test_missing_master_and_a_prior_build_without_ranks_ships_all_null(
    tmp_path, monkeypatch
):
    """A prior build from before the rank columns existed carries nothing."""
    base = _no_master(tmp_path, monkeypatch)
    _prior_build(base, _three_games().drop("home_rank", "away_rank"))
    with pytest.warns(UserWarning, match="schedule master") as caught:
        out = build_schedules(2023, base=base)
    assert len(caught) == 1
    _assert_all_null_ranks(out)


# --------------------------------------------------------------- one row per game

FIXTURES = Path(__file__).parents[1] / "fixtures"
#: dropped id -> kept id, on rows of the released files (see the fixture's README)
REPEATS = {
    63826: 242552754,
    63837: 243252065,
    400361387: 282430099,
    400433825: 323352309,
    400434781: 323350024,
    400520954: 333550309,
    401552884: 401612659,
    401806686: 401833370,
    401873412: 401908984,
}


@pytest.fixture(scope="module")
def released() -> pl.DataFrame:
    return pl.read_parquet(FIXTURES / "repeated_games" / "schedules_released.parquet")


def test_a_game_listed_under_two_ids_ships_once(released):
    ids = set(released["game_id"])
    assert set(REPEATS) | set(REPEATS.values()) < ids
    once = without_repeated_games(released)
    assert set(once["game_id"]) == ids - set(REPEATS)
    assert once.schema == released.schema
    assert without_repeated_games(once).equals(once)
    # the order the rows come in does not decide which id stays
    backwards = without_repeated_games(released.reverse())
    assert backwards.sort("game_id").equals(once.sort("game_id"))


def test_a_rhode_island_home_game_does_not_ship_as_rhodes_college():
    released = pl.read_parquet(
        FIXTURES / "repeated_games" / "rhode_island_released.parquet"
    )
    once = without_repeated_games(released)
    # every row that stays is as it was, and Rhodes keeps its own home game
    stays = pl.col("home_team").eq("Rhode Island") | pl.col("season").eq(2026)
    assert once.equals(released.filter(stays))
    assert once["home_team"].to_list() == ["Rhode Island"] * 5 + ["Rhodes"]


def test_a_kept_row_changes_only_to_gain_a_venue(released):
    once = without_repeated_games(released)
    before = released.filter(pl.col("game_id").is_in(once["game_id"].to_list()))
    moved = {
        old["game_id"]: {c: new[c] for c in new if new[c] != old[c]}
        for old, new in zip(before.to_dicts(), once.to_dicts(), strict=True)
        if old != new
    }
    assert moved == {323352309: {"venue": "Ford Field"}}


def test_a_row_goes_only_for_a_row_that_stays(released):
    """Three listings 30 hours apart: the middle one repeats the best, the last repeats only the middle."""
    row = released.filter(pl.col("game_id") == 401873412)
    days = {3: "2026-11-14T00:00", 2: "2026-11-15T06:00", 1: "2026-11-16T12:00"}
    chain = pl.concat(
        row.with_columns(
            game_id=pl.lit(401873410 + n, dtype=pl.Int64), start_date=pl.lit(f"{at}:00.000Z")
        )
        for n, at in days.items()
    )
    assert without_repeated_games(chain)["game_id"].to_list() == [401873413, 401873411]


@pytest.mark.parametrize("side", ["home_id", "away_id"])
def test_a_row_without_a_team_is_no_repeat(released, side):
    pair = released.filter(pl.col("game_id").is_in([401873412, 401908984]))
    pair = pair.with_columns(pl.lit(None, dtype=pl.Int64).alias(side))
    assert without_repeated_games(pair).height == 2


def test_undecided_playoff_games_are_not_one_game():
    """ESPN's bracket rows before the field is set: -1 against -2, all on two days, no score."""
    path = Path(__file__).parent / "fixtures" / "gamelog_2026_fcs_playoff_tbd"
    master = pl.read_parquet(path / "cfb_schedule_master.parquet")
    rows = master.filter(pl.col("home_id") == "-1").select(
        pl.col("game_id", "home_id", "away_id").cast(pl.Int64), game_date="start_date"
    )
    assert rows.height == 8
    df = unify(tidy_cfbd([]), rows, 2026)
    assert set(df["game_id"]) == set(rows["game_id"])


def test_unify_ships_one_row_per_game(released):
    """The 2012 pair as the feeds hand it over: CFBD has one id, ESPN's artifact both."""
    pair = released.filter(pl.col("game_id").is_in([400433825, 323352309])).to_dicts()
    kept = next(r for r in pair if r["game_id"] == 323352309)
    cfbd = _cfbd(
        id=323352309,
        season=2012,
        startDate=kept["start_date"],
        venueId=None,
        venue=None,
        homeId=kept["home_id"],
        awayId=kept["away_id"],
        homePoints=kept["home_points"],
        awayPoints=kept["away_points"],
    )
    espn = [
        _espn(
            game_id=r["game_id"],
            game_date=r["start_date"],
            home_id=r["home_id"],
            away_id=r["away_id"],
            home_score=r["home_points"],
            away_score=r["away_points"],
            venue=r["venue"],
        )
        for r in pair
    ]
    df = unify(tidy_cfbd([cfbd]), pl.from_dicts(espn, infer_schema_length=None), 2012)
    assert df.select("game_id", "venue").rows() == [(323352309, "Ford Field")]
