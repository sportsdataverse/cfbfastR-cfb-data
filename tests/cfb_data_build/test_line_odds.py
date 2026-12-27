"""The archive half of the line-odds builder, on real listings (NM-0879). Rows: ``fixtures/line_odds/README.md``."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import betting.build_line_odds as mod
from betting.books import one_row_per_book, one_spelling
from cfb_data_build.matchup_build import tidy_cfbd_lines
from cfb_data_build.matchup_elo import consensus_lines

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def schedule(monkeypatch: pytest.MonkeyPatch) -> pl.DataFrame:
    monkeypatch.setattr(mod, "SCHED", FIX / "line_odds" / "schedule_sample.parquet")
    return mod.load_sched()


@pytest.fixture
def archive() -> pl.DataFrame:
    return pl.read_parquet(FIX / "line_odds" / "archive_sample.parquet")


def _games(keyed: pl.DataFrame) -> dict[str, tuple]:
    """The listing's date + its new game_desc -> (game_id, season_type, week)."""
    rows = keyed.select("date_time", "game_desc", "game_id", "season_type", "week").unique()
    return {f"{d[:10]} {g}": rest for d, g, *rest in rows.iter_rows()}


def test_every_listing_gets_its_own_game(schedule: pl.DataFrame, archive: pl.DataFrame) -> None:
    keyed, stats = mod.key_archive(archive, schedule)
    assert _games(keyed) == {
        # the bowl is not the September game, and its sides follow ESPN's
        "2007-09-15 Central Michigan@Purdue": [272582509, "regular", 3],
        "2007-12-26 Purdue@Central Michigan": [273602117, "postseason", 1],
        "2010-12-24 Hawaii@Tulsa": [303580202, "postseason", 1],
        "2013-12-21 Tulane@Louisiana-Lafayette": [333550309, "postseason", 1],
        "2012-08-30 Texas-San Antonio@South Alabama": [322450006, "regular", 1],
        "2012-09-01 Texas-San Antonio@South Alabama": [322450006, "regular", 1],
        "2012-11-24 Stanford@UCLA": [323290026, "regular", 13],
        "2012-11-30 UCLA@Stanford": [323350024, "regular", 14],
        "2016-01-30 North@South": [400859832, None, 1],
        "2017-09-08 Memphis@UCF": [400985406, "regular", 5],
        "2017-09-30 Memphis@UCF": [400985406, "regular", 5],
        "2017-12-02 Memphis@UCF": [400955151, "regular", 14],
        "2017-10-14 Georgia Tech@Miami (FL)": [400981508, "regular", 7],
        "2018-12-29 Arkansas State@Nevada": [401035252, "postseason", 1],
    }
    assert stats == {
        "rows": 96,
        "repeated_rows_dropped": 18,
        "null_game_id_before": 36,
        "null_game_id_after_dedupe": 36,
        "null_game_id_after": 0,
        "games_with_sides_reversed": 2,
    }
    assert keyed.height == 78 and keyed.unique().height == 78


def test_reversed_bowl_has_the_schedules_sides(schedule: pl.DataFrame, archive: pl.DataFrame) -> None:
    keyed, _ = mod.key_archive(archive, schedule)
    bowl = keyed.filter(pl.col("game_id") == 273602117)
    assert bowl["home_team_id"].unique().to_list() == [2117]
    assert bowl["away_team_id"].unique().to_list() == [2509]
    # prices belong to a named team, so turning the sides round moves none of them
    before = archive.filter(pl.col("date_time") == "2007-12-26 19:30:00")
    cols = ["market_type", "abbr", "lines", "odds", "opening_lines", "opening_odds", "book"]
    assert bowl.select(cols).equals(before.select(cols))


def test_the_dates_decide_when_the_archive_has_no_id(schedule: pl.DataFrame, archive: pl.DataFrame) -> None:
    """With every id blanked, the match alone finds the ids the archive had (but for one moved game)."""
    blank = archive.with_columns(game_id=pl.lit(None, dtype=archive.schema["game_id"]))
    games = _games(mod.key_archive(blank, schedule)[0])
    assert games["2012-11-24 Stanford@UCLA"][0] == 323290026
    # ESPN has this game twice, as 323350024 and 400434781
    assert games["2012-11-30 UCLA@Stanford"][0] == 323350024
    assert games["2017-09-30 Memphis@UCF"][0] == 400985406
    assert games["2017-12-02 Memphis@UCF"][0] == 400955151
    assert games["2018-12-29 Arkansas State@Nevada"][0] == 401035252


def test_a_far_away_date_is_not_a_match(schedule: pl.DataFrame, archive: pl.DataFrame) -> None:
    """Without the bowl in the schedule its lines stay unkeyed; they never land on the September game."""
    keyed, _ = mod.key_archive(archive, schedule.filter(pl.col("game_id") != 273602117))
    bowl = keyed.filter(pl.col("date_time") == "2007-12-26 19:30:00")
    assert bowl.height > 0 and bowl["game_id"].null_count() == bowl.height


def _payload(lines: pl.DataFrame) -> list[dict]:
    """The capture as CFBD answers it: one object a game, its books under ``lines``."""
    keys = {"spread": "spread", "spreadOpen": "spread_open", "overUnder": "over_under", "overUnderOpen": "over_under_open"}
    games: dict[int, list[dict]] = {}
    for r in lines.to_dicts():
        games.setdefault(r["game_id"], []).append({"provider": r["provider"], **{k: r[v] for k, v in keys.items()}})
    return [{"id": game, "lines": books} for game, books in games.items()]


def test_draftkings_is_one_book() -> None:
    lines = pl.read_parquet(FIX / "matchup" / "cfbd_lines_2025.parquet")
    both = lines.filter(pl.col("provider").is_in(["DraftKings", "Draft Kings"]))
    assert both.height == 869 and both["game_id"].n_unique() == 813
    out = one_row_per_book(lines, "provider", ["game_id"])
    assert sorted(out["provider"].unique()) == ["Bovada", "DraftKings", "ESPN Bet"]
    assert out.height == lines.height - 56
    # the row already spelled the published way is the one kept: it has the opening line
    kept = out.filter((pl.col("game_id") == 401769070) & (pl.col("provider") == "DraftKings"))
    assert kept.select("spread", "spread_open").rows() == [(-7.5, -10.0)]
    # nothing else moves
    rest = ~pl.col("provider").is_in(["DraftKings", "Draft Kings"])
    assert out.filter(rest).equals(lines.filter(rest))


def test_the_consensus_reads_each_book_once() -> None:
    """CFBD answered both rows for a while, then merged them: 401779840 was released at -2.0 and 42.25.

    Bovada -1.5, ``DraftKings`` -1.5 and ``Draft Kings`` -2.5: the merged answer has the last one's price.
    """
    lines = pl.read_parquet(FIX / "matchup" / "cfbd_lines_2025.parquet")
    out = tidy_cfbd_lines(_payload(lines))
    assert out.height == lines.height - 56 and "Draft Kings" not in out["provider"].to_list()
    got = consensus_lines(out)
    line = pl.col("spread", "over_under")
    assert got.filter(pl.col("game_id") == 401779840).select(line).row(0) == (-2.0, 42.25)
    assert got.filter(pl.col("game_id") == 401769076).select(line).row(0) == (-7.25, 47.25)
    assert got.filter(pl.col("game_id") == 401762521).select(line).row(0) == pytest.approx((-31 / 6, 115 / 3))
    # the opening line is only on the other row
    opened = out.filter((pl.col("game_id") == 401769070) & (pl.col("provider") == "DraftKings"))
    assert opened["spread_open"].to_list() == ["-10.0"]


def test_a_price_only_one_of_the_two_rows_has_is_kept() -> None:
    """The captured pair of 401769070 with a price taken off one row at a time."""
    lines = pl.read_parquet(FIX / "matchup" / "cfbd_lines_2025.parquet").filter(pl.col("game_id") == 401769070)
    pair = _payload(lines)
    rows = {b["provider"]: b for b in pair[0]["lines"]}
    kept, other = rows["DraftKings"], rows["Draft Kings"]

    def book() -> dict:
        return tidy_cfbd_lines(pair).filter(pl.col("provider") == "DraftKings").to_dicts()[0]

    other["spreadOpen"], kept["spreadOpen"] = kept["spreadOpen"], None
    assert book()["spread_open"] == "-10.0"
    kept["spreadOpen"] = "TBD"
    assert book()["spread_open"] == "-10.0"
    total, other["overUnder"] = kept["overUnder"], None
    assert total is not None and book()["over_under"] == str(total)
    other["overUnder"] = "TBD"
    assert book()["over_under"] == str(total)


def test_other_books_keep_their_names() -> None:
    names = pl.DataFrame({"b": ["Caesars (Pennsylvania)", "Draft Kings", "ESPN BET", None, "numberfire"]})
    out = names.select(one_spelling("b"))["b"].to_list()
    assert out == ["Caesars (Pennsylvania)", "DraftKings", "ESPN Bet", None, "numberfire"]
