"""The rating from signing, for recruits whom 247 has re-rated since (NM-1060)."""

from __future__ import annotations

import json

import polars as pl
import pytest
from cfb_data_build import checks, recruiting
from cfb_data_build import matchup_recruit_ratings as republish
from cfb_data_build import recruit_signing as signing

TEAMS = [{"school": "Michigan", "id": 130}, {"school": "Georgia", "id": 61}]


def _recruits(*rows: tuple, season: int = 2022) -> pl.DataFrame:
    """Rows as ``build_recruits`` gives them: id, name, team, stars, grade."""
    return pl.DataFrame(
        [
            {
                "season": season,
                "team_id": None if team is None else str(team),
                "recruit_id": rid,
                "player_name": name,
                "stars": stars,
                "grade": grade,
            }
            for rid, name, team, stars, grade in rows
        ],
        schema={
            "season": pl.Int64,
            "team_id": pl.Utf8,
            "recruit_id": pl.Utf8,
            "player_name": pl.Utf8,
            "stars": pl.Int64,
            "grade": pl.Float64,
        },
    )


def _cfbd(*rows: tuple, season: int = 2022, kind: str = "HighSchool") -> pl.DataFrame:
    keys = ("name", "committedTo", "stars", "rating")
    rows = [dict(zip(keys, r)) | {"recruitType": kind} for r in rows]
    return signing.cfbd_class(rows, TEAMS, season)


OURS = _recruits(
    ("1", "D.J. O'Neal Jr.", 130, 3, 87.0),  # moved, and CFBD has him
    ("2", "Sam Stay", 130, 3, 86.0),  # stayed: his page is right, whatever CFBD says
    ("3", "Ben Blank", 61, None, None),  # blank
    ("4", "Max Moved", 61, 4, 91.0),  # moved, and CFBD doesn't have him
    ("5", "Will Smith", 61, None, None),  # one name, two players
    ("6", "Will Smith", 61, 3, 84.0),
    ("7", "No Body", 61, None, None),
)
CFBD = _cfbd(
    ("DJ ONeal", "Michigan", 5, 0.9921),
    ("Sam Stay", "Michigan", 4, 0.9),
    ("Ben Blank", "Georgia", 4, 0.9056),
    ("Ben Blank", "Georgia", 4, 0.9056),  # listed twice, once per kind of school
    ("Max Moved", "Michigan", 2, 0.79),  # another school, so maybe another player
    ("Will Smith", "Georgia", 4, 0.91),
    ("No Body", "Georgia", 0, None),
)


def test_only_movers_and_blanks_take_the_rating_from_signing():
    out = signing.with_signing_ratings(OURS, CFBD, ["1", "4"])
    assert out.select("stars", "grade", "rating_source").rows() == [
        (5, pytest.approx(99.21), "cfbd"),
        (3, 86.0, "247"),
        (4, pytest.approx(90.56), "cfbd"),
        (4, 91.0, "247_moved"),
        (None, None, None),
        (3, 84.0, "247"),
        (None, None, None),
    ]
    kept = ["season", "team_id", "recruit_id", "player_name"]
    assert out.select(kept).equals(OURS.select(kept))
    assert out.drop("rating_source").schema == OURS.schema


def test_two_ratings_for_one_name_are_two_players():
    twice = _cfbd(("Ben Blank", "Georgia", 4, 0.9), ("Ben Blank", "Georgia", 3, 0.85))
    out = signing.with_signing_ratings(OURS, twice, [])
    assert out["stars"].to_list() == OURS["stars"].to_list()


def _page(root, season: int, players: list[dict]) -> None:
    folder = root / "cfb/recruits/json" / str(season)
    folder.mkdir(parents=True)
    page = {"payload": {"players": players}}
    (folder / "page_0001.json").write_text(json.dumps(page), encoding="utf-8")


def test_who_moved(tmp_path):
    def player(key, signed, current):
        return {
            "key": key,
            "signedInstitution": signed and {"institutionKey": signed},
            "currentInstitution": current and {"institutionKey": current},
        }

    rows = [player(1, 9, 8), player(2, 9, 9), player(3, None, 8), player(4, 9, None)]
    _page(tmp_path, 2022, rows)
    assert signing.moved(tmp_path, 2022) == ["1"]


def _listed(*frames: pl.DataFrame) -> pl.DataFrame:
    return pl.concat(f.select("season", "recruit_id") for f in frames)


#: 247 has one page for a player in two classes: one rating, and the school of the second signing.
FIRST = _recruits(
    ("8", "Jay Juco", 130, 3, 88.0),
    ("9", "Pat Prep", 61, 3, 85.0),
    ("10", "Al Absent", 61, 3, 84.0),
    ("2", "Sam Stay", 130, 3, 86.0),
    ("3", "Ben Blank", 61, None, None),
    season=2015,
)
SECOND = _recruits(
    ("8", "Jay Juco", 130, 3, 88.0),
    ("9", "Pat Prep", 61, 3, 85.0),
    ("10", "Al Absent", 61, 3, 84.0),
    season=2017,
)


def test_a_player_in_two_classes_has_the_rating_of_each(tmp_path, monkeypatch):
    """High school at another school first, then junior college: one page, two ratings."""
    asked = {
        2015: _cfbd(
            ("Jay Juco", "Georgia", 2, 0.78),
            ("Pat Prep", None, 4, 0.9),
            ("Sam Stay", "Michigan", 5, 0.99),  # in one class: his page is right
            ("Ben Blank", "Georgia", 4, 0.9),  # blanks are filled from 2018 on
            season=2015,
        ),
        2017: pl.concat(
            [
                _cfbd(("Jay Juco", "Michigan", 4, 0.91), season=2017, kind="JUCO"),
                _cfbd(("Jay Juco", "Michigan", 2, 0.78), season=2017),
                _cfbd(("Pat Prep", "Georgia", 3, 0.86), season=2017, kind="PrepSchool"),
            ]
        ),
    }
    monkeypatch.setattr(signing, "fetch_class", asked.__getitem__)
    both = pl.concat([FIRST, SECOND])
    out = signing.signing_ratings(both, tmp_path, _listed(both))
    assert out.select("stars", "rating_source", "later_class").rows() == [
        (2, "cfbd", 2017),
        (4, "cfbd", 2017),
        (3, "247_shared", 2017),
        (3, "247", None),
        (None, None, None),
        (4, "cfbd", None),
        (3, "cfbd", None),
        (3, "247_shared", None),
    ]
    for old in (FIRST, SECOND):
        new = out.filter(pl.col("season") == old["season"][0])
        assert republish.problems(old, new) == []


def test_classes_that_need_no_repair_ask_nobody(tmp_path, monkeypatch):
    """Before 2018 that is a class with nobody in two, and before 2002 CFBD has next to nobody."""

    def refuse(season):
        raise AssertionError(f"asked CFBD for {season}")

    monkeypatch.setattr(signing, "fetch_class", refuse)
    plain = signing.signing_ratings(FIRST, tmp_path, _listed(FIRST))
    assert plain["rating_source"].to_list() == ["247"] * 4 + [None]
    assert plain.select(FIRST.columns).equals(FIRST)
    early = FIRST.with_columns(season=pl.lit(2001, pl.Int64))
    out = signing.signing_ratings(early, tmp_path, _listed(early, SECOND))
    assert out["rating_source"].to_list() == ["247_shared"] * 3 + ["247", None]
    with pytest.raises(AssertionError, match="2015"):
        signing.signing_ratings(FIRST, tmp_path, _listed(FIRST, SECOND))


def test_team_talent_counts_a_player_once(tmp_path, monkeypatch):
    """The earlier class has the school of the later one, where he was not yet."""
    monkeypatch.setattr(
        recruiting, "build_recruits", lambda root, years=None: _two(years)
    )
    monkeypatch.setattr(signing, "fetch_class", lambda season: CFBD.clear())
    monkeypatch.setattr(signing, "moved", lambda root, season: [])
    monkeypatch.setattr(
        recruiting, "available_years", lambda root: [*range(2011, 2020)]
    )
    monkeypatch.setattr(checks, "assert_talent_is_real", lambda *_, **__: None)
    recruiting.class_listings.cache_clear()
    seen = []

    def talent(recruits, seasons):
        seen.append(recruits)
        return pl.DataFrame({"season": seasons})

    monkeypatch.setattr(recruiting, "build_team_talent", talent)
    failed = recruiting.build_recruiting(
        "team_talent", 2017, 2017, raw_root=tmp_path, base=str(tmp_path)
    )
    recruiting.class_listings.cache_clear()
    assert failed == []
    (used,) = seen
    assert used.filter(pl.col("season") == 2015)["recruit_id"].to_list() == ["2", "3"]
    assert used.filter(pl.col("season") == 2017)["recruit_id"].to_list() == [
        "8",
        "9",
        "10",
    ]


def _two(years):
    both = pl.concat([FIRST, SECOND])
    return both.filter(pl.col("season").is_in(years)) if years else both


def test_an_empty_answer_stops_the_class(monkeypatch):
    """Without the ratings from signing a class would go out with the wrong ones again."""
    signing.fetch_class.cache_clear()
    monkeypatch.setattr(signing, "_cfbd", lambda path: [])
    monkeypatch.setattr(signing, "fetch_cfbd_teams", lambda season: TEAMS)
    with pytest.raises(ValueError, match="0 rated recruits for the class of 2022"):
        signing.fetch_class(2022)


def _whole(rows: pl.DataFrame) -> pl.DataFrame:
    """With the other new column, for players who are in one class."""
    return rows.with_columns(later_class=pl.lit(None, pl.Int64))


def test_the_republish_allows_only_new_ratings():
    new = _whole(signing.with_signing_ratings(OURS, CFBD, ["1", "4"]))
    assert republish.problems(OURS, new) == []
    got = republish.counts(OURS, new)
    assert (got["from_cfbd"], got["blank_filled"], got["other_stars"]) == (2, 1, 1)
    assert (got["four_five_before"], got["four_five_after"]) == (1, 3)
    stay = pl.col("recruit_id") == "2"
    for broken, what in (
        (new.with_columns(stars=pl.when(stay).then(5).otherwise("stars")), "not from"),
        (new.with_columns(player_name=pl.lit("x")), "not a rating"),
        (new.head(3), "number of recruits"),
        (new.with_columns(stars=pl.col("stars") + 3), "outside 1 to 5"),
        (new.with_columns(later_class=pl.col("season")), "not later"),
    ):
        assert any(what in p for p in republish.problems(OURS, broken)), what


def test_a_second_republish_may_only_change_recruits_without_an_id():
    """The released class has the new columns already; what is left is the id of a school, and its ratings."""
    new = republish.conform_ids(
        _whole(signing.with_signing_ratings(OURS, CFBD, ["1", "4"]))
    )
    late = pl.col("recruit_id") == "1"
    old = new.with_columns(
        team_id=pl.when(~late).then("team_id"),
        rating_source=pl.when(late)
        .then(pl.lit("247_moved"))
        .otherwise("rating_source"),
    )
    assert new.filter(late)["team_id"].null_count() == 0
    assert republish.school_problems(old, new) == []
    for broken, what in (
        (new.with_columns(grade=pl.when(~late).then(1.0).otherwise("grade")), "had a"),
        (new.with_columns(team_id=pl.lit(1, pl.Int64)), "had a"),
        (
            new.with_columns(later_class=pl.when(late).then(pl.lit(2030, pl.Int64))),
            "more than",
        ),
        (new.drop("rating_source"), "the columns"),
        (new.head(3), "number of recruits"),
    ):
        assert any(what in p for p in republish.school_problems(old, broken)), what


def test_build_holds_every_class_against_the_released_one(
    tmp_path, monkeypatch, capsys
):
    """One bad class is named and stops the run, and the good ones are still counted."""
    released, base = tmp_path / "before", tmp_path / "after"

    def write(root, spec, season, frame):
        file = republish.path(root, spec, season)
        file.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(file)

    def builder(dataset, start, end, *, raw_root, base):
        assert (dataset, raw_root) == ("recruits", tmp_path / "raw")
        for s in range(start, end + 1):
            rows = _recruits(("2", "Sam Stay", 130, 3, 86.0), season=s)
            rows = _whole(signing.with_signing_ratings(rows, CFBD, []))
            write(
                republish.Path(base), republish.RECRUITS, s, republish.conform_ids(rows)
            )
        return []

    monkeypatch.setattr(republish, "build_recruiting", builder)
    for season in (2002, 2003):  # team_id as text, the way these two are released
        write(
            released,
            republish.RECRUITS,
            season,
            _recruits(("2", "Sam Stay", 130, 3, 86.0), season=season),
        )
    args = [
        "build",
        "--released",
        str(released),
        "--base",
        str(base),
        "-s",
        "2002",
        "-e",
        "2003",
    ]
    assert republish.main(args) == 0
    assert "class 2002: the released team_id is text" in capsys.readouterr().out
    write(
        released,
        republish.RECRUITS,
        2002,
        _recruits(("2", "Sam Stay", 130, 4, 92.0), season=2002),
    )
    assert republish.main(args) == 1
    out = capsys.readouterr().out
    assert "::error::class 2002: a rating changed" in out and "class 2003: a" not in out
    assert "| 2003" in out and "| 2002" not in out
    # a blank id may be learned, an id that was there may not become another one
    for team, code, says in (
        (None, 0, "class 2002: 1 blank team_id filled"),
        (131, 1, "::error::class 2002: a column that is not a rating changed"),
    ):
        old = _recruits(("2", "Sam Stay", team, 3, 86.0), season=2002)
        write(released, republish.RECRUITS, 2002, old)
        assert republish.main(args) == code
        assert says in capsys.readouterr().out
