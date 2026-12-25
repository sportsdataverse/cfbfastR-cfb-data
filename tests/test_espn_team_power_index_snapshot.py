"""Offline tests for the team power index surface (``python/espn_team_power_index.py`` and
its entry in ``daily_snapshots.py``).

Every table is ESPN's own NBA 2024 answer (``fixtures/daily_snapshots/fpi_nba.json``: 25 of
the 30 teams it counts), run through the sdv-py parser the live fetch uses. Where a test
needs a second page, a later day or a missing block, it derives it from that capture and
says how.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import warnings
from datetime import UTC, date, datetime
from pathlib import Path

import daily_snapshots as snap
import espn_team_power_index as power
import polars as pl
import pytest
import snapshot_gaps as gaps
from sportsdataverse.errors import AssetFetchError

CAPTURE = Path(__file__).parent / "fixtures" / "daily_snapshots" / "fpi_nba.json"
MON, TUE = date(2026, 12, 14), date(2026, 12, 15)
KEY = "espn_nba_team_power_index/team_power_index_2024.parquet"
SURFACE = snap.SURFACES["espn_team_power_index"]


def _payload() -> dict:
    return json.loads(CAPTURE.read_text(encoding="utf-8"))


def _whole(payload: dict | None = None) -> dict:
    """The capture counting the 25 teams it holds, so a read of it is complete."""
    payload = payload or _payload()
    payload["pagination"].update(count=len(payload["teams"]), pages=1)
    return payload


def _read(payload: dict, as_of: date = TUE, league: str = "nba", **kw) -> pl.DataFrame:
    return power.team_power_index(league, as_of, get=lambda **_: payload, sleep=lambda _s: None, **kw)


def _build(tmp_path, fetch, prior=None, as_of=TUE, **kw):
    return snap.build(
        SURFACE,
        ["nba"],
        tmp_path,
        as_of=as_of,
        fetch=fetch,
        prior_reader=lambda *a, **k: prior,
        season_resolver=lambda _: pytest.fail("the rows carry a season"),
        sleep=lambda _s: None,
        **kw,
    )


def test_every_team_and_number_comes_through_as_espn_served_it():
    payload = _whole()
    frame = _read(payload)
    assert frame.height == len(payload["teams"]) == 25
    assert list(frame.schema.items())[: len(power.IDENTITY)] == list(power.IDENTITY.items())
    assert set(frame.schema.values()) - set(power.IDENTITY.values()) == {pl.Float64}
    assert not [c for c in frame.columns if "." in c]
    assert frame["season"].unique().to_list() == [2024]
    assert frame["last_updated"].unique().to_list() == [datetime(2024, 6, 28, 2, 9, tzinfo=UTC)]
    assert frame["as_of_date"].unique().to_list() == [TUE]
    # value for value against the raw positional arrays, not against the parser
    names = {c["name"]: c["names"] for c in payload["categories"]}
    for team in payload["teams"]:
        row = frame.row(by_predicate=pl.col("team_id") == int(team["team"]["id"]), named=True)
        for block in team["categories"]:
            for name, value in zip(names[block["name"]], block["values"], strict=True):
                assert row[name.lower()] == value, (team["team"]["abbreviation"], name)


def test_fewer_teams_than_espn_counts_is_warned():
    with pytest.warns(UserWarning, match="nba power index: 25 of 30 teams"):
        assert _read(_payload()).height == 25


def _nba_2017() -> dict:
    """ESPN's NBA 2017 answer (``fpi_nba_2017.json``): 60 entries for 30 teams."""
    return json.loads(CAPTURE.with_name("fpi_nba_2017.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("flip", [False, True])
def test_a_team_listed_twice_keeps_the_entry_with_the_full_record(flip):
    """Every NBA 2017 team is listed with a 6 to 8 game record and again with its 82-game one."""
    payload = _nba_2017()
    if flip:  # the order of the two entries must not matter
        payload["teams"].reverse()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 60 counted and 60 read: a warning would mark the league partial
        frame = _read(payload, season=2017)
    assert (frame.height, frame["team_id"].n_unique(), payload["pagination"]["count"]) == (30, 30, 60)
    assert (frame["numwins"] + frame["numlosses"]).unique().to_list() == [82.0]
    warriors = frame.row(by_predicate=pl.col("team_abbreviation") == "GS", named=True)
    assert (warriors["numwins"], warriors["numlosses"], warriors["bpi"]) == (67.0, 15.0, 10.976)


def test_a_rank_past_the_league_is_dropped_and_a_real_one_kept(caplog):
    """``bpirank`` runs to 54,429 in ESPN's NBA 2017 table; NBA 2024's is 1 to 30."""
    frame = _read(_nba_2017(), season=2017)
    assert frame["bpirank"].null_count() == 30 and frame.schema["bpirank"] == pl.Float64
    assert "power_index_ranks_dropped league=nba season=2017 columns=['bpirank']" in caplog.text
    assert frame["bpi"].null_count() == 0
    assert _read(_whole())["bpirank"].null_count() == 0


def test_a_team_lost_between_two_pages_is_still_warned():
    """One team on both pages and another on neither: 25 entries read, 24 teams."""
    pages = [_whole(), _whole()]
    pages[0]["teams"], pages[1]["teams"] = pages[0]["teams"][:13], pages[1]["teams"][12:24]
    pages[0]["pagination"].update(count=25, pages=2)
    with pytest.warns(UserWarning, match="nba power index: 24 of 25 teams"):
        assert power.team_power_index("nba", TUE, get=lambda **kw: pages[kw["page"] - 1], sleep=lambda _s: None).height == 24


def test_every_page_is_read_and_a_repeated_team_is_kept_once():
    """The capture cut into two pages that overlap by one team."""
    pages = [_whole(), _whole()]
    pages[0]["teams"], pages[1]["teams"] = pages[0]["teams"][:13], pages[1]["teams"][12:]
    pages[0]["pagination"].update(count=25, pages=2)
    asked, slept = [], []

    def get(**kw):
        asked.append(kw)
        return pages[kw["page"] - 1]

    frame = power.team_power_index("nba", TUE, get=get, sleep=slept.append)
    assert frame.equals(_read(_whole()))
    assert asked == [
        {"season": None, "limit": power.PAGE_SIZE, "page": n, "return_parsed": False} for n in (1, 2)
    ]
    assert slept == [power.PAGE_DELAY]


def test_another_season_than_the_one_asked_for_is_refused():
    assert _read(_whole(), season=2024).height == 25
    with pytest.raises(ValueError, match="asked for season 2023, ESPN answered with 2024"):
        _read(_whole(), season=2023)


@pytest.mark.parametrize("teams", [1, 25])
def test_text_in_a_number_column_is_warned_and_the_day_kept(teams):
    payload = _whole()
    for team in payload["teams"][:teams]:  # ESPN's printed rank ("1st") in place of the number
        team["categories"][0]["values"][1] = team["categories"][0]["totals"][1]
    with pytest.warns(UserWarning, match=r"text dropped from \['bpirank'\]"):
        frame = _read(payload)
    assert (frame.height, frame["bpirank"].null_count()) == (25, teams)
    assert frame.schema["bpirank"] == pl.Float64


def test_an_unreadable_time_stamp_is_warned_and_the_day_kept():
    payload = _whole()
    del payload["lastUpdated"]
    with pytest.warns(UserWarning, match="lastUpdated None is not a time"):
        frame = _read(payload)
    assert frame.height == 25 and frame["last_updated"].null_count() == 25


def _nothing(payload: dict) -> None:
    payload["teams"] = []
    payload["pagination"]["count"] = 0


def _no_numbers_yet(payload: dict) -> None:
    for team in payload["teams"]:
        for block in team["categories"]:
            block["values"] = [None] * len(block["values"])


@pytest.mark.parametrize("change", [_nothing, _no_numbers_yet])
def test_a_table_without_numbers_is_not_written(tmp_path, change):
    payload = _whole()
    change(payload)
    assert _build(tmp_path, lambda *_: _read(payload)) == ({}, [], [])
    assert not list(tmp_path.rglob("*.parquet"))
    with pytest.raises(ValueError, match="ESPN has no nba power index for 2024"):
        _read(payload, season=2024)


def test_metrics_without_names_are_a_failure_not_a_day(tmp_path):
    payload = _whole()
    payload["categories"] = []
    assert _build(tmp_path, lambda *_: _read(payload)) == ({}, ["nba"], [])


def test_a_table_that_cannot_be_checked_is_partial(tmp_path):
    no_count, no_season = _whole(), _whole()
    del no_count["pagination"], no_season["requestedSeason"]["year"]
    with pytest.warns(UserWarning, match="no team count to check"):
        assert _read(no_count).height == 25
    with pytest.warns(UserWarning, match="ESPN named no season"):
        assert _read(no_season).height == 25


def test_a_later_page_that_fails_keeps_the_first():
    first = _whole()
    first["teams"] = first["teams"][:13]
    first["pagination"].update(count=25, pages=2)

    def get(**kw):
        if kw["page"] == 2:
            raise AssetFetchError("HTTP 403")
        return first

    with pytest.warns(UserWarning) as caught:
        frame = power.team_power_index("nba", TUE, get=get, sleep=lambda _s: None)
    assert frame.height == 13
    assert [str(w.message) for w in caught] == [
        "nba power index: page 2 failed: HTTP 403",
        "nba power index: 13 of 25 teams",
    ]
    with pytest.raises(AssetFetchError):
        power.team_power_index("nba", TUE, get=lambda **_: get(page=2))


def test_days_append_and_a_block_espn_drops_keeps_its_history(tmp_path):
    """Tuesday's answer is the capture without its playoffs block."""
    monday = _read(_whole(), MON)
    tuesday = _read(_without_playoffs(_whole()))
    assert "probwintitle" in monday.columns and "probwintitle" not in tuesday.columns

    assert _build(tmp_path, lambda *_: tuesday, monday) == ({KEY: 50}, [], [])
    asset = pl.read_parquet(tmp_path / KEY)
    held = asset.filter(pl.col("as_of_date") == MON).select(monday.columns)
    assert held.equals(monday.sort("team_id"))
    assert asset.filter(pl.col("as_of_date") == TUE)["probwintitle"].null_count() == 25


def _without_playoffs(payload: dict) -> dict:
    payload["categories"] = [c for c in payload["categories"] if c["name"] != "playoffs"]
    for team in payload["teams"]:
        team["categories"] = [c for c in team["categories"] if c["name"] != "playoffs"]
    return payload


@pytest.mark.parametrize("partial", [False, True])
def test_a_same_day_rerun_with_fewer_values_keeps_the_day(tmp_path, partial):
    """As many teams as the morning's read, without the playoffs block."""

    def fetch(*_):
        if partial:
            warnings.warn("nba power index: 25 of 30 teams", UserWarning, stacklevel=1)
        return _read(_without_playoffs(_whole()))

    assert _build(tmp_path, fetch, _read(_whole())) == ({}, [], ["nba"] if partial else [])
    assert not list(tmp_path.rglob("*.parquet"))


def test_a_same_day_rerun_with_as_many_values_wins(tmp_path):
    payload = _whole()
    payload["lastUpdated"] = "2024-06-29T02:09Z"
    written, *_ = _build(tmp_path, lambda *_: _read(payload), _read(_whole()))
    assert written == {KEY: 25}
    assert pl.read_parquet(tmp_path / KEY)["last_updated"].unique().to_list() == [
        datetime(2024, 6, 29, 2, 9, tzinfo=UTC)
    ]


@pytest.mark.parametrize("read_on", [MON, TUE])
def test_a_finished_season_read_again_replaces_its_table(tmp_path, read_on):
    """The NBA 2017 file as first published (6 to 8 game records, ``bpirank`` to 54,429) and the
    corrected read, which holds fewer values. A second table of the season stays."""
    key = KEY.replace("2024", "2017")
    fixed = _read(_nba_2017(), season=2017)
    bad = fixed.with_columns(pl.lit(read_on).alias("as_of_date"), numwins=pl.lit(4.0), bpirank=pl.lit(54429.0))
    stamp = pl.lit(datetime(2017, 6, 1, tzinfo=UTC))
    older = bad.with_columns(pl.lit(date(2026, 1, 1)).alias("as_of_date"), last_updated=stamp)
    older = older.with_columns(pl.col("last_updated").cast(bad.schema["last_updated"]))

    written = _build(tmp_path, lambda *_: fixed, pl.concat([older, bad]), finished=True)
    assert written == ({key: 60}, [], [])
    asset = pl.read_parquet(tmp_path / key)
    assert asset.filter(pl.col("as_of_date") == TUE).equals(fixed.sort("team_id"))
    assert asset.filter(pl.col("as_of_date") != TUE).equals(older.sort("team_id"))


@pytest.mark.parametrize("lost", ["team", "block", "warned"])
def test_an_incomplete_reread_of_a_finished_season_replaces_nothing(tmp_path, lost):
    whole = _read(_whole(), MON)

    def fetch(*_):
        if lost == "warned":
            warnings.warn("nba power index: unreadable text", UserWarning, stacklevel=1)
        frame = _read(_without_playoffs(_whole()) if lost == "block" else _whole())
        return frame.head(24) if lost == "team" else frame

    _build(tmp_path, fetch, whole, finished=True)
    asset = pl.read_parquet(tmp_path / KEY)
    assert asset.filter(pl.col("as_of_date") == MON).select(whole.columns).equals(whole.sort("team_id"))


def test_a_partial_rerun_keeps_the_teams_it_missed(tmp_path):
    whole = _read(_whole())

    def fetch(*_):
        warnings.warn("nba power index: 20 of 25 teams", UserWarning, stacklevel=1)
        return whole.head(20)

    written, failed, partial = _build(tmp_path, fetch, whole)
    assert (written, failed, partial) == ({KEY: 25}, [], ["nba"])


def test_the_live_fetch_calls_each_leagues_wrapper(monkeypatch):
    """The wrapper names and arguments are sdv-py's: a wrong one only fails in production."""
    import importlib
    import inspect

    assert SURFACE.leagues == power.LEAGUES == ("nfl", "nba", "wnba", "mbb")
    for league in power.LEAGUES:
        wrapper = power._wrapper(league)
        assert {"season", "limit", "page", "return_parsed"} <= set(inspect.signature(wrapper).parameters)
        module = importlib.import_module(f"sportsdataverse.{league}")
        monkeypatch.setattr(module, f"espn_{league}_fpi", lambda **_: _whole())
        assert SURFACE.fetch(league, TUE)["league"].unique().to_list() == [league]


def test_finished_seasons_are_read_one_at_a_time(tmp_path, monkeypatch, capsys):
    """Both answers are the capture; the second is relabelled 2023."""
    asked, slept = [], []

    def fetch(league, as_of, season=None):
        asked.append((league, season))
        payload = copy.deepcopy(_whole())
        payload["requestedSeason"]["year"] = season
        return _read(payload, as_of, league, season=season)

    monkeypatch.setitem(snap.SURFACES, SURFACE.name, dataclasses.replace(SURFACE, fetch=fetch))
    held = _read(_whole(), MON)
    monkeypatch.setattr(snap, "read_prior", lambda tag, asset, **k: held if f"{tag}/{asset}" == KEY else None)
    monkeypatch.setattr(snap.time, "sleep", slept.append)
    argv = [SURFACE.name, "-l", "nba", "mbb", "--seasons", "2024", "2023", "--out", str(tmp_path)]
    assert snap.main(argv) == 0
    assert asked == [("nba", 2024), ("mbb", 2024), ("nba", 2023), ("mbb", 2023)]
    assert slept == [snap.LEAGUE_GAP_SECONDS] * 3
    out = capsys.readouterr().out
    assert f"{KEY}: 25 rows" in out and "espn_mbb_team_power_index/team_power_index_2023.parquet: 25 rows" in out


def test_a_finished_season_that_fails_is_named(tmp_path, monkeypatch, capsys):
    def fetch(league, as_of, season=None):
        raise ValueError("HTTP 400")

    monkeypatch.setitem(snap.SURFACES, SURFACE.name, dataclasses.replace(SURFACE, fetch=fetch))
    monkeypatch.setattr(snap.time, "sleep", lambda _s: None)
    assert snap.main([SURFACE.name, "-l", "nba", "--seasons", "2009", "--out", str(tmp_path)]) == 1
    assert "FAILED for ['nba 2009']" in capsys.readouterr().out


def test_a_surface_without_past_seasons_refuses_them(capsys):
    with pytest.raises(SystemExit):
        snap.main(["espn_futures", "--seasons", "2024"])
    assert "espn_futures has no past seasons to read" in capsys.readouterr().err


def test_the_missing_days_report_skips_what_is_no_daily_series(tmp_path):
    for place in ("preview", "finished_seasons", "daily_snapshots"):
        dest = tmp_path / place / KEY
        dest.parent.mkdir(parents=True)
        _read(_whole()).write_parquet(dest)
    text, _ = gaps.report(tmp_path)
    assert "in the 1 files built" in text


def test_nothing_is_published_until_the_owner_switches_it_on():
    """The first publish creates four release tags, so the workflow plans it until then."""
    import yaml

    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "espn_daily_snapshots.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    daily, finished = (
        s for s in workflow["jobs"]["snapshots"]["steps"] if SURFACE.name in s.get("run", "")
    )
    gate = "${{ (inputs.dry_run || vars.SDV_TEAM_POWER_INDEX != '1') && '--dry-run' || '--publish' }}"
    assert daily["run"].strip().endswith(gate) and finished["run"].strip().endswith(gate)
    assert daily["if"] == "always()" and "--seasons" not in daily["run"]
    # a scheduled run has no inputs, and an empty --seasons is an argparse error
    assert finished["if"] == "always() && inputs.power_index_seasons"
    assert "--seasons $SEASONS --out out/finished_seasons" in finished["run"]
    assert finished["env"]["SEASONS"] == "${{ inputs.power_index_seasons }}"
    places = {"preview", "finished_seasons"}
    assert places == gaps.NOT_DAILY and "'--out out/preview'" in daily["run"]
