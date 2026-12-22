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


def _build(tmp_path, fetch, prior=None, as_of=TUE):
    return snap.build(
        SURFACE,
        ["nba"],
        tmp_path,
        as_of=as_of,
        fetch=fetch,
        prior_reader=lambda *a, **k: prior,
        season_resolver=lambda _: pytest.fail("the rows carry a season"),
        sleep=lambda _s: None,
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


def test_text_in_a_number_column_is_warned_and_the_day_kept():
    payload = _whole()
    for team in payload["teams"]:  # ESPN's own printed ranks ("1st") in place of the numbers
        team["categories"][0]["values"][1] = team["categories"][0]["totals"][1]
    with pytest.warns(UserWarning, match=r"text dropped from \['bpirank'\]"):
        frame = _read(payload)
    assert (frame.height, frame["bpirank"].null_count(), frame.schema["bpirank"]) == (25, 25, pl.Float64)


def test_an_unreadable_time_stamp_is_warned_and_the_day_kept():
    payload = _whole()
    del payload["lastUpdated"]
    with pytest.warns(UserWarning, match="lastUpdated None is not a time"):
        frame = _read(payload)
    assert frame.height == 25 and frame["last_updated"].null_count() == 25


def test_a_league_espn_has_no_table_for_is_not_written(tmp_path):
    payload = _whole()
    payload["teams"] = []
    payload["pagination"]["count"] = 0
    assert _build(tmp_path, lambda *_: _read(payload)) == ({}, [], [])
    assert not list(tmp_path.rglob("*.parquet"))


def test_days_append_and_a_block_espn_drops_keeps_its_history(tmp_path):
    """Tuesday's answer is the capture without its playoffs block."""
    monday = _read(_whole(), MON)
    payload = _whole()
    payload["categories"] = [c for c in payload["categories"] if c["name"] != "playoffs"]
    for team in payload["teams"]:
        team["categories"] = [c for c in team["categories"] if c["name"] != "playoffs"]
    tuesday = _read(payload)
    assert "probwintitle" in monday.columns and "probwintitle" not in tuesday.columns

    assert _build(tmp_path, lambda *_: tuesday, monday) == ({KEY: 50}, [], [])
    asset = pl.read_parquet(tmp_path / KEY)
    held = asset.filter(pl.col("as_of_date") == MON).select(monday.columns)
    assert held.equals(monday.sort("team_id"))
    assert asset.filter(pl.col("as_of_date") == TUE)["probwintitle"].null_count() == 25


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

    assert SURFACE.leagues == power.LEAGUES == ("nfl", "nba", "wnba", "mbb", "wbb")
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
    monkeypatch.setattr(snap, "read_prior", lambda *a, **k: None)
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


def test_nothing_is_published_until_the_owner_switches_it_on():
    """The first publish creates five release tags, so the workflow plans it until then."""
    import yaml

    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "espn_daily_snapshots.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps = [s for s in workflow["jobs"]["snapshots"]["steps"] if SURFACE.name in s.get("run", "")]
    assert len(steps) == 2
    for step in steps:
        assert "(inputs.dry_run || vars.SDV_TEAM_POWER_INDEX != '1') && '--dry-run' || '--publish'" in step["run"]
        assert step["if"].startswith("always()")
