"""Offline tests for ``python/daily_snapshots.py`` (transaction ledgers + snapshots).

Every frame here comes from a real capture (``tests/fixtures/daily_snapshots``, see its
README) run through the sdv-py parser the live fetch uses, so the producer is tested on
the exact columns and dtypes it will see. The network is replaced at the same seams the
injuries and depth-chart tests use: ``fetch`` and ``prior_reader`` into ``build``, and
``sportsdataverse.release`` for the publish. The parsers themselves are tested in sdv-py;
these tests own the producer's half -- the ledger dedupe, the append, the season asset,
the empty-day skip, the per-league isolation, the weekly cadence and the publish handoff.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from datetime import date
from pathlib import Path

import daily_snapshots as snap
import espn_injuries_daily_snapshot as inj
import polars as pl
import pytest
from sportsdataverse.espn_snapshots import (
    parse_coaches_snapshot,
    parse_event_odds_snapshot,
    parse_futures_snapshot,
    parse_transactions_snapshot,
    parse_yahoo_injuries_snapshot,
    parse_yahoo_transactions_snapshot,
)

FIXTURES = Path(__file__).parent / "fixtures" / "daily_snapshots"
MON = date(2026, 12, 14)
TUE = date(2026, 12, 15)
WED = date(2026, 12, 16)


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _no_resolver(league: str) -> int:
    raise AssertionError(
        f"season resolver called for {league}; the rows carry a season"
    )


def _no_prior(*_a, **_k):
    return None


def _nfl_tx_day_before() -> dict:
    """The captured NFL feed as it stood BEFORE two later events of the same day.

    Derived from the real capture, not invented: the CHI entry keeps only its first
    move (ESPN appends a team's later moves of a day to that day's entry, which is why
    the key is ``date|team``), and the NE entry is not listed yet.
    """
    payload = copy.deepcopy(_load("transactions_nfl.json"))
    rows = payload["transactions"]
    chi = next(r for r in rows if r["team"]["abbreviation"] == "CHI")
    chi["description"] = chi["description"].split(". ")[0] + "."
    payload["transactions"] = [r for r in rows if r["team"]["abbreviation"] != "NE"]
    return payload


def _espn_tx(payload: dict, as_of: date) -> pl.DataFrame:
    return parse_transactions_snapshot(payload, league="nfl", as_of_date=as_of)


def _run(surface: str, fetch, tmp_path, *, as_of=TUE, prior=None, **kw):
    """``build`` one surface for nfl with a fixed fetch and an optional prior asset."""
    return snap.build(
        snap.SURFACES[surface],
        kw.pop("leagues", ["nfl"]),
        tmp_path,
        as_of=as_of,
        fetch=fetch,
        prior_reader=kw.pop("prior_reader", lambda *a, **k: prior),
        season_resolver=kw.pop("season_resolver", _no_resolver),
        sleep=lambda _s: None,
        **kw,
    )


# --------------------------------------------------------------------- registry


def test_every_surface_maps_to_its_tag_asset_and_shape():
    expected = {
        "espn_transactions": (
            "espn_nfl_transactions",
            "transactions_2026.parquet",
            True,
        ),
        "espn_coaches": ("espn_nfl_coaches", "coaches_2026.parquet", False),
        "espn_futures": ("espn_nfl_futures", "futures_2026.parquet", False),
        "espn_event_odds": ("espn_nfl_event_odds", "event_odds_2026.parquet", False),
        "yahoo_injuries": ("yahoo_nfl_injuries", "injuries_2026.parquet", False),
        "yahoo_odds": ("yahoo_nfl_odds", "odds_2026.parquet", False),
        "yahoo_transactions": (
            "yahoo_nfl_transactions",
            "transactions_2026.parquet",
            True,
        ),
    }
    assert set(snap.SURFACES) == set(expected)
    for name, (tag, asset, ledger) in expected.items():
        surface = snap.SURFACES[name]
        assert surface.tag.format(league="nfl") == tag
        assert surface.asset.format(season=2026) == asset
        assert bool(surface.ledger_key) is ledger
        assert "nfl" in surface.leagues


def test_cadence_and_roster_choices():
    """College coaches are a $ref per coach (270-382 requests a league): weekly only.
    Yahoo's NFL team numbers skip 31 and 32 (BAL is 33, HOU 34)."""
    assert snap.SURFACES["espn_coaches"].weekly_leagues == ("cfb", "mbb", "wbb")
    assert all(
        not s.weekly_leagues for n, s in snap.SURFACES.items() if n != "espn_coaches"
    )
    teams = snap.YAHOO_TRANSACTION_TEAMS["nfl"]
    assert len(teams) == 32 and "nfl.t.31" not in teams and "nfl.t.34" in teams
    assert snap.LEAGUE_GAP_SECONDS >= 1.5
    assert snap.EVENT_ODDS_DAYS == 7


# --------------------------------------------------------------------- ledger


def test_ledger_keeps_the_newest_observation_of_each_key(tmp_path):
    day1 = _espn_tx(_nfl_tx_day_before(), MON)
    assert day1.height == 5

    written, failed = _run("espn_transactions", lambda *_: day1, tmp_path, as_of=MON)
    assert (written, failed) == (
        {"espn_nfl_transactions/transactions_2026.parquet": 5},
        [],
    )
    path = tmp_path / "espn_nfl_transactions" / "transactions_2026.parquet"
    prior = pl.read_parquet(path)

    day2 = _espn_tx(_load("transactions_nfl.json"), TUE)
    written, _ = _run("espn_transactions", lambda *_: day2, tmp_path, prior=prior)
    ledger = pl.read_parquet(path)

    assert written == {"espn_nfl_transactions/transactions_2026.parquet": 6}
    assert ledger["transaction_key"].is_unique().all()
    chi = ledger.filter(pl.col("team_abbreviation") == "CHI")
    assert chi.height == 1  # the appended move did NOT mint a second row
    assert chi["as_of_date"][0] == TUE
    assert chi["description"][0].count("Signed") == 2  # the complete wording won
    assert (
        chi["transaction_key"][0]
        == day1.filter(pl.col("team_abbreviation") == "CHI")["transaction_key"][0]
    )
    assert ledger.filter(pl.col("team_abbreviation") == "NE")[
        "as_of_date"
    ].to_list() == [TUE]
    assert ledger.schema == day2.schema


def test_ledger_is_a_union_rows_paged_off_the_feed_survive(tmp_path):
    full = _espn_tx(_load("transactions_nfl.json"), TUE)
    # the next day the feed lists only two of these entries (the rest paged past)
    paged = copy.deepcopy(_load("transactions_nfl.json"))
    paged["transactions"] = paged["transactions"][:2]
    day3 = _espn_tx(paged, WED)

    ledger = snap.merge_ledger(
        full, day3, "transaction_key", ["transaction_date", "team_id"]
    )

    assert ledger.height == 6
    seen = dict(zip(ledger["team_abbreviation"], ledger["as_of_date"]))
    assert seen == {
        "CHI": WED,
        "DET": WED,
        "GB": TUE,
        "IND": TUE,
        "MIA": TUE,
        "NE": TUE,
    }


def test_ledger_same_day_rerun_is_idempotent_and_today_wins():
    sort = list(snap.SURFACES["espn_transactions"].sort_keys)
    day2 = _espn_tx(_load("transactions_nfl.json"), TUE)
    once = snap.merge_ledger(
        _espn_tx(_nfl_tx_day_before(), MON), day2, "transaction_key", sort
    )
    twice = snap.merge_ledger(once, day2, "transaction_key", sort)
    assert twice.equals(once)

    # a same-day re-run that saw the shorter wording still replaces today's row:
    # within one as_of_date the fresh fetch beats the prior asset
    shorter = _espn_tx(_nfl_tx_day_before(), TUE)
    rerun = snap.merge_ledger(once, shorter, "transaction_key", sort, "description")
    chi = rerun.filter(pl.col("team_abbreviation") == "CHI")["description"][0]
    assert chi.count("Signed") == 1
    assert rerun.height == 6  # NE (absent from the re-run) is kept, not retracted


def test_ledger_tiebreak_inside_one_fetch_prefers_the_longer_entry():
    """Two pages read mid-append can list one (date, team) entry twice with different
    wording; the library dedupes on (key, description), so both reach the producer."""
    both = pl.concat(
        [
            _espn_tx(_nfl_tx_day_before(), TUE),
            _espn_tx(_load("transactions_nfl.json"), TUE),
        ]
    )
    assert both.height == 11
    ledger = snap.merge_ledger(
        None, both, "transaction_key", ["transaction_date", "team_id"], "description"
    )
    assert ledger.height == 6
    chi = ledger.filter(pl.col("team_abbreviation") == "CHI")["description"][0]
    assert chi.count("Signed") == 2


def test_ledger_normalizes_a_prior_asset_to_todays_contract():
    """An older asset with a retired column and a Utf8 id must not widen the key's
    dtype or carry the retired column forward."""
    prior = _espn_tx(_nfl_tx_day_before(), MON).with_columns(
        pl.col("team_id").cast(pl.Utf8), pl.lit("x").alias("retired_column")
    )
    today = _espn_tx(_load("transactions_nfl.json"), TUE)
    ledger = snap.merge_ledger(
        prior, today, "transaction_key", ["transaction_date", "team_id"]
    )
    assert ledger.schema == today.schema
    assert ledger["team_id"].to_list() == sorted(
        ledger["team_id"].to_list()
    )  # numeric order


def test_yahoo_ledger_dedupes_the_whole_season_page_every_day(tmp_path):
    """Yahoo's team page lists the whole season every day; the ledger must not grow."""
    payload = _load("shangrila_team_transactions_nfl_22.json")

    def day(as_of):
        return parse_yahoo_transactions_snapshot(
            payload, league="nfl", as_of_date=as_of
        )

    resolver = {"nfl": 2026}.__getitem__
    written, _ = _run(
        "yahoo_transactions",
        lambda *_: day(MON),
        tmp_path,
        as_of=MON,
        season_resolver=resolver,
    )
    path = tmp_path / "yahoo_nfl_transactions" / "transactions_2026.parquet"
    prior = pl.read_parquet(path)
    written, failed = _run(
        "yahoo_transactions",
        lambda *_: day(TUE),
        tmp_path,
        prior=prior,
        season_resolver=resolver,
    )

    ledger = pl.read_parquet(path)
    assert (written, failed) == (
        {"yahoo_nfl_transactions/transactions_2026.parquet": 5},
        [],
    )
    assert ledger["as_of_date"].unique().to_list() == [TUE]
    assert ledger["transaction_key"].is_unique().all()
    assert "season" not in ledger.columns  # the asset-season column never leaks
    assert ledger["espn_team_id"].unique().to_list() == [22]


# --------------------------------------------------------------------- append


def test_futures_append_by_as_of_date_and_same_day_rerun_replaces(tmp_path):
    payload = _load("season_futures_nfl.json")

    def day(as_of):
        return parse_futures_snapshot(
            payload, league="nfl", season=2026, as_of_date=as_of
        )

    rows = day(MON).height
    assert rows == 8  # 2 markets x 4 books
    _run("espn_futures", lambda *_: day(MON), tmp_path, as_of=MON)
    path = tmp_path / "espn_nfl_futures" / "futures_2026.parquet"
    prior = pl.read_parquet(path)

    written, _ = _run("espn_futures", lambda *_: day(TUE), tmp_path, prior=prior)
    history = pl.read_parquet(path)
    assert written == {"espn_nfl_futures/futures_2026.parquet": 2 * rows}
    assert history["as_of_date"].value_counts().sort("as_of_date")[
        "count"
    ].to_list() == [rows, rows]

    _run("espn_futures", lambda *_: day(TUE), tmp_path, prior=history)
    assert pl.read_parquet(path).equals(history)


def test_event_odds_assets_are_named_by_the_resolved_season(tmp_path):
    """Scoreboard odds carry no season, so the asset is named by the public
    ``most_recent_<league>_season()`` rule -- injected here."""
    frames = {
        "nfl": parse_event_odds_snapshot(
            _load("scoreboard_odds_nfl.json"), league="nfl", as_of_date=TUE
        ),
        "nba": parse_event_odds_snapshot(
            _load("scoreboard_odds_nba.json"), league="nba", as_of_date=TUE
        ),
    }
    asked = []

    def resolver(league):
        asked.append(league)
        return {"nfl": 2026, "nba": 2027}[league]

    written, failed = _run(
        "espn_event_odds",
        lambda league, _as_of: frames[league],
        tmp_path,
        leagues=["nfl", "nba"],
        season_resolver=resolver,
    )
    assert failed == [] and asked == ["nfl", "nba"]
    assert written == {
        "espn_nfl_event_odds/event_odds_2026.parquet": frames["nfl"].height,
        "espn_nba_event_odds/event_odds_2027.parquet": frames["nba"].height,
    }
    assert frames["nfl"].height == 1 and frames["nba"].height == 2
    on_disk = pl.read_parquet(
        tmp_path / "espn_nba_event_odds" / "event_odds_2027.parquet"
    )
    assert on_disk.schema == frames["nba"].schema


def test_a_null_feed_season_falls_back_to_the_resolver(tmp_path):
    """Derived from the real capture with its ``season`` block removed: the parser then
    emits a null season, and the asset must still get a real name, never ``None``."""
    payload = copy.deepcopy(_load("transactions_nfl.json"))
    del payload["season"]
    frame = _espn_tx(payload, TUE)
    assert frame["season"].null_count() == frame.height

    written, _ = _run(
        "espn_transactions",
        lambda *_: frame,
        tmp_path,
        season_resolver={"nfl": 2026}.__getitem__,
    )
    assert list(written) == ["espn_nfl_transactions/transactions_2026.parquet"]


def test_yahoo_injuries_append(tmp_path):
    frame = parse_yahoo_injuries_snapshot(
        _load("shangrila_league_injuries_nfl.json"), league="nfl", as_of_date=TUE
    )
    assert frame.height == 6  # 2 teams x 3 players
    written, _ = _run(
        "yahoo_injuries",
        lambda *_: frame,
        tmp_path,
        season_resolver={"nfl": 2026}.__getitem__,
    )
    assert written == {"yahoo_nfl_injuries/injuries_2026.parquet": 6}


# --------------------------------------------------------------------- skips, failures, cadence


@pytest.mark.parametrize(
    ("surface", "frame"),
    [
        (
            "espn_transactions",
            lambda: parse_transactions_snapshot(
                _load("transactions_cfb.json"), league="nfl", as_of_date=TUE
            ),
        ),
        (
            "espn_futures",
            lambda: parse_futures_snapshot(
                _load("season_futures_wbb.json"),
                league="nfl",
                season=2027,
                as_of_date=TUE,
            ),
        ),
    ],
)
def test_an_empty_day_is_never_written(tmp_path, surface, frame):
    """Real empty answers: college transactions (``count: 0``), WBB futures (no markets)."""
    empty = frame()
    assert empty.is_empty()
    prior_reads = []
    written, failed = _run(
        surface,
        lambda *_: empty,
        tmp_path,
        prior_reader=lambda *a, **k: prior_reads.append(a),
    )
    assert (written, failed) == ({}, [])
    assert prior_reads == []  # an empty day does not even read the prior asset
    assert not list(tmp_path.rglob("*.parquet"))


def test_one_failing_league_never_costs_the_others(tmp_path):
    frame = parse_futures_snapshot(
        _load("season_futures_nfl.json"), league="nfl", season=2026, as_of_date=TUE
    )

    def fetch(league, _as_of):
        if league == "nba":
            raise ValueError("HTTP 400")  # the library raises 400s as ValueError
        return frame.with_columns(pl.lit(league).alias("league"))

    def prior_reader(tag, asset, **_):
        if tag == "espn_mlb_futures":
            raise RuntimeError(
                "HTTP 502 reading the prior asset"
            )  # never write without it

    written, failed = _run(
        "espn_futures",
        fetch,
        tmp_path,
        leagues=["nba", "mlb", "nfl"],
        prior_reader=prior_reader,
    )
    assert failed == ["nba", "mlb"]
    assert list(written) == ["espn_nfl_futures/futures_2026.parquet"]
    assert [p.parent.name for p in tmp_path.rglob("*.parquet")] == ["espn_nfl_futures"]


def test_college_coaches_run_weekly_unless_named(tmp_path):
    frames = {
        "nfl": parse_coaches_snapshot(
            [_load("season_coach_nfl.json")], league="nfl", season=2026, as_of_date=TUE
        ),
        "mbb": parse_coaches_snapshot(
            [_load("season_coach_mbb.json")], league="mbb", season=2027, as_of_date=TUE
        ),
    }
    calls: list[str] = []

    def fetch(league, as_of):
        calls.append(league)
        return frames[league].with_columns(pl.lit(as_of).alias("as_of_date"))

    written, _ = _run(
        "espn_coaches", fetch, tmp_path, leagues=["nfl", "mbb"]
    )  # Tuesday
    assert calls == ["nfl"]
    assert list(written) == ["espn_nfl_coaches/coaches_2026.parquet"]

    calls.clear()
    written, _ = _run(
        "espn_coaches", fetch, tmp_path, as_of=MON, leagues=["nfl", "mbb"]
    )
    assert calls == ["nfl", "mbb"]
    assert "espn_mbb_coaches/coaches_2027.parquet" in written

    calls.clear()
    _run("espn_coaches", fetch, tmp_path, leagues=["mbb"], force_weekly=True)
    assert calls == ["mbb"]


def test_leagues_are_paced_apart(tmp_path):
    frame = parse_futures_snapshot(
        _load("season_futures_nfl.json"), league="nfl", season=2026, as_of_date=TUE
    )
    slept: list[float] = []
    snap.build(
        snap.SURFACES["espn_futures"],
        ["nfl", "nba", "mlb"],
        tmp_path,
        as_of=TUE,
        fetch=lambda league, _a: frame.with_columns(pl.lit(league).alias("league")),
        prior_reader=_no_prior,
        sleep=slept.append,
    )
    assert (
        slept == [snap.LEAGUE_GAP_SECONDS] * 2
    )  # between leagues, not before the first


# --------------------------------------------------------------------- CLI + publish


def _patch_surface(monkeypatch, name, frame):
    surface = dataclasses.replace(snap.SURFACES[name], fetch=lambda *_: frame)
    monkeypatch.setitem(snap.SURFACES, name, surface)
    monkeypatch.setattr(snap, "read_prior", _no_prior)


def test_publish_is_opt_in(tmp_path, monkeypatch, capsys):
    _patch_surface(
        monkeypatch, "espn_transactions", _espn_tx(_load("transactions_nfl.json"), TUE)
    )
    monkeypatch.setattr(
        snap, "_publish", lambda *a, **k: pytest.fail("published without --publish")
    )

    assert snap.main(["espn_transactions", "-l", "nfl", "--out", str(tmp_path)]) == 0
    assert (
        "espn_nfl_transactions/transactions_2026.parquet: 6 rows"
        in capsys.readouterr().out
    )


def test_dry_run_uploads_nothing_and_creates_no_release(tmp_path, monkeypatch, capsys):
    import sportsdataverse.release as rel

    _patch_surface(
        monkeypatch, "espn_transactions", _espn_tx(_load("transactions_nfl.json"), TUE)
    )
    monkeypatch.setattr(
        rel, "gh_cli_release_tags", lambda repo: []
    )  # tag does not exist yet
    monkeypatch.setattr(
        rel,
        "sportsdataverse_upload",
        lambda *a, **k: pytest.fail("uploaded on a dry run"),
    )
    monkeypatch.setattr(
        inj,
        "_create_release",
        lambda *a, **k: pytest.fail("created a release on a dry run"),
    )

    assert (
        snap.main(
            ["espn_transactions", "-l", "nfl", "--out", str(tmp_path), "--dry-run"]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert (
        "[dry-run] would upload to espn_nfl_transactions: ['transactions_2026.parquet']"
        in out
    )
    assert "(release would be created first)" in out


def test_a_failed_league_fails_the_step_after_the_rest_publish(
    tmp_path, monkeypatch, capsys
):
    import sportsdataverse.release as rel

    frame = _espn_tx(_load("transactions_nfl.json"), TUE)

    def fetch(league, _as_of):
        if league == "nhl":
            raise RuntimeError("boom")
        return frame.with_columns(pl.lit(league).alias("league"))

    surface = dataclasses.replace(snap.SURFACES["espn_transactions"], fetch=fetch)
    monkeypatch.setitem(snap.SURFACES, "espn_transactions", surface)
    monkeypatch.setattr(snap, "read_prior", _no_prior)
    monkeypatch.setattr(snap.time, "sleep", lambda _s: None)
    uploads = []
    monkeypatch.setattr(
        rel, "gh_cli_release_tags", lambda repo: ["espn_nfl_transactions"]
    )
    monkeypatch.setattr(
        rel,
        "sportsdataverse_upload",
        lambda files, tag, repo=None, **kw: (
            uploads.append((tag, [f.name for f in files])) or True
        ),
    )

    rc = snap.main(
        ["espn_transactions", "-l", "nhl", "nfl", "--out", str(tmp_path), "--publish"]
    )
    assert rc == 1
    assert uploads == [("espn_nfl_transactions", ["transactions_2026.parquet"])]
    assert "FAILED for ['nhl']" in capsys.readouterr().out


def test_leagues_a_surface_does_not_publish_are_skipped(tmp_path, monkeypatch, capsys):
    surface = dataclasses.replace(
        snap.SURFACES["yahoo_injuries"],
        fetch=lambda *_: pytest.fail("fetched a league it does not publish"),
    )
    monkeypatch.setitem(snap.SURFACES, "yahoo_injuries", surface)

    assert (
        snap.main(["yahoo_injuries", "-l", "nba", "cfb", "--out", str(tmp_path)]) == 0
    )
    out = capsys.readouterr().out
    assert "not published for ['nba', 'cfb']" in out
    assert "nothing written" in out


def test_build_output_is_publishable_end_to_end(tmp_path, monkeypatch):
    """``build``'s own return value feeds ``_publish``: the handoff the injuries stage
    once shipped broken (a key shape ``build`` never emitted, uploading nothing)."""
    import sportsdataverse.release as rel

    written, _ = _run(
        "espn_transactions",
        lambda *_: _espn_tx(_load("transactions_nfl.json"), TUE),
        tmp_path,
    )
    calls = []
    monkeypatch.setattr(
        rel, "gh_cli_release_tags", lambda repo: ["espn_nfl_transactions"]
    )
    monkeypatch.setattr(
        rel,
        "sportsdataverse_upload",
        lambda files, tag, repo=None, **kw: (
            calls.append((tag, sorted(f.name for f in files))) or True
        ),
    )
    assert inj._publish(tmp_path, written, "r/r", dry_run=False) == 0
    assert calls == [("espn_nfl_transactions", ["transactions_2026.parquet"])]


def test_release_notes_describe_the_tag_they_create():
    ledger = inj.release_notes("espn_nfl_transactions")
    assert "transaction ledger" in ledger and "`transaction_key`" in ledger
    assert "Yahoo" in inj.release_notes("yahoo_nfl_odds")
    assert "append-only ESPN snapshots" in inj.release_notes("espn_nfl_injuries")
