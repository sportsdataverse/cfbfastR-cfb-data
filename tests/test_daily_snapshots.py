"""Offline tests for ``python/daily_snapshots.py`` (transaction ledgers + snapshots).

Every frame here comes from a real capture (``tests/fixtures/daily_snapshots``, see its
README) run through the sdv-py parser the live fetch uses, so the producer is tested on
the exact columns and dtypes it will see. The network is replaced at the same seams the
injuries and depth-chart tests use: ``fetch`` and ``prior_reader`` into ``build``, and
``sportsdataverse.release`` for the publish. The parsers themselves are tested in sdv-py;
these tests own the producer's half -- the ledger dedupe and season routing, the append
and its same-day guard, the season asset, the empty-day skip, the per-league isolation,
partial-fetch visibility, the weekly cadence and the publish handoff.
"""

from __future__ import annotations

import copy
import dataclasses
import io
import json
import warnings
from datetime import date, timedelta
from pathlib import Path

import daily_snapshots as snap
import espn_depthcharts_daily_snapshot as depth
import espn_injuries_daily_snapshot as inj
import polars as pl
import pytest
import snapshot_gaps as gaps
from sportsdataverse.espn_snapshots import (
    parse_coaches_snapshot,
    parse_event_odds_snapshot,
    parse_futures_snapshot,
    parse_transactions_snapshot,
    parse_yahoo_injuries_snapshot,
    parse_yahoo_odds_snapshot,
    parse_yahoo_transactions_snapshot,
)

FIXTURES = Path(__file__).parent / "fixtures" / "daily_snapshots"
MON = date(2026, 12, 14)
TUE = date(2026, 12, 15)
WED = date(2026, 12, 16)
TX_ASSET = "espn_nfl_transactions/transactions_2026.parquet"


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


def _futures(as_of: date, season: int = 2026) -> pl.DataFrame:
    return parse_futures_snapshot(
        _load("season_futures_nfl.json"), league="nfl", season=season, as_of_date=as_of
    )


class _Store:
    """A release stand-in: ``read`` is the prior reader, ``publish`` files a build."""

    def __init__(self) -> None:
        self.assets: dict[tuple[str, str], pl.DataFrame] = {}
        self.reads: list[tuple[str, str]] = []

    def read(self, tag, asset, **_):
        self.reads.append((tag, asset))
        return self.assets.get((tag, asset))

    def publish(self, out: Path, written: dict[str, int]) -> None:
        for key in written:
            tag, _, asset = key.partition("/")
            self.assets[(tag, asset)] = pl.read_parquet(out / tag / asset)


def _run(surface: str, fetch, tmp_path, *, as_of=TUE, prior=None, **kw):
    """``build`` one surface (nfl by default) with a fixed fetch and optional prior."""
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
        "espn_team_power_index": (
            "espn_nfl_team_power_index",
            "team_power_index_2026.parquet",
            False,
        ),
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
        # every Yahoo asset is named by the ESPN season convention, never Yahoo's label
        assert surface.season_from_rows is not name.startswith("yahoo_")


def test_cadence_pacing_and_roster_choices():
    """College coaches are a $ref per coach (270-382 requests a league): weekly only.
    Yahoo's NFL team numbers skip 31 and 32 (BAL is 33, HOU 34)."""
    assert snap.SURFACES["espn_coaches"].weekly_leagues == ("cfb", "mbb", "wbb")
    assert all(
        not s.weekly_leagues for n, s in snap.SURFACES.items() if n != "espn_coaches"
    )
    teams = snap.YAHOO_TRANSACTION_TEAMS["nfl"]
    assert len(teams) == 32 and "nfl.t.31" not in teams and "nfl.t.34" in teams
    assert snap.LEAGUE_GAP_SECONDS >= 1.5
    assert snap.WEEKLY_CORE_DELAY >= 1.0
    assert snap.EVENT_ODDS_DAYS == 7


def test_college_coach_lists_are_paced_slower(monkeypatch):
    calls = []
    monkeypatch.setattr(
        snap, "espn_coaches_snapshot", lambda league, **kw: calls.append((league, kw))
    )
    snap._coaches("mbb", TUE)
    snap._coaches("nfl", TUE)
    assert calls == [
        ("mbb", {"as_of_date": TUE, "request_delay": snap.WEEKLY_CORE_DELAY}),
        (
            "nfl",
            {"as_of_date": TUE, "request_delay": None},
        ),  # the library's 0.5s default
    ]


@pytest.mark.parametrize("league", snap.ALL_LEAGUES)
def test_the_real_season_resolver_answers_for_every_league(league):
    """``current_season`` imports a module path per league; a wrong path would only
    surface in production, on the first season-less asset."""
    season = snap.current_season(league)
    assert isinstance(season, int) and 2020 < season < 2100


# --------------------------------------------------------------------- ledger


def test_ledger_keeps_the_newest_observation_of_each_key(tmp_path):
    day1 = _espn_tx(_nfl_tx_day_before(), MON)
    assert day1.height == 5
    store = _Store()

    written, failed, partial = _run(
        "espn_transactions",
        lambda *_: day1,
        tmp_path,
        as_of=MON,
        prior_reader=store.read,
    )
    assert (written, failed, partial) == ({TX_ASSET: 5}, [], [])
    store.publish(tmp_path, written)

    day2 = _espn_tx(_load("transactions_nfl.json"), TUE)
    written, _, _ = _run(
        "espn_transactions", lambda *_: day2, tmp_path, prior_reader=store.read
    )
    ledger = pl.read_parquet(tmp_path / TX_ASSET)

    assert written == {TX_ASSET: 6}
    assert ledger["transaction_key"].is_unique().all()
    chi = ledger.filter(pl.col("team_abbreviation") == "CHI")
    assert chi.height == 1  # the appended move did NOT mint a second row
    assert chi["as_of_date"][0] == TUE
    assert chi["description"][0].count("Signed") == 2  # the complete wording won
    first_key = day1.filter(pl.col("team_abbreviation") == "CHI")["transaction_key"][0]
    assert chi["transaction_key"][0] == first_key
    assert ledger.filter(pl.col("team_abbreviation") == "NE")[
        "as_of_date"
    ].to_list() == [TUE]
    assert ledger.schema == day2.schema


def test_transactions_read_back_to_the_last_collected_day_after_an_outage(tmp_path):
    """The cron missed days: the fetch is told the last day the ledger holds."""
    day1 = _espn_tx(_nfl_tx_day_before(), MON)
    today = _espn_tx(_load("transactions_nfl.json"), date(2026, 12, 20))
    for as_of, extra in ((TUE, ()), (MON, ()), (date(2026, 12, 20), (MON,))):
        calls = []
        _run(
            "espn_transactions",
            lambda *a, calls=calls: calls.append(a) or today,
            tmp_path,
            as_of=as_of,
            prior=day1,
        )
        assert calls == [("nfl", as_of, *extra)]
    # nothing published yet: no gap to fill
    calls = []
    _run("espn_transactions", lambda *a: calls.append(a) or today, tmp_path)
    assert calls == [("nfl", TUE, date(2026, 1, 1))]  # no ledger yet: the whole feed


def test_the_transactions_fetch_passes_since_date(monkeypatch):
    calls = []
    monkeypatch.setattr(
        snap, "espn_transactions_snapshot", lambda lg, **kw: calls.append((lg, kw))
    )
    snap.SURFACES["espn_transactions"].fetch("nfl", TUE)
    snap.SURFACES["espn_transactions"].fetch("nfl", TUE, MON)
    assert calls == [
        ("nfl", {"as_of_date": TUE, "since_date": None}),
        ("nfl", {"as_of_date": TUE, "since_date": MON}),
    ]


@pytest.mark.parametrize(
    ("surface", "wrapper", "args", "kwargs"),
    [
        ("espn_futures", "espn_futures_snapshot", ("nfl",), {}),
        ("espn_event_odds", "espn_event_odds_snapshot", ("nfl",), {"days": 7}),
        ("yahoo_injuries", "yahoo_injuries_snapshot", ("nfl",), {}),
        ("yahoo_odds", "yahoo_odds_snapshot", ("nfl",), {}),
        (
            "yahoo_transactions",
            "yahoo_transactions_snapshot",
            ("nfl", snap.YAHOO_TRANSACTION_TEAMS["nfl"]),
            {},
        ),
    ],
)
def test_each_surface_asks_the_library_for_the_whole_league(
    monkeypatch, surface, wrapper, args, kwargs
):
    calls = []
    monkeypatch.setattr(snap, wrapper, lambda *a, **kw: calls.append((a, kw)))
    snap.SURFACES[surface].fetch("nfl", TUE)
    assert calls == [(args, {"as_of_date": TUE, **kwargs})]


@pytest.mark.parametrize("season", [2025, 2026, 2027])
def test_the_gap_is_read_from_whichever_season_asset_exists(tmp_path, season):
    """The feed's label runs a year either side of the calendar: the 2027 NBA ledger is
    written in 2026, and on January 1 the newest NFL ledger is last year's."""
    store = _Store()
    name = f"transactions_{season}.parquet"
    store.assets[("espn_nfl_transactions", name)] = _espn_tx(_nfl_tx_day_before(), MON)
    calls = []
    later = date(2026, 12, 20)
    _run(
        "espn_transactions",
        lambda *a: calls.append(a) or _espn_tx(_load("transactions_nfl.json"), later),
        tmp_path,
        as_of=later,
        prior_reader=store.read,
    )
    assert calls == [("nfl", later, MON)]


def _pages(monkeypatch, *answers):
    """Serve the real transactions pager these answers, one per request; returns those left."""
    import sportsdataverse.espn_daily_snapshots as lib

    queue = list(answers)

    def get(*_a, **_k):
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(lib, "_get", get)
    monkeypatch.setattr(lib.time, "sleep", lambda _s: None)
    return queue


def _feed_page(index: int, count: int) -> dict:
    return {**_load("transactions_nfl.json"), "pageIndex": index, "pageCount": count}


def _dated(page: dict, day: date) -> dict:
    for row in page["transactions"]:
        row["date"] = f"{day}T08:00Z"
    return page


def test_a_page_that_fails_on_the_way_back_loses_no_days(tmp_path, monkeypatch):
    """Through the library's real pager. After an outage page 2 fails: writing page 1 would
    stamp today on the ledger, so the next run would see no gap and never read those days."""
    from sportsdataverse.errors import AssetFetchError

    fetch = snap.SURFACES["espn_transactions"].fetch
    page = _feed_page(1, 6)
    oldest = _espn_tx(page, TUE)["transaction_date"].min().date()
    last_held = oldest - timedelta(days=5)
    store = _Store()
    store.assets[("espn_nfl_transactions", "transactions_2026.parquet")] = _espn_tx(
        _nfl_tx_day_before(), last_held
    )
    _pages(monkeypatch, page, AssetFetchError("HTTP 502"))
    result = _run("espn_transactions", fetch, tmp_path, prior_reader=store.read)
    assert result == ({}, ["nfl"], [])

    calls = []
    _run(
        "espn_transactions",
        lambda *a: calls.append(a) or _espn_tx(page, WED),
        tmp_path,
        as_of=WED,
        prior_reader=store.read,
    )
    assert calls == [("nfl", WED, last_held)]


def test_a_feed_that_ran_out_is_written_and_reported(tmp_path, monkeypatch):
    """Nothing older exists to ask for, so waiting would block the ledger every day."""
    fetch = snap.SURFACES["espn_transactions"].fetch
    page = _feed_page(1, 1)
    store = _Store()
    store.assets[("espn_nfl_transactions", "transactions_2026.parquet")] = _espn_tx(
        _nfl_tx_day_before(), date(2026, 1, 2)
    )
    _pages(monkeypatch, page)
    written, failed, partial = _run(
        "espn_transactions", fetch, tmp_path, prior_reader=store.read
    )
    assert (list(written), failed, partial) == ([TX_ASSET], [], ["nfl"])


@pytest.mark.parametrize(
    ("as_of", "last_held", "page_count", "written"),
    [
        (date(2026, 12, 20), date(2026, 11, 1), 6, False),
        # over New Year too: written, January 1-5 would never be read
        (date(2026, 1, 8), date(2025, 12, 28), 6, False),
        (date(2026, 1, 8), date(2025, 12, 28), 2, True),  # the feed's own last page
    ],
)
def test_an_empty_page_before_the_last_is_a_short_read(
    tmp_path, monkeypatch, as_of, last_held, page_count, written
):
    page = _dated(_feed_page(1, page_count), as_of - timedelta(days=2))
    empty = {**_load("transactions_cfb.json"), "pageIndex": 2, "pageCount": page_count}
    answers = [page, empty]
    if last_held.year < as_of.year:  # the library then reads the year before, back to last_held
        answers.append(_dated(_feed_page(1, 6), last_held - timedelta(days=1)))
    left = _pages(monkeypatch, *answers)
    store = _Store()
    store.assets[("espn_nfl_transactions", f"transactions_{last_held.year}.parquet")] = (
        _espn_tx(_nfl_tx_day_before(), last_held)
    )
    fetch = snap.SURFACES["espn_transactions"].fetch
    done, failed, partial = _run(
        "espn_transactions", fetch, tmp_path, as_of=as_of, prior_reader=store.read
    )
    assert bool(done) is written
    assert (failed, partial) == (([], ["nfl"]) if written else (["nfl"], []))
    assert left == []


@pytest.mark.parametrize("readable", [True, False])
def test_missed_days_over_new_year_need_the_year_before(tmp_path, monkeypatch, readable):
    """The feed is filed by calendar year. With December's part unread, writing January's
    rows would stamp today on the ledger and late December would never be read again."""
    from sportsdataverse.errors import AssetFetchError

    as_of, last_held = date(2026, 1, 8), date(2025, 12, 28)
    january = _dated(_feed_page(1, 1), as_of - timedelta(days=2))
    december = _dated(_feed_page(1, 6), last_held - timedelta(days=1))
    left = _pages(
        monkeypatch, january, december if readable else AssetFetchError("HTTP 502")
    )
    store = _Store()
    store.assets[("espn_nfl_transactions", "transactions_2025.parquet")] = _espn_tx(
        _nfl_tx_day_before(), last_held
    )
    fetch = snap.SURFACES["espn_transactions"].fetch
    done, failed, partial = _run(
        "espn_transactions", fetch, tmp_path, as_of=as_of, prior_reader=store.read
    )
    assert bool(done) is readable
    assert (failed, partial) == (([], []) if readable else (["nfl"], []))
    assert left == []


def test_a_new_years_feed_without_rows_yet_is_a_quiet_day(tmp_path):
    empty = _today_tx().clear()
    for day, failed in ((1, []), (25, ["nfl"])):
        as_of = date(2027, 1, day)
        result = _run("espn_transactions", lambda *_: empty, tmp_path, as_of=as_of)
        assert result == ({}, failed, [])
    # Yahoo lists the whole season, so its page is never empty in January
    result = _run(
        "yahoo_transactions", lambda *_: empty, tmp_path, as_of=date(2027, 1, 1)
    )
    assert result == ({}, ["nfl"], [])


def test_an_unreadable_id_does_not_block_the_ledger(tmp_path):
    from sportsdataverse.errors import SchemaDriftWarning

    def fetch(*_):
        warnings.warn("id is not an integer", SchemaDriftWarning, stacklevel=1)
        return _today_tx()

    written, failed, partial = _run("espn_transactions", fetch, tmp_path)
    assert (list(written), failed, partial) == ([TX_ASSET], [], ["nfl"])


def test_ledger_is_a_union_rows_paged_off_the_feed_survive():
    full = _espn_tx(_load("transactions_nfl.json"), TUE)
    # the next day the feed lists only two of these entries (the rest paged past)
    paged = copy.deepcopy(_load("transactions_nfl.json"))
    paged["transactions"] = paged["transactions"][:2]
    day3 = _espn_tx(paged, WED)

    ledger = snap.merge_ledger(
        full, day3, "transaction_key", ["transaction_date", "team_id"]
    )

    assert ledger.height == 6
    seen = dict(zip(ledger["team_abbreviation"], ledger["as_of_date"], strict=True))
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


def test_ledger_tiebreak_inside_one_fetch_prefers_the_longer_entry(tmp_path):
    """Two pages read mid-append can list one (date, team) entry twice with different
    wording; the library dedupes on (key, description), so both reach the producer."""
    both = pl.concat(
        [
            _espn_tx(_nfl_tx_day_before(), TUE),
            _espn_tx(_load("transactions_nfl.json"), TUE),
        ]
    )
    assert both.height == 11
    _run("espn_transactions", lambda *_: both, tmp_path)
    ledger = pl.read_parquet(tmp_path / TX_ASSET)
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


def test_ledger_season_flip_updates_the_old_asset_instead_of_copying(tmp_path):
    """The feed's season label flips while page 1 still lists last season's entries.

    Derived from the real capture: day 2 is the same page re-labelled 2027, plus one
    entry re-dated a day later (a genuinely new event filed under the new season).
    """
    store = _Store()
    written, _, _ = _run(
        "espn_transactions",
        lambda *_: _espn_tx(_nfl_tx_day_before(), MON),
        tmp_path,
        as_of=MON,
        prior_reader=store.read,
    )
    store.publish(tmp_path, written)

    flipped = copy.deepcopy(_load("transactions_nfl.json"))
    flipped["season"]["year"] = 2027
    new_event = copy.deepcopy(flipped["transactions"][1])  # DET
    new_event["date"] = "2026-12-15T08:00Z"
    flipped["transactions"].append(new_event)

    written, failed, _ = _run(
        "espn_transactions",
        lambda *_: _espn_tx(flipped, TUE),
        tmp_path,
        prior_reader=store.read,
    )
    assert failed == []
    assert (
        written
        == {
            TX_ASSET: 5,  # the 5 known keys, updated in place (CHI's full wording, as_of TUE)
            "espn_nfl_transactions/transactions_2027.parquet": 2,  # NE + the new DET event
        }
    )
    old = pl.read_parquet(tmp_path / TX_ASSET)
    new = pl.read_parquet(
        tmp_path / "espn_nfl_transactions" / "transactions_2027.parquet"
    )
    assert set(old["transaction_key"]).isdisjoint(set(new["transaction_key"]))
    assert old["as_of_date"].unique().to_list() == [TUE]
    # relabelled with the season of the asset that holds the key
    assert old["season"].unique().to_list() == [2026]
    assert new["season"].unique().to_list() == [2027]
    assert sorted(new["team_abbreviation"]) == ["DET", "NE"]


def test_yahoo_ledger_dedupes_the_whole_season_page_and_survives_the_resolver_flip(
    tmp_path,
):
    """Yahoo's team page lists the whole season every day; the ledger must not grow,
    and the September flip of ``most_recent_nfl_season`` must not copy the page."""
    payload = _load("shangrila_team_transactions_nfl_22.json")
    store = _Store()

    def day(as_of):
        return parse_yahoo_transactions_snapshot(
            payload, league="nfl", as_of_date=as_of
        )

    written, _, _ = _run(
        "yahoo_transactions",
        lambda *_: day(MON),
        tmp_path,
        as_of=MON,
        prior_reader=store.read,
        season_resolver={"nfl": 2026}.__getitem__,
    )
    store.publish(tmp_path, written)
    written, failed, _ = _run(
        "yahoo_transactions",
        lambda *_: day(TUE),
        tmp_path,
        prior_reader=store.read,
        season_resolver={"nfl": 2027}.__getitem__,  # the resolver flipped overnight
    )

    assert (written, failed) == (
        {"yahoo_nfl_transactions/transactions_2026.parquet": 5},
        [],
    )
    ledger = pl.read_parquet(
        tmp_path / "yahoo_nfl_transactions" / "transactions_2026.parquet"
    )
    assert ledger["as_of_date"].unique().to_list() == [TUE]
    assert ledger["transaction_key"].is_unique().all()
    assert "season" not in ledger.columns and snap._ASSET_SEASON not in ledger.columns
    assert ledger["espn_team_id"].unique().to_list() == [22]


def test_an_empty_ledger_feed_is_a_failure_not_a_quiet_day(tmp_path):
    """A live transactions feed always lists something; zero rows means a malformed
    200, and must not pass as 'nothing happened'."""
    empty = _espn_tx(_load("transactions_cfb.json"), TUE)  # real: count 0, no list
    assert empty.is_empty()
    written, failed, _ = _run("espn_transactions", lambda *_: empty, tmp_path)
    assert (written, failed) == ({}, ["nfl"])
    assert not list(tmp_path.rglob("*.parquet"))


# --------------------------------------------------------------------- append


def test_futures_append_by_as_of_date_and_same_day_rerun_replaces(tmp_path):
    rows = _futures(MON).height
    assert rows == 8  # 2 markets x 4 books
    path = tmp_path / "espn_nfl_futures" / "futures_2026.parquet"
    _run("espn_futures", lambda *_: _futures(MON), tmp_path, as_of=MON)
    prior = pl.read_parquet(path)

    written, _, _ = _run(
        "espn_futures", lambda *_: _futures(TUE), tmp_path, prior=prior
    )
    history = pl.read_parquet(path)
    assert written == {"espn_nfl_futures/futures_2026.parquet": 2 * rows}
    counts = history["as_of_date"].value_counts().sort("as_of_date")["count"].to_list()
    assert counts == [rows, rows]

    _run("espn_futures", lambda *_: _futures(TUE), tmp_path, prior=history)
    assert pl.read_parquet(path).equals(history)


def test_a_smaller_same_day_rerun_keeps_the_published_day(tmp_path):
    """A partial re-fetch (re-run failed jobs re-runs every surface) must not overwrite
    the complete morning snapshot, which can never be re-taken."""
    sort = list(snap.SURFACES["espn_futures"].sort_keys)
    prior = inj.append_snapshot(
        inj.append_snapshot(None, _futures(MON), sort), _futures(TUE), sort
    )
    assert prior.height == 16  # Monday and Tuesday, 8 rows each
    smaller = _futures(TUE).head(3)

    written, failed, _ = _run("espn_futures", lambda *_: smaller, tmp_path, prior=prior)
    assert (written, failed) == ({}, [])
    assert not list(tmp_path.rglob("*.parquet"))

    # an equal re-run still replaces the day (the injuries contract): the guard
    # compares against the day's 8 rows, not the asset's 16
    written, _, _ = _run(
        "espn_futures", lambda *_: _futures(TUE), tmp_path, prior=prior
    )
    assert written == {"espn_nfl_futures/futures_2026.parquet": 16}


def test_rows_spanning_two_seasons_write_two_assets(tmp_path):
    two = pl.concat([_futures(TUE, 2026), _futures(TUE, 2027)])
    written, failed, _ = _run("espn_futures", lambda *_: two, tmp_path)
    assert failed == []
    assert written == {
        "espn_nfl_futures/futures_2026.parquet": 8,
        "espn_nfl_futures/futures_2027.parquet": 8,
    }


def test_a_null_feed_season_falls_back_to_the_resolver(tmp_path):
    """Derived from the real capture with its ``season`` block removed for some rows:
    the parser then emits a null season, and the asset must still get a real name."""
    no_season = copy.deepcopy(_load("transactions_nfl.json"))
    del no_season["season"]
    frame = pl.concat(
        [
            _espn_tx(_load("transactions_nfl.json"), TUE).head(3),
            _espn_tx(no_season, TUE).tail(3),
        ]
    )
    assert frame["season"].null_count() == 3

    tagged = snap.with_asset_season(frame, "nfl", {"nfl": 2025}.__getitem__)
    assert tagged[snap._ASSET_SEASON].to_list() == [2026] * 3 + [2025] * 3
    written, _, _ = _run(
        "espn_transactions",
        lambda *_: frame,
        tmp_path,
        season_resolver={"nfl": 2025}.__getitem__,
    )
    assert written == {
        "espn_nfl_transactions/transactions_2025.parquet": 3,
        TX_ASSET: 3,
    }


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

    written, failed, _ = _run(
        "espn_event_odds",
        lambda league, _as_of: frames[league],
        tmp_path,
        leagues=["nfl", "nba"],
        season_resolver=resolver,
    )
    assert failed == [] and asked == ["nfl", "nba"]
    assert frames["nfl"].height == 1 and frames["nba"].height == 2
    assert written == {
        "espn_nfl_event_odds/event_odds_2026.parquet": 1,
        "espn_nba_event_odds/event_odds_2027.parquet": 2,
    }
    on_disk = pl.read_parquet(
        tmp_path / "espn_nba_event_odds" / "event_odds_2027.parquet"
    )
    assert on_disk.schema == frames["nba"].schema


def test_yahoo_odds_ignore_yahoos_own_season_label(tmp_path):
    frame = parse_yahoo_odds_snapshot(
        _load("shangrila_playbook_league_odds_nfl.json"), league="nfl", as_of_date=TUE
    )
    assert frame.height and frame["season"].null_count() == 0
    written, _, _ = _run(
        "yahoo_odds",
        lambda *_: frame,
        tmp_path,
        season_resolver={"nfl": 2031}.__getitem__,
    )
    assert list(written) == ["yahoo_nfl_odds/odds_2031.parquet"]


def test_yahoo_injuries_append_two_days(tmp_path):
    def day(as_of):
        return parse_yahoo_injuries_snapshot(
            _load("shangrila_league_injuries_nfl.json"), league="nfl", as_of_date=as_of
        )

    assert day(MON).height == 6  # 2 teams x 3 players
    resolver = {"nfl": 2026}.__getitem__
    store = _Store()
    written, _, _ = _run(
        "yahoo_injuries",
        lambda *_: day(MON),
        tmp_path,
        as_of=MON,
        prior_reader=store.read,
        season_resolver=resolver,
    )
    store.publish(tmp_path, written)
    written, _, _ = _run(
        "yahoo_injuries",
        lambda *_: day(TUE),
        tmp_path,
        prior_reader=store.read,
        season_resolver=resolver,
    )
    assert written == {"yahoo_nfl_injuries/injuries_2026.parquet": 12}
    history = pl.read_parquet(tmp_path / "yahoo_nfl_injuries" / "injuries_2026.parquet")
    assert sorted(history["as_of_date"].unique().to_list()) == [MON, TUE]


# --------------------------------------------------------------------- skips, failures, cadence


@pytest.mark.parametrize(
    ("surface", "frame"),
    [
        (
            "espn_futures",
            lambda: parse_futures_snapshot(
                _load("season_futures_wbb.json"),
                league="nfl",
                season=2027,
                as_of_date=TUE,
            ),
        ),
        (
            "espn_event_odds",
            lambda: parse_event_odds_snapshot(
                _load("scoreboard_odds_nfl_final.json"), league="nfl", as_of_date=TUE
            ),
        ),
    ],
)
def test_an_empty_snapshot_day_is_never_written(tmp_path, surface, frame):
    """Real empty answers -- WBB futures with no markets, an NFL scoreboard of finals that
    carry no odds -- are a warning, not a failure, and never reach a release asset."""
    empty = frame()
    assert empty.is_empty()
    store = _Store()
    written, failed, _ = _run(
        surface, lambda *_: empty, tmp_path, prior_reader=store.read
    )
    assert (written, failed) == ({}, [])
    assert store.reads == []  # an empty day does not even read the prior asset
    assert not list(tmp_path.rglob("*.parquet"))


def test_an_empty_day_with_a_warning_is_partial(tmp_path):
    def fetch(*_):
        warnings.warn("espn_futures_snapshot: 2 of 2 fetches failed", stacklevel=1)
        return _futures(TUE).clear()

    assert _run("espn_futures", fetch, tmp_path) == ({}, [], ["nfl"])


@pytest.mark.parametrize(("as_of", "failed"), [(TUE, ["nfl"]), (date(2026, 5, 4), [])])
def test_no_yahoo_injuries_in_season_is_a_failure(tmp_path, as_of, failed):
    """Yahoo answers a broken query with HTTP 200 and ``data: null``."""
    empty = parse_yahoo_injuries_snapshot(
        _load("shangrila_league_injuries_nfl.json"), league="nfl", as_of_date=as_of
    ).clear()
    result = _run("yahoo_injuries", lambda *_: empty, tmp_path, as_of=as_of)
    assert result == ({}, failed, [])


def test_one_failing_league_never_costs_the_others(tmp_path):
    frame = _futures(TUE)

    def fetch(league, _as_of):
        if league == "nba":
            raise ValueError("HTTP 400")  # the library raises 400s as ValueError
        return frame.with_columns(pl.lit(league).alias("league"))

    def prior_reader(tag, asset, **_):
        if tag == "espn_mlb_futures":
            raise RuntimeError(
                "HTTP 502 reading the prior asset"
            )  # never write without it

    written, failed, _ = _run(
        "espn_futures",
        fetch,
        tmp_path,
        leagues=["nba", "mlb", "nfl"],
        prior_reader=prior_reader,
    )
    assert failed == ["nba", "mlb"]
    assert list(written) == ["espn_nfl_futures/futures_2026.parquet"]
    assert [p.parent.name for p in tmp_path.rglob("*.parquet")] == ["espn_nfl_futures"]


def test_a_partial_fetch_is_written_and_reported(tmp_path):
    """The library keeps what it fetched and warns about the rest; the rows are kept
    (a day cannot be re-taken) but the league is named so the step can fail."""

    def fetch(league, _as_of):
        warnings.warn(
            "espn_coaches_snapshot(nfl): 1 of 33 fetches failed", stacklevel=1
        )
        return parse_coaches_snapshot(
            [_load("season_coach_nfl.json")], league="nfl", season=2026, as_of_date=TUE
        )

    written, failed, partial = _run("espn_coaches", fetch, tmp_path)
    assert (list(written), failed, partial) == (
        ["espn_nfl_coaches/coaches_2026.parquet"],
        [],
        ["nfl"],
    )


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

    written, _, _ = _run(
        "espn_coaches", fetch, tmp_path, leagues=["nfl", "mbb"]
    )  # Tuesday
    assert calls == ["nfl"]
    assert list(written) == ["espn_nfl_coaches/coaches_2026.parquet"]

    calls.clear()
    written, _, _ = _run(
        "espn_coaches", fetch, tmp_path, as_of=MON, leagues=["nfl", "mbb"]
    )
    assert calls == ["nfl", "mbb"]
    assert "espn_mbb_coaches/coaches_2027.parquet" in written

    calls.clear()
    _run("espn_coaches", fetch, tmp_path, leagues=["mbb"], force_weekly=True)
    assert calls == ["mbb"]


def test_leagues_are_paced_apart(tmp_path):
    frame = _futures(TUE)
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


def _patch_surface(monkeypatch, name, fetch):
    surface = dataclasses.replace(snap.SURFACES[name], fetch=fetch)
    monkeypatch.setitem(snap.SURFACES, name, surface)
    monkeypatch.setattr(snap, "read_prior", _no_prior)
    monkeypatch.setattr(snap.time, "sleep", lambda _s: None)


def _today_tx(*_):
    return _espn_tx(_load("transactions_nfl.json"), TUE)


def test_publish_is_opt_in(tmp_path, monkeypatch, capsys):
    _patch_surface(monkeypatch, "espn_transactions", _today_tx)
    monkeypatch.setattr(
        snap, "_publish", lambda *a, **k: pytest.fail("published without --publish")
    )

    assert snap.main(["espn_transactions", "-l", "nfl", "--out", str(tmp_path)]) == 0
    assert f"{TX_ASSET}: 6 rows" in capsys.readouterr().out


def test_dry_run_uploads_nothing_and_creates_no_release(tmp_path, monkeypatch, capsys):
    import sportsdataverse.release as rel

    _patch_surface(monkeypatch, "espn_transactions", _today_tx)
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


def _record_uploads(monkeypatch, tags):
    import sportsdataverse.release as rel

    uploads = []
    monkeypatch.setattr(rel, "gh_cli_release_tags", lambda repo: list(tags))
    monkeypatch.setattr(
        rel,
        "sportsdataverse_upload",
        lambda files, tag, repo=None, **kw: (
            uploads.append((tag, sorted(f.name for f in files))) or True
        ),
    )
    return uploads


def test_a_failed_league_fails_the_step_after_the_rest_publish(
    tmp_path, monkeypatch, capsys
):
    def fetch(league, _as_of, _since=None):
        if league == "nhl":
            raise RuntimeError("boom")
        return _today_tx().with_columns(pl.lit(league).alias("league"))

    _patch_surface(monkeypatch, "espn_transactions", fetch)
    uploads = _record_uploads(monkeypatch, ["espn_nfl_transactions"])

    rc = snap.main(
        ["espn_transactions", "-l", "nhl", "nfl", "--out", str(tmp_path), "--publish"]
    )
    assert rc == 1
    assert uploads == [("espn_nfl_transactions", ["transactions_2026.parquet"])]
    assert "FAILED for ['nhl']" in capsys.readouterr().out


def test_a_partial_league_publishes_and_fails_the_step(tmp_path, monkeypatch, capsys):
    def fetch(*_):
        warnings.warn("espn_futures_snapshot: 1 of 2 fetches failed", stacklevel=1)
        return _futures(TUE)

    _patch_surface(monkeypatch, "espn_futures", fetch)
    uploads = _record_uploads(monkeypatch, ["espn_nfl_futures"])

    rc = snap.main(["espn_futures", "-l", "nfl", "--out", str(tmp_path), "--publish"])
    assert rc == 1
    assert uploads == [("espn_nfl_futures", ["futures_2026.parquet"])]
    assert "PARTIAL for ['nfl']" in capsys.readouterr().out


def test_a_failed_upload_fails_the_step(tmp_path, monkeypatch):
    import sportsdataverse.release as rel

    _patch_surface(monkeypatch, "espn_transactions", _today_tx)
    _record_uploads(monkeypatch, ["espn_nfl_transactions"])
    monkeypatch.setattr(rel, "sportsdataverse_upload", lambda *a, **k: False)
    argv = ["espn_transactions", "-l", "nfl", "--out", str(tmp_path), "--publish"]
    assert snap.main(argv) == 1


def test_naming_a_weekly_league_runs_it_any_day(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        snap, "build", lambda *a, **kw: (seen.update(kw) or {}, [], [])
    )
    snap.main(["espn_coaches", "-l", "mbb", "--out", str(tmp_path)])
    assert seen["force_weekly"] is True
    snap.main(["espn_coaches", "--out", str(tmp_path)])
    assert seen["force_weekly"] is False


def test_leagues_a_surface_does_not_publish_are_skipped(tmp_path, monkeypatch, capsys):
    _patch_surface(
        monkeypatch,
        "yahoo_injuries",
        lambda *_: pytest.fail("fetched a league it does not publish"),
    )

    assert (
        snap.main(["yahoo_injuries", "-l", "nba", "cfb", "--out", str(tmp_path)]) == 0
    )
    out = capsys.readouterr().out
    assert "not published for ['nba', 'cfb']" in out
    assert "nothing written" in out


def test_depth_charts_skip_a_league_espn_publishes_none_for(
    tmp_path, monkeypatch, caplog
):
    """The workflow passes one ``leagues`` input to every step; a league with no depth
    chart must be skipped there, not exit 2 and turn the job red."""
    monkeypatch.setattr(depth, "fetch_league", lambda *_: pytest.fail("fetched wnba"))
    with caplog.at_level("INFO"):
        assert depth.main(["-l", "wnba", "--out", str(tmp_path)]) == 0
    assert "league=wnba -- ESPN publishes none" in caplog.text


def test_build_output_is_publishable_end_to_end(tmp_path, monkeypatch):
    """``build``'s own return value feeds ``_publish``: the handoff the injuries stage
    once shipped broken (a key shape ``build`` never emitted, uploading nothing)."""
    written, _, _ = _run("espn_transactions", _today_tx, tmp_path)
    uploads = _record_uploads(monkeypatch, ["espn_nfl_transactions"])
    assert inj._publish(tmp_path, written, "r/r", dry_run=False) == 0
    assert uploads == [("espn_nfl_transactions", ["transactions_2026.parquet"])]


def test_release_notes_describe_the_tag_they_create():
    ledger = inj.release_notes("espn_nfl_transactions")
    assert "transaction ledger" in ledger and "`transaction_key`" in ledger
    assert "Yahoo" in inj.release_notes("yahoo_nfl_odds")
    assert "append-only ESPN snapshots" in inj.release_notes("espn_nfl_injuries")


def test_one_run_writing_one_asset_twice_builds_on_its_own_first_write(tmp_path):
    """Rows that fall back to the resolver's season (S-1) and rows filed under S whose
    keys S-1 already holds both land in the S-1 asset in ONE run. The second write must
    build on the first, never on the stale release copy.

    Derived from the real capture: CHI and DET as Monday's 2026 asset; GB with its
    season block removed (the resolver says 2026); DET and IND re-labelled 2027.
    """
    store = _Store()
    monday = copy.deepcopy(_load("transactions_nfl.json"))
    monday["transactions"] = monday["transactions"][:2]  # CHI, DET
    written, _, _ = _run(
        "espn_transactions",
        lambda *_: _espn_tx(monday, MON),
        tmp_path,
        as_of=MON,
        prior_reader=store.read,
    )
    store.publish(tmp_path, written)

    no_season = copy.deepcopy(_load("transactions_nfl.json"))
    del no_season["season"]
    no_season["transactions"] = no_season["transactions"][2:3]  # GB
    relabelled = copy.deepcopy(_load("transactions_nfl.json"))
    relabelled["season"]["year"] = 2027
    rows = relabelled["transactions"]
    relabelled["transactions"] = [rows[1], rows[3]]  # DET, IND
    today = pl.concat([_espn_tx(no_season, TUE), _espn_tx(relabelled, TUE)])

    written, failed, _ = _run(
        "espn_transactions",
        lambda *_: today,
        tmp_path,
        prior_reader=store.read,
        season_resolver={"nfl": 2026}.__getitem__,
    )
    assert failed == []
    old = pl.read_parquet(tmp_path / TX_ASSET)
    new = pl.read_parquet(
        tmp_path / "espn_nfl_transactions" / "transactions_2027.parquet"
    )
    assert sorted(old["team_abbreviation"]) == ["CHI", "DET", "GB"]  # GB survived
    assert sorted(new["team_abbreviation"]) == ["IND"]
    assert written == {
        TX_ASSET: 3,
        "espn_nfl_transactions/transactions_2027.parquet": 1,
    }


def test_only_library_user_warnings_mark_a_league_partial(tmp_path):
    def fetch(*_):
        warnings.warn("polars internals", DeprecationWarning, stacklevel=1)
        return _futures(TUE)

    written, failed, partial = _run("espn_futures", fetch, tmp_path)
    assert (len(written), failed, partial) == (1, [], [])


def test_a_smaller_merged_rerun_is_still_written(tmp_path):
    """The re-run lists fewer rows for one future and finds one the morning missed: the
    merged day is smaller than the held one and still the better one."""
    full = _futures(TUE)
    first, *_, last = full["future_id"].unique(maintain_order=True).to_list()
    sort = list(snap.SURFACES["espn_futures"].sort_keys)
    held = full.filter(pl.col("future_id") != last)
    prior = inj.append_snapshot(None, pl.concat([held] * 3), sort)
    again = full.filter(pl.col("future_id").is_in([first, last]))

    def fetch(*_):
        warnings.warn("espn_futures_snapshot: 1 of 2 fetches failed", stacklevel=1)
        return again

    written, failed, partial = _run("espn_futures", fetch, tmp_path, prior=prior)
    ((key, rows),) = written.items()
    assert rows < prior.height and (failed, partial) == ([], ["nfl"])
    got = pl.read_parquet(tmp_path / key)
    assert set(got["future_id"]) == set(full["future_id"])
    assert got.filter(pl.col("future_id") == last).height


def test_a_partial_coach_rerun_keeps_a_team_s_other_coach(tmp_path):
    """The library drops single coaches, so two on one team must not stand in for each other."""
    one = parse_coaches_snapshot(
        [_load("season_coach_nfl.json")], league="nfl", season=2026, as_of_date=TUE
    )
    other = one.with_columns(pl.col("coach_id") + 1)
    assert one.schema["coach_id"] == pl.Int64 and one["team_id"][0] == other["team_id"][0]

    def fetch(*_):
        warnings.warn("espn_coaches_snapshot(nfl): 1 of 2 failed", stacklevel=1)
        return other

    written, _, partial = _run("espn_coaches", fetch, tmp_path, prior=one)
    assert (list(written.values()), partial) == ([2], ["nfl"])


@pytest.mark.parametrize("name", [n for n, s in snap.SURFACES.items() if s.entity])
def test_every_append_surface_names_a_real_entity_column(name):
    assert snap.SURFACES[name].ledger_key is None
    assert snap.SURFACES[name].entity in snap.SURFACES[name].sort_keys


def test_a_partial_rerun_keeps_the_held_rows_it_missed(tmp_path):
    """Each run missed a different future; row counts cannot say which day is fuller."""
    full = _futures(TUE)
    first, *rest = full["future_id"].unique(maintain_order=True).to_list()
    assert rest
    sort = list(snap.SURFACES["espn_futures"].sort_keys)
    missed_last = full.filter(pl.col("future_id") != rest[-1])
    prior = inj.append_snapshot(None, missed_last, sort)

    def fetch(*_):
        warnings.warn("espn_futures_snapshot: 1 of 2 fetches failed", stacklevel=1)
        return full.filter(pl.col("future_id") != first)

    written, failed, partial = _run("espn_futures", fetch, tmp_path, prior=prior)
    key = "espn_nfl_futures/futures_2026.parquet"
    assert (written, failed, partial) == ({key: full.height}, [], ["nfl"])
    got = pl.read_parquet(tmp_path / key)
    assert got.equals(inj.append_snapshot(None, full, sort))


def test_a_larger_partial_rerun_repairs_a_truncated_day(tmp_path):
    """One coach came through this morning; the re-run misses one of the rest."""
    sort = list(snap.SURFACES["espn_futures"].sort_keys)
    prior = inj.append_snapshot(None, _futures(TUE).head(1), sort)

    def fetch(*_):
        warnings.warn("espn_futures_snapshot: 1 of 2 fetches failed", stacklevel=1)
        return _futures(TUE)

    written, failed, partial = _run("espn_futures", fetch, tmp_path, prior=prior)
    key = "espn_nfl_futures/futures_2026.parquet"
    assert (written, failed, partial) == ({key: _futures(TUE).height}, [], ["nfl"])


@pytest.mark.parametrize("held", [[], [1], [1, 2, 3], [2, 3]])
def test_depth_charts_missing_teams_fail_the_step_and_keep_the_held_ones(
    tmp_path, monkeypatch, held
):
    def frame(teams):
        return pl.DataFrame(
            {"season": 2026, "as_of_date": TUE, "team_id": teams},
            schema={"season": pl.Int64, "as_of_date": pl.Date, "team_id": pl.Int64},
        )

    def fetch(*_):
        warnings.warn("espn_depthcharts_snapshot: 1 of 3 fetches failed", stacklevel=1)
        return frame([2, 3, 4, 5])

    monkeypatch.setattr(depth, "cast_ids", lambda f: f)
    monkeypatch.setattr(depth, "SORT_KEYS", ["as_of_date", "team_id"])
    failed: list[str] = []
    depth.build(
        ["nfl"],
        tmp_path,
        as_of=TUE,
        fetch=fetch,
        prior_reader=lambda *_a, **_k: frame(held),
        failed=failed,
    )
    assert failed == ["nfl"]
    out = pl.read_parquet(tmp_path / "espn_nfl_depthcharts" / "depthcharts_2026.parquet")
    assert out["team_id"].to_list() == sorted({*held, 2, 3, 4, 5})


@pytest.mark.parametrize("stage", [inj, depth])
def test_a_league_the_older_stages_lose_fails_the_step(tmp_path, monkeypatch, stage):
    """Neither a failed fetch nor an unreadable prior asset may end green, and one league's
    prior read must not stop the others."""
    frame = pl.DataFrame({"season": [2026], "as_of_date": [TUE], "team_id": [1]})
    monkeypatch.setattr(stage, "athlete_id_coverage", lambda _f: 1.0)
    if stage is inj:
        monkeypatch.setattr(inj, "explode", lambda *_: frame)
        monkeypatch.setattr(inj, "fetch_league", lambda league: {})
    else:
        monkeypatch.setattr(depth, "cast_ids", lambda f: f)
        monkeypatch.setattr(depth, "fetch_league", lambda league, _a: frame)

    def prior(tag, *_a, **_k):
        if "_nfl_" in tag:
            raise RuntimeError("HTTP 502 reading the prior asset")

    monkeypatch.setattr(stage, "read_prior", prior)
    monkeypatch.setattr(stage, "append_snapshot", lambda _p, today, *_s: today)
    assert stage.main(["-l", "nfl", "nba", "--out", str(tmp_path)]) == 1
    assert [p.parent.name.split("_")[1] for p in tmp_path.rglob("*.parquet")] == ["nba"]
    assert stage.main(["-l", "nba", "--out", str(tmp_path)]) == 0


# --- snapshot_gaps.py: the job summary's missing-day report ---------------------------


def _held(out: Path, tag: str, *days: date, asset: str = "x_2026.parquet") -> None:
    (out / tag).mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"as_of_date": list(days)}, schema={"as_of_date": pl.Date}).write_parquet(out / tag / asset)


def test_a_skipped_day_is_named_in_the_next_runs_summary(tmp_path, monkeypatch, capsys):
    out, summary = tmp_path / "out", tmp_path / "summary.md"
    _held(out, "espn_nfl_injuries", date(2026, 12, 8), date(2026, 12, 10), date(2026, 12, 13), WED)
    _held(out, "espn_nba_injuries", TUE, WED)
    summary.write_text("an earlier step\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    assert gaps.main([str(out)]) == 0

    text = summary.read_text(encoding="utf-8")
    assert text.startswith("an earlier step\n")
    new, earlier = text.split("<details>")
    assert "**2026-12-14 to 2026-12-15 (UTC) missing from 1 of 2 files.**" in new
    assert "espn_nfl_injuries/x_2026.parquet" in new and "espn_nba" not in text
    assert "- 2026-12-09, 2026-12-11 to 2026-12-12: `espn_nfl_injuries/x_2026.parquet`" in earlier
    assert "::warning title=Missing snapshot day::2026-12-14 to 2026-12-15 (UTC)" in capsys.readouterr().out


def test_no_gap_is_said_plainly_and_warns_nothing(tmp_path):
    _held(tmp_path, "espn_nfl_futures", TUE, WED)
    _held(tmp_path, "espn_nfl_event_odds", TUE, WED)
    assert gaps.report(tmp_path)[1] == []
    assert "No new gap in the 2 files built by this run." in gaps.report(tmp_path)[0]
    assert "nothing to check" in gaps.report(tmp_path / "absent")[0]


def test_weekly_files_owe_mondays_only_and_ledgers_owe_nothing(tmp_path):
    _held(tmp_path, "espn_cfb_coaches", date(2026, 11, 30), MON)
    for ledger in ("espn_nfl_transactions", "espn_mlb_transactions", "yahoo_nfl_transactions"):
        _held(tmp_path, ledger, date(2026, 12, 1), WED)
    text, new = gaps.report(tmp_path)
    assert new == ["2026-12-07 (UTC) missing from 1 of 1 files"]
    assert "transactions" not in text


def test_the_schedule_leaves_a_day_of_delay_and_the_report_runs_last():
    """13:00 UTC lost a day whenever GitHub started the run over 11 hours late."""
    import yaml

    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "espn_daily_snapshots.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    (cron,) = workflow[True]["schedule"]  # YAML 1.1 reads the key `on` as True
    minute, hour = cron["cron"].split()[:2]
    assert hour == "0" and 5 < int(minute) < 60
    assert cron["cron"].split()[2:] == ["*", "*", "*"]
    # a run waiting behind another is neither cancelled nor dropped
    assert workflow["concurrency"]["cancel-in-progress"] is False
    assert workflow["concurrency"]["queue"] == "max"
    job = workflow["jobs"]["snapshots"]
    last = job["steps"][-1]
    assert last["run"].endswith("python snapshot_gaps.py out") and last["if"] == "always()"
    # every stage writes under out/ in the working directory the report reads from
    assert job["defaults"]["run"]["working-directory"] == "python"
    for parser in (snap._parser(), inj._parser(), depth._parser()):
        assert parser.get_default("out").startswith("out/")


@pytest.mark.parametrize("stage", [inj, depth])
def test_a_smaller_same_day_read_drops_nobody_already_listed(tmp_path, monkeypatch, stage):
    """2026-12-16: the second NHL read left out 14 players still on injured reserve."""

    per_team = 4 if stage is inj else 1  # injuries keep players, depth charts whole teams

    def rows(n: int, day: date, name: str) -> pl.DataFrame:
        frame = pl.DataFrame({"as_of_date": [day] * n, "athlete_id": range(n), "team_id": [i // per_team for i in range(n)]})
        frame = frame.with_columns(season=2026, league=pl.lit("nfl"), athlete_display_name=pl.lit(name))
        missing = [pl.lit(None).alias(c) for c in stage.SCHEMA if c not in frame.columns]
        return frame.with_columns(missing).cast(stage.SCHEMA).select(list(stage.SCHEMA))

    monkeypatch.setattr(inj, "explode", lambda payload, league, as_of: payload)
    failed: list[str] = []
    written = stage.build(
        ["nfl"],
        tmp_path,
        as_of=WED,
        fetch=lambda *_: rows(3, WED, "later"),
        prior_reader=lambda *a, **k: pl.concat([rows(9, TUE, "old"), rows(8, WED, "first")]),
        failed=failed,
    )
    assert list(written.values()) == [17] and not failed
    day = pl.read_parquet(tmp_path / next(iter(written))).filter(pl.col("as_of_date") == WED)
    assert day.sort("athlete_id")["athlete_display_name"].to_list() == ["later"] * 3 + ["first"] * 5


def test_the_report_survives_a_bad_file_and_flags_a_lost_history(tmp_path):
    _held(tmp_path, "espn_nba_injuries", date(2026, 12, 14), None, WED)
    _held(tmp_path, "espn_nfl_injuries", WED)
    _held(tmp_path, "espn_mlb_injuries")
    (tmp_path / "espn_mlb_injuries" / "x_2026.parquet").write_bytes(b"cut short")
    text, warn = gaps.report(tmp_path)
    assert warn[0] == "2026-12-15 (UTC) missing from 1 of 3 files"
    assert warn[1].startswith("could not read espn_mlb_injuries/x_2026.parquet")
    assert warn[2].startswith("1 files hold one day only")
    assert "one day only" in text and "- `espn_nfl_injuries/x_2026.parquet`" in text


@pytest.mark.parametrize(
    ("name", "state"), [("espn_event_odds", ("pre", "in")), ("yahoo_odds", ("PREGAME", "IN_PROGRESS"))]
)
def test_a_same_day_odds_rerun_keeps_games_it_no_longer_lists_pregame(tmp_path, name, state):
    """The slate moves on during the day: 1 started, 2 dropped off, 3 still to play, 4 new,
    5 new and already under way, 6 lost one of its two markets."""
    surface = snap.SURFACES[name]
    before, under_way = state

    def rows(day: date, line: float, games: dict[int, str]) -> pl.DataFrame:
        frame = pl.DataFrame(
            {surface.entity: list(games), surface.pregame[0]: list(games.values()), "line": line},
        )
        frame = frame.with_columns(as_of_date=pl.lit(day), league=pl.lit("nba"))
        return frame.with_columns(pl.lit(None).alias(c) for c in surface.sort_keys if c not in frame.columns)

    def run(read: pl.DataFrame):
        return snap.build(
            surface,
            ["nba"],
            tmp_path,
            as_of=WED,
            fetch=lambda *_: read,
            prior_reader=lambda *a, **k: held,
            season_resolver=lambda _: 2027,
        )

    two_markets = rows(WED, 1.0, {6: before})
    held = pl.concat(
        [
            # yesterday's rows for game 5 are no reason to leave it out today
            rows(TUE, 0.0, {1: before, 5: before}),
            rows(WED, 1.0, {1: before, 2: before, 3: before}),
            two_markets,
            two_markets,
        ]
    )
    read = {1: under_way, 3: before, 4: before, 5: under_way, 6: before}
    written, failed, partial = run(rows(WED, 2.0, read))
    assert not failed and not partial
    day = pl.read_parquet(tmp_path / next(iter(written))).filter(pl.col("as_of_date") == WED)
    got = sorted(day.select(surface.entity, "line").iter_rows())
    assert got == [(1, 1.0), (2, 1.0), (3, 2.0), (4, 2.0), (5, 2.0), (6, 1.0), (6, 1.0)]
    assert list(written.values()) == [9]
    # every game read has started: the day stands as it is, and that is not a failure
    assert run(rows(WED, 2.0, {1: under_way})) == ({}, [], [])


@pytest.mark.parametrize(
    ("held", "read", "kept"),
    [
        # the later read lost every id: nobody is listed twice, B is still kept
        ([(1, "A"), (2, "B")], [(None, "A")], [(None, "A"), (2, "B")]),
        # the later read recovered an id the first one lacked
        ([(None, "A"), (None, "B")], [(1, "A")], [(1, "A"), (None, "B")]),
        # two players share a name: known ids decide, whoever else lacks one
        ([(1, "X"), (2, "X")], [(1, "X"), (None, "C")], [(1, "X"), (2, "X"), (None, "C")]),
    ],
)
def test_a_player_missing_an_id_in_one_read_is_kept_once(tmp_path, monkeypatch, held, read, kept):
    """ESPN omits the id; it comes from a link whose shape can change between two runs."""

    def rows(players) -> pl.DataFrame:
        frame = pl.DataFrame(players, schema=["athlete_id", "athlete_display_name"], orient="row")
        frame = frame.with_columns(as_of_date=pl.lit(WED), season=2026, team_id=7, league=pl.lit("nhl"))
        frame = frame.with_columns(pl.lit(None).alias(c) for c in inj.SCHEMA if c not in frame.columns)
        return frame.cast(inj.SCHEMA).select(list(inj.SCHEMA))

    monkeypatch.setattr(inj, "explode", lambda payload, league, as_of: payload)
    written = inj.build(
        ["nhl"], tmp_path, as_of=WED, fetch=lambda _: rows(read), prior_reader=lambda *a, **k: rows(held)
    )
    got = pl.read_parquet(tmp_path / next(iter(written))).select("athlete_id", "athlete_display_name")
    assert sorted(got.iter_rows(), key=str) == sorted(kept, key=str)


def _players(stage, day: date, names: str) -> pl.DataFrame:
    """One row per letter: its own player and its own team."""
    frame = pl.DataFrame({"athlete_display_name": list(names)}).with_columns(
        as_of_date=pl.lit(day),
        season=2026,
        league=pl.lit("nfl"),
        athlete_id=pl.Series([ord(n) for n in names], dtype=pl.Int64),
        team_id=pl.Series([ord(n) for n in names], dtype=pl.Int64),
    )
    frame = frame.with_columns(pl.lit(None).alias(c) for c in stage.SCHEMA if c not in frame.columns)
    return frame.cast(stage.SCHEMA).select(list(stage.SCHEMA))


@pytest.mark.parametrize("stage", [inj, depth])
def test_a_player_who_comes_off_the_list_is_gone_the_next_day(tmp_path, monkeypatch, stage):
    """B stays on the day that listed them and is not carried into the next one."""
    monkeypatch.setattr(inj, "explode", lambda payload, league, as_of: payload)
    release: dict[str, pl.DataFrame] = {}
    failed: list[str] = []

    def run(day: date, names: str) -> dict[str, int]:
        written = stage.build(
            ["nfl"],
            tmp_path,
            as_of=day,
            fetch=lambda *_: _players(stage, day, names),
            prior_reader=lambda tag, asset, **_: release.get(f"{tag}/{asset}"),
            failed=failed,
        )
        release.update({key: pl.read_parquet(tmp_path / key) for key in written})
        return written

    run(TUE, "AB")
    run(TUE, "A")  # a second run the same day no longer lists B
    run(WED, "A")
    run(WED, "AC")
    assert run(WED, "") == {} and not failed  # an empty answer writes nothing over the day
    (asset,) = release.values()
    days = asset.group_by("as_of_date").agg(pl.col("athlete_display_name").sort())
    assert dict(days.iter_rows()) == {TUE: ["A", "B"], WED: ["A", "C"]}


@pytest.mark.parametrize("name", [n for n, s in snap.SURFACES.items() if not s.ledger_key])
@pytest.mark.parametrize("partial", [False, True])
def test_an_empty_same_day_answer_never_replaces_the_rows_held(tmp_path, name, partial):
    """2026-12-16: women's college futures came back empty."""
    surface = snap.SURFACES[name]
    held = pl.DataFrame({surface.entity: [1, 2]}).with_columns(as_of_date=pl.lit(WED), league=pl.lit("nba"))

    def fetch(*_):
        if partial:
            warnings.warn("some pages failed", stacklevel=1)
        return held.clear()

    written, failed, _ = snap.build(
        surface,
        ["nba"],
        tmp_path,
        as_of=WED,
        fetch=fetch,
        prior_reader=lambda *a, **k: held,
        season_resolver=lambda _: 2027,
    )
    assert written == {} and not list(tmp_path.rglob("*.parquet"))
    assert failed == (["nba"] if WED.month in surface.never_empty_months else [])


def test_a_ledgers_first_read_takes_the_whole_feed(tmp_path):
    """The first run kept one page: 500 of 2,585 NFL rows on 2026-12-16."""
    surface = snap.SURFACES["espn_transactions"]
    page = parse_transactions_snapshot(_load("transactions_nfl.json"), league="nfl", as_of_date=WED)
    asked = []

    def feed(rows: int) -> pl.DataFrame:
        keys = pl.Series("transaction_key", [f"k{n}" for n in range(rows)])
        return pl.concat([page.head(1)] * rows).with_columns(keys)


    def run(prior, rows, message):
        def fetch(league, as_of, since=None):
            asked.append(since)
            if message:
                warnings.warn(message, stacklevel=1)
            return rows.cast(page.schema)

        written, failed, partial = snap.build(
            surface, ["nfl"], tmp_path, as_of=WED, fetch=fetch, prior_reader=lambda *a, **k: prior
        )
        return bool(written), failed, partial

    end = "the feed ran out at page 6 of 6 before since_date=2026-01-01; older rows may be missing"
    # the feed's end is what was asked for, whatever day it falls on
    assert run(None, feed(2501), end) == (True, [], [])
    # an empty last page gives the same warning, but five pages hold 2,500 rows
    assert run(None, feed(2500), end) == (True, [], ["nfl"])
    # any other warning still counts
    assert run(None, feed(2501), "page 1 of 6 had an unreadable id")[1:] != ([], [])
    # cut short before the last page: not written
    assert run(None, page, end.replace("page 6", "page 4")) == (False, ["nfl"], [])
    # a ledger that is up to date asks for nothing more
    assert run(page, page, None) == (True, [], [])
    assert asked == [date(2026, 1, 1)] * 4 + [None]


def test_reading_the_published_file_survives_a_brief_outage(monkeypatch):
    """2026-12-16: one GitHub timeout left the NFL ledger unwritten."""
    body = io.BytesIO()
    pl.DataFrame({"a": [1]}).write_parquet(body)

    class Resp:
        def __init__(self, code):
            self.status_code, self.content = code, body.getvalue()

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    waits = []
    monkeypatch.setattr(inj.time, "sleep", waits.append)

    def serve(*answers):
        left = iter(answers)

        def get(*_a, **_k):
            answer = next(left)
            if isinstance(answer, Exception):
                raise answer
            return Resp(answer)

        monkeypatch.setattr(inj.requests, "get", get)
        return inj.read_prior("t", "a.parquet")

    dropped = inj.requests.exceptions.ChunkedEncodingError()  # cut off mid-download
    assert serve(inj.requests.ReadTimeout(), 503, 200).height == 1 and waits == [5, 15]
    assert serve(dropped, inj.requests.ConnectionError(), 200).height == 1
    # still down after three tries is an error, never "nothing published yet"
    with pytest.raises(inj.requests.ReadTimeout):
        serve(*[inj.requests.ReadTimeout()] * 3)
    with pytest.raises(RuntimeError, match="503"):
        serve(503, 503, 503)
    waits.clear()
    assert serve(404) is None and not waits
