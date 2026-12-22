"""Builder: daily transaction ledgers plus ESPN / Yahoo current-state snapshots.

The third member of the ESPN Daily Snapshots family, after
``espn_injuries_daily_snapshot.py`` and ``espn_depthcharts_daily_snapshot.py``. Eight
surfaces share one driver because they share one contract: fetch today's state through
``sportsdataverse.espn_snapshots`` (or, for the team power index,
``espn_team_power_index.py``), read the prior release asset, merge, write, and
publish only what this run wrote. The append, the dtype/retired-column normalization,
the release creation and the upload are the injuries stage's own (``append_snapshot``,
``conform_to``, ``read_prior``, ``_publish``), reused rather than copied.

Two merge shapes:

* **append** (coaches, futures, event odds, team power index, Yahoo injuries and odds): today's rows
  replace any rows already stamped with today's ``as_of_date``; earlier days stay. The
  endpoint reports current state only, so the ``as_of_date`` series *is* the dataset.
  One guard on top of the injuries contract: a same-day re-run that
  fetched FEWER rows than the day already holds keeps the day it has (it must not
  overwrite a complete earlier snapshot that can never be re-taken). A PARTIAL re-run is
  merged with the day instead: the coaches, events, futures or teams it missed keep their held rows.
  Odds re-runs are always merged, since the list of games itself moves on during the day, and
  a game that has started since, or lists fewer rows, keeps the rows already held.
  A finished season read on request (``--seasons``) is a correction, not a day: a complete
  re-read replaces the held rows of the same ESPN table (same ``last_updated``).
* **ledger** (ESPN and Yahoo transactions): the feeds list recent *events*, not state,
  and the same event is listed again on many days (ESPN NFL page 1 spans ~40 days; the
  Yahoo team page lists the whole season). The season asset is the union of every day's
  rows with ONE row per ``transaction_key``: the row with the latest ``as_of_date``
  wins, because ESPN files one entry per team per day and appends that day's later
  moves to its ``description``, so the newest observation carries the complete wording.
  A key that drops off the feed keeps its last-seen row -- the ledger never shrinks
  because a feed paged past it. A key already in the PREVIOUS season's asset stays
  there, relabelled with that season: when a feed's season label flips (the NBA feed
  already files rows back to January under the next season) the rows it still lists are
  updated in place instead of being copied into the new season's asset. Only one season
  back is checked.

Surfaces, tags and request budget (sequential; counts from the sdv-py functions'
2026-12-15 measurements):

=====================  ======================================  ================================  ======  =====================
surface                tag                                     asset                             shape   requests / day
=====================  ======================================  ================================  ======  =====================
espn_transactions      ``espn_{league}_transactions``          ``transactions_{season}``         ledger  5+ (1 per league)
espn_coaches           ``espn_{league}_coaches``               ``coaches_{season}``              append  ~148 pro daily;
                                                                                                         +~1,034 college Mon
espn_futures           ``espn_{league}_futures``               ``futures_{season}``              append  16 (2 per league)
espn_event_odds        ``espn_{league}_event_odds``            ``event_odds_{season}``           append  64 (8 dates x 8)
espn_team_power_index  ``espn_{league}_team_power_index``      ``team_power_index_{season}``     append  4 (1 per league)
yahoo_injuries         ``yahoo_{league}_injuries``             ``injuries_{season}``             append  1 (nfl)
yahoo_odds             ``yahoo_{league}_odds``                 ``odds_{season}``                 append  2 (nfl, nba)
yahoo_transactions     ``yahoo_{league}_transactions``         ``transactions_{season}``         ledger  32 (nfl, per team)
=====================  ======================================  ================================  ======  =====================

Pacing: site-API and Yahoo calls are 1.5s apart (the library default), Core v2 calls
0.5s (``SDV_PY_ESPN_CORE_DELAY``) except the weekly college coach lists at
:data:`WEEKLY_CORE_DELAY`. "5+": the transactions pager reads page 2+ only when page 1
does not reach back to yesterday, or, after missed days, to the last day the ledger holds
(the stage passes that day). With no ledger yet it reads the whole feed, back to January 1
(8 pages for MLB on 2026-12-16). Each ledger league
also reads two to four release assets per day (this season's, the previous one's and, to
find the last day held, its neighbors').

The team power index is off until the owner switches it on: the workflow builds it and plans
the upload, and publishes only once the repository variable ``SDV_TEAM_POWER_INDEX`` is 1.
ESPN keeps a finished season's last table, so ``--seasons 2024 2025`` reads those into their
own season assets (one request per league and season; ``as_of_date`` is the day read).

Coaches are season-scoped and the college lists are a ``$ref`` per coach (cfb 269, mbb
381, wbb 378 on 2026-12-15), so the college leagues run **weekly** (Mondays, UTC
``as_of_date``) and the pro leagues daily. A league named explicitly with ``-l`` runs
whatever the day.

``{season}`` is the rows' own ``season`` for the ESPN surfaces that ship one
(transactions: the season the feed is filed under; coaches / futures / team power index:
the season requested). ESPN event odds carry none, and the Yahoo surfaces carry none or Yahoo's own
label (Yahoo calls the 2026-27 NBA season 2026, ESPN 2027), so those assets are named by
sdv-py's public ``most_recent_<league>_season()`` on the run day -- the ESPN convention
every other asset and loader in the ecosystem uses. Ids are already ``Int64`` at the
library boundary (the Yahoo ids are Yahoo's own strings, in ``yahoo_*`` columns), so no
cast happens here.

Isolation and visibility: each league is fetched in its own call and its own ``try``, so
one league raising (including an HTTP 400, which the library raises as ``ValueError``)
never costs the others, and each surface is its own workflow step. The step exits 1,
after every other league has been written and published, when a league FAILED (raised;
a ledger feed, but for ESPN's in early January, or Yahoo's injuries in season, listed nothing; or an ESPN transactions read
stopped early, which is not written so that the next run reads back over it) or was PARTIAL (the library warned: it kept some pages / teams / coaches and dropped others, or
could not read an id; the rows are still written, because a day cannot be re-taken). A snapshot
league that returns zero rows is logged as a warning and never written -- a zero-row
asset is never published (ledger L54) -- but does not fail the step: an empty futures
board or an odds-free week is a legitimate observation.

Example:
    Build every ESPN transaction ledger into ``out/daily_snapshots`` (no publish)::

        uv run python python/daily_snapshots.py espn_transactions

    Plan the futures uploads for two leagues::

        uv run python python/daily_snapshots.py espn_futures -l nfl nba --dry-run

    Build two finished seasons of the men's college basketball power index::

        uv run python python/daily_snapshots.py espn_team_power_index -l mbb --seasons 2025 2026
"""

from __future__ import annotations

import argparse
import functools
import importlib
import logging
import re
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
from espn_injuries_daily_snapshot import (
    REPO,
    _publish,
    append_snapshot,
    carry_over,
    conform_to,
    read_prior,
)
from espn_team_power_index import LEAGUES as POWER_INDEX_LEAGUES
from espn_team_power_index import team_power_index
from sportsdataverse.errors import SchemaDriftWarning
from sportsdataverse.espn_snapshots import (
    ESPN_COACH_LEAGUES,
    ESPN_EVENT_ODDS_LEAGUES,
    ESPN_FUTURES_LEAGUES,
    ESPN_TRANSACTION_LEAGUES,
    espn_coaches_snapshot,
    espn_event_odds_snapshot,
    espn_futures_snapshot,
    espn_transactions_snapshot,
    yahoo_injuries_snapshot,
    yahoo_odds_snapshot,
    yahoo_transactions_snapshot,
)

logger = logging.getLogger(__name__)

#: Every league slug ``-l`` accepts. A surface ignores (and logs) the ones it does not
#: publish, so one workflow ``leagues`` input can be passed to every step.
ALL_LEAGUES: tuple[str, ...] = ("nfl", "nba", "wnba", "nhl", "mlb", "cfb", "mbb", "wbb")

#: Seconds between two leagues' calls. Each call paces its own requests (the library's
#: ``request_delay``); this keeps the gap between the last request of one league and the
#: first of the next at the same 1.5s the injuries and depth-chart stages run at.
LEAGUE_GAP_SECONDS = 1.5

#: ``date.weekday()`` of the day the weekly leagues run (0 = Monday, UTC ``as_of_date``).
WEEKLY_WEEKDAY = 0

#: The coach lists that cost a ``$ref`` per coach at college scale: weekly, not daily.
COLLEGE_COACH_LEAGUES: tuple[str, ...] = ("cfb", "mbb", "wbb")

#: Seconds between Core v2 requests for the weekly college coach lists (~1,034 requests,
#: ~20 minutes). Twice the library's 0.5s default: Core v2 answers aggressive polling with
#: 403, and a 403 burst mid-list would cost that league a week, not a day.
WEEKLY_CORE_DELAY = 1.0

#: Scoreboard dates after today that ``espn_event_odds_snapshot`` reads (8 dates in all),
#: enough to reach the next NFL game week in season.
EVENT_ODDS_DAYS = 7

#: Last day of January on which an ESPN transactions feed may still be empty: it is filed by
#: calendar year, and the NBA's first 2026 row was January 2.
NEW_FEED_DAYS = 10

#: Rows on a full page of the ESPN transactions feed (the library's page size).
TRANSACTION_PAGE = 500

#: Yahoo serves transactions per team only. NFL team numbers are 1-30, 33 (BAL), 34 (HOU)
#: -- 31 and 32 are unused -- and each is also the ESPN team id.
YAHOO_TRANSACTION_TEAMS: dict[str, tuple[str, ...]] = {
    "nfl": tuple(f"nfl.t.{n}" for n in (*range(1, 31), 33, 34)),
}

#: Internal column naming the season asset a row is written to; never published.
_ASSET_SEASON = "_asset_season"

#: ``(league, as_of)``, plus the day to read back to for a ``reads_back`` surface that needs one
Fetch = Callable[..., pl.DataFrame]


@dataclass(frozen=True)
class Surface:
    """One published snapshot family: where its rows come from and how they merge."""

    name: str
    tag: str  # formatted with ``league``
    asset: str  # formatted with ``season``
    leagues: tuple[str, ...]
    fetch: Fetch
    sort_keys: tuple[str, ...]
    #: append surfaces: the id a partial fetch drops whole, so a re-run can keep the held rows
    entity: str | None = None
    #: odds surfaces: ``(column, value)`` marking a game not yet started
    pregame: tuple[str, str] | None = None
    #: set for a ledger: rows are unique on ``(league, ledger_key)``, newest ``as_of_date`` wins
    ledger_key: str | None = None
    #: within one ``as_of_date``, the longer text in this column wins (more moves listed)
    ledger_tiebreak: str | None = None
    #: after missed days, or with no ledger yet, ``fetch`` also takes the day to read back to
    reads_back: bool = False
    #: months in which zero rows is a broken answer, not a quiet day
    never_empty_months: tuple[int, ...] = ()
    #: leagues that run only on :data:`WEEKLY_WEEKDAY` unless named explicitly
    weekly_leagues: tuple[str, ...] = ()
    #: name the asset by the rows' ``season`` (False: always by :func:`current_season`)
    season_from_rows: bool = True
    #: the source decides the columns, so one it leaves out today stays in the asset, null
    open_columns: bool = False
    #: ``fetch`` also takes ``season=``: a finished season can still be read
    past_seasons: bool = False


def _coaches(league: str, as_of: date) -> pl.DataFrame:
    delay = WEEKLY_CORE_DELAY if league in COLLEGE_COACH_LEAGUES else None
    return espn_coaches_snapshot(league, as_of_date=as_of, request_delay=delay)


SURFACES: dict[str, Surface] = {
    s.name: s
    for s in (
        Surface(
            name="espn_transactions",
            tag="espn_{league}_transactions",
            asset="transactions_{season}.parquet",
            leagues=ESPN_TRANSACTION_LEAGUES,
            fetch=lambda league, as_of, since=None: espn_transactions_snapshot(
                league, as_of_date=as_of, since_date=since
            ),
            sort_keys=("transaction_date", "team_id", "transaction_key"),
            ledger_key="transaction_key",
            ledger_tiebreak="description",
            reads_back=True,
        ),
        Surface(
            name="espn_coaches",
            entity="coach_id",
            tag="espn_{league}_coaches",
            asset="coaches_{season}.parquet",
            leagues=ESPN_COACH_LEAGUES,
            fetch=_coaches,
            sort_keys=("as_of_date", "league", "team_id", "coach_id"),
            weekly_leagues=COLLEGE_COACH_LEAGUES,
        ),
        Surface(
            name="espn_futures",
            entity="future_id",
            tag="espn_{league}_futures",
            asset="futures_{season}.parquet",
            leagues=ESPN_FUTURES_LEAGUES,
            fetch=lambda league, as_of: espn_futures_snapshot(league, as_of_date=as_of),
            sort_keys=(
                "as_of_date",
                "league",
                "future_id",
                "provider_id",
                "team_id",
                "athlete_id",
                "value",
            ),
        ),
        Surface(
            name="espn_event_odds",
            entity="event_id",
            pregame=("status_state", "pre"),
            tag="espn_{league}_event_odds",
            asset="event_odds_{season}.parquet",
            leagues=ESPN_EVENT_ODDS_LEAGUES,
            fetch=lambda league, as_of: espn_event_odds_snapshot(
                league, as_of_date=as_of, days=EVENT_ODDS_DAYS
            ),
            sort_keys=("as_of_date", "league", "event_date", "event_id", "provider_id"),
        ),
        Surface(
            name="espn_team_power_index",
            entity="team_id",
            tag="espn_{league}_team_power_index",
            asset="team_power_index_{season}.parquet",
            leagues=POWER_INDEX_LEAGUES,
            fetch=lambda league, as_of, season=None: team_power_index(league, as_of, season),
            sort_keys=("as_of_date", "league", "team_id"),
            open_columns=True,
            past_seasons=True,
        ),
        Surface(
            name="yahoo_injuries",
            entity="yahoo_team_id",
            tag="yahoo_{league}_injuries",
            asset="injuries_{season}.parquet",
            leagues=("nfl",),
            fetch=lambda league, as_of: yahoo_injuries_snapshot(
                league, as_of_date=as_of
            ),
            sort_keys=(
                "as_of_date",
                "league",
                "yahoo_team_id",
                "yahoo_player_id",
                "injury_type_id",
            ),
            season_from_rows=False,
            never_empty_months=(9, 10, 11, 12, 1),
        ),
        Surface(
            name="yahoo_odds",
            entity="yahoo_game_id",
            pregame=("game_status", "PREGAME"),
            tag="yahoo_{league}_odds",
            asset="odds_{season}.parquet",
            leagues=("nfl", "nba"),
            fetch=lambda league, as_of: yahoo_odds_snapshot(league, as_of_date=as_of),
            sort_keys=(
                "as_of_date",
                "league",
                "start_time",
                "yahoo_game_id",
                "bet_id",
                "option_id",
            ),
            season_from_rows=False,
        ),
        Surface(
            name="yahoo_transactions",
            tag="yahoo_{league}_transactions",
            asset="transactions_{season}.parquet",
            leagues=tuple(YAHOO_TRANSACTION_TEAMS),
            fetch=lambda league, as_of: yahoo_transactions_snapshot(
                league, YAHOO_TRANSACTION_TEAMS[league], as_of_date=as_of
            ),
            sort_keys=(
                "transaction_date",
                "yahoo_team_id",
                "yahoo_player_id",
                "transaction_key",
            ),
            # no tiebreak: Yahoo's key leaves the comment out, so an edited comment is the
            # same key and the newest observation wins
            ledger_key="transaction_key",
            season_from_rows=False,
        ),
    )
}


def feed_ended(message: str, rows: int | None = None) -> bool:
    """Whether a warning only says the feed was read to its LAST page before ``since``.

    An empty page before the last one is a short read, not the end. An empty last page gives
    the same warning, so with ``rows`` (a whole feed's) they must reach into that page.
    """
    ran_out = re.search(r"the feed ran out at page (\d+) of (\d+)", message)
    if not ran_out or int(ran_out[1]) < int(ran_out[2]):
        return False
    return rows is None or rows > TRANSACTION_PAGE * (int(ran_out[2]) - 1)


def stopped_early(caught: list[warnings.WarningMessage]) -> str | None:
    """The warning that says a ``reads_back`` fetch stopped before the day it had to reach.

    Two warnings do not mean that: an id the library could not read, and :func:`feed_ended`.
    Any other counts, unknown wording included: refusing a good read costs a red run,
    accepting a short one leaves a hole.
    """
    for w in caught:
        if not issubclass(w.category, UserWarning) or issubclass(
            w.category, SchemaDriftWarning
        ):
            continue
        if feed_ended(str(w.message)):
            continue
        return str(w.message)
    return None


def current_season(league: str) -> int:
    """sdv-py's public ``most_recent_<league>_season()``: date arithmetic, no request."""
    module = importlib.import_module(f"sportsdataverse.{league}.{league}_schedule")
    return int(getattr(module, f"most_recent_{league}_season")())


def with_asset_season(
    frame: pl.DataFrame,
    league: str,
    resolve: Callable[[str], int],
    *,
    from_rows: bool = True,
) -> pl.DataFrame:
    """Add the internal column naming each row's season asset.

    With ``from_rows``, the rows' own ``season`` where present and non-null, and
    ``resolve(league)`` for the rest; without it, ``resolve(league)`` for every row.
    ``resolve`` is called only when a row needs it.
    """
    has_season = from_rows and "season" in frame.columns
    if has_season and not frame["season"].null_count():
        expr = pl.col("season")
    else:
        fallback = pl.lit(resolve(league), dtype=pl.Int64)
        expr = pl.col("season").fill_null(fallback) if has_season else fallback
    return frame.with_columns(expr.cast(pl.Int64).alias(_ASSET_SEASON))


def merge_ledger(
    prior: pl.DataFrame | None,
    today: pl.DataFrame,
    key: str,
    sort_keys: list[str],
    tiebreak: str | None = None,
) -> pl.DataFrame:
    """Union today's rows into the ledger, one row per ``(league, key)``.

    The row kept for a key is the one with the latest ``as_of_date``. Within one
    ``as_of_date`` (a same-day re-run, or two pages listing one entry) today's fetch
    beats the prior asset, then the longer ``tiebreak`` text wins: ESPN appends a day's
    later moves to that day's entry, so the longer description is the more complete one.
    Keys absent from today's fetch keep their prior row: a feed paging past an entry is
    not a retraction. Columns and dtypes are normalized to today's contract by the
    injuries stage's :func:`conform_to`.
    """
    parts = [today.with_columns(pl.lit(1, dtype=pl.Int8).alias("_origin"))]
    if prior is not None and not prior.is_empty():
        parts.insert(0, prior.with_columns(pl.lit(0, dtype=pl.Int8).alias("_origin")))
    stacked = pl.concat(parts, how="diagonal_relaxed")
    merged = conform_to(stacked.drop("_origin"), today).with_columns(stacked["_origin"])
    rank = [pl.col("as_of_date"), pl.col("_origin")]
    if tiebreak:
        rank.append(pl.col(tiebreak).str.len_chars().fill_null(0))
    return (
        merged.sort(rank, descending=True, nulls_last=True, maintain_order=True)
        .unique(subset=["league", key], keep="first", maintain_order=True)
        .drop("_origin")
        .sort(sort_keys, maintain_order=True)
    )


def without_worse_games(prior: pl.DataFrame, today: pl.DataFrame, surface: Surface) -> pl.DataFrame:
    """A same-day odds re-read, less the games whose rows held today are the better ones.

    Those are the games that have started since, and the ones now listing fewer rows (a
    market withdrawn). A game not held yet today always stays.
    """
    column, value = surface.pregame
    key = surface.entity
    held = prior.filter(pl.col("as_of_date") == today["as_of_date"][0])
    held = held.group_by(pl.col(key).cast(today.schema[key])).agg(pl.len().alias("_held"))
    better = pl.col(column).eq_missing(value) & (pl.len().over(key) >= pl.col("_held"))
    joined = today.join(held, on=key, how="left", maintain_order="left")
    return joined.filter(pl.col("_held").is_null() | better).drop("_held")


def with_held_columns(prior: pl.DataFrame | None, today: pl.DataFrame) -> pl.DataFrame:
    """Today's rows plus, as nulls, the columns only the prior asset has.

    :func:`conform_to` drops a column today's rows lack, which is right for a column the
    library retired. Where ESPN decides the columns it would erase a season of history on the
    first day a block is not listed (the playoff odds, say).
    """
    if prior is None:
        return today
    held = {c: t for c, t in prior.schema.items() if c not in today.columns}
    return today.with_columns(pl.lit(None, dtype=t).alias(c) for c, t in held.items())


def filled(frame: pl.DataFrame) -> int:
    """How many cells hold a value: a table can lose a block without losing a row."""
    return frame.height * frame.width - sum(frame.null_count().row(0))


def without_same_table(prior: pl.DataFrame, reread: pl.DataFrame, surface: Surface) -> pl.DataFrame:
    """The held rows of a finished season, less the copy of the table just read again.

    ESPN keeps a finished season's last table, so a re-read is a correction, not a new day:
    held rows with its ``last_updated`` give way to it, on whatever day they were read. A
    re-read missing a held team, or a column that holds values, replaces nothing.
    """
    same = pl.col("last_updated").is_in(reread["last_updated"].unique().to_list())
    held = prior.filter(same)
    filled_columns = {c for c in held.columns if held[c].null_count() < held.height}
    missed = held.select(pl.col(surface.entity).cast(reread.schema[surface.entity])).join(
        reread, on=surface.entity, how="anti"
    )
    if missed.height or not filled_columns <= set(reread.columns):
        return prior
    return prior.filter(~same.fill_null(False))


def _same_day_rows(prior: pl.DataFrame | None, as_of: date) -> int:
    if prior is None or prior.is_empty() or "as_of_date" not in prior.columns:
        return 0
    return prior.filter(pl.col("as_of_date") == as_of).height


def build(
    surface: Surface,
    leagues: list[str],
    out: Path,
    *,
    as_of: date,
    fetch: Fetch | None = None,
    prior_reader: Callable[..., pl.DataFrame | None] | None = None,
    season_resolver: Callable[[str], int] | None = None,
    repo: str = REPO,
    force_weekly: bool = False,
    finished: bool = False,
    sleep: Callable[[float], None] | None = None,
) -> tuple[dict[str, int], list[str], list[str]]:
    """Snapshot each league and merge it into its season asset(s).

    Returns ``({"<tag>/<asset>": total_rows}, failed, partial)``. A league that raises
    anywhere -- the fetch, a prior read, the merge, the write -- or whose ledger feed
    lists nothing is named in ``failed`` and the loop moves on; one the library fetched
    only partly (it warned) is written and named in ``partial``. A snapshot league with
    zero rows is skipped and logged. Nothing empty is ever written. ``finished``: the rows
    are a finished season's table, which replaces the held copy of the same table.
    """
    fetch = fetch or surface.fetch
    prior_reader = prior_reader or read_prior
    resolve = season_resolver or current_season
    sleep = sleep or time.sleep
    written: dict[str, int] = {}
    failed: list[str] = []
    partial: list[str] = []
    # every asset read or written this run: a second write to one asset (two seasons'
    # rows routed to it) must build on the first, never on the stale release copy
    assets: dict[tuple[str, str], pl.DataFrame | None] = {}

    def prior_of(tag: str, asset: str) -> pl.DataFrame | None:
        if (tag, asset) not in assets:
            assets[(tag, asset)] = prior_reader(tag, asset, repo=repo)
        return assets[(tag, asset)]

    def write(league: str, tag: str, asset: str, frame: pl.DataFrame, new: int) -> None:
        dest = out / tag / asset
        dest.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(dest)
        assets[(tag, asset)] = frame
        written[f"{tag}/{asset}"] = frame.height
        logger.info(
            "%s_write league=%s as_of=%s asset=%s new=%s total=%s days=%s",
            surface.name,
            league,
            as_of,
            asset,
            new,
            frame.height,
            frame["as_of_date"].n_unique(),
        )

    def gap(league: str) -> tuple[date, ...]:
        """The day a ``reads_back`` surface must reach: the last one collected if days were
        missed since, January 1 (as far as the feed goes) if there is no ledger yet."""
        if not surface.reads_back:
            return ()
        tag = surface.tag.format(league=league)
        # newest first: a feed's season label is the as_of year or one either side of it
        for season in (as_of.year + 1, as_of.year, as_of.year - 1):
            prior = prior_of(tag, surface.asset.format(season=season))
            if prior is not None and not prior.is_empty():
                last = prior["as_of_date"].max()
                return (last,) if last < as_of - timedelta(days=1) else ()
        return (date(as_of.year, 1, 1),)

    called = False
    for league in leagues:
        if (
            league in surface.weekly_leagues
            and not force_weekly
            and as_of.weekday() != WEEKLY_WEEKDAY
        ):
            logger.info(
                "%s_weekly_skip league=%s as_of=%s -- runs on weekday %s",
                surface.name,
                league,
                as_of,
                WEEKLY_WEEKDAY,
            )
            continue
        if called:
            sleep(LEAGUE_GAP_SECONDS)
        called = True
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                reach = gap(league)
                today = fetch(league, as_of, *reach)
            notes = [
                str(w.message) for w in caught if issubclass(w.category, UserWarning)
            ]
            if reach == (date(as_of.year, 1, 1),):
                # the whole feed was asked for, so its end is the expected answer
                notes = [note for note in notes if not feed_ended(note, today.height)]
            for note in notes:
                logger.warning(
                    "%s_partial league=%s %s", surface.name, league, note[:300]
                )
            if surface.reads_back and (why := stopped_early(caught)):
                # writing these rows would stamp today on the ledger, and the next run would
                # see no gap to read back over; unwritten, it starts from the last day held
                raise ValueError(f"not written, the next run reads back instead: {why}")
            if today.is_empty():
                new_feed = as_of.month == 1 and as_of.day <= NEW_FEED_DAYS
                if surface.ledger_key and not (
                    surface.reads_back and new_feed and not notes
                ):
                    raise ValueError(
                        "the feed listed no rows -- a live transactions feed never does"
                    )
                if as_of.month in surface.never_empty_months:
                    raise ValueError("no rows in season -- a broken answer, not a quiet day")
                logger.warning(
                    "%s_empty league=%s as_of=%s -- not written",
                    surface.name,
                    league,
                    as_of,
                )
                if notes:  # empty AND the library warned: not a quiet day
                    partial.append(league)
                continue
            today = with_asset_season(
                today, league, resolve, from_rows=surface.season_from_rows
            )
            tag = surface.tag.format(league=league)
            sort_keys = list(surface.sort_keys)
            for (season,), part in sorted(
                today.partition_by(_ASSET_SEASON, as_dict=True).items()
            ):
                part = part.drop(_ASSET_SEASON)
                asset = surface.asset.format(season=season)
                if surface.ledger_key:
                    key = surface.ledger_key
                    previous = surface.asset.format(season=season - 1)
                    older = prior_of(tag, previous)
                    if older is not None and not older.is_empty():
                        known = pl.col(key).is_in(older[key].unique().to_list())
                        back = part.filter(known)
                        part = part.filter(~known)
                        if "season" in back.columns:
                            # the key belongs to last season's asset; so does its label
                            back = back.with_columns(
                                pl.lit(season - 1, dtype=pl.Int64).alias("season")
                            )
                        if back.height:
                            merged = merge_ledger(
                                older, back, key, sort_keys, surface.ledger_tiebreak
                            )
                            write(league, tag, previous, merged, back.height)
                    if part.height:
                        merged = merge_ledger(
                            prior_of(tag, asset),
                            part,
                            key,
                            sort_keys,
                            surface.ledger_tiebreak,
                        )
                        write(league, tag, asset, merged, part.height)
                    continue
                prior = prior_of(tag, asset)
                if finished and prior is not None and not prior.is_empty() and not notes:
                    prior = without_same_table(prior, part, surface)
                held = _same_day_rows(prior, as_of)
                if surface.open_columns:
                    part = with_held_columns(prior, part)
                    day = carry_over(prior, part, surface.entity) if held and notes else part
                    if held and filled(day) < filled(prior.filter(pl.col("as_of_date") == as_of)):
                        logger.warning(
                            "%s_rerun_kept league=%s asset=%s -- a same-day re-run with fewer"
                            " values keeps the day it has",
                            surface.name,
                            league,
                            asset,
                        )
                        continue
                if held and surface.pregame:
                    part = without_worse_games(prior, part, surface)
                    if part.is_empty():  # nothing better than what is held: the day stands
                        continue
                    part = carry_over(prior, part, surface.entity)
                elif held and notes:
                    part = carry_over(prior, part, surface.entity)
                elif part.height < held:
                    logger.warning(
                        "%s_rerun_kept league=%s asset=%s held=%s fetched=%s -- a same-day"
                        " re-run with fewer rows keeps the day it has",
                        surface.name,
                        league,
                        asset,
                        held,
                        part.height,
                    )
                    continue
                write(
                    league,
                    tag,
                    asset,
                    append_snapshot(prior, part, sort_keys),
                    part.height,
                )
            if notes:
                partial.append(league)
        except Exception as exc:  # noqa: BLE001 - one bad league never sinks the run
            failed.append(league)
            logger.warning(
                "%s_fail league=%s error=%s", surface.name, league, str(exc)[:200]
            )
    return written, failed, partial


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("surface", choices=sorted(SURFACES), help="the surface to snapshot")
    ap.add_argument(
        "-l",
        "--leagues",
        nargs="+",
        choices=ALL_LEAGUES,
        default=None,
        help=(
            "leagues to snapshot (default: every league the surface publishes; leagues"
            " it does not publish are skipped; named leagues run even off their weekly day)"
        ),
    )
    ap.add_argument(
        "--seasons",
        nargs="+",
        type=int,
        default=None,
        help=(
            "read these seasons instead of the current one (ending years), for a surface"
            " whose source still serves finished seasons"
        ),
    )
    ap.add_argument("--out", default="out/daily_snapshots", help="output directory")
    ap.add_argument("--repo", default=REPO, help="release repo")
    ap.add_argument("--publish", action="store_true", help="upload the built assets")
    ap.add_argument(
        "--dry-run", action="store_true", help="plan publish without uploading"
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = _parser()
    args = parser.parse_args(argv)
    surface = SURFACES[args.surface]
    if args.seasons and not surface.past_seasons:
        parser.error(f"{surface.name} has no past seasons to read")
    requested = args.leagues or list(surface.leagues)
    leagues = [lg for lg in requested if lg in surface.leagues]
    if len(leagues) < len(requested):
        print(
            f"{surface.name}: not published for "
            f"{[lg for lg in requested if lg not in surface.leagues]} -- skipped"
        )
    out = Path(args.out)
    as_of = datetime.now(UTC).date()
    written: dict[str, int] = {}
    failed: list[str] = []
    partial: list[str] = []
    for n, season in enumerate(args.seasons or [None]):
        if n:
            time.sleep(LEAGUE_GAP_SECONDS)
        fetch = surface.fetch if season is None else functools.partial(surface.fetch, season=season)
        wrote, lost, short = build(
            surface,
            leagues,
            out,
            as_of=as_of,
            fetch=fetch,
            repo=args.repo,
            force_weekly=args.leagues is not None,
            finished=season is not None,
        )
        written |= wrote
        label = "" if season is None else f" {season}"
        failed += [f"{lg}{label}" for lg in lost]
        partial += [f"{lg}{label}" for lg in short]
    for key, rows in sorted(written.items()):
        print(f"{key}: {rows} rows")
    if failed:
        print(f"{surface.name}: FAILED for {failed} -- see the warnings above")
    partial = [lg for lg in partial if lg not in failed]
    if partial:
        print(
            f"{surface.name}: PARTIAL for {partial} -- written, see the warnings above"
        )
    if not written:
        print("no league produced rows -- nothing written, nothing published")
    elif (args.publish or args.dry_run) and _publish(
        out, written, args.repo, dry_run=args.dry_run
    ):
        return 1
    return 1 if failed or partial else 0


if __name__ == "__main__":
    raise SystemExit(main())
