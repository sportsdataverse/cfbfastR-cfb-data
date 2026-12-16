"""Builder: daily transaction ledgers plus ESPN / Yahoo current-state snapshots.

The third member of the ESPN Daily Snapshots family, after
``espn_injuries_daily_snapshot.py`` and ``espn_depthcharts_daily_snapshot.py``. Seven
surfaces share one driver because they share one contract: fetch today's state through
``sportsdataverse.espn_snapshots``, read the prior release asset, merge, write, and
publish only what this run wrote. The append, the dtype/retired-column normalization,
the release creation and the upload are the injuries stage's own (``append_snapshot``,
``conform_to``, ``read_prior``, ``_publish``), reused rather than copied.

Two merge shapes:

* **append** (coaches, futures, event odds, Yahoo injuries and odds): today's rows
  replace any rows already stamped with today's ``as_of_date``; earlier days stay. The
  endpoint reports current state only, so the ``as_of_date`` series *is* the dataset.
* **ledger** (ESPN and Yahoo transactions): the feeds list recent *events*, not state,
  and the same event is listed again on many days (ESPN NFL page 1 spans ~40 days). The
  season asset is the union of every day's rows with ONE row per ``transaction_key``:
  the row with the latest ``as_of_date`` wins, because ESPN files one entry per team per
  day and appends that day's later moves to its ``description``, so the newest
  observation carries the complete wording. A key that drops off the feed keeps its
  last-seen row -- the ledger never shrinks because a feed paged past it.

Surfaces, tags and request budget (sequential; measured 2026-12-15 by the sdv-py
functions' own docstrings):

==================  ===============================  =========================  ==========  ===================
surface             tag                              asset                      shape       requests / day
==================  ===============================  =========================  ==========  ===================
espn_transactions   ``espn_{league}_transactions``   ``transactions_{season}``  ledger      5 (1 per league)
espn_coaches        ``espn_{league}_coaches``        ``coaches_{season}``       append      ~150 pro daily;
                                                                                            +~1,030 college Mon
espn_futures        ``espn_{league}_futures``        ``futures_{season}``       append      16 (2 per league)
espn_event_odds     ``espn_{league}_event_odds``     ``event_odds_{season}``    append      64 (8 dates x 8)
yahoo_injuries      ``yahoo_{league}_injuries``      ``injuries_{season}``      append      1 (nfl)
yahoo_odds          ``yahoo_{league}_odds``          ``odds_{season}``          append      2 (nfl, nba)
yahoo_transactions  ``yahoo_{league}_transactions``  ``transactions_{season}``  ledger      32 (nfl, per team)
==================  ===============================  =========================  ==========  ===================

Coaches are season-scoped and the college lists are a ``$ref`` per coach (cfb 269, mbb
381, wbb 378 on 2026-12-15), so the college leagues run **weekly** (Mondays, UTC
``as_of_date``) and the pro leagues daily. A league named explicitly with ``-l`` runs
whatever the day.

``{season}`` comes from the rows' own ``season`` column where the surface ships one
(transactions: the season the feed is filed under; coaches / futures: the season
requested; Yahoo odds: the game's). Event odds and the Yahoo injury and transaction
pages carry none, so those assets are named by sdv-py's public
``most_recent_<league>_season()`` on the run day -- the same rule the package's
loaders use. Ids are already ``Int64`` at the library boundary (the Yahoo ids are
Yahoo's own strings, in ``yahoo_*`` columns), so no cast happens here.

Isolation: each league is fetched in its own call and its own ``try``, so one league
raising (including an HTTP 400, which the library raises as ``ValueError`` and does not
treat as a per-key failure) never costs the others. Each surface is its own workflow
step, so one surface failing never costs another. A league that fails is reported in the
exit code (1) after every other league has been written and published. A league that
returns zero rows is skipped and logged -- a zero-row asset is never written (ledger L54).

Example:
    Build every ESPN transaction ledger into ``out/daily_snapshots`` (no publish)::

        uv run python python/daily_snapshots.py espn_transactions

    Plan the futures uploads for two leagues::

        uv run python python/daily_snapshots.py espn_futures -l nfl nba --dry-run
"""

from __future__ import annotations

import argparse
import importlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
from espn_injuries_daily_snapshot import (
    REPO,
    _publish,
    append_snapshot,
    conform_to,
    read_prior,
)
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

#: Scoreboard dates after today that ``espn_event_odds_snapshot`` reads (8 dates in all),
#: enough to reach the next NFL game week in season.
EVENT_ODDS_DAYS = 7

#: Yahoo serves transactions per team only. NFL team numbers are 1-30, 33 (BAL), 34 (HOU)
#: -- 31 and 32 are unused -- and each is also the ESPN team id.
YAHOO_TRANSACTION_TEAMS: dict[str, tuple[str, ...]] = {
    "nfl": tuple(f"nfl.t.{n}" for n in (*range(1, 31), 33, 34)),
}

#: Internal column naming the season asset a row is written to; never published.
_ASSET_SEASON = "_asset_season"

Fetch = Callable[[str, date], pl.DataFrame]


@dataclass(frozen=True)
class Surface:
    """One published snapshot family: where its rows come from and how they merge."""

    name: str
    tag: str  # formatted with ``league``
    asset: str  # formatted with ``season``
    leagues: tuple[str, ...]
    fetch: Fetch
    sort_keys: tuple[str, ...]
    #: set for a ledger: rows are unique on ``(league, ledger_key)``, newest ``as_of_date`` wins
    ledger_key: str | None = None
    #: within one ``as_of_date``, the longer text in this column wins (more moves listed)
    ledger_tiebreak: str | None = None
    #: leagues that run only on :data:`WEEKLY_WEEKDAY` unless named explicitly
    weekly_leagues: tuple[str, ...] = ()


SURFACES: dict[str, Surface] = {
    s.name: s
    for s in (
        Surface(
            name="espn_transactions",
            tag="espn_{league}_transactions",
            asset="transactions_{season}.parquet",
            leagues=ESPN_TRANSACTION_LEAGUES,
            fetch=lambda league, as_of: espn_transactions_snapshot(
                league, as_of_date=as_of
            ),
            sort_keys=("transaction_date", "team_id", "transaction_key"),
            ledger_key="transaction_key",
            ledger_tiebreak="description",
        ),
        Surface(
            name="espn_coaches",
            tag="espn_{league}_coaches",
            asset="coaches_{season}.parquet",
            leagues=ESPN_COACH_LEAGUES,
            fetch=lambda league, as_of: espn_coaches_snapshot(league, as_of_date=as_of),
            sort_keys=("as_of_date", "league", "team_id", "coach_id"),
            weekly_leagues=("cfb", "mbb", "wbb"),
        ),
        Surface(
            name="espn_futures",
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
            tag="espn_{league}_event_odds",
            asset="event_odds_{season}.parquet",
            leagues=ESPN_EVENT_ODDS_LEAGUES,
            fetch=lambda league, as_of: espn_event_odds_snapshot(
                league, as_of_date=as_of, days=EVENT_ODDS_DAYS
            ),
            sort_keys=("as_of_date", "league", "event_date", "event_id", "provider_id"),
        ),
        Surface(
            name="yahoo_injuries",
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
        ),
        Surface(
            name="yahoo_odds",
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
            ledger_key="transaction_key",
            ledger_tiebreak="comment",
        ),
    )
}


def current_season(league: str) -> int:
    """sdv-py's public ``most_recent_<league>_season()``: date arithmetic, no request."""
    module = importlib.import_module(f"sportsdataverse.{league}.{league}_schedule")
    return int(getattr(module, f"most_recent_{league}_season")())


def with_asset_season(
    frame: pl.DataFrame, league: str, resolve: Callable[[str], int]
) -> pl.DataFrame:
    """Add the internal column naming each row's season asset.

    The rows' own ``season`` where present and non-null; otherwise ``resolve(league)``,
    called only when a row needs it.
    """
    has_season = "season" in frame.columns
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
        .sort(sort_keys)
    )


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
    sleep: Callable[[float], None] | None = None,
) -> tuple[dict[str, int], list[str]]:
    """Snapshot each league and merge it into its season asset(s).

    Returns ``({"<tag>/<asset>": total_rows}, failed_leagues)``. A league that raises
    anywhere -- the fetch, the prior read, the merge, the write -- is named in
    ``failed_leagues`` and the loop moves on; one that returns zero rows is skipped and
    logged. Neither is ever written.
    """
    fetch = fetch or surface.fetch
    prior_reader = prior_reader or read_prior
    resolve = season_resolver or current_season
    sleep = sleep or time.sleep
    written: dict[str, int] = {}
    failed: list[str] = []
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
            today = fetch(league, as_of)
            if today.is_empty():
                logger.info(
                    "%s_empty league=%s as_of=%s -- not written",
                    surface.name,
                    league,
                    as_of,
                )
                continue
            today = with_asset_season(today, league, resolve)
            for (season,), part in sorted(
                today.partition_by(_ASSET_SEASON, as_dict=True).items()
            ):
                part = part.drop(_ASSET_SEASON)
                tag = surface.tag.format(league=league)
                asset = surface.asset.format(season=season)
                prior = prior_reader(tag, asset, repo=repo)
                if surface.ledger_key:
                    merged = merge_ledger(
                        prior,
                        part,
                        surface.ledger_key,
                        list(surface.sort_keys),
                        surface.ledger_tiebreak,
                    )
                else:
                    merged = append_snapshot(prior, part, list(surface.sort_keys))
                dest = out / tag / asset
                dest.parent.mkdir(parents=True, exist_ok=True)
                merged.write_parquet(dest)
                written[f"{tag}/{asset}"] = merged.height
                logger.info(
                    "%s_write league=%s as_of=%s new=%s total=%s days=%s",
                    surface.name,
                    league,
                    as_of,
                    part.height,
                    merged.height,
                    merged["as_of_date"].n_unique(),
                )
        except Exception as exc:  # noqa: BLE001 - one bad league never sinks the run
            failed.append(league)
            logger.warning(
                "%s_fail league=%s error=%s", surface.name, league, str(exc)[:200]
            )
    return written, failed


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
    # the library reports partial fetches (a failed team, a short page) as warnings
    logging.captureWarnings(True)
    args = _parser().parse_args(argv)
    surface = SURFACES[args.surface]
    requested = args.leagues or list(surface.leagues)
    leagues = [lg for lg in requested if lg in surface.leagues]
    if len(leagues) < len(requested):
        print(
            f"{surface.name}: not published for "
            f"{[lg for lg in requested if lg not in surface.leagues]} -- skipped"
        )
    out = Path(args.out)
    written, failed = build(
        surface,
        leagues,
        out,
        as_of=datetime.now(UTC).date(),
        repo=args.repo,
        force_weekly=args.leagues is not None,
    )
    for key, rows in sorted(written.items()):
        print(f"{key}: {rows} rows")
    if failed:
        print(f"{surface.name}: FAILED for {failed} -- see the warnings above")
    if not written:
        print("no league produced rows -- nothing written, nothing published")
    elif (args.publish or args.dry_run) and _publish(
        out, written, args.repo, dry_run=args.dry_run
    ):
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
