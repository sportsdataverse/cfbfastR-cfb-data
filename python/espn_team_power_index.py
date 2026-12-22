"""Fetch: ESPN's team power index table (NFL FPI, basketball BPI) for one league.

The ``espn_team_power_index`` surface of ``daily_snapshots.py``. ESPN's fitt-v3
``powerindex`` table is the page behind espn.com's FPI / BPI rankings: one row per team
with the rating, its offense / defense parts, projections and postseason odds. It
serves the CURRENT run only (there is no week or date to ask for: the endpoint accepts
``week`` and ignores it), so the in-season history exists only if it is snapshotted. A
finished season keeps one table, its last run, which ``season=`` reads.

The request and the flatten are sportsdataverse-py's (``espn_{league}_fpi`` and
``parse_fpi``). This module adds what the producer needs: every page of the table, the
``last_updated`` stamp (when ESPN computed the run, which is what tells two days with the
same numbers apart), an integer ``season``, and one dtype per column whatever is null
that day.

Not to be confused with ``espn_cfb_power_index``, which is one row per GAME and team, or
``cfb_fpi_weekly``, college football's weekly table. College football is left out here
because it already has both.
"""

from __future__ import annotations

import importlib
import time
import warnings
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

import polars as pl
from sportsdataverse._common_espn_parsers import parse_fpi

#: Leagues with a power index and no other published table of it.
LEAGUES: tuple[str, ...] = ("nfl", "nba", "wnba", "mbb", "wbb")

#: Rows asked for per page. Men's college basketball, the largest league, has about 365 teams.
PAGE_SIZE = 500

#: Seconds between two pages of one table.
PAGE_DELAY = 1.5

#: The columns that say whose row it is; every other column is a number.
IDENTITY: dict[str, Any] = {
    "as_of_date": pl.Date,
    "league": pl.Utf8,
    "season": pl.Int64,
    "last_updated": pl.Datetime("us", "UTC"),
    "team_id": pl.Int64,
    "team_uid": pl.Utf8,
    "team_abbreviation": pl.Utf8,
    "team_display_name": pl.Utf8,
    "team_short_display_name": pl.Utf8,
    "team_nickname": pl.Utf8,
}

Get = Callable[..., dict[str, Any]]


def _wrapper(league: str) -> Get:
    module = importlib.import_module(f"sportsdataverse.{league}")
    return getattr(module, f"espn_{league}_fpi")


def _stamp(value: Any) -> datetime | None:
    """ESPN's ``2024-06-28T02:09Z`` as a UTC datetime; a missing or odd one is null and warned."""
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)
    except (AttributeError, ValueError):
        warnings.warn(f"power index lastUpdated {value!r} is not a time", UserWarning, stacklevel=2)
        return None


def flatten(payload: dict[str, Any], *, league: str, as_of: date) -> pl.DataFrame:
    """One page of the table as a frame: :data:`IDENTITY`, then one Float64 column per metric.

    A text value has no place in a number column: it becomes null and the column is warned
    about, which marks the league partial. The day is still written, since it cannot be re-taken.
    """
    parsed = parse_fpi(payload)
    if parsed.is_empty():
        return pl.DataFrame(schema=IDENTITY)
    metrics = [c for c in parsed.columns if c not in IDENTITY and not c.startswith("season.")]
    numbers = parsed.select(pl.col(metrics).cast(pl.Float64, strict=False))
    lost = [c for c in metrics if numbers[c].null_count() > parsed[c].null_count()]
    if lost:
        warnings.warn(f"{league} power index: text dropped from {lost}", UserWarning, stacklevel=2)
    season = (payload.get("requestedSeason") or {}).get("year")
    return parsed.with_columns(
        pl.lit(as_of, dtype=pl.Date).alias("as_of_date"),
        pl.lit(league).alias("league"),
        pl.lit(season, dtype=pl.Int64).alias("season"),
        pl.lit(_stamp(payload.get("lastUpdated")), dtype=IDENTITY["last_updated"]).alias("last_updated"),
        *numbers.get_columns(),
    ).select(*(pl.col(c).cast(t) for c, t in IDENTITY.items()), *metrics)


def team_power_index(
    league: str,
    as_of: date,
    season: int | None = None,
    *,
    get: Get | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> pl.DataFrame:
    """The league's whole power index table as ESPN serves it now.

    ``season`` reads a finished season's last run instead of the current one. ESPN naming
    another season than the one asked for raises: its rows would be filed under the wrong
    year. Fewer teams than ESPN counts is warned about, which marks the league partial.
    """
    get = get or _wrapper(league)
    pages: list[pl.DataFrame] = []
    number, last, count = 1, 1, 0
    while number <= last:
        if number > 1:
            sleep(PAGE_DELAY)
        payload = get(season=season, limit=PAGE_SIZE, page=number, return_parsed=False)
        served = (payload.get("requestedSeason") or {}).get("year")
        if season is not None and payload.get("teams") and served != season:
            raise ValueError(f"asked for season {season}, ESPN answered with {served}")
        pages.append(flatten(payload, league=league, as_of=as_of))
        if number == 1:
            paging = payload.get("pagination") or {}
            last, count = int(paging.get("pages") or 1), int(paging.get("count") or 0)
        number += 1
    frame = pl.concat(pages, how="diagonal_relaxed").unique("team_id", keep="first", maintain_order=True)
    if frame.height < count:
        warnings.warn(f"{league} power index: {frame.height} of {count} teams", UserWarning, stacklevel=2)
    return frame
