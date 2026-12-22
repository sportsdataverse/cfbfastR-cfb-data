"""Fetch: ESPN's team power index table (NFL FPI, basketball BPI) for one league.

The ``espn_team_power_index`` surface of ``daily_snapshots.py``. ESPN's fitt-v3
``powerindex`` table is the page behind espn.com's FPI / BPI rankings: one row per team
with the rating, its offense / defense parts, projections and postseason odds. It
serves the CURRENT run only (there is no week or date to ask for: the endpoint accepts
``week`` and ignores it), so the in-season history exists only if it is snapshotted. A
finished season keeps one table, its last run, which ``season=`` reads; asked for a season
it does not have, ESPN answers with the current one (seen for the NBA and WNBA 2015 on
2026-12-22), so the answer's own season is checked.

ESPN answers women's college basketball with HTTP 400, "Power index is not supported", and
has no NHL table and no usable MLB one, so those leagues are not here.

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
import logging
import time
import warnings
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

import polars as pl
from sportsdataverse.errors import AssetFetchError, NoDataError

logger = logging.getLogger(__name__)

#: Leagues with a power index and no other published table of it.
LEAGUES: tuple[str, ...] = ("nfl", "nba", "wnba", "mbb")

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


def _numbers_only(payload: dict[str, Any], league: str) -> dict[str, Any]:
    """The payload with every metric value a number or null; text is dropped and warned about.

    Done before the parse because one text value among numbers makes ``parse_fpi`` raise,
    which would cost the league a day that cannot be re-taken.
    """
    names = {c.get("name"): c.get("names") or [] for c in payload.get("categories") or []}
    lost: set[str] = set()
    teams = []
    for team in payload.get("teams") or []:
        blocks = []
        for block in team.get("categories") or []:
            labels = block.get("names") or names.get(block.get("name")) or []
            values = []
            for n, value in enumerate(block.get("values") or []):
                try:
                    values.append(None if value is None else float(value))
                except (TypeError, ValueError):
                    values.append(None)
                    lost.add(str(labels[n]) if n < len(labels) else f"{block.get('name')}[{n}]")
            blocks.append({**block, "values": values})
        teams.append({**team, "categories": blocks})
    if lost:
        warnings.warn(f"{league} power index: text dropped from {sorted(lost)}", UserWarning, stacklevel=3)
    return {**payload, "teams": teams}


def flatten(payload: dict[str, Any], *, league: str, as_of: date) -> pl.DataFrame:
    """One page of the table as a frame: :data:`IDENTITY`, then one Float64 column per metric.

    Teams with every number null are no table yet and give zero rows, like no teams at all.
    Teams whose metrics have no names at all are a payload this cannot read, and raise.
    """
    # not at the top: daily_snapshots.py imports this module, and a moved private name
    # would then stop every other surface too
    from sportsdataverse._common_espn_parsers import parse_fpi

    parsed = parse_fpi(_numbers_only(payload, league))
    if parsed.is_empty():
        return pl.DataFrame(schema=IDENTITY)
    metrics = [c for c in parsed.columns if c not in IDENTITY and not c.startswith("season.")]
    if not metrics:
        raise ValueError(f"{league} power index: {parsed.height} teams and no metric names")
    if all(parsed[c].null_count() == parsed.height for c in metrics):
        return pl.DataFrame(schema=IDENTITY)
    season = (payload.get("requestedSeason") or {}).get("year")
    if season is None:
        warnings.warn(f"{league} power index: ESPN named no season", UserWarning, stacklevel=2)
    return parsed.with_columns(
        pl.lit(as_of, dtype=pl.Date).alias("as_of_date"),
        pl.lit(league).alias("league"),
        pl.lit(season, dtype=pl.Int64).alias("season"),
        pl.lit(_stamp(payload.get("lastUpdated")), dtype=IDENTITY["last_updated"]).alias("last_updated"),
        pl.col(metrics).cast(pl.Float64),
    ).select(*(pl.col(c).cast(t) for c, t in IDENTITY.items()), *metrics)


def _one_row_per_team(listed: pl.DataFrame) -> pl.DataFrame:
    """``listed`` with a team's repeated rows cut to the one with the most games, the first on a tie.

    ESPN's finished NBA 2017 table lists every team twice: once with a 6 to 8 game record and
    once with the 82-game one, the ratings the same.
    """
    record = [pl.col(c).fill_null(0) for c in ("numwins", "numlosses", "numties") if c in listed.columns]
    if not record:
        return listed.unique("team_id", keep="first", maintain_order=True)
    games = pl.sum_horizontal(record)
    fullest = listed.sort(games, descending=True, maintain_order=True).unique("team_id", keep="first")
    order = listed.select("team_id").unique(keep="first", maintain_order=True)
    return order.join(fullest, on="team_id", how="left", maintain_order="left").select(listed.columns)


def _league_ranks_only(frame: pl.DataFrame, league: str, teams: int) -> pl.DataFrame:
    """``frame`` with a rank column that does not rank this league's teams set to null.

    ESPN's NBA 2017 to 2020 tables carry a ``bpirank`` that runs into the tens of thousands.
    Twice the team count is the limit, so a table missing a few teams keeps its real ranks.
    """
    odd = [c for c in frame.columns if c.endswith("rank") and (frame[c].max() or 0) > 2 * teams]
    if odd:
        logger.warning("power_index_ranks_dropped league=%s season=%s columns=%s", league, frame["season"][0], odd)
    return frame.with_columns(pl.lit(None, dtype=pl.Float64).alias(c) for c in odd)


def team_power_index(
    league: str,
    as_of: date,
    season: int | None = None,
    *,
    get: Get | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> pl.DataFrame:
    """The league's whole power index table as ESPN serves it now.

    ``season`` reads a finished season's last run instead of the current one; an answer for
    another season, or none, raises. A table short of the teams ESPN counts (or with no
    count to check, or a later page that failed) is returned with a warning, which marks the
    league partial.
    """
    get = get or _wrapper(league)
    pages: list[pl.DataFrame] = []
    number, last, count = 1, 1, None
    while number <= last:
        if number > 1:
            sleep(PAGE_DELAY)
        try:
            payload = get(season=season, limit=PAGE_SIZE, page=number, return_parsed=False)
        except (AssetFetchError, NoDataError) as exc:
            if number == 1:
                raise
            warnings.warn(f"{league} power index: page {number} failed: {exc}", UserWarning, stacklevel=2)
            break
        served = (payload.get("requestedSeason") or {}).get("year")
        if season is not None and payload.get("teams") and served != season:
            raise ValueError(f"asked for season {season}, ESPN answered with {served}")
        pages.append(flatten(payload, league=league, as_of=as_of))
        if number == 1:
            paging = payload.get("pagination") or {}
            last, count = int(paging.get("pages") or 1), paging.get("count")
        number += 1
    frame = _one_row_per_team(pl.concat(pages, how="diagonal_relaxed"))
    if frame.is_empty():
        if season is not None:
            raise ValueError(f"ESPN has no {league} power index for {season}")
        return frame
    # ESPN counts a team it lists twice twice; one that only slid onto the next page still leaves a gap
    twice = sum(page.height - page["team_id"].n_unique() for page in pages)
    if count is None:
        warnings.warn(f"{league} power index: no team count to check", UserWarning, stacklevel=2)
    elif frame.height + twice < int(count):
        warnings.warn(f"{league} power index: {frame.height} of {count} teams", UserWarning, stacklevel=2)
    frame = _league_ranks_only(frame, league, max(frame.height, int(count or 0)))
    metrics = frame.columns[len(IDENTITY) :]
    logger.info(
        "power_index_read league=%s season=%s last_updated=%s teams=%s metrics=%s empty=%s",
        league,
        frame["season"][0],
        frame["last_updated"][0],
        frame.height,
        len(metrics),
        [c for c in metrics if frame[c].null_count() == frame.height],
    )
    return frame
