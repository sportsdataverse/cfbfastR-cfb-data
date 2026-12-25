"""Head coach per team-season for CFB: a vendored roster plus a CFBD refresh.

No per-game coach source exists for college football the way the nflverse
schedule provides one for the NFL, so attribution is per TEAM-SEASON:
``data/cfb_coach_seasons.csv`` (season, coach, school, conference, games,
wins, losses, clean_attribution) names the head coach of each school-season;
``games`` is games coached (wins + losses, + ties where CFBD reports them) and
:func:`load_coach_seasons` refuses a roster where it is smaller than the record.
``clean_attribution`` marks the coach who owns the school-season: a school's
only coach owns it outright (CFBD reports ``games: 0`` while a season is in
progress, so no share could be computed); with two or more coaches the one
who led at least 80% of the school's counted games owns it, and a split
season with no clear majority is left unattributed rather than credited to
either.

``school`` is the CFBD school name, which is the ESPN ``location`` the schedule
master carries as ``home_location`` / ``away_location`` TODAY. CFBD uses it for
every season; the master keeps each season's own spelling (San Jose State,
Louisiana Monroe, Connecticut, Florida Intl, Southern Mississippi, UT San
Antonio, Appalachian State), so :func:`school_team_ids` matches a school on any
name its ESPN team id has carried in any season.

CFBD can leave an interim coach out, which makes a coach fired in September the
school's only one; :data:`PART_SEASON` names the seasons to leave unattributed.

Refresh (a new season, or a correction) reads the CFBD ``/coaches`` endpoint::

    uv run python -m cfb_data_build.coaches -s 2026 -e 2026

with ``CFBD_API_KEY`` from the environment or, failing that, ``~/.Renviron`` /
``~/Documents/.Renviron`` read at call time. The key is never logged.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

import polars as pl

COACH_SEASONS_CSV = (
    Path(__file__).resolve().parents[2] / "data" / "cfb_coach_seasons.csv"
)
CFBD_COACHES = "https://api.collegefootballdata.com/coaches"
#: a coach owns a school-season when they led at least this share of its games
CLEAN_ATTRIBUTION_SHARE = 0.8
#: (season, CFBD school) whose only listed coach led 4 of 12 games; the interim is missing
PART_SEASON = {(2013, "UConn"), (2016, "Florida International")}
#: (season, school) CFBD lists no coach for, added to the CSV by hand; a refresh keeps them
HAND_ADDED = {(2004, "Florida A&M"), *((year, "Idaho") for year in range(2007, 2013))}
COACH_SCHEMA: dict[str, type[pl.DataType]] = {
    "season": pl.Int64,
    "coach": pl.Utf8,
    "school": pl.Utf8,
    "conference": pl.Utf8,
    "games": pl.Int64,
    "wins": pl.Int64,
    "losses": pl.Int64,
    "clean_attribution": pl.Boolean,
}
TEAM_COACH_SCHEMA: dict[str, type[pl.DataType]] = {
    "season": pl.Int64,
    "team_id": pl.Int64,
    "coach": pl.Utf8,
    "wins": pl.Int64,
    "losses": pl.Int64,
    "school_games": pl.Int64,
}
_UA = {"User-Agent": "Mozilla/5.0 (compatible; sportsdataverse/cfb-data)"}
_RENVIRON = (Path.home() / ".Renviron", Path.home() / "Documents" / ".Renviron")


def load_coach_seasons(path: str | Path = COACH_SEASONS_CSV) -> pl.DataFrame:
    """The vendored roster with the documented schema (empty frame when absent)."""
    p = Path(path)
    if not p.exists():
        return pl.DataFrame(schema=COACH_SCHEMA)
    df = pl.read_csv(
        p,
        schema_overrides={
            k: v for k, v in COACH_SCHEMA.items() if k != "clean_attribution"
        },
    )
    if df.schema.get("clean_attribution") != pl.Boolean:
        df = df.with_columns(
            pl.col("clean_attribution")
            .cast(pl.Utf8)
            .str.to_lowercase()
            .is_in(["true", "1"])
            .alias("clean_attribution")
        )
    df = df.select(list(COACH_SCHEMA)).cast(COACH_SCHEMA)  # type: ignore[arg-type]
    short = df.filter(pl.col("games") < pl.col("wins") + pl.col("losses"))
    if short.height:
        raise ValueError(
            f"{p}: {short.height} coach-season(s) declare fewer games than wins + losses "
            f"(e.g. {short.row(0, named=True)}); games must be games coached"
        )
    return df


def school_team_ids(schedule: str | Path, season: int) -> pl.DataFrame:
    """``(team_id, school)``: every name of each team that plays in ``season``.

    One row per name the schedule master has ever paired with the team id, the
    season's own name first. A name never points at two teams: the season's own
    use of a name wins, a name from another season is used only if exactly one
    team id has ever carried it, and a name two teams share within the season
    is left out.
    """
    lf = pl.scan_parquet(str(schedule))
    names = (
        pl.concat(
            [
                lf.select(
                    pl.col("season").cast(pl.Int64),
                    pl.col(f"{side}_id").cast(pl.Int64, strict=False).alias("team_id"),
                    pl.col(f"{side}_location").cast(pl.Utf8).alias("school"),
                )
                for side in ("home", "away")
            ]
        )
        .drop_nulls()
        .unique()
        .collect()
    )
    now = names.filter(pl.col("season") == int(season)).select("team_id", "school")
    other = (
        names.select("team_id", "school")
        .unique()
        .filter(pl.len().over("school") == 1)
        .join(now, on="team_id", how="semi")
        .join(now, on="school", how="anti")
    )
    now = now.filter(pl.len().over("school") == 1)
    return pl.concat([now.sort("team_id", "school"), other.sort("team_id", "school")])


def team_coaches(
    season: int, schedule: str | Path, roster: pl.DataFrame | None = None
) -> pl.DataFrame:
    """``(season, team_id, coach, wins, losses, school_games)`` for every cleanly
    attributed school-season.

    ``wins`` / ``losses`` are the coach's own; ``school_games`` counts the decisions
    of every coach the roster lists for the school that season.

    A school with two coaches in the roster for the season (neither clean) is
    absent, and so are schools the schedule never names, which are printed: a
    team that did not play, or a spelling no season of the schedule carries.
    """
    roster = load_coach_seasons() if roster is None else roster
    rows = (
        roster.filter(pl.col("season") == int(season))
        .with_columns(
            school_games=(pl.col("wins") + pl.col("losses")).sum().over("school")
        )
        .filter(pl.col("clean_attribution") == True)
    )
    if rows.height == 0:
        return pl.DataFrame(schema=TEAM_COACH_SCHEMA)
    ids = school_team_ids(schedule, season)
    assert rows.schema["school"] == ids.schema["school"]
    missed = rows.join(ids, on="school", how="anti")["school"].sort().to_list()
    if missed:
        print(f"  coaches {season}: no team in the schedule for {missed}")
    out = (
        # ids order (the season's own name first) decides if a roster names a team twice
        ids.join(rows, on="school", how="inner", maintain_order="left")
        .select(list(TEAM_COACH_SCHEMA))
        .unique(subset=["season", "team_id"], keep="first", maintain_order=True)
    )
    return out.cast(TEAM_COACH_SCHEMA)  # type: ignore[arg-type]


def coach_rows_from_cfbd(payload: list[dict[str, Any]], season: int) -> pl.DataFrame:
    """Flatten a CFBD ``/coaches?year=`` payload into roster rows for ``season``.

    CFBD ships camelCase (``firstName``, ``lastName``) today and snake_case in
    older captures; both are read. ``conference`` comes from the season entry.
    ``clean_attribution``: a school's only coach of the season owns it (CFBD
    reports ``games: 0`` while a season is in progress, so a games share would
    never clear the bar); with two or more coaches the one who led at least
    80% of the school's counted games owns it, and nobody does until the games
    are counted.
    """
    recs: list[dict[str, Any]] = []
    for coach in payload or []:
        first = coach.get("firstName", coach.get("first_name")) or ""
        last = coach.get("lastName", coach.get("last_name")) or ""
        name = f"{str(first).strip()} {str(last).strip()}".strip()
        for s in coach.get("seasons") or []:
            if int(s.get("year") or 0) != int(season) or not name:
                continue
            recs.append(
                {
                    "season": int(season),
                    "coach": name,
                    "school": str(s.get("school") or ""),
                    "conference": s.get("conference"),
                    # CFBD can report fewer games than the record it ships for the
                    # same coach-season (Todd Berry, UL Monroe 2015: games 12,
                    # record 2-11), which fails load_coach_seasons' invariant and
                    # takes coach_tendencies down for every season refreshed after
                    # it. `games` is games coached, so the record is the floor;
                    # an in-progress season (0-0) still yields 0.
                    "games": max(
                        int(s.get("games") or 0),
                        int(s.get("wins") or 0) + int(s.get("losses") or 0),
                    ),
                    "wins": int(s.get("wins") or 0),
                    "losses": int(s.get("losses") or 0),
                }
            )
    if not recs:
        return pl.DataFrame(schema=COACH_SCHEMA)
    df = pl.DataFrame(recs)
    n_coaches = pl.len().over("school")
    total = pl.col("games").sum().over("school")
    share = pl.col("games") / pl.when(total > 0).then(total).otherwise(1)
    clean = (
        pl.when(n_coaches == 1)
        .then(True)
        .otherwise((total > 0) & (share >= CLEAN_ATTRIBUTION_SHARE))
    )
    part = [school for year, school in PART_SEASON if year == int(season)]
    return (
        df.with_columns(clean_attribution=clean & ~pl.col("school").is_in(part))
        .select(list(COACH_SCHEMA))
        .cast(COACH_SCHEMA)  # type: ignore[arg-type]
        .sort(["school", "coach"])
    )


def _renviron_key(name: str = "CFBD_API_KEY") -> str | None:
    pat = re.compile(rf"^\s*{re.escape(name)}\s*=\s*['\"]?([^'\"\s#]+)")
    for path in _RENVIRON:
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                m = pat.match(line)
                if m:
                    return m.group(1)
        except OSError:
            continue
    return None


def cfbd_api_key(api_key: str | None = None) -> str:
    """The CFBD key: explicit arg, then env, then ``.Renviron`` (read now, never echoed)."""
    key = api_key or os.environ.get("CFBD_API_KEY") or _renviron_key()
    if not key:
        raise RuntimeError(
            "CFBD_API_KEY is not set (env or ~/.Renviron); the coach refresh reads CFBD /coaches"
        )
    return key


def fetch_cfbd_coaches(
    season: int, *, api_key: str | None = None, url: str = CFBD_COACHES
) -> list[dict[str, Any]]:
    key = cfbd_api_key(api_key)
    req = urllib.request.Request(
        f"{url}?year={int(season)}",
        headers={**_UA, "Authorization": f"Bearer {key}", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read())
    if not isinstance(payload, list):
        # an error envelope with HTTP 200 must not read as "no coaches this season"
        raise TypeError(
            f"CFBD /coaches?year={season}: unexpected payload shape {type(payload).__name__}"
        )
    return payload


def refresh_coach_seasons(
    seasons: list[int],
    *,
    path: str | Path = COACH_SEASONS_CSV,
    api_key: str | None = None,
    fetch=fetch_cfbd_coaches,
) -> pl.DataFrame:
    """Replace the roster rows of ``seasons`` with CFBD's and rewrite the CSV.

    Other seasons are untouched (the vendored 2004-2025 rows carry a
    conference CFBD's coaches endpoint does not), and so are the
    :data:`HAND_ADDED` rows until CFBD names a coach for that school.
    """
    current = load_coach_seasons(path)
    fresh = [coach_rows_from_cfbd(fetch(s, api_key=api_key), s) for s in seasons]
    # a season CFBD returns nothing for keeps its vendored rows: an empty answer
    # (not yet published, transient gap) must never erase attribution
    replaced = [int(s) for s, f in zip(seasons, fresh) if f.height]
    for s, f in zip(seasons, fresh):
        if not f.height:
            print(f"coaches {s}: CFBD returned no coach-seasons; existing rows kept")
    named = {(int(s), school) for s, f in zip(seasons, fresh) for school in f["school"]}
    by_hand = [
        (pl.col("season") == s) & (pl.col("school") == school)
        for s, school in sorted(HAND_ADDED - named)
    ]
    kept = current.filter(
        pl.any_horizontal(~pl.col("season").is_in(replaced), *by_hand)
    )
    out = pl.concat(
        [kept, *[f for f in fresh if f.height]], how="vertical_relaxed"
    ).sort(["season", "school", "coach"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(path)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="cfb_data_build.coaches",
        description="refresh data/cfb_coach_seasons.csv from CFBD",
    )
    ap.add_argument("-s", "--start-year", type=int, required=True)
    ap.add_argument("-e", "--end-year", type=int, default=None)
    ap.add_argument("--path", default=str(COACH_SEASONS_CSV))
    args = ap.parse_args(argv)
    end = args.end_year if args.end_year is not None else args.start_year
    seasons = list(range(args.start_year, end + 1))
    out = refresh_coach_seasons(seasons, path=args.path)
    for s in seasons:
        n = out.filter(pl.col("season") == s)
        print(
            f"{s}: {n.height} coach-seasons, {n['clean_attribution'].sum()} cleanly attributed"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
