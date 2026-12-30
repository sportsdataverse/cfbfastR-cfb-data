"""Head coach of every college football team-game, from each coach's record and the results.

:mod:`cfb_data_build.coaches` keeps CFBD's roster: one row per coach and school-season with
the games, wins and losses that are theirs. Most school-seasons have one coach. In the others
the records say who coached which games once they are laid over the season's results in
order: a fired coach who went 1-4 has the first five games when no other cut gives 1-4 and
the interim's own record. :func:`game_coaches` does that for a season.

* The cut that gives each coach their own record counts, or the nearest one when the records
  and the results differ by a game. Where several fit, a game is given to a coach only when
  they all agree on it.
* A coach who was there the season before goes first, one who stays for the next goes last.
* CFBD leaves some interims out. The games one listed coach's record does not cover have
  no coach here, unless ``data/cfb_coach_runs.csv`` names one.
* ``data/cfb_coach_runs.csv`` holds the runs of games checked by hand, by date: interims
  CFBD leaves out, suspensions, and bowls it credits to the coach who had already left. It
  wins. A run with no coach is one that two shared.
* The newest season's records lag its games, so the games after them go to the coach whose
  run is last. An interim listed before the fired coach's last game is counted has that game
  until it is.

A game is the coach's whose official record holds it. Ryan Day has Ohio State's first three of
2018 and Biff Poggi Michigan's third and fourth of 2025. Michigan's last three of the 2023
regular season stay with the suspended Jim Harbaugh, because the NCAA credits them to him.

A team-season with no usable record keeps no coach rather than a guess.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations, permutations
from pathlib import Path

import polars as pl

from cfb_data_build.coaches import load_coach_seasons, school_team_ids

COACH_RUNS_CSV = Path(__file__).resolve().parents[2] / "data" / "cfb_coach_runs.csv"
RUN_SCHEMA: dict[str, type[pl.DataType]] = {
    "season": pl.Int64,
    "school": pl.Utf8,
    "coach": pl.Utf8,
    "first_date": pl.Date,
    "last_date": pl.Date,
}
GAME_COACH_SCHEMA: dict[str, type[pl.DataType]] = {
    "season": pl.Int64,
    "game_id": pl.Int64,
    "team_id": pl.Int64,
    "coach": pl.Utf8,
}
#: scheduled, never played: a finished season with one of these is not still being played
_NOT_PLAYED = ("STATUS_CANCELED", "STATUS_POSTPONED", "STATUS_FORFEIT")
#: how far a season's records may be from its results in all and still place a cut
MAX_MISS = 2
Record = tuple[int, int]
#: one cut of a season: (coach index, first game, end) per run of games
Cut = tuple[tuple[int, int, int], ...]


def load_coach_runs(path: str | Path = COACH_RUNS_CSV) -> pl.DataFrame:
    """The hand-checked runs of games; both dates are in the run."""
    p = Path(path)
    if not p.exists():
        return pl.DataFrame(schema=RUN_SCHEMA)
    return pl.read_csv(p, schema_overrides=RUN_SCHEMA).select(list(RUN_SCHEMA))


def team_results(schedule: str | Path, season: int) -> pl.DataFrame:
    """``(team_id, game_id, date, result, played)`` in play order; ``result`` is W, L or T.

    ``date`` is the kickoff's day in US Eastern time, which is what a source prints.
    """
    games = (
        pl.scan_parquet(str(schedule))
        .filter(pl.col("season").cast(pl.Int64) == int(season))
        .filter(~pl.col("status_type_name").is_in(_NOT_PLAYED).fill_null(False))
        .select(
            pl.col("game_id").cast(pl.Int64),
            pl.col("date").str.slice(0, 16).str.to_datetime("%Y-%m-%dT%H:%M").alias("kickoff"),
            pl.col("status_type_completed").fill_null(False).alias("played"),
            *(pl.col(f"{s}_id").cast(pl.Int64) for s in ("home", "away")),
            *(pl.col(f"{s}_score").cast(pl.Int64, strict=False) for s in ("home", "away")),
        )
        .collect()
        .unique("game_id")
    )
    sides = [
        games.select(
            "game_id",
            "kickoff",
            "played",
            pl.col(f"{me}_id").alias("team_id"),
            pl.when(pl.col(f"{me}_score") > pl.col(f"{them}_score"))
            .then(pl.lit("W"))
            .when(pl.col(f"{me}_score") < pl.col(f"{them}_score"))
            .then(pl.lit("L"))
            .otherwise(pl.lit("T"))
            .alias("result"),
        )
        for me, them in (("home", "away"), ("away", "home"))
    ]
    return (
        pl.concat(sides)
        .drop_nulls(["team_id", "kickoff"])
        .sort("team_id", "kickoff", "game_id")
        .with_columns(
            pl.col("kickoff")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York")
            .dt.date()
            .alias("date")
        )
        .select("team_id", "game_id", "date", "result", "played")
    )


def _cuts(games: int, coaches: int) -> Iterator[Cut]:
    """Every cut of ``games`` with one run per coach. A coach who came back is a checked run."""
    for order in permutations(range(coaches)):
        for at in combinations(range(1, games), coaches - 1):
            edges = (0, *at, games)
            yield tuple((who, edges[i], edges[i + 1]) for i, who in enumerate(order))


def record_cuts(results: list[str], records: list[Record | None]) -> list[Cut]:
    """The cuts closest to each coach's own record; ``None`` is a coach whose record nobody lists.

    They may miss by :data:`MAX_MISS` wins and losses in all, because a record can lack a game
    ESPN counts, or count one twice.
    """

    def miss(cut: Cut) -> int:
        off = 0
        for who, a, b in cut:
            record = records[who]
            if record is not None:
                mine = results[a:b]
                off += abs(mine.count("W") - record[0]) + abs(mine.count("L") - record[1])
        return off

    found: dict[int, list[Cut]] = {}
    for cut in _cuts(len(results), len(records)):
        off = miss(cut)
        if off <= MAX_MISS:
            found.setdefault(off, []).append(cut)
    return found[min(found)] if found else []


def assign_games(
    results: list[str],
    coaches: list[dict],
    *,
    live: bool = False,
) -> list[int | None]:
    """The index in ``coaches`` of each game's coach, ``None`` where the records do not say.

    Each coach is ``{"record": (wins, losses) or None, "before": bool, "after": bool}``: their own
    record, ``None`` when CFBD has not counted it yet, and whether they had the job the season
    before and the season after.
    """
    n = len(results)
    if n == 0:
        return []
    records: list[Record | None] = [c["record"] for c in coaches]
    counted = sum(sum(r) for r in records if r is not None) + results.count("T")
    if len(coaches) == 1:
        wins, losses = records[0] or (n, n)
        short = (results.count("W") - wins, results.count("L") - losses)
        if live or min(short) < 0 or sum(short) == 0:
            return [0] * n  # records lag while the season is played
        if sum(short) == 1 and coaches[0]["after"]:
            return [0] * n  # a game ESPN counts and the record does not
        records.append(None)
    elif counted >= n and None in records:
        # the counted coaches have every game so far: the one with no record waits for a first one
        have = [i for i, r in enumerate(records) if r is not None]
        inner = assign_games(results, [coaches[i] for i in have], live=live)
        return [have[w] if w is not None else None for w in inner]
    elif live and counted < n and None not in records:
        head = assign_games(results[:counted], coaches)
        return head + [head[-1] if head else None] * (n - counted)
    cuts = record_cuts(results, records)
    first = {i for i, c in enumerate(coaches) if c["before"] and not c["after"]}
    # a coach CFBD has not counted a game for took over after the ones it has
    last = {i for i, c in enumerate(coaches) if c["record"] is None} or {
        i for i, c in enumerate(coaches) if c["after"] and not c["before"]
    }
    ordered = [
        cut for cut in cuts if (not first or cut[0][0] in first) and (not last or cut[-1][0] in last)
    ]
    out: list[int | None] = []
    for g in range(n):
        who = {w for cut in ordered or cuts for w, a, b in cut if a <= g < b}
        only = who.pop() if len(who) == 1 else None
        out.append(only if only is not None and only < len(coaches) else None)
    return out


def game_coaches(
    season: int,
    schedule: str | Path,
    roster: pl.DataFrame | None = None,
    runs: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """``(season, game_id, team_id, coach)``: one row per team-game whose head coach is known.

    Games not finished yet are in it, so a build during a game, or before the first, keeps its plays.
    """
    season = int(season)
    roster = load_coach_seasons() if roster is None else roster
    runs = load_coach_runs() if runs is None else runs
    held = set(roster.select("season", "school", "coach").iter_rows())
    # the season's own name of a school comes first, and decides if the roster names a team twice
    ids = school_team_ids(schedule, season)
    listed = roster.filter(pl.col("season") == season)
    missed = listed.join(ids, on="school", how="anti")["school"].unique().sort().to_list()
    if missed:
        print(f"  coaches {season}: no team in the schedule for {missed}")
    schools = ids.join(listed.select("school").unique(), on="school", maintain_order="left").unique(
        "team_id", keep="first", maintain_order=True
    )
    results = team_results(schedule, season).partition_by("team_id", as_dict=True)
    # the newest season's records can lag its bowls, and who stays is not known yet
    live = season >= int(roster["season"].max() or season)  # type: ignore[arg-type]
    rows: list[tuple[int, int, int, str]] = []
    unknown = 0
    for team_id, school in schools.select("team_id", "school").iter_rows():
        games = results.get((team_id,))
        if games is None:
            continue
        played = games.filter("played")
        people = listed.filter(pl.col("school") == school).sort("coach").to_dicts()
        coaches = [
            {
                "record": (p["wins"], p["losses"]) if p["games"] else None,
                "before": (season - 1, school, p["coach"]) in held,
                "after": (season + 1, school, p["coach"]) in held,
            }
            for p in people
        ]
        # ESPN lists some games under two ids (Wisconsin's 2012 title game): one day, one game
        days = games.sort("date", ~pl.col("played")).unique("date", keep="first", maintain_order=True)
        results_so_far = days.filter("played")["result"].to_list()
        who = assign_games(results_so_far, coaches, live=live or played.height < games.height)
        # a game not finished is the coach's CFBD has listed and not counted one for, else the last one's
        new = [i for i, p in enumerate(people) if not p["games"] and i not in who]
        upcoming = new[0] if len(new) == 1 else who[-1] if who else None
        placed = iter(who)
        turns = [next(placed) if done else upcoming for done in days["played"]]
        names = [people[w]["coach"] if w is not None else None for w in turns]
        for r in runs.filter((pl.col("season") == season) & (pl.col("school") == school)).iter_rows(named=True):
            names = [
                r["coach"] if r["first_date"] <= day <= r["last_date"] else name
                for name, day in zip(names, days["date"], strict=True)
            ]
        on_day = dict(zip(days["date"], names, strict=True))
        known = [on_day[day] for day in games["date"]]
        unknown += known.count(None)
        rows += [
            (season, game, team_id, name)
            for game, name in zip(games["game_id"], known, strict=True)
            if name is not None
        ]
    if unknown:
        print(f"  coaches {season}: {unknown} team-game(s) with no known head coach")
    return pl.DataFrame(rows, schema=GAME_COACH_SCHEMA, orient="row")
