"""Republish past seasons of the team-summaries family, only if nothing unexpected moved.

The daily build rewrites the current season alone, so a producer fix reaches the older
seasons only when somebody rebuilds them. #219, #223 and #224 (2026-12-15/16) corrected
three things that 2004-2025 still publish the old way (ACC-2026-0625, ACC-2026-0340):

* ``conference`` was the opponent's on five neutral-site team seasons;
* ``_rank`` averaged ties (4.5, 4.5) instead of giving both the better rank (4, 4);
* ``pts_per_*`` scored a drive from ESPN's label instead of its plays.

:func:`compare` holds a rebuilt table against the released one and names every difference
those three do not explain; one is enough to stop the upload. One more is let through: teams
level but for float noise may swap places among themselves. It is a check on these corrections,
so a later producer change needs its own rule here, not a looser one. The deserved-win columns
have theirs (ACC-2026-0624, :func:`_luck_kind`).

    python -m cfb_data_build.summaries_republish check --released DIR --base cfb -s 2022 -e 2022
    python -m cfb_data_build.summaries_republish publish --base cfb -s 2004 -e 2025
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from cfb_data_build.config import SUMMARIES_REGISTRY, DatasetSpec
from cfb_data_build.derived import SPECS as DERIVED_SPECS
from cfb_data_build.io import dataset_stem
from cfb_data_build.paper_index import LUCK_COLUMNS
from cfb_data_build.publish import publish_dataset
from cfb_data_build.team_summaries import _attach_conference_percentiles

SPECS: dict[str, DatasetSpec] = {
    **SUMMARIES_REGISTRY,
    "team_summaries_weekly": DERIVED_SPECS["team_summaries_weekly"],
}

#: The columns that name a row, per table. Ranks are drawn within ``through_week`` only.
KEYS: dict[str, list[str]] = {
    "team_summaries": ["team_id"],
    "team_summaries_weekly": ["through_week", "team_id"],
    "passing": ["team_id", "player_id", "passer_player_name"],
    "rushing": ["team_id", "player_id", "rusher_player_name"],
    "receiving": ["team_id", "player_id", "receiver_player_name"],
}

#: Relative tolerance: the ridge behind the adjusted columns is a float solve.
_TOL = 1e-9


def _moved(old: pl.Series, new: pl.Series) -> pl.Series:
    """Rows whose value differs, null against value included."""
    if old.dtype.is_numeric() and new.dtype.is_numeric():
        a, b = old.cast(pl.Float64), new.cast(pl.Float64)
        return ((a - b).abs() > _TOL * (1 + a.abs())).fill_null(False) | (
            a.is_null() != b.is_null()
        )
    return old.ne_missing(new)


def _tie_rule_only(
    rows: pl.DataFrame, col: str, within: list[str], among: pl.Expr | None = None
) -> bool:
    """True when each old rank is the average of the tie the new one gives its best rank.

    Or when no rank moved, the released file being on the best rank already. It is one rule or
    the other for the whole column. ``among`` limits which rows must obey; every row still
    counts toward a tie.
    """
    ties = (
        rows.filter(pl.col(col).is_not_null())
        .with_columns(_n=pl.len().over([*within, col]))
        .filter(pl.lit(True) if among is None else among)
    )
    gap = ties[f"{col}__old"].cast(pl.Float64) - ties[col].cast(pl.Float64)
    same_nulls = (rows[col].is_null() == rows[f"{col}__old"].is_null()).all()
    averaged, best = (ties["_n"] - 1) / 2, 0.0
    return same_nulls and any(
        bool(((gap - rule).abs() < 1e-6).all()) for rule in (averaged, best)
    )


def _near_ties(rows: pl.DataFrame, col: str, within: list[str]) -> pl.Series | None:
    """The teams level on ``col`` but for float noise, each with its group's number.

    Two teams with the same games can have strengths of schedule 1e-17 apart, and that noise,
    which differs from one build to the next, decides who is 30th and who 31st. Null for a
    team level with nobody; an exact tie in both files is left to :func:`_tie_rule_only`.
    """
    if f"{col}__old" not in rows.columns or not rows[col].dtype.is_numeric():
        return None
    by = [*within, col]
    value = pl.col(col).cast(pl.Float64)
    first = [pl.col(c) != pl.col(c).shift(1) for c in within]
    apart = (value - value.shift(1)).abs() > _TOL * (1 + value.abs())
    groups = (
        rows.with_row_index("_row")
        .filter(pl.col(col).is_not_null() & pl.col(f"{col}__old").is_not_null())
        .sort(by)
        .with_columns(_g=pl.any_horizontal(apart, *first).fill_null(True).cum_sum())
        .with_columns(
            _spread=pl.max_horizontal(
                (pl.col(c).max() - pl.col(c).min()).over("_g")
                for c in (col, f"{col}__old")
            )
        )
        .select(
            "_row",
            # level in both files, and not exactly level in both
            _g=pl.when(
                (pl.col("_spread") > 0)
                & (pl.col("_spread") <= _TOL * (1 + value.abs()))
            ).then("_g"),
        )
    )
    return (
        rows.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("_row"))
        .join(groups, on="_row", how="left", maintain_order="left")
        .get_column("_g")
    )


def _noise_only(rows: pl.DataFrame, col: str, within: list[str]) -> bool:
    """True when a rank moved only by the tie rule and inside groups level but for noise."""
    near = _near_ties(rows, col.removesuffix("_rank"), within)
    if near is None or near.null_count() == near.len():
        return False
    rows = rows.with_columns(_g=near)
    if not _tie_rule_only(rows, col, within, among=pl.col("_g").is_null()):
        return False
    new, old = (pl.col(c).cast(pl.Float64) for c in (col, f"{col}__old"))
    # the rebuilt rank is the plain rank of the rebuilt value, one way round or the other
    value = pl.col(col.removesuffix("_rank"))
    ranks = [
        value.rank("min", descending=down).over(within or [pl.lit(1)]).cast(pl.Float64)
        for down in (False, True)
    ]
    if not any(rows.select(new.eq_missing(r).all()).item() for r in ranks):
        return False
    best = new.min().over("_g")
    last = best + pl.len().over("_g") - 1
    held = rows.filter(pl.col("_g").is_not_null()).select(
        old.is_between(best, last).fill_null(False).all()
    )
    return held.item()


def _points_problems(new: pl.DataFrame, within: list[str]) -> list[str]:
    """What the points columns must satisfy whatever a drive was scored from.

    Points are whole, so an average times its drives is too; the margin is offense less
    defense; the rank is the best rank of a tie.
    """
    over = within or [pl.lit(1)]
    problems = []
    for m in ("pts_per_drive", "pts_per_opp"):
        off, dfn, margin = (pl.col(f"{m}_{s}") for s in ("off", "def", "margin"))
        checks = {
            f"{m}_margin is not offense less defense": (margin - (off - dfn)).abs()
            > 1e-9
        }
        for side in ("off", "def"):
            total = pl.col(f"{m}_{side}") * pl.col(f"{m}_{side}_n")
            checks[f"{m}_{side} is not whole points over its drives"] = (
                total - total.round(0)
            ).abs() > 1e-6
        for side, best_high in (("off", True), ("def", False), ("margin", True)):
            rank = pl.col(f"{m}_{side}").rank("min", descending=best_high).over(over)
            checks[f"{m}_{side}_rank does not follow its value"] = (
                rank.cast(pl.Float64) - pl.col(f"{m}_{side}_rank").cast(pl.Float64)
            ).abs() > 1e-6
        for says, wrong in checks.items():
            n = new.select(wrong.fill_null(False).sum()).item()
            if n:
                problems.append(f"{says}: {n} rows")
    return problems


def _luck_teams(rows: pl.DataFrame) -> pl.Series | None:
    """Teams whose Paper Index games or wins moved: a game got its real winner, or was found."""
    counts = ("paper_index_games_n", "paper_index_wins")
    if not {f"{c}__old" for c in counts} <= set(rows.columns):
        return None
    games, wins = (_moved(rows[f"{c}__old"], rows[c]) for c in counts)
    return games | wins


def _luck_kind(
    rows: pl.DataFrame, col: str, hit: pl.Series, teams: pl.Series | None
) -> bool:
    """True when a deserved-win column moved only because a game's winner did.

    The ranks compare every team, so any may move; :func:`_luck_problems` holds them to
    their values.
    """
    if col not in LUCK_COLUMNS or col == "paper_index_span" or teams is None:
        return False
    if col.endswith("_rank"):
        return bool(teams.any())
    if col == "deserved_wins":  # a new winner moves no share; only a game found does
        teams = _moved(rows["paper_index_games_n__old"], rows["paper_index_games_n"])
    return not bool((hit & ~teams).any())


def _luck_problems(new: pl.DataFrame, within: list[str]) -> list[str]:
    """What the deserved-win columns must satisfy whoever won."""
    if not set(LUCK_COLUMNS) <= set(new.columns):
        return []
    wins, n = pl.col("paper_index_wins"), pl.col("paper_index_games_n")
    added = pl.col("deserved_wins") + pl.col("luck_wins")
    checks = {
        "deserved_wins and luck_wins do not add up to the wins": (added - wins).abs()
        > 1e-6,
        "more Paper Index wins than games": wins > n,
    }
    for c in ("luck_wins", "luck_z"):
        rank = pl.col(c).rank("min", descending=True).over(within or [pl.lit(1)])
        gap = rank.cast(pl.Float64) - pl.col(f"{c}_rank").cast(pl.Float64)
        checks[f"{c}_rank does not follow its value"] = gap.abs() > 1e-6
    return [
        f"{says}: {k} rows"
        for says, wrong in checks.items()
        if (k := new.select(wrong.fill_null(False).sum()).item())
    ]


def _conference_percentile_problems(new: pl.DataFrame, within: list[str]) -> list[str]:
    """Conference percentiles that do not follow from the table's own ranks and conferences."""
    cols = [c for c in new.columns if c.endswith("_conf_pct")]
    problems = []
    for part in new.partition_by(within) if within else [new]:
        again = _attach_conference_percentiles(part.drop(cols))
        for c in cols:
            n = int(_moved(again[c], part[c]).sum())
            if n:
                problems.append(f"{c} does not follow its rank: {n} rows")
    return problems


def _changed_cohort(rows: pl.DataFrame, within: list[str]) -> pl.Series:
    """Rows of a conference that a team left or joined, week by week."""
    moved = rows.filter(_moved(rows["conference__old"], rows["conference"]))
    cohorts = pl.concat(
        [
            moved.select(*within, conference=pl.col(c))
            for c in ("conference", "conference__old")
        ]
    ).unique()
    key = [*within, "conference"]
    return rows.select(
        pl.struct(key).is_in(cohorts.select(pl.struct(key)).to_series().implode())
    ).to_series()


def _beside_near_tie(
    rows: pl.DataFrame, col: str, hit: pl.Series, within: list[str]
) -> bool:
    """True when a conference percentile moved only beside a noise-level tie in its rank.

    That the percentile follows from the rank is :func:`_conference_percentile_problems`' job.
    """
    base = col.removesuffix("_conf_pct")
    near = _near_ties(rows, base, within)
    if near is None or "conference" not in rows.columns:
        return False
    if not _noise_only(rows, f"{base}_rank", within):
        return False
    key = [*within, "conference"]
    beside = rows.with_columns(_near=near.is_not_null()).select(
        pl.col("_near").any().over(key)
    )
    return not bool((hit & ~beside.to_series()).any())


def average_problems(averages: pl.DataFrame, teams: pl.DataFrame) -> list[str]:
    """League averages of the points columns that are not the FBS team table's own."""
    rows = averages.filter(
        pl.col("metric").str.contains("pts_per_", literal=True),
        pl.col("level") == "fbs",
    )
    problems = []
    for r in rows.to_dicts():
        own = teams[r["metric"]]
        want = {"mean": own.mean(), "median": own.median(), "sd": own.std()}
        problems += [
            f"{r['metric']} {k} is {r[k]}, the team table gives {v}"
            for k, v in want.items()
            if r[k] is None or abs(r[k] - v) > 1e-9
        ]
    return problems


def compare(
    table: str, old: pl.DataFrame, new: pl.DataFrame
) -> tuple[dict[str, int], list[str]]:
    """``(cells moved per kind, problems)`` of a rebuilt table against the released one."""
    if old.schema != new.schema:
        diff = sorted(set(old.schema.items()) ^ set(new.schema.items()), key=str)
        return {}, [f"schema differs: {diff[:6]}"]
    if old.height != new.height:
        return {}, [f"{old.height} released rows, {new.height} rebuilt"]
    # tables with no team or player row (percentiles, league averages) are written in a fixed order
    keys = KEYS.get(table)
    if keys is None:
        rows = pl.concat([new, old.rename(lambda c: f"{c}__old")], how="horizontal")
    else:
        # a few players carry no id and one name twice: number the repeats, best first in both files
        nth = pl.int_range(pl.len()).over(keys).alias("_nth")
        rows = new.with_columns(nth).join(
            old.with_columns(nth).rename(
                {c: f"{c}__old" for c in old.columns if c not in keys}
            ),
            on=[*keys, "_nth"],
            how="inner",
            nulls_equal=True,
        )
        if rows.height != new.height:
            return {}, [
                f"{new.height - rows.height} rows have no released row with the same id"
            ]

    within = ["through_week"] if "through_week" in new.columns else []
    # a percentile inside a conference moves only where a team changed conference
    cohort = _changed_cohort(rows, within) if keys else None
    luck_teams = _luck_teams(rows)
    # league_averages is long: the metric's name is a value, not a column
    points_rows = (
        rows["metric"].str.contains("pts_per_", literal=True)
        if table == "league_averages"
        else None
    )
    counts: dict[str, int] = {}
    problems: list[str] = []
    for col in new.columns:
        if keys and col in keys:
            continue
        hit = _moved(rows[f"{col}__old"], rows[col])
        n = int(hit.sum())
        if not n:
            continue
        lost = (rows[col].is_null() != rows[f"{col}__old"].is_null()).any()
        if (
            "pts_per_" in col
            # a sample size never moves, and only a cohort percentile may gain or lose a value
            and not col.endswith("_n")
            and (col.endswith("_conf_pct") or not lost)
        ):
            kind = "points per drive"
        elif _luck_kind(rows, col, hit, luck_teams):
            kind = "deserved wins"
        elif col == "conference" and keys:
            kind = "conference"
        elif (
            col.endswith("_conf_pct")
            and cohort is not None
            and not bool((hit & ~cohort).any())
        ):
            kind = "conference percentile"
        elif col.endswith("_rank") and _tie_rule_only(rows, col, within):
            kind = "tied rank"
        elif col.endswith("_rank") and _noise_only(rows, col, within):
            kind = "tied rank, level but for float noise"
        elif col.endswith("_conf_pct") and _beside_near_tie(rows, col, hit, within):
            kind = "conference percentile of a rank level but for float noise"
        elif (
            points_rows is not None
            and col in ("mean", "median", "sd")
            and not lost
            and not bool((hit & ~points_rows).any())
        ):
            kind = "points per drive"
        else:
            problems.append(f"{col}: {n} rows moved")
            continue
        counts[kind] = counts.get(kind, 0) + n
    if table.startswith("team_summaries"):
        problems += _points_problems(new, within)
        problems += _luck_problems(new, within)
        problems += _conference_percentile_problems(new, within)
    return counts, problems


def wrong_conferences(teams: pl.DataFrame, schedule: pl.DataFrame) -> list[tuple]:
    """``(team_id, table's conference, schedule's conferences)`` wherever the two disagree."""
    sides = pl.concat(
        [
            schedule.select(
                pl.col(f"{s}_id").cast(pl.Int64).alias("team_id"),
                pl.col(f"{s}_conference").alias("scheduled"),
            )
            for s in ("home", "away")
        ]
    )
    listed = sides.group_by("team_id").agg(pl.col("scheduled").unique().sort())
    return (
        teams.select("team_id", "conference")
        .unique()
        .join(listed, on="team_id", how="left")
        .filter(~pl.col("conference").is_in(pl.col("scheduled")).fill_null(False))
        .sort("team_id")
        .rows()
    )


def _released_schedule(season: int) -> pl.DataFrame:
    """The published schedule, retried: an upload takes a file down for a moment.

    The loader answers a season it cannot find with an empty frame, which would read
    as every team having the wrong conference (2016, 2026-12-25: the schedules were
    being republished during the check).
    """
    from sportsdataverse.cfb import load_cfb_schedule

    from cfb_data_build.derived import _retry

    def load() -> pl.DataFrame:
        schedule = load_cfb_schedule(seasons=[season])
        if schedule.is_empty():
            raise RuntimeError("the release has no rows")
        return schedule

    schedule = _retry(load, what=f"cfb_schedules {season}")
    if schedule is None:
        raise SystemExit(
            f"cfb_schedules {season} could not be read: run the check again"
        )
    return schedule


def check(released: Path, base: Path, seasons: range) -> int:
    """Print what moved, table by table, and return how many problems there are."""
    bad = 0
    for season in seasons:
        schedule = _released_schedule(season)
        teams = None
        for table, spec in SPECS.items():
            name = f"{dataset_stem(spec.stem, season)}.parquet"
            old, new = (
                released / spec.tag / name,
                base / spec.dataset / "parquet" / name,
            )
            if not (old.exists() and new.exists()):
                counts, problems = {}, [f"missing: {old if not old.exists() else new}"]
            else:
                frame = pl.read_parquet(new)
                counts, problems = compare(table, pl.read_parquet(old), frame)
                if table == "team_summaries":
                    teams = frame
                if table == "league_averages" and teams is not None:
                    problems += average_problems(frame, teams)
                if table in KEYS:
                    problems += [
                        f"conference {r}" for r in wrong_conferences(frame, schedule)
                    ]
            bad += len(problems)
            print(f"{season} {table}: {counts or 'no change'}", flush=True)
            for p in problems:
                print(f"::error::{season} {table}: {p}", flush=True)
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("check", "publish"))
    ap.add_argument("-s", "--start-year", type=int, required=True)
    ap.add_argument("-e", "--end-year", type=int, required=True)
    ap.add_argument("--base", type=Path, default=Path("cfb"), help="the rebuilt tree")
    ap.add_argument(
        "--released", type=Path, help="check: the released parquets, one folder per tag"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="publish: name the uploads only"
    )
    args = ap.parse_args(argv)
    seasons = range(args.start_year, args.end_year + 1)
    if args.action == "check":
        if args.released is None:
            ap.error("check needs --released")
        return 1 if check(args.released, args.base, seasons) else 0
    for season in seasons:
        for spec in SPECS.values():
            publish_dataset(spec, season, base=args.base, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
