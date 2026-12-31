"""Fill the empty quarterback cells of the released ``cfb_matchup_line`` files (NM-1058).

The quarterback table names some schools in a way that matched nothing when the finished seasons
were built (Connecticut, Florida International, UT San Antonio, San José State), so their five
quarterback columns are empty. The table already has those rows and ``MASCOT_ALIASES`` now matches
them; the daily build writes the current season alone, so finished seasons are filled here.

Only an empty cell is ever filled: a value the released file has stays, and what the table would
have moved is printed. Nothing else is rebuilt, so this reads the released file and the table in
``data/`` and no API. A season with nothing to fill is not written, and so not uploaded.

    python -m cfb_data_build.matchup_quarterbacks build --released DIR --base OUT -s 2015 -e 2019
    python -m cfb_data_build.matchup_quarterbacks publish --released DIR --base OUT -s 2015 -e 2019
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from cfb_data_build.derived import SPECS
from cfb_data_build.io import write_dataset
from cfb_data_build.matchup_reference import (
    MASCOT_ALIASES,
    load_qb_starters,
    match_team_names,
)
from cfb_data_build.matchup_semifinals import released_path
from cfb_data_build.publish import publish_dataset, require_same_release
from cfb_data_build.summaries_republish import _moved

SPEC = SPECS["matchup_line"]
SEASONS = range(2004, 2026)  # the finished seasons
SIDES = ("home", "away")
QB_COLS = ("athlete_id", "qb_name", "returning_qb", "qb_starter_years", "qb_games")


def quarterbacks(old: pl.DataFrame, table: pl.DataFrame) -> pl.DataFrame:
    """The season's table rows keyed by the released file's own ``join_name``."""
    names = pl.concat(
        [old.select(join_name=f"{side}_join_name") for side in SIDES]
    ).drop_nulls()
    matched, _ = match_team_names(
        table, names["join_name"].unique().sort().to_list(), aliases=MASCOT_ALIASES
    )
    out = matched.select("team", *QB_COLS)
    if out["team"].n_unique() != out.height:
        raise ValueError("the quarterback table has two rows for one team")
    return out


def fill(old: pl.DataFrame, qbs: pl.DataFrame) -> pl.DataFrame:
    """The released season with its empty quarterback blocks taken from the table."""
    new = old
    for side in SIDES:
        block = qbs.rename({c: f"{c}__table" for c in QB_COLS})
        empty = pl.all_horizontal(pl.col(f"{side}_{c}").is_null() for c in QB_COLS)
        new = (
            new.join(
                block,
                left_on=f"{side}_join_name",
                right_on="team",
                how="left",
                maintain_order="left",
            )
            .with_columns(
                pl.when(empty)
                .then(pl.col(f"{c}__table").cast(old.schema[f"{side}_{c}"]))
                .otherwise(pl.col(f"{side}_{c}"))
                .alias(f"{side}_{c}")
                for c in QB_COLS
            )
            .select(old.columns)
        )
    return new


def filled(old: pl.DataFrame, new: pl.DataFrame) -> dict[str, int]:
    """Per school, how many of its games got a quarterback."""
    parts = [
        pl.DataFrame({"team": new[f"{side}_team"]}).filter(
            old[f"{side}_qb_name"].is_null() & new[f"{side}_qb_name"].is_not_null()
        )
        for side in SIDES
    ]
    counts = pl.concat(parts).group_by("team").len().sort("len", "team")
    return dict(counts.iter_rows())


def problems(old: pl.DataFrame, new: pl.DataFrame) -> list[str]:
    """What stops the upload of a season; empty = only empty quarterback blocks were filled."""
    if new.schema != old.schema or new.height != old.height:
        return ["the columns, types or number of games changed"]
    found = []
    ours = {f"{side}_{c}" for side in SIDES for c in QB_COLS}
    rest = [c for c in old.columns if c not in ours]
    if not new.select(rest).equals(old.select(rest)):
        found.append("a column that is not a quarterback one changed")
    for c in sorted(ours):
        if (old[c].is_not_null() & old[c].ne_missing(new[c])).any():
            found.append(f"a released {c} changed")
    for side in SIDES:
        have = new.select(f"{side}_{c}" for c in QB_COLS).select(
            pl.sum_horizontal(pl.all().is_not_null())
        )
        if not have.to_series().is_in([0, len(QB_COLS)]).all():
            found.append(f"a {side} quarterback is there in part")
        # one quarterback per team and season: a wrong match would show as a second one
        per_team = new.group_by(f"{side}_team").agg(
            pl.col(f"{side}_athlete_id").drop_nulls().n_unique()
        )
        if per_team[f"{side}_athlete_id"].max() > 1:
            found.append(f"a {side} team has two quarterbacks")
    return found


def drift(old: pl.DataFrame, qbs: pl.DataFrame) -> dict[str, int]:
    """Per column, how many released cells the table holds another value for (not written)."""
    blank = old.with_columns(
        pl.lit(None, old.schema[f"{side}_{c}"]).alias(f"{side}_{c}")
        for side in SIDES
        for c in QB_COLS
    )
    table = fill(blank, qbs)
    moved = {}
    for side in SIDES:
        for c in QB_COLS:
            col = f"{side}_{c}"
            have = old[col].is_not_null()
            moved[col] = int(
                _moved(old[col].filter(have), table[col].filter(have)).sum()
            )
    return {c: n for c, n in moved.items() if n}


def build_season(season: int, released: Path, base: Path) -> list[str]:
    old = pl.read_parquet(released_path(released, season))
    table = load_qb_starters().filter(pl.col("season") == season)
    qbs = quarterbacks(old, table)
    new = fill(old, qbs)
    got = filled(old, new)
    left = sum(new[f"{side}_qb_name"].null_count() for side in SIDES)
    print(f"{season}: {old.height} games, filled {got or 'nothing'}, {left} left empty")
    print(
        f"  the table differs from a released value in (not written): {drift(old, qbs)}"
    )
    found = problems(old, new)
    for p in found:
        print(f"::error::{season} {p}", flush=True)
    if got and not found:
        write_dataset(new, SPEC.dataset, season, SPEC.stem, base=base)
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("build", "publish"))
    ap.add_argument("-s", "--start-year", type=int, required=True)
    ap.add_argument("-e", "--end-year", type=int, required=True)
    ap.add_argument("--base", type=Path, required=True, help="the filled tree")
    ap.add_argument(
        "--released", type=Path, required=True, help="the released parquets"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="publish: name the uploads only"
    )
    args = ap.parse_args(argv)
    seasons = range(args.start_year, args.end_year + 1)
    if not seasons or seasons[0] not in SEASONS or seasons[-1] not in SEASONS:
        ap.error(f"seasons are {SEASONS[0]} to {SEASONS[-1]}")
    if args.action == "build":
        bad = [p for s in seasons for p in build_season(s, args.released, args.base)]
        return 1 if bad else 0
    built = [s for s in seasons if released_path(args.base, s).exists()]
    if not built:
        print("::error::no season was filled, so there is nothing to upload")
        return 1
    for season in built:
        if not args.dry_run:
            require_same_release(
                SPEC, season, released_path(args.released, season), base=args.base
            )
        publish_dataset(SPEC, season, base=args.base, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
