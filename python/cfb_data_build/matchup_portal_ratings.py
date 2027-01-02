"""Republish ``cfb_team_portal`` with the ratings from the time of each move (NM-1060).

The released seasons value a transfer by the stars ``cfb_recruits`` had before its own fix, and the daily
build writes the current season only. ``build`` rebuilds the seasons with the same builder and stops when
anything but the three talent columns differs from the released file. ``publish`` uploads what it wrote.

    python -m cfb_data_build.matchup_portal_ratings build --released DIR --base OUT -s 2015 -e 2026
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from cfb_data_build.matchup_recruit_ratings import path
from cfb_data_build.publish import publish_dataset, require_same_release
from cfb_data_build.recruiting import (
    RECRUITING_SPECS,
    TEAM_PORTAL_FIRST_SEASON,
    build_recruiting,
)

PORTAL = RECRUITING_SPECS["team_portal"]
TALENT = ("transfer_talent_in", "transfer_talent_out", "net_transfer_talent")


def problems(old: pl.DataFrame, new: pl.DataFrame) -> list[str]:
    """What stops the upload of a season; empty = only the value of the transfers changed."""
    if old.schema != new.schema:
        return ["the columns or types changed"]
    if not old.drop(TALENT).equals(new.drop(TALENT)):
        return ["a team or a count changed"]
    if new.select(TALENT).null_count().sum_horizontal()[0]:
        return ["a talent column has blanks"]
    return []


def moves(old: pl.DataFrame, new: pl.DataFrame) -> dict[str, object]:
    """How far a season's net talent, and the rank it gives, moved."""
    was, now = old["net_transfer_talent"], new["net_transfer_talent"]
    ranks = [x.rank("min", descending=True).cast(pl.Int64) for x in (was, now)]
    places = (ranks[0] - ranks[1]).abs()
    return {
        "season": new["season"][0],
        "teams": new.height,
        "changed": ((was - now).abs() > 1e-9).sum(),
        "mean_change": round((was - now).abs().mean(), 1),
        "most": (was - now).abs().max(),
        "spread_before": round(was.std(), 1),
        "spread_after": round(now.std(), 1),
        "places_10": (places >= 10).sum(),
        "most_places": places.max(),
    }


def build(seasons: range, released: Path, base: Path) -> int:
    # the portal reads no saved pages, so the root is only there for the signature
    failed = build_recruiting(
        "team_portal", seasons[0], seasons[-1], raw_root=released, base=str(base)
    )
    found = [f"{season} {what}" for season, what in failed]
    table = []
    for s in seasons if not failed else ():
        old, new = (pl.read_parquet(path(r, PORTAL, s)) for r in (released, base))
        wrong = problems(old, new)
        found += [f"portal {s}: {p}" for p in wrong]
        if not wrong:
            table.append(moves(old, new))
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, tbl_width_chars=300, tbl_formatting="MARKDOWN"
    ):
        print("\nThe portal seasons\n")
        print(pl.DataFrame(table))
    for p in found:
        print(f"::error::{p}", flush=True)
    return 1 if found else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("build", "publish"))
    ap.add_argument("-s", "--start-year", type=int, required=True)
    ap.add_argument("-e", "--end-year", type=int, required=True)
    ap.add_argument("--base", type=Path, required=True, help="the rebuilt tree")
    ap.add_argument(
        "--released", type=Path, required=True, help="the released parquets"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="publish: name the uploads only"
    )
    args = ap.parse_args(argv)
    seasons = range(args.start_year, args.end_year + 1)
    if not seasons or seasons[0] < TEAM_PORTAL_FIRST_SEASON:
        ap.error(f"the portal seasons start in {TEAM_PORTAL_FIRST_SEASON}")
    if args.action == "build":
        return build(seasons, args.released, args.base)
    for s in seasons:
        if not args.dry_run:
            require_same_release(
                PORTAL, s, path(args.released, PORTAL, s), base=args.base
            )
        publish_dataset(PORTAL, s, base=args.base, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
