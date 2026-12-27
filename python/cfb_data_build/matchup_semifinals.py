"""Put the CFP semifinals of 2015 to 2023 back into the released ``cfb_matchup_line`` files.

They were dropped as bowls (``matchup_elo.is_playoff`` says why), two a season. The daily build
writes the current season alone, so finished seasons are fixed here: the season is built again
(this reads CFBD, so it needs ``CFBD_API_KEY``), its two semifinal rows are added to the released
file, and every released row stays as it is. CFBD revises old games, so a plain rebuild would
also move columns that have nothing to do with this. What it would have moved is printed.

    python -m cfb_data_build.matchup_semifinals build --released DIR --base OUT -s 2015 -e 2023
    python -m cfb_data_build.matchup_semifinals publish --released DIR --base OUT -s 2015 -e 2023
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from cfb_data_build.derived import SPECS
from cfb_data_build.io import dataset_stem, write_dataset
from cfb_data_build.publish import publish_dataset, require_same_release
from cfb_data_build.summaries_republish import _moved

SPEC = SPECS["matchup_line"]
SEASONS = range(2015, 2024)  # 2024 on, the released files have every playoff game
PLAYOFF = pl.col("game_type") == "playoff"


def released_path(released: Path, season: int) -> Path:
    return (
        released
        / SPEC.dataset
        / "parquet"
        / f"{dataset_stem(SPEC.stem, season)}.parquet"
    )


def add_semifinals(old: pl.DataFrame, fresh: pl.DataFrame) -> pl.DataFrame:
    """The released season plus the playoff games only the rebuilt one has."""
    extra = fresh.filter(PLAYOFF).join(old, on="game_id", how="anti")
    return pl.concat([old, extra.select(old.columns).cast(old.schema)]).sort(
        "season", "week", "game_id", maintain_order=True
    )


def _winner(game: dict) -> int:
    side = "home" if game["home_points"] > game["away_points"] else "away"
    return game[f"{side}_team_id"]


def problems(old: pl.DataFrame, new: pl.DataFrame) -> list[str]:
    """What stops the upload of a season; empty = only its semifinals were added."""
    found = []
    kept = pl.col("game_id").is_in(old["game_id"].implode())
    if new.schema != old.schema or not new.filter(kept).equals(old):
        found.append("a released row, its place or the schema changed")
    if new["game_id"].n_unique() != new.height:
        found.append("a game is listed twice")
    playoff = new.filter(PLAYOFF).sort("start_date").to_dicts()
    if len(playoff) != 3:
        return [*found, f"{len(playoff)} playoff games, expected 3"]
    *semis, final = playoff
    if {_winner(g) for g in semis} != {final["home_team_id"], final["away_team_id"]}:
        found.append("the semifinal winners did not play the title game")
    return found


def drift(old: pl.DataFrame, fresh: pl.DataFrame) -> dict[str, int]:
    """Per column, how many released games the rebuild holds another value for (not written)."""
    both = old.join(fresh, on="game_id", how="inner", suffix="__new")
    moved = {
        c: int(_moved(both[c], both[f"{c}__new"]).sum())
        for c in old.columns
        if c != "game_id"
    }
    return {c: n for c, n in moved.items() if n}


def build_season(season: int, released: Path, base: Path) -> list[str]:
    from cfb_data_build.matchup_build import build_matchup_line_season

    old = pl.read_parquet(released_path(released, season))
    fresh = build_matchup_line_season(season)
    new = add_semifinals(old, fresh)
    write_dataset(new, SPEC.dataset, season, SPEC.stem, base=base)
    added = new.join(old, on="game_id", how="anti")
    print(f"{season}: {old.height} to {new.height} games", flush=True)
    for g in added.to_dicts():
        empty = [c for c, v in g.items() if v is None]
        print(
            f"  {g['game_id']} {g['away_team']} {g['away_points']}, {g['home_team']} "
            f"{g['home_points']}, spread {g['spread']}, total {g['over_under']}, "
            f"{len(empty)} empty columns: {', '.join(empty)}"
        )
    print(f"  a full rebuild would also move (not written): {drift(old, fresh)}")
    found = problems(old, new)
    for p in found:
        print(f"::error::{season} {p}", flush=True)
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("build", "publish"))
    ap.add_argument("-s", "--start-year", type=int, required=True)
    ap.add_argument("-e", "--end-year", type=int, required=True)
    ap.add_argument("--base", type=Path, required=True, help="the rebuilt tree")
    ap.add_argument("--released", type=Path, required=True, help="the released parquets")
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
    for season in seasons:
        if not args.dry_run:
            require_same_release(
                SPEC, season, released_path(args.released, season), base=args.base
            )
        publish_dataset(SPEC, season, base=args.base, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
