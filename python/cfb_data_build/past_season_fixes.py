"""Rebuild past seasons of three datasets from their released files, after a producer fix.

The daily build writes the current season alone, so these fixes reach an older season only
when somebody rebuilds it. None of them needs the game finals: each table follows from
files that are already released.

* ``adv_defensive_players`` (ACC-2026-0621): interceptions and breakups from ``player_box``
  where the play text names nobody (:mod:`cfb_data_build.defensive_box_fill`).
* ``cfb_rosters`` (ACC-2026-0620): the new ``details_season`` column
  (:func:`cfb_data_build.rosters_espn.with_details_season`).
* ``paper_index_games`` (ACC-2026-0624): the winner from the final score
  (:func:`cfb_data_build.paper_index.with_final_scores`), rebuilt from the released pbp.

Every rebuilt table is held against the released one: a difference its fix does not explain
is a problem, and one problem stops the upload of every season. ``release_tree`` lays the
downloaded assets out as the build's own ``{dataset}/parquet`` tree.

    python -m cfb_data_build.past_season_fixes build --released DIR --base OUT -s 2004 -e 2025
    python -m cfb_data_build.past_season_fixes publish --base OUT -s 2004 -e 2025

``team_summaries`` carries the season sums of ``paper_index_games``: republish it afterwards
with :mod:`cfb_data_build.summaries_republish`. The poll fix re-reads ESPN instead:
``python -m cfb_data_build --dataset poll_analytics -s 2025 -e 2025 --publish``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from cfb_data_build.config import REGISTRY, DatasetSpec
from cfb_data_build.defensive_box_fill import STATS, fill_from_box
from cfb_data_build.derived import METADATA
from cfb_data_build.derived import SPECS as DERIVED_SPECS
from cfb_data_build.io import dataset_stem, gzip_csv, write_dataset
from cfb_data_build.paper_index import FINAL_SCORES, build_paper_index_games
from cfb_data_build.publish import publish_dataset
from cfb_data_build.rosters_espn import SPEC as ROSTERS_SPEC
from cfb_data_build.rosters_espn import with_details_season
from cfb_data_build.summaries_republish import _moved

SPECS: dict[str, DatasetSpec] = {
    "adv_defensive_players": REGISTRY["adv_defensive_players"],
    "cfb_rosters": ROSTERS_SPEC,
    "paper_index_games": DERIVED_SPECS["paper_index_games"],
}

_PLAYER_KEY = ["game_id", "def_pos_team_id", "player_name"]


def _same(old: pl.DataFrame, new: pl.DataFrame) -> bool:
    """Equal row for row; floats may differ by summation noise."""
    if old.schema != new.schema or old.height != new.height:
        return False
    return not any(_moved(old[c], new[c]).any() for c in old.columns)


def rosters_problems(old: pl.DataFrame, new: pl.DataFrame) -> list[str]:
    """Anything but the added ``details_season`` column."""
    problems = []
    if not _same(old.drop("details_season", strict=False), new.drop("details_season")):
        problems.append("a column other than details_season moved")
    early = new.filter(pl.col("details_season") < pl.col("season")).height
    if early or new["details_season"].null_count():
        problems.append("details_season is null or before the row's season")
    return problems


def defensive_problems(old: pl.DataFrame, new: pl.DataFrame) -> list[str]:
    """Anything but interceptions and breakups that went up to the box's count."""
    if old.schema != new.schema:
        return ["schema differs"]
    problems = []
    if new.select(_PLAYER_KEY).is_duplicated().any():
        problems.append("a player has two rows in one game")
    filled = {c for s in STATS for c in s.fills}
    ids = {*_PLAYER_KEY, "def_pos_team", "season", "week"}
    kept = [c for c in old.columns if c not in filled | ids]
    team_game = ["game_id", "def_pos_team_id"]

    def total(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
        return df.group_by(team_game).agg(pl.col(cols).sum())

    both = total(old, kept).join(
        total(new, kept), on=team_game, how="full", suffix="_new", coalesce=True
    )
    for c in kept:
        gap = pl.col(c).fill_null(0) - pl.col(f"{c}_new").fill_null(0)
        if n := both.filter(gap.abs() > 1e-6).height:
            problems.append(f"{c}: {n} team-games moved")
    counts = [s.count for s in STATS if s.count in old.columns]  # 2004 has no breakups
    both = total(old, counts).join(total(new, counts), on=team_game, how="left", suffix="_new")
    for c in counts:
        less = pl.col(f"{c}_new").fill_null(0) < pl.col(c).fill_null(0)
        if n := both.filter(less).height:
            problems.append(f"{c}: {n} team-games lost some")
    return problems


def paper_index_problems(
    old: pl.DataFrame, new: pl.DataFrame, pbp: pl.DataFrame
) -> list[str]:
    """Anything outside the games whose last play does not hold the final score."""
    if old.schema != new.schema:
        return ["schema differs"]
    last = pbp.group_by("game_id", maintain_order=True).agg(
        pl.col([*FINAL_SCORES, *FINAL_SCORES.values()]).last()
    )
    stale = last.filter(
        pl.any_horizontal(pl.col(r) != pl.col(f) for r, f in FINAL_SCORES.items())
    )["game_id"]
    rest = ~pl.col("game_id").is_in(stale.implode())
    by = ["game_id", "team_id"]
    if not _same(old.filter(rest).sort(by), new.filter(rest).sort(by)):
        return ["a game whose last play holds the final score moved"]
    problems = []
    if lost := set(old["game_id"]) - set(new["game_id"]):
        problems.append(f"{len(lost)} games lost: {sorted(lost)[:5]}")
    winners = (
        new.select("game_id", "team_id", "won")
        .join(last.select("game_id", *FINAL_SCORES.values()), on="game_id")
        .join(
            pbp.select("game_id", "homeTeamId", "awayTeamId").unique("game_id"),
            on="game_id",
        )
    )
    home, away = (pl.col(c) for c in FINAL_SCORES.values())
    margin = pl.when(pl.col("team_id") == pl.col("homeTeamId")).then(home - away)
    margin = margin.otherwise(away - home)
    if n := winners.filter((margin > 0) != pl.col("won").cast(pl.Boolean)).height:
        problems.append(f"{n} rows credit a team that did not win")
    return problems


def _path(tree: Path, dataset: str, stem: str, season: int) -> Path:
    return tree / dataset / "parquet" / f"{dataset_stem(stem, season)}.parquet"


def build_season(season: int, released: Path, base: Path) -> dict[str, list[str]]:
    """Rebuild and write the season's three tables; returns the problems per dataset."""

    def read(dataset: str, stem: str) -> pl.DataFrame:
        return pl.read_parquet(_path(released, dataset, stem, season))

    old = {d: read(d, s.stem) for d, s in SPECS.items()}
    pbp = pl.read_parquet(
        _path(released, "pbp", "play_by_play", season),
        columns=[
            "game_id",
            "homeTeamId",
            "awayTeamId",
            *FINAL_SCORES,
            *FINAL_SCORES.values(),
        ],
    )
    new = {
        "adv_defensive_players": fill_from_box(
            old["adv_defensive_players"],
            read("player_box", "player_box"),
            read("adv_team", "adv_team"),
        ),
        "cfb_rosters": with_details_season(old["cfb_rosters"], season, released),
        "paper_index_games": build_paper_index_games(season, base=str(released)),
    }
    problems = {
        "adv_defensive_players": defensive_problems(
            old["adv_defensive_players"], new["adv_defensive_players"]
        ),
        "cfb_rosters": rosters_problems(old["cfb_rosters"], new["cfb_rosters"]),
        "paper_index_games": paper_index_problems(
            old["paper_index_games"], new["paper_index_games"], pbp
        ),
    }
    for dataset, spec in SPECS.items():
        metadata = METADATA[dataset]() if dataset in METADATA else None
        paths = write_dataset(
            new[dataset], spec.dataset, season, spec.stem, base=base, metadata=metadata
        )
        if dataset == "cfb_rosters":
            gzip_csv(paths)
        print(
            f"{season} {dataset}: {old[dataset].height} rows released, "
            f"{new[dataset].height} rebuilt",
            flush=True,
        )
        for p in problems[dataset]:
            print(f"::error::{season} {dataset}: {p}", flush=True)
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("build", "publish"))
    ap.add_argument("-s", "--start-year", type=int, required=True)
    ap.add_argument("-e", "--end-year", type=int, required=True)
    ap.add_argument("--base", type=Path, required=True, help="the rebuilt tree")
    ap.add_argument("--released", type=Path, help="build: the released parquets")
    ap.add_argument("--dry-run", action="store_true", help="publish: name the uploads only")
    args = ap.parse_args(argv)
    seasons = range(args.start_year, args.end_year + 1)
    if args.action == "build":
        if args.released is None:
            ap.error("build needs --released")
        bad = [
            p
            for season in seasons
            for found in build_season(season, args.released, args.base).values()
            for p in found
        ]
        return 1 if bad else 0
    for season in seasons:
        for spec in SPECS.values():
            publish_dataset(spec, season, base=args.base, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
