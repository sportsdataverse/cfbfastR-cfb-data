"""Build and publish the 2004 to 2014 seasons of ``cfb_matchup_line`` (ACC-2026-0213).

The released files started in 2015. These seasons are new files: one the release already holds
in another form stops the run, so nothing published is ever rewritten here. ``build`` reads
CFBD, so it needs ``CFBD_API_KEY``. ``publish`` uploads the built files and then checks that
every file released before it still has the bytes it had.

    python -m cfb_data_build.matchup_first_seasons build --released DIR --base OUT -s 2004 -e 2014
    python -m cfb_data_build.matchup_first_seasons publish --released DIR --base OUT -s 2004 -e 2014

``--released`` holds the released 2015 parquet: the new files must have its columns and types.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import polars as pl

from cfb_data_build.derived import SPECS
from cfb_data_build.io import write_dataset
from cfb_data_build.matchup_elo import CFP_FLOOR
from cfb_data_build.matchup_semifinals import released_path
from cfb_data_build.publish import (
    PUBLISH_REPOS,
    _dataset_files,
    _release_digests,
    _sha256,
    publish_dataset,
)

SPEC = SPECS["matchup_line"]
SEASONS = range(2004, 2015)
#: a game a team did not open its season with has features unless its earlier games have no plays;
#: 2004, with plays for two games in three, is the thinnest season
MIN_WITH_FEATURES = 0.75
#: what the released seasons average, with room on both sides: a swapped side, a percentage or a
#: count in the wrong unit does not land inside
RANGES = {
    "home_off_epa": (-0.10, 0.15),
    "home_def_epa": (-0.10, 0.15),
    "home_off_success_rate": (0.30, 0.55),
    "home_off_plays_per_game": (45, 90),
    "home_pregame_elo": (1300, 1700),
    "home_points": (20, 40),
}


def problems(new: pl.DataFrame, like: pl.DataFrame, season: int) -> list[str]:
    """What stops the upload of a season; empty = fit to publish."""
    found = []
    if new.schema != like.schema:
        found.append("the columns or types differ from the released 2015 file")
        return found
    if new["game_id"].n_unique() != new.height:
        found.append("a game is listed twice")
    if set(new["season"]) != {season}:
        found.append("a row of another season")
    playoff = new.filter(pl.col("game_type") != "regular").height
    if playoff != (3 if season == CFP_FLOOR else 0):
        found.append(f"{playoff} playoff games")
    if new["home_points"].null_count() + new["away_points"].null_count():
        found.append("a game without a score")
    later = new.filter(
        (pl.col("week") > 2) & (pl.col("season_type") == "regular")
    )
    for side in ("home", "away"):
        share = 1 - later[f"{side}_off_epa"].null_count() / max(later.height, 1)
        if share < MIN_WITH_FEATURES:
            found.append(f"only {share:.1%} of {side} teams have features after week 2")
    for col, (low, high) in RANGES.items():
        mean = new[col].mean()
        if mean is None or not low <= mean <= high:
            found.append(f"{col} averages {mean}, outside {low} to {high}")
    return found


def coverage(new: pl.DataFrame) -> dict[str, float]:
    """Per column a season lacks for some games, the share that has it, thinnest first."""
    share = {c: round(1 - new[c].null_count() / new.height, 3) for c in new.columns}
    return dict(sorted(((c, v) for c, v in share.items() if v < 1), key=lambda x: x[1]))


def build_season(season: int, like: pl.DataFrame, base: Path) -> list[str]:
    from cfb_data_build.matchup_build import build_matchup_line_season

    new = build_matchup_line_season(season)
    write_dataset(new, SPEC.dataset, season, SPEC.stem, base=base)
    means = {c: round(new[c].mean() or 0, 3) for c in RANGES}
    kinds = dict(new["game_type"].value_counts(sort=True).iter_rows())
    print(f"{season}: {new.height} games {kinds}, averages {means}")
    print(f"  share of games with a value: {coverage(new)}", flush=True)
    found = problems(new, like, season)
    for p in found:
        print(f"::error::{season} {p}", flush=True)
    return found


def released(
    digests: Callable[[str, str], dict[str, str] | None] = _release_digests,
) -> dict[str, dict[str, str]]:
    """Every data file of the tag with its sha256, per repository."""
    out = {}
    for repo in PUBLISH_REPOS:
        live = digests(SPEC.tag, repo)
        if not live:
            raise RuntimeError(f"{repo}:{SPEC.tag} lists no files")
        out[repo] = {n: d for n, d in live.items() if n.startswith(SPEC.stem)}
    return out


def publish(seasons: range, base: Path, *, dry_run: bool = False) -> int:
    before = released()
    built = {f.name: _sha256(f) for s in seasons for f in _dataset_files(SPEC, s, base)}
    for repo, files in before.items():
        # the same bytes are this run's own upload, started again
        if taken := sorted(n for n, d in built.items() if files.get(n, d) != d):
            print(f"::error::{repo}:{SPEC.tag} already has another {', '.join(taken)}")
            return 1
    for season in seasons:
        publish_dataset(SPEC, season, base=base, dry_run=dry_run)
    if dry_run:
        return 0
    bad = 0
    for repo, files in released().items():
        changed = sorted(n for n, d in before[repo].items() if files.get(n) != d)
        missing = sorted(n for n, d in built.items() if files.get(n) != d)
        for what, which in (("changed", changed), ("not uploaded", missing)):
            if which:
                bad = 1
                print(f"::error::{repo}:{SPEC.tag} {what}: {', '.join(which)}")
        print(
            f"{repo}:{SPEC.tag}: {len(files) - len(before[repo])} files added, "
            f"{len(before[repo]) - len(changed)} of {len(before[repo])} earlier files unchanged"
        )
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("build", "publish"))
    ap.add_argument("-s", "--start-year", type=int, required=True)
    ap.add_argument("-e", "--end-year", type=int, required=True)
    ap.add_argument("--base", type=Path, required=True, help="the built tree")
    ap.add_argument(
        "--released", type=Path, required=True, help="holds the released 2015 parquet"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="publish: name the uploads only"
    )
    args = ap.parse_args(argv)
    seasons = range(args.start_year, args.end_year + 1)
    if not seasons or seasons[0] not in SEASONS or seasons[-1] not in SEASONS:
        ap.error(f"seasons are {SEASONS[0]} to {SEASONS[-1]}")
    if args.action == "publish":
        return publish(seasons, args.base, dry_run=args.dry_run)
    like = pl.read_parquet(released_path(args.released, 2015))
    return 1 if [p for s in seasons for p in build_season(s, like, args.base)] else 0


if __name__ == "__main__":
    sys.exit(main())
