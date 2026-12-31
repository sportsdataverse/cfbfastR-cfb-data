#!/usr/bin/env python
"""Build + (optionally) publish the CFB cross-source crosswalk artifacts.

Python sibling of this repo's R ``espn_cfb_0N_*_creation.R`` dataset builders.
Unlike those (which reshape ``final`` JSON), the crosswalk is built live by
**sportsdataverse-py** -- the ESPN x Fox x Yahoo matching logic is Python-only,
so this dataset is produced here in Python rather than R. It rebuilds the
crosswalks season-by-season, writes each to parquet, and -- with ``--upload`` --
pushes them to the ``cfb_crosswalk`` release tag on ``sportsdataverse-data``
(this repo's only publish target), which is exactly where the generated
``sportsdataverse.cfb.load_cfb_*_crosswalk()`` loaders read from.

Three datasets per season:

* **teams**    -> ``cfb_teams_crosswalk_{season}.parquet``
  (``sportsdataverse.cfb.cfb_teams_crosswalk``)
* **schedule** -> ``cfb_schedule_crosswalk_{season}.parquet``
  (``sportsdataverse.cfb.cfb_schedule_crosswalk``, full-season mode)
* **rosters**  -> ``cfb_rosters_crosswalk.parquet`` (single *current* snapshot)
  (``sportsdataverse.cfb.cfb_rosters_crosswalk`` is *per-team* and ESPN/Fox only
  expose the **current** roster -- ``season`` doesn't reach those endpoints -- so
  a per-season series would be the same current data relabeled by year. Instead
  this fans the builder out over the *current* season's ESPN<->Fox team-id pairs,
  tags each frame with ``espn_team_id`` / ``fox_team_id``, and writes one
  season-less table. The ``-s`` / ``-e`` range applies only to teams + schedule.)

Requirements:
    A Python env with ``sportsdataverse`` (>= the crosswalk release) + ``polars``
    installed, and the GitHub CLI (``gh``) authenticated for ``--upload``. The
    simplest path is the sibling ``cfbfastR-cfb-raw`` uv env::

        uv run --project ../cfbfastR-cfb-raw python scripts/build_cfb_crosswalk.py ...

    or any environment where ``pip install sportsdataverse`` has been run.

Usage::

    # build the current season locally, no upload (default)
    python scripts/build_cfb_crosswalk.py

    # build 2022-2024 and publish to the cfb_crosswalk release tag
    python scripts/build_cfb_crosswalk.py -s 2022 -e 2024 --upload

    # just the teams + schedule datasets for one season
    python scripts/build_cfb_crosswalk.py -s 2024 -e 2024 --datasets teams schedule

Publishing creates the release tag on first use (piggyback/gh uploads do NOT
create a missing tag -- it would otherwise retry "release not found" until it
gives up). Assets upload with ``--clobber`` so re-runs overwrite in place
(idempotent), consistent with this repo's daily dataset refresh.
"""

from __future__ import annotations

import argparse
import csv
import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import polars as pl

from sportsdataverse.cfb import (
    cfb_rosters_crosswalk,
    cfb_schedule_crosswalk,
    cfb_teams_crosswalk,
)
from sportsdataverse.cfb.cfb_schedule import most_recent_cfb_season
from sportsdataverse.release import upload_release_sidecars

from cfb_model_build.cfb_model_publish.artifacts import PKG_FUNCTION
from cfb_data_build.publish import _release_digests, _sha256, gh_retry, report_missing

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

logger = logging.getLogger("build_cfb_crosswalk")

DATASETS = ("teams", "schedule", "rosters")
DEFAULT_TAG = "cfb_crosswalk"
DEFAULT_REPO = "sportsdataverse/sportsdataverse-data"


# ---------------------------------------------------------------------------
# Per-dataset builders
# ---------------------------------------------------------------------------
def build_teams(season: int) -> pl.DataFrame:
    """The ESPN x Fox x Yahoo team-id crosswalk for ``season``."""
    return cfb_teams_crosswalk(season=season)


def build_schedule(season: int) -> pl.DataFrame:
    """The full-season ESPN x Fox x Yahoo game-id crosswalk for ``season``."""
    return cfb_schedule_crosswalk(season)  # week omitted -> whole season


#: Columns no live source serves any more, keyed by the id that still matches them: a rebuild keeps the
#: published value. ``yahoo_global_game_id`` came from Yahoo's editorial scoreboard, retired 2026-11-20;
#: shangrila has no counterpart, so the 2026-12-01 rebuilds blanked 2013-2026 until restored 2026-12-05.
CARRY_FORWARD = {"yahoo_global_game_id": "yahoo_game_id"}


def carry_forward(new: pl.DataFrame, path: Path) -> pl.DataFrame:
    """Fill ``new``'s null :data:`CARRY_FORWARD` columns from the file at ``path``, matched on their key.

    Only nulls are filled, so a value the source does serve always wins.
    """
    if not path.exists():
        return new
    on_disk = pl.read_parquet_schema(path)
    for col, key in CARRY_FORWARD.items():
        if col not in on_disk or key not in on_disk or key not in new.columns:
            continue
        old = pl.read_parquet(path, columns=[key, col]).drop_nulls().unique(key, keep="first")
        if old.height == 0:
            continue
        assert old.schema[key] == new.schema[key], f"{key}: {old.schema[key]} on disk vs {new.schema[key]} built"
        if col not in new.columns:
            new = new.with_columns(pl.lit(None, dtype=old.schema[col]).alias(col))
        new = (
            new.join(old.rename({col: "__old"}), on=key, how="left", maintain_order="left")
            .with_columns(pl.coalesce(col, "__old").alias(col))
            .drop("__old")
        )
    return new


def coverage_collapsed(new: pl.DataFrame, path: Path, col: str) -> bool:
    """True when ``path`` already holds ``col`` ids and ``new`` carries under half as many.

    A provider outage builds a frame whose id column is all null. Yahoo switched its
    editorial API off on 2026-11-20 ("scream test", ahead of end-of-life) and sdv-py
    reads a 404 week as an empty week, so a rebuild replaced every Yahoo game id in
    the published schedule crosswalk with nothing. Seasons Yahoo never covered hold
    no ids, so they are never guarded.
    """
    if not path.exists() or col not in pl.read_parquet_schema(path):
        return False
    old_n = pl.read_parquet(path, columns=[col])[col].is_not_null().sum()
    new_n = new[col].is_not_null().sum() if col in new.columns else 0
    return old_n > 0 and new_n * 2 < old_n


def reconcile_rosters(new: pl.DataFrame, previous: Path, season: int) -> pl.DataFrame:
    """Keep same-season Yahoo links on unchanged, unambiguous identities.

    Require the same ESPN team, Fox team, person key and at least one stable
    athlete ID. A Yahoo-only departure has no such anchor. Never replay a
    previous season's roster or move a link to a different team.
    """
    if not previous.exists():
        return new
    old = pl.read_parquet(previous)
    if "season" not in old or set(old["season"].unique()) != {season}:
        raise ValueError(f"invalid roster baseline for {season}")
    keys = [
        "espn_team_id",
        "fox_team_id",
        "person_key",
        "espn_athlete_id",
        "fox_athlete_id",
    ]
    yahoo = "yahoo_athlete_id"
    anchored = (
        pl.col("espn_athlete_id").is_not_null() | pl.col("fox_athlete_id").is_not_null()
    )
    if set(old["espn_team_id"].drop_nulls()) - set(new["espn_team_id"].drop_nulls()):
        raise ValueError("roster lost a team, keeping the previous snapshot")
    prior = (
        old.filter(anchored & pl.col(yahoo).is_not_null())
        .filter(pl.struct(keys).is_unique() & pl.col(yahoo).is_unique())
        .select(
            *keys,
            pl.col(yahoo).alias("_id"),
            pl.col("yahoo_position").alias("_pos"),
            pl.col("matched_sources").alias("_sources"),
        )
    )
    joined = new.join(
        prior, on=keys, how="left", nulls_equal=True, maintain_order="left"
    )
    restore = (
        pl.col(yahoo).is_null()
        & pl.col("_id").is_not_null()
        & pl.struct(keys).is_unique()
        & ~pl.col("_id").is_in(new[yahoo].drop_nulls().implode())
    )
    result = joined.with_columns(
        pl.when(restore).then(pl.col(src)).otherwise(pl.col(dst)).alias(dst)
        for src, dst in [
            ("_id", yahoo),
            ("_pos", "yahoo_position"),
            ("_sources", "matched_sources"),
        ]
    ).select(new.columns)
    retained = prior.join(new.select(keys), on=keys, how="semi", nulls_equal=True)
    if retained.join(
        result.select(*keys, pl.col(yahoo).alias("_id")),
        on=[*keys, "_id"],
        how="anti",
        nulls_equal=True,
    ).height:
        raise ValueError("Yahoo identity changed on a retained roster key")
    return result


def build_rosters(season: int, teams_xwalk: pl.DataFrame, workers: int) -> pl.DataFrame:
    """Fan the per-team roster crosswalk over every ESPN<->Fox team-id pair.

    ``cfb_rosters_crosswalk`` is keyed on a single (espn_team_id, fox_team_id)
    pair, so a per-season artifact requires walking the season's team crosswalk
    and concatenating each team's frame (tagged with the team ids it came from).
    Teams missing either id are skipped -- the roster join needs both providers.
    """
    pairs = (
        teams_xwalk.filter(pl.col("espn_team_id").is_not_null() & pl.col("fox_team_id").is_not_null())
        .select("espn_team_id", "fox_team_id", "yahoo_team_id")
        .unique(subset=["espn_team_id", "fox_team_id"])
    )
    if pairs.height == 0:
        logger.warning("season %s: no espn<->fox team pairs; rosters crosswalk empty", season)
        return pl.DataFrame()

    def one(espn_id: int, fox_id: str, yahoo_id: Optional[str] = None) -> Optional[pl.DataFrame]:
        # Yahoo joins only when the teams crosswalk already holds its team id (sportsdataverse-py #762);
        # without one, a per-team Yahoo directory lookup costs two requests and mostly fails.
        kw = {"providers": ("espn", "fox", "yahoo"), "yahoo_team_id": yahoo_id} if yahoo_id else {"providers": ("espn", "fox")}
        try:
            df = cfb_rosters_crosswalk(espn_id, fox_id, season=season, **kw)
        except Exception as exc:
            logger.warning("season %s team espn=%s fox=%s: roster crosswalk failed: %s", season, espn_id, fox_id, exc)
            raise
        if df.height == 0:
            return None
        # Prepend the team-id provenance so a row can be traced back to its team.
        return df.select(
            pl.lit(espn_id).cast(pl.Int64).alias("espn_team_id"),
            pl.lit(str(fox_id)).alias("fox_team_id"),
            pl.all(),
        )

    rows = list(pairs.iter_rows(named=True))
    frames: List[pl.DataFrame] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(one, r["espn_team_id"], r["fox_team_id"], r["yahoo_team_id"]): r for r in rows}
        done = 0
        for fut in as_completed(futures):
            done += 1
            frame = fut.result()
            if frame is not None:
                frames.append(frame)
            if done % 25 == 0 or done == len(rows):
                logger.info(
                    "season %s rosters: %s/%s teams fetched (%s with players)", season, done, len(rows), len(frames)
                )
    return pl.concat(frames, how="vertical_relaxed") if frames else pl.DataFrame()


# ---------------------------------------------------------------------------
# IO + publish
# ---------------------------------------------------------------------------
def write_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # zstd to match the R artifacts' on-disk format.
    df.write_parquet(path, compression="zstd")
    logger.info("wrote %s (%s rows, %s cols)", path.name, df.height, df.width)


def ensure_release(tag: str, repo: str, *, run=gh_retry, digests=_release_digests) -> None:
    """Create the release tag (upload_assets calls this only after the listing 404'd)."""
    logger.info("creating release tag %s on %s", tag, repo)
    try:
        run(["release", "create", tag, "-R", repo,
             "--title", "CFB Cross-Source Crosswalk",
             "--notes", "ESPN x Fox x Yahoo CFB identity crosswalks (teams / schedule / rosters), "
                        "per season. Built by cfbfastR-cfb-data scripts/build_cfb_crosswalk.py "
                        "(sportsdataverse-py); read by sportsdataverse.cfb.load_cfb_*_crosswalk()."])
    except subprocess.CalledProcessError:
        # a 5xx can land the create and still fail; a repeat then gets 422 already_exists
        if digests(tag, repo) is None:
            raise
        logger.warning("release %s create failed but the tag exists; continuing", tag)


def upload_assets(paths: List[Path], tag: str, repo: str, *, run=None, digests=_release_digests) -> None:
    """Upload only what changed: ONE release listing gives every asset's sha256.

    A parquet uploads when its digest differs from the release's. The manifest
    csv carries a generated_at_utc stamp, so it differs every run; it uploads
    only when a parquet did, or when the release lacks it. ``run`` / ``digests``
    are injectable for tests.
    """
    if not paths:
        return
    if run is None:
        # the real transport: never publish from an sdv-py that main no longer pins
        from cfb_data_build.pin_guard import require_current_pin

        require_current_pin()
    run = run or gh_retry
    remote = digests(tag, repo)
    if remote is None:
        ensure_release(tag, repo, run=run, digests=digests)
        remote = {}
    data = [p for p in paths if p.suffix == ".parquet" and remote.get(p.name) != _sha256(p)]
    index = [p for p in paths if p.suffix != ".parquet" and (data or p.name not in remote)]
    todo = data + index  # the manifest goes after the parquets it describes
    logger.info("uploading %s of %s asset(s) to %s@%s (one at a time)", len(todo), len(paths), repo, tag)
    # Upload per-file: a single batched `gh release upload` of many assets can
    # silently drop some (observed: the larger files dropped while gh still exited
    # 0), so upload individually with --clobber and let check=True surface any
    # failure. Slower, but each asset is verified.
    for p in todo:
        try:
            run(["release", "upload", tag, str(p), "--clobber", "-R", repo])
        except subprocess.CalledProcessError:
            report_missing(tag, repo, p.name, digests)
            raise  # main() exits non-zero -> the season goes red -> cron_alert
        logger.info("  uploaded %s", p.name)

    # R's sportsdataverse_save() stamps every tag it writes; this uploader never
    # did. Runs last so the timestamp describes a finished upload, and only when
    # something actually uploaded.
    if todo:
        upload_release_sidecars(
            tag,
            runner=run,
            pkg_function=PKG_FUNCTION.get(tag, "python/build_cfb_crosswalk.py"),
            repo=repo,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    recent = most_recent_cfb_season()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-s", "--start-year", type=int, default=recent, help="first season to build (default: most recent)")
    parser.add_argument("-e", "--end-year", type=int, default=recent, help="last season to build (default: most recent)")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS), help="which datasets to build")
    parser.add_argument("--out-dir", type=Path, default=Path("cfb/crosswalk/parquet"), help="local parquet workspace")
    parser.add_argument("--roster-workers", type=int, default=4, help="parallel teams when building the rosters crosswalk")
    parser.add_argument("--upload", action="store_true", help="publish artifacts to the release tag (outward-facing)")
    parser.add_argument("--release-tag", default=DEFAULT_TAG, help=f"release tag to upload to (default: {DEFAULT_TAG})")
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub repo hosting the release (default: {DEFAULT_REPO})")
    args = parser.parse_args(argv)

    if args.start_year > args.end_year:
        parser.error("--start-year must be <= --end-year")

    seasons = range(args.start_year, args.end_year + 1)
    manifest: List[dict] = []
    produced: List[Path] = []
    guarded: List[str] = []

    def collapsed(df: pl.DataFrame, p: Path, col: str) -> bool:
        if not coverage_collapsed(df, p, col):
            return False
        logger.error("%s: %s coverage collapsed vs the file on disk; kept the old file", p.name, col)
        guarded.append(p.name)
        return True

    # teams + schedule are genuinely per-season and loop over the -s/-e range.
    for season in seasons:
        logger.info("=== season %s ===", season)

        if "teams" in args.datasets:
            try:
                teams_df = build_teams(season)
                p = args.out_dir / f"cfb_teams_crosswalk_{season}.parquet"
                if teams_df.height and not collapsed(teams_df, p, "yahoo_team_id"):
                    write_parquet(teams_df, p)
                    produced.append(p)
                    manifest.append(_row("teams", season, teams_df, "cfb_teams_crosswalk()"))
            except Exception as exc:  # noqa: BLE001
                logger.error("season %s: teams crosswalk failed: %s", season, exc)

        if "schedule" in args.datasets:
            try:
                p = args.out_dir / f"cfb_schedule_crosswalk_{season}.parquet"
                sched = carry_forward(build_schedule(season), p)
                if sched.height and collapsed(sched, p, "yahoo_game_id"):
                    pass
                elif sched.height:
                    write_parquet(sched, p)
                    produced.append(p)
                    manifest.append(_row("schedule", season, sched, "cfb_schedule_crosswalk()"))
                else:
                    logger.warning("season %s: schedule crosswalk empty; skipped", season)
            except Exception as exc:  # noqa: BLE001
                logger.error("season %s: schedule crosswalk failed: %s", season, exc)

    # Rosters are CURRENT-ONLY: ESPN/Fox roster endpoints ignore season, so a
    # per-season series would just relabel today's roster by year. Build one
    # season-less snapshot from the current season's ESPN<->Fox team-id pairs.
    if "rosters" in args.datasets:
        current = most_recent_cfb_season()
        logger.info("=== rosters (current snapshot, season %s) ===", current)
        try:
            cur_teams = build_teams(current)
            rosters = build_rosters(current, cur_teams, args.roster_workers) if cur_teams.height else pl.DataFrame()
            if rosters.height:
                ps = args.out_dir / f"cfb_rosters_crosswalk_{current}.parquet"
                rosters = reconcile_rosters(rosters, ps, current)
                p = args.out_dir / "cfb_rosters_crosswalk.parquet"
                write_parquet(rosters, p)
                produced.append(p)
                manifest.append(_row("rosters", current, rosters, "cfb_rosters_crosswalk() [current]"))
                # Also keep a per-season copy of the current snapshot, so history accumulates from 2026 on
                # (the season-less file above is what load_cfb_rosters_crosswalk reads and is overwritten).
                # Only the CURRENT season is ever written: a past season here would be today's roster relabeled.
                write_parquet(rosters.with_columns(pl.lit(current, dtype=pl.Int32).alias("season")), ps)
                produced.append(ps)
            else:
                raise ValueError("empty roster snapshot")
        except Exception as exc:  # noqa: BLE001
            logger.error("rosters crosswalk failed: %s", exc)
            return 1

    if not produced:
        logger.error("no artifacts produced; nothing to write or upload")
        return 0 if guarded else 1  # a guard keeping the good file is not a failed season

    produced.append(update_manifest(manifest, args.out_dir, args.upload, args.release_tag, args.repo))

    logger.info("built %s artifact(s) under %s", len(produced), args.out_dir)
    if args.upload:
        upload_assets(produced, args.release_tag, args.repo)
        logger.info("published to %s@%s", args.repo, args.release_tag)
    else:
        logger.info("build-only (pass --upload to publish to %s@%s)", args.repo, args.release_tag)
    return 0


def _row(dataset: str, season: int, df: pl.DataFrame, source_fn: str) -> dict:
    return {
        "dataset": dataset,
        "season": season,
        "row_count": df.height,
        "col_count": df.width,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_fn": source_fn,
    }


MANIFEST = "cfb_crosswalk_in_data_repo.csv"


def update_manifest(rows: list[dict], out_dir: Path, upload: bool, tag: str, repo: str) -> Path:
    """Merge ``rows`` into ``out_dir``'s manifest; when uploading, seed it from the release first.

    Shared with ``build_cfb_players_crosswalk.py`` (its ``players`` rows).
    """
    path = out_dir / MANIFEST
    if upload and not path.exists():
        # The manifest is gitignored, so a fresh checkout has none to merge into: seed it from the release,
        # or the --clobber upload would publish a manifest listing only this run's seasons.
        try:
            gh_retry(["release", "download", tag, "-R", repo, "-p", path.name, "-D", str(path.parent)])
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or "").lower()
            if "no assets" not in err and "release not found" not in err:  # unread is not unpublished
                raise
    _write_manifest(rows, path)
    return path


def _write_manifest(rows: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "season", "row_count", "col_count", "generated_at_utc", "source_fn"]
    # Merge with the existing manifest: a one-season daily run must update its own rows, not publish a
    # manifest that lists only that season (the asset is uploaded with --clobber).
    built = {(r["dataset"], str(r["season"])) for r in rows}
    kept: List[dict] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as fh:
            kept = [r for r in csv.DictReader(fh) if (r.get("dataset"), str(r.get("season"))) not in built]
    merged = sorted(kept + rows, key=lambda r: (str(r["dataset"]), str(r["season"])))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged)
    rows = merged
    logger.info("wrote manifest %s (%s rows)", path.name, len(rows))


if __name__ == "__main__":
    sys.exit(main())
