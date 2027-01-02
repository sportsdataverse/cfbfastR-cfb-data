from __future__ import annotations

import argparse

from .artifacts import BUNDLE_TAG, published_season_rows, stage_bundle, upload_artifacts, verify_bundle
from .builders import (
    build_player_war,
    build_ratings,
    build_recruiting,
    MIN_SEASON,
    pbp_release_assets,
    player_war_files,
    RB_EVAL_FAMILIES,
    shard_rb_eval,
    write_player_war_card,
    write_ratings_card,
    write_recruiting_card,
)

#: Stop before an upload when GitHub's core REST quota is under this.
MIN_CORE_REMAINING = 1000


def _require_core_quota(minimum: int = MIN_CORE_REMAINING, limits=None) -> int:
    """Raise unless ``gh api rate_limit`` shows at least ``minimum`` core calls left; return the count."""
    if limits is None:
        from sportsdataverse.release import gh_cli_rate_limits

        limits = gh_cli_rate_limits(verbose=False)
    left = limits["resources"]["core"]["remaining"]
    if left < minimum:
        raise RuntimeError(
            f"gh core quota {left} < {minimum}: not uploading; rerun after the reset"
        )
    return left


def _seasons(spec: str) -> list[int]:
    """Parse ``2004:2024`` or ``2023`` into a season list."""
    if ":" in spec:
        start, end = (int(x) for x in spec.split(":", 1))
        if end < start:
            raise ValueError(f"season range {spec} runs backward; write it oldest first")
        return list(range(start, end + 1))
    return [int(spec)]


def _published_rows(args, stem: str, results: list[dict]) -> dict[int, int]:
    """The tag's other seasons, for its card; ``--build-only`` stays off the network and lists its own."""
    if args.build_only:
        return {}
    return published_season_rows(args.tag, args.repo, stem, skip=[r["season"] for r in results])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cfb_model_publish")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("artifacts")
    a.add_argument(
        "--artifacts", required=True, help="the folder of one retrain; two copies of a model in it are refused"
    )
    a.add_argument("--tag", default=BUNDLE_TAG)
    a.add_argument("--repo", default="sportsdataverse/sportsdataverse-data")
    a.add_argument("--dry-run", action="store_true")
    a.add_argument(
        "--bundle-manifest",
        help="the bundle's current MANIFEST.json: stage bundle names + a rebuilt MANIFEST into --stage-dir and upload those",
    )
    a.add_argument("--stage-dir", default="artifacts/_bundle")
    a.add_argument(
        "--allow-card-shape-change",
        metavar="REASON",
        help=(
            "publish bundle cards whose shape (keys, array dimensions, value types) differs from the release's; "
            "REASON must name each such card and the released cfbfastR version that reads the new shape (ship that "
            'cfbfastR first), e.g. "wp_ot_reach: cfbfastR X.Y.Z reads the 3x8 drive-model coef"'
        ),
    )

    vb = sub.add_parser("verify", help="re-download a bundle and check every asset against its MANIFEST")
    vb.add_argument("--tag", default=BUNDLE_TAG)
    vb.add_argument("--repo", default="sportsdataverse/sportsdataverse-data")

    r = sub.add_parser("ratings", help="build + publish opponent-adjusted team ratings")
    r.add_argument(
        "--seasons",
        required=True,
        help="a season (2023) or an inclusive range (2004:2024)",
    )
    r.add_argument("--out", default="out/cfb_ratings")
    r.add_argument("--tag", default="cfb_ratings")
    r.add_argument("--repo", default="sportsdataverse/sportsdataverse-data")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument(
        "--build-only",
        action="store_true",
        help="write parquet + card, skip the upload",
    )

    p = sub.add_parser(
        "recruiting", help="build + publish preseason recruiting-based projections"
    )
    p.add_argument(
        "--seasons",
        required=True,
        help="a target season (2025) or an inclusive range (2016:2025)",
    )
    p.add_argument("--out", default="out/cfb_recruiting_proj")
    p.add_argument("--tag", default="cfb_recruiting_proj")
    p.add_argument("--repo", default="sportsdataverse/sportsdataverse-data")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--build-only",
        action="store_true",
        help="write parquet + card, skip the upload",
    )

    w = sub.add_parser(
        "player-war",
        help="build + publish cfbWAR (nflWAR for FBS offensive players), one file set per season",
        description=(
            "Season workers drop to below-normal CPU priority through psutil. Without psutil, wrap "
            "the run: start /belownormal /wait uv run python -m cfb_model_build.cfb_model_publish player-war ..."
        ),
    )
    w.add_argument("--seasons", required=True, help="a season (2024) or an inclusive range (2004:2026)")
    w.add_argument("--n-boot", type=int, default=50, help="drive resamples per season (interval columns)")
    w.add_argument("--workers", type=int, default=4, help="seasons fit in parallel")
    w.add_argument("--out", default="out/cfb_player_war")
    w.add_argument("--tag", default="cfb_player_war")
    w.add_argument("--repo", default="sportsdataverse/sportsdataverse-data")
    w.add_argument("--dry-run", action="store_true")
    w.add_argument("--build-only", action="store_true", help="write the files + card, skip the upload")

    rb = sub.add_parser(
        "rb-eval",
        help="shard the rb_eval outputs per season + publish them to espn_cfb_model_pbp",
    )
    rb.add_argument("--src", default="cfb/rb_eval", help="dir holding the rb_eval <family>.parquet blobs")
    rb.add_argument("--out", default="cfb/rb_eval/parquet")
    rb.add_argument("--tag", default="espn_cfb_model_pbp")
    rb.add_argument("--repo", default="sportsdataverse/sportsdataverse-data")
    rb.add_argument("--dry-run", action="store_true")
    rb.add_argument("--build-only", action="store_true", help="write the shards, skip the upload")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "verify":
        bad = verify_bundle(args.tag, args.repo)
        print(f"verify {args.repo}:{args.tag}: " + (f"MISMATCH {bad}" if bad else "every asset matches MANIFEST.json"))
        return 1 if bad else 0
    if args.cmd == "artifacts":
        files = None
        if args.bundle_manifest:
            files = stage_bundle(args.artifacts, args.stage_dir, args.bundle_manifest)
            print(f"staged {len(files)} bundle files -> {args.stage_dir}")
        res = upload_artifacts(
            args.artifacts,
            args.tag,
            args.repo,
            dry_run=args.dry_run,
            files=files,
            allow_card_shape_change=args.allow_card_shape_change,
        )
        created = " (created release)" if res.get("created_release") else ""
        print(
            f"publish: uploaded={res['uploaded']} files={len(res['files'])} -> {args.repo}:{res['tag']}"
            + created
            + (" (dry-run)" if args.dry_run else "")
        )
        if files is not None and not args.dry_run:
            # a run that died before MANIFEST.json, or kept a stale entry, fails here
            bad = verify_bundle(args.tag, args.repo)
            print(f"verify {args.repo}:{args.tag}: " + (f"MISMATCH {bad}" if bad else "every asset matches MANIFEST.json"))
            if bad:
                return 1
    elif args.cmd == "ratings":
        results = build_ratings(_seasons(args.seasons), args.out)
        write_ratings_card(results, args.out, _published_rows(args, "cfb_ratings", results))
        total = sum(r["rows"] for r in results)
        if args.build_only:
            print(
                f"ratings: built seasons={len(results)} rows={total} -> {args.out} (build-only)"
            )
            return 0
        res = upload_artifacts(
            args.out,
            args.tag,
            args.repo,
            pattern="cfb_ratings_*.*",
            dry_run=args.dry_run,
        )
        created = " (created release)" if res.get("created_release") else ""
        print(
            f"publish: seasons={len(results)} rows={total} uploaded={res['uploaded']} "
            f"-> {args.repo}:{res['tag']}"
            + created
            + (" (dry-run)" if args.dry_run else "")
        )
    elif args.cmd == "recruiting":
        results = build_recruiting(_seasons(args.seasons), args.out)
        write_recruiting_card(results, args.out, _published_rows(args, "cfb_recruiting_proj", results))
        total = sum(r["rows"] for r in results)
        if args.build_only:
            print(
                f"recruiting: built seasons={len(results)} rows={total} -> {args.out} (build-only)"
            )
            return 0
        res = upload_artifacts(
            args.out,
            args.tag,
            args.repo,
            pattern="cfb_recruiting_proj_*.*",
            dry_run=args.dry_run,
        )
        created = " (created release)" if res.get("created_release") else ""
        print(
            f"publish: seasons={len(results)} rows={total} uploaded={res['uploaded']} "
            f"-> {args.repo}:{res['tag']}"
            + created
            + (" (dry-run)" if args.dry_run else "")
        )
    elif args.cmd == "player-war":
        seasons = _seasons(args.seasons)
        pbp_before = pbp_release_assets(seasons)
        full = list(range(MIN_SEASON, (pbp_before["latest_season"] or MIN_SEASON) + 1))
        if not args.build_only and seasons != full:
            # the combined file and card describe the whole tag: a partial run would clobber them
            print(
                f"player_war: a publish rebuilds every pbp season, {full[0]}:{full[-1]}; got"
                f" {args.seasons} (use --build-only for a partial build)"
            )
            return 1
        results = build_player_war(seasons, args.out, n_boot=args.n_boot, workers=args.workers)
        try:
            pbp_after = pbp_release_assets(seasons)
        except ValueError:  # a season's asset vanished mid-build: a republish is under way
            pbp_after = None
        if pbp_after != pbp_before:
            # the card would name assets the fits did not read
            print(f"player_war: {pbp_before['tag']} changed during the build; rerun once it settles")
            return 1
        write_player_war_card(results, args.out, n_boot=args.n_boot, pbp_release=pbp_before)
        total = sum(r["rows"] for r in results)
        if args.build_only:
            print(f"player_war: built seasons={len(results)} rows={total} -> {args.out} (build-only)")
            return 0
        if not args.dry_run:
            print(f"gh core quota: {_require_core_quota()} remaining")
        res = upload_artifacts(
            args.out,
            args.tag,
            args.repo,
            files=player_war_files(results, args.out),
            dry_run=args.dry_run,
        )
        created = " (created release)" if res.get("created_release") else ""
        print(
            f"publish: seasons={len(results)} rows={total} uploaded={res['uploaded']} "
            f"-> {args.repo}:{res['tag']}" + created + (" (dry-run)" if args.dry_run else "")
        )
    elif args.cmd == "rb-eval":
        from pathlib import Path

        import polars as pl

        from cfb_model_build.rb_eval.validate import (
            FAMILY_COLUMNS,
            LEVEL_COLUMNS,
            assert_families_agree,
            assert_rush_play_levels,
        )

        blob = Path(args.src) / "rush_plays.parquet"
        if blob.exists():  # before sharding overwrites the committed shards in --out
            assert_rush_play_levels(pl.read_parquet(blob, columns=list(LEVEL_COLUMNS)))
        shards = shard_rb_eval(args.src, args.out)
        print(f"rb-eval: wrote {len(shards)} shards -> {args.out}")
        # A family with no fresh blob re-uploads the shards already in --out (how the
        # corrupted 2016 rush plays went out), so check the rush_plays shards about to ship.
        # The others carry no play EPA; rebuilding them from those plays checks them.
        cols = {"rush_plays": sorted({*LEVEL_COLUMNS, *FAMILY_COLUMNS})}
        frames = {}
        for fam in RB_EVAL_FAMILIES:
            paths = sorted(Path(args.out).glob(f"rb_eval_{fam}_*.parquet"))
            if not paths:
                raise ValueError(f"rb-eval: no {fam} files to ship; the families go out together")
            frames[fam] = pl.read_parquet(paths, columns=cols.get(fam))
        assert_rush_play_levels(frames["rush_plays"])
        assert_families_agree(**{"rush_df" if fam == "rush_plays" else fam: df for fam, df in frames.items()})
        if args.build_only:
            return 0
        # stamp=False: the tag's timestamp.txt dates model_pbp, not these assets
        res = upload_artifacts(
            args.out,
            args.tag,
            args.repo,
            pattern="rb_eval_*.parquet",
            dry_run=args.dry_run,
            stamp=False,
        )
        print(
            f"publish: uploaded={res['uploaded']} files={len(res['files'])} -> {args.repo}:{res['tag']}"
            + (" (dry-run)" if args.dry_run else "")
        )
    return 0
