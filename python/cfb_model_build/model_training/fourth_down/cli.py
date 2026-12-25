"""CLI for the fourth-down yards model training pipeline.

Usage:
    uv run python -m cfb_model_build.model_training.fourth_down.cli train-fd \\
        --final-dir .cache/cfb_final \\
        --out python/model_training/fourth_down/artifacts/fd_model.ubj \\
        --seasons 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fourth_down_train")
    sub = ap.add_subparsers(dest="cmd", required=True)

    fd = sub.add_parser("train-fd", help="Train the fourth-down yards-gained model.")
    fd.add_argument("--final-dir", default=".cache/cfb_final", help="Directory containing final.json play files.")
    fd.add_argument("--pbp", default=None,
                    help="Pre-compiled plays parquet (e.g. artifacts/pbp_full.parquet). "
                         "Overrides --final-dir; far faster than re-reading every final.json.")
    fd.add_argument("--out", required=True, help="Output path for the trained fd_model.ubj.")
    fd.add_argument("--seasons", nargs="*", type=int, default=None, help="Seasons to include (default: all).")
    fd.add_argument("--nrounds", type=int, default=None, help="Override nrounds (default: 157).")
    fd.add_argument("--validate", action="store_true", help="Run structure assert after training.")
    fd.add_argument("--exclude-holdout", type=Path, default=None,
                    help="A frozen holdout manifest (models/fourth_down/fd_rebuild_holdout.json): its games are never loaded.")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "train-fd":
        import polars as pl

        from cfb_model_build.model_training.ingest import _read_final_plays  # shared final.json reader
        from cfb_model_build.model_training.model_card import season_span, write_xgb_model_card

        from .constants import FD_FEATURES_ERA_ONEHOT, FD_NROUNDS, FD_PARAMS, FD_YARDS_GAINED_COL

        held = set(json.loads(args.exclude_holdout.read_text(encoding="utf-8"))["game_ids"]) if args.exclude_holdout else set()
        from .train import train_from_plays

        if args.pbp:
            all_plays = pl.read_parquet(args.pbp)
            if args.seasons:
                all_plays = all_plays.filter(pl.col("season").is_in(args.seasons))
            if held:
                all_plays = all_plays.filter(~pl.col("game_id").cast(pl.Int64).is_in(sorted(held)))
        else:
            final_dir = Path(args.final_dir)
            if not final_dir.exists():
                print(f"ERROR: --final-dir {final_dir} does not exist.")
                return 1
            # by file, not by season label: a holdout game is never read, whatever season it says
            paths = [p for p in final_dir.glob("*.json") if not (p.stem.isdigit() and int(p.stem) in held)]
            all_plays = _read_final_plays(paths, args.seasons)
        if not args.seasons and "season" in all_plays.columns:
            from cfb_model_build.model_training.constants import FIRST_TRAIN_SEASON

            all_plays = all_plays.filter(pl.col("season") >= FIRST_TRAIN_SEASON)

        if all_plays.is_empty():
            print("ERROR: No plays found. Check --pbp / --final-dir and --seasons.")
            return 1

        print(f"Loaded {all_plays.height} plays.")

        nrounds = args.nrounds or FD_NROUNDS
        model = train_from_plays(all_plays, nrounds=nrounds, era_onehot=True)  # sdv-py scores one-hot era

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").unlink(missing_ok=True)  # a run that dies after the save must not leave the last fit's card beside it
        model.save_model(str(out))

        from cfb_model_build._xgb import effective_device

        seasons = args.seasons or (
            sorted(all_plays["season"].drop_nulls().unique().to_list()) if "season" in all_plays.columns else None
        )
        span = f", {season_span(seasons)}" if seasons else ""
        write_xgb_model_card(
            out,
            model_type="fourth_down",
            device=effective_device(),
            label=FD_YARDS_GAINED_COL,
            model=model,
            features=FD_FEATURES_ERA_ONEHOT,
            hyperparams=FD_PARAMS,
            seasons=seasons,
            extra={
                **({"holdout_excluded_manifest_sha256": hashlib.sha256(args.exclude_holdout.read_bytes()).hexdigest(),
                    "holdout_games_excluded": len(held)}
                   if held else {}),
                "in_sample": True,
                "in_sample_reason": (
                    "Fit by cfbfastR-cfb-data python -m cfb_model_build.model_training.fourth_down.cli "
                    f"train-fd on the rows train_from_plays keeps of {all_plays.height:,} loaded plays"
                    f"{span}. Every score this booster produces on those seasons is in-sample. "
                    "Out-of-season error is its publish-gate record (fd_model.gate.json from "
                    "fourth_down/rebuild_gate.py gate: the frozen 2026 holdout against the live "
                    "booster and the pinned R1 baseline), which the publisher requires."
                ),
            },
        )
        print(
            f"Saved fd_model -> {out} ({model.num_boosted_rounds()} rounds, "
            f"{model.num_features()} features) (+ model_card.json)"
        )

        if args.validate:
            from .validate import assert_structure

            assert_structure(model)
            print("Structure assert passed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
