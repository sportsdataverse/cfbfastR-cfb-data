from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import polars as pl

from . import __version__
from .build import build_carry_frame, check_athlete_ids, last_completeness, pin_play_keys, score_cpoe


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cfb_model_pbp")
    ap.add_argument("--final-dir", default=".cache/cfb_final")
    ap.add_argument("--cp-model", required=True, help="trained CP booster (.ubj)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seasons", nargs="*", type=int, default=None)
    return ap


def score_frame(final_dir, seasons, cp_model) -> tuple[pl.DataFrame, dict]:
    """The model_pbp frame for ``seasons`` plus its athlete-id coverage (raises on a coverage miss)."""
    from cfb_model_build.model_training.ingest import _read_final_plays

    plays = pin_play_keys(_read_final_plays(final_dir, seasons))
    carry = pin_play_keys(build_carry_frame(final_dir, seasons))
    scored = score_cpoe(carry, plays, cp_model)
    cov = check_athlete_ids(scored)  # raises before anything is written
    scored = scored.with_columns(
        model_pbp_version=pl.lit(__version__),
        cp_model_version=pl.lit(Path(cp_model).name),
        ep_model_version=pl.lit("carried:final_json"),
        wp_model_version=pl.lit("carried:final_json"),
        scored_date=pl.lit(date.today().isoformat()),
    )
    return scored, cov


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    scored, cov = score_frame(args.final_dir, args.seasons, args.cp_model)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    scored.write_parquet(args.out)
    comp = last_completeness()
    print(
        f"model_pbp: rows={scored.height} kept={comp['kept']} dropped={comp['dropped']} athlete_ids={cov} -> {args.out}"
    )
    return 0
