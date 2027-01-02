"""CLI: features | aggregate | estimate | validate | figures, and fit.

Usage:
  uv run python -m cfb_model_build.rb_eval features   --final-dir cfb/json/final --out cfb/rb_eval/rush_plays.parquet
  uv run python -m cfb_model_build.rb_eval aggregate  --plays cfb/rb_eval/rush_plays.parquet --out cfb/rb_eval/rusher_seasons.parquet
  uv run python -m cfb_model_build.rb_eval estimate   --plays cfb/rb_eval/rush_plays.parquet --out cfb/rb_eval/
  uv run python -m cfb_model_build.rb_eval validate   --loso cfb/rb_eval/xrepa_loso.parquet --out cfb/rb_eval/
  uv run python -m cfb_model_build.rb_eval figures    --table cfb/rb_eval/calibration.parquet --out cfb/rb_eval/

``estimate`` writes the next-season estimates, the same estimates for past seasons and the card. Nothing
is fitted: the constants are in ``constants.py``. ``fit --plays ...`` recomputes and scores them; it prints
and writes nothing.

After features/aggregate/estimate, shard + publish the four outputs per season to
the ``espn_cfb_model_pbp`` release (``rb_eval_<family>_<season>.parquet``):
  uv run python -m cfb_model_build.cfb_model_publish rb-eval
"""
from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rb_eval",
        description="CFB RB-Eval xREPA pipeline (Track 3, CFB Modeling Suite).",
    )
    ap.add_argument(
        "--seasons",
        default=None,
        help="Season range as A:B (e.g. 2006:2025); default = all available.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("features", help="Load rush plays from final.json and compute fo_success.")
    f.add_argument("--final-dir", default=".cache/cfb_final")
    f.add_argument("--out", default="cfb/rb_eval/rush_plays.parquet")

    a = sub.add_parser("aggregate", help="Aggregate to per-rusher-season, lag, weight.")
    a.add_argument("--plays", default="cfb/rb_eval/rush_plays.parquet")
    a.add_argument("--out", default="cfb/rb_eval/rusher_seasons.parquet")

    e = sub.add_parser("estimate", help="Next-season estimates, and the same estimates for past seasons.")
    e.add_argument("--plays", default="cfb/rb_eval/rush_plays.parquet")
    e.add_argument("--out", default="cfb/rb_eval/")

    ft = sub.add_parser("fit", help="Recompute the estimate's constants and score them walk forward (prints only).")
    ft.add_argument("--plays", default="cfb/rb_eval/rush_plays.parquet")

    v = sub.add_parser("validate", help="Compute calibration table and metrics.")
    v.add_argument("--loso", default="cfb/rb_eval/xrepa_loso.parquet")
    v.add_argument("--out", default="cfb/rb_eval/")

    fi = sub.add_parser("figures", help="Produce calibration PNG + data table.")
    fi.add_argument("--table", default="cfb/rb_eval/calibration.parquet")
    fi.add_argument("--out", default="cfb/rb_eval/")

    return ap


def _parse_seasons(seasons_str: str | None) -> list[int] | None:
    if seasons_str is None:
        return None
    parts = seasons_str.split(":")
    if len(parts) == 2:
        return list(range(int(parts[0]), int(parts[1]) + 1))
    return [int(parts[0])]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    seasons = _parse_seasons(getattr(args, "seasons", None))

    if args.cmd == "features":
        import polars as pl
        from cfb_model_build.rb_eval.features import load_rush_plays
        from cfb_model_build.rb_eval.validate import assert_rush_play_levels
        df = load_rush_plays(args.final_dir, seasons=seasons)
        Path(args.out).unlink(missing_ok=True)  # a failed gate must not leave stale plays behind
        assert_rush_play_levels(df)  # gate before anything is written
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(args.out)
        print(f"features: wrote {df.height} rush plays -> {args.out}")

    elif args.cmd == "aggregate":
        import polars as pl
        from cfb_model_build.rb_eval.aggregate import build_rusher_seasons
        from cfb_model_build.rb_eval.validate import assert_rush_play_levels
        rush_df = pl.read_parquet(args.plays)
        Path(args.out).unlink(missing_ok=True)  # a failed gate must not leave a stale aggregate behind
        assert_rush_play_levels(rush_df)  # also covers a rush_plays file built before the gate
        seasons_df = build_rusher_seasons(rush_df)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        seasons_df.write_parquet(args.out)
        print(f"aggregate: wrote {seasons_df.height} rusher-season rows -> {args.out}")

    elif args.cmd == "estimate":
        import polars as pl
        from cfb_model_build.rb_eval.estimate import back_test, next_season, write_card
        from cfb_model_build.rb_eval.validate import assert_families_agree, assert_rush_play_levels
        rush_df = pl.read_parquet(args.plays)
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        # xrepa_final.pkl was the fitted model until January 2027; beside the new card it would ship again
        for stale in ("xrepa_loso.parquet", "next_season.parquet", "xrepa_final.json", "xrepa_final.pkl"):
            (out_dir / stale).unlink(missing_ok=True)
        assert_rush_play_levels(rush_df)
        seasons_path = out_dir / "rusher_seasons.parquet"
        if seasons_path.exists():  # the families ship together, so stop here on a leftover one
            assert_families_agree(rush_df, pl.read_parquet(seasons_path))
        past, coming = back_test(rush_df), next_season(rush_df)
        past.write_parquet(out_dir / "xrepa_loso.parquet")
        coming.write_parquet(out_dir / "next_season.parquet")
        card = write_card(out_dir / "xrepa_final.json", past)
        print(f"estimate: {past.height} past rusher-seasons -> {out_dir / 'xrepa_loso.parquet'}")
        print(f"estimate: {coming.height} next-season estimates -> {out_dir / 'next_season.parquet'}")
        print(f"estimate: model card -> {card}")

    elif args.cmd == "fit":
        import polars as pl
        from cfb_model_build.rb_eval.aggregate import rusher_season_totals
        from cfb_model_build.rb_eval.estimate import back_test, fit, misses, walk_forward
        from cfb_model_build.rb_eval.validate import assert_rush_play_levels, player_scores
        rush_df = pl.read_parquet(args.plays)
        assert_rush_play_levels(rush_df)
        print("fit: (everyone else, quarterbacks)", fit(rusher_season_totals(rush_df), back_test(rush_df)))
        scored = walk_forward(rush_df)
        print("fit: walk forward from 2018, constants refitted on earlier seasons only:")
        print(player_scores(scored))
        print("fit: 80% of its misses are within", misses(scored))

    elif args.cmd == "validate":
        import polars as pl
        from cfb_model_build.rb_eval.validate import calibration_table, player_scores, weighted_cal_error
        cv = pl.read_parquet(args.loso)
        table = calibration_table(cv)
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        table.write_parquet(out_dir / "calibration.parquet")
        table.write_csv(out_dir / "calibration.csv")
        err = weighted_cal_error(table)
        scores = player_scores(cv)
        scores.write_csv(out_dir / "player_scores.csv")
        print(f"validate: weighted cal error = {err:.6f}; single rusher-seasons against the position average "
              "(constants fitted on these seasons; `fit` scores them walk forward):")
        print(scores)
        print(f"validate: calibration table -> {out_dir / 'calibration.parquet'}")

    elif args.cmd == "figures":
        import polars as pl
        from cfb_model_build.rb_eval.figures import write_xrepa_calibration
        from cfb_model_build.rb_eval.validate import weighted_cal_error
        table = pl.read_parquet(args.table)
        out_dir = Path(args.out)
        err = weighted_cal_error(table)
        png, csv = write_xrepa_calibration(table, out_dir / "xrepa_calibration", cal_error=err)
        print(f"figures: wrote {png}, {csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
