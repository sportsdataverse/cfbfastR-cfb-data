"""CLI: features | aggregate | train | validate | figures.

Usage:
  uv run python -m cfb_model_build.rb_eval features   --final-dir cfb/json/final --out cfb/rb_eval/rush_plays.parquet
  uv run python -m cfb_model_build.rb_eval aggregate  --plays cfb/rb_eval/rush_plays.parquet --out cfb/rb_eval/rusher_seasons.parquet
  uv run python -m cfb_model_build.rb_eval train      --seasons cfb/rb_eval/rusher_seasons.parquet --out cfb/rb_eval/
  uv run python -m cfb_model_build.rb_eval validate   --loso cfb/rb_eval/xrepa_loso.parquet --out cfb/rb_eval/
  uv run python -m cfb_model_build.rb_eval figures    --table cfb/rb_eval/calibration.parquet --out cfb/rb_eval/

``train`` also reads the rush plays (``--plays``, default ``rush_plays.parquet`` beside
``--seasons``) and refuses a ``rusher_seasons`` that was not aggregated from them.

After features/aggregate/train, shard + publish the three outputs per season to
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

    t = sub.add_parser("train", help="Fit the line (with a quarterback term) and run LOSO CV.")
    t.add_argument("--seasons", dest="seasons_parquet",
                   default="cfb/rb_eval/rusher_seasons.parquet")
    t.add_argument("--plays", default=None,
                   help="Rush plays the seasons were aggregated from "
                        "(default: rush_plays.parquet beside --seasons).")
    t.add_argument("--out", default="cfb/rb_eval/")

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
        Path(args.out).unlink(missing_ok=True)  # a failed gate must not leave a stale aggregate for train
        assert_rush_play_levels(rush_df)  # also covers a rush_plays file built before the gate
        seasons_df = build_rusher_seasons(rush_df)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        seasons_df.write_parquet(args.out)
        print(f"aggregate: wrote {seasons_df.height} rusher-season rows -> {args.out}")

    elif args.cmd == "train":
        import polars as pl
        from cfb_model_build.rb_eval.aggregate import build_model_data
        from cfb_model_build.rb_eval.train import loso_cv, save_model, train_xrepa
        from cfb_model_build.rb_eval.validate import assert_families_agree, assert_rush_play_levels
        seasons_df = pl.read_parquet(args.seasons_parquet)
        plays = Path(args.plays or Path(args.seasons_parquet).with_name("rush_plays.parquet"))
        if not plays.exists():
            raise FileNotFoundError(f"train: {plays} not found; pass --plays the rush plays {args.seasons_parquet} "
                                    "was aggregated from, so they can be checked before fitting")
        # The seasons carry no play EPA, so check them through the plays: a file aggregated
        # before the level gate, or from other plays, must not be fitted.
        rush_df = pl.read_parquet(plays)
        assert_rush_play_levels(rush_df)
        assert_families_agree(rush_df, seasons_df)
        model_data = build_model_data(seasons_df)
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        cv = loso_cv(model_data)
        cv.write_parquet(out_dir / "xrepa_loso.parquet")
        print(f"train: LOSO predictions ({cv.height} rows) -> {out_dir / 'xrepa_loso.parquet'}")
        gam = train_xrepa(model_data)
        card = save_model(
            gam,
            out_dir / "xrepa_final.pkl",
            season_range=(int(model_data["season"].min()), int(model_data["season"].max())),
            n_rushers=model_data.height,
        )
        print(f"train: saved the model fitted on every season -> {out_dir / 'xrepa_final.pkl'}")
        print(f"train: model card -> {card}")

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
        print(f"validate: weighted cal error = {err:.6f}; single rusher-seasons against the position average:")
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
