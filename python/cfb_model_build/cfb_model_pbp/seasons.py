"""Per-season model PBP and training frame, written and published like every cfb-data dataset.

Two datasets per season on the ``espn_cfb_model_pbp`` tag:

* ``model_pbp_{Y}`` -- the scored contract (``schema.MODEL_PBP_COLUMNS``) that
  ``sportsdataverse.cfb.load_cfb_model_pbp`` reads;
* ``cfb_pbp_train_{Y}`` -- the exact frame the stage-30 models are fit on
  (``model_training.ingest.build_training_frame``), so any fit can be reproduced
  or audited season by season.

Both go through :func:`cfb_data_build.io.write_dataset`: the parquet (and the
manifest) under ``cfb/{dataset}/`` is committed with the season; parquet, rds and
csv.gz ship to the release via :func:`cfb_data_build.publish.publish_dataset`.
The pipeline used to publish one full-history file instead, which no loader read.

Example::

    python -m cfb_model_build.cfb_model_pbp.seasons -s 2025 -e 2025 \\
        --final-dir ../../cfbfastR-cfb-raw/cfb/json/final --base ../cfb --publish
"""

from __future__ import annotations

import argparse
import json
from importlib.resources import files
from pathlib import Path

import polars as pl

from cfb_data_build.config import DatasetSpec
from cfb_data_build.io import gzip_csv, write_dataset

TAG = "espn_cfb_model_pbp"
MODEL_PBP = DatasetSpec("model_pbp", "model_pbp", TAG)
PBP_TRAIN = DatasetSpec("pbp_train", "cfb_pbp_train", TAG)
SPECS = {s.dataset: s for s in (MODEL_PBP, PBP_TRAIN)}


def bundled_cp_model() -> str:
    """The CP booster the pinned sdv-py ships (the same one ``cfb_pbp`` serves CPOE from)."""
    return str(files("sportsdataverse.cfb") / "models" / "cfb_cp_model.ubj")


def json_cells(df: pl.DataFrame) -> pl.DataFrame:
    """Nested cells (``teamParticipants``) to compact JSON strings, as ``cfb_data_build.reshape`` does.

    rds and csv cannot hold a list-of-struct column, so all three formats share this one schema.
    """
    nested = [c for c, t in df.schema.items() if t.base_type() in (pl.List, pl.Struct, pl.Array)]
    return df.with_columns(
        pl.Series(
            c,
            [None if v is None else json.dumps(v, separators=(",", ":")) for v in df[c].to_list()],
            dtype=pl.Utf8,
        )
        for c in nested
    )


def build_frames(season: int, final_dir, *, cp_model: str, odds: str | None, datasets) -> dict[str, pl.DataFrame]:
    """``{dataset: frame}`` for one season. ponytail: each frame re-reads the season's finals (~1 min a
    season); share one read if the per-season cost ever matters."""
    out: dict[str, pl.DataFrame] = {}
    if "model_pbp" in datasets:
        from .cli import score_frame

        out["model_pbp"], _ = score_frame(final_dir, [season], cp_model)
    if "pbp_train" in datasets:
        from cfb_model_build.model_training.ingest import build_training_frame

        out["pbp_train"] = json_cells(build_training_frame(final_dir, [season], odds_path=odds))
    return out


def run_season(
    season: int,
    final_dir,
    *,
    base="cfb",
    cp_model=None,
    odds=None,
    publish=False,
    datasets=tuple(SPECS),
) -> dict[str, int]:
    """Write (and optionally publish) one season; returns ``{dataset: rows}``. An empty frame writes nothing."""
    frames = build_frames(
        season,
        final_dir,
        cp_model=cp_model or bundled_cp_model(),
        odds=odds,
        datasets=datasets,
    )
    rows: dict[str, int] = {}
    for name, df in frames.items():
        spec = SPECS[name]
        paths = write_dataset(df, spec.dataset, season, spec.stem, base=base)
        rows[name] = df.height
        if paths is None:
            continue
        gzip_csv(paths)  # one csv artifact per season, like the existing model_pbp_{Y}.csv.gz
        if publish:
            from cfb_data_build.publish import publish_dataset

            publish_dataset(spec, season, base=base)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cfb_model_pbp.seasons", description=__doc__.split("\n\n")[0])
    ap.add_argument("-s", "--start", type=int, required=True)
    ap.add_argument("-e", "--end", type=int)
    ap.add_argument("--final-dir", required=True, help="cfb-raw cfb/json/final (or the final cache)")
    ap.add_argument("--base", default="../cfb", help="dataset tree to write cfb/{dataset}/ under")
    ap.add_argument("--cp-model", default=None, help="CP booster (default: the one sdv-py ships)")
    ap.add_argument(
        "--odds",
        default=None,
        help="cfb_line_odds parquet for the training frame's spread backfill",
    )
    ap.add_argument("--datasets", nargs="+", choices=list(SPECS), default=list(SPECS))
    ap.add_argument("--publish", action="store_true", help=f"upload parquet + rds + csv.gz to {TAG}")
    args = ap.parse_args(argv)
    for y in range(args.start, (args.end or args.start) + 1):
        rows = run_season(
            y,
            Path(args.final_dir),
            base=args.base,
            cp_model=args.cp_model,
            odds=args.odds,
            publish=args.publish,
            datasets=args.datasets,
        )
        print(f"{y}: {rows}" + (" (published)" if args.publish else ""), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
