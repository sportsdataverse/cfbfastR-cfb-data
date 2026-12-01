"""Per-season model PBP and training frame, written and published like every cfb-data dataset.

Two datasets per season on the ``espn_cfb_model_pbp`` tag:

* ``model_pbp_{Y}`` -- the scored contract (``schema.MODEL_PBP_COLUMNS``) that
  ``sportsdataverse.cfb.load_cfb_model_pbp`` reads;
* ``cfb_pbp_train_{Y}`` -- the exact frame the stage-30 models are fit on: a season slice of the
  stage-10 corpus (``model_training ingest`` -> ``pbp_full.parquet``), so any fit can be reproduced
  or audited season by season. Never rebuilt per season: ``ingest.add_weights`` min-max scales the
  sample weights over the WHOLE corpus, so a one-season build has different weights.

model_pbp is built per season by the data build (``daily_cfb_processor.sh``); the training frame
after each corpus build (``--corpus``). Both go through :func:`cfb_data_build.io.write_dataset`: the parquet (and the
manifest) under ``cfb/{dataset}/`` is committed with the season; parquet, rds and
csv.gz ship to the release via :func:`cfb_data_build.publish.publish_dataset`.
The pipeline used to publish one full-history file instead, which no loader read.

Example::

    python -m cfb_model_build.cfb_model_pbp.seasons -s 2025 --final-dir <cfb-raw>/cfb/json/final --publish
    python -m cfb_model_build.cfb_model_pbp.seasons -s 2004 -e 2026 --datasets pbp_train \\
        --corpus pbp_full.parquet --publish
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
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


def season_finals(final_dir, season: int, into: Path, schedule=None) -> int:
    """Link one season's finals into ``into``; returns how many.

    ``model_training.ingest._read_final_plays`` parses EVERY final in a directory to read its
    season, so pointing it at the whole cfb-raw store costs a full-corpus scan (~23k files) per
    call. The season's files are the schedule master's games for ``season`` plus the finals the
    master does not list (off-schedule FCS games) whose own ``season`` matches -- the same set the
    full-store read selects, found without parsing the other seasons.
    """
    from cfb_data_ingest.schedule import season_game_ids

    final_dir = Path(final_dir)
    on_disk = {int(f.stem): f for f in final_dir.glob("*.json") if f.stem.isdigit()}
    master = set(season_game_ids(schedule, None))
    wanted = [on_disk[g] for g in season_game_ids(schedule, [season]) if g in on_disk]
    for gid, f in on_disk.items():
        if gid not in master and json.loads(f.read_text(encoding="utf-8")).get("season") == season:
            wanted.append(f)
    into.mkdir(parents=True, exist_ok=True)
    for f in wanted:
        try:
            os.link(f, into / f.name)
        except OSError:  # another volume, or no hardlinks: copy
            shutil.copy2(f, into / f.name)
    return len(wanted)


def build_frames(
    season: int, final_dir, *, cp_model: str, datasets, corpus=None, schedule=None
) -> dict[str, pl.DataFrame]:
    """``{dataset: frame}`` for one season.

    model_pbp reads a directory holding only the season's finals; the training frame is the
    season's slice of ``corpus`` (required for it, see the module docstring).
    """
    out: dict[str, pl.DataFrame] = {}
    if "model_pbp" in datasets:
        from .cli import score_frame

        with tempfile.TemporaryDirectory(prefix=f"cfb_finals_{season}_") as tmp:
            one = Path(tmp)
            season_finals(final_dir, season, one, schedule)
            out["model_pbp"], _ = score_frame(one, [season], cp_model)
    if "pbp_train" in datasets:
        if corpus is None:
            raise ValueError("pbp_train needs --corpus (the stage-10 pbp_full.parquet): its weights are corpus-wide")
        out["pbp_train"] = json_cells(pl.scan_parquet(corpus).filter(pl.col("season") == season).collect())
    return out


def run_season(
    season: int,
    final_dir=None,
    *,
    base="cfb",
    cp_model=None,
    corpus=None,
    publish=False,
    datasets=("model_pbp",),
) -> dict[str, int]:
    """Write (and optionally publish) one season; returns ``{dataset: rows}``. An empty frame writes nothing."""
    frames = build_frames(
        season,
        final_dir,
        cp_model=cp_model or bundled_cp_model(),
        corpus=corpus,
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
    ap.add_argument(
        "--final-dir",
        default=None,
        help="cfb-raw cfb/json/final (or the final cache); model_pbp only",
    )
    ap.add_argument(
        "--corpus",
        default=None,
        help="stage-10 pbp_full.parquet; pbp_train is sliced from it",
    )
    ap.add_argument("--base", default="../cfb", help="dataset tree to write cfb/{dataset}/ under")
    ap.add_argument("--cp-model", default=None, help="CP booster (default: the one sdv-py ships)")
    ap.add_argument("--datasets", nargs="+", choices=list(SPECS), default=["model_pbp"])
    ap.add_argument("--publish", action="store_true", help=f"upload parquet + rds + csv.gz to {TAG}")
    args = ap.parse_args(argv)
    if "model_pbp" in args.datasets and not args.final_dir:
        ap.error("model_pbp needs --final-dir")
    if "pbp_train" in args.datasets and not args.corpus:
        ap.error("pbp_train needs --corpus (its sample weights are scaled over the whole corpus)")
    for y in range(args.start, (args.end or args.start) + 1):
        rows = run_season(
            y,
            args.final_dir,
            base=args.base,
            cp_model=args.cp_model,
            corpus=args.corpus,
            publish=args.publish,
            datasets=args.datasets,
        )
        print(f"{y}: {rows}" + (" (published)" if args.publish else ""), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
