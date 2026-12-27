"""Per-season model PBP and training frame, written and published like every cfb-data dataset.

Two datasets per season on the ``espn_cfb_model_pbp`` tag:

* ``model_pbp_{Y}`` -- the scored contract (``schema.MODEL_PBP_COLUMNS``) that
  ``sportsdataverse.cfb.load_cfb_model_pbp`` reads. Built per season by the data build
  (``scripts/daily_cfb_processor.sh``), from that season's finals only.
* ``cfb_pbp_train_{Y}`` -- the exact frame the stage-30 models are fit on: a season slice of the
  stage-10 corpus (``model_training ingest`` -> ``pbp_full.parquet``), so any fit can be reproduced
  or audited season by season. Never rebuilt per season: ``ingest.add_weights`` min-max scales the
  sample weights over the WHOLE corpus, so a one-season build has different weights. Sliced after
  each corpus build (``--corpus``; ``cfb_model_pipeline.yml`` runs it right after ``ingest``).

Both go through :func:`cfb_data_build.io.write_dataset`: the parquet under ``cfb/{dataset}/`` is
committed with the season; parquet, rds and csv.gz ship to the release via
:func:`cfb_data_build.publish.publish_dataset`. A season whose frame is unchanged apart from the
``scored_date`` stamp is neither rewritten nor republished, so a nightly run with no new final adds
no git history and uploads nothing.

Example::

    python -m cfb_model_build.cfb_model_pbp.seasons -s 2025 --final-dir <cfb-raw>/cfb/json/final --publish
    python -m cfb_model_build.cfb_model_pbp.seasons -s 2004 -e 2026 --datasets pbp_train \\
        --corpus pbp_full.parquet --publish
"""

from __future__ import annotations

import argparse
import json
from importlib.resources import files
from pathlib import Path

import polars as pl

from cfb_data_build.config import DatasetSpec
from cfb_data_build.io import dataset_stem, gzip_csv, write_dataset
from cfb_data_ingest.play_metadata import PLAY_METADATA, pin_play_metadata

TAG = "espn_cfb_model_pbp"
MODEL_PBP = DatasetSpec("model_pbp", "model_pbp", TAG)
PBP_TRAIN = DatasetSpec("pbp_train", "cfb_pbp_train", TAG)
SPECS = {s.dataset: s for s in (MODEL_PBP, PBP_TRAIN)}
#: play keys ESPN serves as numeric strings; pinned Int64 like model_pbp / espn_cfb_pbp so the
#: releases join on (game_id, id)
PLAY_KEYS = ("id", "sequenceNumber")
#: stamped per build, so it is not part of "did the season change"
VOLATILE = ("scored_date",)


def bundled_cp_model() -> str:
    """The CP booster the pinned sdv-py ships (the same one ``cfb_pbp`` serves CPOE from)."""
    return str(files("sportsdataverse.cfb") / "models" / "cfb_cp_model.ubj")


def json_cells(df: pl.DataFrame) -> pl.DataFrame:
    """Nested cells (``teamParticipants``) to compact JSON strings.

    rds and csv cannot hold a list-of-struct column, so all three formats share this one schema.
    Polars fills a struct field a play lacks with null, so the text carries e.g. ``"timeout":null``
    where ``espn_cfb_pbp``'s copy omits the key; the values are the same.
    """
    # A previously built stage-10 corpus bypasses the final.json reader. Validate
    # its raw shapes here before JSON encoding could hide them as valid text.
    schema = df.schema
    if schema.get("mediaId", pl.Null) not in (pl.String, pl.Null):
        raise TypeError("mediaId must be text or null in the training corpus")
    teams = schema.get("teamParticipants", pl.Null)
    if teams != pl.Null:
        if (
            not isinstance(teams, pl.List)
            or (teams.inner != pl.Null and not isinstance(teams.inner, pl.Struct))
            or df["teamParticipants"].list.eval(pl.element().is_null()).list.any().any()
        ):
            raise TypeError("teamParticipants must be a list of objects or null in the training corpus")
    nested = [c for c, t in schema.items() if t.base_type() in (pl.List, pl.Struct, pl.Array)]
    return df.with_columns(
        pl.Series(
            c,
            [None if v is None else json.dumps(v, separators=(",", ":")) for v in df[c].to_list()],
            dtype=pl.Utf8,
        )
        for c in nested
    )


def pin_play_keys(df: pl.DataFrame) -> pl.DataFrame:
    """``id`` / ``sequenceNumber`` to Int64 (strict: a non-numeric key is a parser regression)."""
    return df.with_columns(pl.col(c).cast(pl.Int64) for c in PLAY_KEYS if c in df.columns)


def _offschedule_seasons(final_dir: Path, gids: list[int], cache: Path | None) -> dict[int, int]:
    """``{game_id: season}`` for finals the schedule master does not list, parsing only new ones.

    ``run_season`` keeps the cache beside the dataset (``cfb/model_pbp/``, git-ignored), so each
    final is parsed once, not on every nightly run; ``None`` parses them all and keeps nothing.
    """
    known: dict[int, int] = {}
    if cache is not None and cache.exists():
        known = {int(k): v for k, v in json.loads(cache.read_text()).items()}
    new = [g for g in gids if g not in known]
    for g in new:
        known[g] = json.loads((final_dir / f"{g}.json").read_text(encoding="utf-8")).get("season")
    if new and cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({str(k): v for k, v in sorted(known.items())}))
    return known


def season_finals(final_dir, season: int, *, schedule=None, cache: Path | None = None) -> list[Path]:
    """The finals of one season: the schedule master's games for it plus off-schedule finals of it.

    The same set a full-store ``ingest._read_final_plays(final_dir, [season])`` selects, without
    parsing the other ~22k finals (that read parses every file to learn its season). Only numeric
    file names are finals (``{game_id}.json``).
    """
    from cfb_data_ingest.schedule import season_game_ids

    final_dir = Path(final_dir)
    on_disk = {int(f.stem): f for f in final_dir.glob("*.json") if f.stem.isdigit()}
    master = set(season_game_ids(schedule, None))
    wanted = [on_disk[g] for g in season_game_ids(schedule, [season]) if g in on_disk]
    off = sorted(g for g in on_disk if g not in master)
    if off:
        seasons = _offschedule_seasons(final_dir, off, cache)
        wanted += [on_disk[g] for g in off if seasons.get(g) == season]
    return sorted(wanted)


def build_frames(
    season: int,
    final_dir,
    *,
    cp_model: str,
    datasets,
    corpus=None,
    schedule=None,
    cache=None,
) -> dict[str, pl.DataFrame]:
    """``{dataset: frame}`` for one season (model_pbp from its finals, pbp_train from ``corpus``)."""
    out: dict[str, pl.DataFrame] = {}
    if "model_pbp" in datasets:
        from .cli import score_frame

        paths = season_finals(final_dir, season, schedule=schedule, cache=cache)
        out["model_pbp"], _ = score_frame(paths, [season], cp_model)
    if "pbp_train" in datasets:
        if corpus is None:
            raise ValueError("pbp_train needs --corpus (the stage-10 pbp_full.parquet): its weights are corpus-wide")
        df = pl.scan_parquet(corpus).filter(pl.col("season") == season).collect()
        out["pbp_train"] = pin_play_keys(pin_play_metadata(json_cells(df)))
    return out


def unchanged(df: pl.DataFrame, spec: DatasetSpec, season: int, base) -> bool:
    """True when the committed parquet equals ``df`` apart from the per-build stamp."""
    old = Path(base) / spec.dataset / "parquet" / f"{dataset_stem(spec.stem, season)}.parquet"
    if not old.exists():
        return False
    prev = pl.read_parquet(old)
    # Polars equals() considers all-null String and Null columns equal.
    if any(prev.schema.get(c) != df.schema.get(c) for c in PLAY_METADATA):
        return False
    keep = [c for c in df.columns if c not in VOLATILE]
    return prev.columns == df.columns and prev.select(keep).equals(df.select(keep))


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
    """Write (and optionally publish) one season; returns ``{dataset: rows}`` for what was written.

    An empty frame writes nothing; an unchanged one is skipped (reported as ``0``).
    """
    frames = build_frames(
        season,
        final_dir,
        cp_model=cp_model or bundled_cp_model(),
        corpus=corpus,
        datasets=datasets,
        cache=Path(base) / "model_pbp" / ".offschedule_seasons.json",
    )
    rows: dict[str, int] = {}
    for name, df in frames.items():
        spec = SPECS[name]
        if df.height and unchanged(df, spec, season, base):
            rows[name] = 0  # nothing rewritten, so no new git history
        else:
            paths = write_dataset(df, spec.dataset, season, spec.stem, base=base)
            rows[name] = df.height
            if paths is None:
                continue
            gzip_csv(paths)  # one csv artifact per season, like the existing model_pbp_{Y}.csv.gz
        if publish:
            # also for an unchanged season: publish_dataset compares sha256s with the release and
            # uploads nothing when they match, but repairs a release a failed upload left stale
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
