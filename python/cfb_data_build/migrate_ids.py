"""One-pass ``team_id`` text -> Int64 republish of the released history (audit P1-8).

``write_dataset`` now casts ``team_id`` on every build, so new seasons publish
Int64. This rewrites the seasons already on the release. It is dtype-only: the
source is each RELEASED parquet (the committed copy can lag the release), only
:func:`cfb_data_build.io.conform_ids` touches it, and the rds/csv are rebuilt
from the cast frame only where the tag already ships them. A season whose
``team_id`` is already Int64 is skipped, so a re-run resumes.

    python -m cfb_data_build.migrate_ids [--tag cfb_team_talent ...] [--publish]

Build-only by default (writes under ``--base``); ``--publish`` uploads through
:func:`publish_dataset`, which re-checks the sdv-py pin and the Int64 guard.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import polars as pl

from cfb_data_build.config import SUMMARIES_REGISTRY, DatasetSpec
from cfb_data_build.io import _int64_id_cols, conform_ids, dataset_stem, write_dataset
from cfb_data_build.publish import PUBLISH_REPOS, publish_dataset
from cfb_data_build.recruiting import RECRUITING_SPECS

#: The tags that shipped ``team_id`` as text (eleven on the 2025 footers, 2026-11-30, and the
#: two at the end). Specs mirror derived.SPECS without importing its builders.
SPECS: list[DatasetSpec] = [
    DatasetSpec("cfb_ratings_weekly", "cfb_ratings_weekly", "cfb_ratings_weekly"),
    DatasetSpec(
        "cfb_team_summaries_weekly",
        "cfb_team_summaries_weekly",
        "cfb_team_summaries_weekly",
    ),
    DatasetSpec("rolling_windows", "rolling_windows", "cfb_rolling_windows"),
    DatasetSpec("metric_curves", "metric_curves", "cfb_metric_curves"),
    *(
        SUMMARIES_REGISTRY[k]
        for k in ("team_summaries", "passing", "rushing", "receiving")
    ),
    *RECRUITING_SPECS.values(),
    # Written by cfb_model_publish.builders, which cast nothing until NM-0543: all 23 cfb_ratings seasons (2004-2026)
    # and all 11 cfb_recruiting_proj ones (2016-2026) were text on 2026-12-22. Pass a scratch --base: neither is committed.
    DatasetSpec("cfb_ratings", "cfb_ratings", "cfb_ratings"),
    DatasetSpec("cfb_recruiting_proj", "cfb_recruiting_proj", "cfb_recruiting_proj"),
]


def _assets(tag: str, repo: str) -> list[str]:
    out = subprocess.run(
        ["gh", "release", "view", tag, "--repo", repo, "--json", "assets"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [a["name"] for a in json.loads(out)["assets"]]


def migrate(spec: DatasetSpec, base: Path, *, publish: bool, repo: str) -> list[int]:
    """Cast and (optionally) republish every season of one tag; returns seasons changed."""
    names = set(_assets(spec.tag, repo))
    seasons = sorted(
        int(m.group(1))
        for n in names
        if (m := re.fullmatch(rf"{re.escape(spec.stem)}_(\d{{4}})\.parquet", n))
    )
    changed = []
    with tempfile.TemporaryDirectory() as tmp:
        for season in seasons:
            name = dataset_stem(spec.stem, season)
            subprocess.run(
                ["gh", "release", "download", spec.tag, "--repo", repo,
                 "-p", f"{name}.parquet", "-D", tmp, "--clobber"],
                check=True,
            )  # fmt: skip
            df = pl.read_parquet(Path(tmp) / f"{name}.parquet")
            if all(df.schema[c] == pl.Int64 for c in _int64_id_cols(df.columns)):
                continue
            df = conform_ids(df)
            if f"{name}.rds" in names:  # the tag ships all three formats
                write_dataset(df, spec.dataset, season, spec.stem, base=base)
            else:  # parquet-only tags (recruiting family) stay parquet-only
                out = base / spec.dataset / "parquet"
                out.mkdir(parents=True, exist_ok=True)
                df.write_parquet(out / f"{name}.parquet")
            changed.append(season)
            print(f"  {spec.tag} {season}: {df.height} rows cast", flush=True)
            if publish:
                publish_dataset(spec, season, base=base, repos=[repo])
    return changed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", action="append", help="limit to these tags (repeatable)")
    ap.add_argument(
        "--base", default="cfb", help="output tree (default: the repo's cfb/)"
    )
    ap.add_argument(
        "--publish", action="store_true", help="upload; default is build-only"
    )
    args = ap.parse_args(argv)
    specs = [s for s in SPECS if not args.tag or s.tag in args.tag]
    if args.tag and len(specs) != len(set(args.tag)):
        ap.error(f"unknown tag in {args.tag}; known: {[s.tag for s in SPECS]}")
    for spec in specs:
        done = migrate(
            spec, Path(args.base), publish=args.publish, repo=PUBLISH_REPOS[0]
        )
        print(f"{spec.tag}: {len(done)} season(s) cast {done}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
