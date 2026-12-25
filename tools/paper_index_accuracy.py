"""Rewrite ``models/paper_index/accuracy.csv``: the Paper Index's accuracy, season by season.

Scores each season of the released ``espn_cfb_pbp`` with the installed sdv-py's weights,
through the same call the producers use, so a season that must not be published stops the
run here too. Rerun it after a weights bump or a full pbp republish;
``tests/cfb_data_build/test_paper_index.py`` fails while the file holds other weights.

    uv run python ../tools/paper_index_accuracy.py            # from python/, every season
    uv run python ../tools/paper_index_accuracy.py -s 2026    # one season, the rest kept
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl
from sportsdataverse.cfb import load_cfb_pbp, most_recent_cfb_season

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from cfb_data_build.paper_index import lineage, scored_season, season_accuracy  # noqa: E402

OUT = ROOT / "models" / "paper_index" / "accuracy.csv"
FIRST_SEASON = 2004


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-s", "--start-year", type=int, default=FIRST_SEASON)
    ap.add_argument("-e", "--end-year", type=int, default=most_recent_cfb_season())
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    stamp = {name: pl.lit(value) for name, value in lineage().items()}
    rows = []
    for season in range(a.start_year, a.end_year + 1):
        rows.append(season_accuracy(scored_season(load_cfb_pbp(seasons=[season]), season)))
        print(rows[-1].row(0), flush=True)
    new = pl.concat(rows).with_columns(pl.col("season").cast(pl.Int64), pl.col("brier").round(6), **stamp)
    if a.out.is_file():
        kept = pl.read_csv(a.out, schema_overrides=new.schema)
        new = pl.concat([kept.join(new, on="season", how="anti"), new.select(kept.columns)])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    new.sort("season").write_csv(a.out)


if __name__ == "__main__":
    main()
