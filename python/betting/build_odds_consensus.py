"""Precompute a per-game ``odds_override`` lookup from cfb_line_odds.

The CFB reprocess (``cfbfastR-cfb-raw/python/reprocess_cfb_json.py``) feeds a
pregame spread/total into ``CFBPlayProcess`` as EPA/WPA inputs. The multi-book
consensus in ``cfb_line_odds`` is a better source than ESPN's single pickcenter,
so this script reduces the line history to one ``odds_override`` per game and
writes it where the reprocess reads it (cfb-raw is a separate venv that can't
import this package, hence a precomputed parquet is the bridge).

The consensus math reuses the validated ``spread_backfill.load_consensus_spreads``
(``home_spread`` POSITIVE == home favored), then maps to the CFBPlayProcess
``odds_override`` contract: ``gameSpread`` is the magnitude, ``homeFavorite`` the
side, ``overUnder`` the total (default 55.5 when a game has spread but no total),
``overUnderAvailable`` False exactly when that total is the 55.5 fill.

Usage::

    uv run python -m betting.build_odds_consensus
"""

from __future__ import annotations

import polars as pl

from betting._paths import legacy_data_root, raw_root, require
from cfb_model_build.model_training.spread_backfill import load_consensus_spreads

ODDS = legacy_data_root() / "betting/parquet/cfb_line_odds.parquet"
OUT = raw_root() / "cfb/odds_consensus.parquet"


def build() -> dict:
    require(OUT.parent, "CFB_RAW_ROOT")  # the raw checkout's cfb/: never create it under a wrong root
    cons = load_consensus_spreads(str(require(ODDS, "CFBFASTR_DATA_ROOT")))  # [game_id, home_spread, over_under]
    out = (
        cons.filter(pl.col("home_spread").is_not_null())
        .with_columns(
            game_id=pl.col("game_id").cast(pl.Int64),
            gameSpread=pl.col("home_spread").abs(),
            homeFavorite=pl.col("home_spread") > 0,
            overUnder=pl.col("over_under").fill_null(55.5),
            gameSpreadAvailable=pl.lit(True),
            # False when the 55.5 above is the fill, not a market total: the reprocess passes it as
            # odds_override["overUnderAvailable"], so the published flag is never null (ACC-2026-0112)
            overUnderAvailable=pl.col("over_under").is_not_null(),
        )
        .select(
            "game_id",
            "gameSpread",
            "overUnder",
            "homeFavorite",
            "gameSpreadAvailable",
            "overUnderAvailable",
        )
        .unique(subset="game_id")
    )
    out.write_parquet(OUT)
    summary = {
        "games": len(out),
        "home_fav_share": round(out["homeFavorite"].mean(), 3),
        "total_filled": int((~out["overUnderAvailable"]).sum()),
        "spread_median": float(out["gameSpread"].median()),
        "out": str(OUT),
    }
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    build()
