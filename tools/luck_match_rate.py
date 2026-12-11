"""Match rate of ``game_luck_counts`` against ESPN's own box score, one season.

Every team-game with a team-box row (``fumblesLost``) and a player-box ``kicking``
line (made/attempted) in a game we have plays for; a team-game with no count is 0.
Printed for all games and for FBS-vs-FBS only, with the season files' modified times
(the data vintage the rates belong to).

    uv run python tools/luck_match_rate.py --season 2025 --root cfb

``--root`` holds ``pbp/``, ``team_box/``, ``player_box/`` and ``cfb_schedules/``
parquet folders as the release assets are laid out locally.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from cfb_data_build.summaries_input import LUCK_INPUTS, game_luck_counts  # noqa: E402

_COLS = ["game_id", "pos_team_id", "fumble_vec", "fumble_lost", "fumbling_team"]
_COLS += ["fg_attempt", "fg_made", "fg_team", "text"]


def _ids(*c: str) -> list[pl.Expr]:
    return [pl.col(x).cast(pl.Utf8) for x in c]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2025)
    ap.add_argument("--root", type=Path, default=Path("cfb"))
    a = ap.parse_args()
    s, r = a.season, a.root
    files = {
        "pbp": r / f"pbp/parquet/play_by_play_{s}.parquet",
        "team_box": r / f"team_box/parquet/team_box_{s}.parquet",
        "player_box": r / f"player_box/parquet/player_box_{s}.parquet",
        "schedule": r / f"cfb_schedules/parquet/cfb_schedules_{s}.parquet",
    }
    for k, f in files.items():
        print(
            f"{k}: {f} (modified {dt.datetime.fromtimestamp(f.stat().st_mtime):%Y-%m-%d %H:%M})"
        )
    pbp = pl.read_parquet(files["pbp"], columns=_COLS).with_columns(
        _ids("game_id", "pos_team_id")
    )
    sch = pl.read_parquet(files["schedule"])
    fbs = sch.filter(
        (pl.col("home_division") == "fbs") & (pl.col("away_division") == "fbs")
    ).select(pl.col("game_id").cast(pl.Utf8))
    key = ["game_id", "pos_team_id"]
    tb = pl.read_parquet(
        files["team_box"], columns=["game_id", "team_id", "fumblesLost"]
    )
    tb = tb.select(
        *_ids("game_id"),
        pl.col("team_id").cast(pl.Utf8).alias("pos_team_id"),
        box_lost=pl.col("fumblesLost").cast(pl.Int64),
    )
    fg = "fieldGoalsMade/fieldGoalAttempts"
    pb = (
        pl.read_parquet(
            files["player_box"], columns=["game_id", "team_id", "category", fg]
        )
        .filter(pl.col("category") == "kicking")
        .with_columns(s=pl.col(fg).str.split("/"))
        .group_by(
            *_ids("game_id"), pl.col("team_id").cast(pl.Utf8).alias("pos_team_id")
        )
        .agg(
            box_made=pl.col("s").list.get(0).cast(pl.Int64).sum(),
            box_att=pl.col("s").list.get(1).cast(pl.Int64).sum(),
        )
    )
    luck = game_luck_counts(pbp)
    games = pbp.select("game_id").unique()
    for scope, g in (("all", games), ("fbs", games.join(fbs, on="game_id"))):

        def side(box: pl.DataFrame) -> pl.DataFrame:
            return (
                box.join(g, on="game_id")
                .join(luck, on=key, how="left")
                .with_columns(pl.col(LUCK_INPUTS).fill_null(0))
            )

        j, k = side(tb), side(pb)
        lost = (j["game_fumbles_lost"] == j["box_lost"]).mean()
        att = (k["game_fg_att"] == k["box_att"]).mean()
        made = (k["game_fg_made"] == k["box_made"]).mean()
        print(
            f"{scope}: {j.height} team-games; lost {lost:.1%} "
            f"({j['game_fumbles_lost'].sum()} ours vs {j['box_lost'].sum()} box); "
            f"{k.height} kicking lines; att {att:.1%}, made {made:.1%}"
        )


if __name__ == "__main__":
    main()
