"""build_gamelog holds back games whose schedule master row still has ESPN's bracket placeholders."""

from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import pytest

from cfb_data_build.derived import build_gamelog

FIXTURE = Path(__file__).parent / "fixtures" / "gamelog_2026_fcs_playoff_tbd"
# the 2026 FCS first round: real pbp, master rows still -1 / -2 "TBD", 0-0
TBD_GAMES = set(range(401934095, 401934103))
REAL_GAMES = {401856756, 401856757}


def _build(tmp_path: Path, schedule_path: Path | None = None) -> pl.DataFrame:
    adv = tmp_path / "cfb" / "adv_team" / "parquet"
    adv.mkdir(parents=True)
    shutil.copy(FIXTURE / "adv_team_2026.parquet", adv / "adv_team_2026.parquet")
    return build_gamelog(
        2026,
        base=str(tmp_path / "cfb"),
        schedule_path=schedule_path or FIXTURE / "cfb_schedule_master.parquet",
    )


def test_the_fixture_has_the_placeholder_rows_it_guards_against():
    sched = pl.read_parquet(FIXTURE / "cfb_schedule_master.parquet")
    tbd = sched.filter(pl.col("game_id").is_in(list(TBD_GAMES)))
    assert tbd.height == 8
    assert set(tbd["home_id"]) == {"-1"} and set(tbd["away_id"]) == {"-2"}
    adv = pl.read_parquet(FIXTURE / "adv_team_2026.parquet")
    assert adv.filter(pl.col("game_id").is_in(list(TBD_GAMES))).height == 16


def test_placeholder_games_are_held_back_and_real_games_kept(tmp_path, capsys):
    out = _build(tmp_path)
    assert set(out["game_id"]) == REAL_GAMES
    assert out.height == 4
    assert out.filter(pl.col("opponent_id") <= 0).height == 0
    assert "TBD" not in set(out["opponent"])
    assert "held back 8 games (16 team-games)" in capsys.readouterr().out


@pytest.mark.parametrize("away_id", ["-2", None])
def test_one_placeholder_or_missing_side_holds_back_the_whole_game(tmp_path, away_id):
    # a real game whose away slot is still a placeholder (or has no id): its
    # home team's row would otherwise publish opponent TBD and a 0-0 score
    sched = pl.read_parquet(FIXTURE / "cfb_schedule_master.parquet").with_columns(
        away_id=pl.when(pl.col("game_id") == 401856757)
        .then(pl.lit(away_id, dtype=pl.String))
        .otherwise(pl.col("away_id"))
    )
    path = tmp_path / "master.parquet"
    sched.write_parquet(path)
    out = _build(tmp_path, path)
    assert set(out["game_id"]) == {401856756}


def test_kept_games_keep_their_schedule_context(tmp_path):
    out = _build(tmp_path)
    r = out.filter((pl.col("game_id") == 401856757) & (pl.col("team_id") == 333)).row(
        0, named=True
    )
    assert (r["opponent_id"], r["is_home"]) == (2, True)
    assert r["opponent"] == "Auburn Tigers"
    assert r["points_for"] is not None and r["points_against"] is not None
