"""The matchup files' own-EPA columns, on the released game logs, features and line.

``fixtures/matchup/`` holds the 2024 and 2025 game logs (the columns read here) and the 2025
features and line as released while their EPA columns were still CFBD's ``ppa``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from cfb_data_build import matchup_epa as E

FIX = Path(__file__).parent / "fixtures" / "matchup"
WORKFLOWS = Path(__file__).parents[2] / ".github" / "workflows"
SMU = 2567


@pytest.fixture(scope="module")
def log() -> pl.DataFrame:
    return pl.read_parquet(FIX / "adv_team_gamelog_2025.parquet")


@pytest.fixture(scope="module")
def released() -> pl.DataFrame:
    return pl.read_parquet(FIX / "released_features_2025.parquet")


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """The released files, laid out as the build's tree."""
    for src, dataset, name in (
        ("released_features_2025", "cfb_matchup_features", "cfb_matchup_features_2025"),
        ("released_line_2025", "cfb_matchup_line", "cfb_matchup_line_2025"),
        ("adv_team_gamelog_2025", "adv_team_gamelog", "adv_team_gamelog_2025"),
        ("adv_team_gamelog_2024", "adv_team_gamelog", "adv_team_gamelog_2024"),
    ):
        path = tmp_path / "released" / dataset / "parquet" / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.read_parquet(FIX / f"{src}.parquet").write_parquet(path)
    return tmp_path


def _by_hand(games: list[dict]) -> tuple[float, float, float]:
    """(epa, pass_epa, rush_epa) of some game-log rows, added up one at a time."""
    n_pass = sum(g["passes"] for g in games)
    n_rush = sum(g["rushes"] for g in games)
    p = sum(g["EPA_passing_overall"] for g in games)
    r = sum(g["EPA_rushing_overall"] for g in games)
    return (p + r) / (n_pass + n_rush), p / n_pass, r / n_rush


def test_a_row_is_the_teams_earlier_games_and_nothing_else(log, released):
    out = E.asof_epa(released, log)
    rows = log.to_dicts()
    dates = dict(
        released.select("game_id", pl.col("start_date").str.slice(0, 10)).rows()
    )
    mine = released.filter(pl.col("team_id") == SMU).sort("start_date")
    assert mine.height >= 12
    opener, *later = mine["game_id"].to_list()
    assert out.filter(pl.col("game_id") == opener, pl.col("team_id") == SMU).height == 0
    for game in later:
        past = {
            g["game_id"]
            for g in rows
            if g["team_id"] == SMU
            and dates.get(g["game_id"], g["start_date"][:10]) < dates[game]
        }
        assert game not in past and past
        own = [g for g in rows if g["game_id"] in past and g["team_id"] == SMU]
        faced = [g for g in rows if g["game_id"] in past and g["opponent_id"] == SMU]
        got = out.filter(pl.col("game_id") == game, pl.col("team_id") == SMU)
        assert got.select(E.EPA_COLS).row(0) == pytest.approx(
            _by_hand(own) + _by_hand(faced), abs=1e-12
        )


def test_the_whole_season_counts_every_game(log):
    got = E.season_epa(log).filter(pl.col("team_id") == SMU)
    rows = log.to_dicts()
    own = [g for g in rows if g["team_id"] == SMU]
    faced = [g for g in rows if g["opponent_id"] == SMU]
    assert got.select(E.EPA_COLS).row(0) == pytest.approx(
        _by_hand(own) + _by_hand(faced), abs=1e-12
    )


def test_a_moved_game_sits_on_its_schedule_day(log, released):
    """The log's date can lag a reschedule: the schedule's day decides what came before."""
    second, third = released.filter(pl.col("team_id") == SMU).sort("start_date")[
        "game_id"
    ][1:3]
    late = pl.when(pl.col("game_id") == second).then(pl.lit("2025-12-31T00:00Z"))
    moved = log.with_columns(start_date=late.otherwise("start_date"))
    key = (pl.col("game_id") == third) & (pl.col("team_id") == SMU)
    assert (
        E.asof_epa(released, moved).filter(key).rows()
        == E.asof_epa(released, log).filter(key).rows()
    )


def test_only_the_epa_columns_change_and_openers_stay_null(log, released):
    out = E.with_epa(released, E.asof_epa(released, log), ["game_id", "team_id"])
    rest = [c for c in released.columns if c not in E.EPA_COLS]
    assert out.columns == released.columns and out.select(rest).equals(
        released.select(rest)
    )
    no_block = pl.col(E.HAS_BLOCK).is_null()
    assert out.filter(no_block).height > 100
    assert (
        out.filter(no_block)
        .select(pl.all_horizontal(pl.col(E.EPA_COLS).is_null()).all())
        .item()
    )
    assert out.filter(~no_block).select(E.EPA_COLS).null_count().row(0) == (0,) * 6


def test_the_released_season_rebuilds_clean(tree):
    assert E.build_season(2025, tree / "released", tree / "after") == []
    line = E._read(tree / "after", "cfb_matchup_line", "cfb_matchup_line", 2025)
    feats = E._read(
        tree / "after", "cfb_matchup_features", "cfb_matchup_features", 2025
    )
    last = E.season_epa(pl.read_parquet(FIX / "adv_team_gamelog_2024.parquet"))
    for side in ("home", "away"):
        key = f"{side}_team_id"
        got = line.join(
            last, left_on=key, right_on="team_id", how="left", suffix="_y"
        ).join(
            feats,
            left_on=["game_id", key],
            right_on=["game_id", "team_id"],
            suffix="_f",
        )
        week1 = (pl.col("week") == 1) & (pl.col("season_type") == "regular")
        opener, later = (
            got.filter(week1),
            got.filter(~week1 & pl.col(E.HAS_BLOCK).is_not_null()),
        )
        assert opener.height > 30 and later.height > 600
        # a team new to FBS has no prior season
        known = opener.filter(pl.col(f"prev_{side}_{E.HAS_BLOCK}").is_not_null())
        for c in E.EPA_COLS:
            assert (
                known[f"{side}_{c}"].to_list()
                == known[f"prev_{side}_{c}"].to_list()
                == known[c].to_list()
            )
            f = f"{c}_f" if f"{c}_f" in later.columns else c
            assert later[f"{side}_{c}"].to_list() == later[f].to_list()


def test_a_line_filled_another_way_stops_the_upload(tree):
    path = (
        tree
        / "released"
        / "cfb_matchup_line"
        / "parquet"
        / "cfb_matchup_line_2025.parquet"
    )
    line = pl.read_parquet(path)
    line.with_columns(home_off_epa=pl.col("home_off_epa").shift(1)).write_parquet(path)
    found = E.build_season(2025, tree / "released", tree / "after")
    assert "the refill does not reproduce the released home_off_epa" in found


def test_problems_names_what_the_switch_does_not_explain(log, released):
    new = E.with_epa(released, E.asof_epa(released, log), ["game_id", "team_id"])
    cols = list(E.EPA_COLS)
    assert E.problems(released, new, cols) == []
    assert E.problems(released, new.with_columns(pl.col("off_wepa") + 0.01), cols) == [
        "off_wepa moved"
    ]
    assert E.problems(released, new.head(-1), cols) == ["rows or schema differ"]
    swapped = new.with_columns(off_epa="def_epa", def_epa="off_epa")
    assert [p.split(":")[0] for p in E.problems(released, swapped, cols)] == [
        "off_epa",
        "def_epa",
    ]


def test_an_empty_game_log_fails_the_build(log, released, monkeypatch):
    """Published anyway, all six columns would be null for the season."""
    monkeypatch.setattr(E, "load_gamelog", lambda season: log.head(0))
    with pytest.raises(RuntimeError, match="no 2025 games"):
        E.with_gamelog_epa(released.drop("team_id"), pl.DataFrame(), 2025)


def test_the_workflow_uploads_only_when_asked():
    text = (WORKFLOWS / "republish_matchup_epa.yml").read_text(encoding="utf-8")
    build, publish = text.split("\n  publish:\n")
    assert "needs: build\n    if: inputs.publish\n" in publish
    assert "SDV_GH_TOKEN }}" not in build and "SDV_GH_TOKEN }}" in publish
