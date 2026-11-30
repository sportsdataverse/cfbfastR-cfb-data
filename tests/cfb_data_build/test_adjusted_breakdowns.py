"""Stage 69 (cfb_adjusted_breakdowns): the producer layer over sdv-py's breakdowns.

Real rows only: tests/fixtures/adjusted_breakdowns/README.md (the 2025 SEC-vs-SEC games).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sportsdataverse.cfb import cfb_adjusted_breakdowns, cfb_adjusted_epa

from cfb_data_build import adjusted_breakdowns as stage

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "adjusted_breakdowns"


@pytest.fixture(scope="module")
def plays() -> pl.DataFrame:
    return pl.read_parquet(FIX / "sec_2025_plays.parquet")


@pytest.fixture(scope="module")
def table(plays) -> pl.DataFrame:
    return stage.breakdowns_table(plays, 2025)


def test_schema_and_int64_ids(table) -> None:
    assert dict(table.schema) == stage.OUTPUT_SCHEMA
    assert table.height == 16  # one row per team: a closed 16-team league
    assert table["season"].unique().to_list() == [2025]
    assert table["team_id"].null_count() == 0 and table["team_id"].is_unique().all()
    # 26 published (breakdown, side) pairs, five columns each, after season/team_id/pos_team
    assert len(stage.OUTPUT_SCHEMA) == 3 + 5 * 26


def test_values_are_sdv_pys_unchanged(plays, table) -> None:
    direct = cfb_adjusted_breakdowns(plays).with_columns(
        pl.col("team_id").cast(pl.Int64)
    )
    # every column, nulls included: only the season column, the Int64 casts and the order are the producer's
    expected = direct.select(table.columns[1:]).with_columns(
        pl.col(c).cast(stage.OUTPUT_SCHEMA[c]) for c in table.columns[1:]
    )
    assert_frame_equal(
        table.drop("season").sort("team_id"), expected.sort("team_id"), abs_tol=1e-12
    )


def test_epa_all_adjusted_equals_the_summaries_fit(plays, table) -> None:
    # the anchor breakdown is cfb_adjusted_epa itself, on the level scale (+ league mean m)
    fit = cfb_adjusted_epa(plays).select(
        pl.col("team_id").cast(pl.Int64), "adj_off_epa", "adj_def_epa"
    )
    j = table.join(fit, on="team_id", how="inner")
    assert j.height == 16
    for side in ("off", "def"):
        gap = j[f"epa_all_{side}_adj"] - j[f"adj_{side}_epa"]
        assert gap.max() - gap.min() < 1e-12  # a constant shift: the league mean
        assert abs(gap.mean()) > 1e-3  # and a real one: the level scale, not residuals


def test_raw_tier_breakdowns_publish_a_null_adjusted_value(table) -> None:
    assert table["epa_pass_off_adj"].null_count() == table.height  # tier raw
    assert table["epa_pass_off_shrunk"].null_count() == 0
    assert table["success_all_off_adj"].null_count() == 0  # tier adjusted


def test_wired_as_a_derived_dataset_on_its_tag() -> None:
    from cfb_data_build.cli import DERIVED
    from cfb_data_build.config import PKG_FUNCTION
    from cfb_data_build.derived import BUILDERS, SPECS
    from cfb_data_build.publish import RELEASE_NOTES

    assert "adjusted_breakdowns" in DERIVED
    spec = SPECS["adjusted_breakdowns"]
    assert spec.tag == "cfb_adjusted_breakdowns"
    assert spec.stem == "cfb_adjusted_breakdowns"
    assert callable(BUILDERS["adjusted_breakdowns"])
    assert spec.tag in RELEASE_NOTES and spec.tag in PKG_FUNCTION


def test_a_season_with_no_plays_is_the_empty_schema(monkeypatch) -> None:
    import sportsdataverse.cfb as cfb

    monkeypatch.setattr(cfb, "load_cfb_pbp", lambda seasons: pl.DataFrame())
    out = stage.build_adjusted_breakdowns(2027)
    assert out.height == 0 and dict(out.schema) == stage.OUTPUT_SCHEMA


def test_a_season_with_no_fbs_vs_fbs_play_is_the_empty_schema(
    plays, monkeypatch
) -> None:
    import sportsdataverse.cfb as cfb

    # plays exist (e.g. only FBS-vs-FCS games so far) but the summaries input keeps none
    monkeypatch.setattr(cfb, "load_cfb_pbp", lambda seasons: plays)
    monkeypatch.setattr(cfb, "load_cfb_schedule", lambda seasons: pl.DataFrame())
    monkeypatch.setattr(stage, "prepare_plays_input", lambda p, s, y: p.clear())
    out = stage.build_adjusted_breakdowns(2025)
    assert out.height == 0 and dict(out.schema) == stage.OUTPUT_SCHEMA


def test_a_season_where_no_team_has_two_games_is_the_empty_schema(plays) -> None:
    one_game = plays.filter(pl.col("game_id") == plays["game_id"].min())
    out = stage.breakdowns_table(one_game, 2025)
    assert out.height == 0 and dict(out.schema) == stage.OUTPUT_SCHEMA


def test_an_output_missing_a_column_fails_the_season(plays, monkeypatch) -> None:
    real = stage.cfb_adjusted_breakdowns
    monkeypatch.setattr(
        stage,
        "cfb_adjusted_breakdowns",
        lambda frame: real(frame).drop("iso_ppp_def_rank"),
    )
    with pytest.raises(ValueError, match="lacks"):
        stage.breakdowns_table(plays, 2025)


def test_the_daily_driver_builds_stages_69_and_70_after_the_ledger() -> None:
    # both read the released pbp + unified schedule: after the ledger, skipped when that schedule failed
    import re

    sh = (
        Path(__file__).resolve().parents[2] / "scripts" / "daily_cfb_processor.sh"
    ).read_text(encoding="utf-8")
    assert re.search(
        r'(?m)^PY_BREAKDOWNS="adjusted_breakdowns special_teams_phase"$', sh
    )
    line = lambda pattern: re.search(pattern, sh, re.M).start()  # noqa: E731  (anchored: a commented-out line fails)
    pbp = line(r'^      run_py "\$PY_FIRST" --publish$')
    schedules = line(r"^    for ds in \$PY_UNIFIED_SCHEDULES; do")
    ledger = line(
        r'^    for ds in \$PY_LEDGER; do run_py "\$ds" --no-fetch --publish; done$'
    )
    guard = line(
        r'^    if \[ "\$SCHED_OK" = 1 \]; then\n      for ds in \$PY_BREAKDOWNS; do'
    )
    breakdowns = line(
        r'^      for ds in \$PY_BREAKDOWNS; do run_py "\$ds" --no-fetch --publish; done$'
    )
    assert pbp < schedules < ledger < guard < breakdowns
    derived = re.search(r'(?m)^PY_DERIVED="([^"]*)"', sh).group(1).split()
    assert not {"adjusted_breakdowns", "special_teams_phase"} & set(derived)
