"""Stage 70 (cfb_special_teams_phase): the producer layer over sdv-py's special teams by phase.

Real rows only: tests/fixtures/special_teams_phase/README.md (the 2025 games with an SEC team).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sportsdataverse.cfb import cfb_special_teams_phase

from cfb_data_build import special_teams_phase as stage

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "special_teams_phase"


@pytest.fixture(scope="module")
def pbp() -> pl.DataFrame:
    return pl.read_parquet(FIX / "sec_2025_st_plays.parquet")


@pytest.fixture(scope="module")
def schedule() -> pl.DataFrame:
    return pl.read_parquet(FIX / "sec_2025_schedule.parquet")


@pytest.fixture(scope="module")
def plays(pbp, schedule) -> pl.DataFrame:
    return stage.fbs_plays(pbp, schedule)


@pytest.fixture(scope="module")
def table(plays) -> pl.DataFrame:
    return stage.special_teams_table(plays, 2025)


def test_fbs_plays_drops_the_fcs_games(pbp, schedule, plays) -> None:
    fcs = schedule.filter(
        (pl.col("home_division") != "fbs") | (pl.col("away_division") != "fbs")
    )["game_id"]
    assert fcs.len() == 15  # the SEC's 15 games against FCS teams
    assert plays["game_id"].n_unique() == 126
    assert not plays["game_id"].is_in(fcs.implode()).any()
    assert pbp.filter(pl.col("game_id").is_in(fcs.implode())).height > 0


def test_fbs_plays_drops_the_bad_games(pbp, schedule, monkeypatch) -> None:
    one = int(pbp["game_id"].min())
    monkeypatch.setattr(stage, "_BAD_GAME_IDS", (str(one),))
    kept = stage.fbs_plays(pbp, schedule)
    assert one not in kept["game_id"].to_list()
    assert kept["game_id"].n_unique() == 125


def test_schema_and_int64_ids(table) -> None:
    assert dict(table.schema) == stage.OUTPUT_SCHEMA
    # four ids/context + five columns per phase + the total and its rank + four FG columns
    assert len(stage.OUTPUT_SCHEMA) == 4 + 5 * 4 + 2 + 4
    assert table["season"].unique().to_list() == [2025]
    assert table["team_id"].null_count() == 0 and table["team_id"].is_unique().all()
    assert table.height > 16  # the SEC plus its FBS opponents


def test_values_are_sdv_pys_unchanged(plays, table) -> None:
    direct = cfb_special_teams_phase(plays)
    expected = direct.with_columns(
        pl.col(c).cast(stage.OUTPUT_SCHEMA[c]) for c in direct.columns
    )
    # every column, nulls included: only the season column and the Int64 casts are the producer's
    assert_frame_equal(
        table.drop("season").sort("team_id"), expected.sort("team_id"), abs_tol=1e-12
    )


def test_every_phase_is_published_kick_returns_included(table) -> None:
    for phase in ("punt", "kickoff", "punt_return", "kick_return"):
        assert table[f"{phase}_epa_shrunk"].null_count() < table.height
    sec = table.filter(pl.col("games") >= 8)  # SEC teams: every phase rated
    assert sec.height == 16
    assert (
        sec.select(pl.col("^kick_return_.*$")).null_count().sum_horizontal().item() == 0
    )


def test_wired_as_a_derived_dataset_on_its_tag() -> None:
    from cfb_data_build.cli import DERIVED
    from cfb_data_build.config import PKG_FUNCTION
    from cfb_data_build.derived import BUILDERS, SPECS
    from cfb_data_build.publish import RELEASE_NOTES

    assert "special_teams_phase" in DERIVED
    spec = SPECS["special_teams_phase"]
    assert spec.tag == "cfb_special_teams_phase"
    assert spec.stem == "cfb_special_teams_phase"
    assert callable(BUILDERS["special_teams_phase"])
    assert spec.tag in RELEASE_NOTES and spec.tag in PKG_FUNCTION
    assert "KICK RETURNS ARE LABELLED NOISIER" in RELEASE_NOTES[spec.tag]


def test_a_season_with_no_plays_is_the_empty_schema(monkeypatch) -> None:
    import sportsdataverse.cfb as cfb

    def no_schedule_read(seasons):
        raise AssertionError("an empty pbp must return before the schedule is read")

    monkeypatch.setattr(cfb, "load_cfb_pbp", lambda seasons: pl.DataFrame())
    monkeypatch.setattr(cfb, "load_cfb_schedule", no_schedule_read)
    out = stage.build_special_teams_phase(2027)
    assert out.height == 0 and dict(out.schema) == stage.OUTPUT_SCHEMA


def test_a_season_with_no_schedule_yet_is_the_empty_schema(pbp, monkeypatch) -> None:
    import sportsdataverse.cfb as cfb

    monkeypatch.setattr(cfb, "load_cfb_pbp", lambda seasons: pbp)
    monkeypatch.setattr(cfb, "load_cfb_schedule", lambda seasons: pl.DataFrame())
    out = stage.build_special_teams_phase(2025)
    assert out.height == 0 and dict(out.schema) == stage.OUTPUT_SCHEMA


def test_the_builder_reads_the_releases_through_the_same_frame(
    pbp, schedule, table, monkeypatch
) -> None:
    import sportsdataverse.cfb as cfb

    monkeypatch.setattr(cfb, "load_cfb_pbp", lambda seasons: pbp)
    monkeypatch.setattr(cfb, "load_cfb_schedule", lambda seasons: schedule)
    assert_frame_equal(stage.build_special_teams_phase(2025), table)


def test_no_kept_special_teams_play_is_the_empty_schema(plays) -> None:
    # sdv-py returns zero rows; the producer still publishes the documented schema
    out = stage.special_teams_table(plays.clear(), 2025)
    assert out.height == 0 and dict(out.schema) == stage.OUTPUT_SCHEMA


def test_an_output_missing_a_column_fails_the_season(plays, monkeypatch) -> None:
    real = stage.cfb_special_teams_phase
    monkeypatch.setattr(
        stage, "cfb_special_teams_phase", lambda frame: real(frame).drop("fg_rank")
    )
    with pytest.raises(ValueError, match="lacks"):
        stage.special_teams_table(plays, 2025)


def test_a_schedule_without_divisions_fails(pbp, schedule) -> None:
    with pytest.raises(KeyError, match="home_division"):
        stage.fbs_plays(pbp, schedule.drop("home_division"))
