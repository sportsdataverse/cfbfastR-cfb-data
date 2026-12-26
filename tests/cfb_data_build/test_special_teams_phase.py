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


def _by_sdv_py(frame) -> pl.DataFrame:
    direct = cfb_special_teams_phase(frame)
    return direct.with_columns(
        pl.col(c).cast(stage.OUTPUT_SCHEMA[c]) for c in direct.columns
    ).sort("team_id")


def test_the_phases_are_sdv_pys_unchanged(plays, table) -> None:
    # nulls and field goals included: from sportsdataverse-py#2004 on, sdv-py rates the kicks
    # before fourth down itself, so only the season column and the Int64 casts are the producer's
    assert_frame_equal(
        table.drop("season").sort("team_id"),
        _by_sdv_py(plays),
        abs_tol=1e-12,
    )


def test_field_goals_before_fourth_down_get_the_models_probability(plays) -> None:
    from sportsdataverse.cfb.cfb_fourth_down import _fg_make_prob

    filled = stage.with_fg_make_prob(plays)
    fg = pl.col("fg_attempt")
    left_out = plays.filter(fg & pl.col("fg_make_prob").is_null())
    assert left_out.height > 20
    assert filled.filter(fg)["fg_make_prob"].null_count() == 0
    # what the pbp already had stays, and nothing but a field goal gets a value
    had = pl.col("fg_make_prob").is_not_null()
    assert filled.filter(plays["fg_make_prob"].is_not_null()).equals(plays.filter(had))
    assert filled.drop("fg_make_prob").equals(plays.drop("fg_make_prob"))
    assert filled.filter(~fg).equals(plays.filter(~fg))
    # the same model as on fourth down: it returns the pbp's own numbers there
    fourth = plays.filter(fg & had).select(
        "fg_make_prob",
        yards_to_goal=pl.col("start.yardsToEndzone").cast(pl.Float64),
        season=pl.col("season").cast(pl.Float64),
    )
    model = _fg_make_prob(fourth.drop("fg_make_prob").to_pandas())
    assert abs(fourth["fg_make_prob"].to_numpy() - model).max() < 1e-6


def test_field_goal_columns_by_hand(plays, table) -> None:
    """Attempts, makes over expected and the shrunk value, summed in plain Python."""
    from sportsdataverse.cfb.cfb_special_teams_phase import _frame, _kept

    kickers: dict[tuple[str, str], list[float]] = {}
    for r in _kept(_frame(stage.with_fg_make_prob(plays))).iter_rows(named=True):
        if r["fg_attempt"] and r["fg_kicker_player_id"] and r["fg_make_prob"] is not None:
            key = (r["pos_team_id"], r["fg_kicker_player_id"])
            kickers.setdefault(key, []).append(r["fg_made"] - r["fg_make_prob"])
    every = [d for ds in kickers.values() for d in ds]
    mean = sum(every) / len(every)
    teams: dict[int, list[float]] = {}
    for (team, _), ds in kickers.items():
        n, total = len(ds), sum(ds)
        shrunk = mean + n / (n + 99.1) * (total / n - mean)
        att, moe, value = teams.get(int(team), (0, 0.0, 0.0))
        teams[int(team)] = [att + n, moe + total, value + shrunk * n]
    rated = table.filter(pl.col("fg_att").is_not_null())
    assert set(rated["team_id"]) == set(teams)
    for r in rated.iter_rows(named=True):
        att, moe, value = teams[r["team_id"]]
        assert r["fg_att"] == att
        assert r["fg_moe_raw"] == pytest.approx(moe / att, abs=1e-12)
        assert r["fg_moe_shrunk"] == pytest.approx(value / att, abs=1e-12)
    best = rated.sort("fg_moe_shrunk", descending=True)["fg_rank"]
    assert best.is_sorted() and best[0] == 1


def test_an_attempt_without_a_usable_spot_stays_unrated(plays, table) -> None:
    """Real plays with the spot taken off: ESPN has four such attempts since 2004."""
    lost = plays.with_columns(
        pl.when(pl.col("fg_make_prob").is_not_null()).then("start.yardsToEndzone")
        .otherwise(pl.lit(0)).cast(plays.schema["start.yardsToEndzone"])
        .alias("start.yardsToEndzone")
    )
    assert stage.with_fg_make_prob(lost).equals(lost)
    old = stage.special_teams_table(lost, 2025)
    assert old["fg_att"].sum() == _by_sdv_py(lost)["fg_att"].sum() < table["fg_att"].sum()


def test_a_missing_field_goal_model_fails_the_season(plays, monkeypatch) -> None:
    from sportsdataverse.cfb import cfb_fourth_down

    monkeypatch.setattr(
        cfb_fourth_down, "_fg_make_prob", lambda df: [float("nan")] * len(df)
    )
    with pytest.raises(RuntimeError, match="field goal model is missing"):
        stage.special_teams_table(plays, 2025)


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
