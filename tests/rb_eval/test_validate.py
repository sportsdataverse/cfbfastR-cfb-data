import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cfb_model_build.rb_eval.validate import (
    assert_families_agree,
    assert_rush_play_levels,
    calibration_table,
    player_scores,
    weighted_cal_error,
)


def _cv_frame(n: int = 40) -> pl.DataFrame:
    rng = np.random.default_rng(7)
    pred = rng.normal(0.0, 0.15, n)
    actual = pred + rng.normal(0.0, 0.05, n)
    return pl.DataFrame({
        "exp_rb_epa": pred.tolist(),
        "target": actual.tolist(),
    })


def test_calibration_table_bins_by_pred_epa():
    cv = _cv_frame()
    table = calibration_table(cv, bin_size=0.05)
    assert "bin_pred_epa" in table.columns
    assert "bin_actual_epa" in table.columns
    assert "total_instances" in table.columns
    for b in table["bin_pred_epa"].to_list():
        remainder = abs(b / 0.05 - round(b / 0.05))
        assert remainder < 1e-9, f"bin {b} not a multiple of 0.05"


def test_weighted_cal_error_is_non_negative():
    cv = _cv_frame(100)
    table = calibration_table(cv)
    err = weighted_cal_error(table)
    assert err >= 0.0


def test_weighted_cal_error_is_zero_for_perfect_calibration():
    table = pl.DataFrame({
        "bin_pred_epa": [-0.1, 0.0, 0.1],
        "bin_actual_epa": [-0.1, 0.0, 0.1],
        "total_instances": [10, 20, 10],
    })
    err = weighted_cal_error(table)
    assert math.isclose(err, 0.0, abs_tol=1e-12)


def test_player_scores_against_the_position_average():
    """Hand-worked: the position average of a season is that position's mean of the other seasons."""
    cv = pl.DataFrame({
        "season": [2015, 2015, 2016, 2016, 2016],
        "is_qb": [True, False, True, False, False],
        "target": [0.3, 0.0, 0.1, 0.1, 0.2],
        "exp_rb_epa": [0.2, 0.1, 0.2, 0.1, 0.1],
    })
    everyone, qb, non_qb = player_scores(cv).to_dicts()
    assert [r["n"] for r in (everyone, qb, non_qb)] == [5, 2, 3]
    assert qb["rmse"] == pytest.approx(0.1)  # misses 0.1 twice
    assert qb["position_rmse"] == pytest.approx(0.2)  # each season gets the other's number
    assert qb["r2"] == pytest.approx(0.0) and qb["position_r2"] == pytest.approx(-3.0)
    # non-quarterbacks: 2015 gets the mean of 0.1 and 0.2, 2016 gets 2015's 0.0
    assert non_qb["position_rmse"] == pytest.approx(((0.15**2 + 0.1**2 + 0.2**2) / 3) ** 0.5)
    assert everyone["rmse"] == pytest.approx((0.04 / 5) ** 0.5)


def test_player_scores_without_another_season_has_no_position_average():
    cv = pl.DataFrame({"season": [2015] * 3, "is_qb": [False] * 3, "target": [0.0, 0.1, 0.2],
                       "exp_rb_epa": [0.1] * 3})
    everyone, qb, _ = player_scores(cv).to_dicts()
    assert everyone["rmse"] is not None and everyone["position_rmse"] is None
    assert (qb["n"], qb["rmse"], qb["r2"]) == (0, None, None)


def test_xrepa_calibration_figure_emits_png_and_csv(tmp_path):
    pytest.importorskip("plotnine")  # figure rendering needs the optional `figures` group
    from cfb_model_build.rb_eval.figures import write_xrepa_calibration
    cv = _cv_frame(100)
    table = calibration_table(cv)
    png, csv = write_xrepa_calibration(table, tmp_path / "xrepa", cal_error=0.01)
    assert png.exists()
    assert csv.exists()


# ---- rush-play level gate -------------------------------------------------------------

def _rush_plays(shift: dict[int, float] | None = None, noise: float = 0.5) -> pl.DataFrame:
    """Two seasons of plays where epa tracks yards (corr ~0.9), centred near +0.03."""
    rng = np.random.default_rng(11)
    frames = []
    for season in (2015, 2016):
        yds = rng.normal(4.5, 6.0, 2000)
        epa = 0.15 * (yds - 4.5) + 0.03 + rng.normal(0.0, noise, 2000)
        epa = epa + (shift or {}).get(season, 0.0)
        frames.append(pl.DataFrame({
            "season": [season] * 2000, "season_type": ["regular"] * 2000, "week": [1] * 2000,
            "yds_rushed": yds, "epa": epa,
        }))
    return pl.concat(frames)


def test_level_gate_passes_healthy_seasons():
    levels = assert_rush_play_levels(_rush_plays())
    assert levels["season"].to_list() == [2015, 2016]
    assert levels["ok"].all()


def test_level_gate_names_a_shifted_season():
    # 2016 shifted like the corrupted shards: correlation unchanged, level off.
    with pytest.raises(ValueError, match="2016") as exc:
        assert_rush_play_levels(_rush_plays(shift={2016: -0.22}))
    assert "2015" not in str(exc.value)


def test_level_gate_fails_when_epa_stops_tracking_yards():
    with pytest.raises(ValueError, match="level gate failed"):
        assert_rush_play_levels(_rush_plays(noise=3.0))


def test_level_gate_fails_on_empty_frame():
    empty = pl.DataFrame(schema={"season": pl.Int64, "yds_rushed": pl.Float64, "epa": pl.Float64})
    with pytest.raises(ValueError, match="no rush plays"):
        assert_rush_play_levels(empty)


def test_aggregate_cli_refuses_a_shifted_season(tmp_path):
    from cfb_model_build.rb_eval.cli import main

    plays = tmp_path / "rush_plays.parquet"
    _rush_plays(shift={2016: -0.22}).write_parquet(plays)
    out = tmp_path / "rusher_seasons.parquet"
    with pytest.raises(ValueError, match="2016"):
        main(["aggregate", "--plays", str(plays), "--out", str(out)])
    assert not out.exists()


def test_level_gate_fails_on_nan_correlation():
    # polars sorts NaN above every number; one NaN yard must not pass the corr floor.
    df = _rush_plays().with_columns(
        yds_rushed=pl.when(pl.int_range(pl.len()) == 0).then(float("nan")).otherwise(pl.col("yds_rushed"))
    )
    with pytest.raises(ValueError, match=r"\[2015\]"):
        assert_rush_play_levels(df)


def test_level_gate_fails_a_season_with_too_few_plays():
    df = pl.concat([_rush_plays(), _rush_plays().filter(pl.col("season") == 2016).head(50).with_columns(season=pl.lit(2017, pl.Int64))])
    with pytest.raises(ValueError, match=r"\[2017\]"):
        assert_rush_play_levels(df)


def test_features_cli_refuses_a_shifted_season(tmp_path, monkeypatch):
    import cfb_model_build.rb_eval.features as features
    from cfb_model_build.rb_eval.cli import main

    monkeypatch.setattr(features, "load_rush_plays", lambda *_a, **_k: _rush_plays(shift={2016: -0.22}))
    out = tmp_path / "rush_plays.parquet"
    with pytest.raises(ValueError, match="2016"):
        main(["features", "--final-dir", str(tmp_path), "--out", str(out)])
    assert not out.exists()


def test_level_gate_fails_null_season_rows():
    df = pl.concat([_rush_plays(), _rush_plays().filter(pl.col("season") == 2016).with_columns(season=pl.lit(None, pl.Int64))])
    with pytest.raises(ValueError, match=r"\[None\]"):
        assert_rush_play_levels(df)


def test_level_gate_band_is_open(monkeypatch):
    import cfb_model_build.rb_eval.validate as validate

    df = _rush_plays()
    top = validate.rush_play_levels(df)["mean_epa"].max()
    # put the upper edge exactly on the highest season mean: an open band must fail it
    monkeypatch.setattr(validate, "RB_EVAL_EPA_MEAN_BAND", (-1.0, top))
    with pytest.raises(ValueError, match="level gate failed"):
        validate.assert_rush_play_levels(df)


def test_aggregate_cli_removes_a_stale_output_on_failure(tmp_path):
    from cfb_model_build.rb_eval.cli import main

    plays, out = tmp_path / "rush_plays.parquet", tmp_path / "rusher_seasons.parquet"
    _rush_plays(shift={2016: -0.22}).write_parquet(plays)
    out.write_bytes(b"stale")
    with pytest.raises(ValueError):
        main(["aggregate", "--plays", str(plays), "--out", str(out)])
    assert not out.exists()


def test_level_gate_names_missing_columns():
    with pytest.raises(ValueError, match=r"missing columns \['epa'\]"):
        assert_rush_play_levels(_rush_plays().drop("epa"))


# ---- the same gate on each full week, and the three families against each other ----------
# Real rows of the published espn_cfb_model_pbp files; see tests/fixtures/rb_eval/README.md.

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "rb_eval"
FAMILIES = ("rush_plays", "rusher_seasons", "xrepa_loso", "next_season")


def _families() -> list[pl.DataFrame]:
    return [pl.read_parquet(FIX / f"{fam}.parquet") for fam in FAMILIES]


def _shift(df: pl.DataFrame, rows: pl.Expr, by: float) -> pl.DataFrame:
    return df.with_columns(epa=pl.col("epa") + pl.when(rows).then(by).otherwise(0.0))


def test_level_gate_names_one_shifted_week():
    """2016's error (-0.225 a play) in one week of four leaves the season inside the band."""
    plays = pl.read_parquet(FIX / "rush_plays_2016_weeks_2_5.parquet")
    assert assert_rush_play_levels(plays)["season"].to_list() == [2016]
    bad = _shift(plays, pl.col("week") == 4, -0.225)
    assert -0.05 < bad["epa"].mean() < 0.12  # why the season check alone passes it
    with pytest.raises(ValueError, match="for 2016 regular week 4 "):
        assert_rush_play_levels(bad)


def test_level_gate_leaves_a_small_week_to_the_season_check():
    plays = pl.read_parquet(FIX / "rush_plays_2016_weeks_2_5.parquet")
    small = plays.filter((pl.col("week") != 4) | (pl.int_range(pl.len()).over("week") < 1499))
    assert_rush_play_levels(_shift(small, pl.col("week") == 4, -0.225))


def test_published_families_agree():
    assert_families_agree(*_families())


@pytest.mark.parametrize("value", [None, float("nan"), 0.1])
@pytest.mark.parametrize("family, column", [("xrepa_loso", "exp_rb_epa"), ("next_season", "next_epa"),
                                            ("next_season", "next_epa_low")])
def test_families_refuse_one_wrong_estimate(family, column, value):
    plays, seasons, loso, coming = _families()
    first = pl.int_range(pl.len()) == 0
    frames = {"xrepa_loso": loso, "next_season": coming}
    frames[family] = frames[family].with_columns(
        pl.when(first).then(pl.lit(value, pl.Float64)).otherwise(column).alias(column)
    )
    with pytest.raises(ValueError, match=f"{family} was not built from this rush_plays"):
        assert_families_agree(plays, seasons, **frames)


def test_families_refuse_plays_without_positions():
    """Without labels everyone would silently become a non-quarterback, and the families would agree."""
    plays = _families()[0]
    from cfb_model_build.rb_eval.aggregate import build_rusher_seasons

    bare = plays.with_columns(
        rusher_player_position=pl.when(pl.col("season") == 2014).then("rusher_player_position")
    )
    with pytest.raises(ValueError, match=r"positions in seasons \[2015\]"):
        assert_families_agree(bare, build_rusher_seasons(bare))


def test_families_refuse_another_position_label():
    plays, seasons, loso, _ = _families()
    flipped = seasons.with_columns(is_qb=pl.col("is_qb") ^ (pl.int_range(pl.len()) == 0))
    with pytest.raises(ValueError, match="rusher_seasons was not built"):
        assert_families_agree(plays, flipped, loso)


def test_families_refuse_seasons_from_other_plays():
    plays, seasons, loso, _ = _families()
    with pytest.raises(ValueError, match=r"rusher_seasons was not built from this rush_plays: seasons \[2015\]"):
        assert_families_agree(_shift(plays, pl.col("season") == 2015, 0.001), seasons, loso)


def test_families_refuse_a_missing_rusher_season():
    plays, seasons, loso, _ = _families()
    with pytest.raises(ValueError, match=r"rusher_seasons was not built .* seasons \[2015\]"):
        assert_families_agree(plays, seasons.head(seasons.height - 1), loso)


def test_families_refuse_a_missing_column():
    plays, seasons, loso, coming = _families()
    for frames in ({"xrepa_loso": loso.drop("exp_rb_epa")}, {"next_season": coming.drop("record_rushes")}):
        with pytest.raises(ValueError, match="re-run `rb_eval estimate`"):
            assert_families_agree(plays, seasons, **frames)


def test_families_refuse_a_missing_estimate():
    plays, seasons, loso, coming = _families()
    with pytest.raises(ValueError, match=r"next_season was not built .* seasons \[2015\]"):
        assert_families_agree(plays, seasons, loso, coming.head(coming.height - 1))


def test_estimate_cli(tmp_path, capsys):
    from cfb_model_build.rb_eval.cli import main

    plays, seasons, loso, coming = _families()
    plays.write_parquet(tmp_path / "rush_plays.parquet")
    argv = ["estimate", "--plays", str(tmp_path / "rush_plays.parquet"), "--out", str(tmp_path)]
    (tmp_path / "xrepa_final.pkl").write_bytes(b"the fitted model of 2026")

    assert main(argv) == 0
    assert pl.read_parquet(tmp_path / "xrepa_loso.parquet").equals(loso)
    assert pl.read_parquet(tmp_path / "next_season.parquet").equals(coming)
    assert (tmp_path / "xrepa_final.json").exists() and not (tmp_path / "xrepa_final.pkl").exists()

    # a rusher_seasons of other plays stops it, and nothing stale is left to ship
    seasons.with_columns(epa=pl.col("epa") + 0.001).write_parquet(tmp_path / "rusher_seasons.parquet")
    with pytest.raises(ValueError, match="rusher_seasons was not built"):
        main(argv)
    assert not (tmp_path / "xrepa_loso.parquet").exists() and not (tmp_path / "next_season.parquet").exists()

    _shift(plays, pl.lit(True), -0.3).write_parquet(tmp_path / "rush_plays.parquet")
    with pytest.raises(ValueError, match="level gate failed"):
        main(argv)


def test_fit_cli_prints_and_writes_nothing(tmp_path, capsys):
    from cfb_model_build.rb_eval.cli import main

    plays = _families()[0]
    later = plays.filter(pl.col("season") == 2015).with_columns(season=pl.lit(2018, pl.Int64).cast(plays["season"].dtype))
    path = tmp_path / "rush_plays.parquet"
    pl.concat([plays, later]).write_parquet(path)
    assert main(["fit", "--plays", str(path)]) == 0
    assert "position_mean" in capsys.readouterr().out
    assert [p.name for p in tmp_path.iterdir()] == ["rush_plays.parquet"]
