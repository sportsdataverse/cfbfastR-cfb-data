"""Tests for the fourth-down GO win-probability layer (get_go_wp_py).

They score 96 real fourth downs (``fourth_down_plays.csv``) with the published boosters: the locked
sportsdataverse-py bundles the ``cfb_model_artifacts`` files, so no download is needed. The oracle is that
package's own ``get_go_wp``, the function behind ``go_wp`` in the published play-by-play. The synthetic smoke
test only covers the ordinal-era contract, which no published booster uses.
"""
import pathlib

import numpy as np
import pandas as pd
import polars as pl
import pytest
import sportsdataverse.cfb.cfb_fourth_down as sdv_fourth_down
import xgboost as xgb

from cfb_model_build.model_training.fourth_down.constants import FD_FEATURES_ERA_ONEHOT
from cfb_model_build.model_training.fourth_down.fourth_down_decision import get_go_wp_py

MODELS = pathlib.Path(sdv_fourth_down.__file__).parent / "models"
PLAYS = pathlib.Path(__file__).parents[2] / "fixtures" / "model_training" / "fourth_down_plays.csv"
OUT_COLS = ["go_wp", "first_down_prob", "wp_succeed", "wp_fail"]


@pytest.fixture(scope="module")
def boosters():
    """The published fd / EP / WP-spread boosters, in get_go_wp_py's argument order."""
    return tuple(xgb.Booster(model_file=str(MODELS / f)) for f in ("fd_model.ubj", "ep_model.ubj", "wp_spread.ubj"))


@pytest.fixture(scope="module")
def plays() -> pl.DataFrame:
    return pl.read_csv(PLAYS)


def _play(**overrides) -> dict:
    """A 4th-and-1 at midfield, level, midway through the second quarter."""
    return {
        "start.down": 4, "start.distance": 1, "start.yardsToEndzone": 50,
        "start.pos_team_spread": 0.0, "pos_score_diff_start": 0,
        "start.TimeSecsRem": 450, "start.adj_TimeSecsRem": 2250,
        "start.pos_team_receives_2H_kickoff": False, "start.posTeamTimeouts": 3,
        "start.defPosTeamTimeouts": 3, "start.is_home": True, "period": 2,
        "season": 2022, "overUnder": 55.0, "homeTeamSpread": 0.0, **overrides,
    }


def test_published_booster_is_the_one_hot_era_model(boosters):
    assert boosters[0].feature_names == FD_FEATURES_ERA_ONEHOT


def test_matches_the_served_go_wp_on_real_plays(boosters, plays):
    """Every situation: all four rule eras, both halves, kneel-out range, last snaps and overtime."""
    ours = get_go_wp_py(plays, *boosters)
    served = sdv_fourth_down.get_go_wp(plays)
    assert len(ours) == len(plays) == 96
    diff = (ours[OUT_COLS].astype(float) - served[OUT_COLS].astype(float)).abs().max(axis=1)
    worst = diff.groupby(plays["situation"].to_numpy()).max()
    assert (worst < 1e-9).all(), worst.to_dict()
    pd.testing.assert_frame_equal(ours[OUT_COLS].isna(), served[OUT_COLS].isna())
    for col in ("go_wp", "first_down_prob"):
        assert ours[col].between(0.0, 1.0).all()


def test_the_rule_era_reaches_the_booster(boosters):
    """One play in four seasons, one per era: era0..era3 must not collapse into one."""
    rows = pl.DataFrame([_play(**{"start.distance": 5, "season": s}) for s in (2005, 2010, 2018, 2024)])
    assert get_go_wp_py(rows, *boosters)["first_down_prob"].nunique() == 4


def test_first_down_prob_short_beats_long(boosters):
    rows = pl.DataFrame([_play(), _play(**{"start.distance": 20})])
    short, long = get_go_wp_py(rows, *boosters)["first_down_prob"]
    assert short > long


def test_overtime_possession_order_column_is_read(boosters, plays):
    """The optional ot_second_possession column, which only the live pipeline passes, changes overtime."""
    ot = plays.filter((pl.col("period") >= 5) & (pl.col("pos_score_diff_start") == 0))
    assert ot.height > 0
    first, second = (ot.with_columns(ot_second_possession=pl.lit(v)) for v in (False, True))
    ours = [get_go_wp_py(f, *boosters)["go_wp"].to_numpy() for f in (first, second)]
    for got, frame in zip(ours, (first, second)):
        np.testing.assert_allclose(got, sdv_fourth_down.get_go_wp(frame)["go_wp"].to_numpy(), atol=1e-9)
    assert not np.allclose(*ours)


def test_play_without_a_spot_scores_nan_and_leaves_the_rest_alone(boosters, plays):
    full = get_go_wp_py(plays.head(3), *boosters)
    holed = get_go_wp_py(
        plays.head(3).with_columns(pl.when(pl.int_range(pl.len()) != 1).then(pl.col("start.distance")).alias("start.distance")),
        *boosters,
    )
    assert holed.loc[1, OUT_COLS].isna().all()
    np.testing.assert_allclose(
        holed.loc[[0, 2], OUT_COLS].astype(float), full.loc[[0, 2], OUT_COLS].astype(float), atol=1e-6
    )


def test_no_play_can_convert(boosters):
    """4th-and-70 is past the model's 65-yard cap, so the frame has no converted bucket at all."""
    rows = pl.DataFrame([_play(**{"start.distance": 70, "start.yardsToEndzone": 90})])
    out = get_go_wp_py(rows, *boosters)
    assert out["first_down_prob"].iloc[0] == 0.0 and np.isnan(out["wp_succeed"].iloc[0])
    assert out["go_wp"].iloc[0] == pytest.approx(sdv_fourth_down.get_go_wp(rows)["go_wp"].iloc[0], abs=1e-9)


def test_missing_market_line_is_scored_as_missing(boosters, plays):
    rows = plays.drop("overUnder", "homeTeamSpread")
    np.testing.assert_allclose(
        get_go_wp_py(rows, *boosters)["go_wp"], sdv_fourth_down.get_go_wp(rows)["go_wp"], atol=1e-9
    )


@pytest.mark.parametrize("col", ["season", "start.distance", "pos_score_diff_start"])
def test_missing_state_column_raises(boosters, plays, col):
    with pytest.raises(ValueError, match=col):
        get_go_wp_py(plays.drop(col), *boosters)


def test_null_season_raises(boosters, plays):
    """A null season would score as the 2021+ era."""
    with pytest.raises(ValueError, match="null season"):
        get_go_wp_py(plays.with_columns(season=pl.lit(None, dtype=pl.Int64)), *boosters)


def test_unknown_feature_contract_raises(boosters, plays):
    _, ep, wp = boosters
    with pytest.raises(ValueError, match="fd_model was fit on"):
        get_go_wp_py(plays.head(1), ep, ep, wp)


def test_empty_input_returns_empty_with_columns():
    df = pl.DataFrame({c: pl.Series([], dtype=pl.Int64) for c in (
        "start.down", "start.distance", "start.yardsToEndzone", "period", "season"
    )})
    out = get_go_wp_py(df, None, None, None)
    for col in ("go_wp", "first_down_prob", "wp_succeed", "wp_fail"):
        assert col in out.columns
    assert len(out) == 0


def test_ordinal_era_booster_still_scores():
    """End-to-end wiring with tiny stand-in boosters on the ordinal-era contract."""
    rng = np.random.default_rng(0)

    # tiny fd_model: 6-feat, 76-class softprob
    fd_X = pd.DataFrame({
        "down": rng.integers(3, 5, 300).astype(float),
        "distance": rng.integers(1, 25, 300).astype(float),
        "yards_to_goal": rng.integers(2, 99, 300).astype(float),
        "posteam_total": rng.uniform(20, 70, 300),
        "posteam_spread": rng.uniform(-30, 30, 300),
        "era": rng.integers(0, 4, 300).astype(float),
    })
    fd_y = rng.integers(0, 76, 300)
    fd = xgb.train(
        {"objective": "multi:softprob", "num_class": 76, "max_depth": 2},
        xgb.DMatrix(fd_X, label=fd_y), num_boost_round=3,
    )

    # tiny EP: 8-feat, 7-class softprob
    ep_X = pd.DataFrame(rng.random((300, 8)), columns=[
        "TimeSecsRem", "yards_to_goal", "distance",
        "down_1", "down_2", "down_3", "down_4", "pos_score_diff_start",
    ])
    ep = xgb.train(
        {"objective": "multi:softprob", "num_class": 7, "max_depth": 2},
        xgb.DMatrix(ep_X, label=rng.integers(0, 7, 300)), num_boost_round=3,
    )

    # tiny WP: 13-feat binary:logistic
    wp_cols = [
        "pos_team_receives_2H_kickoff", "spread_time", "TimeSecsRem", "adj_TimeSecsRem",
        "ExpScoreDiff_Time_Ratio", "pos_score_diff_start", "down", "distance",
        "yards_to_goal", "is_home", "pos_team_timeouts_rem_before",
        "def_pos_team_timeouts_rem_before", "period",
    ]
    wp_X = pd.DataFrame(rng.random((300, 13)), columns=wp_cols)
    wp = xgb.train(
        {"objective": "binary:logistic", "max_depth": 2},
        xgb.DMatrix(wp_X, label=rng.integers(0, 2, 300)), num_boost_round=3,
    )

    rows = pl.DataFrame([
        {
            "start.down": 4, "start.distance": d, "start.yardsToEndzone": ytg,
            "start.pos_team_spread": -2.5, "pos_score_diff_start": 0,
            "start.TimeSecsRem": 1500, "start.adj_TimeSecsRem": 1500,
            "start.pos_team_receives_2H_kickoff": False, "start.posTeamTimeouts": 3,
            "start.defPosTeamTimeouts": 3, "start.is_home": True, "period": 2,
            "season": 2022, "overUnder": 55.0, "homeTeamSpread": -2.5,
        }
        for d, ytg in [(1, 50), (5, 50), (10, 60), (2, 2)]
    ])
    out = get_go_wp_py(rows, fd, ep, wp)
    assert len(out) == 4
    for col in ("go_wp", "first_down_prob", "wp_succeed", "wp_fail"):
        v = out[col].to_numpy().astype(float)
        ok = v[~np.isnan(v)]
        assert ((ok >= 0.0) & (ok <= 1.0)).all(), f"{col} out of [0,1]"
    # first_down_prob must be well-defined (not nan) for every play
    assert not np.isnan(out["first_down_prob"].to_numpy().astype(float)).any()
