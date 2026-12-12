"""Matrix + trainer tests for the FG / xPass / two-point models.

Mirrors test_train_ep.py / test_train_wp.py / test_features.py: synthetic frames
exercise the feature order, n-features, label derivation, and the binary:logistic
booster structure (so the trainers stay aligned with the shipped artifacts).
"""
import json

import numpy as np
import polars as pl
import xgboost as xgb

from cfb_model_build.model_training import constants as C
from cfb_model_build.model_training.features import fg_matrix, two_pt_matrix, two_pt_rows, xpass_matrix
from cfb_model_build.model_training.train_fg import train_fg
from cfb_model_build.model_training.train_two_pt import train_two_pt
from cfb_model_build.model_training.train_xpass import train_xpass


def _synth_fg_frame(n=400):
    rng = np.random.default_rng(0)
    return pl.DataFrame({
        "fg_attempt": [True] * n,
        "start.yardsToEndzone": rng.integers(1, 56, n),
        "fg_made": rng.integers(0, 2, n),
        # season is required by era-aware fg_matrix(era_onehot=True) -> era0..era3.
        "season": rng.integers(2004, 2026, n),
    })


def _synth_xpass_frame(n=600):
    rng = np.random.default_rng(1)
    return pl.DataFrame({
        "rush": rng.integers(0, 2, n).astype(bool),
        "pass": rng.integers(0, 2, n).astype(bool),
        "start.down": rng.integers(1, 5, n),
        "start.distance": rng.integers(1, 20, n),
        "start.yardsToEndzone": rng.integers(1, 99, n),
        "pos_score_diff_start": rng.integers(-21, 22, n),
        "start.TimeSecsRem": rng.integers(0, 3600, n),
        "period": rng.integers(1, 5, n),
        "season": rng.integers(2004, 2026, n),
    })


def _synth_two_pt_frame(n=300):
    rng = np.random.default_rng(2)
    return pl.DataFrame({
        "two_point_attempt": [True] * n,
        "pass_td": rng.integers(0, 2, n).astype(bool),
        "rush_td": [True] * n,
        "offense_score_play": [True] * n,
        "td_play": [True] * n,
        "pos_score_pts": rng.choice([6, 8], n),
        "start.pos_team_spread": rng.normal(0, 7, n),
        "homeTeamSpread": rng.normal(0, 7, n),
        "overUnder": rng.uniform(40, 70, n),
        "start.is_home": rng.integers(0, 2, n).astype(bool),
        "pos_score_diff_start": rng.integers(-21, 22, n),
        "season": rng.integers(2004, 2026, n),
    })


# --- matrices: feature order + label shape ------------------------------------

def test_fg_matrix_order_and_filter():
    X, y, w = fg_matrix(_synth_fg_frame())
    assert list(X.columns) == C.FG_FEATURES == ["yards_to_goal"]
    assert w is None
    assert set(np.unique(y)).issubset({0, 1})


def test_fg_matrix_drops_out_of_range_attempts():
    df = pl.DataFrame({
        "fg_attempt": [True, True, True, False],
        "start.yardsToEndzone": [0, 30, 56, 30],  # 0 and 56 out of [1,55]; False dropped
        "fg_made": [1, 1, 1, 1],
    })
    X, y, _ = fg_matrix(df)
    assert len(X) == 1 and X["yards_to_goal"].tolist() == [30]


def test_xpass_matrix_order_and_label():
    X, y, w = xpass_matrix(_synth_xpass_frame())
    assert list(X.columns) == C.XPASS_FEATURES
    assert len(C.XPASS_FEATURES) == 7
    assert w is None
    assert set(np.unique(y)).issubset({0, 1})


def test_xpass_era_is_ordinal_0_to_3():
    df = pl.DataFrame({
        "rush": [True, True, True, True],
        "pass": [False, False, False, False],
        "start.down": [1, 1, 1, 1],
        "start.distance": [10, 10, 10, 10],
        "start.yardsToEndzone": [50, 50, 50, 50],
        "pos_score_diff_start": [0, 0, 0, 0],
        "start.TimeSecsRem": [900, 900, 900, 900],
        "period": [1, 1, 1, 1],
        "season": [2005, 2010, 2016, 2022],
    })
    X, _, _ = xpass_matrix(df)
    assert X["era"].tolist() == [0, 1, 2, 3]


def test_two_pt_matrix_order_and_label():
    X, y, w = two_pt_matrix(_synth_two_pt_frame())
    assert list(X.columns) == C.TWO_PT_FEATURES
    assert C.TWO_PT_FEATURES == ["posteam_spread", "posteam_total", "pos_score_diff"]
    assert w is None
    assert set(np.unique(y)).issubset({0, 1})


def test_two_pt_rows_label_and_margin():
    """sdv-py #457: every offensive touchdown with a two-point try, labelled off the scoreboard.

    Not ESPN's two_point_conv_result (null on the second row, a real failed try), not a kicked
    try (7), not a defensive touchdown, and the margin is the one after the touchdown.
    """
    df = pl.DataFrame({
        "two_point_attempt": [True, True, True, False, True, False],
        "pass_td": [True, False, False, True, False, True],
        "rush_td": [False, True, True, False, True, False],
        "offense_score_play": [True, True, True, True, False, True],
        "td_play": [True] * 6,
        "pos_score_pts": [8, 6, 7, 7, 8, 6],  # the last: a missed kick, no try
        "two_point_conv_result": ["success", None, None, None, "success", None],
        "start.pos_team_spread": [0.0] * 6,
        "homeTeamSpread": [0.0] * 6,
        "overUnder": [50.0] * 6,
        "start.is_home": [True] * 6,
        "pos_score_diff_start": [-8, 3, 0, 0, 0, 0],
        "season": [2016] * 6,
    })
    X, y, _ = two_pt_matrix(df)
    assert y.tolist() == [1, 0]
    assert X["pos_score_diff"].tolist() == [-2, 9]


def test_two_pt_posteam_total_home_vs_away():
    df = pl.DataFrame({
        "two_point_attempt": [True, True],
        "pass_td": [True, True],
        "rush_td": [False, False],
        "offense_score_play": [True, True],
        "td_play": [True, True],
        "pos_score_pts": [8, 6],
        "start.pos_team_spread": [-3.0, 3.0],
        "homeTeamSpread": [-6.0, -6.0],
        "overUnder": [50.0, 50.0],
        "start.is_home": [True, False],
        "pos_score_diff_start": [0, 0],
        "season": [2020, 2020],
    })
    X, y, _ = two_pt_matrix(df)
    # home: (-6+50)/2 = 22 ; away: (50-(-6))/2 = 28
    assert X["posteam_total"].tolist() == [22.0, 28.0]
    assert y.tolist() == [1, 0]


def test_two_pt_rows_take_own_row_and_defensive_touchdown_tries():
    """sdv-py #1634: a try on its own row and one after a return touchdown are training rows.

    Both were flagged ``two_point_attempt`` and never became rows (98 of 2004's tries are on their own
    row). The own row is the trier's: 2 made, 0 failed, margin as served. On a return touchdown the
    trier is the defence: the possessing team's -8 is made, and spread, total and margin flip sides.
    A kickoff-return touchdown (not pass_td/rush_td, the receiving team's points) counts like an
    offensive one. A try the other side returned (-2) and a lone touchdown with no try are not rows.
    """
    df = pl.DataFrame({
        "two_point_attempt": [True, True, True, True, True, False, True],
        "pass_td": [False] * 7,
        "rush_td": [False] * 7,
        "offense_score_play": [False] * 6 + [True],
        "td_play": [False, False, True, True, False, True, True],
        "pos_score_pts": [2, 0, -8, -6, -2, -6, 8],
        "start.pos_team_spread": [-3.0, -3.0, -3.0, 7.0, -3.0, -3.0, 4.0],
        "homeTeamSpread": [-6.0] * 7,
        "overUnder": [50.0] * 7,
        "start.is_home": [True, True, True, False, True, True, False],
        "pos_score_diff_start": [-6, 4, 10, -3, 0, 0, -1],
        "season": [2004] * 7,
    })
    X, y, _ = two_pt_matrix(df)
    assert y.tolist() == [1, 0, 1, 0, 1]
    assert X["pos_score_diff"].tolist() == [-6, 4, -4, 9, 5]
    assert X["posteam_spread"].tolist() == [-3.0, -3.0, 3.0, -7.0, 4.0]
    # home 22, away 28 (test_two_pt_posteam_total_home_vs_away): a return flips to the other side
    assert X["posteam_total"].tolist() == [22.0, 22.0, 28.0, 22.0, 28.0]
    assert two_pt_rows(df)["two_pt_kind"].to_list() == [
        "own_row", "own_row", "defense_touchdown", "defense_touchdown", "touchdown"
    ]


# --- trainers: structure matches the shipped binary:logistic artifacts --------

def test_train_fg_is_era_logistic():
    # train_fg is era-aware to match the shipped era fg_model: the base
    # yards_to_goal feature plus the era0..era3 one-hot dummies, i.e.
    # with_era_onehot(C.FG_FEATURES) == ["yards_to_goal", "era0", ..., "era3"].
    m = train_fg(_synth_fg_frame(), nrounds=5)
    cfg = json.loads(m.save_config())["learner"]
    fg_era_feats = C.with_era_onehot(C.FG_FEATURES)
    assert m.num_features() == len(fg_era_feats)
    assert m.feature_names == fg_era_feats
    assert cfg["objective"]["name"] == "binary:logistic"


def test_train_fg_make_probability_never_rises_with_distance():
    """sdv-py #1632: the bundled fit rose at 44, 46, 49 and 56 yards. Noisy data must not make it rise."""
    rng = np.random.default_rng(1632)
    n = 6000
    ytg = rng.integers(1, 56, n)
    made = rng.random(n) < 1 / (1 + np.exp(-(3.2 - 0.07 * ytg)))
    df = pl.DataFrame({
        "fg_attempt": [True] * n,
        "start.yardsToEndzone": ytg,
        "fg_made": made,
        "season": rng.integers(2004, 2027, n),
    })
    m = train_fg(df)
    grid = np.arange(1, 56)
    for era in range(4):
        onehot = np.zeros((len(grid), 4))
        onehot[:, era] = 1
        p = m.predict(xgb.DMatrix(np.c_[grid, onehot], feature_names=C.with_era_onehot(C.FG_FEATURES)))
        assert (np.diff(p) <= 0).all(), (era, (grid[1:][np.diff(p) > 0] + 17).tolist())


def test_train_xpass_is_7feat_logistic():
    m = train_xpass(_synth_xpass_frame(), nrounds=5)
    cfg = json.loads(m.save_config())["learner"]
    assert m.num_features() == 7
    assert m.feature_names == C.XPASS_FEATURES
    assert cfg["objective"]["name"] == "binary:logistic"


def test_train_two_pt_is_3feat_logistic():
    m = train_two_pt(_synth_two_pt_frame(), nrounds=5)
    cfg = json.loads(m.save_config())["learner"]
    assert m.num_features() == 3
    assert m.feature_names == C.TWO_PT_FEATURES
    assert cfg["objective"]["name"] == "binary:logistic"


def test_cli_two_pt_card_counts_the_rows_fit_not_the_frame(tmp_path):
    """sdv-py #457: the card's n_training_rows was the frame's height (a two-point card said 2,219,971)."""
    from cfb_model_build.model_training.cli import main

    frame = _synth_two_pt_frame()
    frame = pl.concat([frame, frame.with_columns(two_point_attempt=pl.lit(False))]).with_columns(
        game_id=pl.lit(1), homeScore=pl.lit(7), awayScore=pl.lit(3), homeTeamName=pl.lit("A"), awayTeamName=pl.lit("B")
    )  # the cli adds a winner column first
    pbp = tmp_path / "pbp.parquet"
    frame.write_parquet(pbp)
    assert main(["train-two-pt", "--pbp", str(pbp), "--out", str(tmp_path / "two_pt.ubj")]) == 0
    card = json.loads((tmp_path / "two_pt.json").read_text())
    assert card["n_training_rows"] == len(two_pt_matrix(frame)[1]) < frame.height
