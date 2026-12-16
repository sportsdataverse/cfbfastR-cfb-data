"""Feature contracts, column crosswalk, EP class mapping, and XGBoost params.

The EP/WP feature lists are imported from sdv-py's model_vars at runtime so this
module can NEVER drift from the shipped inference contract (a test asserts equality).
"""
from __future__ import annotations

from sportsdataverse.cfb import model_vars as _mv

# --- shipped inference contracts (re-exported for clarity + a drift test) ---
EP_FEATURES: list[str] = list(_mv.ep_final_names)            # 8
WP_SPREAD_FEATURES: list[str] = list(_mv.wp_final_names)     # 13
WP_NAIVE_FEATURES: list[str] = [c for c in _mv.wp_final_names if c != "spread_time"]  # 12
# EP half feature (ACC-2026-0311): 1 from the third period on, else 0. `TimeSecsRem` counts the
# seconds left in the HALF, so the shipped 8-feature model reads the last two minutes of Q2 and of
# Q4 as one state. They are not: on 2023-25 snaps the shipped booster under-predicts Q2 there by
# 0.6-1.0 points and over-predicts Q4 by 0.3-0.9 (models/ep/PREREG_ep_half.md). The 9-feature
# recipe is a candidate until the owner promotes it, so `train-ep` keeps `shipped` by default:
# the annual cron must not publish a booster the pinned sdv-py cannot score.
EP_HALF_FEATURE = "is_second_half"
EP_HALF_FEATURES: list[str] = [*EP_FEATURES, EP_HALF_FEATURE]  # 9
EP_FEATURE_SETS: dict[str, list[str]] = {"shipped": EP_FEATURES, "half": EP_HALF_FEATURES}
EP_CLASS_TO_SCORE: dict[int, int] = dict(_mv.ep_class_to_score_mapping)
# class order: 0 TD, 1 Opp_TD, 2 FG, 3 Opp_FG, 4 Safety, 5 Opp_Safety, 6 No_Score
NEXT_SCORE_TO_LABEL: dict[str, int] = {
    "Touchdown": 0, "Opp_Touchdown": 1, "Field_Goal": 2, "Opp_Field_Goal": 3,
    "Safety": 4, "Opp_Safety": 5, "No_Score": 6,
}

# --- CFBPlayProcess (final.json plays) -> the columns the EP/WP feature builders need.
EP_SOURCE = {
    "TimeSecsRem": "start.TimeSecsRem", "yards_to_goal": "start.yardsToEndzone",
    "distance": "start.distance", "down_1": "down_1", "down_2": "down_2",
    "down_3": "down_3", "down_4": "down_4", "pos_score_diff_start": "pos_score_diff_start",
}
WP_SOURCE = {
    "pos_team_receives_2H_kickoff": "start.pos_team_receives_2H_kickoff",
    "spread_time": "start.spread_time", "TimeSecsRem": "start.TimeSecsRem",
    "adj_TimeSecsRem": "start.adj_TimeSecsRem",
    "ExpScoreDiff_Time_Ratio": "start.ExpScoreDiff_Time_Ratio",
    "pos_score_diff_start": "pos_score_diff_start", "down": "start.down",
    "distance": "start.distance", "yards_to_goal": "start.yardsToEndzone",
    "is_home": "start.is_home", "pos_team_timeouts_rem_before": "start.posTeamTimeouts",
    "def_pos_team_timeouts_rem_before": "start.defPosTeamTimeouts", "period": "period",
}

# --- labeling source columns (final.json plays) ---
LBL = {
    "game_id": "game_id", "drive_id": "drive.id", "period": "period",
    "pos_team": "pos_team", "def_pos_team": "def_pos_team",
    "scoring_play": "scoring_play", "offense_score_play": "offense_score_play",
    "defense_score_play": "defense_score_play", "play_type": "type.text",
    "pos_score_diff": "pos_score_diff_start",
}

# --- XGBoost params (exact, confirmed recipes — do not alter the numbers) ---
EP_PARAMS = dict(booster="gbtree", objective="multi:softprob", eval_metric="mlogloss",
                 num_class=7, eta=0.025, gamma=1, subsample=0.8, colsample_bytree=0.8,
                 max_depth=5, min_child_weight=1)
EP_NROUNDS = 525

WP_SPREAD_PARAMS = dict(booster="gbtree", objective="binary:logistic", eval_metric="logloss",
                        eta=0.02, gamma=0.3445502, subsample=0.7204741,
                        colsample_bytree=0.5714286, max_depth=5, min_child_weight=14)
WP_SPREAD_NROUNDS = 760
WP_NAIVE_PARAMS = dict(booster="gbtree", objective="binary:logistic", eval_metric="logloss",
                       eta=0.2, gamma=0, subsample=0.8, colsample_bytree=0.8,
                       max_depth=4, min_child_weight=1)
WP_NAIVE_NROUNDS = 65

# Stage-1 (divergent keepers `03`) WP-spread params — replica target only.
WP_SPREAD_PARAMS_STAGE1 = dict(booster="gbtree", objective="binary:logistic",
                               eval_metric="logloss", eta=0.05, gamma=0.79012017,
                               subsample=0.9224245, colsample_bytree=5 / 12, max_depth=5,
                               min_child_weight=7)
WP_SPREAD_NROUNDS_STAGE1 = 534

QBR_PARAMS = dict(booster="gbtree", objective="reg:squarederror", eta=0.1,
                  subsample=0.8, colsample_bytree=0.8, max_depth=4, min_child_weight=1)
QBR_NROUNDS = 45  # matches shipped qbr_model.ubj tree count

# --- Ordinal CFB rule-era factor (shared FG/xPass/two-pt helper) ---------------
# Boundaries track major clock / targeting / tempo / modern-tempo rule changes
# (matches the fourth_down ordinal era exactly):
#   0: 2004-2006   1: 2007-2013   2: 2014-2020   3: 2021+.
ERA_BOUNDS: tuple[int, int, int] = (2006, 2013, 2020)
# First season the models train on: cfb-raw also holds 2001-2003 finals, which have no era bucket.
FIRST_TRAIN_SEASON = 2004

# --- One-hot CFB rule-era dummies (era-experiment encoding) ---------------------
# nflfastR-style 0/1 dummy columns derived from ERA_BOUNDS (one column per bucket).
# Training starts at FIRST_TRAIN_SEASON (2004), so there is no pre-2004 bucket — len(ERA_BOUNDS)+1 = 4
# columns era0..era3. This is the encoding evaluated by era_experiment.py; the
# ordinal `era` factor (above) remains the shipped FG/xPass/two-pt/fourth-down
# convention until a one-hot retrain is promoted.
ERA_ONEHOT_COLS: list[str] = [f"era{i}" for i in range(len(ERA_BOUNDS) + 1)]  # era0..era3


def with_era_onehot(feats: list[str]) -> list[str]:
    """Return ``feats`` with any ordinal ``era`` swapped for the one-hot era columns.

    Used by the era experiment to derive the augmented feature order from a base
    feature list (drops a pre-existing ordinal ``era`` so the two encodings are
    never both present).
    """
    return [f for f in feats if f != "era"] + ERA_ONEHOT_COLS

# --- FG model (fg_model.ubj) — single-feature make-probability surface ---------
FG_FEATURES: list[str] = ["yards_to_goal"]  # <- start.yardsToEndzone, attempts in [1,55]
# A longer kick is never likelier to be made (sdv-py #1632): unconstrained, the 2026-12-01 fit rose
# at 33, 39, 44 and 49 yards in eras 0-1, 33, 39 and 44 in era 2, and 33, 44, 46, 49 and 56 in era 3
# (models/refit_checks/2026-12-12.json `previous_booster`), and was flat from 58 yards (149 of 44,835 attempts);
# min_child_weight 5 (was 30; owner pick 2026-12-12) lets the last split sit deeper, flat from 61.
# LOSO Brier 0.17389 vs 0.17395 (model_training/refit_checks.py, models/refit_checks/2026-12-12.json).
# In the current era the tail reads below what kickers made (LOSO 58-60 yards 0.35 vs 0.39
# observed, n=66; 61+ 0.31 vs 0.39, n=18; the min_child_weight 30 recipe read 0.37/0.37;
# models/refit_checks/2026-12-12.json `by_band`). Before 2021 each 58+ band holds 4-24 kicks, too few to judge.
FG_PARAMS = dict(objective="binary:logistic", eval_metric="logloss", max_depth=3,
                 eta=0.1, subsample=0.8, min_child_weight=5,
                 monotone_constraints={"yards_to_goal": -1})
FG_NROUNDS = 60

# --- xPass model (xpass_model.ubj) — pass-vs-rush tendency surface (7 feats) ----
XPASS_FEATURES: list[str] = [
    "down", "distance", "yards_to_goal", "pos_score_diff", "TimeSecsRem", "era", "period",
]
XPASS_PARAMS = dict(objective="binary:logistic", eval_metric="logloss", max_depth=5,
                    eta=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=20)
XPASS_NROUNDS = 150

# --- two-point model (two_pt_model.ubj) — 2pt-conversion-success surface (3) ----
# No era (sdv-py #457): the tries are labelled almost only from 2014, so era took two values;
# leave-one-season-out an era variant (min_child_weight 20, 100 rounds) did worse, and a season
# trend only tied and would extrapolate past the last season. 25 rounds, not 40: 40 was
# over-confident (slope 0.81) at the same Brier. Both choices were made on the gate's own folds;
# two_pt_gate recomputes every option into the record's "selection" block. That block is a
# separate numpy loop, and xgboost's row sampling follows row order, so its "shipped" row differs
# from arms.new (Brier 0.24406 vs 0.24411; ECE and slope by more): gaps that size are noise.
TWO_PT_FEATURES: list[str] = ["posteam_spread", "posteam_total", "pos_score_diff"]
TWO_PT_PARAMS = dict(objective="binary:logistic", eval_metric="logloss", max_depth=2,
                     eta=0.05, subsample=0.9, min_child_weight=40)
TWO_PT_NROUNDS = 25

# Known-bad games excluded by keepers 02/03 + model_training.R (ESPN data defects).
BAD_GAME_IDS: set[int] = {
    400603838, 401020760, 400933849, 400547737, 400547739, 401012806,
    401021693, 400787470, 401112262, 401114227, 401147693, 401015042,
    400986609, 400763439,
}
