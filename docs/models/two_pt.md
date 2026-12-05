# Two-Point Conversion

_Live model run: `retrain_20261201_v3`._

## Overview

The two-point-conversion model estimates the probability a two-point attempt **succeeds**, given game context. It powers the **go-for-2 vs. extra-point** decision (`add_2pt_probs`): the model's success probability times two points is compared against the extra-point expected value, using sdv-py's fixed XP make rate **0.9851** (`_XP_MAKE_PROB`; the 2025 empirical CFB rate is 0.985).


## Model features

**4 features**; one row per two-point attempt. The binary label is `two_point_success`.

| Feature | Type | What it encodes |
|---|---|---|
| `posteam_spread` | numeric | Possession-team pregame spread (team-strength proxy). |
| `posteam_total` | numeric | Possession-team game total (offensive-quality proxy). |
| `pos_score_diff` | numeric | Possession-team score differential (game-script context). |
| `era` | ordinal | CFB rule era (level shift in conversion rate). |



## Recipe & lineage

A **4-feature** XGBoost **binary:logistic** success-probability model over **1,960 attempts**, **40 trees**, ~**48.9% base rate**. Features are game-context only: `posteam_spread`, `posteam_total`, `pos_score_diff`, `era`. The model is **near-constant** — its predictions range just **0.38-0.60**, capturing slight game-context variation around the base rate rather than the flat 0.45 cfb4th uses. LOSO weighted calibration error is **0.025**.


## The model

**Algorithm.** XGBoost, `objective=binary:logistic`, `eval_metric=logloss`, **40 boosting rounds**, `max_depth=2`, `eta=0.05`, `subsample=0.9`, `min_child_weight=40` — a deliberately shallow fit for a 1,960-row target. Predictions span just **0.38-0.60** around the **~48.9% base rate**.

**Evaluation.** Leave-one-season-out, pooled out-of-fold. Weighted calibration error **0.025**. The single-panel calibration figure is sparse because the model is near-constant — the faithful picture for a tiny sample. It feeds the go-for-2 vs. XP decision against sdv-py's fixed XP make rate **0.9851**.


## Metrics

Scores for run `retrain_20261201_v3`.

| metric | value |
|---|---|
| `n` | 1960 |
| `logloss` | 0.6916 |
| `brier` | 0.2492 |
| `auc` | 0.532 |
| `base_rate` | 0.4888 |
| `weighted_cal_err` | 0.0251 |


## Calibration Results

![](figures/two_pt_calibration.png)


## Discussion

Metrics are pooled **leave-one-season-out (LOSO)** out-of-fold predictions. With only 1,960 attempts the surface is deliberately shallow (depth-2 trees), and the predictions hug the **~49% base rate** (range 0.38-0.60). The pooled weighted calibration error is **0.025** — looser than the high-volume heads, as expected from the tiny, noisy sample. The single-panel calibration figure bins predicted vs. actual success; it is **sparse** because the predictions are near-constant, which is the honest picture for a 2.0K-attempt target.


## Feature importance

By XGBoost gain `pos_score_diff` leads, then `posteam_total` and `posteam_spread`; they carry what little structure the 1,960-attempt sample supports, and `era` carries no gain (no tree splits on it). Because the model is near-constant, no single feature moves the prediction far from the ~49% base rate.


## Limitations

The sample is **tiny** (1,960 attempts), so the model is **near-constant** and cannot resolve fine context — treat it as a slightly-context-adjusted base rate, not a sharp per-play estimate. It has **no air-yards, play-call, or personnel** inputs and no defensive context. The calibration bins are sparse by construction; the decision it feeds (go-for-2 vs. XP) is therefore driven mostly by the ~49% level against the 0.9851 XP make rate, with only small game-context tilts.


## Provenance

| metric | value |
|---|---|
| `run_id` | retrain_20261201_v3 |
| `features` | posteam_spread, posteam_total, pos_score_diff, era |
| `hyperparameters` | {"objective":"binary:logistic","eval_metric":"logloss","max_depth":2,"eta":0.05,"subsample":0.9,"min_child_weight":40} |
| `training_seasons` | 2004, 2026 |
| `trained_date` | 2026-12-01 |
| `xgboost_version` | 3.2.0 |
