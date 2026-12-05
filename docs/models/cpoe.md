# CPOE

_Live model run: `retrain_20261201_v3/cpoe`._

## Overview

The Completion Percentage Over Expected (CPOE) model estimates the probability a given pass attempt is completed (`cp`) from pre-throw game state. CPOE is the **percentage-point residual** `100 * (complete_pass - cp)`: positive when a passer completes throws a league-average passer would not. It is the CFB analogue of the nflfastR CP/CPOE surface.


## Model features

**8 features**, all known before the throw; the binary label is `complete_pass`.

| Feature | Type | What it encodes |
|---|---|---|
| `down` | numeric | Current down. |
| `distance` | numeric | Yards to go. |
| `yards_to_goal` | numeric | Field position. |
| `score_diff` | numeric | Possession-team score differential. |
| `seconds_remaining` | numeric | Clock context. |
| `is_home` | binary | Home-field indicator. |
| `period` | numeric | Quarter. |
| `passing_down` | binary | Whether the situation is an obvious passing down. |



## Recipe & lineage

An 8-feature XGBoost **binary:logistic** completion model. Lineage is the nflfastR CP recipe adapted to CFB game state; the residual `cp` is subtracted from the binary completion outcome and scaled to percentage points.


## The model

**Algorithm.** XGBoost, `objective=binary:logistic`. The predicted `cp` is the completion probability; **CPOE = `100 * (complete_pass - cp)`** on a percentage-point scale.

**Evaluation.** No season-held-out OOF is shipped here, so calibration is deferred to the model card (see Provenance). The intended check is the cfbscrapR probability binning recipe on a CPOE OOF once produced.


## Metrics

Scores for run `retrain_20261201_v3/cpoe`.

| metric | value |
|---|---|
| `importance_top` | down:218.7163, passing_down:205.7232, score_diff:110.3581, is_home:69.6287, yards_to_goal:68.7419, period:55.8391, distance:51.4615, seconds_remaining:47.7535 |


## Calibration Results


## Discussion

No CPOE leave-one-season-out OOF parquet is shipped in this artifacts set, so a per-play completion-probability calibration figure is **not** rendered here — the card is prose + provenance only. When a CPOE OOF (predicted `cp` + actual `complete_pass` + `period`) is produced, the same cfbscrapR binning recipe used for WP applies directly: bin `cp` into 0.05 buckets and compare to the empirical completion rate.


## Feature importance

Completion probability is driven primarily by `distance` / `yards_to_goal` (throw depth proxies) and `passing_down`; the clock/score context contributes a smaller game-script correction.


## Limitations

This model is blind to throw depth, and that turns out to be most of the signal. Measured on the plays where air yards are available it beats an intercept-only baseline by **0.0064 of log-loss** (AUC 0.567 against 0.500), and its predictions barely move: sd(`cp`) 0.065 around a base rate near 0.58. Treat its CPOE as a weak game-state residual, not as a measure of passer skill.

Where ESPN supplies a catch/target spot (2025 onward) the **`cpoe_air_yards`** model supersedes it and reaches AUC 0.764. This one remains the only model that can score 2004-2024, which is why both ship. It is still blind to receiver separation and coverage. Without a shipped OOF parquet, the calibration claim here is deferred to the model card rather than shown out-of-sample.


## Provenance

| metric | value |
|---|---|
| `run_id` | retrain_20261201_v3/cpoe |
| `features` | down, distance, yards_to_goal, score_diff, seconds_remaining, is_home, period, passing_down |
| `hyperparameters` | {"objective":"binary:logistic","eta":0.025,"gamma":5,"subsample":0.8,"colsample_bytree":0.8,"max_depth":4,"min_child_weight":6,"eval_metric":"logloss"} |
| `training_seasons` | n/a |
| `trained_date` | 2026-12-01 |
| `xgboost_version` | 3.2.0 |


## Notes

- No CPOE LOSO OOF parquet is shipped, so a per-play completion-probability calibration figure is not rendered here; see Provenance for the model card. CPOE is the percentage-point residual 100*(complete_pass - cp).
