# Field Goal (make prob)

## Overview

The field-goal model estimates the probability a placekick is **made**, given the kick distance and the rule era. The inputs are `yards_to_goal` (the kick distance is `yards_to_goal + 17`) and the one-hot era dummies. It is **bundled in sdv-py** and powers the field-goal branch of the fourth-down decision surface: the expected value of attempting a field goal is this make probability times three points.


## Model features

**5 features**; one row per field-goal attempt. The binary label is `fg_made`.

| Feature | Type | What it encodes |
|---|---|---|
| `yards_to_goal` | numeric | Field position of the snap; the kick distance is `yards_to_goal + 17`. Monotone-decreasing by constraint. |
| `era0`..`era3` | one-hot | CFB rule era (<=2006, 2007-13, 2014-20, >=2021). |



## Recipe & lineage

A **5-feature** XGBoost **binary:logistic** make-probability model over **44,835 attempts** (~73% make rate), **60 trees**, constrained so a longer kick is never likelier to be made (sdv-py #1632). Distance carries the model; the era dummies shift the curve's level. Leave-one-season-out Brier **0.17389** (logloss **0.5224**), calibration slope **0.98**, and a pooled, count-weighted 10-bin calibration error of **0.003** (the long-kick tail is off by more; see Limitations).


## The model

**Algorithm.** XGBoost, `objective=binary:logistic`, `eval_metric=logloss`, **60 boosting rounds**, `max_depth=3`, `eta=0.1`, `subsample=0.8`, `min_child_weight=5`, `monotone_constraints={yards_to_goal: -1}` (2026-12-12 refit; the 2026-12-01 fit had `min_child_weight=30` and no constraint, and rose with distance at 33, 39, 44 and 49 yards in era0 and era1, 33, 39 and 44 in era2, and 33, 44, 46, 49 and 56 in era3: `previous_booster.rises_by_era` in `models/refit_checks/2026-12-12.json`). The predicted probability is the make probability; the fourth-down FG expected value is `3 * P(make)`.

**Evaluation.** Leave-one-season-out over 2004-2026 (44,835 attempts): train on the other seasons, predict the held-out one, pool the out-of-fold make probabilities. The pooled Brier is **0.17389** against **0.19503** for the base rate.

**Rule-era variant (June 2026 study, PR #10).** Adding the one-hot era dummies (`era0..era3`) gave a small but consistent out-of-fold gain: pooled LOSO logloss **0.5258 → 0.5240** (`model_training/era_artifacts.py`; the retrain on the reprocessed corpus in `docs/models/era_model_refresh.md` read 0.5265 → 0.5247). Every FG fit shipped since carries the era dummies.


## Metrics

| metric | value |
|---|---|
| `n` | 44835 |
| `logloss` | 0.5224 |
| `brier` | 0.1739 |
| `auc` | 0.7126 |
| `base_rate` | 0.7345 |
| `weighted_cal_err` | 0.0059 |


## Calibration Results

![](figures/fg_calibration.png)


## Discussion

Metrics are pooled **leave-one-season-out (LOSO)** out-of-fold predictions over 2004-2026. Pooled over 10 equal-count bins, the predicted make probabilities track the empirical rate (count-weighted calibration error **0.003**; over the metrics table's 0.05-wide bins, `weighted_cal_err`, it is **0.0059**); the thin long-kick tail is the exception (Limitations). On the same folds the constrained recipe is no worse than the unconstrained one it replaced (Brier **0.17389** vs **0.17395**). The calibration figure bins the predicted make probability into 0.05 buckets and plots it against the empirical make rate (point size = n, y=x reference); because the model is mostly distance, this doubles as the make-prob-vs-distance curve.


## Feature importance

`yards_to_goal` carries **95.4%** of the published booster's total gain and `era3` 3.2% (xgboost `total_gain`); the era dummies shift the level. The interpretable view is the make-probability curve, which by constraint never rises as distance grows.


## Limitations

The model sees only distance and the rule era — no kicker identity, no weather, no wind, no surface, no snap/hold quality. Long attempts are thin (149 of 44,835 are from 58+ yards, 39 from 61+), so the curve is **flat from 61 yards** (0.16-0.20 before 2021, 0.31 since; the 2026-12-01 fit was flat from 58 at 0.30-0.40, its `previous_booster` curve in `models/refit_checks/2026-12-12.json`) and should be read with caution there: in the current era it reads below what kickers made (61+ yards 0.31 against 0.39 observed, 18 kicks). It captures the league-average make curve, not a particular kicker's leg.


## Provenance

| metric | value |
|---|---|
| `features` | yards_to_goal, era0, era1, era2, era3 |
| `hyperparameters` | {"objective":"binary:logistic","eval_metric":"logloss","max_depth":3,"eta":0.1,"subsample":0.8,"min_child_weight":5,"monotone_constraints":{"yards_to_goal":-1}} |
| `training_seasons` | 2004, 2026 |
| `trained_date` | 2026-12-12 |
| `xgboost_version` | 3.2.0 |
