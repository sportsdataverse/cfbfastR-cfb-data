# Field Goal (make prob)

_Live model run: `retrain_20261201_v3`._

## Overview

The field-goal model estimates the probability a placekick is **made**, given only the kick distance. The single input is `yards_to_goal` (the kick distance is `yards_to_goal + 17`). It is **bundled in sdv-py** and powers the field-goal branch of the fourth-down decision surface: the expected value of attempting a field goal is this make probability times three points.


## Model features

**1 feature**; one row per field-goal attempt. The binary label is `fg_made`.

| Feature | Type | What it encodes |
|---|---|---|
| `yards_to_goal` | numeric | Field position of the snap; the kick distance is `yards_to_goal + 17`. The **only** input — distance is everything for a placekick. |



## Recipe & lineage

A **1-feature** XGBoost **binary:logistic** make-probability model over **44,835 attempts** (~73% make rate), **60 trees**. Distance is everything — with one feature the model *is* the empirical make-rate-by-distance curve, smoothed by the boosting. LOSO weighted calibration error is **0.0063**: binned predicted make probability is within about 0.006 of the empirical make rate on average.


## The model

**Algorithm.** XGBoost, `objective=binary:logistic`, `eval_metric=logloss`, **60 boosting rounds**, `max_depth=3`, `eta=0.1`, `subsample=0.8`, `min_child_weight=5` (30 before the 2026-12-12 refit), constrained monotone-decreasing in `yards_to_goal`. The predicted probability is the make probability; the fourth-down FG expected value is `3 * P(make)`.

**Evaluation.** Leave-one-season-out over 2004-2026 (44,835 attempts): train on the other seasons, predict the held-out one, pool the out-of-fold make probabilities. The pooled weighted calibration error is **0.0063** — predicted tracks actual to within about 0.006 on average across distances.

**Rule-era variant (June 2026 study).** Adding the one-hot era dummies (`era0..era3`) gave a small but consistent out-of-fold gain — pooled LOSO logloss **0.5258 → 0.5240**. `fg_era.ubj` (yards_to_goal + era0..era3) was not retrained in this run; the numbers above are for the distance-only model.


## Metrics

Scores for run `retrain_20261201_v3`.

| metric | value |
|---|---|
| `n` | 44835 |
| `logloss` | 0.5226 |
| `brier` | 0.174 |
| `auc` | 0.7123 |
| `base_rate` | 0.7345 |
| `weighted_cal_err` | 0.0063 |


## Calibration Results

![](figures/fg_calibration.png)


## Discussion

Metrics are pooled **leave-one-season-out (LOSO)** out-of-fold predictions over 2004-2026. The headline number is the **weighted calibration error of 0.0063** — the predicted make probabilities are essentially exact across the whole distance range. The calibration figure bins the predicted make probability into 0.05 buckets and plots it against the empirical make rate (point size = n, y=x reference); because the lone feature is distance, this doubles as the make-prob-vs-distance curve.


## Feature importance

There is only one feature, so importance is trivial: `yards_to_goal` carries 100% of the signal. The interpretable view is the make-probability curve the model traces as distance grows. Since sdv-py #1632 the recipe is constrained (`monotone_constraints={"yards_to_goal": -1}`) so the curve never rises with distance; the bundled model (fit 2026-12-01) predates that and rises at 33, 44, 46, 49 and 56 yards in the current era (and at 39 in eras 0-2) until it is refit, and any tree fit is flat past about 58 yards, where 149 of 44,835 attempts sit.


## Limitations

The model is blind to everything except distance — no kicker identity, no weather, no wind, no surface, no snap/hold quality. Long attempts are thin in the data, so the fit **extrapolates past ~59 yards** on very few examples and should be read with caution there. Because it is distance-only, it captures the league-average make curve, not a particular kicker's leg.


## Provenance

| metric | value |
|---|---|
| `run_id` | retrain_20261201_v3 |
| `features` | yards_to_goal, era0, era1, era2, era3 |
| `hyperparameters` | {"objective":"binary:logistic","eval_metric":"logloss","max_depth":3,"eta":0.1,"subsample":0.8,"min_child_weight":30} |
| `training_seasons` | 2004, 2026 |
| `trained_date` | 2026-12-01 |
| `xgboost_version` | 3.2.0 |
