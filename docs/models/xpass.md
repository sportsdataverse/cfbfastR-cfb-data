# Expected Pass

_Live model run: `retrain_20261201_v3`._

## Overview

The expected-pass model estimates the probability that a scrimmage play is a **dropback (pass)** given pre-snap game state — a measure of how *predictable* an offense's tendency is in a given situation. It is the CFB analogue of the nflfastR xpass surface, where **`pass_oe = 100 * (pass - xpass)`** is the pass-rate over expected: positive when an offense passes more than situation-average.


## Model features

**7 features**, all pre-snap; one row per scrimmage play. The binary label is `is_pass` (dropback).

| Feature | Type | What it encodes |
|---|---|---|
| `down` | numeric | Current down — second by gain (651). |
| `distance` | numeric | Yards to go — **the top tendency driver** by gain (882); long-distance ⇒ pass. |
| `period` | numeric | Quarter (gain 388); late-game script shifts tendency. |
| `pos_score_diff` | numeric | Possession-team score differential (gain 277); trailing teams pass. |
| `TimeSecsRem` | numeric | Seconds remaining in the half (gain 214). |
| `yards_to_goal` | numeric | Field position (gain 173); red-zone/own-territory tendency. |
| `era` | ordinal | CFB rule era (gain 27); a coarse level shift in pass rate. |



## Recipe & lineage

A **7-feature** XGBoost **binary:logistic** dropback-probability model over **2.0M scrimmage plays** (2,012,943 rows), **150 trees**. Features are the pre-snap situation: `down`, `distance`, `yards_to_goal`, `pos_score_diff`, `TimeSecsRem`, `era`, `period`. **Distance leads** by gain (882), then down (651) — down/distance is the backbone of play-calling tendency. LOSO weighted calibration error is **0.0072**.


## The model

**Algorithm.** XGBoost, `objective=binary:logistic`, `eval_metric=logloss`, **150 boosting rounds**, `max_depth=5`, `eta=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=20`. The predicted probability is `xpass`; **`pass_oe = 100 * (pass - xpass)`** is the pass-rate-over-expected residual.

**Evaluation.** Leave-one-season-out over 2004-2026 (2.0M plays): train on the other seasons, predict the held-out one, pool the out-of-fold probabilities. Pooled weighted calibration error **0.0072**; the calibration figure facets by down.


## Metrics

Scores for run `retrain_20261201_v3`.

| metric | value |
|---|---|
| `n` | 2012943 |
| `logloss` | 0.5985 |
| `brier` | 0.2066 |
| `auc` | 0.7352 |
| `base_rate` | 0.4858 |
| `weighted_cal_err` | 0.0072 |
| `importance_top` | distance:882.0418, down:651.101, period:387.6201, pos_score_diff:276.5465, TimeSecsRem:213.9198, yards_to_goal:173.3701, era:26.5276 |


## Calibration Results

![](figures/xpass_calibration.png)


## Discussion

Metrics are pooled **leave-one-season-out (LOSO)** out-of-fold predictions over 2004-2026. The pooled **weighted calibration error is 0.0072** — predicted P(pass) tracks the empirical pass rate tightly across the probability range. The calibration figure **facets by down** (the xPass analogue of the WP quarter facets), so you can confirm calibration holds on each down — including the obvious-passing-down tails where tendency is most lopsided. `pass_oe` (pass minus xpass) is the actionable residual built on top of this surface. The figure's caption averages the calibration error of its 4 panels (0.0084). Over all plays pooled it is 0.0072.


## Feature importance

By XGBoost gain: **`distance` (882) > `down` (651) > `period` (388) > `pos_score_diff` (277) > `TimeSecsRem` (214) > `yards_to_goal` (173) > `era` (27)**. Down/distance carries the model — exactly the situational backbone of play-calling tendency — with score/clock/field-position refining it and the rule-era contributing a small level shift.


## Limitations

xPass is a **pre-snap** quantity: it sees down/distance/score/clock/era but **no personnel, formation, motion, or no-huddle signal**, so it captures the situation-explainable part of tendency only. Two offenses in identical game state get the same xpass; the *team* tendency lives in `pass_oe`, not in xpass itself. `era` contributes the least (gain 27) — it is a coarse rule-era level shift, not a strong driver.


## Provenance

| metric | value |
|---|---|
| `run_id` | retrain_20261201_v3 |
| `features` | down, distance, yards_to_goal, pos_score_diff, TimeSecsRem, era, period |
| `hyperparameters` | {"objective":"binary:logistic","eval_metric":"logloss","max_depth":5,"eta":0.1,"subsample":0.8,"colsample_bytree":0.8,"min_child_weight":20} |
| `training_seasons` | 2004, 2026 |
| `trained_date` | 2026-12-01 |
| `xgboost_version` | 3.2.0 |
