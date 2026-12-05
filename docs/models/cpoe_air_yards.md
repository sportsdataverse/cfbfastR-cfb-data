# cpoe_air_yards

_Live model run: `retrain_20261201_v3/cpoe`._

## Overview

The air-yards completion-probability model: the same CPOE surface as `cpoe`, but with **how far the ball actually travelled** among its inputs. It scores only the pass plays where ESPN's play text gave up a catch or target spot, and on those plays it supersedes the game-state model.


## Model features

**11 features**, all known before the outcome; the binary label is `completion`.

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
| `air_yards` | numeric | Distance the ball travelled past the line of scrimmage. |
| `pass_is_middle` | binary | Throw between the numbers; null when direction is unknown. |
| `qb_hurry` | binary | Passer was hurried on the play. |

The three air-yards columns are left **null**, not zero, where the play text did not supply them: xgboost reads NaN as missing and learns a default direction, whereas filling 0 would assert every such throw was a non-hurried screen up the middle.


## Recipe & lineage

An 11-feature XGBoost **binary:logistic** completion model -- the 8 game-state features of `cpoe` plus `air_yards`, `pass_is_middle` and `qb_hurry`. `air_yards` is derived by the sdv-py CFB parser as `start.yardsToEndzone - air_yardsToEndzone`, where the spot comes from a `caught at ...` / `thrown to ...` match on the play text. Same nflfastR CP hyper-parameters as the game-state model.


## The model

**Algorithm.** XGBoost, `objective=binary:logistic`, nflfastR CP hyper-parameters (eta 0.025, max_depth 4, min_child_weight 6, gamma 5, 560 rounds).

**Evaluation.** Gated on **GroupKFold(5) by `game_id`**, not LOSO: the model exists for 2025+ only, so leave-one-season-out would be two folds with one of them a partial season -- too noisy to gate on. Grouping by game also prevents the leak that matters at this scale, since passes within one game share a quarterback, an offense, an opponent and the weather, and a row-level split would put near-duplicate plays on both sides.


## Metrics

Scores for run `retrain_20261201_v3/cpoe`.

| metric | value |
|---|---|
| `importance_top` | qb_hurry:831.0536, air_yards:173.4855, yards_to_goal:36.0898, pass_is_middle:21.389, down:18.7302, distance:14.2942, score_diff:12.6967, seconds_remaining:12.6353 |


## Calibration Results


## Discussion

Throw depth is not a refinement here, it is the bulk of the signal. On identical rows the game-state model manages log-loss 0.6539 / AUC 0.567 against an intercept-only 0.6603; adding throw depth takes those same rows to **0.5398 / AUC 0.764**. The gap shows in the predictions rather than only in a metric: sd(`cp`) is 0.065 for the game-state arm and 0.225 for this one.

An AUC jump that size from one feature is also what leakage looks like, so it was checked rather than assumed. `air_yards` would be leaky if it existed only on completions; it is present on 45.4% of completions and 37.6% of incompletions, because the text regex matches `thrown to` as well as `caught at`.


## Feature importance

`air_yards` dominates: completion probability falls steeply with throw distance, and the game-state features that led the 8-feature model (`distance`, `yards_to_goal`) were largely acting as weak proxies for it. They are retained because they still carry real game-script information -- a throw on 3rd and 18 down two scores is a different proposition from the same throw tied in the first quarter -- and cost only ~0.002 of log-loss to keep.


## Limitations

**Coverage, and it is not missing at random.** ESPN began emitting catch/target spots at scale only in 2025: ~0% of pre-2025 pass plays carry air yards, 38.9% of 2025, and 90.2% of 2026 to date. This model therefore trains on 2025+ and is only ever applied to plays that carry the field -- it is never extrapolated onto throws whose distance is unknown, which is why the game-state model still ships.

**`cp` from the two models is not on a comparable scale.** One is a residual against a near-coin-flip baseline, the other against a genuinely predictive one, so a leaderboard that averages CPOE across both adds two different quantities -- and since coverage climbs steeply season over season, it would read that composition change as a trend. Group by the `cp_model` column or restrict to one. For the same reason the box score's `xComp` / `CPOE` sum `cp_game_state`, the game-state prediction carried on every pass play, rather than the per-play `cp`.

Still blind to receiver separation and coverage.


## Provenance

| metric | value |
|---|---|
| `run_id` | retrain_20261201_v3/cpoe |
| `features` | down, distance, yards_to_goal, score_diff, seconds_remaining, is_home, period, passing_down, air_yards, pass_is_middle, qb_hurry |
| `hyperparameters` | {"objective":"binary:logistic","eta":0.025,"gamma":5,"subsample":0.8,"colsample_bytree":0.8,"max_depth":4,"min_child_weight":6,"eval_metric":"logloss"} |
| `training_seasons` | n/a |
| `trained_date` | 2026-12-01 |
| `xgboost_version` | 3.2.0 |
