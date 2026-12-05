# QBR

_Live model run: `retrain_20261202_qbr`._

## Overview

The QBR model (xQBR) estimates ESPN's raw QBR, a 0-100 quarterback rating, from the EPA components of a quarterback's game, so every quarterback-game gets a value with or without an ESPN feed. It is a per-(quarterback, game) regression onto ESPN's published raw QBR. Since the 2026-09-30 retrain it reads exactly the rows the box score serves, QB runs included, and it has no betting-line input.


## Model features

**9 features**, one row per (quarterback, game), read from the served box score. Each EPA component is the win-probability-weighted mean over the QB's scrimmage plays (passes, sacks and his own runs; `CFBPlayProcess.__process_qbr`); a QB with no plays of a kind is missing, not zero.

| Feature | Type | What it encodes |
|---|---|---|
| `qbr_epa` | numeric | All QB-attributable EPA (fumbles -3.5, floor -5) - the dominant driver. |
| `sack_epa` | numeric | EPA on non-fumble sacks. |
| `pass_epa` | numeric | EPA on pass plays. |
| `rush_epa` | numeric | EPA on the QB's own runs. |
| `pen_epa` | numeric | EPA on the QB's plays that drew a flag. |
| `era0..era3` | 0/1 | Rule era (cuts 2006 / 2013 / 2020). |



## Recipe & lineage

A 9-feature XGBoost regression, **45 trees**, squared error. Training rows are the published `adv_passing` box score (sdv-py `advBoxScore.pass`, the rows Game on Paper scores) for 2004-2025, joined on (game_id, athlete_id) to ESPN game QBR committed at `models/qbr/espn_qbr_labels.parquet`. Pre-registered in `models/qbr/PREREG_xqbr_retrain.md`; gate record `models/qbr/qbr.gate.json`.


## The model

**Algorithm.** XGBoost regression (squared-error objective), **45 boosting rounds**, the shipped hyperparameters unchanged (no tuning on the holdout).

**Evaluation.** A frozen out-of-sample holdout (2026 weeks 1-4) decides whether a retrain ships: it must beat the model it replaces, paired, with the 95% game-clustered bootstrap upper bound below zero. `train-qbr` writes no model otherwise, and the publisher refuses a model without a passing record for its exact bytes. Leave-one-season-out (LOSO) predictions over 2004-2025 feed the scatter figure (predicted vs ESPN raw QBR, y=x reference).


## Metrics

Scores for run `retrain_20261202_qbr`.

| metric | value |
|---|---|
| `n` | 32352 |
| `rmse` | 13.0812 |
| `mae` | 9.7625 |
| `r2` | 0.7781 |
| `corr` | 0.8822 |


## Calibration Results

![](figures/qbr_calibration.png)


## Discussion

On the frozen holdout (2026 weeks 1-4, 541 quarterback-games in 318 games, never trained on) RMSE against ESPN raw QBR fell from 14.19 (previous model) to 11.74, and the correlation rose from 0.864 to 0.914. The paired squared-error change was -63.5, 95% game-clustered bootstrap CI [-84.2, -43.6]. Against Total QBR (opponent-adjusted) the correlation rose from 0.660 to 0.759. A spread-using arm scored 11.49; dropping the spread cost less than the pre-registered 0.30, so the model shipped without it. The leave-one-season-out metrics below cover the training seasons.


## Feature importance

`qbr_epa` dominates by gain, with `pass_epa` and `rush_epa` next. `rush_epa` had zero splits in the previous model, whose training rows never saw a QB run.


## Limitations

QBR is a **bounded 0-100** target and ESPN's formula uses charting inputs we do not have, so this reconstructs the EPA-explainable part of QBR, not ESPN's number. The gate tests the modern era only (the holdout is 2026); earlier seasons have only leave-one-season-out evidence, and fewer of their ESPN labels join (see `train_match_rate_by_season` in the gate record). A passer whose name the box score spells two ways in one game gets two partial rows and is left out of training.


## Provenance

| metric | value |
|---|---|
| `run_id` | retrain_20261202_qbr |
| `features` | qbr_epa, sack_epa, pass_epa, rush_epa, pen_epa, era0, era1, era2, era3 |
| `hyperparameters` | {"booster":"gbtree","objective":"reg:squarederror","eta":0.1,"subsample":0.8,"colsample_bytree":0.8,"max_depth":4,"min_child_weight":1} |
| `training_seasons` | 2004, 2025 |
| `trained_date` | 2026-12-02 |
| `xgboost_version` | 3.2.0 |
