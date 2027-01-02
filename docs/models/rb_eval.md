# RB Evaluation (xREPA)

_Live model run: `rb_eval_xrepa_refit_20261204`._

## Overview

The RB-evaluation (xREPA) model maps a rusher's efficiency in an earlier season to an **expected** rushing EPA per play. It says what rushers with that record averaged, and it is a weak forecast for one player: on held-out seasons it explains about 14% of the differences between single rushers. It is an **analytic artifact** used for player evaluation and is **not bundled into sdv-py** (it ships only here, with the model program).


## Model features

**2 features**; one row per qualifying rusher-season. The target is the rusher's `unadjusted_epa`.

| Feature | Type | What it encodes |
|---|---|---|
| `epa_per_play` | smooth `s(0)` | The mean EPA per rush in the rusher's last earlier season — the primary efficiency signal. |
| `success` | smooth `s(1)` | The success rate in that season (a rush gains 50% / 70% / 100% of the distance on 1st / 2nd / later downs) — the consistency signal. |



## Recipe & lineage

A `pygam` **LinearGAM(s(0) + s(1))** — two smooth splines — mapping `epa_per_play` and `success` (rate) to `unadjusted_epa`. Fit on **920 rusher-seasons across 2015-2025**. The smooth, monotone-ish response surface is deliberately simple and interpretable rather than a high-variance tree ensemble.


## The model

**Algorithm.** A `pygam` **`LinearGAM(s(0) + s(1))`** — two penalized smoothing splines — deliberately simple and interpretable rather than a high-variance tree ensemble. Fit on **920 rusher-seasons across 2015-2025**.

**Evaluation.** Leave-one-season-out: bin the predicted EPA, compare to mean realized unadjusted EPA per bin, and report a weighted R² and weighted calibration error (the `rb_eval.validate` recipe, a port of the R `show_calibration_chart`). `player_r2` and `player_rmse` score the same predictions one rusher-season at a time. Metrics + the calibration figure are emitted only when `xrepa_loso.parquet` is present (regenerate with `python -m cfb_model_build.rb_eval train`).


## Metrics

Scores for run `rb_eval_xrepa_refit_20261204`.

| metric | value |
|---|---|
| `weighted_r2` | 0.9339 |
| `weighted_cal_error` | 0.013 |
| `player_r2` | 0.1387 |
| `player_rmse` | 0.1269 |
| `n` | 920 |
| `n_players` | 917 |


## Calibration Results

![](figures/rb_eval_calibration.png)


## Discussion

Validation is leave-one-season-out: bin the predicted EPA, compare to mean realized unadjusted EPA per bin, and report a weighted R² and weighted calibration error (the `rb_eval.validate` recipe, a port of the R `show_calibration_chart`). The calibration figure plots binned predicted EPA/play against realized EPA.

`weighted_r2` is **not** the accuracy for one player. It compares the averages of groups of rushers, where the differences between players cancel out, and three rows named `Team` (kneel-downs and other plays credited to no player) lift it: without them it is 0.87. For single rusher-seasons `player_r2` is **0.14**, and the typical miss (`player_rmse`) is 0.127 EPA per play, against 0.137 when every rusher is given the average. Metrics are emitted only when the `xrepa_loso.parquet` is present (regenerate with `python -m cfb_model_build.rb_eval train`).


## Feature importance

Both splines contribute monotone-increasing surfaces: higher `epa_per_play` and higher `success` both raise expected EPA, with `epa_per_play` carrying the steeper response. There is no tree-gain importance for a GAM; the spline partial-dependence shapes are the interpretable analogue.


## Limitations

With only 920 rusher-seasons the sample is small, so season-to-season bins can be thin at the EPA extremes. Do not read a prediction as a forecast for one back: about 86% of the differences between rushers stay unexplained. The training rows are keyed by player name, so they include three `Team` rows, and a rusher's earlier season is the last one with more than 100 rushes, not always the year before. The two-feature GAM intentionally ignores offensive-line, scheme, and opponent adjustments — it estimates the *unadjusted* expected EPA, leaving those adjustments to downstream layers. Because it is an analytic artifact (pickled GAM, not an XGBoost booster), it is excluded from the sdv-py model bundle.


## Provenance

| metric | value |
|---|---|
| `run_id` | rb_eval_xrepa_refit_20261204 |
| `features` | epa_per_play, success |
| `hyperparameters` | {} |
| `training_seasons` | n/a |
| `trained_date` | 2026-12-04 |
| `xgboost_version` | n/a |
