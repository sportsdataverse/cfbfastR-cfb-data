# PREREG: EP half feature (ACC-2026-0311)

Written 2026-12-15, before any fit of either arm. Committed on `feat/cfb-ep-half-feature` ahead of the
gate run, so the commit time pins it. Code: `python/cfb_model_build/model_training/ep_half_gate.py`.

## Problem

The shipped EP booster (`ep_model.ubj`, sha256 `88fb8ceebca9…`, fit 2026-12-01 on CUDA over the 2004-2026
corpus) has 8 features. `TimeSecsRem` is the seconds left in the half, so the last two minutes of Q2 and of
Q4 are the same state to it. On 2023-25 snaps (downs 1-3, 15-40 yards out) it under-predicts realized
next-score points by 0.6-1.0 in the last two minutes of Q2 and over-predicts by 0.3-0.9 in the last two
minutes of Q4 (ClaudeCowork `notes/2026-12-01-cfb-retrain-gate-investigation.md`, section C2, script
`data/2026-12-01-cfb-retrain-gates/10_ep_clock_realized.py`). The two errors have opposite signs at the same
`TimeSecsRem`, so no function of the 8 features can remove both.

## Design (fixed here; no other arm is tried)

- Candidate feature: `is_second_half` = 1 when `period >= 3`, else 0, appended after the 8 shipped
  features (`constants.EP_HALF_FEATURES`). Only pre-snap state: the play's own period. No outcome, drive or
  later-play column enters.
- Why a half indicator and not an explicit end-of-half flag: the trees already split on `TimeSecsRem`,
  so a 0/1 half lets them learn the half x clock x score interaction where the data supports it. An
  explicit `TimeSecsRem <= 120` flag is a split the trees can already make. Raw `period` would add the
  Q1-vs-Q2 split, which `TimeSecsRem` already carries (Q1 and Q3 snaps sit at 900 s and above, Q2 and Q4 at 900 s and below).
- Overtime: the corpus has no period above 4. At inference `is_second_half` is 1 for overtime, the
  same value as Q4, the nearest trained state.
- Recipe: unchanged (`C.EP_PARAMS`, 525 rounds, `ScoreDiff_W` weights, xgboost default seed 0).
  Both arms run on the same device (CUDA on the RTX 3090) with `nthread` 1.

## Data

- Corpus: `python/pbp_full.parquet`, the stage-10 corpus the shipped booster was fit on: 2,336,419 rows,
  14,785 games, 2004-2026, sha256 `2792b17e8a15c1d7d5dd02721e66a1a9bad2c7e19bcca0e0c9f436bcb6de2410`.
- Holdout: train 2004-2023, score 2024-2026 (all corpus games of those seasons). Both arms are refit on the
  training seasons; the shipped booster saw 2024-2026, so its scores there are in-sample and appear only as
  a reference column in the tables.

## Gates (all must pass; none may be lowered after the run)

Game-clustered percentile bootstrap, B = 2000, seed 311; "upper" = the 97.5th percentile of the
replicate differences cand - inc.

| id | region | metric | pass if |
|---|---|---|---|
| G1a | end of half: Q2 or Q4, `TimeSecsRem` <= 120 | calibration error CE = n-weighted mean over the 16 period x 15-second cells of \|mean EP - mean realized points\| | upper < 0 |
| G1b | end of half | multiclass log loss | upper < 0 |
| G2a | every other holdout snap | multiclass log loss | upper < 0.0005 |
| G2b | every other holdout snap | rounded-EP calibration (`validate.loso_cv` `ep_cal_mae` bins) | upper < 0.01 points |
| G3 | whole holdout | multiclass log loss | upper < 0.0005 |
| G4a | LOSO over 2004-2026 (registry EP gate) | pooled `ep_cal_mae` of cand | <= 0.014 |
| G4b | LOSO over 2004-2026 | pooled mlogloss | cand <= inc |

`ep_half_gate.decide` re-derives each gate from the record's numbers; `check --model` also requires the
booster bytes to match the pinned candidate sha256.

## Deliverables

- Gate record `models/ep/ep_half.gate.json`: holdout intervals, the end-of-half calibration tables (all
  snaps and the C2 slice), LOSO pooled and per-season numbers for both arms, environment (device, xgboost
  version, seed), corpus and booster sha256.
- Candidate: `train-ep --features half` on the full corpus (CUDA), pinned by sha256 in the record. It is
  not published: a release asset, a card upload or an sdv-py bundle swap needs the owner's go.
- If any gate fails, the record says so and nothing is promoted; the gates are not re-tuned.
