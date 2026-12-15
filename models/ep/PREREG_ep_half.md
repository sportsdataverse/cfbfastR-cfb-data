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

## Outcome (2026-12-15, appended after the run; nothing above was edited)

**FAIL: not promoted.** `ep_half_gate check --record models/ep/ep_half.gate.json` re-derives:

| gate | result | numbers (cand - inc; 95% game-clustered interval) |
|---|---|---|
| G1a end-of-half CE | pass | 0.298 -> 0.155, diff -0.143 [-0.197, -0.093] |
| G1b end-of-half log loss | pass | 0.9949 -> 0.9083, diff -0.0866 [-0.0931, -0.0798] |
| G2a rest log loss | pass | 1.2568 -> 1.2421, diff -0.0147 [-0.0165, -0.0127] |
| **G2b rest rounded-EP calibration** | **FAIL** | 0.158 -> 0.172, diff +0.0146 [+0.0056, +0.0243]; upper > 0.01 |
| G3 whole-holdout log loss | pass | 1.2241 -> 1.2005, diff -0.0237 [-0.0257, -0.0214] |
| **G4a LOSO ep_cal_mae** | **FAIL** | 0.0279 > 0.014. The 8-feature recipe measures 0.01403, also just above the bound, so the absolute bound fails both arms; the candidate is twice the incumbent |
| G4b LOSO mlogloss | pass | 1.2274 -> 1.2068; lower in all 23 seasons |

The half feature fixes the end-of-half bias it targeted: on the holdout the last 15 s of Q2 read 1.21 against
1.30 realized (8-feature arm 1.04), and the last 15 s of Q4 0.63 against 0.58 (8-feature arm 0.84). LOSO
end-of-half CE drops from 0.254 to 0.028 (report-only). But it costs calibration across the rest of the game,
in LOSO as well as on the holdout (LOSO rest-of-game `ep_cal_mae` 0.0144 -> 0.0209, report-only; these LOSO
region numbers came from the first `loso_regions` guard, which checked only the row count, before the label
and season alignment guard was added). That cost is what G2b and G4a were written to catch, so the shipped
8-feature booster stays. A second design (for example a
half feature with a calibration fix) needs its own pre-registration, and the 2024-2026 holdout is now spent for
it. G4a should then be stated relative to the incumbent's LOSO value, which itself sits at 0.01403.

Disclosures: the C2 evidence that motivated the feature used 2023-2025 snaps, which overlap this holdout, so
G1 is a confirmation of a pattern first seen partly on the same seasons (both arms were still fit out of
sample). The candidate (`train-ep --features half` on the full corpus, CUDA, sha256 in the record) was kept
only in a scratch directory; a CUDA refit is not bit-identical, so `check --model` needs that file or a new
pin. Code: the holdout ran from `b3e7ef816` (clean); the LOSO and candidate steps ran from that commit plus
`loso_regions`, committed unchanged in the next commit. Later runs record `code_sha`/`code_dirty`.
