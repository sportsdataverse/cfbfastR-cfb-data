# CFB fourth-down yards model: the 2027 holdout (pre-registration)

**Status:** PRE-REGISTRATION. Committed 2026-12-13, before any 2027 game is played. Its sha256 is pinned in
`rebuild_gate.py` (`HOLDOUT_2027_PREREG_SHA256`), so this file cannot change without a code change that
says so. Results go in the gate records the code writes, and never into this file.

**Owner:** the CFB fourth-down model program (cfbfastR-cfb-data `python/cfb_model_build/model_training/fourth_down`).
It was registered by the owner's decision of 2026-12-13 ("Pre-register 2027 now"), made alongside the
fourth-down publish gate (#212) and its R1 drift guard.

## 0. Why

The 2026 regular season (`fd_rebuild_holdout.json`, 824 games) has been looked at by R1 (2026-11-26), by
R3 (2026-12-03), and by every publish-gate run since #212. The live booster was chosen on it. It still
gates publishes, and each record discloses that. It cannot become clean again, and no fit may train on
2026 while it is the holdout. This registration names the next holdout before any of its games exist.

## 1. Holdout H27 (fixed)

- **Games:** every 2027 regular-season game (`season` 2027, `season_type` 2 in cfb-raw's
  `cfb_schedule_master.parquet`) that has a final.json in cfb-raw's finals directory at the freeze.
- **Freeze:** `python -m cfb_model_build.model_training.fourth_down.rebuild_gate freeze --season 2027
  --final-dir <cfb-raw>/cfb/json/final`. It runs once, at least 7 days after the last scheduled 2027
  regular-season game, so the finals have landed: the code refuses an earlier freeze, a freeze below the 500-game floor, and an edited copy of this
  file. It writes `fd_holdout_2027.json` and refuses to overwrite it. Until then nothing scores on 2027:
  no fit may train on it (section 3).
- **Rows:** `fd_features` rows with the first-down-by-penalty flag dropped. These are the same rows as the
  2026 holdout.
- **Event:** a first down is `yards >= distance`. `p_fd` is the probability mass on gains `>= distance`.
  Clustering is by game.

## 2. Metrics, floors, bootstrap (unchanged)

These are the same as the 2026 publish gate (R3's rule):
- non-inferiority on Brier: the upper 97.5th percentile of mean(Brier_candidate - Brier_baseline) is below
  0.0005;
- non-inferiority on calibration error (0.05 bins): the upper 97.5th percentile of
  (cal_err_candidate - cal_err_baseline) is below 0.005;
- a game-clustered percentile bootstrap with B = 2,000 at seed 0;
- floors of at least 15,000 plays and 500 games.

The baselines are the live booster and the pinned R1 baseline (sha256
`31db81a09e6b03e4986df9cd5a401efee8fbc963588d1bf205ef1dc31b936504`). A candidate must be non-inferior to
both.

## 3. Training-data rule (enforced now)

While 2027 is a registered holdout, the gate refuses any fit whose card's training seasons include 2027.
With 2026 as the active holdout, it refuses any training range that ends in 2026 or later, which covers
both seasons. This holds from the day this file is committed, not only from the day H27 becomes the
active holdout.

## 4. Switching to H27

Moving the publish gate to H27 takes a code change. That change sets the active holdout to 2027 and pins
`fd_holdout_2027.json`'s sha256, and it records how many looks H27 has had. Until then, the 2026 holdout
gates publishes and H27 stays unscored.
