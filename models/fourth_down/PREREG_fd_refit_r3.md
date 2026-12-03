# CFB fourth-down yards model refit (registration R3): pre-registration

**Status:** PRE-REGISTRATION. Committed 2026-12-03 before the refit is fit or scored. Results go in
`models/fourth_down/fd_refit_r3.gate.json`, which the code writes. They are never edited into this file.

## 0. Why, and the owner's decision

The 2026-11-26 rebuild gate (`fd_rebuild.gate.json`) kept the shipped booster: the 2004-2025 one-hot refit
(R1) tied it on Brier and failed that gate's superiority rule. Since then:
- the CFB corpus has been rebuilt from finals reprocessed by the current sdv-py;
- EP, WP, FG, xPass, two-point, CP and xQBR have been retrained and shipped;
- the shipped fd booster's card still has no training seasons or row count, because the run that produced
  it was never logged.

Owner decision (2026-12-02):
- retrain fd on the same season set as before (R1's 2004-2025) and score it on the same frozen 2026
  holdout. This is an explicit, owner-approved second look at that holdout. Its earlier use is disclosed
  here.
- gate the refit on **non-inferiority** to the shipped booster, not superiority. The purpose is a refresh
  with logged provenance on the rebuilt corpus, not an improvement claim.

## 1. Data (fixed)

- **Train:** cfb-data `python/pbp_full.parquet`, the stage-10 corpus rebuilt on 2026-12-02 from rev-19
  finals, sha256 `2792b17e8a15c1d7d5dd02721e66a1a9bad2c7e19bcca0e0c9f436bcb6de2410`. Only seasons
  2004-2025 are used: the 2026 rows are dropped before fitting and before the leak check. Rows are the
  `fd_features` rows, exactly as in the 2026-11-25 registration §1.
- **Holdout H:** the frozen manifest `fd_rebuild_holdout.json`, sha256
  `0f406c3a1797dff9d70ae5ca80b24987019dd76550480fc7cfdfcda4c5aa91fc`. That is 824 2026 regular-season
  games, read from cfb-raw's final.json files. Rows are `fd_features` rows with the first-down-by-penalty
  flag dropped. The fourth-down features (down, distance, yards to goal, spread, era) do not depend on any
  EP/WP model, so the finals' stamp does not change them. The row count is recorded and compared with the
  25,326 of the first look.
- **Event:** `yards >= distance`; `p_fd` is the probability mass on gains `>= distance`; clustered by game.

## 2. Arms (fixed; no tuning)

| arm | what |
|---|---|
| A | the shipped booster, sdv-py `cfb/models/fd_model.ubj`, sha256 `31db81a0…936504` |
| R3 | one-hot era, 2004-2025, `FD_PARAMS`, seed 0, 157 rounds, refit on the corpus above (R1's recipe) |

## 3. Gate (the decision rule, fixed now)

- Game-clustered percentile bootstrap, 2,000 draws, seed 0. One candidate against one baseline, so the
  one-sided limit is the 97.5th percentile.
- **R3 passes** when both hold:
  1. the upper limit of mean(Brier_R3 − Brier_A) is below **0.0005**, a non-inferiority margin;
  2. the upper limit of (cal_err_R3 − cal_err_A) is below **0.005**, the same margin as before.
- **Floors:** below 15,000 holdout rows or 500 games, nothing passes.
- **Reported, not gating:** multiclass log loss, mean p_fd, and the Brier difference's lower limit.
- **One look:** the run happens once and refuses a second run or any input other than the pinned three.

## 4. Shipping (if R3 passes)

- **sdv-py:**
  - replace `cfb/models/fd_model.ubj`;
  - update its card (training seasons 2004-2025 and the row count), its importance file, the
    model-lineage row and the ledger row;
  - keep the fourth-down oracle floors.
- **cfb-data:** the registry row. The `cfb_model_artifacts` release is synced and verified.
- Then the CFB raw and data reprocess, which recomputes every final's fourth-down columns.
- **If R3 fails,** A stays, and the card's missing provenance is documented as unknown.
