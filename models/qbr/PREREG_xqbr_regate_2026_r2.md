# xQBR re-gate on a fresh holdout (registration R2): pre-registration

**Status:** PRE-REGISTRATION. Committed 2026-12-02 before any label for the new holdout is
captured and before the candidate is scored on it. The results go in the gate record that the
code writes, `models/qbr/qbr_r2.gate.json`, and in the registry row. They are never edited into
this document.

## 0. Why

The EP/WP retrain of 2026-12-01 (sdv-py #1448 and #1449) changed every play's EPA. xQBR's
inputs are EPA aggregates (`qbr_epa sack_epa pass_epa rush_epa pen_epa`), so on 2026-12-02 the
no-spread arm was refit on the republished `adv_passing` rows. The training seasons, recipe,
features and labels were unchanged. That refit was gated, and shipped in sdv-py #1460, against
the R1 holdout: 2026 weeks 1–4, `PREREG_xqbr_retrain.md`. R1 §7 records that this holdout was
already spent choosing between arms, so it cannot give a clean gate. This registration gates the
same candidate on games that no one has scored.

## 1. What is gated (fixed)

- **Candidate:** the existing file `qbr_model.ubj`, sha256
  `1b91924bb5457a0d49aaca1ca84c4085c8d078e2b6a44043e1d3cbfee0ae76ad`. That is the no-spread arm
  fit on 2004–2025 with the R1 recipe (`QBR_PARAMS`, 45 rounds, default seed). It is not refit.
  There is one arm, so there is no choice step. The spread arm cannot ship, because sdv-py's
  `qbr_vars` has no `spread`.
- **Incumbent:** the model the candidate replaced, sha256
  `0e8726fe6addfb140d6e5e18d36d10d9ec1ffb52568c6f7042cb4943f399e96b`. This is the R1-gated model,
  which sdv-py bundled before #1460.
- **Features:** the served rows, as in R1 §1. They are the published 2026 `adv_passing`
  (republished 2026-12-02 with the retrained EP/WP), joined to ESPN athlete ids exactly as R1
  does it.
- **Labels:** ESPN game-level raw QBR (`QBR`) for 2026 regular-season weeks 5–14. They are
  captured after this commit by `capture-qbr-labels` and appended to
  `models/qbr/espn_qbr_labels.parquet`. Every existing row, including the R1 holdout rows for
  2026 weeks 1–4, is kept byte for byte; a test checks this.

## 2. Holdout H2 (frozen)

- ESPN-labelled QB-games in season 2026, season type 2, weeks 5–14, using ESPN's week from the
  label file.
- Neither the candidate nor the incumbent was trained on any 2026 game. No one has scored
  either model, or any probe, against ESPN QBR on these weeks: their labels were never captured
  before this registration.
- **Disclosed limitation:** the EPA inputs on H2 come from EP/WP boosters whose training corpus
  covers 2004–2026, so it includes these games. That applies equally to both models, because the
  comparison is paired on identical rows. It may still make both absolute RMSEs slightly
  optimistic.

## 3. Gate (identical to R1 §4)

- Metric: squared error against ESPN raw QBR per QB-game, paired on identical rows of H2.
- Statistic: Δ = mean(SE_candidate − SE_incumbent).
- Interval: 95% percentile bootstrap, B = 2000, seed 0, clustered by game_id.
- **Pass** needs Δ's 95% upper bound to be below 0, AND |H2| ≥ 500 matched QB-games, AND the
  label→feature match rate on H2 ≥ 0.95.
- Reported but not gating: RMSE, MAE, r and bias against raw QBR, and r against Total QBR, for
  both models.

## 4. Decision rule (fixed)

- **Pass:** the R2 record becomes the candidate's gate record. It ships in sdv-py beside
  `qbr_model.ubj`, replacing the R1-holdout record from #1460. Then cfbfastR-cfb-raw and
  cfbfastR-cfb-data are repinned and the CFB raw and data reprocess runs.
- **Fail:** sdv-py #1460 is reverted, the incumbent stays, and the repins are closed.
- This is one look at H2. There is no re-run with different settings. If a bug is found after
  scoring, fixing it and re-running is allowed, but the re-run must be recorded in the gate
  record and the registry, as R1 §3 also requires.

## 5. After this registration

H2 is used once, for this gate. The next xQBR retrain needs a new registration: train through
2026 and hold out 2027 weeks 1–4, as R1 §7 proposes.

## 6. Addendum, 2026-12-02, after the labels were captured; not part of the registration

- **The capture command.** §1 says the H2 labels are captured by `capture-qbr-labels` and
  appended. That command replaces whole seasons (`update_labels`), so running it would have
  re-fetched the frozen R1 rows for 2026 weeks 1–4. The labels were captured with
  `append-qbr-labels --season 2026 --weeks 5 … 14` instead. It fetches only those weeks,
  refuses any week the file already holds, and checks that every existing row reads back
  unchanged. Commit `ad2c295a6` shows R1's 550 rows unchanged.
