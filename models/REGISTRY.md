# CFB model registry

The authoritative list of every model and published artifact this repo trains.
Machine-checked by `tests/test_model_registry.py`, but know exactly what that
buys. It asserts that a numbered model stage is mentioned somewhere in this file,
and that a row citing an in-repo package has a stage exposing it. Two gaps it
does NOT catch:

- It matches on **package** names (`model_training`, `cpoe`), not per-model rows.
  Deleting the `ep` row alone still passes, because sibling rows mention
  `model_training` too.
- A row citing **no in-repo package** -- an sdv-py entry point, say -- is skipped
  entirely (`continue` at the `if not cited` branch), so it can lack a stage
  without failing.

Treat the test as a floor against wholly-undocumented stages, not as proof that
every row is complete or current.

Moved out of `CLAUDE.md` (2026-08-28): a table that a test parses is repository
data, not agent instructions, and it does not belong in an instructions file that
is read for guidance. It lives at the repo root under `models/` rather than
`docs/models/`, because `cfb_model_reports` regenerates that directory and
overwrites `README.md` on every run -- a hand-maintained file there would be
silently clobbered.

Rows are **mandatory for new published models/artifacts**. "frozen" is a valid
cadence, but it must be explicit.

Rows are **mandatory for new published models/artifacts**; "frozen" is a valid cadence but
must be explicit. Keeper `.ubj` files ship in sdv-py's bundled `cfb/models/`;
`.github/workflows/cfb_model_pipeline.yml` (annual cron Feb 5 + dispatch) retrains
EP/WP-spread/QBR/FD/CPOE on the full `cfbfastR-cfb-raw` finals corpus (2004–present,
~18.6k games), publishes what it trained to `cfb_model_artifacts` +
`espn_cfb_model_pbp`, and regenerates `docs/models/` via `cfb_model_reports`. The 2026-06
era refresh (`docs/models/era_model_refresh.md`) promoted `qbr_era` / `fg_era` /
`wp_spread_backfilled` into the bundle.

**Card contract rebuild, 2026-09-09 (`model_version` 2026.08.27 -> 2026.09.09).** Every
model in the bundle now publishes a card. `cfb_cp_model` and `fd_model` had none at all;
the other seven were written 2026-08-02, before `_era_contract()` landed on 2026-09-07
(#71), so all seven published `era_contract: null`. Cards were regenerated from the
shipped boosters' own `feature_names` via `rebuild-cards` -- **no model was retrained**
and every `.ubj` checksum was verified byte-identical before upload. Five models carry a
contract (`fg`, `qbr`, `fd` one-hot; `two_pt`, `xpass` ordinal; cuts `[2006, 2013, 2020]`; `two_pt` dropped `era` 2026-12-12, sdv-py #457);
`ep`, `wp_naive`, `wp_spread` and `cfb_cp_model` correctly carry none, having no era
feature. Consumers can now read the era rule from the published card instead of keeping
private copies -- the duplication that caused #70.

| model | artifact(s) | release tag | training data (seasons/source) | fitting script | gates at publish | last retrain | cadence |
|---|---|---|---|---|---|---|---|
| ep (next-score EP, 7-class) | `ep_model.ubj` | `cfb_model_artifacts` + sdv-py bundle | 2004–2026 stage-10 corpus (`pbp_full.parquet`, 2,336,419 plays) | `model_training/train_ep.py` (`train-ep`) | LOSO EP cal-MAE 0.014 pts; era dummies rejected (cal regression). **Half feature (ACC-2026-0311, 2026-12-15) rejected:** `is_second_half` (`period >= 3`, `train-ep --features half`) was gated under `models/ep/PREREG_ep_half.md` (record `models/ep/ep_half.gate.json`, `python -m cfb_model_build.model_training.ep_half_gate check`). Holdout 2024-2026 (both arms refit on 2004-2023, CUDA, xgboost 3.2.0, seed 0; 2,577 games, game-clustered bootstrap B=2000): end-of-half calibration error 0.298 -> 0.155 (diff upper -0.093) and log loss -0.0237 overall, but rest-of-game rounded-EP calibration 0.158 -> 0.172 (diff upper +0.024 > 0.01, G2b FAIL). LOSO 2004-2026: mlogloss 1.2274 -> 1.2068 (better in all 23 seasons) but `ep_cal_mae` 0.01403 -> 0.0279 > 0.014 (G4a FAIL; the 8-feature recipe is itself just above 0.014). Not promoted; `train-ep` keeps the shipped 8 features | 2026-12-01 (sdv-py #1448; CUDA, 2004-2026 corpus sha256 `2792b17e…`) | annual + dispatch |
| wp_spread | `wp_spread.ubj` (= promoted `wp_spread_backfilled`) | `cfb_model_artifacts` + sdv-py bundle | 2004–2025 corpus + `cfb_line_odds` consensus-spread backfill (2,167 games) | `model_training/train_wp.py` (`train-wp --variant spread`); `spread_backfill.py` | LOSO AUC 0.916; backfill logloss 0.3616→0.3486 | 2026-06 (era refresh) | annual + dispatch |
| wp_naive | `wp_naive.ubj` | `cfb_model_artifacts` + sdv-py bundle (not in the cron's train steps) | 2004–2025 corpus, spread-free | `train-wp --variant naive` | corr-vs-spread 0.94 | 2026-06-22 | on-demand: `cfb_model_pipeline.yml` with `train_extras=true` |
| cp / CPOE (game state) | `cfb_cp_model.ubj` | `cfb_model_artifacts` + sdv-py bundle | 2004+ pass plays with a known outcome, completions and incompletions alike (`completion` is the target, not a filter; window lowered from 2014, 2026-06) | `python -m cfb_model_build.cpoe --loso --variant game_state` | LOSO CV at train; measured on 2025-26 rows GroupKFold-by-game logloss 0.6687 / Brier 0.2380 | 2026-06-17 | annual + dispatch |
| cp / CPOE (air yards) | `cfb_cp_model_air_yards.ubj` | `cfb_model_artifacts` + sdv-py bundle | 2025+ pass plays carrying ESPN air yards, both outcomes (27,673 in the 2026-09-07 fit over the `cfbfastR-cfb-raw` finals corpus, seasons 2025-2026; ESPN emits catch/target spots from 2025 only) | `python -m cfb_model_build.cpoe --loso --variant air_yards` | GroupKFold-by-game logloss 0.5395 / Brier 0.1806, vs the game-state model's 0.6687 / 0.2380 on the same 65,284-play corpus. (AIR_YARDS.md also quotes 0.5398 over 27,804 plays -- that is a SEPARATE confirmation run against the published `sportsdataverse-data` release parquet rather than the finals corpus, hence the slightly different population; the numbers here are the ones the fitting script produced.) | 2026-09-07 | annual + dispatch |
| qbr | `qbr_model.ubj` (9 features: `qbr_epa sack_epa pass_epa rush_epa pen_epa era0..era3`, NO spread) + `qbr_model.gate.json` + card | `cfb_model_artifacts` + sdv-py bundle | the SERVED box score (`cfb/adv_passing` = sdv-py `advBoxScore.pass`, inputs sha256-pinned in `models/qbr/qbr.gate.json`) 2004–2025, 32,352 QB-games at the 2026-12-02 refit (32,323 at the 2026-09-30 fit), joined on (game_id, athlete_id) to the committed ESPN raw-QBR labels `models/qbr/espn_qbr_labels.parquet` (captured 2026-09-30, provenance `models/qbr/README.md`). Join losses, recorded in the gate record: 4,433 of 61,655 box rows have no pbp passer id, 379 are dropped as one athlete under two spellings (sdv-py #623), and training match by season runs 0.67 (2004) to 0.99. Frozen holdout 2026 wk 1–4, 541 of 550 labels matched; partition `models/qbr/qbr_partition.parquet` | `model_training/train_qbr.py` (`train-qbr`; labels: `capture-qbr-labels`) | pre-registered (`models/qbr/PREREG_xqbr_retrain.md`). The model must beat the incumbent against ESPN raw QBR on the holdout, paired: 95% game-clustered bootstrap (B=2000) upper bound of ΔMSE < 0, n ≥ 500, match ≥ 0.95. `check_gate` re-derives that from the record and pins the incumbent's sha256, and `cfb_model_publish` refuses any QBR model without it; sdv-py's test pins the bundle the same way. 2026-09-30: ΔMSE −63.5 [−84.2, −43.6] over 318 games; RMSE 14.19 → 11.74, r 0.864 → 0.914, r vs Total QBR 0.660 → 0.759. The spread arm scored 11.49, so dropping spread cost 0.25 RMSE (tolerance 0.30) and no_spread shipped. Re-run after review to add join diagnostics: candidate sha256 `0e8726fe…`, metrics and input checksums identical. LOSO RMSE (training seasons, only evidence before 2021): 2004–06 12.34, 2007–13 13.78, 2014–20 12.03, 2021–25 12.55. **2026-12-02 refit (R2, `models/qbr/PREREG_xqbr_regate_2026_r2.md`):** the EP/WP retrain moved every EPA input, so the no_spread arm was refit with the same recipe on the republished `adv_passing` rows (sdv-py #1460). Its first gate was on the spent R1 holdout (ΔMSE −5.05 [−8.14, −1.94]). R2 re-gated the same bytes once, without refitting, on a fresh holdout, 2026 weeks 5–14 (labels appended 2026-12-02; ESPN had none for week 14 yet). 1,110 of 1,115 labels matched over 558 games. ΔMSE −3.94 [−6.19, −1.58]; RMSE 12.19 → 12.03, r 0.907 → 0.908. Record `models/qbr/qbr_r2.gate.json`; `check_gate` reads each record against the holdout of the registration it names | 2026-12-02 | frozen: `TRAIN_SEASONS` / `HOLDOUT` are constants and the 2026 holdout has been spent choosing arms, so a retrain needs a new PREREG (new train seasons + a new holdout). R2's holdout (2026 weeks 5–14) is now spent as well. The next retrain trains through 2026 and holds out 2027 weeks 1–4. The annual cron re-fit ties the incumbent and exits 3 |
| fg | `fg_model.ubj` (= promoted `fg_era`) | `cfb_model_artifacts` + sdv-py bundle (uploaded only when trained in a run) | 2004–2026 corpus placekicks (44,835 attempts) | `model_training/train_fg.py` (`train-fg`) | `refit_checks.fg_passed` (`model_training/refit_checks.py`, record `models/refit_checks/2026-12-12.json`): never rises with distance in any era; LOSO Brier no worse than the 2026-12-01 recipe on the same folds (0.17389 vs 0.17395, a non-inferiority check of a recipe picked on those folds); beats the base rate; calibration slope in [0.9, 1.1] and mean within 0.01 of observed; the full corpus (44,835 attempts, 23 seasons). The publisher refuses an FG without a passing `<stem>.refit_checks.json` for its bytes | 2026-12-12 (monotone in distance, `min_child_weight` 5; sdv-py #1632) | on-demand: `cfb_model_pipeline.yml` with `train_extras=true` |
| fourth_down | `fd_model.ubj` (76-class yards distribution; one-hot era, 9 features) | `cfb_model_artifacts` + sdv-py bundle | 3rd/4th-down rush/pass plays, 2004-2025, from the stage-10 corpus (R3: 436,625 rows, corpus sha256 `2792b17e…`) | `model_training/fourth_down/` (`train-fd --validate`); rebuild gate `fourth_down/rebuild_gate.py` | 2026 regular-season holdout (824 games, 25,326 plays; `models/fourth_down/fd_rebuild.gate.json`): the shipped one-hot model, an ordinal refit and two one-hot rebuilds tie on Brier (paired, game-clustered, every interval spans 0); no rebuild passed, the shipped model stays. The two LOSO era comparisons disagreed on noise (no SE; corpus change > era delta). **R3 (2026-12-02, `models/fourth_down/PREREG_fd_refit_r3.md`, owner-approved second look at the same holdout):** the one-hot 2004-2025 recipe was refit on the rebuilt corpus and gated on non-inferiority to the shipped booster (97.5% one-sided, game-clustered). Brier 0.20555 → 0.20549, diff −0.000056, upper 0.000025 < 0.0005. Calibration error 0.01375 → 0.01441, diff upper 0.0027 < 0.005. PASS; candidate sha256 `12b55633…`. Record: `models/fourth_down/fd_refit_r3.gate.json` | 2026-12-02 (R3; previous fit 2026-06-23) | dispatch only (`stages: fd`); every publish must pass `rebuild_gate.py gate` (#212): non-inferior, under R3's rule, to the live booster AND to the pinned R1 baseline (`fd_model.r1_baseline.ubj` on `cfb_model_artifacts`, sha256 `31db81a0…`, the booster R1 kept) on the 2026 holdout. The 2027 regular season is pre-registered as the next fd holdout (`models/fourth_down/PREREG_fd_holdout_2027.md`, 2026-12-13): no fit may train on 2026 or 2027. The annual cron does not refit fd |
| two_pt | `two_pt_model.ubj` | `cfb_model_artifacts` + sdv-py bundle (uploaded only when trained in a run) | every try sdv-py flags `two_point_attempt` (on an offensive or defensive touchdown row, or its own row; sdv-py #1634), labelled from the scoreboard (no era): 3,560 rows in the 2026-12-12 fit | `model_training/two_pt_gate.py` (trains via `train_two_pt.py`, writes `two_pt_model.gate.json`) | LOSO: Brier below the base rate and the replaced model as served (season-clustered bootstrap), slope 0.9-1.1, mean within 0.01 | 2026-12-12 | on-demand: `cfb_model_pipeline.yml` with `train_extras=true` |
| xpass | `xpass_model.ubj` | `cfb_model_artifacts` + sdv-py bundle (uploaded only when trained in a run) | corpus pre-snap dropbacks | `model_training/train_xpass.py` (`train-xpass`) | LOSO cal-err 0.0073 | 2026-06-22 | on-demand: `cfb_model_pipeline.yml` with `train_extras=true` |
| punt distribution | `punt_distribution.parquet` | `cfb_model_artifacts` + sdv-py bundle | 126k corpus punts | `python -m cfb_model_build.model_training.punt_distribution` | reproduces shipped artifact corr 0.9994 | 2026-06 | frozen (reproducible on demand, no cron) |
| wp_ot_reach (chance a regulation snap reaches overtime) | `wp_ot_reach.ubj` (8 features) + card (the overtime constants: spread slope, drive model, `live_bound`) | `cfb_model_artifacts` + sdv-py bundle | published `cfb/pbp/parquet/play_by_play_{season}.parquet`, 2004–2021 (2,443,381 plays; 410 rounds, stopped on 2019–2021) | sdv-py `tools/fit_cfb_wp_overtime.py` | holdout 2022–2025: regulation WP Brier 0.11281 → 0.11259 (delta CI [−0.00038, −0.00002], 480,428 plays), overtime 0.36414 → 0.21073 (1,391 plays) | booster 2026-12-01; card's overtime constants 2026-12-15 (`--overtime-only`, sdv-py #1675) | **after every refit of `wp_spread` or `wp_naive`**: the card pins the sha256 of the two boosters it corrects |
| field-position EP (expected points of a drive start by own yard line) | `cfb_field_position_ep.parquet` (99 rows, no card) | `cfb_model_artifacts` (since 2026-10-12) + sdv-py bundle; read by `cfb_data_build/team_summaries.py` | cfbfastR pbp 2018–2021, one row a drive | sdv-py `tools/models/cfb_advanced/fit_field_position.py` (count-weighted isotonic fit; reads a local checkout, so not runnable elsewhere as written) | none recorded | 2026-07-10 (sdv-py #205) | frozen |
| rb_eval (xREPA) | `xrepa_final.json`: the card holds the formula and its constants, there is no fitted file | `cfb_model_artifacts` (`xrepa_final.card.json`; `xrepa_final.pkl` there is the spline model of 2026-12-04 and nothing reads it); its files are `rb_eval_*` on `espn_cfb_model_pbp` | corpus rushing plays, 2014-2025 | `python -m cfb_model_build.rb_eval` (`estimate`; `fit` recomputes the constants) | rush-play EPA level gate (`rb_eval.validate.assert_rush_play_levels`) and every family rebuilt from the plays (`assert_families_agree`), both before the `rb-eval` publish; no headline metric gate. **2026 is the one clean test**: before any change of the constants, or a `fit` that includes 2026, score the 2026 seasons once against `rb_eval_next_season_2025` (2014-2025 were all used to choose the model, January 2027) | constants 2027-01-02 | manual, with `--seasons 2014:2025` until 2026 is scored; the numbers in the page text (`narratives.py`) belong to that build |
| pregame_wp (Five Factors) | `pgwp_model.ubj` (not committed: the release is the copy; the CLI's `python/pregame_wp/models/` default is a local output dir) | `cfb_model_artifacts` (`pgwp_model.ubj` + `.card.json`, since 2026-12-05; a retrain needs the opt-in `run_t4` step and `CFBD_API_KEY`) | CFBD box scores 2012–2020 **(UNRESOLVED 2026-09-07: `docs/models/pregame_wp.md` says the fit is over 2005–2025 / 37,774 team-games. `cli.py`'s `--seasons` DEFAULT is `2012:2020`, which is what this row records, while the committed box cache spans 2005–2025. Both statements are true about different things and neither establishes what the shipped `pgwp_model.ubj` was actually trained on — do not 'align' them by picking one; check the artifact.)** | `python -m cfb_model_build.pregame_wp build-boxes` + `train` | LOSO WP cal-err 0.0115; PtsDiff r² 0.535 | 2026-06-22 | manual (opt-in T4) |
| model_pbp (scored PBP) | `model_pbp_{season}.parquet` (+ rds, csv.gz; training frame `cfb_pbp_train_{season}`) | `espn_cfb_model_pbp` | one season's cfb-raw finals, CPOE from the CP model the pinned sdv-py ships; the training frame is the season's slice of the stage-10 corpus | `python -m cfb_model_build.cfb_model_pbp.seasons` (per season, from `daily_cfb_processor.sh`; `--datasets pbp_train --corpus` after each corpus build) | TODO (no documented publish gate; folded into `model_pbp` by `R/espn_cfb_16_model_pbp.R`) | TODO (last pipeline run not recorded here) | annual + dispatch |
| cfb_ratings | `cfb_ratings_{season}.parquet` + oracle card | `cfb_ratings` | released `espn_cfb_pbp` (2004+) | sdv-py `cfb_ratings()` via `cfb_model_publish ratings` (`cfb_ratings_cron.yml`) | refuses 0-row seasons; ridge refit per run; card written per publish | refit every run | daily in-season (13:00 UTC Aug–Jan), off-season idempotent newest-season refresh |
| cfb_recruiting_proj | per-season parquet + oracle card | `cfb_recruiting_proj` | roster features (247 talent, blue-chip ratio, returning production, prior wins) | sdv-py `cfb_recruiting_projection()` via `cfb_model_publish recruiting` (`cfb_recruiting_proj_cron.yml`) | refuses 0-row seasons; card written per publish | as-of ridge refit per run | monthly (5th, Dec + Jan–Aug) |
| matchup scoring_opp (drive scoring-opportunity glm) | `cfb_matchup/artifacts/scoring_opp_coef.json` (+ `_meta.json`) | bundled in-repo; consumed by `cfb_matchup_features` / `cfb_matchup_line` (stages 41/42) | 262,065 first-play-of-drive rows starting beyond the 40, the source pipeline's 2014–2023 drive frame (sha256 in `_meta.json`; frame regenerated by `ops/oneoff/20260915_matchup_oracle_capture/dump_training_frames.R`) | `python -m cfb_model_build.cfb_matchup train-scoring-opp --out-dir <candidate>` (stage 35; `--promote` to write the bundle) | parity: refit on the shipped rows reproduces every coefficient ≤ 1e-6 rel (observed 5.7e-12; integration); applier ≤ 1e-9 vs R `predict.glm` on 36,151 drives of 2025; level: a candidate must beat the intercept-only log-loss by ≥ 0.015 on the committed sample (observed 0.027) — `tests/cfb_matchup/test_glm_parity.py` | 2026-09-15 (imported R fit) | frozen (retrain on demand via stage 35 + `--force`) |
| matchup rush_expect (P(rush) glm) | `cfb_matchup/artifacts/rush_expect_coef.json` (+ `_meta.json`; `score_diff` aliased) | bundled in-repo; consumed by stages 41/42 (`rroe = rush − P(rush)`) | TODO — seasons not recorded by the source (1,304,773 rush/pass plays; sha256 in `_meta.json`, frame via `dump_training_frames.R`) | `python -m cfb_model_build.cfb_matchup train-rush-expect --out-dir <candidate>` (stage 35; `--promote` to write the bundle) | parity: refit reproduces every non-aliased coefficient ≤ 1e-6 rel (observed 1.8e-11; integration); applier ≤ 1e-9 vs R on 283,172 plays of 2025 and on the committed 5,000-play sample (unit); level: candidate beats intercept-only log-loss by ≥ 0.03 on the sample (observed 0.045) | 2026-09-15 (imported R fit) | frozen (retrain on demand; era drift in rush rate is a known caveat, see meta) |
| matchup wepa_weights (120 situational EPA weights) | `cfb_matchup/artifacts/wepa_weights.json` (+ `_meta.json`) | bundled in-repo; consumed by stages 41/42 (`apply_wepa`) | random search over 500 candidate weight vectors scored in-sample by `lm(home MOV ~ home/away off/def WEPA)` adj-R² on the source's 2014–2023 games | `python -m cfb_model_build.cfb_matchup train-wepa-weights --seasons 2014-2024 --holdout 2025 --n 500 --seed 4 --out-dir <candidate>` (stage 35; the source's random search, scored by adj-R² of home MOV on the four as-of WEPA means, with every candidate also scored on the held-out seasons) | applier: WEPA ≤ 1e-9 vs R on 283,172 plays of 2025; scorer: adj-R² and sigma ≤ 1e-6 vs the source's `evaluate_weights` on 2025 for five of its candidates + the shipped weights (`tests/cfb_matchup/test_wepa_search.py`, integration); the shipped weights are the argmax of the source's 500-candidate table (in-sample adj-R² 0.2509 on 2014–2023); **held-out 2025 adj-R² 0.2036** (1,459 games) — the first out-of-sample number these weights have had. **2005–2013 (5,774 games, 2026-12-30):** no better than plain EPA: RMSE of the margin 18.22 vs 18.09, squared error +4.7 (season-clustered SE 2.7), better in 2 of 9 seasons | 2024-06-02 (source fit) | frozen — the 2026-09-15 search on the 2014–2024 release corpus (500 candidates, seed 4, 2025 held out) peaked at held-out adj-R² 0.156 / in-sample 0.142, while the shipped weights score 0.204 held-out and 0.202 in-sample on that same corpus (`score-wepa --seasons 2014-2024`), so nothing was promoted; rerun with `train-wepa-weights` when the corpus grows |
| pregame closed form (sdv-py `cfb_game_predict`; GOP projection) | `models/pregame_fit.json` -> sdv-py `CFB_CONSTANTS["modern"]` (`net_points_scale`, `hfa_points`, `slope_by_games`, and `margin_sd` = the json's `margin_sd_curve`, the residual sd of the served curve; `adj_net_sd` -> `_FITTED_ADJ_NET_SD`) and GOP `astro/src/resources/sdv.ts` (`gop_net_adj_epa`: the flat form fitted on the summaries' `net_adj_epa`, the rating GOP feeds it; since sdv-py #1296 / #1300 it equals `cfb_ratings`' `adj_net` wherever both are present, so the two arms now fit the same numbers) | none: the constants ship in code | as-of games (week W joined to `through_week` W-1), train 2014-2023 (5,674), near-holdout 2024-2025 (1,202; never in the fit, but the adjusted-EPA margin rule of sdv-py #1300 was chosen on walk-forward 2014-2025); `cfb_team_summaries_weekly` and `cfb_ratings_weekly` assets of 2026-11-26 10-11Z (republished on sdv-py `bcce2e681e`, #1300), `cfb_schedules` | `python -m cfb_model_build.cfb_higher_models fit-pregame --seasons 2014 ... 2025 --holdout 2024 2025` (stage 34), with a fresh `CFB_HM_CACHE` directory (or `.cache/higher_models/` deleted): the cache keys on the season range only, so after a republish it serves the old assets | sdv-py `tests/cfb/test_cfb_prediction_backtest.py` 2024 floors MAE <= 14.65, Brier <= 0.2298, acc >= 0.6089, spread agreement <= 6.41, calibration slope in [0.70, 1.03] (measured 12.74 / 0.1946 / 0.7092 / 4.86 / 0.870). GOP arm near-holdout, flat on the republished `net_adj_epa`: MAE 12.81 vs the previous `sdv.ts` constants' 13.08 (dMAE -0.27 [-0.40, -0.15]), Brier 0.1945 vs 0.1956 (dBrier -0.0011 [-0.0026, +0.0003]), calibration slope 0.933 vs 0.777. CIs: 2,000 game bootstraps, seed 0 (`python -m cfb_model_build.cfb_higher_models.gop_holdout_compare models/pregame_fit.json`). The margin rule itself was chosen on walk-forward 2014-2025, so 2024-25 is a near-holdout for the rating, not only for these constants. Brier is a tie; the gain is margin accuracy | 2026-11-26 | after any republish of `cfb_team_summaries_weekly` or `cfb_ratings_weekly` (fit ~5 s on a warm cache, ~1 min cold), and each new season with the holdout rolled forward |

**2026-11-26 — pregame closed form re-fit on the margin-rule republish (ACC-2026-0026).**
Recipe as in the row, fresh `CFB_HM_CACHE`, worktree venv on sportsdataverse `bcce2e681e` (sdv-py #1300: adjusted EPA
drops garbage time by score margin in both the fit and a team's own EPA). Inputs: the 2004-2026 republish of the
summaries family, `cfb_ratings`, `cfb_ratings_weekly` and `cfb_team_summaries_weekly` (data commit `da4c5ae93`).
Output: `models/pregame_fit.json`, which `sportsdataverse_sha` now stamps.

- sdv-py: reproduces the constants #1300 ships exactly. `net_points_scale` 40.3653, `hfa_points` 2.7625,
  `margin_sd` (curve) 17.0386, `slope_by_games` 31.88/37.89/45.18/49.61, `adj_net_sd` 0.2259 (was 23.6945 / 2.7936 /
  18.1043 / 9.12-55.15 / 0.2633 before #1296).
- GOP `sdv.ts`: 48.4590 / 2.7110 / 17.1697 -> 40.3653 / 2.7625 / 17.1504.
  - The GOP arm equals the sdv-py flat fit. After #1296 / #1300 the summaries' `net_adj_epa` and `cfb_ratings_weekly`'s
    `adj_net` agree to 2e-16 on every 2024 team-week where both are present.
  - Near-holdout 2024-25 (1,202 games): dMAE -0.27 [-0.40, -0.15] in favour of the refit, dBrier -0.0011
    [-0.0026, +0.0003], calibration slope 0.777 -> 0.933. The old scale ran about 20% too steep on the wider rating.
- The season `cfb_ratings` republish also caught up to reprocess runs #3/#4 (adj_st_epa, fei_*, off_pace). The old
  assets dated from 2026-09-29. Owner decision: republish them anyway.

**2026-11-27 — hierarchical team strength: lineage and status (stage 34; candidate, opt-in in sdv-py).**
No table row: it publishes no tag, and the manifest lockstep requires a row only for a published model.
Recorded here instead, as the promotion pre-registration of 2026-11-27 requires.

- **Served as:** sdv-py `cfb_predict_games(model="hierarchical")` with `cfb_hierarchical_ratings`. It refits at call
  time with no artifact; its constants are `HIER_MARGIN_SD` 16.15 (the `margin_sd` that `gate_metrics` returns) and
  the priors.
- **Data:** completed games before the slot, the carryover chain from 2014; gate scored on 2015-2025 walk-forward (6,201 games), out-of-sample re-test 2005-2013 (4,774).
- **Fitting script:** `python -m cfb_model_build.cfb_higher_models hierarchical` (`hierarchical.py`, method `eb`); re-test `cfb_higher_models.rereg_hierarchical`; forward check `cfb_higher_models.forward_snapshot` (+ `forward_check` at the window's end).
- **Gate:** `assert_hierarchical_gate`: MAE <= 13.09, beats the served formula by >= 0.32, calibration slope in [0.80, 1.10], max calibration error <= 0.10, seasons won >= 0.80, season-clustered p < 0.05, scored games in [5,890, 6,353] (measured 12.84 / 0.489 / 0.92 / 0.025 / 11/11 / 2e-5 / 6,201).
- **Last scored:** 2026-11-26 (rescore).
- **Status:** status: CANDIDATE, opt-in, not the default. The measured numbers come from the reference walk-forward, whose one corpus spans the run; the served before-the-slot version (and the deterministic conference tie-break of 2026-11-27) is not rescored historically, which a default switch requires first. Rescore at each season end (re-derive `HIER_MARGIN_SD` and the gate floors on the gate seasons); 2026 forward check (pre-registered 2026-11-27, snapshots in `models/hierarchical_forward/`) before any default switch

**2026-11-26 — stage 34 rescored on the margin-rule republish: the hierarchical gate fails one clause.**
Fresh `CFB_HM_CACHE`, same assets and venv as the pregame refit above.

- `backtest` (2021-2025, 2,942 as-of games), the shipped closed form: MAE 13.08, Brier 0.1988, accuracy 0.693,
  max calibration error 0.077.
- `hierarchical` (walk-forward 2015-2025, 6,201 games): MAE 12.84, calibration slope 0.92, max calibration error
  0.025, 11 of 11 seasons won, season-clustered p < 0.0001. Five clauses pass.
  - `beat_shipped` fails: 0.635 MAE [0.463, 0.807] < 1.85. On 2026-09-28 it was 1.92.
  - The hierarchical model reads final scores only and is unchanged (12.84 then and now). The shipped surface moved:
    it now scores MAE 13.47 / Brier 0.1950 on these games, from the 23.69 scale to the 40.37 one (#1296 / #1300).
  - The threshold is not lowered. Re-registering the clause against the new shipped surface, or retiring it, is an
    owner call. Until then stage 34 `hierarchical` exits non-zero by design.
  - **Re-registered 2026-11-26: PASS.** Pre-registered in the maintainers' private notes (pushed before the run). Scored 2005-2013, 4,774 games,
    vs the served formula: MAE 12.62 vs 13.55, delta -0.93 [-1.14, -0.73], season-clustered p 0.0002, 9/9 seasons,
    calibration slope 0.95, max calibration error 0.053 (`cfb_higher_models.rereg_hierarchical`, `8b3daef09`).
    It stays a candidate, not wired.
  - Gate fixed 2026-11-26: the beat-shipped clause now reads the served formula (`hierarchical.gate_baseline`).
    Its floor is 0.32, the CI lower bound on 2015-2025, the seasons the gate scores (observed +0.489
    [0.322, 0.648], 11/11 seasons). The MAE ceiling re-derives to 13.09 (12.840 + 2 x 0.125). The 2005-2013
    figure of 0.73 decides candidacy only. `tests/test_hierarchical.py` fails if the clause is pointed back at the
    flat `backtest.shipped_margin`.
  - Metrics come from the gate's own code, with the raise caught so every number prints (a one-off wrapper, not
    committed).
- Market closing line on 6,070 of those games: MAE 12.30. Shipped scores 13.51 there, hierarchical 12.88.

**2026-09-28 — pregame closed form re-fit after the CFB pbp reprocess: within tolerance, constants kept.**
Same recipe, fresh `CFB_HM_CACHE`, own venv on sportsdataverse `e0ce88136` (includes sdv-py #613).
Inputs: `cfb_team_summaries_weekly` 2014-2025 assets 2026-09-28 05:01-22:52Z, `cfb_ratings_weekly`
04:59-22:50Z, `cfb_schedules` 04:57-22:47Z (reprocess on sdv-py `0dbba992e`; no score changed).
Output: `models/pregame_fit_check_2026-09-28.json`. Tolerance, set before scoring: every constant
moves < 2%, the paired near-holdout dMAE/dBrier CIs (merged vs re-fit constants, identical games)
include 0, and no gate flips.

- sdv-py: `net_points_scale` 23.6945 -> 23.8416, `hfa_points` 2.7936 -> 2.7867, `margin_sd` 18.1043 -> 18.0869,
  `slope_by_games` 9.12/29.74/41.77/55.15 -> 9.21/29.84/42.10/55.36, `adj_net_sd` 0.2633 -> 0.2624 (all < 1.1%).
  Near-holdout (1,202 games): MAE 13.3358 -> 13.3352, dMAE -0.0006 [-0.0035, +0.0023]; Brier 0.2038 -> 0.2037,
  dBrier -0.0000 [-0.0001, +0.0000]; largest change in any predicted margin 0.27 pts.
- GOP `sdv.ts`: 48.4590 / 2.7110 / 17.1697 -> 48.6174 / 2.7015 / 17.1598 (< 0.4%). MAE 13.0321 -> 13.0358,
  dMAE +0.0037 [+0.0015, +0.0059]: the CI excludes 0 in favour of the MERGED constants (the re-fit is
  0.004 worse), so keeping them is the better choice, not a rule exception. Brier 0.1966 both.
- Gates: sdv-py 2024 gate unchanged (constants unchanged); hierarchical passes as coded (MAE 12.84,
  beat-shipped 1.92); served-formula beat-shipped 1.20, still below 1.85 (disclosed 2026-09-27).
  Re-fit runtime ~1 min cold.

**2026-09-01 (deepdive PR #56).** `model_pbp` gained five additive athlete columns —
`passer_player_id`, `rusher_player_name`/`_id`, `receiver_player_name`/`_id` (Int64 ids pinned
at the boundary in `cfb_model_pbp/build.py`, null where ESPN tags no participant). Gate
`cfb_model_pbp/build.py::check_athlete_ids`: the newest season >= 2005 must carry an id on >= 0.9 of
named plays per role -- observed in pbp_full 2025 passer 0.979 / rusher 0.980 / receiver 0.972 (the
2-3% residue is regex-fallback names with no ESPN id); never lowered to pass. No gate changes; the
`espn_cfb_model_pbp` release picks them up on the next stage-10 + publish run, and sdv-py's
`load_cfb_model_pbp` returns-schema must be extended in the same step (its live test asserts
exact column equality against the published asset). `model_training export-analysis` writes
the per-model **analysis frames** `python/artifacts/analysis/analysis_{ep,wp,xpass,cp}.parquet`
+ `analysis_manifest.json` — play ids beside the exact trainer feature matrix — a build-tree
artifact (not published) consumed by `docs/models/deepdive.qmd`; the CI pipeline runs it
right after `ingest`.

**2026-09-02 — a defect in the SHIPPED pregame surface, found while measuring something else.**
`cfb_game_predict` / `cfb_ratings`' closed-form margin is **worse than a constant in weeks
2-4**: MAE **18.14** against the constant-home-edge baseline's **16.39**, measured
walk-forward as-of on 6,480 games (2015-2025) with `require_rating=True`. Cause is the flat
`net_points_scale` (44.54), which is roughly 4x too large in September when ratings rest on
one or two games — the errors-in-variables failure `slope_by_games` was hand-built to patch
and which the shipped constants do not use. It is well-behaved later (14.94 / 14.33 / 14.30
for weeks 5-8 / 9-12 / 13+). **A consumer reading an early-season `cfb_ratings` margin should
treat weeks 2-4 as unusable.** Not fixed here; recorded so it is visible at the artifact.
Evidence: `python -m cfb_model_build.cfb_higher_models hierarchical` prints the same table.

**2026-09-27 — the 2026-09-02 figures above and below were measured on LEAKED features.**
Every through-week `cfb_team_summaries_weekly` snapshot carried that season's bowl and CFP
games (#100). Re-measured on the leak-free republish with identical code, games and
`cfb_ratings_weekly` (the leaked arm reads the pre-#100 weekly assets from git `76f3b6b61`). Not a table:
the registry tests parse every pipe row in this file as a model row.

- hierarchical (`hier-eb`), walk-forward 2015-2025: 12.84 on 6,505 games leaked, 12.84 on 6,200 leak-free.
- `backtest.shipped_margin` on those games: 14.94 leaked, 14.76 leak-free.
- closing line on those games: 12.29 leaked, 12.30 leak-free.
- `experiments --quick` `gbm_all` (walk-forward, min_train 3): 12.51 on 5,408 leaked, 12.77 on 5,148 leak-free.
- `experiments --quick` `ridge_all`: 12.54 leaked, 13.10 leak-free.
- shipped constants through the serving formula, weeks 2-4: 16.42 on 689 leaked, 16.33 on 423 leak-free (constant baseline 16.36).

The feature models score 0.26-0.56 MAE worse on the leak-free vintage. That gap is leak
plus population (the leak made more week-2/3 games "rated", so the vintages score
different game sets) plus a redefinition: the leak-free assets also carry sdv-py #598's
adjusted EPA. The hierarchical model reads final scores only, so
its predictions do not move: it scores 12.84 on both sets, so for that model the
population change alone moves MAE by < 0.01. Its `assert_hierarchical_gate` thresholds all
pass as coded (beat-shipped 1.92, CI [1.68, 2.16]; 11/11 seasons), but that baseline is
`backtest.shipped_margin`, a formula no surface serves (flat scale, `2 * hfa_epa`). Against the
formula sdv-py serves (games-played curve + `hfa_points`) the hierarchical model's edge is
**1.21** MAE (14.05 vs 12.84; 11/11 seasons), which **fails the 1.85 gate**. The baseline fix
is a separate follow-up. The "worse than a constant
in weeks 2-4" defect was a property of `shipped_margin`'s flat scale: the served
games-played curve now ties the constant there. The "lean 60-feature GBM 13.06" was not
re-run. The pregame constants were refit from this data: see the "pregame closed form" row.

**2026-09-02 (hierarchical team strength) — no registry row, by the recorded rule.**
A two-level hierarchical team-strength model landed in stage 34
(`cfb_higher_models/hierarchical.py`, pre-registered at `PREREG_hierarchical.md`, gated by
`assert_hierarchical_gate`). Measured walk-forward as-of on 6,480 games (2015-2025): **12.83**
MAE vs the shipped surface's 14.97, the lean 60-feature GBM's 13.06, and the closing line's
12.27 (season-clustered p < 0.0001, 11/11 seasons). It gets **no row**, because
`NON_PUBLISHING_STAGES` in `tests/test_model_registry.py` says stage 34 "earns a registry row
the day one of its models is published, and not before" and this model publishes nothing —
no tag, no asset. It also has no stored fitted constants (`tau_team`, HFA and the carryover
`rho` are estimated per fit), so there is nothing here that could go stale the way
`_RIDGE_LAMBDA = 325` did. The full report is in the maintainers' private notes.

**2026-10-04 (paper_index: Game on Paper's Paper Index, deserved-win share and luck) — published, recorded here instead of a table row.**
The table is locked row-for-row to `models/manifest.yaml`, whose entries name a `cfb_model_*`
stage (`tests/test_model_manifest.py`). This model is applied by two dataset stages and
trained nowhere in this repo, so its record is this paragraph.

- **Artifacts:** `cfb_paper_index_games_{season}.parquet` (one row per team per scored game),
  and eight columns on `team_summaries` and `team_summaries_weekly`: `deserved_wins`,
  `luck_wins`, `luck_z`, `luck_wins_rank`, `luck_z_rank`, `paper_index_games_n`,
  `paper_index_span`, `paper_index_wins` (the last added for issue #187). No model file: the weights are `sportsdataverse.analytics.paper_index.WEIGHTS["cfb"]`
  (eight non-negative weights, intercept-free logistic).
- **Release tags:** `cfb_paper_index_games`, `espn_cfb_team_summaries`, `cfb_team_summaries_weekly`.
- **Training data:** not trained here. The released `espn_cfb_pbp` as of 2026-09-07: train
  2016-2023 (6,637 games), holdout 2024-2025 (1,894 games). The pbp was rebuilt after the fit
  (sportsdataverse-py #643-#651); the committed 2024 and 2025 files now score 945 + 956 games.
- **Fitting script:** `game-on-paper-app/python/tools/fit_paper_index.py` (commit `770ba849`).
  The weights are copied verbatim, at 4 decimals, into sdv-py `sportsdataverse/analytics/paper_index.py`
  (#661, `21549eec`), and applied here by `python/espn_cfb_67_paper_index_games_creation.py`
  (stage 67) and `cfb_data_build/summaries_build.py` (the summaries build and every weekly
  snapshot).
- **Gates at the fit** (sdv-py `tests/fixtures/paper_index/paper_index_oracle.json`): holdout
  games >= 1,200 (1,894); holdout Brier < 0.09 (0.0657); resolution > 0.10 (0.166); reliability
  < 0.01 (0.0011); paired against an EPA-only share, mean Brier delta + 2 se <= 0 (-0.0147, se
  0.0039; EPA-only Brier 0.0805). Holdout log loss 0.2172, accuracy 0.9108. The holdout is not
  fully clean: the EP model behind the EPA, success and explosiveness inputs was trained on
  2004-2025.
- **Accuracy on the published pbp, by season:** `models/paper_index/accuracy.csv` (games, Brier,
  span, sdv-py commit, sha256 of the weights), written by `tools/paper_index_accuracy.py`; no
  Brier per season is typed here. Train seasons are in-sample. Seasons 2004-2015 were never seen
  or evaluated by the fit, and six of them are over 0.09. `paper_index_span`
  (`train` / `holdout` / `out_of_span`) carries that distinction on every published row.
- **Gates at publish, producer side** (`paper_index.scored_season`, called by stage 67 and by
  every summaries build): a `train` or `holdout` season with a Brier at or over 0.09 (the fit's
  bar, `BRIER_CEILING`) fails, and so does any season on which sdv-py's 98% keep-floor warning
  fires. No released season 2004-2026 trips either. `out_of_span` seasons, the current one
  included, are measured but not gated. A full-season summaries build also errors when no team
  matches a scored game.
- **Which weights built a file:** each `cfb_paper_index_games_{season}.parquet` names the sdv-py
  commit and the weights' sha256 in its key-value metadata (`polars.read_parquet_metadata`), from
  the first build after this change; rds and csv carry neither.
- **Last retrain:** 2026-12-14, on the rev 23 `espn_cfb_pbp` (game-on-paper-app #574 / #848,
  ported in sdv-py #1661, `caa538d4`): train 2016-2023 (6,657 games), holdout 2024-2025 (1,902).
  Gates: Brier 0.0668 < 0.09, resolution 0.1651, reliability 0.0008, paired against EPA-only
  -0.0263 (se 0.0042; EPA-only 0.0930). Against the 2026-09-07 weights on the same holdout it is
  a tie (Brier 0.0668 vs 0.0669, paired 95% CI [-0.0007, +0.0005]); it ships so the weights are
  fitted on the rows this repo publishes. The training-data and fit-gate bullets above describe
  the 2026-09-07 fit; `accuracy.csv` holds the current weights' numbers. The EP model's card lists 2004-2026, so the holdout is still not fully clean.
- **Cadence:** after each season's final pbp republish. A refit is a Game on Paper fit, the
  sdv-py port, a pin bump here, a rerun of `tools/paper_index_accuracy.py`, then a republish of
  all three tags for 2004-2026.
