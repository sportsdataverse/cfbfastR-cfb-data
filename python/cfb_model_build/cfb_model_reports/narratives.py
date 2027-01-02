"""Per-model prose blocks (summary / recipe / discussion / limitations) keyed by
model_type. These are authored narratives, not generated, and use the lineage
facts established by the model-training program. The CLI looks each model up by
``model_type`` and injects the prose into the enriched ``ModelReport``.

Each value is a ``ModelNarrative`` with four Markdown strings. Models without an
entry fall back to empty prose (the metrics/figures/provenance sections still
render).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelNarrative:
    summary: str
    recipe: str
    discussion: str
    limitations: str
    # Enriched methodology sections (nflfastR-post structure). Optional — default
    # empty so the four legacy sections remain the required contract.
    features: str = ""   # "## Model features" — a table/list describing EACH feature
    model: str = ""      # "## The model" — algorithm, objective, hyperparameters, CV
    importance: str = "" # "## Feature importance" — prose where applicable


NARRATIVES: dict[str, ModelNarrative] = {
    "cpoe": ModelNarrative(
        summary=(
            "The Completion Percentage Over Expected (CPOE) model estimates the probability a "
            "given pass attempt is completed (`cp`) from pre-throw game state. CPOE is the "
            "**percentage-point residual** `100 * (complete_pass - cp)`: positive when a passer "
            "completes throws a league-average passer would not. It is the CFB analogue of the "
            "nflfastR CP/CPOE surface."
        ),
        recipe=(
            "An 8-feature XGBoost **binary:logistic** completion model. Lineage is the nflfastR "
            "CP recipe adapted to CFB game state; the residual `cp` is subtracted from the binary "
            "completion outcome and scaled to percentage points."
        ),
        discussion=(
            "No CPOE leave-one-season-out OOF parquet is shipped in this artifacts set, so a "
            "per-play completion-probability calibration figure is **not** rendered here — the "
            "card is prose + provenance only. When a CPOE OOF (predicted `cp` + actual "
            "`complete_pass` + `period`) is produced, the same cfbscrapR binning recipe used for "
            "WP applies directly: bin `cp` into 0.05 buckets and compare to the empirical "
            "completion rate."
        ),
        limitations=(
            "This model is blind to throw depth, and that turns out to be most of the signal. "
            "Measured on the plays where air yards are available it beats an intercept-only "
            "baseline by **0.0064 of log-loss** (AUC 0.567 against 0.500), and its predictions "
            "barely move: sd(`cp`) 0.065 around a base rate near 0.58. Treat its CPOE as a weak "
            "game-state residual, not as a measure of passer skill.\n\n"
            "Where ESPN supplies a catch/target spot (2025 onward) the **`cpoe_air_yards`** "
            "model supersedes it and reaches AUC 0.764. This one remains the only model that "
            "can score 2004-2024, which is why both ship. It is still blind to receiver "
            "separation and coverage. Without a shipped OOF parquet, the calibration claim "
            "here is deferred to the model card rather than shown out-of-sample."
        ),
        features=(
            "**8 features**, all known before the throw; the binary label is `complete_pass`.\n\n"
            "| Feature | Type | What it encodes |\n"
            "|---|---|---|\n"
            "| `down` | numeric | Current down. |\n"
            "| `distance` | numeric | Yards to go. |\n"
            "| `yards_to_goal` | numeric | Field position. |\n"
            "| `score_diff` | numeric | Possession-team score differential. |\n"
            "| `seconds_remaining` | numeric | Clock context. |\n"
            "| `is_home` | binary | Home-field indicator. |\n"
            "| `period` | numeric | Quarter. |\n"
            "| `passing_down` | binary | Whether the situation is an obvious passing down. |\n"
        ),
        model=(
            "**Algorithm.** XGBoost, `objective=binary:logistic`. The predicted `cp` is the "
            "completion probability; **CPOE = `100 * (complete_pass - cp)`** on a percentage-point "
            "scale.\n\n"
            "**Evaluation.** No season-held-out OOF is shipped here, so calibration is deferred "
            "to the model card (see Provenance). The intended check is the cfbscrapR probability "
            "binning recipe on a CPOE OOF once produced."
        ),
        importance=(
            "Completion probability is driven primarily by `distance` / `yards_to_goal` (throw "
            "depth proxies) and `passing_down`; the clock/score context contributes a smaller "
            "game-script correction."
        ),
    ),
    "cpoe_air_yards": ModelNarrative(
        summary=(
            "The air-yards completion-probability model: the same CPOE surface as `cpoe`, but "
            "with **how far the ball actually travelled** among its inputs. It scores only the "
            "pass plays where ESPN's play text gave up a catch or target spot, and on those "
            "plays it supersedes the game-state model."
        ),
        recipe=(
            "An 11-feature XGBoost **binary:logistic** completion model -- the 8 game-state "
            "features of `cpoe` plus `air_yards`, `pass_is_middle` and `qb_hurry`. `air_yards` "
            "is derived by the sdv-py CFB parser as `start.yardsToEndzone - air_yardsToEndzone`, "
            "where the spot comes from a `caught at ...` / `thrown to ...` match on the play "
            "text. Same nflfastR CP hyper-parameters as the game-state model."
        ),
        discussion=(
            "Throw depth is not a refinement here, it is the bulk of the signal. On identical "
            "rows the game-state model manages log-loss 0.6539 / AUC 0.567 against an "
            "intercept-only 0.6603; adding throw depth takes those same rows to **0.5398 / AUC "
            "0.764**. The gap shows in the predictions rather than only in a metric: sd(`cp`) is "
            "0.065 for the game-state arm and 0.225 for this one.\n\n"
            "An AUC jump that size from one feature is also what leakage looks like, so it was "
            "checked rather than assumed. `air_yards` would be leaky if it existed only on "
            "completions; it is present on 45.4% of completions and 37.6% of incompletions, "
            "because the text regex matches `thrown to` as well as `caught at`."
        ),
        limitations=(
            "**Coverage, and it is not missing at random.** ESPN began emitting catch/target "
            "spots at scale only in 2025: ~0% of pre-2025 pass plays carry air yards, 38.9% of "
            "2025, and 90.2% of 2026 to date. This model therefore trains on 2025+ and is only "
            "ever applied to plays that carry the field -- it is never extrapolated onto throws "
            "whose distance is unknown, which is why the game-state model still ships.\n\n"
            "**`cp` from the two models is not on a comparable scale.** One is a residual against "
            "a near-coin-flip baseline, the other against a genuinely predictive one, so a "
            "leaderboard that averages CPOE across both adds two different quantities -- and "
            "since coverage climbs steeply season over season, it would read that composition "
            "change as a trend. Group by the `cp_model` column or restrict to one. For the same "
            "reason the box score's `xComp` / `CPOE` sum `cp_game_state`, the game-state "
            "prediction carried on every pass play, rather than the per-play `cp`.\n\n"
            "Still blind to receiver separation and coverage."
        ),
        features=(
            "**11 features**, all known before the outcome; the binary label is `completion`.\n\n"
            "| Feature | Type | What it encodes |\n"
            "|---|---|---|\n"
            "| `down` | numeric | Current down. |\n"
            "| `distance` | numeric | Yards to go. |\n"
            "| `yards_to_goal` | numeric | Field position. |\n"
            "| `score_diff` | numeric | Possession-team score differential. |\n"
            "| `seconds_remaining` | numeric | Clock context. |\n"
            "| `is_home` | binary | Home-field indicator. |\n"
            "| `period` | numeric | Quarter. |\n"
            "| `passing_down` | binary | Whether the situation is an obvious passing down. |\n"
            "| `air_yards` | numeric | Distance the ball travelled past the line of scrimmage. |\n"
            "| `pass_is_middle` | binary | Throw between the numbers; null when direction is unknown. |\n"
            "| `qb_hurry` | binary | Passer was hurried on the play. |\n\n"
            "The three air-yards columns are left **null**, not zero, where the play text did "
            "not supply them: xgboost reads NaN as missing and learns a default direction, "
            "whereas filling 0 would assert every such throw was a non-hurried screen up the "
            "middle."
        ),
        model=(
            "**Algorithm.** XGBoost, `objective=binary:logistic`, nflfastR CP hyper-parameters "
            "(eta 0.025, max_depth 4, min_child_weight 6, gamma 5, 560 rounds).\n\n"
            "**Evaluation.** Gated on **GroupKFold(5) by `game_id`**, not LOSO: the model exists "
            "for 2025+ only, so leave-one-season-out would be two folds with one of them a "
            "partial season -- too noisy to gate on. Grouping by game also prevents the leak "
            "that matters at this scale, since passes within one game share a quarterback, an "
            "offense, an opponent and the weather, and a row-level split would put near-duplicate "
            "plays on both sides."
        ),
        importance=(
            "`air_yards` dominates: completion probability falls steeply with throw distance, and "
            "the game-state features that led the 8-feature model (`distance`, `yards_to_goal`) "
            "were largely acting as weak proxies for it. They are retained because they still "
            "carry real game-script information -- a throw on 3rd and 18 down two scores is a "
            "different proposition from the same throw tied in the first quarter -- and cost only "
            "~0.002 of log-loss to keep."
        ),
    ),
    "ep": ModelNarrative(
        summary=(
            "The Expected Points (EP) model estimates the expected next-score value for the "
            "team in possession at the **start of a play**, given game state. It is the "
            "foundation of the whole CFB analytics stack: EP differences between consecutive "
            "plays define **Expected Points Added (EPA)**, which in turn feeds the QBR model "
            "and the RB-evaluation (xREPA) surface. Downstream, every play-by-play row carries "
            "an `ep` column plus the seven class probabilities."
        ),
        recipe=(
            "An 8-feature XGBoost **multiclass softprob** model over **7 next-score classes** "
            "(touchdown for/against, field goal for/against, safety for/against, no-score). "
            "Class probabilities are collapsed to a single EP via the point-value map "
            "`{0:+7, 1:-7, 2:+3, 3:-3, 4:+2, 5:-2, 6:0}`. The recipe is a faithful port of the "
            "cfbscrapR / `keepers` EP model. Features: `TimeSecsRem`, `yards_to_goal`, "
            "`distance`, one-hot `down_1..down_4`, and `pos_score_diff_start`. Retrained on the "
            "**full 2004-2026 history (2,336,419 plays)** with the shipped hyperparameters "
            "unchanged."
        ),
        discussion=(
            "Metrics are pooled **leave-one-season-out (LOSO)** out-of-fold predictions — for "
            "each season we train on every *other* season and predict the held-out one, so the "
            "numbers are honest out-of-sample. Pooled `mlogloss` and top-1 accuracy (Metrics "
            "table) are strong for a 7-way score-outcome problem where the modal outcome (no "
            "score / TD-for) is inherently noisy. The headline calibration number is the "
            "**EP calibration MAE of 0.014 points**: binned predicted EP tracks realized "
            "next-score value almost exactly (`mean_pred_EP == mean_realized == 1.693`). The "
            "calibration figure plots binned predicted EP against realized next-score value "
            "against the y=x line."
        ),
        limitations=(
            "EP is a *start-of-play* quantity; it does not know the result of the current play "
            "(that is what EPA captures). Top-1 accuracy near 0.50 reflects irreducible outcome "
            "noise, not miscalibration — the model is well-calibrated in aggregate even where "
            "individual-play outcomes are unpredictable. The 7-class point map is fixed (no "
            "2-point-conversion modelling beyond the safety/defensive-score classes), and the "
            "model is blind to weather, personnel, and in-play participants by design."
        ),
        features=(
            "The EP model uses **8 features**, all known at the **start of the play** — no "
            "look-ahead. Each row is one scrimmage play; the label is the *next scoring event* in "
            "the same half.\n\n"
            "| Feature | Type | What it encodes |\n"
            "|---|---|---|\n"
            "| `TimeSecsRem` | numeric | Seconds remaining in the half — late-half plays have "
            "fewer expected possessions left to score. |\n"
            "| `yards_to_goal` | numeric | Distance (1-99) to the opponent's end zone — the single "
            "strongest field-position signal. |\n"
            "| `distance` | numeric | Yards to go for a first down. |\n"
            "| `down_1` … `down_4` | one-hot | Current down, one-hot encoded (4 columns) so the "
            "tree can split cleanly on each down. |\n"
            "| `pos_score_diff_start` | numeric | Possession-team score differential — late-game "
            "score state shifts play-calling and therefore next-score expectation. |\n"
        ),
        model=(
            "**Algorithm.** XGBoost gradient-boosted trees, `objective=multi:softprob` over "
            "`num_class=7`, `eval_metric=mlogloss`. **525 boosting rounds**, `eta=0.025`, "
            "`max_depth=5`, `subsample=0.8`, `colsample_bytree=0.8`, `gamma=1`, "
            "`min_child_weight=1` — the exact cfbscrapR / `keepers` hyperparameters, unchanged. "
            "Rows are weighted by `ScoreDiff_W` (the cfbscrapR score-differential weighting). The "
            "7 class probabilities are dotted with the point map `{0:+7, 1:-7, 2:+3, 3:-3, 4:+2, "
            "5:-2, 6:0}` to produce a scalar EP.\n\n"
            "**Evaluation.** Honest **leave-one-season-out (LOSO)** cross-validation: for each of "
            "the 23 seasons (2004-2026) we retrain on the *other* 22 seasons and predict the "
            "held-out one, then pool the out-of-fold predictions. No play is ever scored by a "
            "model that saw its season in training."
        ),
        importance=(
            "By XGBoost gain, `yards_to_goal` dominates (field position is the backbone of EP), "
            "followed by `TimeSecsRem` and `pos_score_diff_start`; the down one-hots and "
            "`distance` refine the surface within a given field position. This ordering matches "
            "the cfbscrapR EP model and the nflfastR EP post."
        ),
    ),
    "wp_spread": ModelNarrative(
        summary=(
            "The spread-aware Win Probability model estimates the probability that the team in "
            "possession wins the game, given game state **and the pregame point spread**. It "
            "produces the `vegas_wp`-style surface; consecutive-play differences define "
            "**Win Probability Added (WPA)**."
        ),
        recipe=(
            "A 13-feature XGBoost **binary:logistic** model, **760 trees**, a faithful port of "
            "the `cfbscrapR-wpa.ipynb` recipe. The signature feature is "
            "`spread_time = pos_team_spread * exp(-4 * elapsed_share)` — the pregame spread "
            "decayed toward zero as the game clock runs out, so its influence vanishes by the "
            "fourth quarter. Other features: `TimeSecsRem`, `adj_TimeSecsRem`, "
            "`ExpScoreDiff_Time_Ratio`, `pos_score_diff_start`, `down`, `distance`, "
            "`yards_to_goal`, `is_home`, both teams' remaining timeouts, `period`, and "
            "`pos_team_receives_2H_kickoff`."
        ),
        discussion=(
            "LOSO pooled: `logloss` 0.3463, Brier 0.1127, AUC 0.9233, pooled weighted calibration "
            "error 0.0036. The AUC near 0.92 and the sub-0.005 weighted calibration error mean "
            "the predicted win probabilities are both discriminating and well-calibrated across "
            "the whole probability range. The calibration figure facets by quarter so you can "
            "confirm calibration holds late in games (where WP is most actionable)."
        ),
        limitations=(
            "WPA — the first difference of WP — is intrinsically noisy: small per-play WP "
            "movements are dominated by model variance, so single-play WPA should be read as a "
            "directional signal, not a precise quantity. The spread input is a pregame number; "
            "the model does not re-estimate a live spread. Overtime and end-of-half edge cases "
            "are handled by the construction pipeline upstream, not by the model head."
        ),
        features=(
            "**13 features**, all start-of-play. The binary label is `win_indicator = "
            "(possession team == game winner)`. The signature feature is the spread-decay term.\n\n"
            "| Feature | Type | What it encodes |\n"
            "|---|---|---|\n"
            "| `spread_time` | numeric | `pos_team_spread * exp(-4 * elapsed_share)` — the pregame "
            "spread decayed toward 0 as the clock runs; its influence vanishes by Q4. **The "
            "market signal.** |\n"
            "| `TimeSecsRem` | numeric | Seconds remaining in the half. |\n"
            "| `adj_TimeSecsRem` | numeric | Game-clock-adjusted time remaining (half-aware). |\n"
            "| `ExpScoreDiff_Time_Ratio` | numeric | Expected score differential scaled by time — "
            "a momentum/urgency interaction. |\n"
            "| `pos_score_diff_start` | numeric | Possession-team score differential. |\n"
            "| `down` | numeric | Current down. |\n"
            "| `distance` | numeric | Yards to go. |\n"
            "| `yards_to_goal` | numeric | Field position. |\n"
            "| `is_home` | binary | Home-field indicator for the possession team. |\n"
            "| `pos_team_timeouts_rem_before` | numeric | Possession-team timeouts left. |\n"
            "| `def_pos_team_timeouts_rem_before` | numeric | Defense timeouts left. |\n"
            "| `period` | numeric | Quarter (1-4+). |\n"
            "| `pos_team_receives_2H_kickoff` | binary | Whether the possession team gets the "
            "second-half kickoff — a known WP edge. |\n"
        ),
        model=(
            "**Algorithm.** XGBoost, `objective=binary:logistic`, `eval_metric=logloss`, "
            "**760 boosting rounds**, `eta=0.02`, `max_depth=5`, `min_child_weight=14`, "
            "`subsample=0.72`, `colsample_bytree=0.57`, `gamma=0.34` — the exact "
            "`cfbscrapR-wpa.ipynb` recipe, unchanged. No sample weights (per the cfbscrapR WPA "
            "recipe).\n\n"
            "**Evaluation.** Leave-one-season-out over 2004-2026: train on 22 seasons, predict "
            "the held-out one, pool the out-of-fold win probabilities. The calibration figure "
            "**facets by quarter** (the cfbscrapR `03-WPA-Model.R` recipe) so you can confirm "
            "calibration holds late in games, where WP is most actionable."
        ),
        importance=(
            "`spread_time` and the time/score-differential terms carry the model early in games; "
            "as `spread_time` decays, `pos_score_diff_start`, `yards_to_goal` and the clock terms "
            "take over. This is exactly the intended hand-off from market prior to live game "
            "state."
        ),
    ),
    "wp_naive": ModelNarrative(
        summary=(
            "The naive Win Probability model answers *given only the game state, with no "
            "betting-market information, how likely is the possession team to win?* It is the "
            "spread model's sibling — identical except it drops the spread signal — and is the "
            "right surface when a pregame spread is unavailable or when you explicitly want a "
            "market-free WP."
        ),
        recipe=(
            "A 12-feature XGBoost **binary:logistic** model, **65 trees**. The feature set is "
            "exactly the spread model's **minus `spread_time`**; everything else (game clock, "
            "score differential, field position, down/distance, timeouts, period, 2H-kickoff "
            "possession) is shared. Far fewer trees than the spread model (65 vs 760) because "
            "without the spread there is less structured signal to fit."
        ),
        discussion=(
            "Metrics are pooled **leave-one-season-out (LOSO)** out-of-fold predictions (the "
            "naive variant now gets its own LOSO pass, identical in protocol to the spread "
            "model). The naive WP **correlates ~0.93 with the spread WP** and, as expected, the "
            "two **diverge most in the first quarter** — when the pregame spread carries the most "
            "information and the game state carries the least. By the fourth quarter the mean "
            "absolute gap between naive and spread WP collapses (Q1 ~0.16 vs Q4 ~0.02), because "
            "`spread_time` has decayed away and both models are reading the same near-final game "
            "state. The calibration figure facets by quarter, the same cfbscrapR recipe as the "
            "spread model."
        ),
        limitations=(
            "Because it ignores the market, the naive model is *less sharp* early in games: its "
            "log-loss and Brier are worse than the spread model's (it has strictly less "
            "information). It is the correct tool only when you want a spread-free WP or lack a "
            "spread; for forecasting accuracy when a spread exists, prefer the spread model. WPA "
            "(the first difference of WP) carries the same per-play noise caveat as the spread "
            "model."
        ),
        features=(
            "**12 features** — exactly the spread model's set **minus `spread_time`**. Everything "
            "else is shared: `TimeSecsRem`, `adj_TimeSecsRem`, `ExpScoreDiff_Time_Ratio`, "
            "`pos_score_diff_start`, `down`, `distance`, `yards_to_goal`, `is_home`, both teams' "
            "remaining timeouts, `period`, and `pos_team_receives_2H_kickoff`. Dropping the "
            "single market feature is the *only* difference between the two WP heads, which is why "
            "they can be compared head-to-head."
        ),
        model=(
            "**Algorithm.** XGBoost, `objective=binary:logistic`, **65 boosting rounds**, "
            "`eta=0.2`, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8` — far fewer trees "
            "than the spread model (65 vs 760) because, without the spread, there is less "
            "structured signal to fit and the model saturates earlier.\n\n"
            "**Evaluation.** Leave-one-season-out over 2004-2026, pooled out-of-fold, faceted by "
            "quarter — the same protocol as the spread model, so the two are directly comparable."
        ),
        importance=(
            "Without the market prior, `pos_score_diff_start`, `yards_to_goal` and the clock "
            "terms carry the model from the opening kickoff; this is precisely why the naive WP "
            "is least confident (closest to 0.5) early and why it diverges most from the spread "
            "WP in Q1."
        ),
    ),
    "qbr": ModelNarrative(
        summary=(
            "The QBR model (xQBR) estimates ESPN's raw QBR, a 0-100 quarterback rating, from "
            "the EPA components of a quarterback's game, so every quarterback-game gets a "
            "value with or without an ESPN feed. It is a per-(quarterback, game) regression "
            "onto ESPN's published raw QBR. Since the 2026-09-30 retrain it reads exactly the "
            "rows the box score serves, QB runs included, and it has no betting-line input."
        ),
        recipe=(
            "A 9-feature XGBoost regression, **45 trees**, squared error. Training rows are the "
            "published `adv_passing` box score (sdv-py `advBoxScore.pass`, the rows Game on "
            "Paper scores) for 2004-2025, joined on (game_id, athlete_id) to ESPN game QBR "
            "committed at `models/qbr/espn_qbr_labels.parquet`. Pre-registered in "
            "`models/qbr/PREREG_xqbr_retrain.md`; gate record `models/qbr/qbr.gate.json`."
        ),
        discussion=(
            "On the frozen holdout (2026 weeks 1-4, 541 quarterback-games in 318 games, never "
            "trained on) RMSE against ESPN raw QBR fell from 14.19 (previous model) to 11.74, "
            "and the correlation rose from 0.864 to 0.914. The paired squared-error change was "
            "-63.5, 95% game-clustered bootstrap CI [-84.2, -43.6]. Against Total QBR "
            "(opponent-adjusted) the correlation rose from 0.660 to 0.759. A spread-using arm "
            "scored 11.49; dropping the spread cost less than the pre-registered 0.30, so the "
            "model shipped without it. The leave-one-season-out metrics below cover the "
            "training seasons."
        ),
        limitations=(
            "QBR is a **bounded 0-100** target and ESPN's formula uses charting inputs we do "
            "not have, so this reconstructs the EPA-explainable part of QBR, not ESPN's "
            "number. The gate tests the modern era only (the holdout is 2026); earlier "
            "seasons have only leave-one-season-out evidence, and fewer of their ESPN labels "
            "join (see `train_match_rate_by_season` in the gate record). A passer whose name "
            "the box score spells two ways in one game gets two partial rows and is left out "
            "of training."
        ),
        features=(
            "**9 features**, one row per (quarterback, game), read from the served box score. "
            "Each EPA component is the win-probability-weighted mean over the QB's scrimmage "
            "plays (passes, sacks and his own runs; `CFBPlayProcess.__process_qbr`); a QB with "
            "no plays of a kind is missing, not zero.\n\n"
            "| Feature | Type | What it encodes |\n"
            "|---|---|---|\n"
            "| `qbr_epa` | numeric | All QB-attributable EPA (fumbles -3.5, floor -5) - the dominant driver. |\n"
            "| `sack_epa` | numeric | EPA on non-fumble sacks. |\n"
            "| `pass_epa` | numeric | EPA on pass plays. |\n"
            "| `rush_epa` | numeric | EPA on the QB's own runs. |\n"
            "| `pen_epa` | numeric | EPA on the QB's plays that drew a flag. |\n"
            "| `era0..era3` | 0/1 | Rule era (cuts 2006 / 2013 / 2020). |\n"
        ),
        model=(
            "**Algorithm.** XGBoost regression (squared-error objective), **45 boosting "
            "rounds**, the shipped hyperparameters unchanged (no tuning on the holdout).\n\n"
            "**Evaluation.** A frozen out-of-sample holdout (2026 weeks 1-4) decides whether a "
            "retrain ships: it must beat the model it replaces, paired, with the 95% "
            "game-clustered bootstrap upper bound below zero. `train-qbr` writes no model "
            "otherwise, and the publisher refuses a model without a passing record for its "
            "exact bytes. Leave-one-season-out (LOSO) predictions over 2004-2025 feed the "
            "scatter figure (predicted vs ESPN raw QBR, y=x reference)."
        ),
        importance=(
            "`qbr_epa` dominates by gain, with `pass_epa` and `rush_epa` next. `rush_epa` "
            "had zero splits in the previous model, whose training rows never saw a QB run."
        ),
    ),
    "fourth_down": ModelNarrative(
        summary=(
            "The fourth-down yards model predicts the **distribution of yards gained** on a "
            "go-for-it (or third-down) attempt, which feeds the fourth-down decision surface "
            "(go / punt / field-goal expected-value comparison). From the gain distribution we "
            "derive P(first down) for any distance-to-go."
        ),
        recipe=(
            "A 6-feature XGBoost **multiclass softprob** over **76 classes** (integer gains "
            "-10..65), **157 rounds**. Lineage is the cfb4th model plus an added **ordinal CFB "
            "rule-era factor** `era` (0:&le;2006, 1:2007-13, 2:2014-17, 3:&ge;2018) that "
            "captures rule changes affecting conversion rates. Features: `down`, `distance`, "
            "`yards_to_goal`, `posteam_total`, `posteam_spread`, `era`. Notably **`era` is the "
            "4th-most-important feature by gain** — the rule-era signal matters."
        ),
        discussion=(
            "Calibration is evaluated by collapsing the 76-class gain distribution into "
            "**P(first down)** (sum of class probabilities for gains &ge; distance-to-go) and "
            "comparing to the empirical first-down rate. On 25,326 held-out third and fourth downs "
            "from 824 games of the 2026 regular season, the booster in the bundle has a "
            "**first-down calibration error of 0.0144** and a Brier score of 0.2055 "
            "(`models/fourth_down/fd_refit_r3.gate.json`). The report renders two figures: the first-down "
            "calibration scatter and the feature-importance bar chart (where `era` ranks 4th)."
        ),
        limitations=(
            "The label is `statYardage` — ESPN's recorded yards gained — which can disagree with "
            "official play-by-play on penalty-laden or laterals plays, adding label noise at the "
            "tails of the gain distribution. The model covers gains -10..65; rare plays outside "
            "that window are clipped. It predicts a *yardage* distribution, not the binary "
            "go/no-go decision itself — the decision EV is computed downstream by combining this "
            "distribution with the EP/WP surfaces."
        ),
        features=(
            "**6 features**; one row per scrimmage (3rd/4th-down) play. The label is the integer "
            "yards gained, shifted into 76 ordinal classes (-10..65).\n\n"
            "| Feature | Type | What it encodes |\n"
            "|---|---|---|\n"
            "| `down` | numeric | Current down (3 or 4). |\n"
            "| `distance` | numeric | Yards to go — the conversion threshold. |\n"
            "| `yards_to_goal` | numeric | Field position (compresses the gain distribution near "
            "the goal line). |\n"
            "| `posteam_total` | numeric | Possession-team game total (proxy for offensive "
            "quality / pace). |\n"
            "| `posteam_spread` | numeric | Possession-team spread (game-script context). |\n"
            "| `era` | ordinal | CFB rule era (0:&le;2006, 1:2007-13, 2:2014-17, 3:&ge;2018) — "
            "captures rule changes affecting conversion rates. **Ranks 4th by gain.** |\n"
        ),
        model=(
            "**Algorithm.** XGBoost, `objective=multi:softprob` over **76 classes** (integer "
            "gains -10..65), **157 boosting rounds**. Lineage is the cfb4th yards model plus an "
            "`era` rule-era factor. P(first down) for any distance-to-go is recovered by "
            "summing class probabilities for gains &ge; the distance.\n\n"
            "**Evaluation.** Calibration collapses the 76-class distribution into P(first down) "
            "and compares to the empirical conversion rate over the 2.2M-play corpus (a sampled "
            "subset for the figure). This is a fit/calibration check on the full corpus rather "
            "than a season-held-out LOSO pass.\n\n"
            "**Rule-era variant (adopted).** Switching the ordinal `era` factor to the one-hot "
            "dummies (`era0..era3`) materially improves out-of-fold first-down calibration — "
            "pooled LOSO cal-MAE **0.0035 → 0.0027**. Shipped side-by-side as `fd_model_era.ubj` "
            "(9 features, era one-hot replacing the ordinal factor)."
        ),
        importance=(
            "By XGBoost gain: `distance` leads (it *is* the conversion threshold), then "
            "`yards_to_goal` and the team total/spread context; **`era` ranks 4th** — confirming "
            "the rule-era signal is real, not decorative. The feature-importance bar chart is "
            "rendered alongside the calibration plot."
        ),
    ),
    "rb_eval": ModelNarrative(
        summary=(
            "The RB-evaluation (xREPA) model says how much **expected points added (EPA) a rush** a college "
            "rusher should gain **next season, if he then gets more than 100 rushes**. It starts from the average "
            "of his position (quarterback or not) and moves towards his own record, further the more he has "
            "rushed. Every rusher gets a number and an 80% range, a new one the position average. On seasons it "
            "had not seen it explains about 27% of the differences between single rushers, and most of that is "
            "quarterbacks against everyone else: among running backs and other rushers it explains about 5%. It is "
            "an **analytic artifact** used for player evaluation and is **not bundled into sdv-py** (it ships "
            "only here, with the model program)."
        ),
        recipe=(
            "No fitted model file, only a formula with five constants and two ranges. They were chosen on "
            "**2,019 rusher-seasons of more than 100 rushes, 2015-2025** (269 by quarterbacks), each weighted by "
            "its rushes, as the values with the least squared miss. The record behind an estimate counts all of "
            "the rusher's earlier seasons since 2014, however few his rushes. Kneel-downs and plays credited to "
            "the team are left out, and a rusher is ESPN's player id. "
            "`python -m cfb_model_build.rb_eval fit` recomputes the constants and the scores below."
        ),
        discussion=(
            "The test is walk forward: for each season from 2018 to 2025 every constant was chosen again on "
            "the seasons before it, and 1,413 single rusher-seasons were scored against the **position "
            "average** of those earlier seasons. R² is **0.27** against 0.22 for that average, and the typical "
            "miss (RMSE) is 0.119 EPA a rush against 0.123. The gain is small but not luck (the 95% interval of "
            "the gain in squared miss, resampling rushers, stays above zero). It held in seven of the eight seasons; in "
            "2025 the estimate was no better than the average. For quarterbacks alone R² is 0.07, for everyone "
            "else 0.05.\n\n"
            "The metrics table on this page scores every season from 2015 on with today's constants. 2015 to 2017 "
            "have short records, so its R² is a little lower.\n\n"
            "Until January 2027 the model was two splines on the last season of more than 100 rushes. It gave no "
            "number for a coming season and none for more than half of the rushers, it expected about 0.10 EPA "
            "a rush too little of quarterbacks, and its page led with an R² of group averages (0.93), which says "
            "nothing about single rushers. The `weighted_cal_error` and the calibration figure still compare "
            "groups. Metrics are emitted only when `xrepa_loso.parquet` is present (regenerate with "
            "`python -m cfb_model_build.rb_eval estimate`)."
        ),
        limitations=(
            "Read the range, not only the number: 80% of seasons land within 0.14 EPA a rush of the estimate, and "
            "within 0.20 for quarterbacks. Chance alone makes up about half of the differences between "
            "quarterbacks' seasons and 60% of everyone else's. Most running backs therefore get nearly the same "
            "number.\n\n"
            "The estimate assumes the rusher gets the ball. Those who ended with 21 to 100 rushes came in about "
            "0.06 below it, and those with 20 or fewer 0.17 below. It does not know who leaves college, so the "
            "file for the coming season also lists players who will not be there. It does not see transfers, the "
            "offensive line, scheme, opponent or recruiting rank, and it does not separate a quarterback's "
            "scrambles from designed runs: it estimates the *unadjusted* EPA."
        ),
        features=(
            "**3 features**; one row per rusher and season. The target is the rusher's `unadjusted_epa` in a season of "
            "more than 100 rushes.\n\n"
            "| Feature | Type | What it encodes |\n"
            "|---|---|---|\n"
            "| `record_epa` | number | The mean EPA a rush of all his earlier seasons, each season counting half as much as "
            "the one after it (a single play counts no less than -4.5). |\n"
            "| `record_rushes` | number | How many rushes stand behind it, discounted the same way. |\n"
            "| `is_qb` | true or false | Whether ESPN listed him as a quarterback on most rushes of his last season. |\n"
        ),
        model=(
            "**Formula.**\n\n"
            "`estimate = (record_epa x record_rushes + K x position mean) / (record_rushes + K)`\n\n"
            "| | K | position mean | 80% range |\n"
            "|---|---|---|---|\n"
            "| Quarterbacks | 200 | 0.219 | +/- 0.20 |\n"
            "| Everyone else | 350 | 0.042 | +/- 0.14 |\n\n"
            "**Files.** `rb_eval_next_season_<season>` holds the estimates for the season after the one it is named "
            "for (`next_epa`, `next_epa_low`, `next_epa_high`), for everyone who rushed in that season. "
            "`rb_eval_xrepa_loso_<season>` holds the same estimate for seasons already played (`exp_rb_epa`) "
            "beside what happened (`target`). The file keeps its old name, but each row uses the rusher's earlier "
            "seasons only.\n\n"
            "**Evaluation.** `player_r2` and `player_rmse` score single rusher-seasons, `position_average_*` the "
            "same rows with the position's mean of the other seasons, and the `qb_` and `non_qb_` rows each group "
            "against its own mean."
        ),
        importance=(
            "Position matters most: with no record a quarterback is expected to gain 0.18 EPA a rush more than "
            "another rusher. A record takes over slowly. A running back needs 350 rushes, a quarterback 200, before "
            "his own numbers count as much as the average: a back who gained 0.15 a rush on 200 rushes is "
            "expected to gain 0.08."
        ),
    ),
    "fg": ModelNarrative(
        summary=(
            "The field-goal model estimates the probability a placekick is **made**, given the "
            "kick distance and the rule era. The inputs are `yards_to_goal` (the kick distance is "
            "`yards_to_goal + 17`) and the one-hot era dummies. It is **bundled in sdv-py** and powers the field-goal branch "
            "of the fourth-down decision surface: the expected value of attempting a field goal is "
            "this make probability times three points."
        ),
        recipe=(
            "A **5-feature** XGBoost **binary:logistic** make-probability model over "
            "**44,835 attempts** (~73% make rate), **60 trees**, constrained so a longer kick is "
            "never likelier to be made (sdv-py #1632). Distance carries the model; the era dummies "
            "shift the curve's level. Leave-one-season-out Brier **0.17389** (logloss **0.5224**), "
            "calibration slope **0.98**, and a pooled, count-weighted 10-bin calibration error of "
            "**0.003** (the long-kick tail is off by more; see Limitations)."
        ),
        discussion=(
            "Metrics are pooled **leave-one-season-out (LOSO)** out-of-fold predictions over "
            "2004-2026. Pooled over 10 equal-count bins, the predicted make probabilities track "
            "the empirical rate (count-weighted calibration error **0.003**; over the metrics "
            "table's 0.05-wide bins, `weighted_cal_err`, it is **0.0059**); the thin long-kick "
            "tail is the exception (Limitations). On the same folds the constrained "
            "recipe is no worse than the unconstrained one it replaced (Brier **0.17389** vs "
            "**0.17395**). "
            "The calibration figure bins the predicted make probability into 0.05 buckets and "
            "plots it against the empirical make rate (point size = n, y=x reference); because the "
            "model is mostly distance, this doubles as the make-prob-vs-distance curve."
        ),
        limitations=(
            "The model sees only distance and the rule era — no kicker identity, no weather, no "
            "wind, no surface, no snap/hold quality. Long attempts are thin (149 of 44,835 are from "
            "58+ yards, 39 from 61+), so the curve is **flat from 61 yards** (0.16-0.20 before "
            "2021, 0.31 since; the 2026-12-01 fit was flat from 58 at 0.30-0.40, its "
            "`previous_booster` curve in `models/refit_checks/2026-12-12.json`) and should be "
            "read with caution there: in the current era it reads below what kickers made (61+ "
            "yards 0.31 against 0.39 observed, 18 kicks). It "
            "captures the league-average make curve, not a particular kicker's leg."
        ),
        features=(
            "**5 features**; one row per field-goal attempt. The binary label is `fg_made`.\n\n"
            "| Feature | Type | What it encodes |\n"
            "|---|---|---|\n"
            "| `yards_to_goal` | numeric | Field position of the snap; the kick distance is "
            "`yards_to_goal + 17`. Monotone-decreasing by constraint. |\n"
            "| `era0`..`era3` | one-hot | CFB rule era (<=2006, 2007-13, 2014-20, >=2021). |\n"
        ),
        model=(
            "**Algorithm.** XGBoost, `objective=binary:logistic`, `eval_metric=logloss`, "
            "**60 boosting rounds**, `max_depth=3`, `eta=0.1`, `subsample=0.8`, "
            "`min_child_weight=5`, `monotone_constraints={yards_to_goal: -1}` (2026-12-12 refit; "
            "the 2026-12-01 fit had `min_child_weight=30` and no constraint, and rose with "
            "distance at 33, 39, 44 and 49 yards in era0 and era1, 33, 39 and 44 in era2, and "
            "33, 44, 46, 49 and 56 in era3: `previous_booster.rises_by_era` in "
            "`models/refit_checks/2026-12-12.json`). The predicted probability is the make probability; the "
            "fourth-down FG expected value is `3 * P(make)`.\n\n"
            "**Evaluation.** Leave-one-season-out over 2004-2026 (44,835 attempts): train on the "
            "other seasons, predict the held-out one, pool the out-of-fold make probabilities. The "
            "pooled Brier is **0.17389** against **0.19503** for the base rate.\n\n"
            "**Rule-era variant (June 2026 study, PR #10).** Adding the one-hot era dummies "
            "(`era0..era3`) gave a small but consistent out-of-fold gain: pooled LOSO logloss "
            "**0.5258 → 0.5240** (`model_training/era_artifacts.py`; the retrain on the "
            "reprocessed corpus in `docs/models/era_model_refresh.md` read 0.5265 → 0.5247). "
            "Every FG fit shipped since carries the era dummies."
        ),
        importance=(
            "`yards_to_goal` carries **95.4%** of the published booster's total gain and "
            "`era3` 3.2% (xgboost `total_gain`); the era dummies shift the level. The "
            "interpretable view is the make-probability curve, which by constraint never rises "
            "as distance grows."
        ),
    ),
    "xpass": ModelNarrative(
        summary=(
            "The expected-pass model estimates the probability that a scrimmage play is a "
            "**dropback (pass)** given pre-snap game state — a measure of how *predictable* an "
            "offense's tendency is in a given situation. It is the CFB analogue of the nflfastR "
            "xpass surface, where **`pass_oe = 100 * (pass - xpass)`** is the pass-rate over "
            "expected: positive when an offense passes more than situation-average."
        ),
        recipe=(
            "A **7-feature** XGBoost **binary:logistic** dropback-probability model over "
            "**2.0M scrimmage plays** (2,012,943 rows), **150 trees**. Features are the pre-snap "
            "situation: `down`, `distance`, `yards_to_goal`, `pos_score_diff`, `TimeSecsRem`, "
            "`era`, `period`. **Distance leads** by gain (882), then down (651) — down/distance is the backbone of "
            "play-calling tendency. LOSO weighted calibration error is **0.0072**."
        ),
        discussion=(
            "Metrics are pooled **leave-one-season-out (LOSO)** out-of-fold predictions over "
            "2004-2026. The pooled **weighted calibration error is 0.0072** — predicted P(pass) "
            "tracks the empirical pass rate tightly across the probability range. The calibration "
            "figure **facets by down** (the xPass analogue of the WP quarter facets), so you can "
            "confirm calibration holds on each down — including the obvious-passing-down tails "
            "where tendency is most lopsided. `pass_oe` (pass minus xpass) is the actionable "
            "residual built on top of this surface."
        ),
        limitations=(
            "xPass is a **pre-snap** quantity: it sees down/distance/score/clock/era but **no "
            "personnel, formation, motion, or no-huddle signal**, so it captures the "
            "situation-explainable part of tendency only. Two offenses in identical game state get "
            "the same xpass; the *team* tendency lives in `pass_oe`, not in xpass itself. `era` "
            "contributes the least (gain 27) — it is a coarse rule-era level shift, not a strong "
            "driver."
        ),
        features=(
            "**7 features**, all pre-snap; one row per scrimmage play. The binary label is "
            "`is_pass` (dropback).\n\n"
            "| Feature | Type | What it encodes |\n"
            "|---|---|---|\n"
            "| `down` | numeric | Current down — second by gain (651). |\n"
            "| `distance` | numeric | Yards to go — **the top tendency driver** by gain (882); long-distance ⇒ pass. |\n"
            "| `period` | numeric | Quarter (gain 388); late-game script shifts tendency. |\n"
            "| `pos_score_diff` | numeric | Possession-team score differential (gain 277); trailing "
            "teams pass. |\n"
            "| `TimeSecsRem` | numeric | Seconds remaining in the half (gain 214). |\n"
            "| `yards_to_goal` | numeric | Field position (gain 173); red-zone/own-territory "
            "tendency. |\n"
            "| `era` | ordinal | CFB rule era (gain 27); a coarse level shift in pass rate. |\n"
        ),
        model=(
            "**Algorithm.** XGBoost, `objective=binary:logistic`, `eval_metric=logloss`, "
            "**150 boosting rounds**, `max_depth=5`, `eta=0.1`, `subsample=0.8`, "
            "`colsample_bytree=0.8`, `min_child_weight=20`. The predicted probability is "
            "`xpass`; **`pass_oe = 100 * (pass - xpass)`** is the pass-rate-over-expected "
            "residual.\n\n"
            "**Evaluation.** Leave-one-season-out over 2004-2026 (2.0M plays): train on the other "
            "seasons, predict the held-out one, pool the out-of-fold probabilities. Pooled "
            "weighted calibration error **0.0072**; the calibration figure facets by down."
        ),
        importance=(
            "By XGBoost gain: **`distance` (882) > `down` (651) > `period` (388) > "
            "`pos_score_diff` (277) > `TimeSecsRem` (214) > `yards_to_goal` (173) > `era` (27)**. "
            "Down/distance carries the model — exactly the situational backbone of play-calling "
            "tendency — with score/clock/field-position refining it and the rule-era contributing "
            "a small level shift."
        ),
    ),
    "two_pt": ModelNarrative(
        summary=(
            "The two-point-conversion model estimates the probability a two-point attempt "
            "**succeeds**, given game context. It powers the **go-for-2 vs. extra-point** decision "
            "(`add_2pt_probs`): the model's success probability times two points is compared "
            "against the extra-point expected value, using sdv-py's fixed XP make rate **0.9851** "
            "(`_XP_MAKE_PROB`; the 2025 empirical CFB rate is 0.985)."
        ),
        recipe=(
            "A **3-feature** XGBoost **binary:logistic** success-probability model over "
            "**3,560 tries**, **25 trees**, a **42.5% base rate**. The rows are 3,560 of the 3,603 "
            "tries sdv-py flags `two_point_attempt` (3,349 folded into an offensive touchdown row, 99 on their "
            "own row, 112 after a defensive touchdown, seen from the trying team; sdv-py #1634), "
            "labelled from the scoreboard (touchdown and two = made). Features are game-context "
            "only: `posteam_spread`, `posteam_total` and `pos_score_diff`, the margin after the "
            "touchdown. Leave-one-season-out its Brier is **0.2437** against the base rate's "
            "**0.2445**, and it is calibrated in level (slope **0.93**, mean **0.424** against "
            "**0.425** observed)."
        ),
        discussion=(
            "Metrics are pooled **leave-one-season-out (LOSO)** out-of-fold predictions. The "
            "previous fit learned only from the 1,960 rows ESPN's `pointAfterAttempt` labels, "
            "which skip most 2014-20 tries and the bare \"(Two-Point Conversion failed)\" rows, "
            "so it read **48.9%** success against the true **42.9%**, and it was fit on the margin "
            "before the touchdown but scored on the margin after it. Served that way it averaged "
            "**0.50** and scored a Brier of **0.2506**, worse than a coin flip. Game context "
            "explains little of a try's outcome (LOSO AUC **0.53**), so the surface stays close "
            "to the base rate: its 5th-95th percentile spread is **0.36-0.47**. On the same "
            "season folds, fitting on all 3,560 rows ties fitting on the 3,349 offensive "
            "touchdown rows alone, scored on those offensive touchdown rows, the ones the "
            "decision is scored on."
        ),
        limitations=(
            "Conversion rates move from season to season (**36%** in 2015, **46%** in 2026) "
            "more than this model explains, and it has no era or season term: an era variant "
            "(with looser settings) did worse out of season, and a season trend only tied while "
            "extrapolating past the last season. It has **no play-call, personnel or defensive** "
            "inputs. ESPN's "
            "2004-13 touchdown rows rarely carry the try, so 3,448 of the 3,560 rows are 2014-26 "
            "(98 more are 2004's own-row tries) and 2005-13 are scored by extrapolation. The "
            "go-for-2 vs. XP decision it feeds is driven mostly by the ~43% level against the "
            "0.9851 XP make rate. Overtime tries are in the rows. The 211 tries on an own row (99) "
            "or after a defensive touchdown (112) are overpredicted: "
            "leave-one-season-out they average **0.429** against **0.360** made, a calibration "
            "error of **0.099** (`two_pt_same_folds.other_rows` in "
            "`models/refit_checks/2026-12-12.json`). The decision is scored on offensive touchdown rows."
        ),
        features=(
            "**3 features**; one row per two-point try. The binary "
            "label is `two_point_success`.\n\n"
            "| Feature | Type | What it encodes |\n"
            "|---|---|---|\n"
            "| `posteam_spread` | numeric | Possession-team pregame spread (team-strength proxy). |\n"
            "| `posteam_total` | numeric | Possession-team implied points (offensive-quality proxy). |\n"
            "| `pos_score_diff` | numeric | Trying team's margin after the touchdown, before "
            "the try. |\n"
        ),
        model=(
            "**Algorithm.** XGBoost, `objective=binary:logistic`, `eval_metric=logloss`, "
            "**25 boosting rounds**, `max_depth=2`, `eta=0.05`, `subsample=0.9`, "
            "`min_child_weight=40`: a shallow fit for a 3,560-row target.\n\n"
            "**Evaluation.** Leave-one-season-out, pooled out-of-fold, gated by "
            "`two_pt_gate.py` against the base rate and the model it replaced (season-clustered "
            "bootstrap of the Brier gap; the record ships as `two_pt_model.gate.json`). It feeds "
            "the go-for-2 vs. XP decision against sdv-py's fixed XP make rate **0.9851**."
        ),
        importance=(
            "By XGBoost total gain `posteam_total` leads (47%), then `pos_score_diff` (44%) and "
            "`posteam_spread` (10%). No feature moves the prediction far from the base rate."
        ),
    ),
    "pregame_wp": ModelNarrative(
        summary=(
            "The pregame Win Probability model (Track 4, the **Five Factors** surface) forecasts "
            "a matchup's outcome from a single composite team-quality signal. It regresses the "
            "**Five-Factors rating differential** (`5FRDiff` — the gap between the two teams' "
            "composite of efficiency, explosiveness, field position, finishing drives, and "
            "turnovers) onto the realized game point margin (`PtsDiff`), then converts the "
            "predicted margin to a win probability via a Gaussian transform. It is the pregame "
            "analogue of the in-game WP heads: no game state, just team strength."
        ),
        recipe=(
            "An XGBoost **regression** (`5FRDiff` → `PtsDiff`), **10 trees**, fit on **37,774 "
            "team-game box scores (2005-2025)** built from CFBD play/drive data via the "
            "5-factor box-score pipeline. The predicted point margin is mapped to a win "
            "probability with the Gaussian transform **`WP = Phi(pred_PtsDiff / std)`** "
            "(`mu = 0`, `std = 16.46`, stored in the card). A single composite factor explains "
            "**R² 0.535** of margin variance — over half — and the resulting WP carries a LOSO "
            "weighted calibration error of just **0.0115**. It is a Track-4 **analytic artifact** "
            "and is **not bundled into sdv-py**."
        ),
        discussion=(
            "Metrics are pooled **leave-one-season-out (LOSO)** out-of-fold predictions over "
            "2005-2025, so they are honest out-of-sample. The single `5FRDiff` feature recovers "
            "**PtsDiff R² 0.535** — one composite rating explains ~54% of point-margin variance — "
            "and the Gaussian-transformed win probability is well-calibrated: **WP weighted "
            "calibration error 0.0115**, **Brier 0.1698** against a **0.500 win base rate**. The "
            "single-panel calibration figure bins predicted pregame WP into 0.05 buckets and plots "
            "it against the empirical win rate (point size = n, y=x reference). In application the "
            "model is fed a team's *recent-average* 5FR to forecast a future opponent; the fitted "
            "object itself is the same-game `5FRDiff` → `PtsDiff` relationship."
        ),
        limitations=(
            "The model rests on a **single composite feature**, so it cannot resolve matchup "
            "detail beyond the rating gap — it is a strong baseline, not a play-level forecaster. "
            "The fit is **explanatory** (same-game `5FRDiff` vs same-game margin); the *pregame* "
            "use applies a team's **recent-average** 5FR to a future game, which shifts the "
            "distribution the fit never saw, so live forecasts are looser than the in-sample R² "
            "suggests. The 5FR inputs are **CFBD-sourced**, so coverage is **FBS-only**. Because "
            "it is a Track-4 analytic artifact, it ships only here with the model program and is "
            "**not bundled into sdv-py**."
        ),
        features=(
            "**1 feature**; one row per team-game box score. The regression target is `PtsDiff` "
            "(game point margin); the win label `win` is used only for the WP calibration.\n\n"
            "| Feature | Type | What it encodes |\n"
            "|---|---|---|\n"
            "| `5FRDiff` | numeric | The difference between the two teams' **Five-Factors** "
            "composite rating — efficiency, explosiveness, field position, finishing drives, and "
            "turnovers rolled into one number. The **only** input: a single team-quality gap. |\n"
        ),
        model=(
            "**Algorithm.** XGBoost **regression** (squared-error objective), **10 boosting "
            "rounds**, mapping `5FRDiff` → `PtsDiff` (game point margin). The point-margin "
            "prediction is converted to a win probability with the Gaussian transform "
            "**`WP = Phi(pred_PtsDiff / std)`**, `mu = 0`, `std = 16.46` (both stored in the model "
            "card). Trained on **37,774 team-game box scores (2005-2025)**.\n\n"
            "**Evaluation.** Leave-one-season-out over 2005-2025: train on the other seasons, "
            "predict the held-out one, pool the out-of-fold values. The point-margin fit reaches "
            "**R² 0.535**, and the Gaussian-transformed win probability has a **weighted "
            "calibration error of 0.0115** (Brier 0.1698, win base rate 0.500) — the single-panel "
            "calibration figure plots binned predicted pregame WP against the empirical win rate."
        ),
        importance=(
            "There is a single feature, so importance is trivial: `5FRDiff` carries 100% of the "
            "signal. The interpretable view is the near-linear `5FRDiff` → `PtsDiff` response (and "
            "the monotone WP curve it induces through the Gaussian transform) — a ~16.5-point "
            "margin standard deviation means a one-rating-point edge moves the win probability "
            "only modestly, which is why even an R² of 0.54 leaves substantial game-to-game noise."
        ),
    ),
}
