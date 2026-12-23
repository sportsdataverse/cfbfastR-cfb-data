# model_training fixtures

- `xgb_{ep_model,wp_spread_model,wp_naive_model}.ubj` — May-2021 R-trained reference models
  (gp-cfb-raw-keepers), converted from binary `.model` via xgboost 3.0 (binary format is
  unreadable in xgboost >=3.1). EP=8-feat/7-class; WP spread=10-feat; WP naive=9-feat.
  **Stage-1 parity references only** (divergent lineage; NOT the shipped models).
- `fd_model.ubj` — synthetic 3-round structural fixture (5-feat / 76-class / `multi:softprob`).
  Trained on random data to verify the feature contract; the full production model is trained
  on the CFB backfill by the `train-fd` CLI. cfb4th's internal `fd_model` uses an old xgboost
  binary format incompatible with xgboost ≥3.1, so a synthetic fixture is committed instead.
- `{epa,wpa}-model-test-items.json` — cfbscrapR-lineage reference plays from akeaswaran/cfb-pbp-analysis.
  `wpa-*` is in the shipped 13-feat WP contract (near-parity WP oracle); `epa-*` is 16-feat-lineage
  (ballpark EPA only). Sanity checks, not exact shipped-parity oracles.
- `published_cards/*.card.json` — byte copies of the seven `cfb_model_artifacts` cards as
  published 2026-08-02, BEFORE `rebuild-cards` added `era_contract` (#71). They are the
  pre-image `test_rebuild_cards.py` pins `BUNDLE_MODELS` and the provenance-carry invariant
  against. Identical to the copies committed at
  `sportsdataverse-py/sportsdataverse/cfb/models/*.card.json`. Do not regenerate: their whole
  value is being the un-rebuilt state.
- `qbr_week_2024_w1_sample.json` — the first 3 items (plus envelope, `count` set to 3) of
  a real ESPN core payload,
  `seasons/2024/types/2/weeks/1/qbr/10000?limit=1000`, trimmed from
  `cfbfastR-cfb-raw/tests/fixtures/qbr_endpoint_sample.json` (captured 2026-07-17). Game
  ids 401628460 / 401632062 / 401643776, raw QBR 65.613 / 94.469 / 85.816. It pins
  `qbr_labels.parse_week`.
- `fourth_down_plays.csv` — 96 real fourth downs from the `espn_cfb_pbp` release
  (`play_by_play_{2005,2010,2018,2024}.parquet`, assets updated 2026-12-14, read 2026-12-23), one season per
  rule era. Three plays per season, sampled with a fixed seed, from each `situation`: first half receiving /
  kicking off after halftime / at the goal line, third quarter, last 78 seconds trailing / leading, last snap
  within 8 points, overtime. Columns are the 15 `get_go_wp` state inputs, unchanged, plus the ESPN ids; there is
  no expected value in the file, because `test_fourth_down_decision.py` scores the plays with
  sportsdataverse-py's own `get_go_wp` as the oracle.
