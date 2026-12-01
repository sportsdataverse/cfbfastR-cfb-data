# Scored model-PBP (`espn_cfb_model_pbp`)

*Hand-authored (not produced by `cfb_model_reports`; kept current manually).*

## Overview

`model_pbp_{season}.parquet` (one asset per season on `espn_cfb_model_pbp`, with
`.rds` and `.csv.gz` beside it; `sportsdataverse.cfb.load_cfb_model_pbp`) is the integration
surface: each season's play-by-play scored with the shipped model suite — EP + class probabilities,
WP (spread + naive), CPOE inputs, and the decision surfaces — one row per
play. Downstream consumers (ratings, higher models, external users) read this
instead of re-scoring 2.2M plays themselves.

## Construction

`python -m cfb_model_build.cfb_model_pbp.seasons` builds one season from that season's
`cfbfastR-cfb-raw` finals inside the per-season data build (`scripts/daily_cfb_processor.sh`),
so the scored frame tracks the current data and, through the finals, the engine's models. A season
whose frame did not change (apart from `scored_date`) is not rewritten or republished. The parquet
is committed under `cfb/model_pbp/`; parquet, rds and csv.gz go to the release.

The models' training frame is published the same way as `cfb_pbp_train_{season}`: the season's
slice of the stage-10 corpus (`pbp_full.parquet`), cut by `cfb_model_pipeline.yml` right after
`ingest`. It is never rebuilt per season, because `ingest.add_weights` scales the sample weights
over the whole corpus. The CP model used for CPOE is
promoted inside the CPOE stage (see [cpoe.md](cpoe.md)).

**Athlete columns (additive, 2026-09-01).** Beside `passer_player_name` the frame now
carries `passer_player_id`, `rusher_player_name`, `rusher_player_id`,
`receiver_player_name`, `receiver_player_id` — the ESPN athlete ids sdv-py's
participants module emits and every final.json already carried (the builder used to
drop them). Ids are `Int64`, null where ESPN tagged no participant. Measured in `pbp_full` 2025: a
passer id on 42.2% of all plays vs a passer name on 43.1% (id/name 0.979); rusher 43.4% vs
44.3% (0.980); receiver 37.6% vs 38.7% (0.972) — the 2–3% residue is regex-fallback names
that carry no ESPN id. Before 2005 ESPN ships no passer ids (2004: 0.0% vs names 37.0%).
The build refuses (`check_athlete_ids`) when the newest season ≥ 2005 falls below 0.9 on
any role, so a dropped key can never publish an all-null id column. They key headshots (`https://a.espncdn.com/i/headshots/college-football/players/full/{id}.png`)
and stop same-name passers from merging in leader tables.

## Evaluation

The frame inherits its models' LOSO evaluations (see the per-model reports:
[ep.md](ep.md), [wp_spread.md](wp_spread.md), [cpoe.md](cpoe.md), …); its own
correctness check is the parity/identity suite in the pbp build (EPA sums,
half-boundary resets) plus the R↔Python parity gates in this repo.

## Reproducibility

`scripts/cfb_models.sh 10`; published to `espn_cfb_model_pbp` by stage 60.

## Avenues for improvement & open issues

- **Column-stability contract** — downstream consumers would benefit from a
  schema-versioned guarantee on the scored frame (the loader-schema gate
  covers the release; an in-repo schema doc would close the loop).
- **Known issue:** the frame is only as current as the last cron run against
  the last promoted models; a model promotion without a republish leaves a
  window where the frame carries the previous suite's scores.
