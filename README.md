# cfbfastR-cfb-data

Analysis-ready college-football datasets, **reshaped** from the per-game enriched `final`
JSON in [`cfbfastR-cfb-raw`](https://github.com/sportsdataverse/cfbfastR-cfb-raw). The
heavy lifting (EPA/WPA/QBR, advanced box score) already happened in Python in the `-raw`
repo — this repo does **no re-enrichment**, only rectangularization into parquet/csv/rds.


## Pipeline diagrams

```mermaid
graph LR;
    A[cfbfastR-cfb-raw final JSON] --> B[cfbfastR-cfb-data];
    B --> T1[cfb_model_artifacts];
    B --> T2[espn_cfb_model_pbp];
    B --> T3[cfb_ratings];
    B --> T4[cfb_recruiting_proj];
    B --> T5[espn_cfb_* dataset tags];
```

```mermaid
flowchart TB;
    subgraph DATA[dataset stages];
        direction TB;
        S1[python/espn_cfb_01_pbp_creation.py ... 15_team_summaries_creation.py] --> S2[python/espn_cfb_20_adv_team_creation.py ... 29_adv_specialists_creation.py];
    end;
    subgraph MODELS[model stages - scripts/cfb_models.sh];
        direction TB;
        M1[python/cfb_model_10_pbp_creation.py] --> M2[python/cfb_model_30_train_creation.py];
        M2 --> M3[python/cfb_model_31_cpoe_creation.py];
        M2 --> M4[python/cfb_model_32_pregame_wp_creation.py];
        M2 --> M5[python/cfb_model_33_rb_eval_creation.py];
        M3 --> M6[python/cfb_model_60_publish_creation.py];
        M6 --> M7[python/cfb_model_70_reports_creation.py];
    end;
    DATA --> MODELS;
```

## What it produces

Per compiled season, one table per dataset (see **[DATASETS.md](DATASETS.md)** for the full
`col_name | col_type | col_description` data dictionary — 19 datasets, ~928 columns):

| dataset | tag | grain |
|---|---|---|
| play_by_play | `espn_cfb_pbp` | one row per play (~380 enriched cols) |
| team_box / player_box | `espn_cfb_team_box` / `espn_cfb_player_box` | ESPN box scores |
| adv_team / adv_passing / adv_rushing / adv_receiving / adv_defensive / adv_turnover / adv_drives / adv_situational | `espn_cfb_adv_*` | advanced box (EPA/success/explosiveness) |
| play_participants | `espn_cfb_play_participants` | per-play participants |
| drives | `espn_cfb_drives` | drive-level |
| game_rosters | `espn_cfb_game_rosters` | per-game rosters (one row per athlete per game) |
| rosters | `espn_cfb_rosters` | season rosters (ESPN-derived, deduped from game_rosters) |
| betting | `espn_cfb_betting` | resolved odds/lines |
| schedules | `espn_cfb_schedules` | game meta |
| linescores | `espn_cfb_linescores` | per-quarter (recent) |
| power_index | `espn_cfb_power_index` | FPI (recent) |
| injuries | `espn_cfb_injuries` | injury reports |

Each dataset is committed in-repo under `cfb/{dataset}/{parquet,rds,csv}/` **and** published
to `sportsdataverse/sportsdataverse-data` releases under its `espn_cfb_*` tag.

> **`load_cfb_pbp()` cutover:** `cfbfastR::load_cfb_pbp()` currently reads the *legacy*
> `cfbfastR_cfb_pbp` release. This pipeline publishes to `espn_cfb_pbp` for now (legacy data
> untouched); a later cutover repoints the loader or promotes the assets.

## Usage

```sh
Rscript R/espn_cfb_01_pbp_creation.R -s 2024 -e 2024     # one dataset, one season
bash scripts/daily_cfb_R_processor.sh -s 2024 -e 2024    # all datasets, season range
Rscript R/releases_init.R                                # one-time: create release tags
```

### Recruiting datasets (backfill / manual)

`scripts/10_build_recruiting.sh` builds `cfb_recruits`, `cfb_team_talent`,
`cfb_returning_production` and `cfb_team_portal`. The daily processor already builds the current
season; this script is the **backfill** entry point, and it carries each
dataset's measured floor so a below-floor request is clamped rather than
silently producing a thinner number:

| dataset | floor | why |
|---|---|---|
| `cfb_recruits` | 2002 | 247 composite ratings collapse before then (2001: 52% rated on page 1, 0% by page 4) |
| `cfb_team_talent` | 2005 | 2002 + the 4-class window |
| `cfb_returning_production` | 2005 | needs the season S-1 ESPN player box, which floors at 2004 |
| `cfb_team_portal` | 2015 | needs two full ESPN rosters in a row, and 2014 is the first full one |

The floors are what this script builds. `cfb_team_talent` and
`cfb_returning_production` are also published for 2004, built separately; use
those files with care:

- 2004 talent runs low, because few of the 2001 class were rated (mean composite
  598, against 691 in 2005).
- 2004 returning production covers offense only: 2003 production was read from
  play-by-play (`python/cfb_data_build/build_production_2003.py`), `def_returning`
  is null for every team, and `overall_returning` equals `off_returning`.

```sh
bash scripts/10_build_recruiting.sh                                   # all four, floor..current
bash scripts/10_build_recruiting.sh --publish                         # + upload to the release tags
bash scripts/10_build_recruiting.sh --dataset team_talent --start 2020 --end 2024
```

`recruits` and `team_talent` read the raw 247 store from `cfbfastR-cfb-raw`
(`CFB_RAW_ROOT`, default `../cfbfastR-cfb-raw`); `returning_production` reads
the ESPN player box and needs no store.

The betting builders (`python/betting/`, run as `cd python && uv run python -m betting.<module>`) find their
sibling checkouts beside this repo on both the Windows (`cfbfastR-dev/`) and droplet (`/mnt/sdv_repos/`)
layouts. Override with `CFB_RAW_ROOT` (cfbfastR-cfb-raw) and `CFBFASTR_DATA_ROOT` (cfbfastR-data, the line
archive); a missing root raises naming the variable.

## Automation

Triggered by a `repository_dispatch` from `cfbfastR-cfb-raw` on every push (the commit
message carries `Start:/End:` years), plus a cron over the CFB calendar (offset after
`-raw`) and manual `workflow_dispatch`. See `.github/workflows/daily_cfb.yml`.

`cfb_fpi_weekly` runs on its OWN in-season schedule
(`.github/workflows/cfb_fpi_weekly.yml` -> `scripts/cfb_fpi_weekly.sh`, stage 13) rather
than inside the daily driver. Every other dataset here is rebuildable from the raw store
whenever the daily job recovers; this one is not -- ESPN overwrites the week-1 slot with a
late-season computation, so an as-of-week-N rating exists only in a capture taken during
week N. A run that finds no new week is a clean no-op.

## Architecture

`-raw` (Python/uv): scrape ESPN → enrich → `cfb/json/final/{id}.json`.
`-data` (this repo, R): read `final` JSON over HTTP → reshape each block → parquet/csv/rds →
piggyback release. Reshape functions are pure and unit-tested offline against a committed
fixture (`tests/testthat/`).

## Automation & status

<!-- BEGIN GENERATED: status -->

| workflow | schedule | last run |
|---|---|---|
| [![cfb_fpi_weekly.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_fpi_weekly.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_fpi_weekly.yml) | daily 14:00 UTC in Aug; daily 14:00 UTC in Sep-Nov; daily 14:00 UTC in Dec; days 1-25 14:00 UTC in Jan | never run |
| [![cfb_model_pipeline.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_model_pipeline.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_model_pipeline.yml) | day 5 06:00 UTC in Feb | 2026-07-30 |
| [![cfb_playoff_figures.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_playoff_figures.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_playoff_figures.yml) | on dispatch | never run |
| [![cfb_postweek.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_postweek.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_postweek.yml) | Mondays 15:00 UTC in Aug-Dec | 2026-08-24 |
| [![cfb_previews.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_previews.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_previews.yml) | Saturdays 14:00 UTC in Sep-Nov; weekdays 22:00 UTC in Sep-Nov; daily 14:00 UTC in Dec; days 1-20 14:00 UTC in Jan | never run |
| [![cfb_ratings_cron.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_ratings_cron.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_ratings_cron.yml) | on dispatch | 2026-08-27 |
| [![cfb_recruiting_proj_cron.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_recruiting_proj_cron.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_recruiting_proj_cron.yml) | day 5 12:00 UTC in Dec; day 5 12:00 UTC in Jan-Aug | 2026-08-05 |
| [![daily_cfb.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/daily_cfb.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/daily_cfb.yml) | daily 11:00 UTC in Aug; daily 11:00 UTC in Sep-Nov; daily 11:00 UTC in Dec; days 1-25 11:00 UTC in Jan | 2026-08-27 |
| [![orphan_scripts.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/orphan_scripts.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/orphan_scripts.yml) | on push / PR / dispatch | 2026-08-28 |
| [![tests.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/tests.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/tests.yml) | on PR / push / dispatch | 2026-08-28 |

| release tag | assets | size | last publish |
|---|---:|---:|---|
| [`cfb_crosswalk`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_crosswalk) | 26 | 1.8 MB | 2026-06-13 |
| [`cfb_fpi_weekly`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_fpi_weekly) | 63 | 18.4 MB | 2026-08-01 |
| [`cfb_model_artifacts`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_model_artifacts) | 19 | 27.6 MB | 2026-08-27 |
| [`cfb_ratings`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_ratings) | 67 | 1.0 MB | 2026-08-27 |
| [`cfb_ratings_weekly`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_ratings_weekly) | 66 | 12.7 MB | 2026-08-06 |
| [`cfb_recruiting_proj`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_recruiting_proj) | 11 | 0.1 MB | 2026-08-06 |
| [`cfb_recruits`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_recruits) | 25 | 1.5 MB | 2026-08-19 |
| [`cfb_returning_production`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_returning_production) | 21 | 0.1 MB | 2026-08-06 |
| [`cfb_schedules`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_schedules) | 78 | 4.3 MB | 2026-08-27 |
| [`cfb_team_info`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_info) | 52 | 5.0 MB | 2026-08-27 |
| [`cfb_team_summaries_weekly`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_summaries_weekly) | 66 | 231.0 MB | 2026-08-06 |
| [`cfb_team_talent`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_talent) | 22 | 0.2 MB | 2026-08-19 |
| [`espn_cfb_adv_defensive`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_defensive) | 66 | 6.6 MB | 2026-08-03 |
| [`espn_cfb_adv_defensive_players`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_defensive_players) | 66 | 13.3 MB | 2026-08-03 |
| [`espn_cfb_adv_drives`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_drives) | 66 | 6.0 MB | 2026-08-03 |
| [`espn_cfb_adv_passing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_passing) | 66 | 23.3 MB | 2026-08-03 |
| [`espn_cfb_adv_receiving`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_receiving) | 66 | 46.2 MB | 2026-08-03 |
| [`espn_cfb_adv_rushing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_rushing) | 66 | 25.3 MB | 2026-08-03 |
| [`espn_cfb_adv_situational`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_situational) | 66 | 27.4 MB | 2026-08-03 |
| [`espn_cfb_adv_specialists`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_specialists) | 66 | 14.9 MB | 2026-08-03 |
| [`espn_cfb_adv_team`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_team) | 66 | 29.0 MB | 2026-08-03 |
| [`espn_cfb_adv_team_gamelog`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_team_gamelog) | 66 | 31.3 MB | 2026-08-01 |
| [`espn_cfb_adv_turnover`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_turnover) | 66 | 5.0 MB | 2026-08-03 |
| [`espn_cfb_betting`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_betting) | 48 | 0.3 MB | 2026-08-27 |
| [`espn_cfb_drives`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_drives) | 45 | 23.0 MB | 2026-07-18 |
| [`espn_cfb_game_rosters`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_game_rosters) | 45 | 406.8 MB | 2026-07-18 |
| [`espn_cfb_injuries`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_injuries) | 0 | 0.0 MB | — |
| [`espn_cfb_linescores`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_linescores) | 44 | 0.8 MB | 2026-07-18 |
| [`espn_cfb_model_artifacts`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_model_artifacts) | 22 | 27.5 MB | 2026-06-23 |
| [`espn_cfb_model_pbp`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_model_pbp) | 47 | 1,163.3 MB | 2026-07-12 |
| [`espn_cfb_passing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_passing) | 66 | 5.2 MB | 2026-08-06 |
| [`espn_cfb_pbp`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) | 70 | 12,088.7 MB | 2026-08-03 |
| [`espn_cfb_percentiles`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_percentiles) | 66 | 1.8 MB | 2026-08-06 |
| [`espn_cfb_play_participants`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_play_participants) | 25 | 85.6 MB | 2026-07-18 |
| [`espn_cfb_player_box`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_player_box) | 45 | 27.3 MB | 2026-07-18 |
| [`espn_cfb_player_boxscores`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_player_boxscores) | 0 | 0.0 MB | — |
| [`espn_cfb_power_index`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_power_index) | 47 | 1.8 MB | 2026-08-27 |
| [`espn_cfb_receiving`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_receiving) | 66 | 13.6 MB | 2026-08-06 |
| [`espn_cfb_rosters`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_rosters) | 70 | 115.0 MB | 2026-08-27 |
| [`espn_cfb_rushing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_rushing) | 66 | 9.0 MB | 2026-08-06 |
| [`espn_cfb_schedules`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_schedules) | 48 | 1.4 MB | 2026-08-27 |
| [`espn_cfb_team_box`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_team_box) | 48 | 2.3 MB | 2026-08-27 |
| [`espn_cfb_team_boxscores`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_team_boxscores) | 0 | 0.0 MB | — |
| [`espn_cfb_team_summaries`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_team_summaries) | 66 | 21.8 MB | 2026-08-06 |
| [`espn_cfb_teams`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_teams) | 78 | 14.3 MB | 2026-08-27 |

<!-- END GENERATED: status -->

## Reports & explainers

<!-- BEGIN GENERATED: reports -->

| Report | What it is | Last updated |
|---|---|---|
| [Model registry](models/REGISTRY.md) | model | artifact | gates | retrain, one row per published model | 2026-08-28 |
| [Model reports & cards](docs/models/) | 17 files, one per item | 2026-09-01 |

<!-- END GENERATED: reports -->

## Consumers

The packages that read what this repo produces:

- **R:** [cfbfastR](https://cfbfastR.sportsdataverse.org) — docs at <https://cfbfastR.sportsdataverse.org>
- **Python:** [`sportsdataverse.cfb`](https://github.com/sportsdataverse/sportsdataverse-py) — docs at <https://py.sportsdataverse.org>

## Stage inventory

Every numbered pipeline stage in `python/` (auto-listed; run subsets with the `scripts/*.sh` drivers by number or name):

- `python/cfb_model_10_pbp_creation.py`
- `python/cfb_model_30_train_creation.py`
- `python/cfb_model_31_cpoe_creation.py`
- `python/cfb_model_32_pregame_wp_creation.py`
- `python/cfb_model_33_rb_eval_creation.py`
- `python/cfb_model_34_higher_models_creation.py`
- `python/cfb_model_35_matchup_creation.py`
- `python/cfb_model_60_publish_creation.py`
- `python/cfb_model_70_reports_creation.py`
- `python/espn_cfb_01_pbp_creation.py`
- `python/espn_cfb_02_team_box_creation.py`
- `python/espn_cfb_03_player_box_creation.py`
- `python/espn_cfb_04_adv_box_creation.py`
- `python/espn_cfb_05_play_participants_creation.py`
- `python/espn_cfb_06_drives_creation.py`
- `python/espn_cfb_07_game_rosters_creation.py`
- `python/espn_cfb_08_rosters_creation.py`
- `python/espn_cfb_09_betting_creation.py`
- `python/espn_cfb_10_schedules_creation.py`
- `python/espn_cfb_11_linescores_creation.py`
- `python/espn_cfb_12_power_index_creation.py`
- `python/espn_cfb_13_fpi_weekly_creation.py`
- `python/espn_cfb_14_injuries_creation.py`
- `python/espn_cfb_15_team_summaries_creation.py`
- `python/espn_cfb_20_adv_team_creation.py`
- `python/espn_cfb_21_adv_passing_creation.py`
- `python/espn_cfb_22_adv_rushing_creation.py`
- `python/espn_cfb_23_adv_receiving_creation.py`
- `python/espn_cfb_24_adv_defensive_creation.py`
- `python/espn_cfb_25_adv_turnover_creation.py`
- `python/espn_cfb_26_adv_drives_creation.py`
- `python/espn_cfb_27_adv_situational_creation.py`
- `python/espn_cfb_28_adv_defensive_players_creation.py`
- `python/espn_cfb_29_adv_specialists_creation.py`
- `python/espn_cfb_30_adv_player_usage_creation.py`
- `python/espn_cfb_31_adv_position_group_usage_creation.py`
- `python/espn_cfb_32_adv_tackles_creation.py`
- `python/espn_cfb_33_adv_position_group_tackles_creation.py`
- `python/espn_cfb_34_adv_team_usage_creation.py`
- `python/espn_cfb_35_adv_drive_scripting_creation.py`
- `python/espn_cfb_36_adv_st_kickers_creation.py`
- `python/espn_cfb_37_adv_st_punters_creation.py`
- `python/espn_cfb_38_adv_st_returners_creation.py`
- `python/espn_cfb_39_adv_st_blocks_creation.py`
- `python/espn_cfb_40_adv_st_team_creation.py`
- `python/espn_cfb_41_matchup_features_creation.py`
- `python/espn_cfb_42_matchup_line_creation.py`
- `python/espn_cfb_50_usage_players_creation.py`
- `python/espn_cfb_51_usage_position_groups_creation.py`
- `python/espn_cfb_52_usage_tackles_creation.py`
- `python/espn_cfb_53_usage_position_group_tackles_creation.py`
- `python/espn_cfb_54_usage_teams_creation.py`
- `python/espn_cfb_55_usage_drive_scripting_creation.py`
- `python/espn_cfb_56_usage_st_kickers_creation.py`
- `python/espn_cfb_57_usage_st_punters_creation.py`
- `python/espn_cfb_58_usage_st_returners_creation.py`
- `python/espn_cfb_59_usage_st_blocks_creation.py`
- `python/espn_cfb_60_usage_st_team_creation.py`
- `python/espn_cfb_61_team_tendencies_creation.py`
- `python/espn_cfb_62_coach_tendencies_creation.py`
- `python/espn_cfb_63_coach_careers_creation.py`
- `python/espn_cfb_64_rolling_windows_creation.py`
- `python/espn_cfb_65_metric_curves_creation.py`
- `python/espn_cfb_66_defense_vs_position_creation.py`
- `python/espn_cfb_67_paper_index_games_creation.py`

## License

The data in this repository and its releases is licensed under the [Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/); see [LICENSE](LICENSE). You may share and adapt SportsDataverse's part of it for any purpose, including commercially, as long as you give credit. Suggested credit: "Data: SportsDataverse (sportsdataverse.org), CC BY 4.0."

The license covers SportsDataverse's rights in the data: how it was collected, cleaned, joined and modeled. It doesn't grant rights a source holds itself, such as league or team names and logos or a provider's own terms, and it doesn't cover betting lines or odds that appear in the data.

How this applies to private research, commercial use and upstream providers' terms: see [DATA-USE.md](https://github.com/sportsdataverse/sportsdataverse-data/blob/main/DATA-USE.md).
