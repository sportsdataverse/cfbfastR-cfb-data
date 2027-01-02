# **cfbfastR-cfb-data** <a href='https://cfbfastR.sportsdataverse.org/'><img alt="cfbfastR hex logo" src='https://raw.githubusercontent.com/sportsdataverse/cfbfastR/main/logo.png' align="right" width="20%" min-width="100px"/></a>

**College football play-by-play, box scores, usage, ratings and models from ESPN game data, 2004 to current, rebuilt after each scrape in season and read by the `cfbfastR` R package and `sportsdataverse` for Python.**

<!-- badges: start -->

[![tests](https://img.shields.io/github/actions/workflow/status/sportsdataverse/cfbfastR-cfb-data/tests.yml?branch=main&label=tests&logo=github&style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/tests.yml?query=branch%3Amain)
[![orphan scripts](https://img.shields.io/github/actions/workflow/status/sportsdataverse/cfbfastR-cfb-data/orphan_scripts.yml?branch=main&label=orphan%20scripts&logo=github&style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/orphan_scripts.yml?query=branch%3Amain)
[![daily snapshots](https://img.shields.io/github/actions/workflow/status/sportsdataverse/cfbfastR-cfb-data/espn_daily_snapshots.yml?branch=main&label=daily%20snapshots&logo=github&style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/espn_daily_snapshots.yml?query=branch%3Amain)
[![weekly FPI](https://img.shields.io/github/actions/workflow/status/sportsdataverse/cfbfastR-cfb-data/cfb_fpi_weekly.yml?branch=main&label=weekly%20FPI&logo=github&style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_fpi_weekly.yml?query=branch%3Amain)
[![model pipeline](https://img.shields.io/github/actions/workflow/status/sportsdataverse/cfbfastR-cfb-data/cfb_model_pipeline.yml?branch=main&label=model%20pipeline&logo=github&style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_model_pipeline.yml?query=branch%3Amain)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-blue.svg?style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-data/blob/main/LICENSE)
[![Contributors](https://img.shields.io/github/contributors/sportsdataverse/cfbfastR-cfb-data?style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-data/graphs/contributors)
[![GitHub stars](https://img.shields.io/github/stars/sportsdataverse/cfbfastR-cfb-data?logo=github&style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-data)
[![X Follow](https://img.shields.io/twitter/follow/SportsDataverse?color=blue&label=%40SportsDataverse&logo=x&style=for-the-badge)](https://x.com/SportsDataverse)

<!-- badges: end -->
## **Pipeline diagrams**

[`cfbfastR-cfb-raw`](https://github.com/sportsdataverse/cfbfastR-cfb-raw) scrapes ESPN, adds the
play-level model columns (EPA, WPA and the advanced box score) and stores one `final` JSON file per
game. This repository turns those files into season tables, builds the season, usage and
opponent-adjusted datasets on top of them, and trains the college football models.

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
        S1[python/espn_cfb_01_pbp_creation.py ... 15_team_summaries_creation.py] --> S2[python/espn_cfb_20_adv_team_creation.py ... 42_matchup_line_creation.py];
        S2 --> S3[python/espn_cfb_50_usage_players_creation.py ... 70_special_teams_phase_creation.py];
        S3 --> S4[python/espn_cfb_99_qa_creation.py];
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

## **What it produces**

Most releases hold one file per season, as `parquet`, `csv` and `rds`; a few are `parquet` only. The
season tables are also committed here as `parquet`, under `cfb/<dataset>/`. A dash means no loader yet: download the file from the release.
[DATASETS.md](DATASETS.md) is the column dictionary for the core datasets.

### Games and plays

| Release tag | What it holds | Seasons | R | Python |
|---|---|---|---|---|
| [`espn_cfb_pbp`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) | One row per play, with EPA, WPA and the other model columns | 2004 to current | `load_espn_cfb_pbp()` | `load_cfb_pbp()` |
| [`espn_cfb_model_pbp`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_model_pbp) | The play-by-play with the model outputs joined on | 2004 to current | `load_espn_cfb_model_pbp()` | `load_cfb_model_pbp()` |
| [`espn_cfb_drives`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_drives) | One row per drive | 2004 to current | `load_espn_cfb_drives()` | `load_cfb_drives()` |
| [`espn_cfb_schedules`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_schedules) | One row per game, from the ESPN game files | 2004 to current | `load_espn_cfb_schedules()` | — |
| [`cfb_schedules`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_schedules) | One row per game in every division, CollegeFootballData joined with ESPN | 2001 to current | — | `load_cfb_schedule()` |
| [`espn_cfb_team_box`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_team_box) | One row per team per game | 2004 to current | `load_espn_cfb_team_box()` | `load_cfb_team_box()` |
| [`espn_cfb_player_box`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_player_box) | One row per player per stat category per game | 2004 to current | `load_espn_cfb_player_box()` | `load_cfb_player_box()` |
| [`espn_cfb_linescores`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_linescores) | One row per team per period | 2004 to current | `load_espn_cfb_linescores()` | `load_cfb_linescores()` |
| [`espn_cfb_play_participants`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_play_participants) | One row per play, athlete and role | 2014 to current | `load_espn_cfb_play_participants()` | `load_cfb_play_participants()` |
| [`espn_cfb_game_rosters`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_game_rosters) | One row per athlete per game | 2004 to current | `load_espn_cfb_game_rosters()` | `load_cfb_game_rosters()` |
| [`espn_cfb_rosters`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_rosters) | One row per athlete per season | 2004 to current | — | `load_cfb_rosters()` |
| [`espn_cfb_teams`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_teams) | One row per team per season | 2001 to current | — | `load_cfb_teams()` |
| [`espn_cfb_betting`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_betting) | One row per game: the resolved line | 2004 to current | `load_espn_cfb_betting()` | `load_cfb_betting()` |
| [`espn_cfb_power_index`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_power_index) | ESPN FPI from the game files | 2005 to current | `load_espn_cfb_power_index()` | `load_cfb_power_index()` |
| [`espn_cfb_qa`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_qa) | Validation result per game | 2004 to current | — | — |

### Advanced box score

| Release tag | What it holds | Seasons | R | Python |
|---|---|---|---|---|
| [`espn_cfb_adv_team`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_team) | Team per game: EPA, success rate, explosiveness | 2004 to current | `load_espn_cfb_adv_team()` | `load_cfb_adv_team()` |
| [`espn_cfb_adv_team_gamelog`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_team_gamelog) | Team per game, one season-long log | 2004 to current | `load_espn_cfb_adv_team_gamelog()` | `load_cfb_adv_team_gamelog()` |
| [`espn_cfb_adv_passing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_passing) | Passer per game | 2004 to current | `load_espn_cfb_adv_passing()` | `load_cfb_adv_passing()` |
| [`espn_cfb_adv_rushing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_rushing) | Rusher per game | 2004 to current | `load_espn_cfb_adv_rushing()` | `load_cfb_adv_rushing()` |
| [`espn_cfb_adv_receiving`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_receiving) | Receiver per game | 2004 to current | `load_espn_cfb_adv_receiving()` | `load_cfb_adv_receiving()` |
| [`espn_cfb_adv_defensive`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_defensive) | Defensive unit per game | 2004 to current | `load_espn_cfb_adv_defensive()` | `load_cfb_adv_defensive()` |
| [`espn_cfb_adv_defensive_players`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_defensive_players) | Defender per game | 2004 to current | `load_espn_cfb_adv_defensive_players()` | `load_cfb_adv_defensive_players()` |
| [`espn_cfb_adv_specialists`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_specialists) | Kicking, punting and return totals, player per game | 2004 to current | `load_espn_cfb_adv_specialists()` | `load_cfb_adv_specialists()` |
| [`espn_cfb_adv_turnover`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_turnover) | Turnovers and turnover luck, team per game | 2004 to current | `load_espn_cfb_adv_turnover()` | `load_cfb_adv_turnover()` |
| [`espn_cfb_adv_drives`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_drives) | Drive results, team per game | 2004 to current | `load_espn_cfb_adv_drives()` | `load_cfb_adv_drives()` |
| [`espn_cfb_adv_situational`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_situational) | Down, distance and field splits, team per game | 2004 to current | `load_espn_cfb_adv_situational()` | `load_cfb_adv_situational()` |

### Usage

| Subject | Per game | Per season | Seasons | R | Python |
|---|---|---|---|---|---|
| Players | [`espn_cfb_adv_player_usage`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_player_usage) | [`espn_cfb_usage_players`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_players) | 2004 to current | — | `load_cfb_adv_player_usage()`, `load_cfb_usage_players()` |
| Position groups | [`espn_cfb_adv_position_group_usage`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_position_group_usage) | [`espn_cfb_usage_position_groups`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_position_groups) | 2014 to current | — | `load_cfb_adv_position_group_usage()`, `load_cfb_usage_position_groups()` |
| Tackles | [`espn_cfb_adv_tackles`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_tackles) | [`espn_cfb_usage_tackles`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_tackles) | 2014 to current | — | `load_cfb_adv_tackles()`, `load_cfb_usage_tackles()` |
| Tackles by position group | [`espn_cfb_adv_position_group_tackles`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_position_group_tackles) | [`espn_cfb_usage_position_group_tackles`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_position_group_tackles) | 2014 to current | — | `load_cfb_adv_position_group_tackles()`, `load_cfb_usage_position_group_tackles()` |
| Teams | [`espn_cfb_adv_team_usage`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_team_usage) | [`espn_cfb_usage_teams`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_teams) | 2004 to current | — | `load_cfb_adv_team_usage()`, `load_cfb_usage_teams()` |
| Drive scripting | [`espn_cfb_adv_drive_scripting`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_drive_scripting) | [`espn_cfb_usage_drive_scripting`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_drive_scripting) | 2004 to current | — | `load_cfb_adv_drive_scripting()`, `load_cfb_usage_drive_scripting()` |
| Kickers | [`espn_cfb_adv_st_kickers`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_st_kickers) | [`espn_cfb_usage_st_kickers`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_st_kickers) | 2004 to current | — | `load_cfb_adv_st_kickers()`, `load_cfb_usage_st_kickers()` |
| Punters | [`espn_cfb_adv_st_punters`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_st_punters) | [`espn_cfb_usage_st_punters`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_st_punters) | 2004 to current | — | `load_cfb_adv_st_punters()`, `load_cfb_usage_st_punters()` |
| Returners | [`espn_cfb_adv_st_returners`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_st_returners) | [`espn_cfb_usage_st_returners`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_st_returners) | 2004 to current | — | `load_cfb_adv_st_returners()`, `load_cfb_usage_st_returners()` |
| Blocked kicks | [`espn_cfb_adv_st_blocks`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_st_blocks) | [`espn_cfb_usage_st_blocks`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_st_blocks) | 2008 to current | — | `load_cfb_adv_st_blocks()`, `load_cfb_usage_st_blocks()` |
| Special teams units | [`espn_cfb_adv_st_team`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_st_team) | [`espn_cfb_usage_st_team`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_st_team) | 2004 to current | — | `load_cfb_adv_st_team()`, `load_cfb_usage_st_team()` |

The 2023 returner tables hold about half that season's returns. ESPN's 2023 play text stops at the kick on many plays ("X kickoff for N yds", or a punt with no result) and lists no returner for them, so the play-by-play names 1,829 kick returns and 1,038 punt returns, against 3,512 and 2,068 in 2022. For 2023 totals use ESPN's box score, [`espn_cfb_player_box`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_player_box) (3,590 kick and 2,239 punt returns).

### Season summaries, tendencies and splits

| Release tag | What it holds | Seasons | R | Python |
|---|---|---|---|---|
| [`espn_cfb_team_summaries`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_team_summaries) | Opponent-adjusted team season summary | 2004 to current | `load_espn_cfb_team_summaries()` | `load_cfb_team_summaries()` |
| [`cfb_team_summaries_weekly`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_summaries_weekly) | The same summary as of each week | 2004 to current | `load_cfb_team_summaries_weekly()` | `load_cfb_team_summaries_weekly()` |
| [`espn_cfb_passing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_passing) | Passer per season | 2004 to current | `load_espn_cfb_passing()` | `load_cfb_passing()` |
| [`espn_cfb_rushing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_rushing) | Rusher per season | 2004 to current | `load_espn_cfb_rushing()` | `load_cfb_rushing()` |
| [`espn_cfb_receiving`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_receiving) | Receiver per season | 2004 to current | `load_espn_cfb_receiving()` | `load_cfb_receiving()` |
| [`espn_cfb_percentiles`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_percentiles) | Metric values at each percentile, 1 to 99 | 2004 to current | `load_espn_cfb_percentiles()` | `load_cfb_percentiles()` |
| [`cfb_league_averages`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_league_averages) | Averages by level, entity and metric | 2004 to current | — | `load_cfb_league_averages()` |
| [`cfb_rolling_windows`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_rolling_windows) | Rolling form over the last events, players and teams | 2004 to current | — | `load_cfb_rolling_windows()` |
| [`cfb_metric_curves`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_metric_curves) | Field goal, completion and fourth-down rate curves | 2004 to current | — | `load_cfb_metric_curves()` |
| [`cfb_defense_vs_position`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_defense_vs_position) | What each defense allows to each position group | 2014 to current | — | `load_cfb_defense_vs_position()` |
| [`cfb_team_opponent_splits`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_opponent_splits) | One row per team per game: points, EPA per play and success rate against that opponent | 2004 to current | — | `load_cfb_team_opponent_splits()` |
| [`espn_cfb_team_tendencies`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_team_tendencies) | Team tendencies per season | 2004 to current | — | `load_cfb_team_tendencies()` |
| [`espn_cfb_coach_tendencies`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_coach_tendencies) | Head coach tendencies per season | 2004 to current | — | `load_cfb_coach_tendencies()` |
| [`espn_cfb_coach_careers`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_coach_careers) | Head coach career records | all | — | `load_cfb_coach_careers()` |
| [`cfb_adjusted_breakdowns`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_adjusted_breakdowns) | Opponent-adjusted breakdowns, team per season | 2004 to current | — | `load_cfb_adjusted_breakdowns()` |
| [`cfb_team_adjustment_ledger`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_adjustment_ledger) | What the opponent adjustment did to each team in each game | 2004 to current | — | `load_cfb_team_adjustment_ledger()` |
| [`cfb_special_teams_phase`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_special_teams_phase) | Punt, kickoff and field goal ratings, team per season | 2004 to current | — | `load_cfb_special_teams_phase()` |

### Ratings, polls, recruiting and matchups

| Release tag | What it holds | Seasons | R | Python |
|---|---|---|---|---|
| [`cfb_ratings`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_ratings) | Team ratings per season | 2004 to current | `load_cfb_ratings()` | `load_cfb_ratings()` |
| [`cfb_ratings_weekly`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_ratings_weekly) | Team ratings as of each week | 2004 to current | `load_cfb_ratings_weekly()` | `load_cfb_ratings_weekly()` |
| [`cfb_fpi_weekly`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_fpi_weekly) | ESPN FPI as of each week | 2005 to current | `load_cfb_fpi_weekly()` | `load_cfb_fpi_weekly()` |
| [`cfb_poll_analytics`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_poll_analytics) | AP, Coaches and CFP polls: one row per ranked team per week | 2004 to current | — | `load_cfb_poll_analytics()` |
| [`cfb_poll_week_summary`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_poll_week_summary) | One row per poll per week | 2004 to current | — | `load_cfb_poll_week_summary()` |
| [`cfb_player_war`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_player_war) | Wins above replacement for rated FBS offensive players, regular season | 2004 to current | — | `load_cfb_player_war()` |
| [`cfb_paper_index_games`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_paper_index_games) | Deserved-win index, team per game | 2004 to current | — | — |
| [`cfb_recruits`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_recruits) | One row per recruit | 2002 to current | `load_cfb_recruits()` | `load_cfb_recruits()` |
| [`cfb_team_talent`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_talent) | Roster talent, team per season | 2004 to current | `load_cfb_team_talent()` | `load_cfb_team_talent()` |
| [`cfb_returning_production`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_returning_production) | Returning production, team per season | 2004 to current | `load_cfb_returning_production()` | `load_cfb_returning_production()` |
| [`cfb_team_portal`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_portal) | Transfers in and out between Division I teams, team per season | 2015 to current | — | `load_cfb_team_portal()` |
| [`cfb_recruiting_proj`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_recruiting_proj) | Recruiting-based projections | 2016 to 2025 | `load_cfb_recruiting_proj()` | `load_cfb_recruiting_proj()` |
| [`cfb_matchup_features`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_matchup_features) | Team per game, using only what was known before kickoff | 2014 to current | — | — |
| [`cfb_matchup_line`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_matchup_line) | One row per FBS game for line modeling | 2004 to current | — | — |
| [`cfb_crosswalk`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_crosswalk) | Team, schedule, player and roster ids matched across sources | 2004 to current | `load_cfb_schedule_crosswalk()`, `load_cfb_teams_crosswalk()`, `load_cfb_players_crosswalk()`, `load_cfb_rosters_crosswalk()` | `load_cfb_players_crosswalk()`, `load_cfb_rosters_crosswalk()`, `load_cfb_schedule_crosswalk()`, `load_cfb_teams_crosswalk()` |
| [`cfb_model_artifacts`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_model_artifacts) | The fitted models and their manifest | all | — | — |

### Daily snapshots, all leagues

ESPN and Yahoo show these only as they stand today, so a daily job records them. Each release holds
the current season so far.

| Surface | Release tags | Leagues |
|---|---|---|
| Injuries | `espn_<league>_injuries` | cfb, nfl, nba, wnba, mlb, nhl |
| Depth charts | `espn_<league>_depthcharts` | nfl, nba, mlb, nhl |
| Transactions | `espn_<league>_transactions` | nfl, nba, wnba, mlb, nhl |
| Coaches | `espn_<league>_coaches` | cfb, mbb, wbb, nfl, nba, wnba, mlb, nhl |
| Futures | `espn_<league>_futures` | cfb, mbb, nfl, nba, wnba, mlb, nhl |
| Event odds | `espn_<league>_event_odds` | cfb, mbb, wbb, nfl, nba, nhl |
| Team power index (ESPN FPI and BPI) | `espn_<league>_team_power_index` | nfl, nba, wnba, mbb |
| Yahoo | `yahoo_nfl_injuries`, `yahoo_nfl_odds`, `yahoo_nfl_transactions`, `yahoo_nba_odds` | nfl, nba |

### Two play-by-play lines

| Release tag | Source | Seasons | R | Python |
|---|---|---|---|---|
| [`espn_cfb_pbp`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) | ESPN, built here | 2004 to current | `load_espn_cfb_pbp()` | `load_cfb_pbp()` |
| [`cfbfastR_cfb_pbp`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfbfastR_cfb_pbp) | CollegeFootballData, built by [`cfbfastR-data`](https://github.com/sportsdataverse/cfbfastR-data) | 2014 to current | `load_cfb_pbp()` | `load_cfb_pbp_r()` |

`load_cfb_pbp()` reads a different release in each language.

## **Usage**

### Load the data

In R:

```r
library(cfbfastR)

pbp <- load_espn_cfb_pbp(seasons = 2026)
summaries <- load_espn_cfb_team_summaries(seasons = 2024:2026)
```

In Python:

```python
from sportsdataverse.cfb import load_cfb_pbp

pbp = load_cfb_pbp(seasons=[2026])
```

### Rebuild it

| Command | What it does |
|---|---|
| `CFB_DRY_RUN=1 bash scripts/daily_cfb_processor.sh -s 2026 -e 2026` | Builds every season dataset without uploading or committing |
| `bash scripts/daily_cfb_processor.sh -s 2026 -e 2026` | The same build, and it **publishes the releases** and commits the files. Pull and run `uv sync --frozen` first: it checks the sportsdataverse-py pin before each season and stops if the check fails |
| `python -m cfb_data_build --dataset drives -s 2026 -e 2026` (from `python/`) | Builds one dataset. It uploads only with `--publish` |
| `CFB_GATE=1 bash scripts/cron_daily_cfb.sh -s 2024 -e 2024` | Republishes a past season: builds first, compares, and publishes only if the check passes |
| `CFB_MODELS_ARGS="--help" bash scripts/cfb_models.sh 30` | Lists the commands of one model stage. `cfb_model_pipeline.yml` runs a full retrain |

- **Reprocess or recreate:** these commands rebuild from the stored `final` JSON. They never
  scrape. Set `CFB_RAW_ROOT` to use a local checkout of `cfbfastR-cfb-raw`. To fetch a game again
  or change its play-level columns, work in that repository.
- **`CFB_SCHED_PLAN=1`** prints the order the processor would run and exits.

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

`cfb_recruits` holds the rating a recruit had when he signed. 247 replaces it with a transfer rating, or
empties it, when he enters the portal, so from the class of 2018 on a player who has changed schools takes
CollegeFootballData's copy from signing. `rating_source` says which: `247`, `cfbd`, or `247_moved` for a
mover CollegeFootballData lacks, whose number can be the later one. This needs `CFBD_API_KEY`.

A player who signed twice, usually out of high school and again out of a junior college or a prep year, is
in two classes. Both rows stay, each with its own rating from CollegeFootballData (`247_shared` where
it has none: then it is 247's one rating for both). `later_class` on the earlier row
names the next class. 247 gives both rows the school of the later signing, so `team_talent` leaves the
earlier row out and counts him once.

`cfb_team_portal` values a transfer by the stars he had for that move: CollegeFootballData lists them from
2021 on, and `team_portal` needs `CFBD_API_KEY` for those seasons. A transfer it doesn't rate, and every one
before 2021, counts at his stars from signing (`python/cfb_data_build/transfer_ratings.py`).

`data/cfb_recruit_schools.csv` has the ESPN id of the schools whose 247 name isn't in the class's own
`cfb_team_info`: Hawai'i in every class, and schools that sat a season out.

`recruits` and `team_talent` read the raw 247 store from `cfbfastR-cfb-raw`
(`CFB_RAW_ROOT`, default `../cfbfastR-cfb-raw`); `returning_production` reads
the ESPN player box and needs no store.

The betting builders (`python/betting/`, run as `cd python && uv run python -m betting.<module>`)
look for their sibling checkouts beside this repository. Override the paths with `CFB_RAW_ROOT`
(cfbfastR-cfb-raw) and `CFBFASTR_DATA_ROOT` (cfbfastR-data, the line archive). A missing folder
raises an error that names the variable.

### When it runs

- **In season:** `scripts/cron_daily_cfb.sh` runs on the project's own server after each
  `cfbfastR-cfb-raw` scrape. It is the only automatic producer of the season datasets.
  `daily_cfb.yml` is the fallback, run by hand.
- **Weekly FPI and polls:** `cfb_fpi_weekly.yml` runs apart from the daily build. ESPN later
  overwrites its early-season numbers, so a rating as of week N exists only in a capture made
  during week N. A run that finds no new week changes nothing.
- **Snapshots:** `espn_daily_snapshots.yml` runs every day of the year.
- **Models:** `cfb_model_pipeline.yml` retrains once a year, in February.

## **Repository layout**

<!-- BEGIN GENERATED: layout -->

```
cfbfastR-cfb-data/
├── R/   # R pipeline stages and publish toolchain
│   ├── presentation/
│   ├── _data_utils.R
│   ├── espn_cfb_01_pbp_creation.R
│   ├── espn_cfb_02_team_box_creation.R
│   ├── espn_cfb_03_player_box_creation.R
│   ├── espn_cfb_04_adv_box_creation.R
│   ├── espn_cfb_05_play_participants_creation.R
│   ├── espn_cfb_06_drives_creation.R
│   ├── espn_cfb_07_game_rosters_creation.R
│   ├── espn_cfb_08_rosters_creation.R
│   ├── espn_cfb_09_betting_creation.R
│   ├── espn_cfb_10_schedules_creation.R
│   ├── espn_cfb_11_linescores_creation.R
│   ├── espn_cfb_12_power_index_creation.R
│   ├── espn_cfb_14_injuries_creation.R
│   ├── espn_cfb_15_team_summaries_creation.R
│   └── … 3 more
├── cfb/
│   ├── adjusted_breakdowns/
│   ├── adjustment_ledger/
│   ├── adv_defensive/
│   ├── adv_defensive_players/
│   ├── adv_drive_scripting/
│   ├── adv_drives/
│   ├── adv_passing/
│   ├── adv_player_usage/
│   └── … 73 more
├── data/   # committed datasets
├── docs/   # explainers, model reports and dataset docs
│   ├── audits/
│   ├── models/
│   └── superpowers/
├── logs/   # per-run logs (gitignored where large)
├── models/   # model artifacts, cards and the registry
│   ├── ep/
│   ├── fourth_down/
│   ├── hierarchical_forward/
│   ├── qbr/
│   └── refit_checks/
├── ops/   # cron definitions and runbooks
│   └── oneoff/
├── python/   # Python pipeline stages, numbered in build order
│   ├── betting/
│   ├── cfb_data_build/
│   ├── cfb_data_ingest/
│   ├── cfb_model_build/
│   ├── _model_stage.py
│   ├── _shim.py
│   ├── build_cfb_crosswalk.py
│   ├── build_cfb_players_crosswalk.py
│   ├── build_gamelog.py
│   ├── build_weekly.py
│   ├── cfb_model_10_pbp_creation.py
│   ├── cfb_model_30_train_creation.py
│   ├── cfb_model_31_cpoe_creation.py
│   ├── cfb_model_32_pregame_wp_creation.py
│   ├── cfb_model_33_rb_eval_creation.py
│   ├── cfb_model_34_higher_models_creation.py
│   └── … 69 more
├── scripts/   # bash drivers (the daily/weekly entry points)
│   ├── 10_build_recruiting.sh
│   ├── _sched.sh
│   ├── _venv.sh
│   ├── cfb_fpi_weekly.sh
│   ├── cfb_models.sh
│   ├── cron_alt_fill.sh
│   ├── cron_daily_cfb.sh
│   ├── daily_cfb_R_processor.sh
│   ├── daily_cfb_processor.sh
│   └── render_model_docs.sh
├── tests/   # test suite
│   ├── cfb_data_build/
│   ├── cfb_data_ingest/
│   ├── cfb_matchup/
│   ├── cfb_model_pbp/
│   ├── cfb_model_publish/
│   ├── cfb_model_reports/
│   ├── cpoe/
│   ├── fixtures/
│   ├── model_training/
│   ├── pregame_wp/
│   ├── rb_eval/
│   ├── testthat/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_build_cfb_crosswalk_guard.py
│   ├── test_build_cfb_crosswalk_upload.py
│   └── … 17 more
└── tools/   # repo-local helper scripts
    ├── hooks/
    └── luck_match_rate.py
```

<!-- END GENERATED: layout -->

## **Reports & explainers**

<!-- BEGIN GENERATED: reports -->

| Report | What it is | Last updated |
|---|---|---|
| [Model registry](models/REGISTRY.md) | model, artifact, gates, retrain; one row per published model | 2026-12-16 |
| [Model reports & cards](docs/models/) | 19 files, one per item | 2026-12-13 |

<!-- END GENERATED: reports -->

## **Automation & status**

<!-- BEGIN GENERATED: status -->

| workflow | schedule | last run |
|---|---|---|
| [![cfb_fpi_weekly.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_fpi_weekly.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_fpi_weekly.yml) | daily 14:00 UTC in Aug; daily 14:00 UTC in Sep-Nov; daily 14:00 UTC in Dec; days 1-25 14:00 UTC in Jan | 2026-12-21 |
| [![cfb_model_pipeline.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_model_pipeline.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_model_pipeline.yml) | day 5 06:00 UTC in Feb | 2026-11-04 |
| [![cfb_playoff_figures.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_playoff_figures.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_playoff_figures.yml) | on dispatch | never run |
| [![cfb_postweek.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_postweek.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_postweek.yml) | Mondays 15:00 UTC in Aug-Dec | 2026-09-14 |
| [![cfb_previews.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_previews.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_previews.yml) | Saturdays 14:00 UTC in Sep-Nov; weekdays 22:00 UTC in Sep-Nov; daily 14:00 UTC in Dec; days 1-20 14:00 UTC in Jan | 2026-09-17 |
| [![cfb_ratings_cron.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_ratings_cron.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_ratings_cron.yml) | on dispatch | 2026-12-11 |
| [![cfb_recruiting_proj_cron.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_recruiting_proj_cron.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/cfb_recruiting_proj_cron.yml) | day 5 12:00 UTC in Dec; day 5 12:00 UTC in Jan-Aug | 2026-12-05 |
| [![daily_cfb.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/daily_cfb.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/daily_cfb.yml) | on repo dispatch / dispatch | 2026-09-29 |
| [![espn_daily_snapshots.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/espn_daily_snapshots.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/espn_daily_snapshots.yml) | daily 00:17 UTC | 2026-12-21 |
| [![orphan_scripts.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/orphan_scripts.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/orphan_scripts.yml) | on push / PR / dispatch | 2026-12-22 |
| [![tests.yml](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/tests.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-data/actions/workflows/tests.yml) | on PR / push / dispatch | 2026-12-22 |

| release tag | assets | size | last publish |
|---|---:|---:|---|
| [`espn_cfb_pbp`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) | 73 | 13,913.2 MB | 2026-12-20 |
| [`espn_cfb_model_pbp`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_model_pbp) | 177 | 4,321.9 MB | 2026-12-20 |
| [`espn_cfb_drives`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_drives) | 95 | 95.2 MB | 2026-12-20 |
| [`espn_cfb_schedules`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_schedules) | 95 | 4.8 MB | 2026-12-20 |
| [`cfb_schedules`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_schedules) | 80 | 4.4 MB | 2026-12-20 |
| [`espn_cfb_team_box`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_team_box) | 95 | 7.3 MB | 2026-12-20 |
| [`espn_cfb_player_box`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_player_box) | 95 | 135.8 MB | 2026-12-20 |
| [`espn_cfb_linescores`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_linescores) | 95 | 4.6 MB | 2026-12-20 |
| [`espn_cfb_play_participants`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_play_participants) | 55 | 589.3 MB | 2026-12-20 |
| [`espn_cfb_game_rosters`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_game_rosters) | 95 | 3,778.1 MB | 2026-12-20 |
| [`espn_cfb_rosters`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_rosters) | 76 | 129.9 MB | 2026-12-20 |
| [`espn_cfb_teams`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_teams) | 78 | 14.3 MB | 2026-08-27 |
| [`espn_cfb_betting`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_betting) | 95 | 1.3 MB | 2026-12-20 |
| [`espn_cfb_power_index`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_power_index) | 81 | 2.7 MB | 2026-12-20 |
| [`espn_cfb_qa`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_qa) | 96 | 6.0 MB | 2026-12-21 |
| [`espn_cfb_adv_team`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_team) | 73 | 32.4 MB | 2026-12-20 |
| [`espn_cfb_adv_team_gamelog`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_team_gamelog) | 73 | 35.6 MB | 2026-12-20 |
| [`espn_cfb_adv_passing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_passing) | 73 | 26.2 MB | 2026-12-20 |
| [`espn_cfb_adv_rushing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_rushing) | 73 | 27.5 MB | 2026-12-20 |
| [`espn_cfb_adv_receiving`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_receiving) | 73 | 44.0 MB | 2026-12-20 |
| [`espn_cfb_adv_defensive`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_defensive) | 73 | 6.9 MB | 2026-12-20 |
| [`espn_cfb_adv_defensive_players`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_defensive_players) | 73 | 14.9 MB | 2026-12-20 |
| [`espn_cfb_adv_specialists`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_specialists) | 73 | 13.6 MB | 2026-12-20 |
| [`espn_cfb_adv_turnover`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_turnover) | 73 | 5.4 MB | 2026-12-20 |
| [`espn_cfb_adv_drives`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_drives) | 73 | 6.2 MB | 2026-12-20 |
| [`espn_cfb_adv_situational`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_situational) | 73 | 28.6 MB | 2026-12-20 |
| [`espn_cfb_adv_player_usage`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_player_usage) | 73 | 164.7 MB | 2026-12-20 |
| [`espn_cfb_usage_players`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_players) | 73 | 44.0 MB | 2026-12-20 |
| [`espn_cfb_adv_position_group_usage`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_position_group_usage) | 43 | 39.4 MB | 2026-12-20 |
| [`espn_cfb_usage_position_groups`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_position_groups) | 43 | 7.5 MB | 2026-12-20 |
| [`espn_cfb_adv_tackles`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_tackles) | 43 | 41.3 MB | 2026-12-20 |
| [`espn_cfb_usage_tackles`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_tackles) | 43 | 12.3 MB | 2026-12-20 |
| [`espn_cfb_adv_position_group_tackles`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_position_group_tackles) | 43 | 6.9 MB | 2026-12-20 |
| [`espn_cfb_usage_position_group_tackles`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_position_group_tackles) | 43 | 1.8 MB | 2026-12-20 |
| [`espn_cfb_adv_team_usage`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_team_usage) | 73 | 19.8 MB | 2026-12-20 |
| [`espn_cfb_usage_teams`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_teams) | 73 | 3.5 MB | 2026-12-20 |
| [`espn_cfb_adv_drive_scripting`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_drive_scripting) | 73 | 16.4 MB | 2026-12-20 |
| [`espn_cfb_usage_drive_scripting`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_drive_scripting) | 73 | 2.8 MB | 2026-12-20 |
| [`espn_cfb_adv_st_kickers`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_st_kickers) | 73 | 12.8 MB | 2026-12-20 |
| [`espn_cfb_usage_st_kickers`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_st_kickers) | 73 | 3.7 MB | 2026-12-20 |
| [`espn_cfb_adv_st_punters`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_st_punters) | 73 | 8.7 MB | 2026-12-20 |
| [`espn_cfb_usage_st_punters`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_st_punters) | 73 | 2.2 MB | 2026-12-20 |
| [`espn_cfb_adv_st_returners`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_st_returners) | 73 | 12.1 MB | 2026-12-20 |
| [`espn_cfb_usage_st_returners`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_st_returners) | 73 | 4.5 MB | 2026-12-20 |
| [`espn_cfb_adv_st_blocks`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_st_blocks) | 61 | 0.3 MB | 2026-12-19 |
| [`espn_cfb_usage_st_blocks`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_st_blocks) | 61 | 0.3 MB | 2026-12-19 |
| [`espn_cfb_adv_st_team`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_st_team) | 73 | 12.6 MB | 2026-12-20 |
| [`espn_cfb_usage_st_team`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_usage_st_team) | 73 | 2.6 MB | 2026-12-20 |
| [`espn_cfb_team_summaries`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_team_summaries) | 85 | 45.3 MB | 2026-12-21 |
| [`cfb_team_summaries_weekly`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_summaries_weekly) | 73 | 449.4 MB | 2026-12-21 |
| [`espn_cfb_passing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_passing) | 85 | 10.1 MB | 2026-12-21 |
| [`espn_cfb_rushing`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_rushing) | 85 | 22.4 MB | 2026-12-21 |
| [`espn_cfb_receiving`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_receiving) | 85 | 25.4 MB | 2026-12-21 |
| [`espn_cfb_percentiles`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_percentiles) | 85 | 2.1 MB | 2026-12-20 |
| [`cfb_league_averages`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_league_averages) | 73 | 3.0 MB | 2026-12-21 |
| [`cfb_rolling_windows`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_rolling_windows) | 73 | 78.5 MB | 2026-12-20 |
| [`cfb_metric_curves`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_metric_curves) | 73 | 19.9 MB | 2026-12-20 |
| [`cfb_defense_vs_position`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_defense_vs_position) | 43 | 2.9 MB | 2026-12-20 |
| [`cfb_team_opponent_splits`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_opponent_splits) | 73 | 8.0 MB | 2026-12-20 |
| [`espn_cfb_team_tendencies`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_team_tendencies) | 73 | 51.0 MB | 2026-12-20 |
| [`espn_cfb_coach_tendencies`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_coach_tendencies) | 73 | 36.0 MB | 2026-12-20 |
| [`espn_cfb_coach_careers`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_coach_careers) | 7 | 5.7 MB | 2026-12-20 |
| [`cfb_adjusted_breakdowns`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_adjusted_breakdowns) | 73 | 8.7 MB | 2026-12-21 |
| [`cfb_team_adjustment_ledger`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_adjustment_ledger) | 73 | 18.1 MB | 2026-12-21 |
| [`cfb_special_teams_phase`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_special_teams_phase) | 73 | 2.2 MB | 2026-12-21 |
| [`cfb_ratings`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_ratings) | 74 | 1.2 MB | 2026-12-21 |
| [`cfb_ratings_weekly`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_ratings_weekly) | 73 | 14.2 MB | 2026-12-21 |
| [`cfb_fpi_weekly`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_fpi_weekly) | 70 | 19.3 MB | 2026-12-08 |
| [`cfb_poll_analytics`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_poll_analytics) | 73 | 1.3 MB | 2026-12-06 |
| [`cfb_poll_week_summary`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_poll_week_summary) | 73 | 0.1 MB | 2026-12-06 |
| [`cfb_player_war`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_player_war) | 77 | 22.2 MB | 2026-12-15 |
| [`cfb_paper_index_games`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_paper_index_games) | 73 | 10.6 MB | 2026-12-21 |
| [`cfb_recruits`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_recruits) | 27 | 1.5 MB | 2026-12-02 |
| [`cfb_team_talent`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_talent) | 25 | 0.2 MB | 2026-12-21 |
| [`cfb_returning_production`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_returning_production) | 25 | 0.2 MB | 2026-12-21 |
| [`cfb_team_portal`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_team_portal) | 14 | 0.1 MB | 2026-12-20 |
| [`cfb_recruiting_proj`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_recruiting_proj) | 11 | 0.1 MB | 2026-08-06 |
| [`cfb_matchup_features`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_matchup_features) | 43 | 21.0 MB | 2026-12-21 |
| [`cfb_matchup_line`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_matchup_line) | 40 | 43.0 MB | 2026-12-21 |
| [`cfb_crosswalk`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_crosswalk) | 59 | 10.2 MB | 2026-12-22 |
| [`cfb_model_artifacts`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_model_artifacts) | 38 | 44.7 MB | 2026-12-15 |

<!-- END GENERATED: status -->

## **Consumers**

The packages that read what this repo produces:

- **R:** [`cfbfastR`](https://cfbfastR.sportsdataverse.org/)
- **Python:** [`sportsdataverse.cfb`](https://py.sportsdataverse.org/)
- **Models as an R package:** [`sdvmodels`](https://github.com/sportsdataverse/sdvmodels) carries the `cfb_model_artifacts` models

Related repositories:

- [`cfbfastR-cfb-raw`](https://github.com/sportsdataverse/cfbfastR-cfb-raw): the ESPN scraper and the stored game files
- [`cfbfastR-data`](https://github.com/sportsdataverse/cfbfastR-data): the CollegeFootballData play-by-play

## **Stage inventory**

Every numbered pipeline stage in `python/`. The scripts in `scripts/` run them in order.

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
- `python/espn_cfb_68_adjustment_ledger_creation.py`
- `python/espn_cfb_69_adjusted_breakdowns_creation.py`
- `python/espn_cfb_70_special_teams_phase_creation.py`
- `python/espn_cfb_99_qa_creation.py`

## **Maintainer setup**

- **Python 3 with [uv](https://docs.astral.sh/uv/):** `uv sync --frozen`.
- **Checks to run before a pull request:**

  ```sh
  uv run --no-sync pytest -q --ignore=tests/test_daily_snapshots.py --ignore=tests/test_espn_team_power_index_snapshot.py
  Rscript -e 'testthat::test_dir("tests/testthat")'
  ```

  The snapshot tests need the main branch of `sportsdataverse-py`; `tests.yml` runs them in their
  own step.
- **Secrets (names only):** `SDV_GH_TOKEN` uploads to `sportsdataverse-data`. `CFBD_API_KEY` is
  needed for the unified schedule and matchup features. `BLUESKY_APP_USER` and `BLUESKY_APP_PASS`
  post the preview and post-week tables.
- **The `sportsdataverse` version is pinned** in `uv.lock`. A publish is refused when the installed
  version differs from the pin on `main`.
- **Every published model has a row** in [`models/REGISTRY.md`](models/REGISTRY.md).

## **The SportsDataverse**

`cfbfastR-cfb-data` is part of the [SportsDataverse](https://sportsdataverse.org/), a set of
open-source packages for sports data. It builds the ESPN college football data that `cfbfastR` and the Python package load.

| Package | Sport / Scope |
|---|---|
| [**cfbfastR**](https://cfbfastR.sportsdataverse.org/) | College football |
| [**hoopR**](https://hoopR.sportsdataverse.org/) | Men's basketball (NBA and NCAA) |
| [**wehoop**](https://wehoop.sportsdataverse.org/) | Women's basketball (WNBA and NCAA) |
| [**fastRhockey**](https://fastRhockey.sportsdataverse.org/) | Hockey (NHL and PWHL) |
| [**baseballr**](https://billpetti.github.io/baseballr/) | Baseball (MLB, MiLB, NCAA) |
| [**softballR**](https://github.com/sportsdataverse/softballR) | College softball |
| [**oddsapiR**](https://oddsapiR.sportsdataverse.org/) | Sports betting odds |
| [**recruitR**](https://recruitR.sportsdataverse.org/) | College football recruiting |
| [**usfootballR**](https://usfootballR.sportsdataverse.org/) | US soccer |
| [**cfbseedR**](https://cfbseedR.sportsdataverse.org/) · [**cfb4th**](https://cfb4th.sportsdataverse.org/) | CFB playoff simulation · fourth-down decisions |
| [**cfbplotR**](https://cfbplotR.sportsdataverse.org/) · [**sdvplotR**](https://sdvplotR.sportsdataverse.org/) · [**sportyR**](https://sportyR.sportsdataverse.org/) | Logos, colors, tables · playing surfaces |
| [**sportsdataverse-R**](https://r.sportsdataverse.org/) | Umbrella R metapackage |
| [**sportsdataverse-py**](https://py.sportsdataverse.org/) · [**sportsdataverse.js**](https://js.sportsdataverse.org/) | Python and Node.js |

See the full ecosystem at [sportsdataverse.org](https://sportsdataverse.org/).

## **Follow [cfbfastR](https://x.com/cfbfastR) and the [SportsDataverse](https://x.com/SportsDataverse) on X and star this repo**

[![X Follow](https://img.shields.io/twitter/follow/cfbfastR?color=blue&label=%40cfbfastR&logo=x&style=for-the-badge)](https://x.com/cfbfastR)
[![X Follow](https://img.shields.io/twitter/follow/SportsDataverse?color=blue&label=%40SportsDataverse&logo=x&style=for-the-badge)](https://x.com/SportsDataverse)

[![GitHub stars](https://img.shields.io/github/stars/sportsdataverse/cfbfastR-cfb-data.svg?color=eee&logo=github&style=for-the-badge&label=Star%20cfbfastR--cfb--data&maxAge=2592000)](https://github.com/sportsdataverse/cfbfastR-cfb-data)

## **Our Authors**

- [Saiem Gilani](https://x.com/saiemgilani)
  <a href="https://x.com/saiemgilani" target="blank"><img src="https://img.shields.io/twitter/follow/saiemgilani?color=blue&label=%40saiemgilani&logo=x&style=for-the-badge" alt="@saiemgilani" /></a>
  <a href="https://github.com/saiemgilani" target="blank"><img src="https://img.shields.io/github/followers/saiemgilani?color=eee&logo=Github&style=for-the-badge" alt="@saiemgilani" /></a>

## **Citations**

To cite this data in publications, please use:

```bibtex
@misc{cfbfastr_cfb_data,
  author = {Gilani, Saiem},
  title = {cfbfastR-cfb-data: ESPN college football data for the SportsDataverse},
  url = {https://github.com/sportsdataverse/cfbfastR-cfb-data},
  year = {2026}
}
```

## **License**

The data in this repository and its releases is licensed under the [Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/); see [LICENSE](LICENSE). You may share and adapt SportsDataverse's part of it for any purpose, including commercially, as long as you give credit. Suggested credit: "Data: SportsDataverse (sportsdataverse.org), CC BY 4.0."

The license covers SportsDataverse's rights in the data: how it was collected, cleaned, joined and modeled. It doesn't grant rights a source holds itself, such as league or team names and logos or a provider's own terms, and it doesn't cover betting lines or odds that appear in the data.

How this applies to private research, commercial use and upstream providers' terms: see [DATA-USE.md](https://github.com/sportsdataverse/sportsdataverse-data/blob/main/DATA-USE.md).
