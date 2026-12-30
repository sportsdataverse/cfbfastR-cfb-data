# cfbfastR-cfb-data — Dataset Schemas (expected return per compiled-season dataset)

Expected `col_name | col_type | col_description` for each per-game-compiled **season** dataset produced by `cfbfastR-cfb-data` (e.g. the 2026 season). The repo **reshapes** the enriched per-game `final` JSON from `cfbfastR-cfb-raw` — it does not re-enrich — so these schemas are season-invariant; the tables below were generated from a real completed game (ESPN game `401628455`, 2024) and adversarially verified against the live JSON. `col_type` is the R type after `data.table::rbindlist(fill = TRUE)` (character / integer / double / logical / list).

> Datasets are published to `sportsdataverse-data` (and committed in-repo) under the `espn_cfb_*` release tags shown below. `play_by_play` uses `espn_cfb_pbp`. (`cfbfastR::load_cfb_pbp()` currently reads the legacy `cfbfastR_cfb_pbp` tag — see the Plan 2 cutover note.) `officials` and `propbets` are intentionally not produced (unavailable for CFB, §12.8); `power_index`/`linescores` are recent-seasons-only.

## Summary

| dataset | grain | n_cols | release tag |
| --- | --- | --- | --- |
| [play_by_play](#play-by-play) | one row per play | 383 | `espn_cfb_pbp` |
| [qa](#qa) | one row per validated game | 13 | `espn_cfb_qa` |
| [team_box](#team-box) | one row per team (2 per game) | 21 | `espn_cfb_team_box` |
| [player_box](#player-box) | one row per player per stat category | 56 | `espn_cfb_player_box` |
| [adv_team](#adv-team) | one row per team | 77 | `espn_cfb_adv_team` |
| [adv_passing](#adv-passing) | one row per passer | 23 | `espn_cfb_adv_passing` |
| [adv_rushing](#adv-rushing) | one row per rusher | 15 | `espn_cfb_adv_rushing` |
| [adv_receiving](#adv-receiving) | one row per receiver | 15 | `espn_cfb_adv_receiving` |
| [adv_defensive](#adv-defensive) | one row per defensive team unit | 21 | `espn_cfb_adv_defensive` |
| [adv_defensive_players](#adv_defensive_players) | one row per defender credited with a stat in a game | 14 | `espn_cfb_adv_defensive_players` |
| [adv_turnover](#adv-turnover) | one row per team | 14 | `espn_cfb_adv_turnover` |
| [adv_drives](#adv-drives) | one row per team | 10 | `espn_cfb_adv_drives` |
| [adv_situational](#adv-situational) | one row per team | 73 | `espn_cfb_adv_situational` |
| [play_participants](#play-participants) | one row per (play, athlete, role) | 56 | `espn_cfb_play_participants` |
| [drives](#drives) | one row per drive | 15 | `espn_cfb_drives` |
| [game_rosters](#game-rosters) | one row per rostered athlete per game | 70 | `espn_cfb_game_rosters` |
| [rosters](#rosters) | one row per rostered athlete per season (deduped) | 86 | `espn_cfb_rosters` |
| [betting](#betting) | one row per game | 9 | `espn_cfb_betting` |
| [schedules](#schedules) | one row per game | 34 | `espn_cfb_schedules` |
| [cfb_schedules](#cfb_schedules) ‡ | one row per game (all divisions) | 43 | `cfb_schedules` |
| [linescores](#linescores) | one row per (team, period) | 5 | `espn_cfb_linescores` |
| [power_index](#power_index) | one row per team (or per game) | 22 | `espn_cfb_power_index` |
| [injuries](#injuries) | one row per injury entry | 12 | `espn_cfb_injuries` |
| [teams](#teams) ‡ | one row per (season, team) | 54 | `espn_cfb_teams` |
| [team_summaries](#team_summaries) † | one row per team per season | 383 | `espn_cfb_team_summaries` |
| [passing](#passing) † | one row per (team, passer) per season | 43 | `espn_cfb_passing` |
| [rushing](#rushing) † | one row per (team, rusher) per season | 28 | `espn_cfb_rushing` |
| [receiving](#receiving) † | one row per (team, receiver) per season | 32 | `espn_cfb_receiving` |
| [percentiles](#percentiles) † | one row per percentile (1–99) | 29 | `espn_cfb_percentiles` |
| [cfb_league_averages](#cfb_league_averages) † | one row per (season, level, entity, category, metric) | 10 | `cfb_league_averages` |
| [cfb_poll_analytics](#cfb_poll_analytics) | one row per (season, season_type, week, poll, team) | 13 | `cfb_poll_analytics` |
| [cfb_poll_week_summary](#cfb_poll_week_summary) | one row per (season, season_type, week, poll) | 8 | `cfb_poll_week_summary` |
| [cfb_team_portal](#cfb_team_portal) | one row per (season, team) | 9 | `cfb_team_portal` |
| [cfb_defense_vs_position](#cfb_defense_vs_position) | one row per (season, defense, position group) | 25 | `cfb_defense_vs_position` |
| [cfb_paper_index_games](#cfb_paper_index_games) | one row per (game, team), scored games only | 17 | `cfb_paper_index_games` |
| [cfb_team_adjustment_ledger](#cfb_team_adjustment_ledger) | one row per (game, team) the adjusted-EPA fit rates | 27 | `cfb_team_adjustment_ledger` |
| [cfb_adjusted_breakdowns](#cfb_adjusted_breakdowns) | one row per (season, team) the breakdown fit rates | 133 | `cfb_adjusted_breakdowns` |
| [cfb_special_teams_phase](#cfb_special_teams_phase) | one row per (season, team) on either side of a kept punt or kickoff, or with a rated FG attempt | 30 | `cfb_special_teams_phase` |

> † **Season-level summary datasets.** Unlike every table above (per-game `final`
> JSON reshaped into a compiled season), these six are produced by
> `python/cfb_data_build/team_summaries.py` (the port of
> `R/espn_cfb_15_team_summaries_creation.R`, now retired) and
> `python/cfb_data_build/league_averages.py`, which aggregate a *full season* of
> enriched play-by-play (sdv-py's `load_cfb_pbp()`) into season-grained,
> opponent-adjusted team and player summaries (the "Binion Box Score"). See the
> [Season-level summary datasets](#season-level-summary-datasets) section at the end
> of this file.

> ‡ **Season reference dataset.** `teams` is not reshaped from per-game `final`
> JSON either: it is compiled by `python/cfb_data_build/teams.py` from the
> per-season ESPN team + conference bundles that `cfbfastR-cfb-raw` commits at
> `cfb/teams/json/{season}.json`, read over HTTP. `cfb_schedules` is likewise not
> reshaped from `final` JSON: it is compiled by
> `python/cfb_data_build/schedules_unified.py` from the CFBD `/games` endpoint
> UNIONed with this repo's own ESPN-native `schedules` artifact.

---

### play_by_play

One row per play (one row per enriched ESPN play dict in `g["plays"]`, bound across every game in the compiled season).

| col_name | col_type | col_description |
| --- | --- | --- |
| game_play_number | integer | Sequential play index within the game (1..N). |
| id | double | ESPN unique play id (e.g. 401628455102926001); exceeds 32-bit int range so it is a double. |
| sequenceNumber | integer | ESPN play sequence ordering value within the game. |
| text | character | Full play description text. |
| awayScore | integer | Away team score after this play. |
| homeScore | integer | Home team score after this play. |
| scoringPlay | logical | TRUE if the play resulted in a score (ESPN flag). |
| priority | logical | ESPN priority/highlight flag for the play. |
| modified | character | ISO timestamp of when ESPN last modified the play record. |
| wallclock | character | ISO 8601 wall-clock timestamp the play occurred. |
| teamParticipants | list | List of participant objects ({team $ref, id, order, type=offense/defense}). |
| isPenalty | logical | TRUE if ESPN classifies the play as a penalty. |
| statYardage | integer | ESPN stat yardage for the play. |
| isTurnover | logical | TRUE if ESPN classifies the play as a turnover. |
| type.id | character | ESPN play-type id code. |
| type.text | character | ESPN play-type label (e.g. "Rush", "Pass Reception", "Field Goal Good"). |
| type.abbreviation | character | ESPN play-type abbreviation (sparse/null on many plays). |
| period.number | integer | Quarter/period number of the play. |
| clock.displayValue | character | ESPN's clock stamp for this play, MM:SS display string — the end-of-play time in 2005 and 2007+, the snap time in 2004 and most of 2006. |
| start.down | integer | Down at the start of the play. |
| start.distance | integer | Yards to go for a first down at play start. |
| start.yardLine | integer | Yard line (ESPN 0-100 field) at play start. |
| start.yardsToEndzone | integer | Yards to the opponent end zone at play start. |
| start.downDistanceText | character | Down-and-distance text at play start (e.g. "1st & 10"); null on non-scrimmage plays. |
| start.shortDownDistanceText | character | Abbreviated down-and-distance text at play start; null on non-scrimmage plays. |
| start.possessionText | character | Field-position possession text at play start; null on non-scrimmage plays. |
| start.team.id | integer | ESPN team id in possession reported at play start. |
| end.down | integer | Down at the end of the play. |
| end.distance | integer | Yards to go for a first down at play end. |
| end.yardLine | integer | Yard line at play end. |
| end.yardsToEndzone | integer | Yards to the opponent end zone at play end. |
| end.downDistanceText | character | Down-and-distance text at play end; null on non-scrimmage plays. |
| end.shortDownDistanceText | character | Abbreviated down-and-distance text at play end; null on non-scrimmage plays. |
| end.possessionText | character | Field-position possession text at play end; null on non-scrimmage plays. |
| end.team.id | integer | ESPN team id in possession reported at play end. |
| scoringType.name | character | Scoring type machine name (e.g. "touchdown","field-goal"); null on non-scoring plays. |
| scoringType.displayName | character | Scoring type display name; null on non-scoring plays. |
| scoringType.abbreviation | character | Scoring type abbreviation (TD, FG, etc.); null on non-scoring plays. |
| pointAfterAttempt.id | double | PAT attempt id; null unless the play was a try. |
| pointAfterAttempt.text | character | PAT attempt description; null unless a try. |
| pointAfterAttempt.abbreviation | character | PAT attempt abbreviation; null unless a try. |
| pointAfterAttempt.value | double | PAT point value (1/2); null unless a try. |
| drive.id | character | ESPN drive id this play belongs to. |
| drive.displayResult | character | Human-readable drive result (e.g. "Touchdown","Punt"). |
| drive.isScore | logical | TRUE if the drive ended in a score. |
| drive.team.shortDisplayName | character | Offensive team short display name for the drive. |
| drive.team.displayName | character | Offensive team full display name for the drive. |
| drive.team.name | character | Offensive team nickname for the drive. |
| drive.team.abbreviation | character | Offensive team abbreviation for the drive. |
| drive.yards | integer | Net yards gained on the drive. |
| drive.offensivePlays | integer | Number of offensive plays in the drive. |
| drive.result | character | Drive result code/label. |
| drive.description | character | Drive summary description (plays, yards, time). |
| drive.shortDisplayResult | character | Abbreviated drive result. |
| drive.timeElapsed.displayValue | character | Time elapsed during the drive (MM:SS). |
| drive.start.period.number | integer | Period the drive started. |
| drive.start.period.type | character | Period type at drive start (e.g. "quarter"). |
| drive.start.yardLine | integer | Yard line where the drive started. |
| drive.start.clock.displayValue | character | Clock when the drive started (MM:SS). |
| drive.start.text | character | Drive-start field-position text. |
| drive.end.period.number | integer | Period the drive ended. |
| drive.end.period.type | character | Period type at drive end. |
| drive.end.yardLine | integer | Yard line where the drive ended. |
| drive.end.clock.displayValue | character | Clock when the drive ended (MM:SS); may be null. |
| game_id | integer | ESPN game id (stamped identity; embedded in every play). |
| season | integer | Season year (stamped identity). |
| seasonType | integer | ESPN season-type code (1=pre, 2=regular, 3=post). |
| week | integer | Season week number (stamped identity). |
| status_type_completed | logical | TRUE if the game status is completed. |
| homeTeamId | integer | ESPN home team id. |
| awayTeamId | integer | ESPN away team id. |
| homeTeamName | character | Home team location/name. |
| awayTeamName | character | Away team location/name. |
| homeTeamMascot | character | Home team mascot/nickname. |
| awayTeamMascot | character | Away team mascot/nickname. |
| homeTeamAbbrev | character | Home team abbreviation. |
| awayTeamAbbrev | character | Away team abbreviation. |
| homeTeamNameAlt | character | Alternate home team name. |
| awayTeamNameAlt | character | Alternate away team name. |
| gameSpread | double | Pregame point spread for the game. |
| homeFavorite | logical | TRUE if the home team is the betting favorite. |
| gameSpreadAvailable | logical | TRUE when `gameSpread` / `homeFavorite` are a market line, FALSE when none was found and they are the neutral default model inputs; never NA after the rev-24 rebuild. |
| overUnder | double | Pregame over/under total. |
| overUnderAvailable | logical | TRUE when `overUnder` is a market total, FALSE when it is the 55.5 default model input; never NA after the rev-24 rebuild (NA on every play before it). |
| homeTeamSpread | double | Spread expressed from the home team's perspective. |
| clock.minutes | integer | Minutes component of ESPN's clock stamp for this play (see `clock.displayValue` for what the stamp means by era). |
| clock.seconds | integer | Seconds component of ESPN's clock stamp for this play (see `clock.displayValue` for what the stamp means by era). |
| half | integer | Half of play (1 or 2; OT continues numbering). |
| lag_half | integer | Half value of the previous play; null on first play. |
| lead_half | integer | Half value of the next play. |
| start.TimeSecsRem | integer | Seconds remaining in the half from ESPN's clock stamp for this play — the end-of-play time in 2005 and 2007+, the snap time in 2004 and most of 2006; tops out at 1800. |
| start.adj_TimeSecsRem | integer | `start.TimeSecsRem` adjusted to seconds remaining in the game (EPA model input); same clock stamp, so the same per-era meaning. |
| orig_play_type | character | Original ESPN play-type label before any mid-pipeline reclassification. |
| lead_text | character | Description text of the next play. |
| lead_start_team | character | Possessing team text on the next play. |
| lead_start_yardsToEndzone | integer | Yards to end zone at the start of the next play. |
| lead_start_down | integer | Down at the start of the next play. |
| lead_start_distance | integer | Distance to go at the start of the next play. |
| lead_scoringPlay | logical | Whether the next play is a scoring play. |
| text_dupe | logical | TRUE if the play text duplicates an adjacent play (dedupe flag). |
| start.pos_team.id | integer | Offensive (possession) team id at play start. |
| start.def_pos_team.id | integer | Defensive team id at play start. |
| end.def_pos_team.id | integer | Defensive team id at play end. |
| end.pos_team.id | integer | Offensive (possession) team id at play end. |
| start.pos_team.name | character | Offensive team name at play start. |
| start.def_pos_team.name | character | Defensive team name at play start. |
| end.pos_team.name | character | Offensive team name at play end. |
| end.def_pos_team.name | character | Defensive team name at play end. |
| start.is_home | logical | TRUE if the possession team at play start is the home team. |
| end.is_home | logical | TRUE if the possession team at play end is the home team. |
| homeTimeoutCalled | logical | TRUE if the home team called a timeout on this play. |
| awayTimeoutCalled | logical | TRUE if the away team called a timeout on this play. |
| end.homeTeamTimeouts | integer | Home timeouts remaining at play end. |
| end.awayTeamTimeouts | integer | Away timeouts remaining at play end. |
| start.homeTeamTimeouts | integer | Home timeouts remaining at play start. |
| start.awayTeamTimeouts | integer | Away timeouts remaining at play start. |
| end.TimeSecsRem | integer | Seconds remaining in the half carried as this play's end state; currently the preceding row's clock stamp. |
| end.adj_TimeSecsRem | integer | `end.TimeSecsRem` adjusted to seconds remaining in the game; same caveat — currently the preceding row's clock stamp. |
| start.posTeamTimeouts | integer | Offensive team timeouts remaining at play start. |
| start.defPosTeamTimeouts | integer | Defensive team timeouts remaining at play start. |
| end.posTeamTimeouts | integer | Offensive team timeouts remaining at play end. |
| end.defPosTeamTimeouts | integer | Defensive team timeouts remaining at play end. |
| firstHalfKickoffTeamId | integer | Team id that received/kicked the opening kickoff (used for 2H possession logic). |
| period | integer | Quarter/period number (duplicate of period.number, flattened). |
| start.yard | integer | Absolute yard (0-100) at play start. |
| end.yard | integer | Absolute yard (0-100) at play end. |
| lag_scoringPlay | logical | Whether the previous play was a scoring play; null on first play. |
| end_of_half | logical | TRUE if the play ends the half; null where undefined. |
| down_1 | logical | TRUE if the play started on 1st down. |
| down_2 | logical | TRUE if the play started on 2nd down. |
| down_3 | logical | TRUE if the play started on 3rd down. |
| down_4 | logical | TRUE if the play started on 4th down. |
| down_1_end | logical | TRUE if the play ended on 1st down. |
| down_2_end | logical | TRUE if the play ended on 2nd down. |
| down_3_end | logical | TRUE if the play ended on 3rd down. |
| down_4_end | logical | TRUE if the play ended on 4th down. |
| scoring_play | logical | Derived scoring-play flag. |
| td_play | logical | TRUE if the play involved a touchdown. |
| touchdown | logical | TRUE if a touchdown was scored on the play. |
| td_check | logical | Internal touchdown-detection helper flag. |
| safety | logical | TRUE if a safety occurred. |
| fumble_vec | logical | TRUE if a fumble occurred on the play. |
| forced_fumble | logical | TRUE if the fumble was forced. |
| kickoff_play | logical | TRUE if the play is a kickoff. |
| kickoff_tb | logical | TRUE if the kickoff resulted in a touchback. |
| kickoff_onside | logical | TRUE if the kickoff was an onside attempt. |
| kickoff_oob | logical | TRUE if the kickoff went out of bounds. |
| kickoff_fair_catch | logical | TRUE if the kickoff was fair-caught. |
| kickoff_downed | logical | TRUE if the kickoff was downed. |
| kick_play | logical | TRUE if the play is a kick (kickoff or punt) play. |
| kickoff_safety | logical | TRUE if the kickoff resulted in a safety. |
| punt | logical | TRUE if the play is a punt. |
| punt_play | logical | TRUE if the play is a punt play. |
| punt_tb | logical | TRUE if the punt resulted in a touchback. |
| punt_oob | logical | TRUE if the punt went out of bounds. |
| punt_fair_catch | logical | TRUE if the punt was fair-caught. |
| punt_downed | logical | TRUE if the punt was downed. |
| punt_safety | logical | TRUE if the punt resulted in a safety. |
| punt_blocked | logical | TRUE if the punt was blocked. |
| penalty_safety | logical | TRUE if a penalty resulted in a safety. |
| rush | logical | TRUE if the play is a rush. |
| pass | logical | TRUE if the play is a pass. |
| sack_vec | logical | TRUE if a sack occurred (vector form; canonical column is `sack`). |
| pos_team | integer | Offensive (possession) team id for the play. |
| def_pos_team | integer | Defensive team id for the play. |
| is_home | logical | TRUE if the possession team is the home team. |
| lag_HA_score_diff | integer | Home-minus-away score differential on the previous play; null on first. |
| HA_score_diff | integer | Home-minus-away score differential after this play. |
| net_HA_score_pts | integer | Net change in home-minus-away points on this play; null where undefined. |
| H_score_diff | integer | Home score differential; null where undefined. |
| A_score_diff | integer | Away score differential; null where undefined. |
| lag_homeScore | integer | Home score on the previous play. |
| lag_awayScore | integer | Away score on the previous play. |
| start.homeScore | integer | Home score at play start. |
| start.awayScore | integer | Away score at play start. |
| end.homeScore | integer | Home score at play end. |
| end.awayScore | integer | Away score at play end. |
| pos_team_score | integer | Offensive team score for the play. |
| def_pos_team_score | integer | Defensive team score for the play. |
| start.pos_team_score | integer | Offensive team score at play start. |
| start.def_pos_team_score | integer | Defensive team score at play start. |
| start.pos_score_diff | integer | Offense-minus-defense score differential at play start. |
| end.pos_team_score | integer | Offensive team score at play end. |
| end.def_pos_team_score | integer | Defensive team score at play end. |
| end.pos_score_diff | integer | Offense-minus-defense score differential at play end. |
| lag_pos_team | integer | Possession team id on the previous play. |
| lead_pos_team | integer | Possession team id on the next play; null at game end. |
| lead_pos_team2 | integer | Possession team id two plays ahead; null near game end. |
| pos_score_diff | integer | Offense-minus-defense score differential for the play. |
| lag_pos_score_diff | integer | Possession score differential on the previous play. |
| pos_score_pts | integer | Points scored on the play from the possession team's perspective (e.g. -7,+3,+7). |
| pos_score_diff_start | integer | Possession score differential at play start. |
| start.pos_team_receives_2H_kickoff | logical | TRUE if the possession team receives the second-half kickoff (at play start). |
| end.pos_team_receives_2H_kickoff | logical | TRUE if the possession team receives the second-half kickoff (at play end). |
| change_of_poss | logical | TRUE if possession changed on the play. |
| penalty_flag | logical | TRUE if a penalty was flagged. |
| penalty_declined | logical | TRUE if the penalty was declined. |
| penalty_no_play | logical | TRUE if the penalty negated the play. |
| penalty_offset | logical | TRUE if offsetting penalties occurred. |
| penalty_1st_conv | logical | TRUE if the penalty produced a first down. |
| penalty_in_text | logical | TRUE if a penalty is mentioned in the play text. |
| penalty_detail | character | Parsed penalty detail; null when no penalty. |
| penalty_text | character | Penalty text extracted from the play description; null when none. |
| yds_penalty | character | Penalty yardage (string as enriched; null when none). |
| sack | logical | TRUE if the play was a sack. |
| int | logical | TRUE if the play was an interception. |
| int_td | logical | TRUE if the interception was returned for a touchdown. |
| completion | logical | TRUE if the pass was completed. |
| pass_attempt | logical | TRUE if the play was a pass attempt. |
| target | logical | TRUE if a receiver was targeted. |
| pass_breakup | logical | TRUE if a pass breakup occurred. |
| pass_td | logical | TRUE if the play was a passing touchdown. |
| rush_td | logical | TRUE if the play was a rushing touchdown. |
| turnover_vec | logical | TRUE if a turnover occurred (vector form). |
| offense_score_play | logical | TRUE if the offense scored on the play. |
| defense_score_play | logical | TRUE if the defense scored on the play. |
| downs_turnover | logical | TRUE if possession changed on downs. |
| yds_punted | integer | Yards the ball was punted; null when not a punt. |
| yds_punt_gained | integer | Net punt yards gained; null when not a punt. |
| fg_attempt | logical | TRUE if the play was a field-goal attempt. |
| fg_made | logical | TRUE if the field goal was made. |
| yds_fg | integer | Field-goal distance in yards; null when not a FG. |
| pos_unit | character | Offensive unit label (e.g. offense/special teams). |
| def_pos_unit | character | Defensive unit label. |
| lead_play_type | character | Play type of the next play; null at game end. |
| sp | logical | TRUE if the play is a special-teams play. |
| play | logical | TRUE if the row is an actual play (vs administrative). |
| scrimmage_play | logical | TRUE if the play is a scrimmage (offensive) play. |
| change_of_pos_team | logical | TRUE if the possession team changed on the play. |
| pos_score_diff_end | integer | Possession score differential at play end. |
| fumble_lost | logical | TRUE if a fumble was lost. |
| fumble_recovered | logical | TRUE if a fumble was recovered. |
| yds_rushed | integer | Rushing yards on the play; null when not a rush. |
| yds_receiving | integer | Receiving yards on the play; null when not a reception. |
| yds_int_return | integer | Interception return yards; null when no INT. |
| yds_kickoff | integer | Kickoff distance in yards; null when not a kickoff. |
| yds_kickoff_return | integer | Kickoff return yards; null when no return. |
| yds_punt_return | integer | Punt return yards; null when no return. |
| yds_punted_source | character | Provenance of `yds_punted`: `text` (stated in the play text, including a flag convention such as a blocked punt's 0), `derived` (filled from field position by the upstream special-teams derivation), or null when there is no value. |
| yds_kickoff_source | character | Provenance of `yds_kickoff`, same values as `yds_punted_source`. |
| yds_punt_return_source | character | Provenance of `yds_punt_return`, same values as `yds_punted_source`; `derived` covers a punt whose text states no outcome, or only a returner stepping out of bounds with no yardage. |
| yds_fumble_return | character | Fumble return yards; null in this fixture (no fumble return). |
| yds_sacked | integer | Yards lost on a sack; null when not a sack. |
| sack_players | character | Names of players credited with the sack; null when not a sack. |
| passer_player_name | character | Passer name; null when not a pass. |
| rusher_player_name | character | Rusher name; null when not a rush. |
| receiver_player_name | character | Targeted receiver name; null when not a reception. |
| sack_player_name | character | Primary sacking player name; null when not a sack. |
| sack_player_name2 | character | Second sacking player name; null in this fixture. |
| pass_breakup_player_name | character | Player credited with the pass breakup; null in this fixture. |
| interception_player_name | character | Intercepting player name; null in this fixture (no INT). |
| fg_kicker_player_name | character | Field-goal kicker name; null in this fixture. |
| fg_block_player_name | character | Player who blocked the field goal; null in this fixture. |
| fg_return_player_name | character | Player returning a blocked/missed field goal; null in this fixture. |
| kickoff_player_name | character | Kicker name on the kickoff; null when not a kickoff. |
| kickoff_return_player_name | character | Kickoff returner name; null in this fixture. |
| punter_player_name | character | Punter name; null when not a punt. |
| punt_block_player_name | character | Player who blocked the punt; null in this fixture. |
| punt_return_player_name | character | Punt returner name; null when not a return. |
| punt_block_return_player_name | character | Player returning a blocked punt; null in this fixture. |
| fumble_player_name | character | Player who fumbled; null when no fumble. |
| fumble_forced_player_name | character | Player who forced the fumble; null in this fixture. |
| fumble_recovered_player_name | character | Player who recovered the fumble; null when no fumble. |
| new_down | integer | Resulting down after the play. |
| new_distance | integer | Resulting distance to go after the play. |
| middle_8 | logical | TRUE if the play falls in the "middle 8" (last 4 min H1 / first 4 min H2). |
| rz_play | logical | TRUE if the play is in the red zone. |
| under_2 | logical | TRUE if under two minutes remain in the half. |
| goal_to_go | logical | TRUE if it is a goal-to-go situation. |
| scoring_opp | logical | TRUE if the play is in a scoring-opportunity area. |
| stuffed_run | logical | TRUE if a rush gained <= 0 yards. |
| stopped_run | logical | TRUE if a rush was stopped short (stuffed/limited). |
| opportunity_run | logical | TRUE if a rush reached the line of scrimmage cleanly (opportunity-rate metric). |
| highlight_run | logical | TRUE if the rush qualifies as a highlight (breakaway) run. |
| adj_rush_yardage | integer | Adjusted/capped rush yardage used in line-yard decomposition; null when not a rush. |
| line_yards | double | Offensive-line-credited rushing yards (line yards); null when not a rush. |
| second_level_yards | double | Rushing yards gained 5-10 yards past the line; null when not a rush. |
| open_field_yards | integer | Rushing yards gained 10+ yards past the line; null when not a rush. |
| highlight_yards | double | Highlight (breakaway) rushing yards credited to the back; null when not a rush. |
| opp_highlight_yards | double | Opponent-perspective highlight rushing yards; null when not applicable. |
| short_rush_success | logical | TRUE if a short-yardage rush succeeded; null when not applicable. |
| short_rush_attempt | logical | TRUE if the play was a short-yardage rush attempt; null when not applicable. |
| power_rush_success | logical | TRUE if a power-situation rush converted; null when not applicable. |
| power_rush_attempt | logical | TRUE if the play was a power-situation rush attempt; null when not applicable. |
| early_down | logical | TRUE if the play occurred on an early down (1st/2nd). |
| late_down | logical | TRUE if the play occurred on a late down (3rd/4th). |
| early_down_pass | logical | TRUE if an early-down pass. |
| early_down_rush | logical | TRUE if an early-down rush. |
| late_down_pass | logical | TRUE if a late-down pass. |
| late_down_rush | logical | TRUE if a late-down rush. |
| standard_down | logical | TRUE if the play is a standard down. |
| passing_down | logical | TRUE if the play is a passing down. |
| TFL | logical | TRUE if the play was a tackle for loss. |
| TFL_pass | logical | TRUE if a TFL on a pass play (e.g. sack). |
| TFL_rush | logical | TRUE if a TFL on a rush play. |
| havoc | logical | TRUE if the play was a havoc event (TFL, PBU, forced fumble, INT). |
| start.pos_team_spread | double | Possession-team spread at play start. |
| start.elapsed_share | double | Share of game time elapsed at play start (0-1). |
| start.spread_time | double | Spread x time-remaining interaction term at play start (WP model input). |
| end.pos_team_spread | double | Possession-team spread at play end. |
| end.elapsed_share | double | Share of game time elapsed at play end (0-1). |
| end.spread_time | double | Spread x time-remaining interaction term at play end. |
| down | integer | Down for the play (canonical). |
| distance | integer | Distance to go for the play (canonical). |
| start.yardsToEndzone.touchback | integer | Yards to end zone assuming a touchback at play start. |
| EP_start_touchback | double | Expected points at the start assuming a touchback. |
| EP_start | double | Expected points at the start of the play. |
| EP_end | double | Expected points at the end of the play. |
| lag_EP_end | double | Expected points at the end of the previous play; null on first. |
| lag_change_of_pos_team | logical | Whether possession changed on the previous play. |
| EP_between | double | Expected-points adjustment between plays; null where undefined. |
| EPA | double | Expected points added on the play. |
| def_EPA | double | Defensive EPA (negated offensive EPA). |
| EPA_scrimmage | double | EPA restricted to scrimmage plays; null otherwise. |
| EPA_rush | double | EPA on rush plays; null otherwise. |
| EPA_pass | double | EPA on pass plays; null otherwise. |
| EPA_explosive | logical | TRUE if the play was an explosive play by EPA. |
| EPA_non_explosive | double | EPA on non-explosive plays; null otherwise. |
| EPA_explosive_pass | logical | TRUE if an explosive pass by EPA. |
| EPA_explosive_rush | logical | TRUE if an explosive rush by EPA. |
| first_down_created | logical | TRUE if the play created a first down. |
| EPA_success | logical | TRUE if the play was successful by EPA (>0). |
| EPA_success_early_down | logical | TRUE if a successful early-down play by EPA. |
| EPA_success_early_down_pass | logical | TRUE if a successful early-down pass by EPA. |
| EPA_success_early_down_rush | logical | TRUE if a successful early-down rush by EPA. |
| EPA_success_late_down | logical | TRUE if a successful late-down play by EPA. |
| EPA_success_late_down_pass | logical | TRUE if a successful late-down pass by EPA. |
| EPA_success_late_down_rush | logical | TRUE if a successful late-down rush by EPA. |
| EPA_success_standard_down | logical | TRUE if a successful standard-down play by EPA. |
| EPA_success_passing_down | logical | TRUE if a successful passing-down play by EPA. |
| EPA_success_pass | logical | TRUE if a successful pass by EPA. |
| EPA_success_rush | logical | TRUE if a successful rush by EPA. |
| EPA_success_EPA | double | EPA value on successful plays; null otherwise. |
| EPA_success_standard_down_EPA | double | EPA value on successful standard-down plays; null otherwise. |
| EPA_success_passing_down_EPA | double | EPA value on successful passing-down plays; null otherwise. |
| EPA_success_pass_EPA | double | EPA value on successful passes; null otherwise. |
| EPA_success_rush_EPA | double | EPA value on successful rushes; null otherwise. |
| EPA_middle_8_success | logical | TRUE if a successful middle-8 play by EPA. |
| EPA_middle_8_success_pass | logical | TRUE if a successful middle-8 pass by EPA. |
| EPA_middle_8_success_rush | logical | TRUE if a successful middle-8 rush by EPA. |
| EPA_penalty | double | EPA attributed to penalty plays; null otherwise. |
| EPA_sp | double | EPA on special-teams plays. |
| EPA_fg | double | EPA on field-goal plays; null otherwise. |
| EPA_punt | double | EPA on punt plays; null otherwise. |
| EPA_kickoff | double | EPA on kickoff plays; null otherwise. |
| start.ExpScoreDiff_touchback | double | Expected score differential at play start assuming a touchback. |
| start.ExpScoreDiff | double | Expected score differential at play start (WP model input). |
| start.ExpScoreDiff_Time_Ratio_touchback | double | ExpScoreDiff/time ratio at play start assuming a touchback. |
| start.ExpScoreDiff_Time_Ratio | double | ExpScoreDiff/time ratio at play start. |
| end.ExpScoreDiff | double | Expected score differential at play end. |
| end.ExpScoreDiff_Time_Ratio | double | ExpScoreDiff/time ratio at play end. |
| wp_before | double | Win probability for the possession team before the play. |
| wp_touchback | double | Win probability assuming a touchback. |
| wp_after | double | Win probability for the possession team after the play. |
| def_wp_before | double | Defensive team win probability before the play. |
| home_wp_before | double | Home team win probability before the play. |
| away_wp_before | double | Away team win probability before the play. |
| lead_wp_before | double | Win probability before the next play; null at game end. |
| lead_wp_before2 | double | Win probability before two plays ahead; null near game end. |
| def_wp_after | double | Defensive team win probability after the play. |
| home_wp_after | double | Home team win probability after the play. |
| away_wp_after | double | Away team win probability after the play. |
| wpa | double | Win probability added on the play. |
| drive_start | double | Drive-start field-position / time marker. |
| drive_stopped | logical | TRUE if the drive was stopped (no score). |
| drive_play_index | integer | Index of this play within its drive. |
| drive_offense_plays | integer | Number of offensive plays in the drive. |
| prog_drive_EPA | double | Cumulative (progressive) EPA over the drive up to this play; null early. |
| prog_drive_WPA | double | Cumulative (progressive) WPA over the drive up to this play. |
| drive_offense_yards | integer | Cumulative offensive yards in the drive. |
| drive_total_yards | integer | Total drive yardage. |
| qbr_epa | double | QBR-style EPA contribution for the play. |
| weight | double | Play weight used in QBR/EPA aggregation. |
| non_fumble_sack | logical | TRUE if a sack occurred without a fumble. |
| sack_epa | double | EPA attributed to sacks; null otherwise. |
| pass_epa | double | EPA attributed to passes (QBR split); null otherwise. |
| rush_epa | double | EPA attributed to rushes (QBR split); null otherwise. |
| pen_epa | double | EPA attributed to penalties (QBR split); null otherwise. |
| sack_weight | double | QBR weight for sack component; null otherwise. |
| pass_weight | double | QBR weight for pass component; null otherwise. |
| rush_weight | double | QBR weight for rush component; null otherwise. |
| pen_weight | double | QBR weight for penalty component; null otherwise. |
| action_play | logical | TRUE if the row is an action (non-administrative) play. |
| athlete_name | character | Primary athlete name associated with the play; null when none. |

_Release tag: `espn_cfb_pbp`_

---

### qa

Report-only data-integrity gate (V2). One row per game: the verdict of
`sportsdataverse.validation.validate_game()` over the game's enriched plays, against the
packaged invariant rule table. It judges the other datasets rather than describing a
section of `final.json`, and **nothing in the build fails on it** — `blocking` is `false`
in this revision, and the threshold is a ratchet target, not a gate.

Each season's asset ships with a `espn_cfb_qa_{season}_summary.json` sidecar carrying the
season aggregate (`games`, `games_error_free`, `error_free_share`, `max_error_share`,
`threshold_exceeded`, `blocking`, `counts_by_rule`) and the pre-publish **drift** findings:
`schema_contract`, `null_rate`, `constant_column` and `rate_anomaly`, computed when the
season's pbp is built, against the `espn_cfb_pbp` season asset it is about to replace.
`drift_checked` is `false` when there was no such comparison (a first publish, or a release that
could not be read). Sidecars without `drift_checked` compared the new asset with itself, so
their empty `drift` says nothing.

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game id. |
| league | character | Always `cfb`. |
| source | character | Source the plays were processed from (`espn`). |
| season | integer | Season (starting year). |
| processing_version | character | The `processing_version` stamped on the `final.json` the row judged. |
| n_rows | integer | Plays validated. |
| ok | logical | `TRUE` when no rule fired at `error` severity. |
| n_errors | integer | Rules that fired at `error` severity. |
| n_warnings | integer | Rules that fired at `warn` severity. |
| failed_rule_ids | character | Comma-joined `error` rule ids (flat string so parquet/csv/rds share one schema). |
| warned_rule_ids | character | Comma-joined `warn` rule ids. |
| built_at | character | UTC timestamp the row was produced. |
| week | integer | Week, stamped like every other per-game dataset. |

### team_box

One row per team (2 per game) — `g["boxscore"]["teams"][i]` reshaped so each ESPN team stat `name` becomes a column holding that stat's `displayValue`, plus team identity, home/away, and stamped identity columns.

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game identifier, stamped from the source JSON (`gameId`/`header.id`); identical for both team rows of a game. |
| season | integer | Season year, stamped from `season.year` / `header.season.year` (e.g. 2024). |
| week | integer | Season week number, stamped from the game's `week` (e.g. 1). |
| team_id | integer | ESPN team id from `team.id` (integer-valued string in JSON, e.g. 2006, 194). |
| team_display_name | character | Team display name from `team.displayName` (e.g. "Akron Zips", "Ohio State Buckeyes"). |
| home_away | character | Whether this team is "home" or "away" for the game, from `homeAway`. |
| first_downs | character | Total first downs (stat `firstDowns`, label "1st Downs"); displayValue is an integer-as-string. |
| third_down_eff | character | Third-down conversion efficiency (stat `thirdDownEff`, label "3rd down efficiency") as a "made-attempts" string, e.g. "4-16". |
| fourth_down_eff | character | Fourth-down conversion efficiency (stat `fourthDownEff`, label "4th down efficiency") as a "made-attempts" string, e.g. "2-3". |
| total_yards | character | Total offensive yards (stat `totalYards`, label "Total Yards"); integer-as-string. |
| net_passing_yards | character | Net passing yards (stat `netPassingYards`, label "Passing"); integer-as-string. |
| completion_attempts | character | Pass completions over attempts (stat `completionAttempts`, label "Comp/Att") as a "comp/att" string, e.g. "18/29". |
| yards_per_pass | character | Yards gained per pass attempt (stat `yardsPerPass`, label "Yards per pass") as a decimal string, e.g. "4.5". |
| rushing_yards | character | Total rushing yards (stat `rushingYards`, label "Rushing"); integer-as-string. |
| rushing_attempts | character | Total rushing attempts (stat `rushingAttempts`, label "Rushing Attempts"); integer-as-string. |
| yards_per_rush_attempt | character | Yards gained per rush attempt (stat `yardsPerRushAttempt`, label "Yards per rush") as a decimal string, e.g. "1.3". |
| total_penalties_yards | character | Penalties committed and penalty yards (stat `totalPenaltiesYards`, label "Penalties") as a "count-yards" string, e.g. "5-35". |
| turnovers | character | Total turnovers committed (stat `turnovers`, label "Turnovers"); integer-as-string. |
| fumbles_lost | character | Fumbles lost (stat `fumblesLost`, label "Fumbles lost"); integer-as-string. |
| interceptions | character | Interceptions thrown (stat `interceptions`, label "Interceptions thrown"); integer-as-string. |
| possession_time | character | Time of possession (stat `possessionTime`, label "Possession") as an "MM:SS" string, e.g. "34:03". |

_Release tag: `espn_cfb_team_box`_

---

### player_box

One row per player per stat category (athlete x category) per game, bound across all games in a season.

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game id, stamped from `g$header$id` (e.g. 401628455). Same for every row of one game. |
| season | integer | Season year, stamped from `g$header$season$year` (e.g. 2024). |
| week | integer | Season week, stamped from `g$header$week` (e.g. 1). Added by season-compile loaders; expected per endpoint shape. |
| team_id | integer | ESPN team id of the team the player belongs to, from `players[].team$id` (e.g. 2006). |
| category | character | Stat group name from `statistics[]$name`: one of passing, rushing, receiving, fumbles, defensive, interceptions, kickReturns, puntReturns, kicking, punting. Identifies which key block this row populates. |
| athlete_id | integer | ESPN athlete id from `$athlete$id`. Integer-valued though delivered as a string upstream. |
| athlete_name | character | Athlete display name from `$athlete$displayName`. |
| completions_passing_attempts | character | passing C/ATT — completions/attempts as a single slash-joined string (e.g. "9/13"). |
| passing_yards | character | passing YDS — passing yards (e.g. "68"). |
| yards_per_pass_attempt | character | passing AVG — yards per pass attempt (e.g. "5.2"). |
| passing_touchdowns | character | passing TD — passing touchdowns. |
| interceptions | character | Shared key: passing INT (interceptions thrown by passer) OR interceptions category INT (interceptions made on defense), depending on the row's category. |
| adj_qbr | character | passing QBR — ESPN Adjusted Total QBR for the passer (e.g. "74.0"). |
| rushing_attempts | character | rushing CAR — rushing attempts (carries). |
| rushing_yards | character | rushing YDS — rushing yards. |
| yards_per_rush_attempt | character | rushing AVG — yards per rush attempt. |
| rushing_touchdowns | character | rushing TD — rushing touchdowns. |
| long_rushing | character | rushing LONG — longest run, in yards. |
| receptions | character | receiving REC — receptions. |
| receiving_yards | character | receiving YDS — receiving yards. |
| yards_per_reception | character | receiving AVG — yards per reception. |
| receiving_touchdowns | character | receiving TD — receiving touchdowns. |
| long_reception | character | receiving LONG — longest reception, in yards. |
| fumbles | character | fumbles FUM — total fumbles. |
| fumbles_lost | character | fumbles LOST — fumbles lost to the opponent. |
| fumbles_recovered | character | fumbles REC — fumbles recovered. |
| total_tackles | character | defensive TOT — total tackles. |
| solo_tackles | character | defensive SOLO — solo (unassisted) tackles. |
| sacks | character | defensive SACKS — sacks (may be fractional, e.g. "1.5"). |
| tackles_for_loss | character | defensive TFL — tackles for loss. |
| passes_defended | character | defensive PD — passes defended/broken up. |
| hurries | character | defensive QB HUR — quarterback hurries. |
| defensive_touchdowns | character | defensive TD — defensive touchdowns scored. |
| interception_yards | character | interceptions YDS — return yards on interceptions. Empty in this fixture (0 athletes in the interceptions category); expected per endpoint shape. |
| interception_touchdowns | character | interceptions TD — touchdowns scored on interception returns. Empty in this fixture; expected per endpoint shape. |
| kick_returns | character | kickReturns NO — number of kick returns. Empty in this fixture (0 athletes); expected per endpoint shape. |
| kick_return_yards | character | kickReturns YDS — kick return yards. Empty in this fixture; expected. |
| yards_per_kick_return | character | kickReturns AVG — yards per kick return. Empty in this fixture; expected. |
| long_kick_return | character | kickReturns LONG — longest kick return. Empty in this fixture; expected. |
| kick_return_touchdowns | character | kickReturns TD — kick return touchdowns. Empty in this fixture; expected. |
| punt_returns | character | puntReturns NO — number of punt returns. Empty in this fixture (0 athletes); expected per endpoint shape. |
| punt_return_yards | character | puntReturns YDS — punt return yards. Empty in this fixture; expected. |
| yards_per_punt_return | character | puntReturns AVG — yards per punt return. Empty in this fixture; expected. |
| long_punt_return | character | puntReturns LONG — longest punt return. Empty in this fixture; expected. |
| punt_return_touchdowns | character | puntReturns TD — punt return touchdowns. Empty in this fixture; expected. |
| field_goals_made_field_goal_attempts | character | kicking FG — field goals made/attempts as a slash-joined string (e.g. "2/2"). |
| field_goal_pct | character | kicking PCT — field goal percentage (e.g. "100.0"). |
| long_field_goal_made | character | kicking LONG — longest field goal made, in yards. |
| extra_points_made_extra_point_attempts | character | kicking XP — extra points made/attempts as a slash-joined string (e.g. "0/0"). |
| total_kicking_points | character | kicking PTS — total kicking points scored. |
| punts | character | punting NO — number of punts. |
| punt_yards | character | punting YDS — total punt yards. |
| gross_avg_punt_yards | character | punting AVG — gross average yards per punt (e.g. "48.2"). |
| touchbacks | character | punting TB — punts resulting in touchbacks. |
| punts_inside20 | character | punting In 20 — punts downed inside the opponent 20-yard line. |
| long_punt | character | punting LONG — longest punt, in yards. |

_Release tag: `espn_cfb_player_box`_

---

### adv_team

One row per team per game (two rows per game), bound across all games in the compiled season.

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game id, stamped onto every row during the season-wide bind (from top-level `id`/`gameId`). |
| season | integer | Season year, stamped during the bind (from top-level `season`). |
| week | integer | Week number, stamped during the bind (from `header.week`/top-level `week`). |
| pos_team | integer | ESPN team id of the possessing/offensive team this row summarizes (the group-by key; cast to Int32 upstream). |
| rushing_highlight_yards_per_opp | double | Mean opportunity-adjusted highlight yards per opportunity rush (over rushes that were opportunity runs). |
| total_pen_yards | integer | Total penalty yardage (sum of statYardage on penalty-flagged plays). |
| EPA_penalty | double | Sum of EPA attributable to penalties. |
| penalty_first_downs_created | integer | Count of penalty-induced first-down conversions. |
| penalty_first_downs_created_rate | double | Mean (rate) of penalty-induced first-down conversions over penalty plays. |
| special_teams_plays | integer | Count of special-teams plays. |
| EPA_sp | double | Total special-teams EPA. |
| EPA_special_teams | double | Total special-teams EPA (alias of EPA_sp). |
| field_goals | integer | Count of field-goal attempts. |
| EPA_fg | double | Total EPA from field-goal attempts. |
| punt_plays | integer | Count of punt plays. |
| EPA_punt | double | Total EPA from punt plays. |
| kickoff_plays | integer | Count of kickoff plays. |
| EPA_kickoff | double | Total EPA from kickoff plays. |
| rushes | integer | Count of rushing scrimmage plays. |
| rush_yards | double | Total rushing yards (sum of yds_rushed). |
| yards_per_rush | double | Mean rushing yards per rush attempt. |
| rushing_power_rate | double | Rate of rushes that were power-run attempts. |
| rushing_first_downs_created | integer | First downs created on rushing scrimmage plays. |
| rushing_first_downs_created_rate | double | Mean (rate) of first downs created per rush. |
| EPA_rushing_overall | double | Total EPA on rushing scrimmage plays. |
| EPA_rushing_per_play | double | Mean EPA per rush. |
| EPA_explosive_rushing | integer | Count of explosive rushing plays (sum of EPA_explosive flag on rushes). |
| EPA_explosive_rushing_rate | double | Rate of explosive rushes. |
| EPA_non_explosive_rushing | double | Total EPA on non-explosive rushing plays. |
| EPA_non_explosive_rushing_per_play | double | Mean EPA per non-explosive rush. |
| passes | integer | Count of passing scrimmage plays. |
| pass_yards | double | Total receiving/passing yards (sum of yds_receiving). |
| yards_per_pass | double | Mean passing yards per pass play. |
| passing_first_downs_created | integer | First downs created on passing scrimmage plays. |
| passing_first_downs_created_rate | double | Mean (rate) of first downs created per pass. |
| EPA_passing_overall | double | Total EPA on passing scrimmage plays. |
| EPA_passing_per_play | double | Mean EPA per pass. |
| EPA_explosive_passing | integer | Count of explosive passing plays. |
| EPA_explosive_passing_rate | double | Rate of explosive passes. |
| EPA_non_explosive_passing | double | Total EPA on non-explosive passing plays. |
| EPA_non_explosive_passing_per_play | double | Mean EPA per non-explosive pass. |
| scrimmage_plays | integer | Count of scrimmage plays (offensive plays from scrimmage). |
| EPA_overall_off | double | Total offensive EPA on scrimmage plays. |
| EPA_overall_offense | double | Total offensive EPA on scrimmage plays (alias of EPA_overall_off). |
| EPA_per_play | double | Mean EPA per scrimmage play. |
| EPA_non_explosive | double | Total EPA on non-explosive scrimmage plays. |
| EPA_non_explosive_per_play | double | Mean EPA per non-explosive scrimmage play. |
| EPA_explosive | integer | Count of explosive scrimmage plays. |
| EPA_explosive_rate | double | Rate of explosive scrimmage plays. |
| passes_rate | double | Pass rate over scrimmage plays (mean of pass flag). |
| off_yards | integer | Total offensive yards on scrimmage plays (sum of statYardage). |
| total_off_yards | integer | Total offensive yards on scrimmage plays (alias of off_yards). |
| yards_per_play | double | Mean yards per scrimmage play. |
| EPA_plays | integer | Count of EPA-eligible plays (sum of play flag, all plays). |
| total_yards | integer | Total yardage across all plays (sum of statYardage, base box). |
| EPA_overall_total | double | Total EPA across all plays. |
| rushes_rate | double | Rush rate over scrimmage plays (mean of rush flag). |
| first_downs_created | integer | Total first downs created over scrimmage plays. |
| first_downs_created_rate | double | Mean (rate) of first downs created per scrimmage play. |
| EPA_rushing_power | double | Total EPA on power-run rushing attempts. |
| EPA_rushing_power_per_play | double | Mean EPA per power-run rushing attempt. |
| rushing_power_success | integer | Count of successful power-run rushes. |
| rushing_power_success_rate | double | Power-run success rate. |
| rushing_power | integer | Count of power-run rushing attempts. |
| rushing_stuff | integer | Count of rushes stuffed (no/negative gain at the line). |
| rushing_stuff_rate | double | Stuffed-run rate over rushes. |
| rushing_stopped | integer | Count of rushes stopped (short of expected gain). |
| rushing_stopped_rate | double | Stopped-run rate over rushes. |
| rushing_opportunity | integer | Count of opportunity runs (rushes reaching the opportunity-yardage threshold). |
| rushing_opportunity_rate | double | Opportunity-run rate over rushes. |
| rushing_highlight | integer | Count of highlight runs (rushes that broke into highlight-yardage territory). |
| rushing_highlight_rate | double | Highlight-run rate over rushes. |
| rushing_highlight_yards | double | Total highlight yards (yards gained beyond the line/second-level on highlight runs). |
| line_yards | double | Total line yards (offensive-line-credited rushing yardage). |
| line_yards_per_carry | double | Mean line yards per rush attempt. |
| second_level_yards | double | Total second-level rushing yards (5-10 yards past LOS). |
| open_field_yards | double | Total open-field rushing yards (beyond 10 yards past LOS). |

_Release tag: `espn_cfb_adv_team`_

---

### adv_passing

_Grain: one row per (team, passer) within a game; bound across a season, one row per passer per game._

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game id, stamped onto every row during the season-wide bind (source `gameId`, e.g. 401628455). |
| season | integer | Season year the game belongs to, stamped during the bind (e.g. 2024). |
| week | integer | Week number within the season, stamped during the bind (e.g. 1). |
| pos_team | integer | ESPN team id of the passer's offense (possession team); cast to Int32 in source. |
| passer_player_name | character | Passer's display name; literal `"TEAM"` for team-charged passing plays (e.g. intentional grounding) not attributed to an individual. |
| Comp | integer | Completions: sum of completed pass attempts for this passer in the game. |
| Att | integer | Pass attempts: sum of pass attempts for this passer. |
| Yds | double | Passing yards for this passer, aggregated from receiving yards on his attempts (can be 0.0). |
| Pass_TD | integer | Passing touchdowns thrown by this passer. |
| Int | integer | Interceptions thrown by this passer. |
| YPA | double | Yards per attempt: mean receiving yards across this passer's attempts. |
| EPA | double | Total Expected Points Added summed over this passer's plays. |
| EPA_per_Play | double | Mean EPA per play for this passer. |
| WPA | double | Total Win Probability Added summed over this passer's plays. |
| SR | double | Success rate: mean of the EPA-based success indicator (share of plays with positive EPA-success) for this passer. |
| Sck | integer | Sacks taken on this passer's dropbacks. |
| qbr_epa | double | Weighted clipped-EPA component used in the QBR computation (per-play qbr_epa weighted by play weight, summed and normalized) for this passer. |
| sack_epa | double | Weighted QBR-EPA contribution from non-fumble sack plays; NA when the passer took no qualifying sacks. |
| pass_epa | double | Weighted QBR-EPA contribution from pass plays for this passer. |
| rush_epa | double | Weighted QBR-EPA contribution from this passer's rush plays; NA when he had no rushes. |
| pen_epa | double | Weighted QBR-EPA contribution from penalty plays; NA when no penalty plays applied (often all-NA in a game). |
| spread | double | Pregame point spread from the passer's team perspective (start.pos_team_spread), used as a QBR model feature. |
| exp_qbr | double | Expected QBR (0-100) predicted by the XGBoost QBR model from the QBR-EPA features for this passer. |

_Release tag: `espn_cfb_adv_passing`_

---

### adv_rushing

One row per rusher (per team, per game).

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game id stamped by the season-compile reshape (from g["id"]/g["gameId"], e.g. 401628455); identifies the game each rusher row belongs to. |
| season | integer | Season year stamped by the reshape (from g["season"], e.g. 2024). |
| week | integer | Week number stamped by the reshape (from g["week"], e.g. 1); present because rows are bound across a full season. |
| pos_team | integer | ESPN team id of the rusher's offense (possession team); cast to Int32 in the source. Distinct per game (e.g. 194, 2006). |
| rusher_player_name | character | Rusher's full name (whitespace-stripped). May be null upstream when the play participant name is missing. |
| Car | integer | Carries: count of rush plays attributed to the rusher (sum of the per-play rush flag). |
| Yds | double | Total rushing yards (sum of per-play yds_rushed). |
| Rush_TD | integer | Rushing touchdowns (sum of the per-play rush_td flag). |
| YPC | double | Yards per carry: mean of per-play yds_rushed, rounded to 2 decimals. |
| EPA | double | Total Expected Points Added on the rusher's rush plays (sum of per-play EPA). |
| EPA_per_Play | double | Mean Expected Points Added per rush play, rounded to 2 decimals. |
| WPA | double | Total Win Probability Added on the rusher's rush plays (sum of per-play wpa). |
| SR | double | Success rate: mean of the per-play EPA_success indicator (fraction of carries that were successful). |
| Fum | integer | Fumbles on rush plays (sum of per-play fumble_vec). |
| Fum_Lost | integer | Fumbles lost on rush plays (sum of per-play fumble_lost). |

_Release tag: `espn_cfb_adv_rushing`_

---

### adv_receiving

One row per receiver (per team, per game) — bound across all games in the compiled season.

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game/event ID, stamped onto every row during the season-wide reshape. |
| season | integer | Season year (e.g. 2024, 2026), stamped during the reshape. |
| pos_team | integer | ESPN team ID of the receiver's (offensive/possession) team for this game. |
| receiver_player_name | character | Receiver's player name (trimmed). May be NA when the target play has no identifiable receiver. |
| Rec | integer | Receptions — sum of completed catches credited to the receiver (`completion`). |
| Tar | integer | Targets — number of pass attempts thrown to this receiver (`target`). |
| Yds | double | Receiving yards — sum of `yds_receiving` over the receiver's targets. |
| Rec_TD | integer | Receiving touchdowns — sum of `pass_td` on plays to this receiver. |
| YPT | double | Yards per target — mean of `yds_receiving` across the receiver's targets, rounded to 2 decimals. |
| EPA | double | Total Expected Points Added — sum of play-level `EPA` over the receiver's targets, rounded to 2 decimals. |
| EPA_per_Play | double | EPA per play — mean play-level `EPA` across the receiver's targets, rounded to 2 decimals. |
| WPA | double | Total Win Probability Added — sum of `wpa` over the receiver's targets, rounded to 2 decimals. |
| SR | double | Success rate — mean of the binary `EPA_success` indicator across the receiver's targets, rounded to 2 decimals. |
| Fum | integer | Fumbles — sum of `fumble_vec` on plays involving this receiver. |
| Fum_Lost | integer | Fumbles lost — sum of `fumble_lost` on plays involving this receiver. |

_Release tag: `espn_cfb_adv_receiving`_

---

### adv_defensive

One row per defensive team unit (per game, bound across all games in a season).

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game ID, stamped onto every row from the top-level game JSON during the season-wide bind. |
| season | integer | Season year, stamped from the top-level game JSON. |
| week | integer | Week number within the season, stamped from the top-level game JSON. |
| def_pos_team | integer | ESPN team ID of the defending team (the unit charting these defensive stats); grouping key, cast to Int32 in source. |
| scrimmage_plays | integer | Count of scrimmage plays this defense was on the field for (denominator for havoc_total_rate). |
| TFL | integer | Tackles for loss recorded by this defense across all scrimmage plays. |
| TFL_pass | integer | Tackles for loss occurring on pass plays. |
| TFL_rush | integer | Tackles for loss occurring on rush plays. |
| havoc_total | integer | Total havoc events (TFLs, pass breakups, forced fumbles, interceptions) generated by this defense across all scrimmage plays. |
| havoc_total_rate | double | Total havoc rate: havoc_total divided by scrimmage_plays (proportion in [0,1]). |
| fumbles | integer | Forced fumbles created by this defense. |
| def_int | integer | Interceptions made by this defense. |
| drive_stopped_rate | double | Percentage of opponent drives this defense stopped, mean of the drive_stopped flag times 100, rounded to 2 decimals. |
| num_pass_plays | integer | Count of opponent pass plays this defense faced (denominator for the pass-havoc and sack rates). |
| havoc_total_pass | integer | Havoc events generated on pass plays. |
| havoc_total_pass_rate | double | Pass havoc rate: havoc_total_pass divided by num_pass_plays (proportion in [0,1]). |
| sacks | integer | Sacks recorded by this defense (sum of the sack vector on pass plays). |
| sacks_rate | double | Sack rate: sacks divided by num_pass_plays (proportion in [0,1]). |
| pass_breakups | integer | Pass breakups recorded by this defense on pass plays. |
| havoc_total_rush | integer | Havoc events generated on rush plays. |
| havoc_total_rush_rate | double | Rush havoc rate: havoc_total_rush divided by the defense's rush-play count faced (proportion in [0,1]). |

_Release tag: `espn_cfb_adv_defensive`_

---

### adv_defensive_players

One row per `(game_id, def_pos_team_id, player_name)` with at least one sack, interception,
pass breakup, forced fumble or fumble recovery. Names come from the play text, so there is no
player id.

| col_name | col_type | col_description |
| --- | --- | --- |
| def_pos_team_id | integer | ESPN team id of the defense. |
| def_pos_team | character | The defense's name. |
| player_name | character | The defender as the play text or ESPN's box spells the name. |
| sacks | double | Sacks; a shared sack counts half for each player. |
| sacks_yards | double | Yards lost on those sacks (negative). |
| interceptions | integer | Interceptions. |
| interceptions_yards | integer | Interception return yards. |
| fumble_recoveries | integer | Opponent fumbles recovered. |
| fumble_recoveries_yards | integer | Yards on those recoveries. |
| game_id | integer | ESPN game id. |
| season | integer | Season year. |
| week | integer | ESPN week. |
| pass_breakups | integer | Pass breakups, interceptions not included. Null and 0 both mean none credited. |
| forced_fumbles | integer | Fumbles forced. Null and 0 both mean none credited. |

**Two sources for interceptions and breakups.** ESPN's play text for 2021-2024 and 2025 weeks
1-8 names almost no one on a breakup, and in 2021-2023 it names the interceptor on fewer than
half of the interceptions. Where ESPN's game box ([player_box](#player-box)) counts more than
the text for a team in a game, the box's players replace the text's for that stat
(`python/cfb_data_build/defensive_box_fill.py`). A team-game never mixes the two.

**Still incomplete in the source:**

- Breakups, 2021-2023: ESPN's box has them for 17% of 2021's team-games, 8% of 2022's and 53%
  of 2023's (from week 5), against 95% or more from 2024. Don't rank breakups in those seasons.
- 2004: the text names no one on a sack, breakup or forced fumble, so the file has no such
  columns (10 columns, not 14).
- Breakups, 2005-2006: about 550 a season, against 2,000 or more from 2007.
- Sacks, 2013: 42 in the whole season, against about 3,000 in the seasons beside it.
- Forced fumbles, 2021-2025: 144 (2024) to 495 (2025), against about 1,000 from 2011 to 2019.

_Release tag: `espn_cfb_adv_defensive_players`_

---

### adv_turnover

One row per team (2 rows per game: index 0 = away, index 1 = home), bound across all games in a season.

| col_name | col_type | col_description |
| --- | --- | --- |
| pos_team | integer | Team id (ESPN team id) for the team this row's turnover stats belong to; the group-by key from the source aggregation (`group_by(["pos_team"])`). |
| pass_breakups | integer | Count of pass breakups by this team's defense (sum of the `pass_breakup` play flag over scrimmage plays). |
| fumbles_lost | integer | Count of fumbles this team lost (sum of the `fumble_lost` play flag); feeds the team's turnover total. |
| fumbles_recovered | integer | Count of fumbles this team recovered (sum of the `fumble_recovered` play flag). |
| total_fumbles | integer | Total fumbles involving this team (sum of the `fumble_vec` play flag); used in the expected-turnovers formula. |
| Int | integer | Interceptions thrown by this team (sum of the `int` play flag), coerced to integer; feeds turnover total and expected turnovers. |
| expected_turnovers | double | Model-expected turnovers for this team: `0.5 * total_fumbles + 0.22 * (pass_breakups + Int)`. |
| expected_turnover_margin | double | Expected turnover margin: the opponent's `expected_turnovers` minus this team's `expected_turnovers`. |
| turnovers | integer | Actual turnovers committed by this team: `fumbles_lost + Int`. |
| turnover_margin | integer | Actual turnover margin: opponent's `turnovers` minus this team's `turnovers`. |
| turnover_luck | double | Turnover luck: `5.0 * (turnover_margin - expected_turnover_margin)`, scaling the gap between actual and expected margin into a points-style figure. |
| game_id | integer | ESPN game id stamped from the source JSON `id`; identifies the game this team row belongs to. |
| season | integer | Season year stamped from the compiled JSON (e.g. 2024); identifies the season the row belongs to. |
| week | integer | Week number stamped from the compiled JSON; identifies the week within the season. |

_Release tag: `espn_cfb_adv_turnover`_

---

### adv_drives

One row per team (per `pos_team`) per game; bound across all games in a season.

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game id, stamped onto every row when the per-game `advBoxScore.drives` block is bound across the season. |
| season | integer | Season (year) of the compiled dataset, stamped onto every row at bind time. |
| pos_team | integer | ESPN team id of the team in possession (drive-owning team); cast to Int32 in the source reshape. |
| drive_total_available_yards | double | Sum of `drive_start` (yards to the opponent end zone at the start of each scrimmage play) across the team's scrimmage plays — the total field-position-derived available yardage. |
| drive_total_gained_yards | integer | Sum of `drive.yards` (yards gained per drive) over the team's scrimmage plays — total yards gained on drives. |
| avg_field_position | double | Mean of `drive_start` across scrimmage plays — the team's average starting field position (yards from the opponent end zone). |
| plays_per_drive | double | Mean of `drive.offensivePlays` — average number of offensive plays per drive. |
| yards_per_drive | double | Mean of `drive.yards` — average yards gained per drive. |
| drives | integer | Count of distinct `drive.id` — number of unique drives by the team. |
| drive_total_gained_yards_rate | double | 100 * `drive_total_gained_yards` / `drive_total_available_yards` — percentage of available drive yardage actually gained. |

_Release tag: `espn_cfb_adv_drives`_

---

### adv_situational

One row per team (per game; the season release binds two rows per game, one per `pos_team`, across all games).

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game id, stamped by the R reshape from the source JSON; join key back to the schedule/other adv box blocks. |
| season | integer | Season year of the game, stamped by the R reshape (e.g. 2026). |
| week | integer | Season week of the game, stamped by the R reshape (where available from the game header). |
| pos_team | integer | ESPN team id of the team in possession (offense) these situational splits are computed for. |
| EPA_success | integer | Count of successful scrimmage plays (EPA > 0) for the team. |
| EPA_success_rate | double | Success rate over all scrimmage plays (mean of the EPA-success indicator). |
| EPA_success_pass | integer | Count of successful pass plays (EPA > 0). |
| EPA_success_pass_rate | double | Success rate over pass plays. |
| EPA_success_rush | integer | Count of successful rush plays (EPA > 0). |
| EPA_success_rush_rate | double | Success rate over rush plays. |
| EPA_success_rz | integer | Count of successful red-zone scrimmage plays (start yard line <= 20, EPA > 0); NA when the team had no red-zone scrimmage plays. |
| EPA_success_rate_rz | double | Red-zone success rate; NA when the team had no red-zone scrimmage plays. |
| EPA_success_third | integer | Count of successful 3rd-down scrimmage plays (EPA > 0). |
| EPA_success_rate_third | double | 3rd-down success rate. |
| EPA_success_early_down | integer | Count of successful early-down (1st/2nd) scrimmage plays (EPA > 0). |
| EPA_success_early_down_rate | double | Early-down success rate. |
| early_downs | integer | Number of early-down (1st/2nd) scrimmage plays. |
| early_down_pass_rate | double | Pass share (pass-play rate) on early downs. |
| early_down_rush_rate | double | Rush share (rush-play rate) on early downs. |
| EPA_early_down | double | Total EPA accumulated on early downs. |
| EPA_early_down_per_play | double | Mean EPA per early-down play. |
| early_down_first_down | integer | Count of early-down plays that created a first down. |
| early_down_first_down_rate | double | Rate of early-down plays that created a first down. |
| early_down_pass | integer | Number of early-down pass plays. |
| EPA_early_down_pass | double | Total EPA on early-down pass plays. |
| EPA_early_down_pass_per_play | double | Mean EPA per early-down pass play. |
| EPA_success_early_down_pass | integer | Count of successful early-down pass plays (EPA > 0). |
| EPA_success_early_down_pass_rate | double | Success rate on early-down pass plays. |
| early_down_rush | integer | Number of early-down rush plays. |
| EPA_early_down_rush | double | Total EPA on early-down rush plays. |
| EPA_early_down_rush_per_play | double | Mean EPA per early-down rush play. |
| EPA_success_early_down_rush | integer | Count of successful early-down rush plays (EPA > 0). |
| EPA_success_early_down_rush_rate | double | Success rate on early-down rush plays. |
| middle_8 | integer | Number of "middle 8" scrimmage plays (final 4 min of Q2 + first 4 min of Q3; adjusted seconds remaining 1560-2040). |
| middle_8_pass_rate | double | Pass share on middle-8 plays. |
| middle_8_rush_rate | double | Rush share on middle-8 plays. |
| EPA_middle_8 | double | Total EPA accumulated in the middle 8. |
| EPA_middle_8_per_play | double | Mean EPA per middle-8 play. |
| EPA_middle_8_success | integer | Count of successful middle-8 plays (EPA > 0). |
| EPA_middle_8_success_rate | double | Success rate in the middle 8. |
| middle_8_pass | integer | Number of middle-8 pass plays. |
| EPA_middle_8_pass | double | Total EPA on middle-8 pass plays. |
| EPA_middle_8_pass_per_play | double | Mean EPA per middle-8 pass play. |
| EPA_middle_8_success_pass | integer | Count of successful middle-8 pass plays (EPA > 0). |
| EPA_middle_8_success_pass_rate | double | Success rate on middle-8 pass plays. |
| middle_8_rush | integer | Number of middle-8 rush plays. |
| EPA_middle_8_rush | double | Total EPA on middle-8 rush plays. |
| EPA_middle_8_rush_per_play | double | Mean EPA per middle-8 rush play. |
| EPA_middle_8_success_rush | integer | Count of successful middle-8 rush plays (EPA > 0). |
| EPA_middle_8_success_rush_rate | double | Success rate on middle-8 rush plays. |
| EPA_success_late_down | integer | Count of successful late-down (3rd/4th) plays (EPA > 0). |
| EPA_success_late_down_pass | integer | Count of successful late-down pass plays (EPA > 0). |
| EPA_success_late_down_rush | integer | Count of successful late-down rush plays (EPA > 0). |
| late_downs | integer | Number of late-down (3rd/4th) scrimmage plays. |
| late_down_pass | integer | Number of late-down pass plays. |
| late_down_rush | integer | Number of late-down rush plays. |
| EPA_late_down | double | Total EPA accumulated on late downs. |
| EPA_late_down_per_play | double | Mean EPA per late-down play. |
| EPA_success_late_down_rate | double | Late-down success rate (mean of the late-down success indicator). |
| EPA_success_late_down_pass_rate | double | Late-down pass success rate. |
| EPA_success_late_down_rush_rate | double | Late-down rush success rate. |
| late_down_pass_rate | double | Pass share on late downs. |
| late_down_rush_rate | double | Rush share on late downs. |
| EPA_success_standard_down | integer | Count of successful standard-down plays (EPA > 0). |
| EPA_success_standard_down_rate | double | Standard-down success rate. |
| EPA_standard_down | double | Total EPA accumulated on standard downs. |
| EPA_standard_down_per_play | double | Mean EPA per standard-down play. |
| standard_downs | integer | Number of standard-down scrimmage plays (down/distance situations favoring the offense). |
| EPA_success_passing_down | integer | Count of successful passing-down plays (EPA > 0). |
| EPA_success_passing_down_rate | double | Passing-down success rate. |
| EPA_passing_down | double | Total EPA accumulated on passing downs. |
| EPA_passing_down_per_play | double | Mean EPA per passing-down play. |
| passing_downs | integer | Number of passing-down scrimmage plays (obvious passing down/distance situations). |

_Release tag: `espn_cfb_adv_situational`_

---

### play_participants

One row per (game, play). Participant types are pivoted wide into per-type columns; this is NOT one-row-per-athlete (the sdv-py long frame is already pivoted). Column families are data-driven — only participant types present in the game appear.

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game/event identifier, present on every participant row. |
| season | integer | Season (year), stamped from the top-level JSON during the season-bind reshape. |
| week | integer | Week number, stamped from the top-level JSON during the season-bind reshape. |
| play_id | double | ESPN play identifier (18-digit; joins to plays.id). Exceeds R 32-bit integer max, so lands as double. |
| passer_player_id | character | Athlete id of the first passer on the play; NA if no passer. |
| passer_player_name | character | Display name of the first passer on the play; NA if no passer/unresolved. |
| passer_player_ids | character | Stringified list of every passer athlete id on the play (e.g. "['123']", "[]"); serialized numpy-repr string in this JSON. |
| passer_player_names | character | Stringified list of every passer display name on the play; serialized numpy-repr string. |
| rusher_player_id | character | Athlete id of the first rusher on the play; NA if none. |
| rusher_player_name | character | Display name of the first rusher; NA if none/unresolved. |
| rusher_player_ids | character | Stringified list of every rusher athlete id on the play. |
| rusher_player_names | character | Stringified list of every rusher display name on the play. |
| receiver_player_id | character | Athlete id of the first receiver/target on the play; NA if none. |
| receiver_player_name | character | Display name of the first receiver; NA if none/unresolved. |
| receiver_player_ids | character | Stringified list of every receiver athlete id on the play. |
| receiver_player_names | character | Stringified list of every receiver display name on the play. |
| tackler_player_id | character | Athlete id of the first tackler on the play; NA if none. |
| tackler_player_name | character | Display name of the first tackler; NA if none/unresolved. |
| tackler_player_ids | character | Stringified list of every tackler athlete id (preserves multi-tackler plays). |
| tackler_player_names | character | Stringified list of every tackler display name on the play. |
| sacked_by_player_id | character | Athlete id of the first sacker on the play; NA if none. |
| sacked_by_player_name | character | Display name of the first sacker; NA if none/unresolved. |
| sacked_by_player_ids | character | Stringified list of every sacker athlete id (preserves split sacks). |
| sacked_by_player_names | character | Stringified list of every sacker display name on the play. |
| pass_defender_player_id | character | Athlete id of the first pass defender (PD/breakup) on the play; NA if none. |
| pass_defender_player_name | character | Display name of the first pass defender; NA if none/unresolved. |
| pass_defender_player_ids | character | Stringified list of every pass defender athlete id on the play. |
| pass_defender_player_names | character | Stringified list of every pass defender display name on the play. |
| kicker_player_id | character | Athlete id of the first kicker (kickoff/FG/XP kicker) on the play; NA if none. |
| kicker_player_name | character | Display name of the first kicker; NA if none/unresolved. |
| kicker_player_ids | character | Stringified list of every kicker athlete id on the play. |
| kicker_player_names | character | Stringified list of every kicker display name on the play. |
| punter_player_id | character | Athlete id of the first punter on the play; NA if none. |
| punter_player_name | character | Display name of the first punter; NA if none/unresolved. |
| punter_player_ids | character | Stringified list of every punter athlete id on the play. |
| punter_player_names | character | Stringified list of every punter display name on the play. |
| returner_player_id | character | Athlete id of the first returner (kick/punt/turnover return) on the play; NA if none. |
| returner_player_name | character | Display name of the first returner; NA if none/unresolved. |
| returner_player_ids | character | Stringified list of every returner athlete id (preserves multi-lateral returns). |
| returner_player_names | character | Stringified list of every returner display name on the play. |
| scorer_player_id | character | Athlete id of the first scorer on the play; NA if none. |
| scorer_player_name | character | Display name of the first scorer; NA if none/unresolved. |
| scorer_player_ids | character | Stringified list of every scorer athlete id on the play. |
| scorer_player_names | character | Stringified list of every scorer display name on the play. |
| pat_scorer_player_id | character | Athlete id of the first PAT (point-after) scorer on the play; NA if none. |
| pat_scorer_player_name | character | Display name of the first PAT scorer; NA if none/unresolved. |
| pat_scorer_player_ids | character | Stringified list of every PAT scorer athlete id on the play. |
| pat_scorer_player_names | character | Stringified list of every PAT scorer display name on the play. |
| penalized_player_id | character | Athlete id of the first penalized player on the play; NA if none. |
| penalized_player_name | character | Display name of the first penalized player; NA if none/unresolved. |
| penalized_player_ids | character | Stringified list of every penalized athlete id on the play. |
| penalized_player_names | character | Stringified list of every penalized display name on the play. |
| assisted_by_player_id | character | Athlete id of the first assisting player (assisted tackle/return) on the play; NA if none. |
| assisted_by_player_name | character | Display name of the first assisting player; NA if none/unresolved. |
| assisted_by_player_ids | character | Stringified list of every assisting athlete id on the play. |
| assisted_by_player_names | character | Stringified list of every assisting display name on the play. |

_Release tag: `espn_cfb_play_participants`_

---

### drives

_Grain: one row per drive (per game), bound across all games in a season._

| col_name | col_type | col_description |
| --- | --- | --- |
| id | character | ESPN drive identifier (string, e.g. "4016284551"); first 10 digits are the game_id followed by the drive sequence number. |
| description | character | Human-readable drive summary, e.g. "10 plays, 47 yards, 5:18". |
| team | list | Nested ESPN team object for the offense on this drive: id, name, abbreviation, displayName, shortDisplayName, and logos[]. Retained as a list-column (not flattened). |
| start | list | Nested drive-start object: period{type, number}, clock{displayValue}, yardLine (int), and text (e.g. "OSU 32"). Retained as a list-column. |
| end | list | Nested drive-end object: period{type, number}, clock{displayValue}, yardLine (int), and text (e.g. "OSU 36"). Retained as a list-column. |
| time_elapsed | list | Nested object holding the drive duration: displayValue (e.g. "0:51"). Retained as a list-column. |
| yards | integer | Net yards gained on the drive. |
| is_score | logical | TRUE if the drive ended in a score (touchdown or field goal), FALSE otherwise. |
| offensive_plays | integer | Number of offensive plays run on the drive. |
| result | character | Uppercase drive-result code, e.g. "PUNT", "FG", "TD", "DOWNS", "INT", "INT TD", "FUMBLE RETURN TD", "END OF HALF", "END OF GAME". |
| short_display_result | character | Short display form of the result, typically the same uppercase code as `result` (e.g. "PUNT", "FG", "TD"). |
| display_result | character | Title-case human-readable result label, e.g. "Punt", "Field Goal", "Touchdown", "Downs". |
| game_id | integer | ESPN game identifier stamped onto every drive row from the top-level gameId (e.g. 401628455). |
| season | integer | Season year stamped from header.season.year (e.g. 2024). |
| week | integer | Season week stamped from header.week (e.g. 1). |

_Release tag: `espn_cfb_drives`_

---

### game_rosters

One row per rostered athlete per game — the season-wide bind of each game's
`g["game_rosters"]` (the full per-game roster compilation).

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game id; present on every roster element and the join key back to the game (e.g. 401628455). |
| season | integer | Season year stamped from top-level `g["season"]` during the season-wide bind (e.g. 2024, 2026). |
| athlete_id | integer | ESPN athlete id (e.g. 4429071). |
| athlete_uid | character | ESPN athlete uid string, e.g. "s:20~l:23~a:4429071". |
| athlete_guid | character | ESPN athlete GUID (UUID form). |
| athlete_type | character | Athlete sport/type tag, e.g. "football". |
| first_name | character | Athlete first name. |
| last_name | character | Athlete last name. |
| full_name | character | Athlete full name, e.g. "Cody Simon". |
| athlete_display_name | character | Display name for the athlete (usually equals full_name). |
| display_name | character | Abbreviated display name, e.g. "C. Simon". |
| short_name | character | Short name, e.g. "C. Simon". |
| slug | character | URL slug for the athlete, e.g. "cody-simon". |
| weight | double | Listed weight in pounds. |
| display_weight | character | Human-readable weight, e.g. "230 lbs". |
| height | double | Listed height in inches. |
| display_height | character | Human-readable height, e.g. "6' 2\""; NaN/null where missing (coerces to character). |
| age | double | Athlete age in years. |
| date_of_birth | character | ISO date-of-birth timestamp, e.g. "2002-04-01T08:00Z"; NaN/null where missing. |
| jersey | character | Jersey number as text, e.g. "0". |
| jersey_right | character | Right-side/duplicate jersey number field as text. |
| linked | logical | Whether the athlete record is linked in ESPN's system. |
| active | logical | ESPN athlete active flag. |
| is_active | logical | Whether the team entry is active for this game. |
| is_all_star | logical | All-star flag (false for CFB). |
| valid | logical | Whether ESPN marked this roster entry valid. |
| starter | logical | Whether the athlete started the game. |
| did_not_play | logical | Whether the athlete did not play. |
| winner | logical | Whether the athlete's team won the game. |
| order | integer | Sort order of the athlete within the team roster listing. |
| home_away | character | "home" or "away" indicating the athlete's team side. |
| alternate_ids_sdr | character | SportsDataR/alternate athlete id, e.g. "4429071". |
| birth_place_city | character | Birthplace city. |
| birth_place_state | character | Birthplace state/province; NaN/null where missing. |
| birth_place_country | character | Birthplace country, e.g. "USA". |
| birth_country_alternate_id | character | Alternate id for the birth country, e.g. "1". |
| birth_country_abbreviation | character | Birth country abbreviation, e.g. "USA". |
| headshot_href | character | URL to the athlete headshot image; NaN/null where missing. |
| headshot_alt | character | Alt text for the headshot image; NaN/null where missing. |
| flag_href | character | URL to the athlete's country flag image. |
| flag_alt | character | Alt text for the flag image, e.g. "USA". |
| flag_rel | character | Stringified relation list for the flag, e.g. "['country-flag']". |
| experience_years | integer | Years of experience. |
| experience_display_value | character | Experience class label, e.g. "Senior". |
| experience_abbreviation | character | Experience abbreviation, e.g. "SR". |
| status_id | character | Athlete status id as text, e.g. "2". |
| status_name | character | Status name, e.g. "Inactive". |
| status_type | character | Status type slug, e.g. "inactive". |
| status_abbreviation | character | Status abbreviation, e.g. "Inactive". |
| hand_type | character | Handedness type; NaN/null where missing. |
| hand_abbreviation | character | Handedness abbreviation; NaN/null where missing. |
| hand_display_value | character | Handedness display value; NaN/null where missing. |
| athlete_href | character | ESPN core API athlete reference URL. |
| position_href | character | ESPN core API position reference URL for the athlete. |
| statistics_href | character | ESPN core API statistics reference URL; NaN/null where missing. |
| team_id | integer | ESPN team id for the athlete's team (e.g. 194). |
| team_guid | character | Team GUID. |
| team_uid | character | Team uid string, e.g. "s:20~l:23~t:194". |
| team_slug | character | Team slug, e.g. "ohio-state-buckeyes". |
| team_location | character | Team location/school name, e.g. "Ohio State". |
| team_name | character | Team mascot/nickname, e.g. "Buckeyes". |
| team_nickname | character | Team nickname field, e.g. "Ohio State". |
| team_abbreviation | character | Team abbreviation, e.g. "OSU". |
| team_display_name | character | Full team display name, e.g. "Ohio State Buckeyes". |
| team_short_display_name | character | Short team display name, e.g. "Ohio State". |
| team_color | character | Primary team color hex (no leading #), e.g. "ba0c2f". |
| team_alternate_color | character | Alternate team color hex, e.g. "a8adb4". |
| team_alternate_ids_sdr | character | Alternate SportsDataR team id, e.g. "7014". |
| logo_href | character | URL to the team logo image. |
| logo_dark_href | character | URL to the dark-mode team logo image. |

_Release tag: `espn_cfb_game_rosters`_

---

### rosters

One row per rostered athlete **per season** — the [game_rosters](#game-rosters)
compilation de-duplicated to one row per `(season, team_id, athlete_id)` (the latest
game's attribute values are kept), with the per-game circumstance fields dropped:
`game_id`, `week`, `starter`, `did_not_play`, `winner`, `order`, `home_away`. All other
athlete/team identity, physical, status, and media columns from `game_rosters` are
retained.

The **row set is ESPN's** (it supersedes the prior CFBD-sourced `espn_cfb_rosters`
schema). On top of it, seven CollegeFootballData-only fields are LEFT-joined on
`athlete_id` under a `cfbd_` prefix — the fields ESPN has no equivalent for. With
`details_season` (below), 78 columns become 86; every ESPN column is untouched.

| col_name | col_type | col_description |
| --- | --- | --- |
| details_season | integer | The season the row's class, height, weight, jersey and position describe. The row's own season from 2026 on. For 2004-2025, the last season up to 2025 the athlete is on a roster. `details_season == season` keeps the rows whose details are that season's own. |
| cfbd_recruit_ids | character | CFBD recruiting-profile ids for the athlete, as a JSON array string (`"[62208]"`; a lone `[0]` means no profile was matched). The one field with no ESPN counterpart at all, and the link from a roster row into the recruiting datasets. |
| cfbd_home_city | character | Hometown city (CFBD). |
| cfbd_home_state | character | Hometown state/province (CFBD), two-letter for US addresses. |
| cfbd_home_country | character | Hometown country (CFBD), overwhelmingly `USA`. |
| cfbd_home_latitude | character | Hometown latitude as geocoded by CFBD, carried as published (string). |
| cfbd_home_longitude | character | Hometown longitude as geocoded by CFBD, carried as published (string). |
| cfbd_home_county_fips | character | Five-digit county FIPS of the hometown (CFBD) — the join key to US census/county tables. |

> **Class, size, jersey and position before 2026 are mostly not that season's.** Those game
> rosters were captured in 2025, and ESPN fills each one with the athlete's latest details:
> Joe Burrow is a 215-pound senior wearing 9 in all five of his seasons. CFBD's rosters
> repeat the same values, and no other source this repo reads has the originals. Filter on
> `details_season == season` before computing class mix or size by season, and don't measure
> year-over-year growth from these columns.

> **`cfbd_home_*` is HOMETOWN, not birthplace.** ESPN separately ships
> `birth_place_city` / `birth_place_state` / `birth_place_country`, which are BIRTH
> place. The two are different facts and disagree often enough that both are shipped
> side by side rather than coalesced.

Join mechanics: `athlete_id` is `Int64` on both sides (cast from CFBD's string id at
the boundary, never via float). CFBD emits an athlete once per team, so a mid-season
transfer appears twice; the seven fields above are athlete-level and byte-identical
across those rows (verified 2004–2025), so the CFBD side is deduped to one row per
athlete before the join and the row count is asserted unchanged afterwards.
Population is uneven by era — `cfbd_recruit_ids` covers 50.8% of 2008 rows, 77.1% of
2023 and 97.3% of 2025.

**Known limitation — CFBD carries athletes this dataset does not.** Because the join
is LEFT, athletes CFBD lists but ESPN's game rosters never do are deliberately
forgone: **2,125 in 2023** and **4,458 in 2025**, overwhelmingly FCS plus some
D-II/D-III/NAIA and roughly a hundred on FBS teams. This is *not* a team-coverage
gap — most of the schools those athletes play for (115 of 197 in 2023, 110 of 193 in
2025, by team name) already appear in this file; ESPN simply carries a thinner roster
for them. If fuller athlete coverage is wanted, the follow-up is an OUTER union with
a source flag, not a change to this join.

_Release tag: `espn_cfb_rosters`_

---

### betting

One row per game.

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game/event id, stamped onto every betting row from the enriched game's `id`/`gameId`; the join key back to other release datasets. |
| season | integer | Season year the game belongs to (e.g. 2024, 2026), stamped from the enriched game payload. |
| week | integer | Week number within the season, stamped from the enriched game payload. |
| game_spread | double | Resolved point spread for the game (favorite's line, negative when the favorite is laying points; here -48.5). Single scalar selected by the R reshape from the underlying odds payloads according to `odds_source`. |
| over_under | double | Resolved over/under (total points) line for the game (e.g. 55.5). Selected alongside `game_spread` per `odds_source`. |
| home_favorite | logical | TRUE when the home team is the betting favorite, FALSE when the away team is favored. Derived from the sign/side of the resolved spread. |
| home_team_spread | double | Resolved spread expressed from the home team's perspective (negative when home is favored; matches `game_spread` when `home_favorite` is TRUE). |
| game_spread_available | logical | TRUE when a usable spread/total was resolved for the game, FALSE when no odds were available (in which case the numeric odds fields fall back to defaults / NA). |
| over_under_available | logical | TRUE only when a market total was found for the game; FALSE when `over_under` is the 55.5 default (no provider carried a total), never NA. Read from the persisted flag, else from the raw odds payloads the betting aux keeps (pickcenter, odds, core-odds items), else TRUE for a total other than a processor default (55.5, or 55.0 on older builds). It describes this table's `over_under` (the ESPN betting aux); the play-by-play's `overUnder` / `overUnderAvailable` come from the multi-book consensus when the game has one and can differ. |
| odds_source | character | Provenance of the resolved odds, indicating which upstream payload the scalar fields were taken from: `summary_pickcenter` (ESPN summary pickcenter), `core_odds_api` (ESPN core odds API items), `default` (hardcoded fallback when no odds found), or `injected` (manually supplied/override). |

_Release tag: `espn_cfb_betting`_

---

### schedules

One row per game (one row per compiled game in the season; keyed on `game_id`).

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game/event id, stamped from top-level `id`/`gameId` (e.g. 401628455). Primary key, one per game. |
| season | integer | Season year the game belongs to, stamped from top-level `season` (e.g. 2024). |
| week | integer | Week number within the season, stamped from top-level `week` (e.g. 1). |
| season_type | integer | ESPN season-type code stamped from top-level `season_type` (2 = regular season, 3 = postseason). |
| game_date | character | Kickoff datetime in ISO-8601 UTC from `header.competitions[0].date` (e.g. "2024-08-31T19:30Z"). |
| neutral_site | logical | Whether the game was played at a neutral site, from `header.competitions[0].neutralSite`. |
| conference_competition | logical | Whether the matchup is a conference game, from `header.competitions[0].conferenceCompetition`. |
| home_id | integer | ESPN team id of the home team, from the home competitor in `header.competitions[0].competitors[]` (mirrors top-level `homeTeamId`). |
| home_team | character | Home team display name from the home competitor's `team.displayName` (e.g. "Ohio State Buckeyes"). |
| home_location | character | Home team school/location name from `team.location` (e.g. "Ohio State"). |
| home_nickname | character | Home team mascot/nickname from `team.name` (e.g. "Buckeyes"). Note: `team.nickname` is the school name ("Ohio State"), not the mascot; this column correctly uses `team.name`. |
| home_abbreviation | character | Home team abbreviation from `team.abbreviation` (e.g. "OSU"). |
| home_conference_id | integer | Home team's ESPN conference/group id from `team.groups.id` (e.g. 5). |
| home_score | integer | Final points scored by the home team, from the home competitor's `score`. |
| home_winner | logical | Whether the home team won, from the home competitor's `winner` flag. |
| home_rank | integer | Home team's AP/coaches poll rank entering the game from the home competitor's `rank`; NA when unranked. |
| away_id | integer | ESPN team id of the away team, from the away competitor in `header.competitions[0].competitors[]` (mirrors top-level `awayTeamId`). |
| away_team | character | Away team display name from the away competitor's `team.displayName` (e.g. "Akron Zips"). |
| away_location | character | Away team school/location name from `team.location` (e.g. "Akron"). |
| away_nickname | character | Away team mascot/nickname from `team.name` (e.g. "Zips"). Note: `team.nickname` is the school name ("Akron"), not the mascot; this column correctly uses `team.name`. |
| away_abbreviation | character | Away team abbreviation from `team.abbreviation` (e.g. "AKR"). |
| away_conference_id | integer | Away team's ESPN conference/group id from `team.groups.id` (e.g. 15). |
| away_score | integer | Final points scored by the away team, from the away competitor's `score`. |
| away_winner | logical | Whether the away team won, from the away competitor's `winner` flag. |
| away_rank | integer | Away team's AP/coaches poll rank entering the game from the away competitor's `rank`; NA when unranked. |
| status_type_name | character | Game status enum from `header.competitions[0].status.type.name` (e.g. "STATUS_FINAL"). |
| status_type_completed | logical | Whether the game has completed, from `status.type.completed`. |
| status_type_detail | character | Human-readable status text from `status.type.detail`/`shortDetail` (e.g. "Final"). |
| venue_id | integer | ESPN venue id from `gameInfo.venue.id` (e.g. 3861). |
| venue_full_name | character | Venue name from `gameInfo.venue.fullName` (e.g. "Ohio Stadium"). |
| venue_city | character | Venue city from `gameInfo.venue.address.city` (e.g. "Columbus"). |
| venue_state | character | Venue state from `gameInfo.venue.address.state` (e.g. "OH"). |
| venue_grass | logical | Whether the venue surface is natural grass, from `gameInfo.venue.grass` (e.g. FALSE for Ohio Stadium). |
| attendance | integer | Reported attendance from `gameInfo.attendance` (e.g. 102011). |

_Release tag: `espn_cfb_schedules`_

---

### cfb_schedules

One row per game, **all divisions**, keyed on `game_id`. This is the schedule
the loaders read (`sportsdataverse.cfb.load_cfb_schedule`), and it is the
UNIFICATION of the two schedule datasets that used to sit side by side.

**Every column here is ESPN data.** The build reads two schedule feeds -- this
repo's ESPN-native `schedules` artifact and the CollegeFootballData `/games`
endpoint -- plus cfbfastR-cfb-raw's ESPN schedule master (`CFB_RAW_ROOT`), which
supplies only `home_rank` / `away_rank`. CollegeFootballData is a
*redistributor* of ESPN, not an independent source: `game_id` is an ESPN id on
both paths, which is why they join on it at all. The two feeds are read for COVERAGE, not provenance, and no column below
is attributed to CollegeFootballData because none originates there. The only
values in the `/games` payload that are genuinely NOT ESPN are the modeling
outputs, and those are excluded (see Columns).

* **Rows** = the redistributed superset (every division, every season type,
  including 2020's `spring_*` COVID season) UNIONed with the games only the
  ESPN-native artifact carries. Those extra rows are real schedule facts: in
  2020 they are 121 COVID postponements/cancellations the redistributed feed
  drops because they were never played (56 `STATUS_POSTPONED`, 65
  `STATUS_CANCELED`) plus one offseason all-star game. `status` in
  (`STATUS_POSTPONED`, `STATUS_CANCELED`) plus `season_type == "offseason"`
  identifies exactly those 122 rows.
* **One row per game, also when the feeds list it twice.** 27 games of 2004 to
  2013 came under a second id (a five-digit placeholder, or a 400 million id
  beside ESPN's date-coded one), and three from 2023 on under an id ESPN had
  replaced. Two rows of the same teams within 36 hours with the same score, or
  with one score between them, ship as one, under the id the play-by-play uses.
  So do 22 Rhode Island home games of 2004 to 2008 that both feeds also list with
  Rhodes College at home: only the Rhode Island row ships.
  Postponed and canceled rows always stay.
* **Columns** = the union of both feeds MINUS seven modeling columns
  (`home_pregame_elo`, `away_pregame_elo`, `home_postgame_elo`,
  `away_postgame_elo`, `home_post_win_prob`, `away_post_win_prob`,
  `excitement_index`). Those are model output, not ESPN schedule facts.
* **Where the two feeds overlap semantically, one column ships, not two
  near-duplicates**: `home_points` <- `home_score`, `away_points` <-
  `away_score`, `completed` <- `status == "STATUS_FINAL"`, `start_date` <-
  `game_date`, `conference_game` <- `conference_competition`. `game_date`
  therefore does not ship as its own column (it is `start_date` at coarser
  string precision -- identical instants on all 911 shared 2023 rows), while
  `conference_competition` DOES, because the two flags measurably disagree.
* **Season type ships twice because ESPN publishes it twice**: `season_type_id`
  is ESPN's integer (1 preseason, 2 regular, 3 postseason, 4 offseason, 5
  spring regular, 6 spring postseason -- verbatim from ESPN's
  `/seasons/{year}/types`) and `season_type` its snake_cased label. The pair is
  a strict 1:1 mapping across all 26 seasons.
* **FBS filtering** uses `fbs_game` / `fbs_participant`, never a comparison
  against `home_division` / `away_division`: those are NA for teams outside the
  `fbs`/`fcs`/`ii`/`iii` classification (2023: 21 NA home, 61 NA away) and an NA
  must read FALSE, not NULL.
* **Rank** (`home_rank` / `away_rank`) is the Top-25 rank ESPN displayed for
  each team: the AP poll (preseason AP in week 1) until that season's BCS
  standings (through 2013) or CFP rankings (2014 on) are out, then that
  ranking. It is joined on `game_id` from cfbfastR-cfb-raw's schedule master
  (`CFB_RAW_ROOT`). Each value is the rank as of the last raw capture. For a
  completed game that is the rank at kickoff (every completed-game side in 2012
  and 2025 weeks 8-12 and 2026 weeks 1-4 matched ESPN's weekly ranking). A game
  not yet played can lag a poll released since its last capture.
  **Without the master** (e.g. a failed CI fetch) the ranks are carried forward
  from the season's last build -- the tracked `cfb_schedules_{season}.parquet`
  -- so a rebuild never replaces good ranks with nulls. Only games added since
  that build are NA, and every game is NA when no last build carries the
  columns. The build warns once either way.

`espn_cfb_schedules` is **retained**, unchanged, as the ESPN-native schedule
(FBS-scoped, straight off `final.json`) -- it is one of this dataset's two
schedule feeds, and its columns are documented under [schedules](#schedules).
Consumers wanting the full picture should read `cfb_schedules`.

Built by `python -m cfb_data_build --dataset cfb_schedules` (needs
`CFBD_API_KEY`, and the cfbfastR-cfb-raw schedule master at `CFB_RAW_ROOT` or
the sibling checkout for the ranks); runs daily right after `schedules` in
`scripts/daily_cfb_processor.sh`.

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game id. Primary key, one row per game; joins every other CFB table. Pinned to a 64-bit integer on every path. |
| season | integer | Season year the game belongs to. January bowl/playoff games carry the prior calendar year. |
| week | integer | Week number within the season as ESPN numbers it, restarting at 1 for the postseason. |
| season_type | character | ESPN's season-type label, snake_cased: `regular`, `postseason`, `offseason`, and 2020's COVID-only `spring_regular` / `spring_postseason`. |
| season_type_id | integer | ESPN's season-type integer, from `/seasons/{year}/types`: 1 preseason, 2 regular, 3 postseason, 4 offseason, 5 spring regular, 6 spring postseason. Strict 1:1 partner of `season_type`. |
| start_date | character | Scheduled kickoff instant from ESPN, ISO-8601 UTC (not local time). |
| start_time_tbd | logical | Whether ESPN has announced the date but not yet the kickoff time. |
| completed | logical | Whether the game has been played to a final. FALSE covers both future games and cancellations -- read `status` to tell them apart. |
| neutral_site | logical | Whether the game was played at a neutral site. |
| conference_game | logical | Whether the game counted as a conference matchup. Taken from the CFBD feed's `conferenceGame` flag, falling back to ESPN's `conference_competition` where that is absent -- it is not recomputed from that season's conference membership, so it can disagree with comparing home_conference to away_conference. |
| conference_competition | logical | ESPN's own flag on the competition record. Kept alongside `conference_game` because the two measurably disagree (12 of 911 shared 2023 rows). NA for games the ESPN-native feed does not carry. |
| attendance | integer | Announced attendance. NA is unknown, not zero. |
| venue_id | integer | ESPN's stadium identifier. Stable across seasons and renames -- the join key for venue metadata in `cfb_team_info`. |
| venue | character | Stadium name as ESPN spells it that season. Sponsor renames drift the string; join on `venue_id`. |
| status | character | ESPN game status enum (`STATUS_FINAL`, `STATUS_SCHEDULED`, `STATUS_POSTPONED`, `STATUS_CANCELED`, ...). The signal distinguishing a scheduled-then-cancelled game from an unplayed future one. NA for games the ESPN-native feed does not carry. |
| home_id | integer | ESPN team id of the home team -- the join key to every team-level CFB table. |
| home_team | character | Home team's school name as ESPN spells it. Display text; join on `home_id`. |
| home_abbreviation | character | Home team's short ESPN abbreviation. Not unique league-wide -- display only. NA for games the ESPN-native feed does not carry. |
| home_division | character | Home team division: `fbs` / `fcs` / `ii` / `iii`, or NA for a team outside that classification. **An NA is a genuinely non-FBS team, not missing data** -- filter with `fbs_game` / `fbs_participant` rather than comparing this column, which yields NULL on NA in polars. |
| home_conference | character | Home team's conference that season; follows realignment. |
| home_points | integer | Final points scored by the home team; NA until played. |
| home_winner | logical | Whether the home team won. ESPN's flag where present, otherwise derived from a completed game's points; NA when not completed or unscored. |
| away_id | integer | ESPN team id of the away team. |
| away_team | character | Away team's school name as ESPN spells it. Display text; join on `away_id`. |
| away_abbreviation | character | Away team's short ESPN abbreviation -- see `home_abbreviation`. |
| away_division | character | Away team division -- see `home_division`. |
| away_conference | character | Away team's conference that season; follows realignment. |
| away_points | integer | Final points scored by the away team; NA until played. |
| away_winner | logical | Whether the away team won -- see `home_winner`. |
| fbs_game | logical | TRUE when BOTH teams are FBS. Derived with `.eq_missing("fbs")` so an NA division reads FALSE, never NA. (2015: 765, 2023: 792.) |
| fbs_participant | logical | TRUE when AT LEAST ONE team is FBS. Same NA-reads-FALSE rule. (2015: 870, 2023: 910.) |
| highlights | character | Link to ESPN's highlight package, where one was published. |
| notes | character | Free-text note ESPN attaches to the game -- usually the bowl or event name. Unstructured; use `playoff_bowl_name` for bowl identity. |
| playoff_competition | character | Playoff competition the game belongs to (e.g. `cfp`); NA for non-playoff games. |
| playoff_format | character | Playoff format in effect (e.g. `four_team`, `twelve_team_2025`). |
| playoff_round | character | Playoff round slug (e.g. `first_round`, `semifinal`). |
| playoff_round_name | character | Playoff round display name (e.g. "Semifinal"). Snake_cased here; cfbfastR's flatten emitted `playoff_roundName`. |
| playoff_bracket_slot | character | Playoff bracket slot (e.g. `SF1`, `FR4`) -- reconstructs the bracket tree. |
| playoff_home_seed | integer | Home team's playoff seed. |
| playoff_away_seed | integer | Away team's playoff seed. |
| playoff_bowl_name | character | Bowl hosting the playoff game (e.g. "Rose Bowl"). |
| home_rank | integer | Home team's Top-25 rank as ESPN displayed it for this game (AP, then BCS/CFP once released), 1-25. NA when unranked (ESPN's 99), and for games the raw schedule master lacks (games with no FBS team -- FCS / Division II / III -- and pre-2004). The rank as of the last raw capture: at kickoff for a completed game, possibly a poll behind for one not yet played. Carried forward from the season's last build when the master is unavailable. |
| away_rank | integer | Away team's Top-25 rank -- see `home_rank`. |

_Release tag: `cfb_schedules`_

---

### linescores

One row per (team, period) — per-quarter scoring for each team, reshaped from `g["team_box_extra"][team_id]["linescores"]` long across all games in a season.

NOTE: present only when `team_box_extra` exists (recent seasons); empty otherwise. In this 2024 fixture each linescore element carries only `displayValue` (the per-period points); `value` is parsed from `displayValue` and `period` is derived from the 1-based index within each team's linescore list. The reshape then stamps `team_id`, `game_id`, and `season`.

| col_name | col_type | col_description |
| --- | --- | --- |
| team_id | integer | ESPN team identifier for the team this linescore row belongs to (the `team_box_extra` map key, e.g. 194, 2006). |
| period | integer | 1-based period/quarter index derived from the element position within the team's `linescores` list (1=Q1 ... 4=Q4; >4 for overtime). |
| value | integer | Points scored by the team in that period, parsed from each linescore element's `displayValue` string (e.g. "7" -> 7). |
| game_id | integer | ESPN game/event identifier stamped onto every row (e.g. 401628455); from the JSON top-level `id`. |
| season | integer | Season (calendar year) the game belongs to, stamped onto every row (e.g. 2024). |

_Release tag: `espn_cfb_linescores`_

---

### power_index

One row per team per FPI stat (long format; in this fixture 2 teams x 4 FPI stats = 8 rows per game). Recent-only: empty (zero rows) for pre-~2015 games whose `power_index.items` is unresolved/empty.

| col_name | col_type | col_description |
|:---|:---|:---|
| game_id | character | ESPN event/game id, stamped onto every row (e.g. "401628455"). |
| season | integer | Season year the FPI projection was run for (from the resolved powerindex resource, e.g. 2024). |
| team_id | character | ESPN team id parsed from the per-team powerindex `team.$ref` (e.g. "194", "2006"). |
| team_name | character | Team short name from the ESPN team catalog (team_detail=TRUE only). |
| team_abbreviation | character | Team abbreviation from the ESPN team catalog (team_detail=TRUE only). |
| team_location | character | Team location/school name from the ESPN team catalog (team_detail=TRUE only). |
| team_display_name | character | Full team display name from the ESPN team catalog (team_detail=TRUE only). |
| team_short_display_name | character | Team short display name from the ESPN team catalog (team_detail=TRUE only). |
| team_nickname | character | Team nickname from the ESPN team catalog (team_detail=TRUE only). |
| team_color | character | Primary team color hex from the ESPN team catalog (team_detail=TRUE only). |
| team_alternate_color | character | Alternate team color hex from the ESPN team catalog (team_detail=TRUE only). |
| team_logo_href | character | Team logo URL from the ESPN team catalog (team_detail=TRUE only). |
| team_logo_dark_href | character | Dark-mode team logo URL from the ESPN team catalog (team_detail=TRUE only). |
| stat_name | character | FPI stat machine name: teampredptdiff, gameprojection, matchupquality, or teamadjgamescore. |
| abbreviation | character | ESPN stat abbreviation (e.g. "PRED PT DIFF", "GAME PROJ", "MATCHUP QUALITY", "TEAM ADJ GAMESCORE"). |
| display_name | character | ESPN stat display name (e.g. "PRED PT DIFF", "WIN PROB", "MATCHUP QUALITY", "GAME SCORE"). |
| short_display_name | character | ESPN stat short display name; NA in practice because the powerindex stat objects omit shortDisplayName. |
| value | double | Numeric FPI value for this team/stat: predicted point differential (can be negative), win-probability percentage (0-100), matchup quality (0-100), or adjusted game score. |
| display_value | character | ESPN-formatted display string of the value (e.g. "40.2", "98.7%", "53.8", "65.3"). |
| description | character | ESPN long-form description of the FPI stat (e.g. "Expected margin of victory for the FPI favorite."). |
| powerindex_ref | character | Source `$ref` URL of the per-team powerindex resource that was resolved. |
| team_ref | character | Source `$ref` URL of the team resource (`.../seasons/{season}/teams/{team_id}`) from which team_id was parsed. |

_Release tag: `espn_cfb_power_index`_

---

### injuries

One row per injury entry (one injured athlete per team injury report). Empty (`[]`) in this fixture; schema below is the expected ESPN-injuries shape after the one-row-per-athlete reshape.

| col_name | col_type | col_description |
| --- | --- | --- |
| team_id | character | ESPN team id for the team whose injury report this entry belongs to (from the per-team list element's outer `id` field). Stamped onto each athlete row during the reshape. |
| athlete_name | character | Display name of the injured player (from `athlete.displayName`; may fall back to `athlete.shortName`). |
| status | character | Injury/availability status for the athlete at the entry level (ESPN injury `status` string, e.g. "Active", "Out", "Questionable"). |
| type | character | Injury type category name (from the entry's `type.name`, e.g. "INJURY_STATUS_ACTIVE"; `type.description` gives the human-readable label). |
| date | character | ISO-8601 timestamp of the injury report/update for the athlete (from the entry's `date`), as a character string. |
| position | character | Athlete position abbreviation at time of report, when present in the nested athlete object (`athlete.position.abbreviation`). |
| id | character | Injury record id for the entry (from the entry's top-level `id` field, e.g. "149141"). Identifies the individual injury note. |
| short_comment | character | Short free-text summary of the injury report (from the entry's `shortComment`). The brief version of the narrative. |
| long_comment | character | Full narrative text of the injury report (from the entry's `longComment`). The extended commentary on the athlete's status. |
| game_id | integer | ESPN game/event id stamped onto every row from the enriching game file name (e.g. 401628455). Integer-valued id. |
| season | integer | Season year stamped onto every row during season compilation (e.g. 2024). |
| week | integer | Week number stamped during compilation when available from the game's competition metadata; may be NA for non-regular-season games. |

_Release tag: `espn_cfb_injuries`_

---

### teams

One row per (season, team) — ESPN's team identity, conference membership, and branding **as of that season**, so a team's conference/colors/logos are point-in-time (2013 Maryland is correctly not in the Big Ten). Built by `python/cfb_data_build/teams.py`, which reads the raw season bundle over HTTP; it does not use `final` JSON.

Division comes from ESPN group membership, and the whole NCAA Football tree is captured, not just Division I: `99 NCAA Football → {90 Division I → {80 FBS, 81 FCS}, 35 Division II/III → {57 D-II, 58 D-III}, 36 All Star}`. Group 99's team list is the season universe (800 teams in 2023, 435 in 2001) and is byte-equal to `espn_cfb_season_teams`. **Filter with `is_fbs`, not `division == "fbs"`** — `is_fbs` is a non-null Boolean, so a team ESPN files in no group reads `FALSE` instead of poisoning the mask with `NA`/null.

ESPN files bowl **all-star / exhibition squads** inside groups 80/81 ("SOUTH All-Stars", "Kai Hulakai", "Team Gaither", "TBA" — 12 of 2023's 145 group-80 entries); ESPN's own `isAllStar` flag catches only a third of them, so `is_exhibition` is derived (no conference group and no logo). The rule is **scoped to FBS/FCS**: outside Division I, "no conference and no logo" describes hundreds of real D-II/D-III/NAIA programs per season, so `is_exhibition` is always `FALSE` there.

`conference_*` is the **conference**, not the division within it: a team's own `groups` `$ref` resolves to e.g. group 7 `"SEC - West"`, whose parent is group 8 `"Southeastern Conference"`. The immediate group is kept as `team_group_*`.

| col_name | col_type | col_description |
|:---|:---|:---|
| season | integer | Season year the team identity is as-of. |
| team_id | integer | ESPN team id (Int64 in every season's parquet — join key). |
| uid | character | ESPN uid (e.g. "s:20~l:23~t:2"). |
| guid | character | ESPN team guid. |
| slug | character | URL slug (e.g. "auburn-tigers"). |
| abbreviation | character | Team abbreviation (e.g. "AUB"). |
| display_name | character | Full display name (e.g. "Auburn Tigers"). |
| short_display_name | character | Short display name (e.g. "Auburn"). |
| name | character | Team name / mascot (e.g. "Tigers"). |
| nickname | character | ESPN nickname (usually the school, e.g. "Auburn"). |
| location | character | School / location (e.g. "Auburn"). |
| color | character | Primary color hex, no leading "#". |
| alternate_color | character | Alternate color hex, no leading "#". |
| is_active | logical | ESPN `isActive`. |
| is_all_star | logical | ESPN `isAllStar`, verbatim — unreliable; prefer `is_exhibition`. |
| is_exhibition | logical | Derived: the row is a bowl all-star / exhibition squad rather than a program (no conference group and no logo). |
| division | character | Most-specific NCAA group containing the team: `"fbs"` (80), `"fcs"` (81), `"d2"` (57), `"d3"` (58), `"all_star"` (36), `"d2_d3"` (filed straight under 35 — 107 of 2023's 800 teams, and all 195 non-D-I teams in 2001 when 57/58 were empty), `"d1"` (90 only). Null only when ESPN lists the team in no group. |
| is_fbs | logical | `division == "fbs"`, **never null** — the safe FBS filter. |
| team_group_id | integer | The group ESPN assigns the team to — a division within a conference when one exists (e.g. 7 = "SEC - West"). |
| team_group_name | character | Name of that immediate group. |
| conference_id | integer | Conference group id, walked up from `team_group_id` (e.g. 8). Null when the team has no conference — expected for D-II/D-III/NAIA teams whose `groups` ref points straight at a structural node (35 or 57); the structural node is never reported as a conference. |
| conference_name | character | Conference name (e.g. "Southeastern Conference"). |
| conference_short_name | character | Conference short name (e.g. "SEC"). |
| conference_abbreviation | character | Conference abbreviation — ESPN lowercases this at conference level (e.g. "sec"). |
| conference_midsize_name | character | Conference midsize name (e.g. "SEC"). |
| conference_slug | character | Conference slug (e.g. "sec"). |
| conference_is_conference | logical | ESPN `isConference` on the resolved conference group. |
| conference_parent_id | integer | Parent group of the conference — 80 (FBS) or 81 (FCS); a value other than those means the walk-up could not reach conference level. |
| team_logo | character | Default full-size team logo URL (`rel` contains "full" + "default"). |
| team_logo_dark | character | Dark-mode full-size team logo URL (`rel` contains "full" + "dark"). |
| conference_logo | character | Conference logo URL (conference logos carry no `rel`). |
| venue_id | integer | ESPN venue id of the team's home venue. |
| venue_name | character | Venue full name (e.g. "Jordan-Hare Stadium"). |
| venue_city | character | Venue city. |
| venue_state | character | Venue state. |
| venue_indoor | logical | Venue is indoor. |
| venue_grass | logical | Venue playing surface is grass. |

_Release tag: `espn_cfb_teams`_

---

## Season-level summary datasets

The six datasets below are **not** reshaped per-game `final` JSON like every table
above. Five of them (`team_summaries`, `passing`, `rushing`, `receiving`,
`percentiles`) are produced by `python/cfb_data_build/team_summaries.py` (the R script it
was ported from is retired), which loads a full season of enriched play-by-play via
sdv-py's `load_cfb_pbp()` and aggregates it
into season-grained, opponent-adjusted team and player summaries (the "Binion Box
Score", ported from game-on-paper's `cfb-team-summaries`). Garbage-time plays are
filtered before aggregation. The sixth, `cfb_league_averages`, is Python-only
(`python/cfb_data_build/league_averages.py`): it summarizes `team_summaries`,
`passing`, `rushing`, `receiving`, and the per-game frame that also feeds
`percentiles` (not `percentiles` itself) into per-level baselines, and has no R
counterpart. Schemas are season-invariant; column counts shown are from the 2025
season. Because the repo's `cfb/` tree is gitignored, these live only in the
`sportsdataverse-data` releases.

**Shared identity columns** — present on `team_summaries`, `passing`, `rushing`, and
`receiving` (the player tables add `player_id` + a `{type}_player_name`):

| col_name | col_type | col_description |
| --- | --- | --- |
| team_id | character | ESPN team id of the possession team (e.g. "61", "2390"). |
| pos_team | character | Team display name (e.g. "Georgia", "Boise State"). |
| division | character | ESPN division/grouping label joined from the team catalog. |
| conference | character | Conference name (e.g. "SEC", "Mountain West"). |
| season | integer | Season year (e.g. 2025). |
| fbs_class | character | Tier classification from the team's SDV conference group id that season (`cfb_groups` release): "P4"/"G6" for 2024+, "P5"/"G5" for ≤2023. Power = ACC, Big Ten, Big 12, SEC, plus the Pac-12 (incl. the Pac-10) through 2023, the football Big East through 2012, and Notre Dame; every other FBS team is G5/G6. |

---

### team_summaries

One row per FBS team per season (e.g. 136 in 2025). Opponent-adjusted EPA / success /
explosiveness with per-metric national ranks, for offense, defense, and their margin,
each split by overall / pass / rush.

**Column-naming grammar.** Most of the 383 columns are one set of base metrics applied
across a few axes, so a column name decodes as:

```
{metric}_{side}[_{phase}][_rank]
```

- **side** — `off` (offense), `def` (defense), or `margin` (offense minus defense; a
  subset of metrics only).
- **phase** — omitted = all scrimmage plays; `pass` = pass plays only; `rush` = rush
  plays only.
- **`_rank`** — 1–N national rank of that value among FBS teams that season (1 = best;
  direction is metric- and side-aware, e.g. low defensive EPA ranks 1st). Without
  `_rank`, the column holds the raw metric value. Null where a rank says nothing: a null
  metric, or a column with fewer than two distinct values (all-null, like
  `line_yards_off_pass`, or constant, like `passrate_off_pass`). Until 2026-10 R's
  `na.last` ranked a null last and tied a constant column at the middle rank.

Examples: `EPAplay_off` (offensive EPA/play), `success_def_rank` (defensive
success-rate rank), `explosive_off_pass` (offensive pass explosiveness),
`EPAgame_margin` (offense-minus-defense EPA/game).

Identity columns: the [shared set](#season-level-summary-datasets) above, plus:

| col_name | col_type | col_description |
| --- | --- | --- |
| valid_games | double | Games with non-missing opponent-adjusted offense AND defense EPA (teams with < 2 are dropped). |

**Base metrics** — each appears as `{metric}_off` and `{metric}_def` (and, where noted,
`{metric}_margin`), optionally suffixed `_pass` / `_rush`, each typically with a `_rank`
twin:

| metric | col_type | description |
| --- | --- | --- |
| plays | integer | Play count. |
| playsgame | double | Plays per game. |
| passrate | double | Share of plays that were passes. |
| rushrate | double | Share of plays that were rushes. |
| havoc | double | Havoc rate (TFL / pass-breakup / forced-fumble / INT share). |
| explosive | double | Explosive-play rate (by EPA). |
| TEPA | double | Total EPA. |
| EPAplay | double | EPA per play. |
| EPAdrive | double | EPA per drive. |
| EPAgame | double | EPA per game. |
| yards | double | Total yards gained. An interception counts 0 (its statYardage is the return, the defense's yards; until 2026-10 it counted as offense). |
| yardsplay | double | Yards per play (interceptions as 0 yards). |
| yardsgame | double | Yards per game. |
| play_stuffed | double | Run-stuff rate: share of RUSHES that are a "Rush" for 0 or fewer yards (sdv-py `stuffed_run`, the box's `rushing_stuff_rate`); null on the `_pass` split. Until 2026-10 it was the share of all plays with `yards_gained <= 0`, so incompletions and sacks counted (2025 team-game median 0.300 vs 0.161). |
| drives | integer | Drive count. |
| drivesgame | double | Drives per game. |
| yardsdrive | double | Yards per drive. |
| playsdrive | double | Plays per drive. |
| success | double | Success rate (positive-EPA share). |
| red_zone_success | double | Red-zone success rate. |
| third_down_success | double | Third-down success rate. |
| third_down_distance | double | Mean third-down distance to go. |
| late_down_success | double | Late-down (3rd/4th) success rate. |
| early_down_EPA | double | Mean EPA on early downs (1st/2nd). |
| start_position | double | Average starting field position (yards to goal), averaged per DRIVE over the team's own drives (ESPN's drive team; the start as in `total_available_yards`, corrected 2026-10 for flipped and 0-placeholder drive headers); `def` is the opponents' drives against this defense, and `_n` counts drives. Before 2026-09-29 it was a mean over plays, so a long drive counted once per snap (2025 rankings moved at Spearman 0.92; teams by up to 4.8 yards). `margin` is `def - off`: positive when the team starts closer to goal than its opponents. |
| nonExplosiveEpaPerPlay | double | Mean EPA on non-explosive plays. |
| line_yards | double | Mean offensive-line-credited rushing yards. |
| opportunity_rate | double | Opportunity rate: share of RUSHES gaining 4+ yards; null on the `_pass` split. Until 2026-10 it was over all plays (rush rate x per-carry rate). |

`margin` variants (offense − defense, each with `_rank`) exist for: `TEPA`, `EPAplay`,
`EPAdrive`, `EPAgame`, `success`, `yardsplay`, and `start_position`, across
overall/pass/rush where applicable.

**Drive-efficiency columns** (`off` / `def` / `margin`, each with `_rank`):

| col_name | col_type | col_description |
| --- | --- | --- |
| total_available_yards_{side} | double | Sum of yards-to-goal available at each drive start, over the team's own drives (ESPN's drive team; `def` the opponents' drives). The start is the drive header oriented to agree with the drive's first snap, or that snap when the header is a 0 / missing placeholder. |
| total_gained_yards_{side} | integer | Sum of net yards gained across the same drives, each capped at its available yards. |
| available_yards_pct_{side} | double | `total_gained / total_available` (drive-efficiency rate, 0-1); null when no available yards are on record. Until 2026-10 a stray snap in the other team's drive, a flipped header or a 0 placeholder could push it above 1 or to Infinity. |
| pts_per_drive_{side} | double | Points per drive: `off` on the team's own drives (ESPN's drive team) with at least one non-kneel run or pass snap, scored like `pts_per_opp` (TD = 7, FG = 3, else 0; see "Drive scoring" below); `def` the same for the opponents' drives against this defense; `margin` is `off - def`. Rank 1 = most scored, fewest allowed, highest margin. |
| pts_per_drive_off_n / pts_per_drive_def_n | integer | Drives, the denominator. |

A null `pts_per_drive_*` means that side owned no drive (its only snaps sat in the other
team's drives), and its `_rank` is null too: unranked, not last. Kneel-only drives and
drives with no snap (a kickoff or punt return TD) are not drives here; overtime drives are.

**Five Factors columns** (whole-team only, no `_pass` / `_rush` split). The 7 values are
double, each with a double `_rank` (1 = best: most points per opportunity on offense,
fewest allowed on defense, fewest giveaways, most takeaways, highest margin). The 4
`_n` counts are integer. That is 18 columns:

| col_name | col_type | col_description |
| --- | --- | --- |
| explosive_margin | double | `explosive_off - explosive_def`. |
| pts_per_opp_off | double | Points per scoring opportunity: a drive with a run or pass snap at or inside the opponent 40, scored as `pts_per_drive` scores it (TD = 7, FG = 3; see "Drive scoring" below). A drive counts only for its owner (ESPN's drive team), so a stray snap by the other team in the same drive id (a two-point try after a pick-six) is nobody's opportunity. |
| pts_per_opp_def | double | The same, allowed by the defense. |
| pts_per_opp_margin | double | `pts_per_opp_off - pts_per_opp_def`. |
| pts_per_opp_off_n / pts_per_opp_def_n | integer | Scoring opportunities, the denominator. |
| turnovers_off | double | Giveaways per game: interceptions and lost fumbles on EVERY play, special teams included (a muffed punt counts against the return team). |
| turnovers_def | double | Takeaways per game, the same count for the opponent. |
| turnovers_off_n / turnovers_def_n | integer | Games, the denominator. |
| turnover_margin | double | `turnovers_def - turnovers_off` (takeaways minus giveaways, per game). |

- A null `pts_per_opp_*` means that side had no scoring opportunity, and its `_rank` is
  null too: unranked, not last. `pts_per_opp_margin` is null when either side is null.
- `turnover_margin` does not follow the `{metric}_{side}` grammar above. It is the margin
  of `turnovers`, but spelled singular, without `turnovers_margin`.
- Drive scoring (ACC-2026-0340): a drive scores from its plays, read over every play before
  the scrimmage filter, not from ESPN's `drive.result`: 7 for the offense's own touchdown
  (its own fumble recovered in the end zone included), else 3 for its made field goal, else
  0. A defensive or return touchdown (a pick-six, a punt or blocked-kick return) scores 0
  for the offense that gave it up, and so does a nullified kick. The scoreboard settles a
  flag that is wrong, and confirms the label where ESPN left the scoring play out of the
  feed. Until 2026-12 the label scored, which gave a pick-six's "TD" drive 7 and a field
  goal under "END OF HALF" 0.
- Ranks: every `_rank` in this family ties at the best place (`min`: 1, 2, 2, 4) since
  2026-12; it was R's average (x.5). The `_pct` / `_conf_pct` / `_pos_pct` beside them
  still place ties at the mid-rank, so they did not move.
- `conference` / `division` are each team's own: the schedule is joined by team id, so a
  neutral site where the pbp and the schedule name opposite home teams no longer hands a
  team its opponent's conference (5 rows in 2022-23 until 2026-12).
- Known ceilings:
  - Turnovers follow the ESPN play-by-play, which disagrees with ESPN's own box score
    on about 14% of 2025 team-games (see `adv_turnover`'s `turnovers` vs
    `turnovers_pbp`).

**Team-factor extension columns** (whole-team only; the EPA versions of the five factors
that earned a column in the 2026-09-29 exploration, CFB 2022–2025 and NFL 2016–2025):

| col_name | col_type | col_description |
| --- | --- | --- |
| drive_start_ep_off | double | Average starting field position in POINTS: the expected points of each drive's start, averaged per DRIVE over the team's own drives (ESPN's drive team). Priced by sdv-py's yardline-only table (`cfb/models/cfb_field_position_ep.parquet`, the one GOP's Paper Index reads), never the pbp's `EP_start`, whose model includes score differential and clock. |
| drive_start_ep_def | double | The same for the opponents' drives against this defense. |
| drive_start_ep_margin | double | `drive_start_ep_off - drive_start_ep_def`. |
| havoc_EPAgame_off | double | EPA per game on the team's own havoc snaps (sack, interception, fumble, pass breakup or negative yardage): what havoc cost the offense, negative. |
| havoc_EPAgame_def | double | EPA per game on the opponents' havoc snaps against this defense: what its havoc cost them. |
| havoc_EPAgame_margin | double | `havoc_EPAgame_off - havoc_EPAgame_def`; positive when the team's havoc costs opponents more than theirs costs it. |
| havoc_margin | double | Havoc rate created minus allowed: `havoc_def - havoc_off`, in shares of plays. `def - off` because havoc is bad for an offense, so positive is good. It is the most stable havoc measure (odd-vs-even-games reliability 0.65 CFB, 0.59 NFL) and pace-neutral, unlike a per-game count. |
| expected_turnovers_off | double | Expected giveaways per game: half of the team's own scrimmage fumbles, plus interceptions at the season's national share of its passes defensed (INT + PBU). Breakups come from ESPN's game box `passesDefended` (breakups only, so INT + PD) when it covers at least 95% of the season's team-games (2024 on), else from the play text. |
| expected_turnovers_def | double | Expected takeaways per game: half of the opponents' scrimmage fumbles, plus interceptions at that share of the passes this defense defensed. |
| expected_turnover_margin | double | Connelly's expected turnover margin per game, `expected_turnovers_def - expected_turnovers_off`: half of every scrimmage fumble in the team's games recovered by each side, plus interceptions at the season's national share of passes defensed (INT + PBU). The share is measured from the season, not `adv_turnover`'s fixed 0.22: over the box breakups it is 19.6% (2024) and 19.1% (2025); over the text breakups, which ESPN under-records (2025 weeks 1–8: 0.47 a team-game, weeks 9+: 3.22), it read 85.6% and 29.8%. |
| turnover_luck_off | double | Offensive turnover luck, points per game: `5.0 * (expected_turnovers_off - turnovers_off)`, positive when the offense gave the ball away less than expected. |
| turnover_luck_def | double | Defensive turnover luck, points per game: `5.0 * (turnovers_def - expected_turnovers_def)`, positive when the defense took it away more than expected. |
| turnover_luck | double | Turnover luck in points per game: `5.0 * (turnover_margin - expected_turnover_margin)`, the scale `adv_turnover`'s `turnover_luck` uses; equals `turnover_luck_off + turnover_luck_def`. |

Each carries a `_rank` (1 = best: the better start, the least havoc cost on offense and the
most inflicted on defense, the highest margin; for `turnover_luck`, the luckiest).

- `drive_start_ep` and `start_position` are the same drives, in points and in yards: both are
  averaged per drive over the team's own drives.
- `turnover_margin` counts special-teams turnovers and `expected_turnover_margin` cannot
  (it is built from scrimmage fumbles and passes defensed), so a muffed kick lands in
  `turnover_luck`. Loose-kick recoveries are close to a coin flip, so that is where it belongs.
- Luck does not persist: its odd-vs-even-games split-half reliability was 0.03 (CFB) and
  0.00 (NFL), against 0.20 / 0.29 for the expected margin. It explains a record; it is not a skill.

**rbsdm.com luck columns** (whole-team season totals, the names and directions nfl-data's
`team_summaries` publishes, so one Game on Paper Luck board reads both leagues):

| col_name | col_type | col_description |
| --- | --- | --- |
| fumbles_off | integer | The team's own fumbles and muffs over every play of its games (`fumble_vec`, or a play sdv-py names a `fumbling_team` on), special teams included, less plays a penalty wiped out (`NO PLAY`). |
| luck_fumble_rec_pct_off | double | Share of those fumbles the team kept: `1 - lost / fumbles_off` (sdv-py's `fumble_lost`). Null with no fumbles. Rank 1 = kept the most. |
| fumbles_forced_def | integer | The opponents' fumbles and muffs in the team's games, counted the same way. |
| luck_fumble_rec_pct_def | double | Share of the opponents' fumbles they lost to this team. Null with none. Rank 1 = took the most. |
| opp_fg_att_def | integer | Opponents' field-goal tries against the team (sdv-py's `fg_attempt`, by `fg_team`), less tries a penalty nullified. |
| luck_opp_fg_pct_def | double | Opponents' field-goal percentage against the team. Null with no tries. Ranked LOW-first: rank 1 = opponents made the fewest. |

Each share carries a `_rank` and a `_n` (its count: `fumbles_off`, `fumbles_forced_def`,
`opp_fg_att_def`), plus the `_conf_pct` every ranked column gets.

- A fumble is the fumbler's (`fumbling_team`), not the offense's: a muffed punt is the
  receiving team's, as in nfl-data (`fumbled_1_team`; before nfl-data #112 it used `posteam`).
- Against ESPN's box score, per FBS team-game (`tools/luck_match_rate.py --season`): the lost
  count equals the team box `fumblesLost` on 97-99% in 2014-2020 and 94-96% in 2012 and 2024-2026
  (2025: 94.9%), but only 78-93% in 2004-2011 and 2013 and 84-91% in 2021-2023, where it
  undercounts (the pbp has no fumble text on plays the box counts); read those seasons'
  fumble shares with care. Field-goal attempts match the player box `kicking` line on
  94.9-99.8% every season 2004-2026 (made: 96.7-99.9%).
- FBS-vs-FBS games only, like every other column here.

**Opponent-adjusted (ridge-regression) columns** — the headline EPA numbers, fit with a
ridge model over team/opponent indicators (home-field-aware) then averaged per season:

| col_name | col_type | col_description |
| --- | --- | --- |
| adj_off_epa | double | Opponent-adjusted offensive EPA/play, season mean. |
| adj_def_epa | double | Opponent-adjusted defensive EPA/play, season mean. |
| net_adj_epa | double | `adj_off_epa - adj_def_epa`. |
| def_strength_faced | double | Mean adjusted strength of the defenses this offense faced. |
| off_strength_faced | double | Mean adjusted strength of the offenses this defense faced. |
| adj_off_epa_rank | double | National rank of `adj_off_epa` (1 = best). |
| adj_def_epa_rank | double | National rank of `adj_def_epa` (1 = best). |
| net_adj_epa_rank | double | National rank of `net_adj_epa` (1 = best). |
| off_strength_faced_rank | double | Rank of `off_strength_faced`, 1 = the toughest opposing offenses (highest). Null when the strength is null. |
| def_strength_faced_rank | double | Rank of `def_strength_faced`, 1 = the toughest opposing defenses (lowest EPA/play allowed). Null when the strength is null. |

**Deserved wins and luck (Paper Index)** — the season sum of each game's
`paper_share` from [cfb_paper_index_games](#cfb_paper_index_games), rolled up by sdv-py
`sportsdataverse.analytics.paper_index.deserved_wins`. Python-only; the last eight columns of the
table:

| col_name | col_type | col_description |
| --- | --- | --- |
| deserved_wins | double | Sum of the team's deserved-win shares over its scored games: the wins its play earned on paper. Null when no game was scored. |
| luck_wins | double | Wins minus `deserved_wins`, over the same games. Positive = won more than it earned. `luck_wins + deserved_wins` is the win count over those games. |
| luck_z | double | `luck_wins` divided by `sqrt(sum(p * (1 - p)))` over the team's shares `p`, its standard deviation if each game were a coin weighted by its share. Reads like a z-score over a full season; NOT on a normal scale below about 8 games (see the notes). Null when that variance is 0. |
| luck_wins_rank | double | Rank of `luck_wins` among the table's teams that have one, 1 = the luckiest. |
| luck_z_rank | double | Rank of `luck_z`, 1 = the luckiest. |
| paper_index_games_n | integer | Games that entered the sums; 0 when none did. |
| paper_index_span | character | Where the season sits against the Paper Index fit: `train` = the season's shares were part of the fit (2016-2023, in-sample), `holdout` = scored out of sample at fit time (2024-2025), though not fully clean: the EP model behind the EPA, success and explosiveness inputs was trained on seasons that include them, `out_of_span` = never seen by the fit and never evaluated. From sdv-py `TRAIN_SEASONS` / `HOLDOUT_SEASONS`. |
| paper_index_wins | integer | Games won among the `paper_index_games_n` games counted; 0 when no game was counted. Equals `deserved_wins + luck_wins` (to float precision) on every row with a scored game. The schedule's record can differ: a game outside the count (a tie, a game under the snap floor, one the pbp lacks) is in neither. Added after the other seven: a season published before it carries no such column, and a multi-season load that stacks seasons fills it with null for those seasons until they are republished. |

- The games counted are the ones the Paper Index scores: completed, with a winner, both
  sides at 20 or more scrimmage snaps; regular season and postseason, FCS opponents
  included. That is wider than `valid_games` (FBS vs FBS), and it is not always the
  full schedule: a game the pbp lacks, or one under the snap floor, adds neither a game
  nor a win. Read the sums beside `paper_index_games_n`.
- The winner of a game is the one in its final score (`homeFinalScore` / `awayFinalScore` in the
  pbp), not the score on its last play row, which ESPN sometimes leaves stale.
- Luck includes home field (the share has no home term).
- `luck_z` is only z-like with enough games. Over the full 2024 season its spread across
  the 134 teams is 1.04 and it runs from -2.2 to +3.5. On the 2024 weekly table through
  week 2 (1-3 games a team) it runs from -4.3 to +6.2, with 5 of 130 teams beyond 3: a few
  shares near 0 or 1 make the denominator tiny. Below about 8 games read `luck_wins`, and
  filter on `paper_index_games_n` before ranking.
- On `cfb_team_summaries_weekly` the eight columns are as of each snapshot: regular-season
  games with `week <= through_week` (inclusive), never the postseason, cut by the same
  game list as the snapshot's plays.
- **Not model features.** They are built from game outcomes (the weights were fitted on
  who won, and `luck_wins` subtracts from the win count; `paper_index_wins` is the win count). `cfb_higher_models`' feature
  list and `cfb_league_averages` exclude them by name.

_Release tag: `espn_cfb_team_summaries`_

---

### passing

One row per (team, passer) per season (e.g. 750 in 2025; includes non-FBS passers faced
in FBS games). Identity columns are the [shared set](#season-level-summary-datasets)
plus `player_id` and `passer_player_name`. `_rank` columns are 1–N national ranks among
passers (1 = best).

| col_name | col_type | col_description |
| --- | --- | --- |
| player_id | double | ESPN athlete id of the passer (completion id, else incompletion id). |
| passer_player_name | character | Passer display name (`"TEAM"` for team-charged pass plays). |
| plays | integer | Pass plays (dropbacks counted as plays). |
| games | integer | Distinct games the passer appeared in. |
| team_games | integer | Team's games played (leaderboard-minimum denominator). |
| playsgame | double | Pass plays per game. |
| TEPA | double | Total EPA on the passer's plays. |
| EPAplay | double | EPA per play. |
| EPAgame | double | EPA per game. |
| yards | double | Passing (receiving) yards on the passer's attempts. |
| yardsplay | double | Yards per play. |
| yardsgame | double | Yards per game. |
| success | double | Success rate over DROPBACKS (attempts + sacks + interceptions; a pick is never a success), like `EPAplay`; `success_n` = `dropbacks`. Until 2026-10 it was over attempts only. |
| comp | double | Completions. |
| att | double | Pass attempts that were not intercepted. The box score's attempts are `att + pass_int`, published as `comppct_n`. |
| comppct | double | Completion percentage, `comp / (att + pass_int)`; null for a passer with no attempt. |
| yards_per_att | double | `yards / (att + pass_int)`: yards over the box score's attempts, `comppct_n`. `yardsplay` leaves interceptions out. Null for a passer with no attempt; no rank or percentile. |
| passing_td | double | Passing touchdowns. |
| sacked | double | Sacks taken. |
| sack_yds | double | Yards lost to sacks. |
| pass_int | double | Interceptions thrown. |
| detmer | double | Detmer index: `(yards / (400·games)) · ((TD+INT) / (1 + \|TD−INT\|))` — a TD/INT-weighted volume rating. |
| detmergame | double | Per-game form of the Detmer index. |
| dropbacks | double | `att + pass_int + sacked` (every attempt plus sacks). |
| sack_adj_yards | double | `yards − \|sack_yds\|` (sack-adjusted passing yards). |
| yardsdropback | double | `sack_adj_yards / dropbacks`. |
| TEPA_rank, EPAgame_rank, EPAplay_rank, success_rank, comppct_rank, yards_rank, yardsplay_rank, yardsgame_rank, sack_adj_yards_rank, yardsdropback_rank, detmer_rank, detmergame_rank | double | National ranks of the like-named metric (1 = best). |
| dispersion_games | integer | Games with at least one of the player's dropbacks (attempts, sacks and interceptions, the plays `TEPA` sums): the n behind the five dispersion columns. |
| EPAplay_sd | double | Population sd of the player's per-game EPA/play (a game's EPA sum over its dropbacks (attempts, sacks and interceptions, the plays `TEPA` sums)). Null under 3 games. |
| EPAplay_p10, EPAplay_p90 | double | Floor and ceiling: 10th / 90th percentile of the per-game EPA/play (linear interpolation, R type 7). Null under 3 games. |
| boom_rate, bust_rate | double | Share of the player's games more than one sd above / below his own per-game mean (the unweighted mean of those games). Strict, so a player whose games are all equal is neither. Null under 3 games. |
| boom_rate_rank | double | National rank of `boom_rate` among qualifiers (1 = highest). The other dispersion columns are descriptive and carry no rank or percentile. |

_Release tag: `espn_cfb_passing`_

---

### rushing

One row per (team, rusher) per season (e.g. 1,573 in 2025). Identity columns are the
[shared set](#season-level-summary-datasets) plus `player_id` and `rusher_player_name`.
`_rank` columns are 1–N national ranks among rushers (1 = best).

| col_name | col_type | col_description |
| --- | --- | --- |
| player_id | double | ESPN athlete id of the rusher. |
| rusher_player_name | character | Rusher display name. |
| plays | integer | Carries. |
| games | integer | Distinct games the rusher appeared in. |
| team_games | integer | Team's games played (leaderboard-minimum denominator). |
| playsgame | double | Carries per game. |
| TEPA | double | Total EPA on the rusher's carries. |
| EPAplay | double | EPA per carry. |
| EPAgame | double | EPA per game. |
| yards | double | Rushing yards. |
| yardsplay | double | Yards per carry. |
| yardsgame | double | Yards per game. |
| success | double | Success rate (positive-EPA share). |
| rushing_td | double | Rushing touchdowns. |
| fumbles | double | Fumbles on rush plays. |
| TEPA_rank, EPAgame_rank, EPAplay_rank, success_rank, yards_rank, yardsplay_rank, yardsgame_rank | double | National ranks of the like-named metric (1 = best). |
| dispersion_games | integer | Games with at least one of the player's carries: the n behind the five dispersion columns. |
| EPAplay_sd | double | Population sd of the player's per-game EPA/play (a game's EPA sum over its carries). Null under 3 games. |
| EPAplay_p10, EPAplay_p90 | double | Floor and ceiling: 10th / 90th percentile of the per-game EPA/play (linear interpolation, R type 7). Null under 3 games. |
| boom_rate, bust_rate | double | Share of the player's games more than one sd above / below his own per-game mean (the unweighted mean of those games). Strict, so a player whose games are all equal is neither. Null under 3 games. |
| boom_rate_rank | double | National rank of `boom_rate` among qualifiers (1 = highest). The other dispersion columns are descriptive and carry no rank or percentile. |
| line_yards_share, second_level_share, open_field_share | double | Share of carries that gained 4 or fewer yards (losses included), 5-10, and 11 or more (`yds_rushed`; Football Outsiders' line / second-level / open-field cut-points). Over carries with a `yds_rushed`, so the three sum to 1. |
| stuff_rate | double | Share of carries for 0 or fewer yards, same denominator. |
| stuff_rate_rank | double | National rank of `stuff_rate` among qualifiers (1 = lowest). The tier shares carry no rank. |
| EPAplay_one_score, EPAplay_not_one_score | double | EPA per carry with the score within 8 points at the snap (`\|pos_score_diff_start\| <= 8`), and otherwise. Null with no such carries. |
| EPAplay_one_score_n, EPAplay_not_one_score_n | integer | Carries behind each side of the one-score split. |

_Release tag: `espn_cfb_rushing`_

---

### receiving

One row per (team, receiver) per season (e.g. 2,295 in 2025). Identity columns are the
[shared set](#season-level-summary-datasets) plus `player_id` and
`receiver_player_name`. `_rank` columns are 1–N national ranks among receivers
(1 = best).

| col_name | col_type | col_description |
| --- | --- | --- |
| player_id | double | ESPN athlete id of the receiver. |
| receiver_player_name | character | Receiver display name. |
| plays | integer | Attributed targets (pass plays naming the receiver as target or catcher). |
| games | integer | Distinct games the receiver appeared in. |
| team_games | integer | Team's games played (leaderboard-minimum denominator). |
| playsgame | double | Targets per game. |
| TEPA | double | Total EPA on the receiver's targets. |
| EPAplay | double | EPA per play. |
| EPAgame | double | EPA per game. |
| yards | double | Receiving yards. |
| yardsplay | double | Yards per play. |
| yardsgame | double | Yards per game. |
| success | double | Success rate (positive-EPA share). |
| comp | integer | Receptions (catches). |
| targets | integer | Attributed targets: passes ESPN charts to this receiver. An incompletion naming no receiver counts for nobody, so this undercounts real targets (see below). |
| catchpct | double | `comp / targets` (catch rate). Null in seasons whose per-target rates are blanked (below). |
| yards_per_catch | double | `yards / comp`. Null for a receiver with no catch; no rank or percentile. Not a per-target rate, so 2021–2024 carry it. |
| passing_td | double | Receiving touchdowns. |
| fumbles | double | Fumbles on receiving plays. |
| TEPA_rank, EPAgame_rank, EPAplay_rank, success_rank, catchpct_rank, yards_rank, yardsplay_rank, yardsgame_rank | double | National ranks of the like-named metric (1 = best). |
| dispersion_games | integer | Games with at least one of the player's targets: the n behind the five dispersion columns. |
| EPAplay_sd | double | Population sd of the player's per-game EPA/play (a game's EPA sum over its targets). Null under 3 games. |
| EPAplay_p10, EPAplay_p90 | double | Floor and ceiling: 10th / 90th percentile of the per-game EPA/play (linear interpolation, R type 7). Null under 3 games. |
| boom_rate, bust_rate | double | Share of the player's games more than one sd above / below his own per-game mean (the unweighted mean of those games). Strict, so a player whose games are all equal is neither. Null under 3 games. |
| boom_rate_rank | double | National rank of `boom_rate` among qualifiers (1 = highest). The other dispersion columns are descriptive and carry no rank or percentile. |

**Per-target rates are null when ESPN stopped naming receivers.** ESPN names no receiver on
part of each season's incompletions; those throws drop out of every receiver's `targets`, so
the per-target rates read high (2024 pooled catch rate 0.880 against 0.652 in 2025). When more
than 30% of a season's incompletions (FBS/FBS, the plays this table is built from) name no
receiver (`team_summaries.MAX_UNATTRIBUTED_INCOMPLETION_SHARE`), `EPAplay`, `success`,
`yardsplay`, `catchpct`, `EPAplay_sd`, `EPAplay_p10`, `EPAplay_p90`, `boom_rate` and
`bust_rate` are null, with every `_rank`, `_pct` and `_pos_pct` of them, and
`cfb_league_averages` has no row for them. The counts (`plays`, `comp`, `targets`, `yards`)
and the per-game columns stay. Measured share: 2014–2020 0.22–0.24, 2021 0.42, 2022 0.50,
2023 0.56, 2024 0.77, 2025 0.08, 2026 0.06, so **2021–2024 are blanked**. The 2014–2020
share still drops about a fifth of incompletions, so those per-target rates read somewhat high.

_Release tag: `espn_cfb_receiving`_

---

### percentiles

One row per percentile from 1 to 99 (99 rows). For each metric, the column holds that
metric's value at the row's percentile across all team-games that season — i.e. the
empirical distribution of the per-game Binion Box Score metrics, used to contextualize a
team's number against the FBS field. No team identity columns.

| col_name | col_type | col_description |
| --- | --- | --- |
| pctile | double | Percentile level (0.01 … 0.99). |
| GEI | double | Game Excitement Index value at this percentile. |
| EPAplay | double | EPA per play. |
| pass_success | double | Pass success rate. |
| rush_success | double | Rush success rate. |
| early_down_success | double | Early-down success rate. |
| early_down_EPA | double | Early-down EPA. |
| late_down_success | double | Late-down success rate. |
| success | double | Overall success rate. |
| yardsplay | double | Yards per play (interceptions as 0 yards). |
| dropbacks | double | Dropbacks (count). |
| rushes | double | Rushes (count). |
| EPAdropback | double | EPA per dropback. |
| EPArush | double | EPA per rush. |
| yardsdropback | double | Yards per dropback. |
| pass_explosive | double | Pass explosive-play rate. |
| rush_explosive | double | Rush explosive-play rate. |
| explosive | double | Overall explosive-play rate. |
| third_down_success | double | Third-down success rate. |
| red_zone_success | double | Red-zone success rate. |
| play_stuffed | double | Run-stuff rate over rushes (see `team_summaries.play_stuffed`). |
| nonExplosiveEpaPerPlay | double | EPA per play on non-explosive plays. |
| havoc | double | Havoc rate. |
| yardsrush | double | Yards per rush. |
| lineyards | double | Offensive-line-credited rushing yards. |
| opportunity_run | double | Share of rushes gaining 4+ yards. |
| third_down_distance | double | Third-down distance to go. |
| run_stopped | double | Run-stop rate: share of rushes sdv-py flags `stopped_run` (the box's `rushing_stopped_rate`). The flag is a plain Rush of 2 yards or fewer: a rushing touchdown, a fumbled run or a safety of 2 yards or fewer stays in the rushes but is not a stop. |
| power_success | double | Power success rate over power-situation rushes (the box's `rushing_power_success_rate`); team-games with fewer than 2 power attempts are left out. |

_Release tag: `espn_cfb_percentiles`_

---

### cfb_league_averages

One row per `(season, level, entity, category, metric)` — the mean / median / sd / n
league baseline for every published metric column, split by tier. The statistics
describe the DISTRIBUTION OF ENTITY ROWS (teams, qualified players, or team-games) —
the same population the `_rank` / `_pct` columns and the `percentiles` ladder are cut
over — not a pooled per-play rate. A null or non-finite metric value is skipped and
does not count toward `n`. Python-only (`python/cfb_data_build/league_averages.py`),
built from the finished `team_summaries` / `passing` / `rushing` / `receiving` tables
plus the per-game frame that also feeds `percentiles`; no R counterpart.

| col_name | col_type | col_description |
| --- | --- | --- |
| season | integer | Season year (e.g. 2025). |
| level | character | Tier the row is scoped to: `fbs` (all FBS), `p4` (Power 4/5 — the Power 5 including the Pac-12 for seasons 2023 and earlier, Power 4 from 2024), or `g5` (Group of 5/6, same season cutover). No `fcs` level: this family is built from FBS-vs-FBS games only. |
| entity | character | Population the row's rows are drawn from: `team` (`team_summaries`, `team_game`) or `player` (`passing`, `rushing`, `receiving`). |
| category | character | Source table the metric comes from: `team_summaries`, `passing`, `rushing`, `receiving`, or `team_game` (the per-game frame behind `percentiles`). |
| metric | character | Name of the summarized column (e.g. `EPAplay`, `TEPA`). Ids, ranks, percentiles (incl. `_pos_pct`/`_conf_pct`) and sample-size columns are never metrics. |
| mean | double | Unweighted mean of `metric` across qualifying, finite rows. |
| median | double | Median of `metric` across qualifying, finite rows. |
| sd | double | Sample standard deviation (`ddof=1`); null when `n == 1` (no spread from a single value). |
| n | integer | Count of finite, qualifying rows the statistics are computed over — the same denominator as the matching `_pct` column. |
| qualifier_min | double | The per-team-game leaderboard gate applied before summarizing a player category (14.0 dropbacks for `passing`, 6.25 carries for `rushing`, 1.875 targets for `receiving`); null for the team categories (`team_summaries`, `team_game`), which have no qualifier. |

_Release tag: `cfb_league_averages`_

---

### cfb_matchup_features

Per FBS team-game as-of matchup features (stage 41, `cfb_data_build.matchup_build`), one row
per (season, game_id, team). Every value is computed from the team's plays dated strictly
before the game; a team's first game of the season is null. Sources: the `cfbfastR_cfb_pbp`
release + CFBD `/games`, and `espn_cfb_adv_team_gamelog` for the EPA columns.

> **The EPA columns changed source in December 2026.** `epa`, `pass_epa` and `rush_epa`, here
> and in `cfb_matchup_line`, are now this repo's own EPA per rush and pass
> (`EPA_passing_overall` and `EPA_rushing_overall` over `passes` and `rushes` in
> `espn_cfb_adv_team_gamelog`), scored with one model for every season. They were means of
> CFBD's `ppa`, which repriced turnovers for 2026: average pass `ppa` fell from 0.219 to 0.120
> a play and rush from 0.132 to 0.096. The new columns sit lower (2025 pass EPA averages 0.10,
> was 0.27), so refit anything trained on the old files. 48 team-games of 2014 and 2020
> to 2024 are null where the game log has none of the team's earlier games.

| Column group | Columns |
|---|---|
| keys | `season`, `week`, `season_type`, `game_id`, `start_date`, `team_id`, `team` |
| offense (`off_*`) / defense (`def_*`), 17 each | `plays_per_game`, `3d_per_game`, `epa`, `pass_epa`, `rush_epa`, `rroe`, `1st_down_rush_rate`, `scoring_opp_rate_oe`, `pts_per_scoring_opp`, `starting_fp`, `wepa`, `success_rate`, `early_success_rate`, `late_success_rate`, `pass_success_rate`, `rush_success_rate`, `3rd_down_pct` |
| pace | `off_sec_per_play_mean`, `off_sec_per_play_median`, `def_sec_per_play_mean`, `def_sec_per_play_median` — the loop's definition (rush/pass plays with a scored `ppa`); the line's pace columns use the unfiltered expanding definition, as the source's two files do |

`3rd_down_pct` is the share of downs 1–3 that were third downs (not a conversion rate);
`rroe` is `rush − P(rush)` from the bundled `rush_expect` glm; `scoring_opp_rate_oe` is
observed minus expected scoring-opportunity rate per drive from the bundled `scoring_opp` glm;
`wepa` is EPA scaled by the 120 bundled situational weights (`cfb_model_build/cfb_matchup/artifacts/`).
It still reads the `EPA` of the `cfbfastR_cfb_pbp` file, whose 2026 season is scored with a newer
expected points model: `off_wepa` averages 2.26 to 2.53 in 2014 to 2025 and 2.94 in 2026.

### cfb_matchup_line

Per FBS-vs-FBS game (bowls dropped, CFP kept), the 268-column matchup line (stage 42). Files
built before 2026-12-27 lack the 18 CFP semifinals of 2015 to 2023: CFBD's notes name them
differently (2015 and 2016 not at all) and they were dropped as bowls. The
column order is `cfb_data_build.matchup_line.LINE_COLUMNS`.

The files start in 2004 (in 2015 until December 30, 2026). The seasons before 2014 use this
repo's `espn_cfb_pbp`. What the older ones lack:

- 2004: no prior season, so every `prev_*` column and every opener's features are null, and one
  row in ten has no features after that (ESPN has plays for two games in three).
- Before 2013: no betting lines; before 2015: no opening lines and no `talent`.
- Before 2015: no roster talent or returning production.
- BCS title games are bowls and are left out.


| Column group | Columns |
|---|---|
| game meta (22) | `game_id`, `season`, `week`, `season_type`, `start_date`, `venue_id`, `neutral_site`, `conference_game`, `notes`, `home_team_id`, `home_team`, `away_team_id`, `away_team`, `home_conference`, `away_conference`, `home_division`, `away_division`, `home_pregame_elo`, `away_pregame_elo`, `home_points`, `away_points`, `home_mov` |
| side inputs (15 × home/away) | `join_name`, `team_talent_weighted`, `talent`, `off_rtprod`, `def_rtprod`, `ovr_rtprod`, `head_coach`, `hc_tenure`, `oc_cont`, `dc_cont`, `athlete_id`, `qb_name`, `returning_qb`, `qb_starter_years`, `qb_games` — `join_name`, `talent` (CFBD `/talent`, the season's own composite; the service academies are 0), `head_coach` and `hc_tenure` (CFBD `/coaches`: the preseason incumbent; tenure counts the seasons the coach handled most of the school's games) are filled; the other eleven come from the versioned reference tables under `data/` (`cfb_data_build.matchup_reference`): roster talent and returning-production shares are imported values, coach continuity is derived from coordinator names (2003+: Wikipedia team-season articles pinned to their revisions through 2013, the imported coordinator table from 2014, each flag comparing two seasons from one source), and the QB block is derived from the ESPN pbp release (2004+). `returning_qb` is 1 when the season's starter was, for the same team last season, either the opening-day starter or the starter of a plurality of games. **The QB identity is the season's realized usage leader, not a preseason projection — it is known only after the fact, so do not feed `qb_name` / `athlete_id` / `returning_qb` / `qb_starter_years` / `qb_games` to a pregame model without re-deriving them as-of.** |
| features (34 × home/away) | the `cfb_matchup_features` offense/defense block for that game; regular-season week 1 (and any later opener) carries the prior season's full-season values |
| prior season (34 × prev_home/prev_away) | the prior season's full-season values |
| pace (4 × home/away) | as-of-date pace, prior-season full-season pace when none |
| lines | `spread_open`, `spread`, `over_under`, `over_under_open` — provider mean of CFBD `/lines` (`pk` → 0), each book once: CFBD listed DraftKings under two spellings on 56 games of December 2025. The closing price is the `Draft Kings` row's, as in CFBD's own merged answer since |
| weather (10) | `temperature` … `weather_condition` — CFBD `/games/weather`, verbatim, first row per game, joined by `game_id` (exact on the delivered 2025 line) |
| `prev_season` | `season − 1` |
| team / venue meta (25 × home/away) | `mascot` … `dome` — CFBD `/teams` for the season (identity block + the school's home venue inline; current-season values, home-team venue even at neutral sites, as the source did) |
| opponent ELO (3 × home/away) | `opp_elo_roll_avg`, `opp_elo_roll_median`, `opp_elo_roll_sum` — expanding over the team's prior FBS-vs-FBS opponents' pregame ELO by real date; week 1 from the prior season's final |
| `game_type` | `regular` / `playoff` |

Semantics inherited from the source's FROZEN seasons (its in-flight season briefly differs):
opponent-ELO rolls run over FBS-vs-FBS games only, so a team's FCS opener never counts and its
week-2 row is null; a team's opener never reads its own game (the source's in-season rule
did, for the first game only) and takes the prior season's full-season values instead.

### cfb_team_opponent_splits

One row per team-game: the opponent, EPA/play, success rate, pass/rush splits and points
(`cfb_data_build.derived.build_team_opponent_splits`). A projection of this repo's
`adv_team_gamelog`, left-joined to `adv_situational` on `(game_id, team_id)`. Every game is
kept, FCS opponents and bowls included; "FBS only" is a consumer filter. Ids are Int64.

| col_name | col_type | col_description |
| --- | --- | --- |
| season | integer | Season year (e.g. 2025). |
| season_type | integer | ESPN season type: 2 regular, 3 postseason; 4 is an all-star game (e.g. East-West Shrine), 5 the 2020-21 spring games. |
| week | integer | Week number; the postseason restarts at 1. |
| game_id | integer | ESPN game id. |
| team_id | integer | ESPN id of the team the row describes. |
| opponent_id | integer | ESPN id of its opponent. |
| opponent | character | Opponent display name. |
| is_home | logical | The team was the listed home side. |
| points_for | integer | The team's final score. |
| points_against | integer | The opponent's final score. |
| plays | integer | The team's offensive scrimmage plays (`adv_team_gamelog.scrimmage_plays`), the plays `epa_per_play` averages over. Until 2026-10 it was `EPA_plays`, which also counts special teams (2025 median 77 vs 66). |
| epa_per_play | double | Offensive EPA per play (`adv_team_gamelog.EPA_per_play`). |
| success_rate | double | Offensive EPA success rate (`adv_situational.EPA_success_rate`); null when the game has no situational row for the team. |
| pass_plays | integer | The team's offensive pass plays (`adv_team_gamelog.passes`), the plays `epa_per_pass` averages over. |
| rush_plays | integer | The team's offensive rush plays (`adv_team_gamelog.rushes`), the plays `epa_per_rush` averages over. |
| epa_per_pass | double | Offensive EPA per pass play (`adv_team_gamelog.EPA_passing_per_play`). |
| epa_per_rush | double | Offensive EPA per rush play (`adv_team_gamelog.EPA_rushing_per_play`). |
| success_rate_pass | double | Offensive EPA success rate on pass plays (`adv_situational.EPA_success_pass_rate`); null when the game has no situational row for the team. |
| success_rate_rush | double | Offensive EPA success rate on rush plays (`adv_situational.EPA_success_rush_rate`); null when the game has no situational row for the team. |
| is_conference_game | logical | ESPN's `conferenceCompetition` flag (schedule master `conference_competition`): false for conference title games, bowls and the CFP; null before 2014, when ESPN did not set it. |
| neutral_site | logical | The game was at a neutral site (`is_home` is then the listed home side). |
| opponent_fbs | logical | The opponent was FBS that season (`cfb_teams.is_fbs`); null if ESPN lists no such team. |
| game_date | date | Kickoff's calendar day in US/Eastern. |
| win | logical | `points_for > points_against`: true for a win, false for a loss; null when the game has no final score or the score is tied. |

_Release tag: `cfb_team_opponent_splits`_

---

### cfb_poll_analytics

Weekly AP (`ap`), AFCA Coaches (`coaches`) and CFP committee (`cfp`) poll history, one row
per `(season, season_type, week, poll, team_id)`, 2004+, from ESPN's core-v2 rankings
listing. Python-only (`python/cfb_data_build/polls.py`), no R counterpart. ESPN's week W
poll is the one released ENTERING week W (week 1 = preseason). ESPN files the preseason AP
and Coaches polls of 2025 and 2026 under season type 1; they are stored here as season type
2, week 1, like every other season. The postseason's week 1 is
the final poll and sequences after the regular season's last published week. Every run
rebuilds the season from ESPN (an idempotent refetch -- ESPN keeps poll history, so this
is not append-only like `cfb_fpi_weekly`); only the 25 ranked teams are captured, never
"others receiving votes".

| col_name | col_type | col_description |
| --- | --- | --- |
| season | integer | Season year (e.g. 2025). |
| season_type | integer | ESPN season type: 2 regular season, 3 postseason. |
| week | integer | ESPN week slot the poll was published in (entering that week). |
| poll | character | `ap`, `coaches` or `cfp`. |
| team_id | integer | ESPN team id, parsed from the rank's `team.$ref`. |
| rank | integer | Rank this week, 1-25; null on an exit row. |
| prev_rank | integer | Rank in this poll's previous published week; null when unranked then, or in the poll's first week. |
| move | integer | `prev_rank - rank`, so up is positive; null unless both are set. |
| entered | logical | Ranked now and not in the previous week; never true in the poll's first week. |
| exited | logical | Row emitted for a team ranked last week and not this week (`rank` null). |
| weeks_ranked | integer | Cumulative weeks ranked in this poll and season, carried on exit rows. |
| points | double | Poll points; null on exit rows. |
| first_place_votes | integer | First-place votes; null on exit rows and where ESPN omits it. |

_Release tag: `cfb_poll_analytics`_

---

### cfb_poll_week_summary

Per `(season, season_type, week, poll)` movement summary over `cfb_poll_analytics` (same
producer). An unranked team counts as rank 26, over the union of teams ranked in either
week -- exactly that week's `cfb_poll_analytics` rows.

| col_name | col_type | col_description |
| --- | --- | --- |
| season | integer | Season year. |
| season_type | integer | 2 regular season, 3 postseason. |
| week | integer | ESPN week slot. |
| poll | character | `ap`, `coaches` or `cfp`. |
| volatility | double | Population standard deviation of `prev26 - rank26`; null in the poll's first week. |
| chaos | integer | Sum of `abs(prev26 - rank26)`; null in the poll's first week. |
| entries | integer | Count of `entered` rows that week. |
| exits | integer | Count of `exited` rows that week. |

_Release tag: `cfb_poll_week_summary`_

### cfb_team_portal

Per `(season, team_id)` D-I transfer counts from ESPN roster diffs (stage 10,
`python/cfb_data_build/recruiting.py`). A move is an ESPN athlete id on team T's
season-S roster that sat on a different team's season S-1 roster (ESPN athlete ids
survive transfers), via sdv-py `cfb_transfer_moves`. One row per team on the
season-S ESPN roster, FBS and FCS mixed: filter on `teams` classification for FBS.

- **Counts D-I to D-I moves only.** JUCO, NAIA and other non-D-I arrivals never
  appear on an S-1 ESPN roster, so they are not counted.
- **Floor 2015.** ESPN rosters before 2014 list about 55 players per FBS team
  (players with stats), so a diff across them undercounts. 2014 is the first full
  roster, which makes 2015 the first full diff. A build is rejected when fewer than
  100 FBS teams carry a roster of 70 or more, or when `portal_share` is null or 0
  for more than 95% of teams (`assert_portal_is_real`).
- **Talent points are a weak join.** Each mover's recruit-star points come from the
  `cfb_recruits` release by case-folded player name (247 `recruit_id` and ESPN
  athlete ids have no crosswalk). An unmatched mover carries the 0-star default
  (20 points; FBS constants for every team).

| col_name | col_type | col_description |
| --- | --- | --- |
| season | integer | Destination season S; the S-1 roster is diffed against S. |
| team_id | integer | ESPN team id. |
| roster_n | integer | Distinct ESPN athletes on the team's season-S roster. |
| transfers_in_n | integer | Players on the season-S roster who were on a different D-I team's S-1 roster. |
| transfers_out_n | integer | Players from the team's S-1 roster who are on a different D-I team's season-S roster; a player listed by two destination rosters counts once. |
| portal_share | double | `transfers_in_n / roster_n`. |
| transfer_talent_in | double | Sum of the incoming players' recruit-star talent points. |
| transfer_talent_out | double | Sum of the outgoing players' recruit-star talent points. |
| net_transfer_talent | double | `transfer_talent_in - transfer_talent_out`. |

_Release tag: `cfb_team_portal`_

### cfb_defense_vs_position

What each defense allowed to QBs, RBs, WRs and TEs: one row per
`(season, team_id, position_group)` for the DEFENSE (stage 66,
`python/cfb_data_build/defense_vs_position.py`). The rows are sdv-py
`defense_vs_position` over the season's `cfb/pbp` and `cfb_rosters`; this producer
adds the Int64 `team_id`, the team display columns, `unattributed_target_share` and
the percentiles. Regular season + postseason, every game the pbp has, FBS and FCS
defenses together (`division` says which).

- **Which plays a group gets.** Every dropback (pass attempt or sack) is the QB's. A
  carry goes to the rusher's roster group and a target to the receiver's, so a
  completion to a tight end counts once for QB and once for TE. Groups: QB; RB = RB +
  FB; WR; TE. A carrier or receiver with no roster row, another position, or two
  groups in one season counts in no group.
- **WR and TE rows are on targets naming a receiver.** In 2024 ESPN names a receiver
  on about 69% of throws: on few incompletions and on no interception. The other
  throws count for QB and for no WR or TE row, so the WR and TE rates are over mostly
  completed passes and read high. `unattributed_target_share` says how much of a
  defense's pass volume is missing; it varies by era (FBS median 0.12 in 2014, 0.33
  in 2024). Nothing is imputed.
- **Percentiles are among FBS qualifiers.** Each `<metric>_pct` ranks the defenses
  with `division == "fbs"` and `qualified` (3 or more games) within the season's
  position group, on the Weibull position `100 * (n + 1 - rank) / (n + 1)`. **A higher
  `_pct` is always the better defense**: for every metric but one that means allowing
  less; `sack_rate_allowed` is sacks per dropback the defense got, so there more is
  better. Non-qualifiers, non-FBS defenses and a cohort under 5 teams carry null.
- **Floor 2014.** Earlier rosters list nearly every player with no position, so those
  seasons are not built and no asset is published for them.

| col_name | col_type | col_description |
| --- | --- | --- |
| season | integer | Season. |
| team_id | integer | ESPN team id of the DEFENSE. |
| pos_team | character | The defense's school name, from the unified schedule (the summaries tables' column name). |
| division | character | `fbs`, `fcs`, ... from the unified schedule. |
| conference | character | The defense's conference that season. |
| position_group | character | `QB`, `RB`, `WR` or `TE`: the offensive group the row's plays belong to. |
| plays | integer | Plays counted for the group: dropbacks for QB, plus carries and named targets by the group's players. |
| games | integer | Games with at least one of those plays. |
| epa_per_play_allowed | double | Mean EPA of the group's plays. Lower is the better defense. WR / TE: on targets naming a receiver. |
| success_rate_allowed | double | Share of the group's plays with EPA > 0. Lower is better. WR / TE: on targets naming a receiver. |
| explosive_rate_allowed | double | Share of the group's plays that are a dropback with EPA >= 2.4 or a carry with EPA >= 1.8. Lower is better. WR / TE: on targets naming a receiver. |
| dropbacks | integer | QB rows only: pass attempts plus sacks faced. |
| sack_rate_allowed | double | QB rows only: sacks per dropback the defense got. HIGHER is the better defense. |
| carries | integer | RB rows only: carries by the group's players. |
| rush_yards_per_carry_allowed | double | RB rows only: rushing yards per carry. Lower is better. |
| targets | integer | WR / TE rows only: targets naming a receiver of the group. |
| yards_per_target_allowed | double | WR / TE rows only: receiving yards per target naming a receiver (0 on a named incompletion). Lower is better. |
| qualified | logical | `games >= 3`. |
| unattributed_target_share | double | WR / TE rows only, the same value on both: of the throws against this defense (dropbacks that are not sacks), the share naming no receiver. |
| epa_per_play_allowed_pct | double | Percentile among FBS qualifiers in the season's position group; higher = allowed less EPA per play. |
| success_rate_allowed_pct | double | Same cohort; higher = allowed a lower success rate. |
| explosive_rate_allowed_pct | double | Same cohort; higher = allowed a lower explosive rate. |
| sack_rate_allowed_pct | double | QB rows only; higher = a HIGHER sack rate (the reversed column). |
| rush_yards_per_carry_allowed_pct | double | RB rows only; higher = allowed fewer yards per carry. |
| yards_per_target_allowed_pct | double | WR / TE rows only; higher = allowed fewer yards per target naming a receiver. |

_Release tag: `cfb_defense_vs_position`_

---

### cfb_paper_index_games

Who won each game on paper: one row per team per scored game, keyed
`(game_id, team_id)` (stage 67, `python/cfb_data_build/paper_index.py`). The rows are
sdv-py `sportsdataverse.analytics.paper_index.paper_index_games` over the season's `cfb/pbp`,
unchanged; this producer adds `paper_index_span`. The model is Game on Paper's Paper
Index: eight performance margins through an intercept-free logistic, so an even game
reads 50/50. The weights were fitted there and are not refitted here.

A game is scored when it is completed, has a winner and both sides ran at least 20
scrimmage snaps; regular season and postseason, FBS and FCS. The winner comes from the
game's final score (`homeFinalScore` / `awayFinalScore`). The last play row's score is stale
in some games: it named the wrong winner in 22 of them from 2004 to 2025, and read as a tie
in 24 decided games, which were left out. In 2024 that is 945 of
the 946 games in the pbp. The season sums are the `deserved_wins` / `luck_*` / `paper_index_wins` columns
of [team_summaries](#team_summaries).

| col_name | col_type | col_description |
| --- | --- | --- |
| game_id | integer | ESPN game id (Int64). |
| team_id | integer | ESPN team id (Int64), as the pbp's `pos_team_id`. |
| season | integer | Season year. |
| season_type | integer | ESPN season type of the game: 2 regular, 3 postseason. |
| week | integer | ESPN week; the postseason restarts at 1. |
| won | logical | The team outscored its opponent, by the final score. |
| paper_share | double | The team's deserved-win probability, 0-1. |
| opp_share | double | The opponent's; the two sum to 1. |
| success_margin | double | Success rate, team minus opponent. |
| explosive_margin | double | Explosive-play rate, team minus opponent. |
| explosive_epa_margin | double | EPA per successful play, team minus opponent. |
| opp_conversion_margin | double | Scoring-opportunity conversion rate, team minus opponent. |
| pts_per_opp_margin | double | Points per scoring opportunity, team minus opponent. |
| field_position_margin | double | Expected points of the average drive start, team minus opponent. |
| havoc_margin | double | Havoc created by the team's defense minus havoc it allowed. Positive favors the team. |
| turnovers_margin | double | Opponent turnovers minus the team's. Positive favors the team. |
| paper_index_span | character | `train` = the season's shares were part of the weight fit (2016-2023, in-sample), `holdout` = scored out of sample at fit time (2024-2025), though not fully clean: the EP model behind the EPA, success and explosiveness inputs was trained on seasons that include them, `out_of_span` = never seen by the fit and never evaluated. |

Not a model feature: the shares are fitted on who won.

_Release tag: `cfb_paper_index_games`_

### cfb_team_adjustment_ledger

The season Adj EPA/Play of [team_summaries](#team_summaries) laid out game by game: one row
per (game, team) for every team the fit rates (two or more valid FBS-vs-FBS games), keyed
`(game_id, team_id)` (stage 68, `python/cfb_data_build/adjustment_ledger.py`). The rows are
sdv-py `sportsdataverse.cfb.cfb_adjusted_epa_ledger` over the same frame `team_summaries` fits,
so each team's `contribution` rows sum to its published `net_adj_epa`; the build checks that
against a fresh fit and fails the season if it misses by more than 1e-9. The equality with the published
`net_adj_epa` holds when both tables are built from the same play-by-play release (the build reads the release
current at run time; an in-progress season built on a different day can differ). Plays are FBS-vs-FBS
passes and rushes that are not garbage time by the score-margin rule, as in the fit.

| col_name | col_type | col_description |
| --- | --- | --- |
| season | integer | Season year. |
| game_id | integer | ESPN game id (Int64). |
| week | integer | ESPN week; the postseason restarts at 1. |
| season_type | integer | ESPN season type of the game: 2 regular, 3 postseason. |
| team_id | integer | ESPN team id (Int64). |
| pos_team | character | The team's name as the pbp carries it. |
| opponent_id | integer | ESPN team id of the opponent (Int64). |
| site | character | `home`, `away` or `neutral` for the team. |
| off_plays | integer | The team's offensive plays in the fit that game. |
| def_plays | integer | The team's defensive plays in the fit that game; 0 when it had none (its defense mean skips the game). |
| raw_off_epa | double | The team's EPA per offensive play that game, on the fit's plays. |
| raw_def_epa | double | EPA per play the team's defense allowed that game, on the fit's plays. |
| raw_net_epa | double | `raw_off_epa - raw_def_epa`. |
| off_strength_faced | double | The opponent's fitted offense, EPA/play. |
| def_strength_faced | double | The opponent's fitted defense, EPA/play allowed. |
| schedule_adj | double | `off_strength_faced - def_strength_faced`: what the schedule term adds to the game's raw net. |
| adj_off_epa | double | `raw_off_epa - def_strength_faced`. |
| adj_def_epa | double | `raw_def_epa - off_strength_faced`. |
| adj_net_epa | double | `adj_off_epa - adj_def_epa` = `raw_net_epa + schedule_adj`. |
| off_weight | double | The game's weight in the season offense mean: 1 / the team's games with offensive plays in the fit. |
| def_weight | double | The game's weight in the season defense mean: 1 / the team's games with defensive plays in the fit. |
| raw_contribution | double | The game's raw part of the season value: `off_weight * raw_off_epa - def_weight * raw_def_epa`. |
| schedule_contribution | double | The game's schedule part: `def_weight * off_strength_faced - off_weight * def_strength_faced`. |
| contribution | double | `raw_contribution + schedule_contribution`; a team's rows sum to `net_adj_epa`. |
| net_adj_epa | double | The team's season Adj EPA/Play (the `team_summaries` value), repeated on each row. |
| loo_net_adj_epa | double | The season value refit as if this game had never been played; null when the team would keep fewer than two valid games. |
| game_influence | double | `net_adj_epa - loo_net_adj_epa`: how far this game moved the season value. |

The home-field term is fitted but not netted out of a team's own EPA (as in `team_summaries`),
so the ledger records `site` and has no home term.

_Release tag: `cfb_team_adjustment_ledger`_

### cfb_adjusted_breakdowns

Opponent-adjusted team breakdowns (success rate, down, half, quarter and play-type splits), shrunk toward the league
mean for display: one row per (season, team) for every team the fit rates in any breakdown (stage 69,
`python/cfb_data_build/adjusted_breakdowns.py`). The values are sdv-py `sportsdataverse.cfb.cfb_adjusted_breakdowns`
over the same frame `team_summaries` is built from (FBS-vs-FBS passes and rushes, garbage time dropped by the
score-margin rule); this repo adds the `season` column and the Int64 casts. Each breakdown's plays go through the
`team_summaries` Adj EPA/Play fit with the breakdown's response in place of EPA, so `epa_all_<side>_adj` minus the
league mean equals the published `adj_off_epa` / `adj_def_epa`. Which breakdowns are published, and whether as an
adjusted or a raw value, follows a pre-registered split-half reliability rule fitted on 2014-2023 (adjusted when the
adjusted value is reliable every season and clearly more reliable than raw; raw with shrinkage when only the raw value
is reliable enough; otherwise not published). Descriptive and in-sample: each value uses the whole season.

Seasons 2004+. 2004-2013 sit outside the tier fit (2014-2023): the frozen tiers and `k` apply to them unchanged.
Per-season caveats (numbers from the 2026-11-30 pre-2014 evaluation):

- Play-by-play covers 67% of FBS-vs-FBS games in 2004 (50 teams have fewer than 6), 85% in 2005, 87% in 2006 and 90%
  in 2007 (97-100% from 2008), so before 2008 the opponent adjustment rests on partial schedules.
- On split-half reliability, 2004 (20 of the 26 published breakdown-sides at their tier's floor; `epa_standard_down`
  def 0.480) and 2007 (18 of 26; mean 0.492) fall below every 2014-2025 season.
- `success_rush` off's adjusted value is below 0.50 split-half in 2009 (0.465) and 2010 (0.461).
- Pre-2014 play-by-play yardage agrees poorly with the ESPN box score (2004-2006 near zero); these breakdowns use EPA,
  down and period, not yardage.

| col_name | col_type | col_description |
| --- | --- | --- |
| season | integer | Season year. |
| team_id | integer | ESPN team id (Int64). |
| pos_team | character | The team's name as the pbp carries it. |
| `<breakdown>_<side>_raw` | double | The team's mean of the breakdown's response over its plays in the slice (`side` `off`: its offense; `def`: what its defense allowed). |
| `<breakdown>_<side>_adj` | double | The opponent-adjusted value on the same scale (league mean of the slice + the team's residual); null for every team when the breakdown is published raw. |
| `<breakdown>_<side>_shrunk` | double | The display value: `m + n / (n + k) * (v - m)`, `v` the adjusted value (or raw when published raw), `m` the slice's league mean, `k` a frozen penalty in plays per breakdown and side. |
| `<breakdown>_<side>_n` | integer | The team's plays in the slice on that side; null when the team is not rated in this breakdown. |
| `<breakdown>_<side>_rank` | double | Rank on `_shrunk` among the teams rated in this breakdown: offense highest first, defense lowest first; average ties; null when the team is not rated in it (as are `_raw`, `_adj` and `_shrunk`). |

Breakdowns (response; slice) and the sides published, with the published value: `epa_all` (EPA; all plays) off/def
adjusted; `success_all` (EPA success flag; all) off/def adjusted; `epa_early_down` (1st-2nd down) off/def adjusted;
`epa_standard_down` off/def adjusted; `epa_first_half` off/def raw; `epa_pass` off/def raw; `success_pass` off
adjusted, def raw; `epa_rush` off/def raw; `success_rush` off/def adjusted; `epa_passing_down` off raw; `epa_q1` off
raw; `explosive_rate` (EPA explosive flag; all) off raw; `success_late_down` (3rd-4th down) off/def raw; `epa_q2`
off/def raw; `iso_ppp` (EPA on successful plays) def raw. A team needs two or more games with plays on both sides of
a slice to be rated in it.

_Release tag: `cfb_adjusted_breakdowns`_

### cfb_special_teams_phase

Special teams by phase: one row per (season, team) for every team on either side of a kept punt or kickoff, or with a
rated FG attempt (stage 70, `python/cfb_data_build/special_teams_phase.py`). The phase values are sdv-py
`sportsdataverse.cfb.cfb_special_teams_phase` over the released pbp of the season's FBS-vs-FBS games (both schedule
divisions `fbs`, every play type, game 401635537 removed); this repo adds the `season` column and the Int64
casts. Field goals tried before fourth down count (5 to 9% of a season's; files from before 2026-12-25 leave them out).
Each phase is EPA per opportunity from the side of the team rated (the kicking team for punts and kickoffs, the
returning team for punt and kick returns; kickoff rows carry the receiver as `pos_team`, so their EPA is negated for
the kicking team), on plays outside garbage time by the score-margin rule, so every phase reads higher = better. The
display value is shrunk toward the phase's league mean that season by `n / (n + k)`, `k` a frozen penalty in
opportunities per phase fitted on 2014-2023 (punt 62.7, kickoff 155.4, punt return 216.7, kick return 123.5). No
opponent adjustment. Descriptive and in-sample: each value uses the whole season.

Reliability: every phase is low-reliability on one season (split-half reliability of the shrunk value .19-.41 on
2014-2023). **Kick returns are labelled noisier**: theirs is the one phase whose shrunk value is less reliable than
the raw value on 2014-2023 (.251 vs .260; it is higher on the 2024-2025 holdout, .195 vs .173), so shrinking does not
help it as it helps the other three. The phase is published; read a kick-return rank as a weak signal.

| col_name | col_type | col_description |
| --- | --- | --- |
| season | integer | Season year. |
| team_id | integer | ESPN team id (Int64). |
| pos_team | character | The team's name as the pbp carries it. |
| games | integer | The team's FBS-vs-FBS games in the season's pbp (FCS opponents are not counted). |
| `<phase>_n` | integer | The team's opportunities in the phase (punts, kickoffs, punts received, kickoffs received); null when it has none. |
| `<phase>_epa_raw` | double | Mean EPA per opportunity, from the rated team's side. |
| `<phase>_epa_shrunk` | double | The display value: `m + n / (n + k) * (raw - m)`, `m` the phase's league mean that season. |
| `<phase>_epa_per_game` | double | The shrunk deviation from the league mean times the team's opportunities per game: points per game over an average unit. |
| `<phase>_rank` | double | Rank on `_shrunk`, highest first, average ties. A team not rated in the phase gets a trailing rank (n + 1, n + 2, ... in team-id order, no meaning): filter on `<phase>_n` not null. |
| st_epa_per_game | double | The sum of the four phases' `_epa_per_game` (a phase with no opportunities adds 0). |
| st_rank | double | Rank on `st_epa_per_game`, highest first. |
| fg_att | integer | FG attempts on any down outside garbage time with EPA, a usable spot and a kicker id; null when the team has none. |
| fg_moe_raw | double | FG makes over expected per attempt (`fg_made - fg_make_prob`), the team's attempts. |
| fg_moe_shrunk | double | The attempt-weighted mean of the team's kickers' shrunk makes over expected (beta-binomial prior of 99.1 attempts toward the season's league mean). |
| fg_rank | double | Rank on `fg_moe_shrunk`, highest first, average ties. A team with no rated attempt gets a trailing rank (no meaning): filter on `fg_att` not null. |

Phases (`<phase>`): `punt`, `kickoff`, `punt_return`, `kick_return` (labelled noisier; see above). FG makes are not EPA and
are not in `st_epa_per_game`.

_Release tag: `cfb_special_teams_phase`_
