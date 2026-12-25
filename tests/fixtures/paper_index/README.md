# paper_index fixtures

Real released rows for `python/cfb_data_build/paper_index.py` (stage 67 and the luck
columns on `team_summaries` / `team_summaries_weekly`), cut on 2026-10-04 from this
repo's committed tree at `origin/main` `531fa7404`. The 2024 pbp file is the one
sdv-py's own Paper Index fixture was cut from (same sha256 as
`sportsdataverse-py/tests/fixtures/paper_index/README.md` records).

| fixture | rows | source | source sha256 |
| --- | --- | --- | --- |
| `play_by_play_slice.parquet` | 981 (743 from 2024, 238 from 2021) | `cfb/pbp/parquet/play_by_play_2024.parquet` and `play_by_play_2021.parquet` (`espn_cfb_pbp`) | 2024 `9b4bfe6a8241cf496f7c43096c305269abc32431fc96f080e4a12302009994e3`, 2021 `2e6583fe991a0691259c35f1828738bb20998fe06ee087d678d02b7dd8b08b91` |
| `final_score_slice.parquet` | 496 | `cfb/pbp/parquet/play_by_play_{2008,2022,2024}.parquet` at `fbb8338` | 2008 `bec95c02ed61404a705487758e1a1d4128f3cff8f4f79224ef73df2781542de2`, 2022 `1a2ec88fe4c2917293bb91bffdaad47c87ce71bc69614acbf66e099f7481cc07`, 2024 `c39fdfda1ceffaed42ffbb95542bf551a1f06ffbc802ee6942cf753a3e34b08f` |
| `cfb_schedules_2024_slice.parquet` | 4 | `cfb/cfb_schedules/parquet/cfb_schedules_2024.parquet` (`cfb_schedules`) | `7feb11b7ac2eccd92afd741a59efeb7f1fd26bb51d15675ab1164cd01985a153` |

## Selection

**pbp**: every play of six games, projected to
`sportsdataverse.analytics.paper_index.PBP_COLUMNS` (23 columns), sorted by
`game_id, game_play_number`. Ids are as released: `game_id`, `pos_team_id`,
`homeTeamId`, `awayTeamId` all Int64.

| `game_id` | season | type / week | game | final | plays | why it is here |
| --- | --- | --- | --- | --- | --- | --- |
| 401636915 | 2024 | regular, 10 | Arizona State (9) at Oklahoma State (197) | 42-21 ASU | 164 | one of sdv-py's 12 oracle games; week W - 1 of the snapshot test |
| 401636917 | 2024 | regular, 11 | UCF (2116) at Arizona State (9) | 35-31 ASU | 170 | week W of the snapshot test |
| 401636934 | 2024 | regular, 13 | Texas Tech (2641) at Oklahoma State (197) | 56-48 Texas Tech | 210 | another sdv-py oracle game; a win on a 0.17 share, so the `luck_wins` and `luck_z` orders differ |
| 401677182 | 2024 | postseason, 1 | Peach Bowl, Texas (251) vs Arizona State (9, listed home) | 39-31 Texas (2OT) | 199 | a bowl: ESPN numbers the postseason from week 1 again |
| 401309543 | 2021 | regular, 1 | Norfolk State (2450) at Toledo (2649) | 49-10 Toledo | 49 | under the snap floor: the feed holds 11 Toledo and 18 Norfolk State scrimmage snaps |
| 401282705 | 2021 | regular, 2 | Toledo (2649) at Notre Dame (87) | 32-29 Notre Dame | 189 | Toledo's next game, scored, so its count is 1 and not 2 |

Arizona State is the three-game team: two wins and a loss, with a regular-season week
pair and a bowl. No 2024 game is under the 20-snap floor (all 945 decided games in the
2024 file are scored), so the floor case comes from 2021, where the committed pbp has
two such games (401309543 and 401282178).

`homeFinalScore` and `awayFinalScore` were joined on by `game_id` on 2026-12-25 from the
same two seasons at `fbb8338`; the other 23 columns are as first cut.

**final scores**: three whole games whose last play does not hold the final score
(ACC-2026-0624), same 25 columns.

| `game_id` | game | last play | final | why it is here |
| --- | --- | --- | --- | --- |
| 282852084 | 2008 week 7, 2711 at 2084 | 28-14 home | 28-34 | credited the loser |
| 401643846 | 2024 week 14, 276 at 256 | 36-30 home | 33-35 | credited the loser |
| 401416568 | 2022 week 1, 2598 at 2006 | 23-23 | 30-23 | dropped as a tie |

**schedule**: the four 2024 games' rows, columns `game_id`, `season`, `week`,
`season_type`, `season_type_id`, `home_id`, `home_team`, `home_points`, `away_id`,
`away_team`, `away_points`. The snapshot filter reads `season_type_id` and `week`; the
scores are the hand check on the win count.

## Hand numbers

Shares are `sportsdataverse.analytics.paper_index.paper_index_games` at sdv-py `caa538d4`
(sportsdataverse-py #1661: Game on Paper's 2026-12-14 cfb refit on the rev 23 pbp, holdout
2024-2025 Brier 0.0668 with every fit gate passing) on the fixture rows. They were pinned at
sdv-py `21549eec` before; the rows are unchanged, the weights are not. The two oracle games
are also Game on Paper's own module on the same rows: `game-on-paper-app` `6f961d28`
(`python/paper_index.py`, the refit, game-on-paper-app#848) run as sdv-py's
`tests/fixtures/paper_index/README.md` runs it (`compute(rows.rename({"pos_team_id":
"pos_team"}), home, away, "cfb")`) gives Oklahoma State's `homeShare` as
`0.3189225710666615` in 401636915 and `0.8321679706563448` in 401636934, within 1e-15 of
the port.

| team | game | won | `paper_share` |
| --- | --- | --- | --- |
| Arizona State | 401636915 (week 10) | yes | 0.6810774289333384 |
| Arizona State | 401636917 (week 11) | yes | 0.14429761531697294 |
| Arizona State | 401677182 (Peach Bowl) | no | 0.11293202841086192 |
| Texas Tech | 401636934 (week 13) | yes | 0.16783202934365457 |
| Toledo | 401282705 (at Notre Dame) | no | 0.6035737065562536 |

Arizona State, season: `deserved_wins` = 0.6810774289333384 + 0.14429761531697294 +
0.11293202841086192 = 0.9383070726611733; wins = 2; `luck_wins` = 2 - 0.9383070726611733
= 1.0616929273388267; variance = 0.217211 + 0.123476 + 0.100178 = 0.440865, so `luck_z`
= 1.061693 / sqrt(0.440865) = 1.598991.

The 2024 season over the five fixture teams, each metric in its own order (rank 1 first):

| team | games | wins | `deserved_wins` | `luck_wins` | `luck_wins_rank` | `luck_z` | `luck_z_rank` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Arizona State | 3 | 2 | 0.938307 | 1.061693 | 1 | 1.598991 | 2 |
| Texas Tech | 1 | 1 | 0.167832 | 0.832168 | 2 | 2.226733 | 1 |
| Texas | 1 | 1 | 0.887068 | 0.112932 | 3 | 0.356804 | 3 |
| UCF | 1 | 0 | 0.855702 | -0.855702 | 4 | -2.435184 | 5 |
| Oklahoma State | 2 | 0 | 1.151091 | -1.151091 | 5 | -1.926865 | 4 |

Texas Tech's `luck_z` is sqrt(0.832168 / 0.167832) = 2.226733: one win on a small
share is fewer wins of luck than Arizona State's three games and more standard
deviations. Oklahoma State's two losses (shares 0.318923 and 0.832168) are the reverse
against UCF's one.

Snapshots (regular season, `week <= W`, inclusive): `through_week` 1-9 hold none of
Arizona State's fixture games, 10 holds week 10, 11-16 hold weeks 10 and 11. Oklahoma
State has one game through week 12 and two from week 13. The bowl is in the season
table only.

Toledo 2021: one game counted. The 49-10 win is not scored, so it adds neither a game
nor a win: `paper_index_games_n` = 1, `luck_wins` = 0 - 0.6035737065562536.
