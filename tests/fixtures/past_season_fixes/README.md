# Released rows for the odds and schedules rebuild (ACC-2026-0338)

Captured 2026-12-25.

- `betting_released.parquet`: six rows of the released `betting_{season}.parquet`
  (sportsdataverse-data, tag `espn_cfb_betting`), as they were before the rebuild.
- `betting_json.json`: the same games' `cfb/betting/json/{game_id}.json` from
  cfbfastR-cfb-raw `main`, keyed by game id, cut to the fields `reshape_betting` reads.
- `schedules_released.parquet`: six rows of the released `cfb_schedules_{season}.parquet`
  (tag `cfb_schedules`).

| game | why |
| --- | --- |
| 400869446 (2016) | line banked as text, released as null |
| 400869447, 400869433 (2016) | a core-odds line and a default one, both released right |
| 400935255 (2017) | released total of -1 |
| 401234566 (2020) | favorite taken from a provider without a spread |
| 401249011 (2020) | total of 0 |
| 401207168 (2020), 401012796 (2018) | canceled and postponed, released as 0-0 |
| 401421096 (2022) | completed with no score known, released as 0-0 |
| 401013038 (2018) | called off at 7-0 |
| 401207098 (2020), 401773541 (2025) | played; one side's points missing |

## Closing lines, 2023 on (sportsdataverse-py issue 1612)

Captured 2026-12-30.

- `betting_released_late.parquet`: five rows of the released `betting_{season}.parquet`.
- `betting_json_late.json`: the same games' banked odds, cut to the fields the line is picked from.

| game | why |
| --- | --- |
| 401520361 (2023) | released at ESPN BET's current line, -17.5; it closed at -18.5 |
| 401523986 (2023) | line from ESPN's summary, which stays as released |
| 401628455 (2024) | ESPN BET's close beside its in-game line |
| 401628483 (2024) | only ESPN's in-game line was banked |
| 401778302 (2025) | DraftKings only |

## ESPN's own schedule (ACC-2026-0338)

Captured 2026-12-30.

- `espn_schedules_released.parquet`: eight rows of the released `cfb_schedule_{season}.parquet` (tag
  `espn_cfb_schedules`): two canceled and two postponed games of 2020, three finals, and 401013038 of 2018.
- `espn_called_off.json`: the header and game info of 401235433 (canceled) and 401013038 (called off at 7-0)
  from cfbfastR-cfb-raw `cfb/json/final`.

## Coach seasons (ACC-2026-0575)

The first 80 columns of Alabama, Arizona and Toledo in 2011, captured 2026-12-30.

- `coach_released_2011.parquet`: from tag `espn_cfb_coach_tendencies`, uploaded 2026-12-28.
- `coach_rebuilt_2011.parquet`: what `past_season_fixes` makes of the released plays.
- `coach_teams_2011.parquet`: the teams' games and plays, from tag `espn_cfb_team_tendencies`.
