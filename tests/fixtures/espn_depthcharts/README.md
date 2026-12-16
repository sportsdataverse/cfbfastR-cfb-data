# ESPN depth-chart captures

Real ESPN payloads, committed unmodified, that `tests/test_espn_depthcharts_snapshot.py`
runs through the depth-chart stage's own code path.

| file | request | captured | notes |
|---|---|---|---|
| `nhl_team_1_depthcharts_2026-12-15.json` | `GET https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/teams/1/depthcharts` | 2026-12-15, HTTP 200, 151,044 bytes (payload `timestamp` 2026-12-15T22:48:45Z) | Boston Bruins, season 2027 type 2. Three groups: Default (6 slots, 26 athletes), Power Play (5 slots, 10), Penalty Kill (2 slots, 8). sha256 `aa12ccb4472e1022a0f3e39c664dfdf7d5db618e21578dc5d3470f97340e5739` |

Captured with plain `curl` from a residential connection, no headers or auth. The same
probe on teams 10 and 25 that day also returned the three groups; on 2026-09-02 the NHL
endpoint answered 200 with no `depthchart` key, which is why NHL was left out until now.

The whole league was also exercised live that day, build-only (nothing published):
`SDV_DEPTHCHARTS_NHL=1 python espn_depthcharts_daily_snapshot.py -l nhl --out <tmp>`
fetched all 32 teams from `espn_nhl_teams()` and wrote
`espn_nhl_depthcharts/depthcharts_2027.parquet` with 1,388 rows: 32 teams, every one
with the three groups (Default 813 rows, Power Play 320, Penalty Kill 255), no null
`athlete_id`, no duplicate grain key. The same command without the switch logged
`depthcharts_switch_off league=nhl` and wrote nothing.

Do not hand-edit a capture. To refresh one, re-capture it, replace the file, and update
this table and the counts the test asserts.
