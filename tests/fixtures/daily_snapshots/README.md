# Daily snapshot fixtures

Real captures used by `tests/test_daily_snapshots.py` (the producer half of
`python/daily_snapshots.py`). Copied byte-for-byte from the sdv-py branch that added the
parsers, `feat/lane-g-sources` at commit `e27014fea762` (sportsdataverse/sportsdataverse-py),
where they back `tests/test_espn_snapshots.py`. Each was captured live from a residential IP on
2026-12-15 and trimmed to a few real rows there; see that repo's `tests/fixtures/espn/README.md`
and `tests/fixtures/yahoo/README.md` for the full trim notes. Nothing here was edited or
synthesized: where a test needs a second day, it derives it from these payloads in the test
itself and says how.

| file | sdv-py path | endpoint | notes |
|---|---|---|---|
| `transactions_nfl.json` | `tests/fixtures/espn/` | <https://site.api.espn.com/apis/site/v2/sports/football/nfl/transactions?limit=500> | first 6 of 500 rows on page 1 (`count` 2565, `pageCount` 6); the CHI entry lists two moves |
| `transactions_cfb.json` | `tests/fixtures/espn/` | <https://site.api.espn.com/apis/site/v2/sports/football/college-football/transactions?limit=500> | as captured: HTTP 200, `count: 0`, no `transactions` key |
| `season_coach_nfl.json` | `tests/fixtures/espn/` | Core v2 `nfl/seasons/2026/coaches/4872749` | as captured |
| `season_coach_mbb.json` | `tests/fixtures/espn/` | Core v2 `mens-college-basketball/seasons/2027/coaches/32116` | as captured: no `experience` key |
| `season_futures_nfl.json` | `tests/fixtures/espn/` | Core v2 `nfl/seasons/2026/futures` | 2 of 21 markets, 4 books each |
| `season_futures_wbb.json` | `tests/fixtures/espn/` | Core v2 `womens-college-basketball/seasons/2027/futures` | as captured: no markets |
| `scoreboard_odds_nfl.json` | `tests/fixtures/espn/` | <https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates=20261217> | the one pregame event that day |
| `scoreboard_odds_nfl_final.json` | `tests/fixtures/espn/` | <https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard> | 2 of 15 week-15 events, all final and carrying no `odds` |
| `scoreboard_odds_nba.json` | `tests/fixtures/espn/` | <https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard> | 2 pregame events, one DraftKings `odds` entry each |
| `fpi_nba.json` | `tests/fixtures/espn/` | <https://site.web.api.espn.com/apis/fitt/v3/sports/basketball/nba/powerindex?season=2024&limit=50> | NBA 2024, last run 2024-06-28; 25 of 30 teams kept. Added to sdv-py on 2026-12-19 and copied from `main` at `80ca538e`, not from the branch above |
| `fpi_nba_2017.json` | captured for this repo | <https://site.web.api.espn.com/apis/fitt/v3/sports/basketball/nba/powerindex?season=2017&limit=200> | NBA 2017, read 2026-12-22, all 60 entries (30 teams, two each); `glossary` dropped |
| `shangrila_league_injuries_nfl.json` | `tests/fixtures/yahoo/` | `.../shangrila/leagueInjuries?...&leagueId=nfl` | 2 of 32 teams x 3 players |
| `shangrila_playbook_league_odds_nfl.json` | `tests/fixtures/yahoo/` | `.../shangrila/playbookLeagueOdds?...&league=nfl` | 2 of 15 final games, `PREGAME` and `LIVE` bets |
| `shangrila_team_transactions_nfl_22.json` | `tests/fixtures/yahoo/` | `.../shangrila/teamTransactions?...&teamId=nfl.t.22` | first 5 of 290 transactions |

`...` is `https://graphite-secure.sports.yahoo.com/v1/query/shangrila` plus
`lang=en-US&region=US&tz=America%2FChicago`.
