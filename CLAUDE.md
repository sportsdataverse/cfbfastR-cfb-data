# CLAUDE.md — cfbfastR-cfb-data

R data repo. Reshapes per-game enriched `final` JSON from `cfbfastR-cfb-raw` into release
parquet/csv/rds. Sibling of `cfbfastR-cfb-raw` (Python/uv).

## Commands
- `Rscript -e 'testthat::test_dir("tests/testthat")'` — offline reshape tests (fixture-driven).
- `Rscript R/espn_cfb_0N_*.R -s YYYY -e YYYY` — build one dataset for a season range.
- `bash scripts/daily_cfb_R_processor.sh -s YYYY -e YYYY` — build all datasets.
- `bash scripts/cron_daily_cfb.sh` — the daily build as the droplet cron runs it (chained after
  each cfbfastR-cfb-raw scrape; the only automatic producer since 2026-09-29 — `daily_cfb.yml`
  is a manual fallback). Log: `logs/cron_daily_cfb_data_YYYYMMDD.log`, ends with `EXIT=`.
- `CFB_GATE=1 bash scripts/cron_daily_cfb.sh -s YYYY -e YYYY` — reprocess republish: builds pbp +
  adv_team unpublished, runs G-CFB-1 (`python -m cfb_data_build.gate`), publishes only on PASS; a
  FAIL publishes nothing and skips that season's data commit (its log is still committed). Run it with
  `CFB_FINAL_CACHE` at cfb-raw's `cfb/json/final` (cron_daily_cfb.sh sets it): the gate fails without
  the schedule master beside it.
- `cd python && ../.venv/bin/python -m cfb_data_build.pin_guard` — exits 1 unless the venv's sdv-py commit equals
  this checkout's AND main's uv.lock pin. `cron_daily_cfb.sh` runs it before building, and every real publish
  (`publish_dataset`, `upload_artifacts`) re-checks main's pin, so a build that pulled before a pin bump merged
  cannot publish (incident 2026-11-26). `CFB_SKIP_PIN_CHECK=1` overrides, for a pin-bump branch's own republish.
- `republish_summaries.yml` (manual workflow) — rebuilds FINISHED seasons of the team-summaries family on a
  runner; the daily build writes the current season only, so a producer fix reaches older ones no other way. It
  compares with the release first (`python -m cfb_data_build.summaries_republish check`) and uploads nothing
  unless `publish` is ticked and every season passes. Its rules cover the December 2026 fixes: a later fix
  needs its own rule, not a looser one.
- `republish_past_seasons.yml` (manual workflow) — the same for `espn_cfb_adv_defensive_players`,
  `espn_cfb_rosters`, `cfb_paper_index_games`, `espn_cfb_betting`, `cfb_schedules`, `espn_cfb_schedules`,
  `cfb_special_teams_phase` and `espn_cfb_coach_tendencies`, rebuilt from released files (`python -m cfb_data_build.past_season_fixes build`;
  `datasets` names which).
  Run it before `republish_summaries.yml`: the team summaries hold the season sums of the Paper Index games.
- `republish_matchup_epa.yml` (manual workflow) — the same for the EPA columns of `cfb_matchup_features` and
  `cfb_matchup_line`, 2014 on (`python -m cfb_data_build.matchup_epa build`), or, with `fix: semifinals`, for
  the CFP semifinals missing from `cfb_matchup_line`, 2015 to 2023 (`python -m cfb_data_build.matchup_semifinals
  build`; reads CFBD), or, with `fix: quarterbacks`, for its empty quarterback cells, 2004 to 2025, from
  `data/cfb_matchup_qb_starters.csv` (`python -m cfb_data_build.matchup_quarterbacks build`).
- `Rscript R/releases_init.R` — one-time release-tag creation on both publish repos.
- `uv run python python/espn_injuries_daily_snapshot.py [-l nfl ...] [--publish]` — daily
  ESPN injuries snapshot, all 8 leagues (see "ESPN injuries" below). Build-only by default.
- `uv run python python/espn_depthcharts_daily_snapshot.py [-l nfl ...] [--publish]` — daily
  ESPN depth-chart snapshot, NFL/NBA/MLB, plus NHL when `SDV_DEPTHCHARTS_NHL=1` (see "ESPN depth
  charts" below).
- `uv run python python/daily_snapshots.py <surface> [-l nfl ...] [--publish|--dry-run]` — the
  transaction ledgers and the other daily ESPN / Yahoo surfaces (see "Daily snapshot surfaces" below).

## Conventions
- **R reshape is reshape, not re-enrich.** The R pipeline (`R/espn_cfb_0N_*.R`) reads a
  `final` JSON block, rectangularizes, conforms, writes — play-by-play enrichment stays
  upstream in sdv-py. PBP conforms to cfbfastR's `.pbp_apply_output_schema()` when the
  installed cfbfastR exposes it (graceful pass-through otherwise). **Modeling now lives
  HERE** under `python/` (moved out of `-raw`, 2026-06-17) — see "Model training" below.
- Reshape functions are **pure + unit-tested** on `tests/testthat/fixtures/final_*.json`.
  Network is isolated to `fetch_*` in `R/_data_utils.R`.
- Bind with `data.table::rbindlist(fill = TRUE)`; select with `dplyr::any_of()`;
  `check.names = FALSE` to preserve dotted/slashed column names. JSON null -> NA.
- Publish dataset releases to `sportsdataverse/sportsdataverse-data` only (via `pb_upload_both`).
  Tags: `espn_cfb_*` (PBP = `espn_cfb_pbp`).
- Datasets NOT produced: `officials`, betting `propbets` (unavailable for CFB). `power_index`
  / `linescores` are recent-seasons-only.
- Commit message: `"CFB Data Updated (Start: YYYY End: YYYY)"`. Never add AI co-author trailers.

## Model training (Python, `python/`)

The native model suite moved here from `-raw` (2026-06-17). Run from `python/`:

| Package | Entry point | Dep group |
|---|---|---|
| `model_training` (EP/WP/QBR/FG/2pt/xpass + fourth-down, era models) | `python -m cfb_model_build.model_training` | — |
| `rb_eval` | `python -m cfb_model_build.rb_eval` | `gam` (pygam) |
| `pregame_wp` | `python -m cfb_model_build.pregame_wp` | `pregame-wp` (scipy/sklearn) |
| `cpoe` | `python -m cfb_model_build.cpoe` | — |
| `cfb_matchup` (scoring_opp + rush_expect glms, WEPA weights; feeds dataset stages 41/42) | `python -m cfb_model_build.cfb_matchup` | — |

xQBR (`train-qbr`) trains on the **served** box score (`cfb/adv_passing`, sdv-py's
`advBoxScore.pass`) against ESPN labels **committed** at `models/qbr/espn_qbr_labels.parquet`
(refresh: `capture-qbr-labels --seasons ...`, a reviewed commit), and is gated against the
bundled incumbent on a frozen holdout (`models/qbr/PREREG_xqbr_retrain.md`). No arm passing =
exit 3 and no model; `cfb_model_publish` refuses a QBR model without a passing
`<stem>.gate.json` for its exact sha256. It no longer reads `cfbfastR-cfb-raw`'s QBR scraper.

Supporting packages: `cfb_data_ingest`, `cfb_model_pbp`, `cfb_model_publish`,
`cfb_model_reports`. Figures: `uv sync --group figures` (plotnine). GAM tests (`rb_eval`):
`uv sync --group gam`; they skip cleanly otherwise. Integration checklist:
`python/cfb_model_build/model_training/HANDOFF.md`. `R/espn_cfb_16_model_pbp.R` folds model output into the
published `model_pbp` dataset.

## Model registry

The registry lives at [`models/REGISTRY.md`](models/REGISTRY.md) -- one row per
model/artifact, with training data, fitting script, gates at publish, last
retrain and cadence. Rows are **mandatory for new published models/artifacts**.
`tests/test_model_registry.py` is a floor, not a guarantee: it matches on PACKAGE
names rather than per-model rows, and skips a row citing no in-repo package (an
sdv-py entry point). It catches a wholly-undocumented stage; it does not prove
every row is complete. See the header of `models/REGISTRY.md`.

## ESPN injuries — daily append snapshot, all 8 leagues

`python/espn_injuries_daily_snapshot.py` is the ONLY route to injury data, and it is
deliberately cross-league even though this is the CFB producer.

- **The per-game stage cannot work.** `R/espn_cfb_14_injuries_creation.R` +
  `python/espn_cfb_14_injuries_creation.py` read the game-summary `injuries` key, which
  ESPN always ships as `[]` (verified across the 12 most-recent raw finals). They are
  structurally incapable of emitting rows; no rerun changes that. Left in place for the
  R/Python parity chain — do not "fix" or re-run them expecting output.
- **Where the data actually is:** `espn_<lg>_injuries()` is league-level and takes no
  arguments, so a full 8-league snapshot is ~8 requests, not a per-team fan-out.
- **Why here:** `espn_cfb_injuries` is the only injuries tag in the ecosystem, so injuries
  keep one owner rather than becoming eight near-identical stages across eight `-data`
  repos. This stage fills that tag and seven siblings.
- **APPEND, not overwrite.** The endpoint reports current state with no history — the
  `as_of_date` series *is* the dataset. Each run reads the prior release asset, replaces the
  rows of every player it lists today, and re-uploads the merged history, so re-running the
  same day never duplicates it; a player only the earlier run listed stays.
- **Never publish an empty snapshot.** A league returning zero athlete rows is logged and
  skipped; no zero-row asset is written. mbb/wbb hit this every offseason day, by design.
- **The flatten lives in sdv-py, not here.** `sportsdataverse.espn_snapshots.parse_injuries_snapshot`
  owns the explode and the athlete-id recovery; this stage owns only the producer-specific
  parts (the season that names the asset, the Int64 cast, the append, the empty-league skip,
  the publish). Do not re-add a private parser — extend the library one.
- Output: `espn_{league}_injuries` / `injuries_{season}.parquet`, one row per
  `(as_of_date, league, team, athlete, injury)`. Every id column is pinned to `Int64` at
  this boundary: the library parser emits ESPN's own `Utf8`, and this repo publishes `Int64`
  because every other published ESPN asset does (`espn_cfb_rosters` carries `team_id` /
  `athlete_id` as `Int64`). The cast is `Utf8 -> Int64` — an integer parse, never through
  `float` — and a value that would not survive it raises rather than nulling a join key.
  ESPN omits `athlete.id` on this endpoint entirely (0 of 1,291 records across all 8 leagues
  on 2026-09-02); it is recovered from the player-card link.
- Build-only by default; `--publish` uploads, `--dry-run` plans. Tests:
  `tests/test_espn_injuries_snapshot.py` (offline, no network).

## ESPN depth charts — daily append snapshot (NFL / NBA / MLB; NHL behind a switch)

`python/espn_depthcharts_daily_snapshot.py`, the second cross-league current-state
snapshot in this repo. Same contract as injuries: append with `as_of_date`, never
overwrite, never write a zero-row asset. It **reuses** the injuries stage's
`read_prior` / `append_snapshot` / `_publish` rather than copying them.

- **Three leagues by default.** `nfl` (3 groups/team), `nba` and `mlb` (1 each).
  `wnba` and `cfb` answer HTTP 200 with the `depthchart` key **absent entirely** —
  ESPN publishes no depth chart for them (probed live 2026-09-02, 3 teams each), so
  they are not wired.
- **NHL is wired but OFF by default.** It was absent on 2026-09-02 too, but ESPN
  publishes it again as of 2026-12-15 (3 groups/team: Default, Power Play, Penalty
  Kill; 32 teams, so 32 more requests a day). The stage includes `nhl` only when
  `SDV_DEPTHCHARTS_NHL` is `1` or `true`; otherwise it drops it even when `-l` names
  it, because the workflow's `leagues` input is shared with injuries. In CI the
  switch is the repository variable `SDV_DEPTHCHARTS_NHL` (unset = off). Output:
  `espn_nhl_depthcharts` / `depthcharts_{season}.parquet` (2027 = 2026-27). The
  real-capture test is `test_real_nhl_capture_builds_through_the_stage`, on
  `tests/fixtures/espn_depthcharts/` (provenance README there).
- **`team_transactions` is DEAD** — `{}` (zero top-level keys) on 10 of 10 probes
  across six leagues. It is deliberately not wired. If it ever returns, transactions
  are timestamped *events*: the right shape is an append-on-new-id event log, not a
  daily state snapshot. The LEAGUE-level `transactions?limit=500` feed is alive (probed
  2026-12-15) and feeds that event log: see "Daily snapshot surfaces" below.
- **`season_coaches` is season-scoped**, so a daily snapshot is repeated bytes.
  `daily_snapshots.py espn_coaches` runs the cheap pro lists daily and the college lists weekly.
- **Cost + pacing:** one request per team, sequential, 1.5s apart — 92 requests,
  ~2.5 minutes (124 and ~3.2 minutes with NHL on). ESPN 403s under aggressive rate; do not parallelise it.
- **`position_slot` is load-bearing.** NFL's "3WR 1TE" group ships wr1/wr2/wr3, all
  carrying position id 1 / abbreviation WR. The grain is
  `(as_of_date, league, team_id, group_id, position_slot, depth_rank)` — dropping the
  slot key silently collides three different depth-chart spots.
- Flatten lives in `sportsdataverse.espn_snapshots.parse_depthchart_snapshot`; ids
  are cast to this repo's `Int64` once, at the stage's boundary.
- Output: `espn_{league}_depthcharts` / `depthcharts_{season}.parquet`. Build-only by
  default; `--publish` uploads, `--dry-run` plans. Tests:
  `tests/test_espn_depthcharts_snapshot.py` (offline, no network).

## Daily snapshot surfaces — transaction ledgers, coaches, futures, odds, power index, Yahoo

`python/daily_snapshots.py <surface>`, one registry-driven driver for eight surfaces (one
workflow step each in `espn_daily_snapshots.yml`, plus one that reads finished seasons of the power
index on request). Fetch and flatten live in `sportsdataverse.espn_snapshots` (the power index:
`python/espn_team_power_index.py`); this stage reuses the injuries stage's `append_snapshot` /
`conform_to` / `read_prior` / `_publish` and owns only the merge, the season asset and cadence.

**Runs on sdv-py main, not `uv.lock`.** The workflow installs main over the frozen sync. The lock
stays behind on purpose: the CFB builds run from it, and moving it changes what they publish, so it
moves with an approved reprocess. Until it does, `tests/test_daily_snapshots.py` and
`tests/test_espn_team_power_index_snapshot.py` cannot be collected on the locked sdv-py; `tests.yml`
runs them in their own step on main. Locally: `uv pip install
"sportsdataverse @ git+https://github.com/sportsdataverse/sportsdataverse-py.git@main"`, then
`uv run --no-sync pytest tests/test_daily_snapshots.py tests/test_espn_team_power_index_snapshot.py`.

- **Two merge shapes.** `espn_transactions` and `yahoo_transactions` are LEDGERS: the season asset
  is the union of every day's rows, one row per `(league, transaction_key)`, the newest
  `as_of_date` winning (ESPN files one entry per team per day and appends later moves to its
  description, so the newest observation is the complete one; within one day the fresh fetch, then
  the longer text, wins). A key that pages off the feed keeps its last row, and a key already in the
  PREVIOUS season's asset is updated there and relabelled with that season, not copied into the new
  one (the NBA feed files rows back to January under the next season, so a season-label flip would
  otherwise duplicate a year). Only one season back is checked.
  Everything else (coaches, futures, event odds, team power index, Yahoo injuries / odds) APPENDS by `as_of_date`
  like injuries; what a same-day re-run keeps is listed under "Two runs on one UTC day" below.
- **Tags:** `espn_{league}_{transactions,coaches,futures,event_odds,team_power_index}`, `yahoo_nfl_injuries`,
  `yahoo_{nfl,nba}_odds`, `yahoo_nfl_transactions`; asset `<dataset>_{season}.parquet`.
  `{season}` is the rows' own `season` for ESPN transactions / coaches / futures / team power index; event odds and all
  Yahoo surfaces use sdv-py's `most_recent_<league>_season()` (date math, no request) -- Yahoo's own
  label differs (it calls the 2026-27 NBA season 2026; ESPN and every SDV loader say 2027).
- **Team power index** (published since 2026-12-22). `espn_team_power_index` is ESPN's one-row-per-team
  rating table (NFL FPI; NBA, WNBA, MBB BPI) from the fitt-v3 `powerindex` page, tag
  `espn_{league}_team_power_index`, asset `team_power_index_{season}`. The repository variable
  `SDV_TEAM_POWER_INDEX=1` is what publishes it; any other value only plans the upload.
  Fetch glue is `python/espn_team_power_index.py`; the flatten is sdv-py's `parse_fpi`.
  - Not `espn_cfb_power_index` (one row per GAME and team) and not `cfb_fpi_weekly`; CFB is left out
    because it has both. ESPN answers WBB with HTTP 400 ("not supported"), and has
    no NHL table and no usable MLB one. First live read, 2026-12-22: NFL 32 teams, NBA 30, WNBA 15, MBB 365.
  - `last_updated` is when ESPN computed the run; two days with the same stamp are the same run.
    A metric listed in two blocks gets the second block's name as a suffix (`playoffbpi_playoffs`).
  - Finished seasons come from a manual run (`power_index_seasons`). A complete re-read replaces the held rows with
    the same `last_updated`, on any day; a re-read missing a team or a column with values, or one that warned, does not.
  - ESPN decides the columns, so one it stops listing stays in the season asset as nulls
    (`open_columns`); every other surface still drops a column the library retired.
  - With the variable off it builds under `out/preview`, which the missing-days report skips.
  - A finished season keeps its last table: `--seasons 2024 2025`, or the workflow's
    `power_index_seasons` input. Asked for a season it lacks, ESPN answers with the CURRENT one, so
    the stage checks the season in the answer and names the league and season as FAILED. `as_of_date`
    on those rows is the day they were read.
  - Past seasons that exist: NFL 2015 on, NBA 2017 on (2021 has 3 teams and is left out), WNBA 2023 on,
    MBB 2008 on. ESPN lists every NBA 2017 team twice, once with a 6 to 8 game record: the entry with
    the most games is kept. `bpirank` in NBA 2017 to 2020 is not a rank among 30 teams (it runs past
    50,000) and is published as null.
  - `last_updated` can predate the rest of a season's row: NFL 2022 and NBA 2022 say December 2022 but
    carry the full season's record and the title winner. Nothing says which day their rating is from.
- **Cost (sequential, paced):** transactions 5+/day, coaches ~148/day for the 5 pro leagues,
  futures 16, event odds 64 (today + 7 dates x 8 leagues), team power index 4, Yahoo 35 (32 are per-team transaction
  pages), plus two to four release-asset reads per ledger league. College coaches (cfb/mbb/wbb,
  ~1,034 Core v2 requests at 1s) run **Mondays only** (UTC); a league named with `-l` runs any day.
- **Isolation and exit code:** each league is its own call and `try`. The step exits 1, after the
  others are written and published, for a FAILED league (raised; a ledger feed, but for ESPN's in early January, or
  Yahoo's injuries in season, listing nothing; an ESPN transactions read that stopped early) or a PARTIAL one (any
  library `UserWarning`: dropped teams / coaches, or an id it could not read; the rows are still
  written, since a day cannot be re-taken). Any other zero-row snapshot day is a WARNING, never written,
  and does not fail the step (an empty futures board is a real observation). The injuries and
  depth-chart stages exit 1 for a failed league too.
- **A new ledger starts with the whole feed.** A page holds 500 rows and the feed runs back to
  the league's first move of the year (NFL 2,585 rows, NHL 1,681, MLB 3,529 on 2026-12-16), so a league with no ledger reads
  every page of the current calendar year, which is how ESPN files the feed. Runs in January, and runs
  reading back over New Year, also read the year before (`season=2025`; sportsdataverse-py #1967).
- **An early stop is never written.** After missed days the ESPN transactions fetch reads back to
  the last day the ledger holds. If a page fails on the way, writing the rest would stamp today on
  the ledger and the next run would see no gap, losing those days. So nothing is written, and the
  next run reads back from the same day. A feed that ran out on its last page is written;
  an empty page before the last one is an early stop.
- **Start time: 00:17 UTC, and rows carry the UTC day, not the hour.** GitHub starts the job hours
  late (median 15 in December 2026, about 23 at worst). From the old 13:00 slot a long delay crossed
  midnight and the day was lost (11-23, 11-30, 12-07, 12-09); from 00:17 it stays on its own day.
  `as_of_date` D can therefore be read any time from 7:17 PM Eastern on D-1 to 7 PM on D (an hour
  later in daylight time). Don't move the job back toward midday. What each source sees on an ON-TIME run:
  - NFL injuries: the report teams file in the afternoon is out by then. ESPN lists at most 25
    players per team here (`limit` changes nothing), so this file is never the full report.
  - ESPN event odds: the Eastern date plus 7 days. Evening games may be under way; filter on
    `status_state == "pre"`. Finished games list no odds.
  - Yahoo NBA odds: only the current night's slate, partly under way; filter on `game_status`. The
    next day's games are missed unless the run starts late enough for Yahoo to have moved on.
  - ESPN transactions: entries added later that evening arrive on the next run, because a page of 500
    reaches back weeks (the busiest league-day seen is 29 entries).
  - Readers: sdv-db's daily load (injuries and depth charts) reads the whole file at 15:00 UTC, 07:00
    on Saturdays. Game on Paper uses the injuries only for NBA and WNBA finals: the last list stamped
    on or before the game day, which after an on-time run is the evening before's.
- **Two runs on one UTC day make one day.** The later read wins, except:
  - injuries and depth charts: a player / team the later read does not list keeps the rows held.
    ESPN's lists are not stable within a day (2026-12-16: a later NHL read left out 14 players
    still on injured reserve), so a day is everyone listed on it. The next day starts from that
    day's own read: whoever came off the list is not carried over;
  - odds: the same for games, and a game that has started since or lists fewer rows keeps the rows
    it had (the slate moves on during the day);
  - an empty later read never touches the day, in any stage;
  - coaches, futures, Yahoo injuries: the day stays when the later read has fewer rows, unless the
    library warned that the read was partial, in which case the two are merged;
  - team power index: the day also stays when the later read fills fewer cells, since ESPN can drop
    a block of columns without dropping a team.
- **Missing days.** The last step, `python/snapshot_gaps.py`, lists in the job summary every UTC day
  absent from the files that run built (Mondays only for college coaches; not the ledgers, which
  read back), with a warning on the run page for a day lost since the previous snapshot. It also
  warns about files holding a single day: normal for a new tag or season, otherwise the history was
  lost.
- **Recovery copy.** `--clobber` deletes the old asset before uploading, so a failed upload can lose
  a season's history. Every run keeps `python/out/` as a workflow artifact for 30 days; restore from
  it with `gh run download` and `gh release upload --clobber` before the next scheduled run.
- **Known gaps (sdv-py, not this stage):** a Yahoo row without a player or type id is keyed on its
  comment, so editing that comment mints a second row; an ESPN row without a `team_id` is keyed on
  the abbreviation, name or description, so its key changes if the id is filled in later.
  Injuries and depth charts name the asset by ESPN's season label: if it changes between two runs on
  one day, that day is in both seasons' files.
- Tests: `tests/test_daily_snapshots.py` and `tests/test_espn_team_power_index_snapshot.py`, on real captures in `tests/fixtures/daily_snapshots/`.

## Inputs / outputs
- Input: `https://raw.githubusercontent.com/sportsdataverse/cfbfastR-cfb-raw/main/cfb/json/final/{id}.json`
  enumerated via `cfb_schedule_master.parquet` from the same repo.
- Output: `cfb/{dataset}/{parquet,rds,csv}/{stem}_{year}.*` + `cfb/{dataset}/cfb_{dataset}_in_data_repo.csv`.

## Reference
Data dictionary: `DATASETS.md`.

## Alt-source crosswalk fill (droplet cron)

`bash scripts/cron_alt_fill.sh -s YYYY [-e YYYY] [-n]` runs on the droplet, not in a workflow:
`/mnt/sdv_repos/bin/alt_daily.sh` (12:45 ET) calls it after parsing the season's CBS / Fox / Yahoo
box scores into `cfbfastR-cfb-alt-data`. It rebuilds that season's ESPN <-> CBS / Fox / Yahoo player crosswalk (`python/build_cfb_players_crosswalk.py`, offline), publishes to the `cfb_crosswalk` tag only the parquets whose sha256 changed, then commits them. `-n` builds into a temp tree; no commit, no publish.
