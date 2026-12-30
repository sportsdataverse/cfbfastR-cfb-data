#!/bin/bash
# Compile cfbfastR-cfb-data datasets, per season.
#
# EVERY dataset is now built by the Python `cfb_data_build` CLI (parity-validated
# port of the R espn_cfb_01..15 creation scripts). The last R producer,
# team_summaries (espn_cfb_15), was retired once the P2 pbp rebuild made the
# Python season-pbp source current -- its stated blocker was a stale
# load_cfb_pbp, which now returns a full current season. Only run_summary.R
# remains, and that only PRINTS a report; it produces no dataset.
#
# Per-dataset failures are GitHub warnings (non-fatal); a non-zero season RC
# fails the job at the end. `pbp` fetches the season's final.json into the
# Python cache; every later dataset reuses it via --no-fetch.
#
# Within a season the steps run side by side (scripts/_sched.sh): each step names the steps whose
# output it reads, and starts once they have finished. And a step whose release no later step
# of the season reads does not upload itself: it queues its files for the season's upload pool
# (python -m cfb_data_build.upload_pool), so the next build does not wait on `gh release upload`.
# The season's verdict and its commit wait for every step AND every upload.
#
#   CFB_DATA_JOBS   steps at once (default 4). 1 = the old serial run exactly, output streamed.
#   CFB_UPLOAD_JOBS uploads at once (default 4): the pool's size, and a dataset's rds + csv go
#                   up side by side, its parquet after both. 1 = upload in the step, one file at
#                   a time, as before. Either knob at 1 turns the pool off.
#   CFB_DROP_UPLOADED  1 (default) deletes a dataset's local rds and csv once the release has
#                   them; the parquet stays. 0 = keep them.
#   CFB_DRY_RUN=1   build only: no --publish/--upload, plus everything CFB_NO_GIT does.
#   CFB_NO_GIT=1    no git config/commit/push (nor the season and commit pin checks), no
#                   run_summary.R; publishing still happens (a test points gh at a stub).
#   CFB_DATA_BASE   ABSOLUTE dataset root to build into instead of the repo's cfb/ (a test tree).
#   CFB_LOG_DIR     where the season logs go (default logs/).
#   CFB_SCHED_PLAN=1  print the season's step plan (name, after, command) and exit; builds nothing.
set -uo pipefail

while getopts s:e: flag; do
  case "${flag}" in
    s) START_YEAR=${OPTARG};;
    e) END_YEAR=${OPTARG};;
  esac
done
END_YEAR=${END_YEAR:-$START_YEAR}

if [ "${CFB_SCHED_PLAN:-0}" = 1 ]; then
  PY=python  # the plan prints commands, it never runs them
else
  # Resolve this repo's interpreter once (never `uv run` in a long build --
  # it re-syncs the env mid-run). CFB_DATA_PY overrides.
  # shellcheck source=scripts/_venv.sh
  source "$(dirname "${BASH_SOURCE[0]}")/_venv.sh" || exit 1
fi
# shellcheck source=scripts/_sched.sh
source "$(dirname "${BASH_SOURCE[0]}")/_sched.sh" || exit 1

CFB_DATA_JOBS="${CFB_DATA_JOBS:-4}"
CFB_UPLOAD_JOBS="${CFB_UPLOAD_JOBS:-4}"
DRY_RUN="${CFB_DRY_RUN:-0}"
NO_GIT="${CFB_NO_GIT:-0}"
PUBLISH=--publish
if [ "$DRY_RUN" = 1 ]; then PUBLISH='' NO_GIT=1; fi
# The upload pool runs only when both knobs allow it; otherwise every step publishes itself, one
# file at a time, exactly as before.
UPLOAD_POOL=0
if [ "$CFB_DATA_JOBS" != 1 ] && [ "$CFB_UPLOAD_JOBS" != 1 ] && [ "$DRY_RUN" != 1 ]; then UPLOAD_POOL=1; fi
[ "$UPLOAD_POOL" = 1 ] || CFB_UPLOAD_JOBS=1
export CFB_UPLOAD_JOBS
export CFB_DROP_UPLOADED="${CFB_DROP_UPLOADED:-1}"
# Steps that publish in-process even with the pool on: a later step of the same season reads
# what they publish from the RELEASE, so it must be there before that step starts.
#   pbp           -> summaries, adjustment_ledger, adjusted_breakdowns,
#                    special_teams_phase, ratings_weekly, team_summaries_weekly, matchup_*
#   gamelog       -> matchup_* (their EPA columns, load_cfb_adv_team_gamelog)
#   cfb_schedules -> the same release readers (load_cfb_schedule)
#   cfb_rosters   -> recruiting (team_portal, returning_production via load_cfb_rosters)
#   recruiting    -> its own team_portal reads the cfb_recruits release recruits publishes
#   crosswalk     -> has its own uploader (build_cfb_crosswalk.py --upload)
PUBLISH_INLINE="pbp gamelog cfb_schedules cfb_rosters recruiting crosswalk"
LOG_DIR="${CFB_LOG_DIR:-logs}"
# The dataset root, as the python/ steps see it (they run from python/) and as the repo root does.
if [ -n "${CFB_DATA_BASE:-}" ]; then
  case "$CFB_DATA_BASE" in
    /* | [A-Za-z]:*) ;;
    *) echo "::error ::CFB_DATA_BASE must be absolute: $CFB_DATA_BASE"; exit 1 ;;
  esac
  BASE_PY="$CFB_DATA_BASE" BASE_ROOT="$CFB_DATA_BASE"
else
  BASE_PY=../cfb BASE_ROOT=cfb
fi

PY_FIRST="pbp"
PY_REST="play_participants team_box player_box drives game_rosters betting schedules linescores power_index injuries adv_team adv_passing adv_rushing adv_receiving adv_defensive adv_turnover adv_drives adv_situational adv_defensive_players adv_specialists"
# The 22 usage-box datasets: each is one section of sportsdataverse's create_usage_box,
# which returns all of them from ONE call per final. cfb_data_build memoises that call
# per process (build._USAGE_CACHE), so they build in a single invocation (run_py with
# the whole list), right after PY_REST as before. One process per dataset recomputed it
# 22 times: ~2h18m of a back season's 3h00m (2008, measured 2026-11-30). Each dataset
# still publishes right after its own build, and one that raises does not stop the rest;
# a crash of the process (OOM, segfault) loses the datasets after it, the season goes red
# (rc >= 128), and the log's last ::group:: names where it stopped.
PY_USAGE="adv_player_usage adv_position_group_usage adv_tackles adv_position_group_tackles adv_team_usage adv_drive_scripting usage_players usage_position_groups usage_tackles usage_position_group_tackles usage_teams usage_drive_scripting adv_st_kickers adv_st_punters adv_st_returners adv_st_blocks adv_st_team usage_st_kickers usage_st_punters usage_st_returners usage_st_blocks usage_st_team"
# Derived datasets -- each reads an artifact an earlier step produced, so order
# matters: gamelog <- adv_team; team_opponent_splits <- gamelog + adv_situational;
# metric_curves <- this run's cfb/pbp only (per-season curves, no schedule, no
# career history), so unlike rolling_windows it does not wait for PY_WEEKLY.
# paper_index_games <- this run's cfb/pbp only, the same way.
PY_DERIVED="gamelog team_opponent_splits metric_curves paper_index_games"
# Report-only data-integrity gate (V2). Runs after pbp because it copies the drift
# findings the pbp build recorded against the release it was about to replace. Published since the deliberate
# first espn_cfb_qa_2026 release; still report-only -- qa.BLOCKING is False, so
# the tag records the verdict and never fails the build.
PY_QA="qa"
# The UNIFIED schedule published to the `cfb_schedules` tag (what sdv-py
# `load_cfb_schedule` reads): the CFBD all-division superset UNIONed with the
# ESPN-only rows, enriched with the ESPN-native fields. It reads the `schedules`
# artifact this run just wrote, so it must follow PY_REST. Needs CFBD_API_KEY.
# Its home_rank/away_rank come from the cfbfastR-cfb-raw schedule master
# (CFB_RAW_ROOT, exported below); without it they are carried forward from the
# season's last build, the tracked cfb/cfb_schedules parquet.
PY_UNIFIED_SCHEDULES="cfb_schedules"
# Tendencies join the unified schedule onto the plays for their game-context
# splits (home/away/neutral, vs ranked, after bye, wins), reading the tracked
# cfb/cfb_schedules parquet, so they follow PY_UNIFIED_SCHEDULES: built before
# it, the newest games would carry the previous run's unscored rows and no wins.
PY_TENDENCIES="team_tendencies coach_tendencies"
# ESPN-native season rosters. Compiled straight from the raw per-game roster
# blocks over HTTP (not from an earlier step), with a REAL resolved position.
# Supersedes the legacy `rosters` dataset and R/espn_cfb_08_rosters_creation.R,
# both of which published href-only positions under a second naming stem on the
# same tag; neither runs from a driver any more.
PY_ROSTERS="cfb_rosters"
# Weekly long-format snapshots read the summaries/ratings output, so they run
# last of all. rolling_windows lives in this group too (not conceptually
# weekly, but order matters the same way): it reads the `cfb_schedules` tag
# PY_UNIFIED_SCHEDULES just published for kickoff dates, so it must run after
# that -- running it from PY_DERIVED read the PRIOR run's schedule instead of
# this season's, since PY_UNIFIED_SCHEDULES hadn't published yet.
# defense_vs_position is here for the same reason: it reads this run's cfb/pbp,
# cfb/cfb_schedules (team names, FBS flag) and cfb/cfb_rosters (position
# groups), so it follows PY_UNIFIED_SCHEDULES and PY_ROSTERS. Before 2014 it
# builds nothing and reports no failure.
PY_WEEKLY="rolling_windows ratings_weekly team_summaries_weekly defense_vs_position"
# The matchup datasets (stages 41/42) read the cfbfastR_cfb_pbp release the R
# chain published above plus CFBD /games + /lines (needs CFBD_API_KEY); the line
# also reads the PRIOR season's release for its prev_* block. No final.json. Their EPA
# columns come from the gamelog release this run publishes, so they wait for it.
PY_MATCHUP="matchup_features matchup_line"
# The adjusted-EPA ledger (stage 68) lays out the summaries' net_adj_epa game by game and must
# sum to it, so it reads the same pbp + schedule releases right after summaries publishes (not
# from PY_DERIVED, which runs before PY_UNIFIED_SCHEDULES and would read the prior schedule).
PY_LEDGER="adjustment_ledger"
# The adjusted breakdowns (stage 69) and special teams by phase (stage 70) read the same released
# pbp + unified schedule as the ledger, so they follow it for the same reason; each has its own tag.
PY_BREAKDOWNS="adjusted_breakdowns special_teams_phase"
# Roster continuity. `recruits`/`team_talent` read the 247 raw store in
# cfbfastR-cfb-raw; `returning_production` reads the ESPN player box and
# `team_portal` diffs the published ESPN season rosters (S-1 vs S) -- neither
# needs a store. Both read the `espn_cfb_rosters` tag PY_ROSTERS publishes
# earlier in the same season pass. `recruiting_proj` consumes talent + returning,
# so it runs after both. run_py does `cd python`, so the raw root must be
# absolute or resolve from there -- CFB_RAW_ROOT is exported below for exactly
# that reason.
PY_RECRUITING="recruits team_talent returning_production team_portal"
# Store-free members of PY_RECRUITING: they still run when the 247 store is absent.
PY_RECRUITING_NO_STORE="returning_production team_portal"

# Where cfb_data_build caches final.json, relative to python/ (the CLI default).
# For a multi-season republish on a box that has cfbfastR-cfb-raw checked out,
# point it at that repo's cfb/json/final: fetch_final skips files that already
# exist, so the pbp step reads the finals in place instead of re-downloading
# ~2.7 GB per season from raw.githubusercontent.com.
CFB_FINAL_CACHE="${CFB_FINAL_CACHE:-.cache/cfb_final}"
export CFB_RAW_ROOT="${CFB_RAW_ROOT:-$(cd "$(dirname "$0")/../../cfbfastR-cfb-raw" 2>/dev/null && pwd)}"

# ---------------------------------------------------------------------------------------------
# The season's steps. Each runs in its own subshell (concurrently when CFB_DATA_JOBS > 1), so a
# step reports failure through its exit code: _step runs one with SEASON_RC=0 and returns the
# SEASON_RC it ends with -- run_py and the inline steps set it exactly as they always did.
# sched_last_failure then gives the season the LAST failing step's rc, in the declared order,
# which is what the one-shell serial loop left in SEASON_RC.

# The upload queue this step's publishes go to, or nothing (publish in-process). SCHED_STEP is
# the running step's name (scripts/_sched.sh); UPLOAD_QUEUE is set only while the pool runs.
publish_queue() {
  # shellcheck disable=SC2031  # set by _sched_exec in the very subshell that runs this
  case " $PUBLISH_INLINE " in *" ${SCHED_STEP:-} "*) return 0 ;; esac
  echo "${UPLOAD_QUEUE:-}"
}

# Build one Python dataset (writes to the repo-root cfb/ via --base ../cfb). "$1" may
# be a space-separated list (PY_USAGE): cfb_data_build builds them in ONE process.
run_py() {
  local ds="$1" a args=()
  shift
  for a in "$@"; do [ "$DRY_RUN" = 1 ] && [ "$a" = --publish ] || args+=("$a"); done
  # shellcheck disable=SC2086  # $ds is split on purpose: dataset names have no spaces
  (cd python && CFB_PUBLISH_QUEUE="$(publish_queue)" "$PY" -m cfb_data_build --dataset $ds --base "$BASE_PY" --cache-dir "$CFB_FINAL_CACHE" -s "$i" -e "$i" "${args[@]}") || {
    rc=$?; echo "::warning ::cfb_data_build $ds for season $i exited with code $rc"; SEASON_RC=$rc
    return "$rc"
  }
}

_step() {
  SEASON_RC=0
  "$@"
  return "$SEASON_RC"
}

# With CFB_GATE=1 the gate block below has already built + published pbp.
step_pbp() {
  [ "${CFB_GATE:-0}" = 1 ] && { echo "pbp: built and published by the G-CFB-1 gate"; return 0; }
  run_py "$PY_FIRST" --publish
}

# Head-coach roster for the coach_tendencies stage: the vendored CSV only
# knows the seasons it was refreshed for, so refresh this one from CFBD.
# The module resolves CFBD_API_KEY itself (env, then ~/.Renviron), so the
# refresh runs unconditionally and a failure marks the season red.
# It rewrites data/cfb_coach_seasons.csv, which only coach_tendencies reads.
step_coaches() {
  (cd python && "$PY" -m cfb_data_build.coaches -s "$i" -e "$i") || {
    rc=$?; echo "::warning ::coach roster refresh for season $i exited with code $rc"; SEASON_RC=$rc
  }
}

# The tendencies' game-context splits and the adjusted breakdowns read this season's unified
# schedule; if it failed they would publish from a stale schedule or none, so they wait for the
# next run (the season is already red).
run_py_after_schedule() {
  if sched_ok cfb_schedules; then
    run_py "$@"
  else
    echo "::warning ::skipped $1 for season $i: $PY_UNIFIED_SCHEDULES failed"
  fi
}

# Model PBP for the season (espn_cfb_model_pbp, cfb/model_pbp), committed with the season below.
# EP/WP are carried from the finals, so it follows the finals' engine; CPOE uses the CP model the
# pinned sdv-py ships. CFB_MODEL_PBP=0 skips it. The training frame (cfb/pbp_train) is NOT built
# here: it is sliced from the stage-10 corpus after each corpus build (seasons --corpus).
step_model_pbp() {
  # shellcheck disable=SC2086  # $PUBLISH is empty or one flag
  (cd python && CFB_PUBLISH_QUEUE="$(publish_queue)" "$PY" -m cfb_model_build.cfb_model_pbp.seasons -s "$i" --final-dir "$CFB_FINAL_CACHE" --base "$BASE_PY" $PUBLISH) || {
    rc=$?; echo "::warning ::model_pbp for season $i exited with code $rc"; SEASON_RC=$rc
  }
}

# Recruiting: recruits/team_talent read only the 247 store, but team_portal and
# returning_production read the espn_cfb_rosters tag cfb_rosters publishes, so the
# step waits for cfb_rosters (and player_box). A 247 outage must not cost the game
# datasets; per-dataset failures are already non-fatal here.
# Guard on the input this family ACTUALLY reads (cfb/recruits/json), not on
# the raw root merely existing. CI now materialises ../cfbfastR-cfb-raw with
# ONLY cfb_schedule_master.parquet in it (for ratings_weekly /
# team_summaries_weekly), so `-d "$CFB_RAW_ROOT"` became true while the
# recruits store was still absent -- and recruits/team_talent went from
# cleanly skipped to hard failures:
#   cfb_recruits 2026: FAILED (raw store is missing complete classes [2026])
# One env var, two unrelated inputs; each guard has to check its own.
#
# The body stays at this indent: tests/cfb_data_build/test_daily_processor_recruiting.py
# lifts it out by its first comment line and runs it with run_py stubbed.
step_recruiting() {
    # team_portal starts at 2015 (recruiting.TEAM_PORTAL_FIRST_SEASON). Below it
    # the builder refuses the season outright, which would turn every backfill
    # season red for a dataset it can never have -- so it is left out there,
    # exactly as scripts/10_build_recruiting.sh's floor_for does.
    REC_ALL="$PY_RECRUITING" REC_NO_STORE="$PY_RECRUITING_NO_STORE"
    if [ "$i" -lt 2015 ]; then
      REC_ALL="${REC_ALL/team_portal/}" REC_NO_STORE="${REC_NO_STORE/team_portal/}"
    fi
    if [[ -n "$CFB_RAW_ROOT" && -d "$CFB_RAW_ROOT/cfb/recruits/json" ]]; then
      for ds in $REC_ALL; do run_py "$ds" --publish; done
    else
      echo "::warning::no 247 recruits store at ${CFB_RAW_ROOT:-<unset>}/cfb/recruits/json; skipping recruits/team_talent"
      for ds in $REC_NO_STORE; do run_py "$ds" --publish; done
    fi
}

# ESPN x Fox x Yahoo identity crosswalk (cfb_crosswalk tag): teams + schedule every run, rosters on the
# Sunday chain only (one current-roster snapshot; 2 workers -- 4 drew ESPN 403 retries on 2026-10-11).
# It was hand-run only and silently stopped at 2025; built here, cfb/crosswalk is committed below with
# the season. A failure marks the season red instead of passing quietly. Reads nothing this run builds.
step_crosswalk() {
  local xw_ds="teams schedule" up=--upload
  # The snapshot holds today's rosters, so only the season under way (August to July) fetches it: a
  # past season rebuilt on a Sunday would fetch every ESPN roster again, once per season.
  local season_now; season_now=$(($(date -u +%Y) - ($(date -u +%-m) < 8)))
  if [ "$(date -u +%u)" = 7 ] && [ "$i" = "$season_now" ]; then xw_ds="teams schedule rosters"; fi
  [ "$DRY_RUN" = 1 ] && up=
  # shellcheck disable=SC2086  # $xw_ds is split on purpose; $up is empty or one flag
  "$PY" python/build_cfb_crosswalk.py -s "$i" -e "$i" --datasets $xw_ds --roster-workers 2 \
    --out-dir "$BASE_ROOT/crosswalk/parquet" $up || {
    rc=$?; echo "::warning ::cfb crosswalk for season $i exited with code $rc"; SEASON_RC=$rc
  }
}

# Opponent-adjusted season ratings (cfb_ratings tag, read by sdv-py load_cfb_ratings and the Data
# API's cfb.ratings), rebuilt from the pbp + schedule releases this run just published. They were
# built only by cfb_ratings_cron.yml, which no pbp republish triggers, so a reprocessed season kept
# ratings from its old pbp until someone dispatched the workflow. Same call as the workflow; the
# upload goes through upload_artifacts, so the pin guard applies. The season's parquet is also kept
# under the dataset root (cfb/cfb_ratings/parquet), committed with the season like every other
# dataset. A season whose pbp or unified schedule failed keeps its published ratings (the ratings
# join the plays to the schedule; a stale one drops games silently), and the season is already red.
# Before kickoff the builder refuses a season with no rated games; that is nothing to publish yet,
# not a failure. cfb_ratings_cron.yml still publishes the newest season on its schedule: it builds
# from the same releases on the same locked sdv-py, so the two writers upload the same values.
#
# The CLI uploads EVERY cfb_ratings_*.* in its --out, so the folder holds this season only and is
# emptied first: a kept python/out/cfb_ratings would re-publish every season ever built there.
CFB_RATINGS_EMPTY="produced 0 rows -- refusing to publish an empty tag"
step_cfb_ratings() {
  if ! sched_ok pbp || ! sched_ok cfb_schedules; then
    echo "::warning ::skipped cfb_ratings for season $i: pbp or $PY_UNIFIED_SCHEDULES failed"
    return 0
  fi
  local build_only= out="out/cfb_ratings_step/$i" log rc
  [ "$DRY_RUN" = 1 ] && build_only=--build-only
  rm -rf "python/$out"
  log=$(mktemp "${TMPDIR:-/tmp}/cfb_ratings_${i}.XXXXXX.log")
  # shellcheck disable=SC2086  # $build_only is empty or one flag
  (cd python && "$PY" -m cfb_model_build.cfb_model_publish ratings --seasons "$i" --tag cfb_ratings --out "$out" $build_only) >"$log" 2>&1
  rc=$?
  cat "$log"
  if [ "$rc" != 0 ] && grep -qF -- "$CFB_RATINGS_EMPTY" "$log"; then
    rm -f "$log"
    echo "cfb_ratings for season $i: no rated games yet; nothing published"
    return 0
  fi
  rm -f "$log"
  if [ "$rc" != 0 ]; then
    echo "::warning ::cfb_ratings for season $i exited with code $rc"; SEASON_RC=$rc
    return "$rc"
  fi
  mkdir -p "$BASE_ROOT/cfb_ratings/parquet" &&
    cp "python/$out/cfb_ratings_$i.parquet" "$BASE_ROOT/cfb_ratings/parquet/" || {
    rc=$?; echo "::warning ::cfb_ratings for season $i: could not copy the parquet to $BASE_ROOT/cfb_ratings/parquet"; SEASON_RC=$rc
  }
}

# What each step reads that another step of the same season writes (a local parquet under the
# dataset root, a release tag it publishes, or data/cfb_coach_seasons.csv). Every step not named
# here reads the season's finals, which pbp fetches into the cache, so it follows pbp.
after() {
  case "$1" in
    pbp | coaches | cfb_rosters | crosswalk) echo "" ;;
    gamelog) echo "adv_team" ;;
    matchup_features | matchup_line) echo "pbp gamelog" ;;
    adv_defensive_players) echo "pbp player_box adv_team" ;;
    team_opponent_splits) echo "gamelog adv_situational" ;;
    cfb_schedules) echo "schedules" ;;
    coach_tendencies) echo "pbp cfb_schedules coaches" ;;
    team_tendencies | adjustment_ledger | adjusted_breakdowns | special_teams_phase \
      | rolling_windows | ratings_weekly | cfb_ratings) echo "pbp cfb_schedules" ;;
    summaries | team_summaries_weekly) echo "pbp cfb_schedules cfb_rosters player_box" ;;
    defense_vs_position) echo "pbp cfb_schedules cfb_rosters" ;;
    recruiting) echo "cfb_rosters player_box" ;;
    *) echo "pbp" ;;
  esac
}

# The season's plan, in the order the steps always ran (CFB_DATA_JOBS=1 runs exactly this order).
# No two steps write the same file or upload to the same release tag (pytest checks the tags), so
# publish_dataset's per-tag timestamp sidecars never race.
declare_season_steps() {
  local ds
  sched_init || return 1
  sched_step pbp "$(after pbp)" _step step_pbp
  sched_step coaches "$(after coaches)" _step step_coaches
  for ds in $PY_REST; do sched_step "$ds" "$(after "$ds")" _step run_py "$ds" --no-fetch --publish; done
  if [ -n "$PY_USAGE" ]; then sched_step usage "$(after usage)" _step run_py "$PY_USAGE" --no-fetch --publish; fi
  for ds in $PY_DERIVED $PY_QA; do sched_step "$ds" "$(after "$ds")" _step run_py "$ds" --no-fetch --publish; done
  for ds in $PY_UNIFIED_SCHEDULES; do sched_step "$ds" "$(after "$ds")" _step run_py "$ds" --publish; done
  for ds in $PY_TENDENCIES; do sched_step "$ds" "$(after "$ds")" _step run_py_after_schedule "$ds" --no-fetch --publish; done
  for ds in $PY_ROSTERS; do sched_step "$ds" "$(after "$ds")" _step run_py "$ds" --publish; done
  # The 6-table summaries family read the pbp + cfb_schedules releases and this run's cfb_rosters
  # and player_box. This ran on R (espn_cfb_15) because the Python season-pbp source was stale for
  # the current season; the P2 pbp rebuild fixed that -- load_cfb_pbp(2025) now returns 165,850
  # rows / 956 games and the Python driver builds all 6 tables for 2025. R retired here.
  sched_step summaries "$(after summaries)" _step run_py summaries --publish
  for ds in $PY_LEDGER; do sched_step "$ds" "$(after "$ds")" _step run_py "$ds" --no-fetch --publish; done
  for ds in $PY_BREAKDOWNS; do sched_step "$ds" "$(after "$ds")" _step run_py_after_schedule "$ds" --no-fetch --publish; done
  for ds in $PY_WEEKLY; do sched_step "$ds" "$(after "$ds")" _step run_py "$ds" --no-fetch --publish; done
  for ds in $PY_MATCHUP; do sched_step "$ds" "$(after "$ds")" _step run_py "$ds" --publish; done
  if [ "${CFB_MODEL_PBP:-1}" = 1 ]; then sched_step model_pbp "$(after model_pbp)" _step step_model_pbp; fi
  sched_step recruiting "$(after recruiting)" _step step_recruiting
  sched_step crosswalk "$(after crosswalk)" _step step_crosswalk
  sched_step cfb_ratings "$(after cfb_ratings)" _step step_cfb_ratings
}

if [ "${CFB_SCHED_PLAN:-0}" = 1 ]; then
  i=$START_YEAR
  declare_season_steps && sched_plan
  rc=$?
  rm -rf "$SCHED_DIR"
  exit "$rc"
fi

mkdir -p "$LOG_DIR"
ANY_FAILED=0
# per-run scratch for the verdicts the tee'd season block hands back (a shared /tmp name would
# collide with a second build on the same box)
RUN_TMP=$(mktemp -d "${TMPDIR:-/tmp}/cfbfastR_cfb_data_run.XXXXXX") || exit 1
# A later season's pin check can stop the run with earlier upload queues still here.
trap 'rm -rf -- "$RUN_TMP"' EXIT

# Commit + push, surviving a remote that moved while the build was running.
#
# The previous form pulled BEFORE staging, which can only ever abort: the build
# has just rewritten the tracked parquet/csv files, so `git pull` refuses with
# "Your local changes would be overwritten by merge". It then committed anyway,
# pushed into a non-fast-forward rejection, and swallowed all of it in
# `>/dev/null` with no rc check -- a GREEN job that published nothing. See
# wehoop-wnba-data runs 32192069433 + 32192069566 (2026-08-18).
#
# Order matters: stage and commit FIRST so the tree is clean, and only then
# reconcile with origin. `rebase --merge` rather than `pull --rebase` because
# git's default am backend base64-encodes every parquet blob it replays.
#
# The git_pull sweep's lock is held for the commit+push ONLY (cron_daily_cfb.sh releases it after
# its pull). A build-long hold starved every other droplet job that waits on the lock (the nine
# "droplet cron failing" issues, 2026-10/11). The sweep skips a checkout with tracked changes, so
# the build's dirty tree needs no lock; the commit/rebase/push window does. The subshell keeps the
# lock and git gets 9>&-, so a daemonized gc / credential cache cannot hold it after we return.
sdv_commit_push() {
  if [ "$NO_GIT" = 1 ]; then echo "[no-git] not committing: $1"; return 0; fi
  command -v flock >/dev/null || { _sdv_commit_push "$@"; return; }   # off the droplet
  ( flock -w "${GIT_PULL_LOCK_WAIT:-3600}" 9 || { echo "::error ::git_pull sweep held its lock for 1h: $1"; exit 1; }
    _sdv_commit_push "$@" 9>&- ) 9>"${GIT_PULL_LOCK:-/tmp/git_pull_sdv.lock}"
}
_sdv_commit_push() {
  local msg="$1"; shift
  # Rotate any tracked *.log over 50 MiB before staging: GitHub's pre-receive hook rejects a
  # push carrying a blob over 100 MiB, and every later push then carries it too (2026-09-30,
  # cfb_player_stats_logfile_2026.log at 105 MB). A no-op where the droplet helper is absent.
  [ -x "${SDV_ROTATE_LOGS:-/mnt/sdv_repos/bin/rotate_tracked_logs.sh}" ] && "${SDV_ROTATE_LOGS:-/mnt/sdv_repos/bin/rotate_tracked_logs.sh}" -- "$@"
  git add -- "$@" >/dev/null 2>&1 || true
  if git diff --cached --quiet; then
    echo "nothing to commit for: $msg"
    return 0
  fi
  git commit -m "$msg" >/dev/null || { echo "::warning ::commit failed: $msg"; return 1; }

  local attempt
  for attempt in 1 2 3; do
    if git push origin HEAD >/dev/null 2>&1; then
      echo "pushed: $msg (attempt $attempt)"
      return 0
    fi
    echo "push rejected (attempt $attempt); syncing with origin"
    git fetch --quiet origin main || true
    if ! git rebase --merge origin/main >/dev/null 2>&1; then
      git rebase --abort >/dev/null 2>&1 || true
      echo "::error ::cannot rebase onto origin/main for: $msg"
      return 1
    fi
  done
  echo "::error ::push still rejected after 3 attempts: $msg"
  return 1
}

for i in $(seq "${START_YEAR}" "${END_YEAR}"); do
  # cron_daily_cfb.sh pulls before syncing the interpreter. A second pull here
  # can import new code with the old dependencies. Direct callers must also
  # pull and sync before starting. Recheck after any prior season's push/rebase.
  if [ "$NO_GIT" != 1 ]; then
    (cd python && "$PY" -m cfb_data_build.pin_guard) || {
      echo "::error ::cannot verify the processor pin before season $i, so it and later seasons were not built. Commit or restore any files the last season left, pull, sync, and rerun from $i."
      exit 1
    }
  fi
  LOGFILE="$LOG_DIR/cfbfastR_cfb_data_logfile_${i}.log"
  TMPLOG=$(mktemp "${TMPDIR:-/tmp}/cfbfastR_cfb_data_${i}.XXXXXX.log")
  {
    if [ "$NO_GIT" != 1 ]; then
      # Only when unset: run by hand, this must not replace your own name in .git/config. A checkout
      # with none (an Actions runner) gets this one; the droplet's already has it stored.
      git config user.email >/dev/null || git config --local user.email "action@github.com"
      git config user.name >/dev/null || git config --local user.name "Github Action"
    fi
    SEASON_RC=0

    if [ "${CFB_GATE:-0}" = 1 ]; then
      # G-CFB-1 (REPROCESS run #2): build pbp + adv_team unpublished, gate them, and publish
      # pbp only on PASS. A FAIL restores both and skips the season's publishes and data commit
      # (the season log is still committed below). Needs CFB_FINAL_CACHE = cfb-raw's cfb/json/final.
      # Runs before (and outside) the step plan, one at a time; the plan's pbp step is then a no-op.
      # shellcheck disable=SC2086  # $PUBLISH is empty or one flag
      if ! { run_py "$PY_FIRST" && run_py adv_team --no-fetch \
          && (cd python && "$PY" -m cfb_data_build.gate --base "$BASE_PY" --finals "$CFB_FINAL_CACHE" -s "$i" $PUBLISH); }; then
        # a raise inside publish_dataset can follow a finished upload: say so, don't claim nothing went
        echo "::error ::G-CFB-1 gate or its pbp publish failed for season $i: nothing else published (if the gate PASSED, check the espn_cfb_pbp release)"
        [ "$NO_GIT" = 1 ] || git checkout -- "$BASE_ROOT/pbp" "$BASE_ROOT/adv_team"
        echo "RSCRIPT_RC=1" > "$RUN_TMP/rc_${i}"
        exit 1
      fi
    fi

    declare_season_steps || { echo "::error ::cannot plan season $i"; echo "RSCRIPT_RC=1" > "$RUN_TMP/rc_${i}"; exit 1; }
    UPLOAD_QUEUE=
    if [ "$UPLOAD_POOL" = 1 ]; then
      UPLOAD_QUEUE="$RUN_TMP/uploads_${i}"
      mkdir -p "$UPLOAD_QUEUE"
      (cd python && "$PY" -m cfb_data_build.upload_pool --queue "$UPLOAD_QUEUE" --jobs "$CFB_UPLOAD_JOBS") \
        >"$RUN_TMP/uploads_${i}.log" 2>&1 &
      POOL_PID=$!
      UPLOADS="a pool of $CFB_UPLOAD_JOBS"
    else
      UPLOADS="in each step"
    fi
    echo "season $i: ${#_S_NAMES[@]} steps, ${CFB_DATA_JOBS} at a time; uploads $UPLOADS"
    sched_run "$CFB_DATA_JOBS" || SEASON_RC=1
    sched_last_failure >/dev/null  # sets SCHED_LAST without a $(...) fork
    rc=$SCHED_LAST
    [ "$rc" != 0 ] && SEASON_RC=$rc
    rm -rf "$SCHED_DIR"
    if [ "$UPLOAD_POOL" = 1 ]; then
      # every step is done, so nothing more can be queued: let the pool drain, then judge it
      : >"$UPLOAD_QUEUE/CLOSED"
      echo "season $i: steps done at $(date -u +%H:%M:%S); waiting on the upload pool"
      wait "$POOL_PID"
      prc=$?
      left=$(shopt -s nullglob; q=("$UPLOAD_QUEUE"/*.json); echo "${#q[@]}")
      echo "===== uploads (pool of $CFB_UPLOAD_JOBS): exit $prc at $(date -u +%H:%M:%S) -- its output:"
      cat "$RUN_TMP/uploads_${i}.log"
      if [ "$prc" != 0 ] || [ "$left" != 0 ]; then
        echo "::warning ::season $i: upload pool exited $prc with $left queued upload(s) never run"
        # red either way; a failed step's own code, if any, stays the season's
        if [ "$SEASON_RC" = 0 ]; then SEASON_RC=$([ "$prc" != 0 ] && echo "$prc" || echo 1); fi
      fi
      UPLOAD_QUEUE=
    fi

    echo "RSCRIPT_RC=$SEASON_RC" > "$RUN_TMP/rc_${i}"
    # the tee pipeline runs this block in a subshell, so a push failure is
    # carried out through a sentinel like the season rc above
    # The season's files were written before any refused publish raised, so the repo copy needs the
    # same pin check as the releases (cfb_data_build.pin_guard; incident 2026-11-26).
    # Every step and every upload has finished by here.
    if [ "$NO_GIT" = 1 ]; then
      echo "[no-git] season $i built under $BASE_ROOT; not committed"
    elif (cd python && "$PY" -m cfb_data_build.pin_guard); then
      sdv_commit_push "CFB Data Updated (Start: $i End: $i)" cfb data/cfb_coach_seasons.csv || echo "PUSH_FAILED=1" > "$RUN_TMP/push_${i}"
    else
      echo "::error ::stale sportsdataverse-py pin: season $i NOT committed; rerun cron_daily_cfb.sh -s $i -e $i"
      echo "PUSH_FAILED=1" > "$RUN_TMP/push_${i}"
    fi
  } 2>&1 | tee "$TMPLOG"

  RSCRIPT_RC=$(sed 's/RSCRIPT_RC=//' "$RUN_TMP/rc_${i}" 2>/dev/null); rm -f "$RUN_TMP/rc_${i}"
  # no verdict at all means the season block died before it wrote one: red, never green
  if [ -z "$RSCRIPT_RC" ]; then
    echo "::error ::season $i ended without a verdict (the build block died); counting it as failed"
    RSCRIPT_RC=1
  fi
  if [ -f "$RUN_TMP/push_${i}" ]; then PUSH_RC=1; rm -f "$RUN_TMP/push_${i}"; fi
  cp "$TMPLOG" "$LOGFILE"
  sdv_commit_push "CFB Data log update (Start: $i End: $i)" "$LOGFILE" || PUSH_RC=1
  rm -f "$TMPLOG"
  if [ "${RSCRIPT_RC:-0}" != "0" ]; then
    echo "::error ::A creation step for season $i exited with code $RSCRIPT_RC"
    ANY_FAILED=1
  fi
done

# coach_careers sums EVERY written coach_tendencies season into one season-less
# file, so it is built and published once, after the loop, never per season (a
# per-season cut would publish a partial career table mid-run).
{
  CAREERS_RC=0
  # shellcheck disable=SC2086  # $PUBLISH is empty or one flag
  (cd python && "$PY" -m cfb_data_build --dataset coach_careers --base "$BASE_PY" --cache-dir "$CFB_FINAL_CACHE" -s "$END_YEAR" -e "$END_YEAR" --no-fetch $PUBLISH) || CAREERS_RC=$?
  sdv_commit_push "CFB Data Updated (coach careers through $END_YEAR)" cfb || CAREERS_RC=1
  echo "CAREERS_RC=$CAREERS_RC" > "$RUN_TMP/rc_careers"
} 2>&1 | tee -a "$LOG_DIR/cfbfastR_cfb_data_logfile_${END_YEAR}.log"
# the tee pipeline ran the block in a subshell: read its verdict back
CAREERS_RC=$(sed 's/CAREERS_RC=//' "$RUN_TMP/rc_careers" 2>/dev/null)
if [ "${CAREERS_RC:-1}" != "0" ]; then
  echo "::error ::coach_careers build/publish exited with code ${CAREERS_RC:-?}"
  ANY_FAILED=1
fi

[ "$NO_GIT" = 1 ] || Rscript R/run_summary.R -s "$START_YEAR" -e "$END_YEAR" || true
# A rejected push is a FAILED run, not a green one. Release assets upload on a
# separate path and can succeed while the repo mirror is left stale.
if [ "${PUSH_RC:-0}" != "0" ]; then
  echo "::error ::At least one commit failed to reach origin; the repo mirror is stale."
  exit 1
fi
[ "${ANY_FAILED:-0}" = "0" ] || exit 1
