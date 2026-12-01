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
set -uo pipefail

# Resolve this repo's interpreter once (never `uv run` in a long build --
# it re-syncs the env mid-run). CFB_DATA_PY overrides.
# shellcheck source=scripts/_venv.sh
source "$(dirname "${BASH_SOURCE[0]}")/_venv.sh" || exit 1

while getopts s:e: flag; do
  case "${flag}" in
    s) START_YEAR=${OPTARG};;
    e) END_YEAR=${OPTARG};;
  esac
done
END_YEAR=${END_YEAR:-$START_YEAR}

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
# Report-only data-integrity gate (V2). Runs after pbp so its drift gate can
# read the season parquet this run just wrote. Published since the deliberate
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
# also reads the PRIOR season's release for its prev_* block. No final.json.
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

mkdir -p logs
ANY_FAILED=0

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
  LOGFILE="logs/cfbfastR_cfb_data_logfile_${i}.log"
  TMPLOG=$(mktemp "/tmp/cfbfastR_cfb_data_${i}.XXXXXX.log")
  {
    git pull >/dev/null
    git config --local user.email "action@github.com"
    git config --local user.name "Github Action"
    SEASON_RC=0

    # Build one Python dataset (writes to the repo-root cfb/ via --base ../cfb). "$1" may
    # be a space-separated list (PY_USAGE): cfb_data_build builds them in ONE process.
    run_py() {
      local ds="$1"; shift
      # shellcheck disable=SC2086  # $ds is split on purpose: dataset names have no spaces
      (cd python && "$PY" -m cfb_data_build --dataset $ds --base ../cfb --cache-dir "$CFB_FINAL_CACHE" -s "$i" -e "$i" "$@") || {
        rc=$?; echo "::warning ::cfb_data_build $ds for season $i exited with code $rc"; SEASON_RC=$rc
        return "$rc"
      }
    }

    if [ "${CFB_GATE:-0}" = 1 ]; then
      # G-CFB-1 (REPROCESS run #2): build pbp + adv_team unpublished, gate them, and publish
      # pbp only on PASS. A FAIL restores both and skips the season's publishes and data commit
      # (the season log is still committed below). Needs CFB_FINAL_CACHE = cfb-raw's cfb/json/final.
      if ! { run_py "$PY_FIRST" && run_py adv_team --no-fetch \
          && (cd python && "$PY" -m cfb_data_build.gate --base ../cfb --finals "$CFB_FINAL_CACHE" -s "$i" --publish); }; then
        # a raise inside publish_dataset can follow a finished upload: say so, don't claim nothing went
        echo "::error ::G-CFB-1 gate or its pbp publish failed for season $i: nothing else published (if the gate PASSED, check the espn_cfb_pbp release)"
        git checkout -- cfb/pbp cfb/adv_team
        echo "RSCRIPT_RC=1" > "/tmp/_rc_${i}"
        exit 1
      fi
    else
      run_py "$PY_FIRST" --publish
    fi
    # Head-coach roster for the coach_tendencies stage: the vendored CSV only
    # knows the seasons it was refreshed for, so refresh this one from CFBD.
    # The module resolves CFBD_API_KEY itself (env, then ~/.Renviron), so the
    # refresh runs unconditionally and a failure marks the season red.
    (cd python && "$PY" -m cfb_data_build.coaches -s "$i" -e "$i") || {
      rc=$?; echo "::warning ::coach roster refresh for season $i exited with code $rc"; SEASON_RC=$rc
    }
    for ds in $PY_REST; do run_py "$ds" --no-fetch --publish; done
    [ -n "$PY_USAGE" ] && run_py "$PY_USAGE" --no-fetch --publish
    for ds in $PY_DERIVED; do run_py "$ds" --no-fetch --publish; done
    for ds in $PY_QA; do run_py "$ds" --no-fetch --publish; done
    # The tendencies' game-context splits read this season's unified schedule
    # for kickoff dates; if it failed, they would publish from a stale schedule
    # or none, so they wait for the next run (the season is already red).
    SCHED_OK=1
    for ds in $PY_UNIFIED_SCHEDULES; do run_py "$ds" --publish || SCHED_OK=0; done
    if [ "$SCHED_OK" = 1 ]; then
      for ds in $PY_TENDENCIES; do run_py "$ds" --no-fetch --publish; done
    else
      echo "::warning ::skipped $PY_TENDENCIES for season $i: $PY_UNIFIED_SCHEDULES failed"
    fi
    for ds in $PY_ROSTERS; do run_py "$ds" --publish; done

    # The 6-table summaries family. This ran on R (espn_cfb_15) because the
    # Python season-pbp source was stale for the current season; the P2 pbp
    # rebuild fixed that -- load_cfb_pbp(2025) now returns 165,850 rows / 956
    # games and the Python driver builds all 6 tables for 2025. R retired here.
    run_py summaries --publish
    for ds in $PY_LEDGER; do run_py "$ds" --no-fetch --publish; done
    # like the tendencies: a failed unified schedule would leave them reading the prior run's
    if [ "$SCHED_OK" = 1 ]; then
      for ds in $PY_BREAKDOWNS; do run_py "$ds" --no-fetch --publish; done
    else
      echo "::warning ::skipped $PY_BREAKDOWNS for season $i: $PY_UNIFIED_SCHEDULES failed"
    fi

    for ds in $PY_WEEKLY; do run_py "$ds" --no-fetch --publish; done
    for ds in $PY_MATCHUP; do run_py "$ds" --publish; done

    # Model PBP for the season (espn_cfb_model_pbp, cfb/model_pbp), committed with the season below.
    # EP/WP are carried from the finals, so it follows the finals' engine; CPOE uses the CP model the
    # pinned sdv-py ships. CFB_MODEL_PBP=0 skips it. The training frame (cfb/pbp_train) is NOT built
    # here: it is sliced from the stage-10 corpus after each corpus build (seasons --corpus).
    if [ "${CFB_MODEL_PBP:-1}" = 1 ]; then
      (cd python && "$PY" -m cfb_model_build.cfb_model_pbp.seasons -s "$i" --final-dir "$CFB_FINAL_CACHE" --base ../cfb --publish) || {
        rc=$?; echo "::warning ::model_pbp/pbp_train for season $i exited with code $rc"; SEASON_RC=$rc
      }
    fi

    # Recruiting last: it depends on nothing above, and a 247 outage must not
    # cost the game datasets. Per-dataset failures are already non-fatal here.
    # Guard on the input this family ACTUALLY reads (cfb/recruits/json), not on
    # the raw root merely existing. CI now materialises ../cfbfastR-cfb-raw with
    # ONLY cfb_schedule_master.parquet in it (for ratings_weekly /
    # team_summaries_weekly), so `-d "$CFB_RAW_ROOT"` became true while the
    # recruits store was still absent -- and recruits/team_talent went from
    # cleanly skipped to hard failures:
    #   cfb_recruits 2026: FAILED (raw store is missing complete classes [2026])
    # One env var, two unrelated inputs; each guard has to check its own.
    #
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

    # ESPN x Fox x Yahoo identity crosswalk (cfb_crosswalk tag): teams + schedule every run, rosters on the
    # Sunday chain only (one current-roster snapshot; 2 workers -- 4 drew ESPN 403 retries on 2026-10-11).
    # It was hand-run only and silently stopped at 2025; built here, cfb/crosswalk is committed below with
    # the season. A failure marks the season red instead of passing quietly.
    XW_DS="teams schedule"
    if [ "$(date -u +%u)" = 7 ] && [ "$i" = "$END_YEAR" ]; then XW_DS="teams schedule rosters"; fi
    "$PY" python/build_cfb_crosswalk.py -s "$i" -e "$i" --datasets $XW_DS --roster-workers 2 --upload || {
      rc=$?; echo "::warning ::cfb crosswalk for season $i exited with code $rc"; SEASON_RC=$rc
    }

    echo "RSCRIPT_RC=$SEASON_RC" > "/tmp/_rc_${i}"
    # the tee pipeline runs this block in a subshell, so a push failure is
    # carried out through a sentinel like the season rc above
    # The season's files were written before any refused publish raised, so the repo copy needs the
    # same pin check as the releases (cfb_data_build.pin_guard; incident 2026-11-26).
    if (cd python && "$PY" -m cfb_data_build.pin_guard); then
      sdv_commit_push "CFB Data Updated (Start: $i End: $i)" cfb data/cfb_coach_seasons.csv || echo "PUSH_FAILED=1" > "/tmp/_push_${i}"
    else
      echo "::error ::stale sportsdataverse-py pin: season $i NOT committed; rerun cron_daily_cfb.sh -s $i -e $i"
      echo "PUSH_FAILED=1" > "/tmp/_push_${i}"
    fi
  } 2>&1 | tee "$TMPLOG"

  RSCRIPT_RC=$(sed 's/RSCRIPT_RC=//' "/tmp/_rc_${i}" 2>/dev/null); rm -f "/tmp/_rc_${i}"
  if [ -f "/tmp/_push_${i}" ]; then PUSH_RC=1; rm -f "/tmp/_push_${i}"; fi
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
  (cd python && "$PY" -m cfb_data_build --dataset coach_careers --base ../cfb --cache-dir "$CFB_FINAL_CACHE" -s "$END_YEAR" -e "$END_YEAR" --no-fetch --publish) || CAREERS_RC=$?
  sdv_commit_push "CFB Data Updated (coach careers through $END_YEAR)" cfb || CAREERS_RC=${CAREERS_RC:-1}
  echo "CAREERS_RC=$CAREERS_RC" > /tmp/_rc_careers
} 2>&1 | tee -a "logs/cfbfastR_cfb_data_logfile_${END_YEAR}.log"
# the tee pipeline ran the block in a subshell: read its verdict back
CAREERS_RC=$(sed 's/CAREERS_RC=//' /tmp/_rc_careers 2>/dev/null); rm -f /tmp/_rc_careers
if [ "${CAREERS_RC:-1}" != "0" ]; then
  echo "::error ::coach_careers build/publish exited with code ${CAREERS_RC:-?}"
  ANY_FAILED=1
fi

Rscript R/run_summary.R -s "$START_YEAR" -e "$END_YEAR" || true
# A rejected push is a FAILED run, not a green one. Release assets upload on a
# separate path and can succeed while the repo mirror is left stale.
if [ "${PUSH_RC:-0}" != "0" ]; then
  echo "::error ::At least one commit failed to reach origin; the repo mirror is stale."
  exit 1
fi
[ "${ANY_FAILED:-0}" = "0" ] || exit 1
