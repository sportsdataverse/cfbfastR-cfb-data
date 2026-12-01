#!/usr/bin/env bash
# A small dependency-aware step runner for daily_cfb_processor.sh. Source it, do not execute it.
#
#   sched_init                          start an empty plan (state in a fresh temp dir)
#   sched_step NAME "DEPS" CMD [ARG..]  add a step; DEPS names steps declared EARLIER
#   sched_run JOBS                      run the plan, at most JOBS steps at once
#   sched_rc NAME / sched_ok NAME       a finished step's exit code / whether it was 0
#   sched_last_failure                  the LAST failing step's rc, in declaration order (0 if none)
#   sched_plan                          print the plan (name TAB deps TAB command) without running it
#
# Steps are declared in the order the build always ran them, and a dependency must be declared
# before the step that needs it, so the declaration order is a topological order. With JOBS=1
# the runner therefore starts steps exactly in declaration order, one at a time, in the
# foreground, streaming their output as before. With JOBS>1 a step starts once every dependency
# has FINISHED (pass or fail: a dependency orders, it does not gate -- a step that needs its
# input to have succeeded checks `sched_ok` itself), the earliest-declared ready step first.
# Each concurrent step writes its own log, printed whole when the step ends, so the season log
# never interleaves two steps' lines.
#
# Each step runs in a subshell: it can set no variable in the caller. Its exit code lands in
# $SCHED_DIR/<name>.rc, which is also how sched_ok works from inside another step.

sched_init() {
  SCHED_DIR=$(mktemp -d "${TMPDIR:-/tmp}/sdv_sched.XXXXXX") || return 1
  export SCHED_DIR
  _S_NAMES=()
  _S_DEPS=()
  _S_CMDS=()
}

sched_step() {
  local name="$1" deps="$2" d known
  shift 2
  if [ -z "$name" ] || [ $# -eq 0 ]; then
    echo "::error ::sched_step needs a name and a command" >&2
    return 1
  fi
  for known in "${_S_NAMES[@]}"; do
    if [ "$known" = "$name" ]; then
      echo "::error ::sched_step: step '$name' declared twice" >&2
      return 1
    fi
  done
  for d in $deps; do
    known=0
    for n in "${_S_NAMES[@]}"; do [ "$n" = "$d" ] && known=1; done
    if [ "$known" = 0 ]; then
      echo "::error ::sched_step: '$name' depends on '$d', which is not declared before it" >&2
      return 1
    fi
  done
  _S_NAMES+=("$name")
  _S_DEPS+=("$deps")
  _S_CMDS+=("${*@Q}")
}

# Step $1's rc into _S_RC with no fork: on a box out of processes a `$(cat ...)` comes back
# empty, and an empty verdict once read as a pass. A missing or empty .rc is a failure (255).
_sched_read_rc() {
  _S_RC=
  [ -f "$SCHED_DIR/$1.rc" ] && read -r _S_RC <"$SCHED_DIR/$1.rc"
  : "${_S_RC:=255}"
}
sched_rc() { _sched_read_rc "$1"; echo "$_S_RC"; }
sched_ok() { _sched_read_rc "$1"; [ "$_S_RC" = 0 ]; }

# Also sets SCHED_LAST, so a caller can read the verdict without a `$(...)` fork.
sched_last_failure() {
  local n last=0
  for n in "${_S_NAMES[@]}"; do
    _sched_read_rc "$n"
    [ "$_S_RC" = 0 ] || last=$_S_RC
  done
  SCHED_LAST=$last
  echo "$last"
}

sched_plan() {
  local k
  for k in "${!_S_NAMES[@]}"; do
    printf '%s\t%s\t%s\n' "${_S_NAMES[$k]}" "${_S_DEPS[$k]}" "${_S_CMDS[$k]}"
  done
}

# Run step $1 (an index): the command in a subshell, then its rc to the .rc file (written last,
# through a rename, so a present .rc always means the step is over).
#
# A step that exits with a code in SCHED_RETRY_RCS (default "139 127") runs once more after
# SCHED_RETRY_PAUSE_S seconds (default 30); set SCHED_RETRY_RCS="" to turn this off. A Windows
# box short of processes kills a step as it starts a child: 139 is a segfault inside
# CreateProcess (`import polars` spawning `cmd /c ver`), 127 a child that died with 0xC0000142.
# That is the host, not the step, and one rerun of the step is cheaper than a rerun of the season.
_sched_exec() {
  local k="$1" name="${_S_NAMES[$1]}" rc r
  ( export SCHED_STEP="$name"; eval "${_S_CMDS[$k]}" )
  rc=$?
  for r in ${SCHED_RETRY_RCS-139 127}; do
    [ "$rc" = "$r" ] || continue
    echo "::warning ::step $name exited $rc (a host-crash code); running it once more in ${SCHED_RETRY_PAUSE_S:-30}s"
    sleep "${SCHED_RETRY_PAUSE_S:-30}" || :
    ( export SCHED_STEP="$name"; eval "${_S_CMDS[$k]}" )
    rc=$?
    echo "===== step $name: retry ended rc=$rc"
    break
  done
  # mv forks; if it cannot run, write the .rc in place (a redirect needs no new process)
  echo "$rc" >"$SCHED_DIR/$name.rc.tmp" && mv -f "$SCHED_DIR/$name.rc.tmp" "$SCHED_DIR/$name.rc"     || echo "$rc" >"$SCHED_DIR/$name.rc"
  return "$rc"
}

_sched_ready() {  # every dependency of step $1 has an .rc
  local d
  for d in ${_S_DEPS[$1]}; do
    [ -f "$SCHED_DIR/$d.rc" ] || return 1
  done
}

sched_run() {
  local jobs="${1:-1}" n=${#_S_NAMES[@]} k running=0 finished=0 now name rc
  case "$jobs" in '' | *[!0-9]* | 0) echo "::warning ::bad job count '$jobs'; running serially"; jobs=1 ;; esac
  local -a state=() start=() pids=()
  for k in "${!_S_NAMES[@]}"; do state[k]=pending; done
  : >"$SCHED_DIR/timeline.tsv"
  while [ "$finished" -lt "$n" ]; do
    # launch every ready step, earliest-declared first, up to the cap
    for k in "${!_S_NAMES[@]}"; do
      [ "$running" -lt "$jobs" ] || break
      if [ "${state[$k]}" != pending ] || ! _sched_ready "$k"; then continue; fi
      name="${_S_NAMES[$k]}"
      # printf's %()T is a builtin clock: no fork, so a box out of processes cannot blank it
      printf -v 'start[k]' '%(%s)T' -1
      TZ=UTC printf -- '----- step %s: start %(%H:%M:%S)T%s
' "$name" -1 "${_S_DEPS[$k]:+ (after: ${_S_DEPS[$k]})}"
      if [ "$jobs" = 1 ]; then
        _sched_exec "$k"
        state[k]=ran
        break  # report it before the next one starts
      else
        _sched_exec "$k" >"$SCHED_DIR/$name.log" 2>&1 &
        pids[k]=$!
        state[k]=running
        running=$((running + 1))
      fi
    done
    # collect every step that has ended (JOBS=1 ran its step in the foreground above)
    local reaped=0
    for k in "${!_S_NAMES[@]}"; do
      name="${_S_NAMES[$k]}"
      case "${state[$k]}" in
        running) [ -f "$SCHED_DIR/$name.rc" ] || continue
                 running=$((running - 1)) ;;
        ran) ;;
        *) continue ;;
      esac
      state[k]=reported
      finished=$((finished + 1))
      reaped=1
      _sched_read_rc "$name"
      rc=$_S_RC
      printf -v now '%(%s)T' -1
      printf '%s\t%s\t%s\t%s\n' "$name" "${start[$k]}" "$now" "$rc" >>"$SCHED_DIR/timeline.tsv"
      if [ "$jobs" != 1 ]; then
        echo "===== step $name: rc=$rc in $((now - start[k]))s -- its output:"
        cat "$SCHED_DIR/$name.log"
      fi
      echo "===== step $name: end rc=$rc ($((now - start[k]))s)"
    done
    [ "$finished" -lt "$n" ] || break
    if [ "$running" -gt 0 ] && [ "$reaped" = 0 ]; then
      # Poll, don't `wait -n`: the caller's own long-lived child (the upload pool, which exits
      # only after this returns) could otherwise hold a `wait -n` that missed a step's exit.
      # The .rc files are the record; a step whose shell is gone without one (killed outright)
      # counts as failed.
      sleep "${SCHED_POLL_S:-1}"
      for k in "${!_S_NAMES[@]}"; do
        name="${_S_NAMES[$k]}"
        if [ "${state[$k]}" = running ] && [ ! -f "$SCHED_DIR/$name.rc" ]             && ! kill -0 "${pids[$k]}" 2>/dev/null && [ ! -f "$SCHED_DIR/$name.rc" ]; then
          echo "::warning ::step $name vanished without an exit code; counting it as failed"
          echo 255 >"$SCHED_DIR/$name.rc"
        fi
      done
    elif [ "$running" = 0 ] && [ "$reaped" = 0 ]; then
      echo "::error ::scheduler stalled with $((n - finished)) step(s) unrunnable" >&2
      return 1
    fi
  done
  # only the steps' shells: the caller may have its own background job running (the upload pool)
  [ "${#pids[@]}" = 0 ] || wait "${pids[@]}" 2>/dev/null
  echo "===== steps (start/end UTC, seconds, rc):"
  while IFS=$'\t' read -r name s e rc; do
    printf '  %-24s %s  %s  %6ss  rc=%s\n' "$name" "$(date -u -d "@$s" +%H:%M:%S 2>/dev/null || echo "$s")" \
      "$(date -u -d "@$e" +%H:%M:%S 2>/dev/null || echo "$e")" "$((e - s))" "$rc"
  done <"$SCHED_DIR/timeline.tsv"
}
