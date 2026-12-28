"""The nightly driver's step scheduler: order, dependencies, failures, and release tags.

``scripts/_sched.sh`` runs a season's steps side by side. These tests drive it under bash with
stub steps, and drive ``scripts/daily_cfb_processor.sh`` itself with a stub interpreter in its
build-only mode, so the assertions are on what the driver does, not on a re-implementation.
"""

from __future__ import annotations

import os
import shlex
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
PROCESSOR = SCRIPTS / "daily_cfb_processor.sh"


def _find_bash() -> str | None:
    """A real bash: on Windows, the first ``bash.exe`` on PATH that is not a WSL launcher, else Git Bash.

    Same rule as test_daily_processor_recruiting.py: a bare ``"bash"`` resolves to the WSL launcher there.
    """
    if os.name != "nt":
        return shutil.which("bash")
    for d in filter(None, os.environ.get("PATH", "").split(os.pathsep)):
        exe = Path(d) / "bash.exe"
        if exe.is_file() and not {"system32", "sysnative", "windowsapps"} & {
            x.lower() for x in exe.parts
        }:
            return str(exe)
    git = (
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Git"
        / "bin"
        / "bash.exe"
    )
    return str(git) if git.is_file() else None


BASH = _find_bash()
pytestmark = pytest.mark.skipif(
    BASH is None, reason="needs bash on PATH (Git Bash on Windows)"
)

#: The order the driver ran its steps in before they ran side by side; CFB_DATA_JOBS=1 keeps it.
LEGACY_ORDER = [
    "pbp", "coaches",
    "play_participants", "team_box", "player_box", "drives", "game_rosters", "betting",
    "schedules", "linescores", "power_index", "injuries", "adv_team", "adv_passing",
    "adv_rushing", "adv_receiving", "adv_defensive", "adv_turnover", "adv_drives",
    "adv_situational", "adv_defensive_players", "adv_specialists",
    "usage",
    "gamelog", "team_opponent_splits", "metric_curves", "paper_index_games",
    "qa",
    "cfb_schedules", "team_tendencies", "coach_tendencies",
    "cfb_rosters", "summaries", "adjustment_ledger", "adjusted_breakdowns", "special_teams_phase",
    "rolling_windows", "ratings_weekly", "team_summaries_weekly", "defense_vs_position",
    "matchup_features", "matchup_line", "model_pbp", "recruiting", "crosswalk",
    "cfb_ratings",
]  # fmt: skip


def _bash(
    prog: str, env: dict | None = None, check: bool = True
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [BASH, "-c", prog],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=check,
        env={**os.environ, **(env or {})},
        cwd=REPO,
    )


def _plan(season: int = 2026) -> list[tuple[str, list[str], list[str]]]:
    out = _bash(
        f"bash {shlex.quote(PROCESSOR.as_posix())} -s {season} -e {season}",
        {"CFB_SCHED_PLAN": "1"},
    )
    rows = []
    for line in out.stdout.splitlines():
        name, deps, cmd = line.split("\t")
        rows.append((name, deps.split(), shlex.split(cmd)))
    return rows


# --- the season plan -------------------------------------------------------------------------


def test_plan_keeps_the_serial_order():
    """Declaration order is the run order at CFB_DATA_JOBS=1: it must stay the old serial one."""
    assert [name for name, _, _ in _plan()] == LEGACY_ORDER


def test_every_dependency_is_declared_earlier():
    seen: set[str] = set()
    for name, deps, _ in _plan():
        assert set(deps) <= seen, (name, set(deps) - seen)
        seen.add(name)


def test_finals_readers_wait_for_pbp():
    """pbp fetches the season's finals into the cache every --no-fetch step then reads."""
    plan = {name: (deps, cmd) for name, deps, cmd in _plan()}
    ancestors: dict[str, set[str]] = {}
    for name, (deps, _) in plan.items():
        ancestors[name] = set(deps).union(*(ancestors[d] for d in deps))
    for name, (_, cmd) in plan.items():
        if "--no-fetch" in cmd:
            assert "pbp" in ancestors[name], name


def test_the_defensive_box_waits_for_the_files_it_is_filled_from():
    """Read early, the fill would use the last run's box and miss the newest games."""
    deps = {name: deps for name, deps, _ in _plan()}
    assert {"player_box", "adv_team"} <= set(deps["adv_defensive_players"])


def test_the_matchup_files_wait_for_the_game_log():
    """Their EPA columns are read from the gamelog release this run publishes."""
    deps = {name: deps for name, deps, _ in _plan()}
    for step in ("matchup_features", "matchup_line"):
        assert {"pbp", "gamelog"} <= set(deps[step])


def _tags(step: str, cmd: list[str]) -> set[str]:
    """Every release tag a planned step can upload to."""
    from cfb_data_build import derived, fpi, recruiting, rosters_espn, schedules_unified
    from cfb_data_build.config import REGISTRY, SUMMARIES_REGISTRY

    def of(ds: str) -> set[str]:
        if ds == "summaries":
            return {s.tag for s in SUMMARIES_REGISTRY.values()}
        for table in (
            fpi.SPECS,
            derived.SPECS,
            recruiting.RECRUITING_SPECS,
            schedules_unified.SPECS,
            {"cfb_rosters": rosters_espn.SPEC},
            REGISTRY,
        ):
            if ds in table:
                return {table[ds].tag}
        raise AssertionError(f"no release tag known for dataset {ds!r}")

    body = cmd[1:]  # drop _step
    if body[0] in ("run_py", "run_py_after_schedule"):
        return set().union(*(of(ds) for ds in body[1].split()))
    return {
        "step_pbp": of("pbp"),
        "step_coaches": set(),
        "step_model_pbp": {"espn_cfb_model_pbp"},
        "step_recruiting": set().union(*(of(ds) for ds in recruiting.RECRUITING_SPECS)),
        "step_crosswalk": {"cfb_crosswalk"},
        "step_cfb_ratings": {"cfb_ratings"},
    }[body[0]]


def test_no_two_steps_upload_to_one_tag():
    """publish_dataset re-stamps a tag's timestamp sidecars with --clobber after each upload, and
    creates a missing release; two concurrent publishes to ONE tag could race on both. Every step
    owns its tags, so any two steps may run at once."""
    owner: dict[str, str] = {}
    for name, _, cmd in _plan():
        for tag in _tags(name, cmd):
            assert tag not in owner, (
                f"{tag} is published by both {owner[tag]} and {name}"
            )
            owner[tag] = name


# --- the scheduler on stub steps -------------------------------------------------------------

_STUBS = """
set -uo pipefail
source scripts/_sched.sh
EV="$1"
work() {  # name seconds rc
  echo "start $1" >>"$EV"; sleep "$2"; echo "end $1" >>"$EV"; return "$3"
}
"""


def _events(tmp_path: Path, jobs: int, steps: str) -> tuple[list[str], str]:
    ev = tmp_path / "events.txt"
    prog = f"""{_STUBS}
SCHED_POLL_S=0.1 SCHED_RETRY_PAUSE_S=0
sched_init
{steps}
sched_run {jobs}
echo "LAST=$(sched_last_failure)"
"""
    out = subprocess.run(
        [BASH, "-c", prog, "bash", ev.as_posix()],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        cwd=REPO,
    )
    return (ev.read_text().split("\n")[:-1] if ev.exists() else []), out.stdout


def _max_running(events: list[str]) -> int:
    running = peak = 0
    for e in events:
        running += 1 if e.startswith("start") else -1
        peak = max(peak, running)
    return peak


def test_jobs_1_runs_one_step_at_a_time_in_order(tmp_path):
    events, _ = _events(
        tmp_path,
        1,
        """sched_step a "" work a 0.2 0
sched_step b "" work b 0 0
sched_step c "a" work c 0 0""",
    )
    assert events == ["start a", "end a", "start b", "end b", "start c", "end c"]


def test_dependencies_order_and_the_cap_holds(tmp_path):
    events, _ = _events(
        tmp_path,
        2,
        """sched_step a "" work a 0.6 0
sched_step b "" work b 0.2 0
sched_step c "" work c 0.2 0
sched_step d "a" work d 0 0
sched_step e "b c" work e 0 0""",
    )
    assert _max_running(events) == 2  # side by side, but never more than the cap
    assert events.index("start d") > events.index("end a")
    assert events.index("start e") > max(events.index("end b"), events.index("end c"))


def test_a_failed_step_is_recorded_and_does_not_stop_the_rest(tmp_path):
    events, out = _events(
        tmp_path,
        3,
        """sched_step a "" work a 0 3
sched_step b "a" work b 0 0
sched_step c "" work c 0.3 5
sched_step d "" work d 0 0""",
    )
    assert sorted(e for e in events if e.startswith("end")) == [
        "end a",
        "end b",
        "end c",
        "end d",
    ]
    # the LAST failing step in declared order, as the serial loop's SEASON_RC was
    assert "LAST=5" in out
    assert "===== step a: end rc=3" in out


def test_step_timings_survive_a_date_that_prints_nothing(tmp_path):
    # On a box out of processes, `$(date +%s)` came back empty and `now - start` raised an
    # arithmetic error that ended the season block without a verdict (2026-12-01, season 2024).
    _, out = _events(
        tmp_path,
        2,
        """date() { :; }
sched_step a "" work a 0 0
sched_step b "a" work b 0 4""",
    )
    assert "===== step a: end rc=0" in out
    assert "===== step b: end rc=4" in out
    assert "LAST=4" in out


@pytest.mark.parametrize("jobs", [1, 3])
def test_a_failed_step_stays_failed_when_cat_prints_nothing(tmp_path, jobs):
    # The verdict used to be read with `$(cat ...)`; an empty read skipped the failure and the
    # season came out green. Reads are fork-free now and a missing verdict counts as failed.
    _, out = _events(
        tmp_path,
        jobs,
        """cat() { :; }
sched_step a "" work a 0 3
sched_step b "" work b 0 0""",
    )
    assert "LAST=3" in out
    assert "===== step a: end rc=3" in out


def test_a_step_reads_a_dependency_verdict(tmp_path):
    _, out = _events(
        tmp_path,
        2,
        """sched_step a "" work a 0 1
guarded() { sched_ok a && echo "RAN b" || echo "SKIPPED b"; }
sched_step b "a" guarded""",
    )
    assert "SKIPPED b" in out


def test_concurrent_output_is_not_interleaved(tmp_path):
    _, out = _events(
        tmp_path,
        2,
        """chatty() { for n in 1 2 3; do echo "$1 line $n"; sleep 0.1; done; }
sched_step a "" chatty a
sched_step b "" chatty b""",
    )
    lines = [ln for ln in out.splitlines() if " line " in ln]
    assert lines in (
        [f"a line {n}" for n in (1, 2, 3)] + [f"b line {n}" for n in (1, 2, 3)],
        [f"b line {n}" for n in (1, 2, 3)] + [f"a line {n}" for n in (1, 2, 3)],
    )


def test_a_dependency_must_be_declared_first():
    out = _bash(
        "source scripts/_sched.sh; sched_init; sched_step b 'a' true", check=False
    )
    assert out.returncode != 0
    assert "not declared before it" in out.stderr


# --- the whole driver, build-only, with a stub interpreter -------------------------------------


@pytest.fixture()
def stub_driver(tmp_path):
    """Run daily_cfb_processor.sh with a fake python that logs each call and its upload queue.

    Build-only (CFB_DRY_RUN) by default; ``publish=True`` runs with CFB_NO_GIT instead, so the
    steps get --publish and the upload pool starts -- every one of them the stub, so nothing
    leaves the box.
    """
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "fake_python"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$* Q=${{CFB_PUBLISH_QUEUE:+queued}}" >>"{calls.as_posix()}"\n'
        # a --dataset call for $FAIL_DS fails, like a builder that raised
        'if [ -n "${FAIL_DS:-}" ] && [[ " $* " == *" --dataset $FAIL_DS "* ]]; then exit 7; fi\n'
        # FAIL_DS=cfb_ratings fails the ratings publish the same way
        'if [ "${FAIL_DS:-}" = cfb_ratings ] && [[ " $* " == *" cfb_model_build.cfb_model_publish ratings "* ]]; then exit 7; fi\n'
        # FAIL_DS=cfb_ratings_empty: the builder's refusal of a season with no rated games
        'if [ "${FAIL_DS:-}" = cfb_ratings_empty ] && [[ " $* " == *" cfb_model_build.cfb_model_publish ratings "* ]]; then\n'
        '  echo "ValueError: cfb_ratings: season 2026 produced 0 rows -- refusing to publish an empty tag" >&2; exit 1; fi\n'
        # the ratings CLI writes cfb_ratings_<season>.parquet under --out (relative to python/), then
        # uploads every cfb_ratings_*.* there: say which files that would be
        'if [[ " $* " == *" cfb_model_build.cfb_model_publish ratings "* ]]; then\n'
        '  a=("$@"); for k in "${!a[@]}"; do case "${a[$k]}" in --out) o=${a[$((k+1))]};; --seasons) s=${a[$((k+1))]};; esac; done\n'
        '  mkdir -p "$o" && : >"$o/cfb_ratings_$s.parquet"\n'
        '  echo "RATINGS_OUT [$(cd "$o" && ls cfb_ratings_*.* | tr "\\n" " ")]"; fi\n'
        # a queued publish leaves a job, as publish_dataset does in queue mode
        'if [ -n "${CFB_PUBLISH_QUEUE:-}" ] && [[ " $* " == *" --publish "* ]]; then\n'
        '  : >"$CFB_PUBLISH_QUEUE/$RANDOM$RANDOM-$$.json"; fi\n'
        # the pool: lives until the driver closes the queue, then finishes every job -- or
        # fails (FAIL_POOL=exit), or exits 0 leaving them unpublished (FAIL_POOL=leave)
        'if [[ " $* " == *" cfb_data_build.upload_pool "* ]]; then\n'
        '  while [ "$1" != --queue ]; do shift; done; q=$2\n'
        '  until [ -f "$q/CLOSED" ]; do sleep 0.1; done\n'
        '  [ "${FAIL_POOL:-}" = exit ] && exit 1\n'
        '  [ "${FAIL_POOL:-}" = leave ] && exit 0\n'
        '  for f in "$q"/*.json; do [ -e "$f" ] && mv "$f" "$f.done"; done\n'
        '  echo "POOL drained $(ls "$q" | grep -c done)"\n'
        "fi\n"
        "exit 0\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)

    def run(
        jobs: int,
        fail: str = "",
        *,
        publish: bool = False,
        upload_jobs: int = 4,
        fail_pool: str = "",
    ) -> tuple[int, list[str], str]:
        if calls.exists():
            calls.unlink()
        env = {
            "TMPDIR": tmp_path.as_posix(),
            "CFB_DATA_PY": fake.as_posix(),
            "CFB_DRY_RUN": "0" if publish else "1",
            "CFB_NO_GIT": "1",
            "CFB_DATA_JOBS": str(jobs),
            "CFB_UPLOAD_JOBS": str(upload_jobs),
            "FAIL_POOL": fail_pool,
            "SCHED_POLL_S": "0.1",
            "SCHED_RETRY_PAUSE_S": "0",
            "CFB_DATA_BASE": (tmp_path / "cfb").as_posix(),
            "CFB_LOG_DIR": (tmp_path / "logs").as_posix(),
            "CFB_RAW_ROOT": (tmp_path / "raw").as_posix(),
            "FAIL_DS": fail,
        }
        out = _bash(
            f"bash {shlex.quote(PROCESSOR.as_posix())} -s 2026 -e 2026",
            env,
            check=False,
        )
        assert not list(tmp_path.glob("cfbfastR_cfb_data_run.*"))
        return out.returncode, calls.read_text().splitlines(), out.stdout

    return run


def test_pin_refusal_removes_only_this_runs_upload_scratch(tmp_path):
    """A previous season's closed upload queue must not survive a stale pin."""
    (tmp_path / "python").mkdir()
    guard = tmp_path / "reject_pin"
    guard.write_text(
        """#!/usr/bin/env bash
set -eu
[[ "$*" == "-m cfb_data_build.pin_guard" ]] || exit 2
run=("$TMPDIR"/cfbfastR_cfb_data_run.*)
other="$TMPDIR/cfbfastR_cfb_data_run.other"
mkdir "${run[0]}/uploads_2025" "$other"
touch "${run[0]}/uploads_2025/CLOSED" "${run[0]}/uploads_2025.log" "$other/keep"
echo "refusing pin with prior uploads"
exit 1
""",
        newline="\n",
    )
    guard.chmod(guard.stat().st_mode | stat.S_IEXEC)
    out = _bash(
        f"cd {shlex.quote(tmp_path.as_posix())} && bash {shlex.quote(PROCESSOR.as_posix())} -s 2026",
        {
            "TMPDIR": tmp_path.as_posix(),
            "CFB_DATA_PY": guard.as_posix(),
            "CFB_NO_GIT": "0",
            "CFB_DRY_RUN": "0",
        },
        check=False,
    )
    assert out.returncode == 1
    assert "refusing pin with prior uploads" in out.stdout
    assert "cannot verify the processor pin before season 2026" in out.stdout
    other = tmp_path / "cfbfastR_cfb_data_run.other"
    assert (other / "keep").exists()
    assert list(tmp_path.glob("cfbfastR_cfb_data_run.*")) == [other]


def _step_of(call: str) -> str:
    """Which planned step a stub-python call belongs to."""
    args = call.split()
    if "--dataset" in args:
        ds = args[args.index("--dataset") + 1]
        return "usage" if ds == "adv_player_usage" else ds
    if "cfb_data_build.coaches" in args:
        return "coaches"
    if "cfb_model_build.cfb_model_pbp.seasons" in args:
        return "model_pbp"
    if any(a.endswith("build_cfb_crosswalk.py") for a in args):
        return "crosswalk"
    if "cfb_data_build.upload_pool" in args:
        return "upload_pool"
    if "cfb_model_build.cfb_model_publish" in args:
        return "cfb_ratings"
    return "?"


def test_driver_jobs_1_calls_every_step_in_the_serial_order(stub_driver):
    rc, calls, _ = stub_driver(1)
    assert rc == 0
    steps = [_step_of(c) for c in calls]
    # no 247 store in the stub raw root: the recruiting step runs its store-free datasets
    expected = [s for s in LEGACY_ORDER if s != "recruiting"]
    expected[expected.index("crosswalk") : expected.index("crosswalk")] = [
        "returning_production",
        "team_portal",
    ]
    assert steps[:-1] == expected
    assert steps[-1] == "coach_careers"  # once, after the season loop
    assert not any("--publish" in c or "--upload" in c for c in calls)  # build-only


def test_driver_runs_the_same_calls_in_parallel(stub_driver):
    _, serial, _ = stub_driver(1)
    rc, parallel, out = stub_driver(4)
    assert rc == 0
    assert sorted(parallel) == sorted(serial)
    assert "46 steps, 4 at a time" in out


@pytest.mark.parametrize("jobs", [1, 4])
def test_driver_a_failed_dataset_turns_the_season_red(stub_driver, jobs):
    rc, calls, out = stub_driver(jobs, fail="team_box")
    assert rc == 1
    assert "::error ::A creation step for season 2026 exited with code 7" in out
    assert "summaries" in [_step_of(c) for c in calls]  # the rest still ran


def test_driver_skips_schedule_readers_when_the_schedule_failed(stub_driver):
    rc, calls, out = stub_driver(4, fail="cfb_schedules")
    assert rc == 1
    ran = {_step_of(c) for c in calls}
    assert (
        not {
            "team_tendencies",
            "coach_tendencies",
            "adjusted_breakdowns",
            "special_teams_phase",
        }
        & ran
    )
    assert "::warning ::skipped team_tendencies for season 2026" in out


def _ratings_calls(calls: list[str]) -> list[list[str]]:
    return [c.split() for c in calls if _step_of(c) == "cfb_ratings"]


def test_driver_rebuilds_the_seasons_ratings_after_its_pbp(stub_driver):
    """A pbp republish rebuilds the season's cfb_ratings release (no workflow watches the pbp
    publish): once per season, after pbp and the unified schedule, uploading itself."""
    plan = {name: deps for name, deps, _ in _plan()}
    assert set(plan["cfb_ratings"]) == {"pbp", "cfb_schedules"}
    rc, calls, _ = stub_driver(4, publish=True)
    assert rc == 0
    (call,) = _ratings_calls(calls)
    assert call[call.index("--seasons") + 1] == "2026"
    assert call[call.index("--tag") + 1] == "cfb_ratings"
    assert "--build-only" not in call
    assert call[-1] == "Q="  # uploads in-process; the pool never sees it


def test_driver_keeps_the_ratings_parquet_under_the_dataset_root(stub_driver, tmp_path):
    """The season commit stages cfb/, so the ratings parquet sits there beside every other dataset."""
    rc, _, _ = stub_driver(4)
    assert rc == 0
    assert (
        tmp_path / "cfb" / "cfb_ratings" / "parquet" / "cfb_ratings_2026.parquet"
    ).is_file()


def test_driver_build_only_does_not_upload_the_ratings(stub_driver):
    rc, calls, _ = stub_driver(4)
    assert rc == 0
    (call,) = _ratings_calls(calls)
    assert "--build-only" in call


def test_driver_uploads_only_this_seasons_ratings(stub_driver):
    """The CLI uploads every cfb_ratings_*.* in --out: a season built there before must not ride along."""
    stale = REPO / "python" / "out" / "cfb_ratings_step" / "2026"
    stale.mkdir(parents=True, exist_ok=True)
    (stale / "cfb_ratings_2004.parquet").write_bytes(b"")
    rc, _, out = stub_driver(4, publish=True)
    assert rc == 0
    assert "RATINGS_OUT [cfb_ratings_2026.parquet ]" in out


@pytest.mark.parametrize("failed", ["pbp", "cfb_schedules"])
def test_driver_skips_the_ratings_when_an_input_failed(stub_driver, failed):
    rc, calls, out = stub_driver(4, fail=failed, publish=True)
    assert rc == 1
    assert not _ratings_calls(calls)
    assert (
        "::warning ::skipped cfb_ratings for season 2026: pbp or cfb_schedules failed"
        in out
    )


def test_driver_a_season_with_no_rated_games_is_not_a_failure(stub_driver, tmp_path):
    """Before kickoff the builder refuses an empty season: nothing to publish yet, the season stays green."""
    rc, calls, out = stub_driver(4, fail="cfb_ratings_empty", publish=True)
    assert rc == 0
    assert len(_ratings_calls(calls)) == 1
    assert "cfb_ratings for season 2026: no rated games yet; nothing published" in out
    assert not (tmp_path / "cfb" / "cfb_ratings").exists()


def test_driver_a_failed_ratings_build_turns_the_season_red(stub_driver):
    rc, calls, out = stub_driver(4, fail="cfb_ratings", publish=True)
    assert rc == 1
    assert len(_ratings_calls(calls)) == 1
    assert "::warning ::cfb_ratings for season 2026 exited with code 7" in out
    assert "could not copy the parquet" not in out  # a failed build copies nothing


# --- the upload pool -------------------------------------------------------------------------

#: datasets whose release a later step of the season reads: they always publish in-process
INLINE = {
    "pbp",
    "gamelog",
    "cfb_schedules",
    "cfb_rosters",
    "recruits",
    "team_talent",
    "returning_production",
    "team_portal",
}


def test_driver_queues_uploads_except_for_release_read_steps(stub_driver):
    rc, calls, out = stub_driver(4, publish=True)
    assert rc == 0
    assert [_step_of(c) for c in calls].count("upload_pool") == 1
    publishing = [c for c in calls if "--publish" in c.split()]
    queued = {_step_of(c) for c in publishing if c.endswith("Q=queued")}
    direct = {_step_of(c) for c in publishing if c.endswith("Q=")}
    # (no 247 store in the stub raw root, so recruits / team_talent do not run at all)
    assert INLINE - {"recruits", "team_talent"} <= direct and not queued & INLINE
    assert {"team_box", "usage", "summaries", "qa", "model_pbp"} <= queued
    assert "coach_careers" in direct  # after the season loop: the pool is gone
    assert "uploads a pool of 4" in out
    assert "===== uploads (pool of 4): exit 0" in out
    # the pool outlived every step and drained what they queued after the driver closed it
    assert f"POOL drained {sum(c.endswith('Q=queued') for c in publishing)}" in out
    assert out.index("steps done at") < out.index("POOL drained")


@pytest.mark.parametrize(("jobs", "upload_jobs"), [(1, 4), (4, 1)])
def test_driver_either_knob_at_1_publishes_in_each_step(stub_driver, jobs, upload_jobs):
    rc, calls, out = stub_driver(jobs, publish=True, upload_jobs=upload_jobs)
    assert rc == 0
    assert "upload_pool" not in {_step_of(c) for c in calls}
    assert not any(c.endswith("Q=queued") for c in calls)
    assert "uploads in each step" in out


def test_driver_a_failed_upload_turns_the_season_red(stub_driver):
    rc, _, out = stub_driver(4, publish=True, fail_pool="exit")
    assert rc == 1
    assert "::warning ::season 2026: upload pool exited 1" in out
    assert "::error ::A creation step for season 2026 exited with code 1" in out


def test_driver_an_upload_never_run_turns_the_season_red(stub_driver):
    rc, _, out = stub_driver(4, publish=True, fail_pool="leave")
    assert rc == 1
    assert "upload pool exited 0 with" in out
    assert "queued upload(s) never run" in out


def test_driver_a_failed_step_keeps_its_own_code_over_the_pool(stub_driver):
    rc, _, out = stub_driver(4, "team_box", publish=True, fail_pool="exit")
    assert rc == 1
    assert "::error ::A creation step for season 2026 exited with code 7" in out


def test_a_callers_background_job_does_not_hold_the_steps(tmp_path):
    """sched_run waits for its own steps only: the upload pool, also a child, outlives it."""
    t0 = time.monotonic()
    _, out = _events(
        tmp_path,
        2,
        """sleep 20 >/dev/null 2>&1 &
sched_step a "" work a 0 0
sched_step b "" work b 0.1 0""",
    )
    assert "===== step b: end rc=0" in out
    assert time.monotonic() - t0 < 15


def test_a_killed_step_counts_as_failed(tmp_path):
    _, out = _events(
        tmp_path,
        2,
        """suicide() { kill -9 $BASHPID; }
sched_step a "" suicide
sched_step b "" work b 0.3 0""",
    )
    # a step killed by a signal (OOM, kill -9) fails like a crashed builder: rc 128 + signal
    assert "===== step a: end rc=137" in out
    assert "LAST=137" in out
    assert "===== step b: end rc=0" in out


# --- one rerun of a step the host crashed --------------------------------------------------

_FLAKY = """flaky() {  # name first_rc then_rc: exits first_rc on its first run, then_rc after
  local n=0 f="${EV%/*}/runs_$1"
  [ -f "$f" ] && read -r n <"$f"
  echo $((n + 1)) >"$f"
  echo "start $1" >>"$EV"; echo "end $1" >>"$EV"
  [ "$n" = 0 ] && return "$2"
  return "$3"
}
"""


@pytest.mark.parametrize("jobs", [1, 3])
@pytest.mark.parametrize("crash", [139, 127])
def test_a_step_the_host_crashed_runs_once_more(tmp_path, jobs, crash):
    events, out = _events(
        tmp_path,
        jobs,
        _FLAKY
        + f"""sched_step a "" flaky a {crash} 0
sched_step b "a" work b 0 0""",
    )
    assert events.count("start a") == 2
    assert f"::warning ::step a exited {crash} (a host-crash code)" in out
    assert "===== step a: end rc=0" in out
    assert "LAST=0" in out
    # a dependent waits for the rerun, not the crash
    assert events.index("start b") > len(events) - 3


@pytest.mark.parametrize("jobs", [1, 3])
def test_a_step_that_crashes_twice_fails_after_one_rerun(tmp_path, jobs):
    events, out = _events(tmp_path, jobs, _FLAKY + 'sched_step a "" flaky a 139 139')
    assert events.count("start a") == 2
    assert "===== step a: end rc=139" in out
    assert "LAST=139" in out


def test_an_ordinary_failure_is_not_rerun(tmp_path):
    events, out = _events(tmp_path, 2, _FLAKY + 'sched_step a "" flaky a 3 0')
    assert events.count("start a") == 1
    assert "===== step a: end rc=3" in out
    assert "host-crash" not in out


def test_an_empty_retry_list_turns_the_rerun_off(tmp_path):
    events, out = _events(
        tmp_path, 2, 'SCHED_RETRY_RCS=""\n' + _FLAKY + 'sched_step a "" flaky a 139 0'
    )
    assert events.count("start a") == 1
    assert "===== step a: end rc=139" in out


@pytest.mark.parametrize(
    ("day", "season", "rosters"),
    [
        ("2026 12 7", 2026, True),
        ("2027 1 7", 2026, True),  # January bowls belong to the season that began in August
        ("2026 8 7", 2026, True),
        ("2026 12 7", 2010, False),  # a past season rebuilt on a Sunday
        ("2026 12 1", 2026, False),
    ],
)
def test_only_the_season_under_way_fetches_current_rosters(day, season, rosters):
    y, m, u = day.split()
    out = _bash(
        f"date() {{ case \"$*\" in *%Y) echo {y};; *%-m) echo {m};; *%u) echo {u};; esac; }}\n"
        f"eval \"$(sed -n '/^step_crosswalk() {{/,/^}}/p' {shlex.quote(PROCESSOR.as_posix())})\"\n"
        f"PY=echo BASE_ROOT=x DRY_RUN=1 i={season} END_YEAR={season}\nstep_crosswalk"
    ).stdout
    assert "--datasets teams schedule" in out
    assert ("rosters" in out.split("--roster-workers")[0]) is rosters
