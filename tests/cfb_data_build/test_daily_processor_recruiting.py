"""The nightly driver's recruiting block: which datasets run for which season.

Runs the block itself out of ``scripts/daily_cfb_processor.sh`` under bash with
``run_py`` stubbed to echo, so the assertion is on what the driver would build,
not on a re-implementation of its rules.

Portability: on Windows a bare ``"bash"`` resolves to the WSL launcher (a ``System32``,
``Sysnative`` or ``WindowsApps`` ``bash.exe``, a different filesystem) before Git Bash, so :func:`_bash` skips
those and falls back to Git Bash's install path. The raw root goes in through the environment
as a forward-slash path, since splicing a Windows path into the script text lets bash eat its
backslashes.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from cfb_data_build.recruiting import TEAM_PORTAL_FIRST_SEASON

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "daily_cfb_processor.sh"


def _bash() -> str | None:
    """A real bash: on Windows, the first ``bash.exe`` on PATH that is not a WSL launcher, else Git Bash."""
    if os.name != "nt":
        return shutil.which("bash")
    for d in filter(None, os.environ.get("PATH", "").split(os.pathsep)):
        exe = Path(d) / "bash.exe"
        if exe.is_file() and not {"system32", "sysnative", "windowsapps"} & {x.lower() for x in exe.parts}:
            return str(exe)
    git = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe"
    return str(git) if git.is_file() else None


BASH = _bash()


def _run_block(season: int, raw_root: Path) -> list[str]:
    if BASH is None:
        pytest.skip("needs bash on PATH (Git Bash on Windows)")
    sh = SCRIPT.read_text(encoding="utf-8")
    lists = "\n".join(re.findall(r'^PY_RECRUITING(?:_NO_STORE)?="[^"]*"$', sh, re.M))
    block = re.search(
        r"^    # team_portal starts at .*?^      for ds in \$REC_NO_STORE.*?^    fi$",
        sh,
        re.M | re.S,
    ).group(0)
    prog = f"""set -uo pipefail
{lists}
i={season}
run_py() {{ echo "RUN $1"; }}
{block}
"""
    env = {**os.environ, "CFB_RAW_ROOT": raw_root.as_posix()}
    out = subprocess.run(
        [BASH, "-c", prog],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    return [ln.split()[1] for ln in out.stdout.splitlines() if ln.startswith("RUN ")]


@pytest.fixture()
def with_store(tmp_path):
    (tmp_path / "cfb" / "recruits" / "json").mkdir(parents=True)
    return tmp_path


def test_team_portal_runs_nightly_after_returning_production(with_store):
    ran = _run_block(2026, with_store)
    assert ran == ["recruits", "team_talent", "returning_production", "team_portal"]


def test_team_portal_is_left_out_below_its_floor(with_store):
    """The builder raises below 2015; running it would turn a backfill season red."""
    assert "team_portal" not in _run_block(TEAM_PORTAL_FIRST_SEASON - 1, with_store)
    assert "team_portal" in _run_block(TEAM_PORTAL_FIRST_SEASON, with_store)


def test_store_free_datasets_still_run_without_the_247_store(tmp_path):
    assert _run_block(2026, tmp_path) == ["returning_production", "team_portal"]
    assert _run_block(2014, tmp_path) == ["returning_production"]


def test_unchanged_skip_counts_as_published():
    from cfb_data_build.recruiting import published_nothing

    repo = "sportsdataverse/sportsdataverse-data"
    # 2026-10-18: sha256 matched the release, so nothing uploaded and all skipped.
    assert not published_nothing({"uploaded": {repo: 0}, "skipped": {repo: ["a.parquet"]}})
    assert not published_nothing({"uploaded": {repo: 3}, "skipped": {repo: []}})
    # The original failure: an empty file list, so nothing uploaded AND nothing skipped.
    assert published_nothing({"uploaded": {repo: 0}, "skipped": {repo: []}})
    assert published_nothing(None)
