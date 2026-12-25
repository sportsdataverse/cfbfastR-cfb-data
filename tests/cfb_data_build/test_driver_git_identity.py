"""The season drivers name their commits: yours if you have a name, else "Github Action".

Each test runs a real driver in a throwaway clone of an empty remote. Every build step is stubbed
to fail at once, so nothing is built or published; the driver still commits its season log, and
the assertions are on that commit and on the clone's own git config.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.cfb_data_build.test_daily_processor_scheduler import BASH, SCRIPTS

pytestmark = pytest.mark.skipif(
    BASH is None, reason="needs bash on PATH (Git Bash on Windows)"
)

BOT = ("Github Action", "action@github.com")
HUMAN = ("Jo Tester", "jo@example.com")


def _git(cwd: Path, env: dict, *args: str) -> str:
    out = subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=False
    )
    return out.stdout.strip()


@pytest.fixture(params=["daily_cfb_processor.sh", "daily_cfb_R_processor.sh"])
def drive(request, tmp_path):
    """``drive(global_id=, local_id=)`` runs one driver; returns (log commit's author, local config)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "CFB_"))}
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # the pin check passes, every build step fails
    stub = '#!/usr/bin/env bash\n[[ "$*" == *pin_guard* ]]\n'
    for name in ("Rscript", "fake_python"):
        (bin_dir / name).write_text(stub, newline="\n")
        (bin_dir / name).chmod(0o755)
    env |= {
        "PATH": f"{bin_dir}{os.pathsep}{env['PATH']}",
        "TMPDIR": tmp_path.as_posix(),
        "GIT_CONFIG_GLOBAL": (tmp_path / "gitconfig").as_posix(),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_PULL_LOCK": (tmp_path / "pull.lock").as_posix(),
        "SDV_ROTATE_LOGS": (tmp_path / "absent").as_posix(),
        "CFB_DATA_PY": (bin_dir / "fake_python").as_posix(),
        # the gate step fails first, so the season stops before its ~45 dataset steps
        "CFB_GATE": "1",
        "CFB_FINAL_CACHE": tmp_path.as_posix(),
    }

    def run(global_id=None, local_id=None):
        (tmp_path / "gitconfig").write_text("[init]\n\tdefaultBranch = main\n")
        _git(tmp_path, env, "init", "-q", "--bare", "remote.git")
        _git(tmp_path, env, "clone", "-q", "remote.git", "clone")
        clone = tmp_path / "clone"
        shutil.copytree(SCRIPTS, clone / "scripts")
        (clone / "python").mkdir()
        for scope, identity in (("--global", global_id), ("--local", local_id)):
            for key, value in zip(("user.name", "user.email"), identity or ()):
                _git(clone, env, "config", scope, key, value)
        out = subprocess.run(
            [BASH, f"scripts/{request.param}", "-s", "2026"],
            cwd=clone, env=env, capture_output=True, text=True, check=False,
        )  # fmt: skip
        assert out.returncode == 1  # the stubs failed, and the driver says so
        subject, *author = _git(
            tmp_path / "remote.git", env, "log", "-1", "main", "--format=%s%n%an%n%ae"
        ).splitlines()
        assert subject == "CFB Data log update (Start: 2026 End: 2026)", out.stdout
        local = tuple(
            _git(clone, env, "config", "--local", key)
            for key in ("user.name", "user.email")
        )
        return tuple(author), local

    return run


def test_your_own_name_is_kept(drive):
    """Run by hand on a machine with a global name: that name commits, and .git/config stays clean."""
    assert drive(global_id=HUMAN) == (HUMAN, ("", ""))


def test_a_checkout_without_a_name_commits_as_github_action(drive):
    """A fresh Actions runner has no name anywhere; without one git refuses to commit."""
    assert drive() == (BOT, BOT)


def test_a_stored_github_action_name_still_wins(drive):
    """The droplet's checkout has the name stored from earlier runs: its commits don't change."""
    assert drive(global_id=HUMAN, local_id=BOT) == (BOT, BOT)
