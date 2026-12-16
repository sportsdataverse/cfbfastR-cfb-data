"""``_gh_runner`` retries a transient ``gh`` failure and still fails loudly.

cfbfastR-cfb-data run 34161449645 died on ``HTTP 502`` uploading the
``espn_cfb_team_box`` timestamp sidecar, twenty minutes after the season's
parquet had published. One un-retried blip reddened a five-season publish.
"""

from __future__ import annotations

import subprocess

import pytest

from cfb_model_build.cfb_model_publish import artifacts


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    """Keep the retry timing out of the test's wall clock."""
    monkeypatch.setattr(artifacts.time, "sleep", lambda _s: None)


def _boom(returncode=1):
    return subprocess.CalledProcessError(returncode, ["gh", "release", "upload"])


def test_transient_failure_is_retried_then_succeeds(monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if len(calls) < 3:
            raise _boom()
        return None

    monkeypatch.setattr(artifacts.subprocess, "run", fake_run)
    artifacts._gh_runner(["release", "upload", "tag", "f.json", "--clobber"])
    assert len(calls) == 3, "should have retried twice before succeeding"
    assert calls[-1][0] == "gh"


def test_persistent_failure_raises_and_never_returns_none(monkeypatch):
    """The whole point: a lost asset must NOT read as a green run.

    ``derived.py::_retry`` returns None when the attempts run out, which is
    right for one week of a season sweep and wrong here -- a swallowed publish
    failure is the green-run-that-published-nothing mode.
    """
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        raise _boom(returncode=2)

    monkeypatch.setattr(artifacts.subprocess, "run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        artifacts._gh_runner(["release", "upload", "tag", "f.json", "--clobber"])
    assert len(calls) == artifacts.GH_RETRY_ATTEMPTS


def test_success_runs_exactly_once(monkeypatch):
    calls = []
    monkeypatch.setattr(artifacts.subprocess, "run", lambda args, **kw: calls.append(args))
    artifacts._gh_runner(["release", "view", "tag"])
    assert len(calls) == 1


def test_timeout_is_not_retried(monkeypatch):
    """A 30-minute timeout retried three times stalls a publish for 90.

    GH_TIMEOUT_SECONDS is already sized for the largest artifact on a slow
    link, so a timeout is a real failure, not a blip to paper over.
    """
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        raise subprocess.TimeoutExpired(["gh"], artifacts.GH_TIMEOUT_SECONDS)

    monkeypatch.setattr(artifacts.subprocess, "run", fake_run)
    with pytest.raises(subprocess.TimeoutExpired):
        artifacts._gh_runner(["release", "upload", "tag", "big.parquet", "--clobber"])
    assert len(calls) == 1


def test_release_create_is_never_retried(monkeypatch):
    """`gh release create` is not idempotent and takes no --clobber.

    It routes through this same runner (artifacts.py, the create-if-missing
    guard). If GitHub created the release but the command still exited nonzero,
    a second attempt fails with "already exists" and the publish dies anyway --
    so retrying buys nothing and risks a confusing second failure.
    """
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        raise _boom()

    monkeypatch.setattr(artifacts.subprocess, "run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        artifacts._gh_runner(["release", "create", "tag", "--repo", "o/r", "--title", "tag"])
    assert len(calls) == 1, "a non-idempotent create must run exactly once"


def test_an_upload_without_clobber_is_not_retried(monkeypatch):
    """--clobber is what makes a repeat safe; without it, do not repeat."""
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        raise _boom()

    monkeypatch.setattr(artifacts.subprocess, "run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        artifacts._gh_runner(["release", "upload", "tag", "f.json"])
    assert len(calls) == 1


@pytest.mark.parametrize(
    "args,repeatable",
    [
        (["release", "upload", "t", "f.parquet", "--clobber"], True),
        (["release", "upload", "t", "f.parquet"], False),
        (["release", "create", "t", "--repo", "o/r"], False),
        (["api", "repos/o/r/releases/tags/t"], False),
        (["release"], False),
        ([], False),
    ],
)
def test_is_repeatable_classification(args, repeatable):
    assert artifacts._is_repeatable(args) is repeatable


def test_an_unusable_attempt_count_is_rejected_at_import(monkeypatch):
    """0 attempts made the retry range empty, so _gh_runner returned without
    ever invoking gh -- and the caller counted that as an upload. Publishing
    nothing while reporting success is the failure this change exists to stop.
    """
    import importlib

    monkeypatch.setenv("CFB_GH_RETRY_ATTEMPTS", "0")
    with pytest.raises(ValueError, match="must be >= 1"):
        importlib.reload(artifacts)
    monkeypatch.delenv("CFB_GH_RETRY_ATTEMPTS")
    importlib.reload(artifacts)  # leave the module usable for the rest of the suite


def test_a_negative_backoff_is_rejected_at_import(monkeypatch):
    """time.sleep() raises on a negative delay, masking the CalledProcessError."""
    import importlib

    monkeypatch.setenv("CFB_GH_RETRY_BACKOFF_S", "-1")
    with pytest.raises(ValueError, match="finite and >= 0"):
        importlib.reload(artifacts)
    monkeypatch.delenv("CFB_GH_RETRY_BACKOFF_S")
    importlib.reload(artifacts)


def test_a_clobber_download_is_retried(monkeypatch):
    """The card shape guard reads the release before every bundle publish; one 502 must not lose the run."""
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if len(calls) < 2:
            raise _boom()

    monkeypatch.setattr(artifacts.subprocess, "run", fake_run)
    artifacts._gh_runner(["release", "download", "tag", "-p", "MANIFEST.json", "--clobber"])
    assert len(calls) == 2
