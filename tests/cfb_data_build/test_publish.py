"""publish_dataset uploads only what changed (the droplet's shared 5,000/h API quota)."""

import hashlib
import io
import os
import subprocess
from pathlib import Path

import polars as pl
import pytest

from cfb_data_build import publish
from cfb_data_build.config import REGISTRY

SPEC = REGISTRY["team_box"]
REPO = "sportsdataverse/sportsdataverse-data"

# a real parquet: publish_dataset reads its schema (the Int64 id guard)
_buf = io.BytesIO()
pl.DataFrame({"team_id": [1]}).write_parquet(_buf)
PQ = _buf.getvalue()


def _write(base: Path, season: int = 2026) -> dict[str, Path]:
    out = {}
    for sub, ext, body in [
        ("parquet", "parquet", PQ),
        ("rds", "rds", b"RDS-with-a-write-time"),
        ("csv", "csv", b"a,b\n1,2\n"),
    ]:
        d = base / SPEC.dataset / sub
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{SPEC.stem}_{season}.{ext}"
        f.write_bytes(body)
        out[ext] = f
    return out


def _digest(f: Path) -> str:
    return "sha256:" + hashlib.sha256(f.read_bytes()).hexdigest()


def _uploads(calls):
    return [Path(c[3]).name for c in calls if c[:2] == ["release", "upload"]]


def test_unchanged_parquet_skips_the_stem_and_the_stamp(tmp_path):
    files = _write(tmp_path)
    remote = {f.name: _digest(f) for f in files.values()}
    remote[files["rds"].name] = "sha256:stale-write-time"  # rds re-stamped
    calls: list[list[str]] = []

    res = publish.publish_dataset(
        SPEC, 2026, base=tmp_path, runner=calls.append, digests=lambda t, r: remote
    )

    assert calls == []  # no upload, no sidecar re-stamp
    assert res["uploaded"] == {REPO: 0}
    assert sorted(res["skipped"][REPO]) == sorted(f.name for f in files.values())


def test_changed_parquet_uploads_every_format_parquet_last_then_stamps(tmp_path):
    files = _write(tmp_path)
    remote = {f.name: _digest(f) for f in files.values()}
    remote[files["parquet"].name] = "sha256:old"
    remote[files["rds"].name] = "sha256:old"
    calls: list[list[str]] = []

    publish.publish_dataset(
        SPEC, 2026, base=tmp_path, runner=calls.append, digests=lambda t, r: remote
    )

    up = _uploads(calls)
    # csv matched its digest so it stays; rds + parquet go, parquet LAST before the sidecars
    assert up[:2] == [files["rds"].name, files["parquet"].name]
    assert "timestamp.json" in up[2:]


def test_missing_sibling_forces_the_stem_even_when_parquet_matches(tmp_path):
    files = _write(tmp_path)
    remote = {files["parquet"].name: _digest(files["parquet"])}
    calls: list[list[str]] = []

    publish.publish_dataset(
        SPEC, 2026, base=tmp_path, runner=calls.append, digests=lambda t, r: remote
    )

    up = _uploads(calls)
    assert set(up[:3]) == {f.name for f in files.values()}
    assert up[2] == files["parquet"].name


def test_no_release_creates_it_then_uploads_everything(tmp_path):
    _write(tmp_path)
    calls: list[list[str]] = []

    publish.publish_dataset(
        SPEC,
        2026,
        base=tmp_path,
        runner=calls.append,
        exists_check=lambda t, r: False,
        digests=lambda t, r: None,
    )

    assert calls[0][:3] == ["release", "create", SPEC.tag]
    assert len(_uploads(calls)) >= 3


def test_failed_sibling_holds_the_parquet_back(tmp_path):
    import subprocess

    import pytest

    files = _write(tmp_path)
    calls: list[list[str]] = []

    def runner(argv):
        calls.append(argv)
        if argv[3].endswith(".rds"):
            raise subprocess.CalledProcessError(1, argv)

    with pytest.raises(subprocess.CalledProcessError):
        publish.publish_dataset(SPEC, 2026, base=tmp_path, runner=runner, digests=lambda t, r: {})
    assert files["parquet"].name not in _uploads(calls)


def test_release_digests_404_is_none_other_errors_raise(monkeypatch):
    import subprocess

    import pytest

    class R:
        def __init__(self, rc, out="", err=""):
            self.returncode, self.stdout, self.stderr = rc, out, err

    monkeypatch.setattr(publish, "GH_RETRY_BACKOFF_S", 0)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(1, err="HTTP 404: Not Found"))
    assert publish._release_digests("t", REPO) is None

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(0, out="a.parquet\tsha256:ab\n"))
    assert publish._release_digests("t", REPO) == {"a.parquet": "sha256:ab"}

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(1, err="HTTP 403: rate limit"))
    with pytest.raises(RuntimeError):
        publish._release_digests("t", REPO)


# --- transport: gh_retry (no 4xx retries) + missing-asset re-list --------------


def test_default_transport_is_gh_retry_with_the_existing_knobs():
    import inspect

    from cfb_model_build.cfb_model_publish import artifacts

    src = inspect.getsource(publish.publish_dataset)
    assert "runner or gh_retry" in src
    # the CFB_GH_* env knobs still drive it
    assert publish.GH_RETRY_ATTEMPTS == artifacts.GH_RETRY_ATTEMPTS
    assert publish.GH_RETRY_BACKOFF_S == artifacts.GH_RETRY_BACKOFF_S


def test_gh_retry_transient_then_success_and_4xx_not_retried(monkeypatch):
    import subprocess

    import pytest

    class P:
        def __init__(self, rc, err=""):
            self.returncode, self.stdout, self.stderr = rc, "", err

    def seq(results):
        it, seen = iter(results), []

        def _run(argv, **kw):
            seen.append(argv)
            return P(*next(it))

        monkeypatch.setattr(publish.subprocess, "run", _run)
        return seen

    monkeypatch.setattr(publish, "GH_RETRY_BACKOFF_S", 0)
    seen = seq([(1, "HTTP 502: Bad Gateway"), (0,)])
    publish.gh_retry(["release", "upload", "t", "f", "--clobber"])
    assert len(seen) == 2

    seen = seq([(1, "HTTP 404: Not Found")] * 3)
    with pytest.raises(subprocess.CalledProcessError):
        publish.gh_retry(["release", "upload", "t", "f", "--clobber"])
    assert len(seen) == 1


def test_failed_upload_names_the_asset_clobber_deleted(tmp_path, caplog):
    import subprocess

    import pytest

    files = _write(tmp_path)
    listings = iter([{files["csv"].name: "sha256:x"}, {files["csv"].name: "sha256:x"}])

    def runner(argv):
        if argv[:2] == ["release", "upload"] and argv[3].endswith(".rds"):
            raise subprocess.CalledProcessError(1, argv, "", "HTTP 502")

    with pytest.raises(subprocess.CalledProcessError):
        publish.publish_dataset(
            SPEC, 2026, base=tmp_path, runner=runner, digests=lambda t, r: next(listings)
        )
    assert f"ASSET MISSING: {SPEC.tag}:{files['rds'].name}" in caplog.text


def test_the_switch_drops_the_uploaded_rds_and_csv_and_keeps_the_parquet(tmp_path, monkeypatch):
    kept = _write(tmp_path, 2025)
    publish.publish_dataset(SPEC, 2025, base=tmp_path, runner=lambda c: None, digests=lambda t, r: {})
    assert all(f.exists() for f in kept.values())  # off unless asked for

    monkeypatch.setenv(publish.DROP_UPLOADED_ENV, "1")
    files = _write(tmp_path)
    calls: list[list[str]] = []
    publish.publish_dataset(SPEC, 2026, base=tmp_path, runner=calls.append, digests=lambda t, r: {})

    assert {f.name for f in files.values()} <= set(_uploads(calls))
    assert files["parquet"].exists()
    assert not files["rds"].exists() and not files["csv"].exists()
    assert all(f.exists() for f in kept.values())  # another season's files are not its own


def test_a_failed_upload_or_a_newer_build_keeps_its_files(tmp_path, monkeypatch):
    monkeypatch.setenv(publish.DROP_UPLOADED_ENV, "1")
    files = _write(tmp_path)

    def fail(cmd):
        if cmd[:2] == ["release", "upload"] and cmd[3].endswith(".csv"):
            raise subprocess.CalledProcessError(1, cmd)

    with pytest.raises(subprocess.CalledProcessError):
        publish.publish_dataset(SPEC, 2026, base=tmp_path, runner=fail, digests=lambda t, r: {})
    assert all(f.exists() for f in files.values())

    def rebuild(cmd):  # a later step rewrites the csv while the parquet is on its way
        if cmd[:2] == ["release", "upload"] and cmd[3].endswith(".parquet"):
            files["csv"].write_bytes(b"newer")
            os.utime(files["csv"], ns=(1, 1))

    publish.publish_dataset(SPEC, 2026, base=tmp_path, runner=rebuild, digests=lambda t, r: {})
    assert files["csv"].read_bytes() == b"newer" and not files["rds"].exists()


def test_gh_retry_waits_out_a_limit_that_reads_as_release_not_found(monkeypatch):
    """At the request limit gh says "release not found" of a release that exists."""
    import subprocess

    import pytest

    upload = ["release", "upload", "t", "f.parquet", "--repo", "o/r", "--clobber"]
    answers, waits = [], []

    def run(cmd, **kwargs):
        code, err = answers.pop(0)
        return subprocess.CompletedProcess(cmd, code, "", err)

    monkeypatch.setattr(publish.subprocess, "run", run)
    monkeypatch.setattr(publish.time, "sleep", waits.append)
    limit = "gh: API rate limit exceeded for user ID 1. (HTTP 403)"
    for why in ((1, limit), (1, "gh: HTTP 502"), (0, "")):
        answers[:] = [(1, "release not found"), why, (0, "")]
        publish.gh_retry(upload)
        assert answers == []
    assert waits[0] >= publish.GH_RATE_LIMIT_WAIT_S and len(waits) == 3
    answers[:] = [(1, "release not found"), (1, "gh: Not Found (HTTP 404)")]
    with pytest.raises(subprocess.CalledProcessError) as e:
        publish.gh_retry(upload)
    assert e.value.stderr == "release not found" and answers == []


def test_a_gzipped_csv_left_over_beside_the_plain_one_is_not_shipped(tmp_path):
    """December 28, 2026: the rebuild uploaded 36 old .csv.gz files the releases no longer had."""
    files = _write(tmp_path)
    old = files["csv"].with_name(files["csv"].name + ".gz")
    old.write_bytes(b"an older build")
    assert publish._dataset_files(SPEC, 2026, tmp_path) == [files["parquet"], files["rds"], files["csv"]]
    files["csv"].unlink()  # gzip_csv() leaves only the .gz of a dataset that ships gzipped
    assert publish._dataset_files(SPEC, 2026, tmp_path) == [files["parquet"], files["rds"], old]
