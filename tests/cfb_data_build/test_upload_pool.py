"""Uploads in parallel: rds + csv side by side, parquet last; the season's upload pool."""

from __future__ import annotations

import io
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import polars as pl
import pytest

from cfb_data_build import publish, upload_pool
from cfb_data_build.config import REGISTRY

SPEC = REGISTRY["team_box"]
REPO = "sportsdataverse/sportsdataverse-data"


def _write(base: Path, id_dtype=pl.Int64) -> dict[str, Path]:
    buf = io.BytesIO()
    pl.DataFrame({"team_id": pl.Series([1], dtype=id_dtype)}).write_parquet(buf)
    out = {}
    for sub, ext, body in [
        ("parquet", "parquet", buf.getvalue()),
        ("rds", "rds", b"RDS"),
        ("csv", "csv", b"a\n1\n"),
    ]:
        d = base / SPEC.dataset / sub
        d.mkdir(parents=True, exist_ok=True)
        out[ext] = d / f"{SPEC.stem}_2026.{ext}"
        out[ext].write_bytes(body)
    return out


class _Timed:
    """A gh runner that records (file, start, end) and takes ``secs`` per upload."""

    def __init__(self, secs: float = 0.2, fail: str = ""):
        self.secs, self.fail, self.log, self.lock = secs, fail, [], threading.Lock()

    def __call__(self, argv: list[str]) -> None:
        name = Path(argv[3]).name
        t0 = time.monotonic()
        time.sleep(self.secs if name.endswith((".parquet", ".rds", ".csv")) else 0)
        with self.lock:
            self.log.append((name, t0, time.monotonic()))
        if self.fail and name.endswith(self.fail):
            raise subprocess.CalledProcessError(1, argv)

    def span(self, suffix: str) -> tuple[float, float]:
        return next((s, e) for n, s, e in self.log if n.endswith(suffix))


def test_rds_and_csv_upload_together_then_the_parquet(tmp_path, monkeypatch):
    monkeypatch.setenv("CFB_UPLOAD_JOBS", "4")
    _write(tmp_path)
    gh = _Timed()
    publish.publish_dataset(
        SPEC, 2026, base=tmp_path, runner=gh, digests=lambda t, r: {}
    )
    rds, csv, pq = gh.span(".rds"), gh.span(".csv"), gh.span(".parquet")
    assert rds[0] < csv[1] and csv[0] < rds[1]  # side by side
    assert pq[0] >= max(rds[1], csv[1])  # parquet only after both
    names = [n for n, _, _ in sorted(gh.log, key=lambda x: x[1])]
    assert names.index("timestamp.json") > names.index(
        f"{SPEC.stem}_2026.parquet"
    )  # stamp after


def test_one_upload_job_keeps_the_serial_order(tmp_path, monkeypatch):
    monkeypatch.delenv("CFB_UPLOAD_JOBS", raising=False)
    _write(tmp_path)
    gh = _Timed(secs=0.05)
    publish.publish_dataset(
        SPEC, 2026, base=tmp_path, runner=gh, digests=lambda t, r: {}
    )
    data = [n for n, _, _ in gh.log if n.startswith(SPEC.stem)]
    assert data == [f"{SPEC.stem}_2026.{x}" for x in ("rds", "csv", "parquet")]
    spans = [(s, e) for n, s, e in gh.log]
    assert all(
        e1 <= s2 for (_, e1), (s2, _) in zip(spans, spans[1:])
    )  # never two at once


def test_a_failed_sibling_holds_the_parquet_back_in_parallel(tmp_path, monkeypatch):
    monkeypatch.setenv("CFB_UPLOAD_JOBS", "4")
    _write(tmp_path)
    gh = _Timed(fail=".csv")
    with pytest.raises(subprocess.CalledProcessError):
        publish.publish_dataset(
            SPEC, 2026, base=tmp_path, runner=gh, digests=lambda t, r: {}
        )
    names = {n for n, _, _ in gh.log}
    assert f"{SPEC.stem}_2026.parquet" not in names
    assert "timestamp.json" not in names  # nothing stamped


def _no_gh(argv):
    raise AssertionError(f"gh must not run in queue mode: {argv}")


def test_queue_mode_checks_then_queues_without_uploading(tmp_path, monkeypatch):
    q = tmp_path / "q"
    monkeypatch.setenv("CFB_PUBLISH_QUEUE", str(q))
    monkeypatch.setattr(publish, "gh_retry", _no_gh)
    monkeypatch.setattr(publish, "_release_digests", _no_gh)
    _write(tmp_path)
    res = publish.publish_dataset(SPEC, 2026, base=tmp_path)
    jobs = list(q.glob("*.json"))
    assert len(jobs) == 1 and res["queued"] == str(jobs[0])
    job = json.loads(jobs[0].read_text())
    assert (job["tag"], job["dataset"], job["season"]) == (SPEC.tag, SPEC.dataset, 2026)
    assert Path(job["base"]).is_absolute()

    from cfb_data_build.recruiting import published_nothing

    assert not published_nothing(res)


def test_queue_mode_still_refuses_a_drifted_id_before_queueing(tmp_path, monkeypatch):
    q = tmp_path / "q"
    monkeypatch.setenv("CFB_PUBLISH_QUEUE", str(q))
    _write(tmp_path, id_dtype=pl.Float64)
    with pytest.raises(TypeError):
        publish.publish_dataset(SPEC, 2026, base=tmp_path)
    assert not list(q.glob("*.json")) if q.exists() else True


def _job(q: Path, n: int, tag: str, dataset: str) -> Path:
    q.mkdir(parents=True, exist_ok=True)
    p = q / f"{n:020d}-1-{tag}-{dataset}-2026.json"
    tmp = q / f".{p.name}.tmp"  # the pool may be polling: never expose a half-written job
    tmp.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "stem": dataset,
                "tag": tag,
                "season": 2026,
                "base": "x",
                "repos": [REPO],
            }
        )
    )
    os.replace(tmp, p)
    return p


class _FakePublish:
    def __init__(self, secs=0.2, fail=""):
        self.secs, self.fail, self.log, self.lock = secs, fail, [], threading.Lock()

    def __call__(self, spec, season, *, base, repos):
        t0 = time.monotonic()
        time.sleep(self.secs)
        with self.lock:
            self.log.append((spec.tag, spec.dataset, t0, time.monotonic()))
        if spec.dataset == self.fail:
            raise subprocess.CalledProcessError(1, ["gh"])
        return {"uploaded": {REPO: 3}}


def test_pool_runs_jobs_together_but_one_tag_at_a_time(tmp_path, monkeypatch):
    fake = _FakePublish()
    monkeypatch.setattr(upload_pool, "publish_dataset", fake)
    q = tmp_path / "q"
    _job(q, 1, "t1", "a")
    _job(q, 2, "t1", "b")
    _job(q, 3, "t2", "c")
    (q / upload_pool.CLOSED).touch()
    assert upload_pool.run_pool(q, jobs=3) == 0
    by = {d: (s, e) for _, d, s, e in fake.log}
    assert by["a"][1] <= by["b"][0]  # one tag: serialized
    assert by["c"][0] < by["a"][1]  # another tag: alongside
    assert sorted(p.name for p in q.glob("*.done")) == sorted(
        f"{n:020d}-1-{t}-{d}-2026.json.done"
        for n, t, d in [(1, "t1", "a"), (2, "t1", "b"), (3, "t2", "c")]
    )


def test_pool_failure_is_reported_and_the_rest_still_publish(tmp_path, monkeypatch):
    fake = _FakePublish(secs=0, fail="b")
    monkeypatch.setattr(upload_pool, "publish_dataset", fake)
    q = tmp_path / "q"
    for n, d in enumerate("abc"):
        _job(q, n, f"t{d}", d)
    (q / upload_pool.CLOSED).touch()
    assert upload_pool.run_pool(q, jobs=2) == 1
    assert len(list(q.glob("*.failed"))) == 1 and len(list(q.glob("*.done"))) == 2


def test_pool_keeps_taking_jobs_until_closed(tmp_path, monkeypatch):
    fake = _FakePublish(secs=0)
    monkeypatch.setattr(upload_pool, "publish_dataset", fake)
    monkeypatch.setattr(upload_pool, "POLL_S", 0.05)
    q = tmp_path / "q"
    q.mkdir()
    rc: list[int] = []
    t = threading.Thread(target=lambda: rc.append(upload_pool.run_pool(q, jobs=2)))
    t.start()
    time.sleep(0.3)
    _job(q, 1, "t1", "late")
    time.sleep(0.3)
    assert t.is_alive()  # not closed yet
    (q / upload_pool.CLOSED).touch()
    t.join(timeout=10)
    assert rc == [0] and [d for _, d, _, _ in fake.log] == ["late"]


def test_a_secondary_rate_limit_is_retried_after_a_pause(monkeypatch):
    class P:
        def __init__(self, rc, err=""):
            self.returncode, self.stdout, self.stderr = rc, "", err

    results = iter([(1, "HTTP 403: You have exceeded a secondary rate limit"), (0,)])
    monkeypatch.setattr(publish.subprocess, "run", lambda argv, **kw: P(*next(results)))
    sleeps: list[float] = []
    monkeypatch.setattr(publish.time, "sleep", sleeps.append)
    monkeypatch.setattr(publish, "GH_RATE_LIMIT_WAIT_S", 60.0)
    publish.gh_retry(["release", "upload", "t", "f", "--clobber"])
    assert sleeps == [60.0]  # retried, after the rate-limit pause rather than the 5 s backoff


def test_pool_gives_up_when_the_queue_is_never_closed(tmp_path, monkeypatch):
    """A driver killed mid-season never writes CLOSED: the pool must not poll forever."""
    monkeypatch.setattr(upload_pool, "POLL_S", 0.01)
    monkeypatch.setattr(upload_pool, "IDLE_S", 0.2)
    q = tmp_path / "q"
    q.mkdir()
    assert upload_pool.run_pool(q, jobs=2) == 1
