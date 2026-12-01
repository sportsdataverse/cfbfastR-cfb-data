"""The season's upload pool: publish queued datasets while the build moves on.

``scripts/daily_cfb_processor.sh`` starts one pool per season and points the steps whose
releases nothing later in the season reads at its queue (``CFB_PUBLISH_QUEUE``). Their
``publish_dataset`` checks the files and writes a job there instead of uploading, so the next
build does not wait on ``gh release upload``. This process runs ``publish_dataset`` for each job
-- the same sha256 skip, int64 id check, create-if-missing, parquet-last and sidecar stamp --
at most ``--jobs`` at once and never two jobs for one tag at once (the create and the
``--clobber`` re-stamp of the tag's sidecars would race). It exits once the driver has written
``CLOSED`` into the queue and every job is done: 0 when all published, 1 when any failed.

    python -m cfb_data_build.upload_pool --queue DIR --jobs 4

Each job file becomes ``<name>.done`` or ``<name>.failed``; anything still ``*.json`` after
the pool exits never ran, and the driver counts it as a failure too.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from cfb_data_build.config import DatasetSpec
from cfb_data_build.publish import QUEUE_ENV, publish_dataset

CLOSED = "CLOSED"
POLL_S = 0.5
#: Give up when nothing has been queued or uploading for this long and the queue is still open:
#: the driver that would close it is gone (killed mid-season), so do not poll forever.
IDLE_S = float(os.environ.get("CFB_UPLOAD_POOL_IDLE_S", str(6 * 3600)))


def _publish(job: Path) -> None:
    d = json.loads(job.read_text(encoding="utf-8"))
    spec = DatasetSpec(d["dataset"], d["stem"], d["tag"])
    t0 = time.monotonic()
    print(f"[upload] {spec.tag} {spec.dataset} {d['season']}: start", flush=True)
    res = publish_dataset(spec, d["season"], base=d["base"], repos=d["repos"])
    print(
        f"[upload] {spec.tag} {spec.dataset} {d['season']}: done in "
        f"{time.monotonic() - t0:.1f}s, uploaded {res.get('uploaded')}",
        flush=True,
    )


def run_pool(queue: Path, jobs: int) -> int:
    """Publish every job that appears in ``queue`` until it is closed and drained."""
    os.environ.pop(QUEUE_ENV, None)  # publish here, never re-queue
    jobs = max(1, jobs)
    busy: dict[str, tuple[Path, Future]] = {}  # tag -> its running job
    seen: set[str] = set()
    failed: list[str] = []
    last_active = time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        while True:
            for tag, (job, fut) in list(busy.items()):
                if not fut.done():
                    continue
                del busy[tag]
                if (err := fut.exception()) is not None:
                    print(
                        f"::warning ::upload of {job.name} failed: {err!r}", flush=True
                    )
                    traceback.print_exception(err)
                    failed.append(job.name)
                    job.rename(job.with_name(job.name + ".failed"))
                else:
                    job.rename(job.with_name(job.name + ".done"))
            closed = (
                queue / CLOSED
            ).exists()  # read BEFORE listing, so no job slips past it
            pending = sorted(p for p in queue.glob("*.json") if p.name not in seen)
            for job in pending:
                if len(busy) >= jobs:
                    break
                tag = json.loads(job.read_text(encoding="utf-8"))["tag"]
                if tag in busy:
                    continue  # same tag: wait for the one in flight
                seen.add(job.name)
                busy[tag] = (job, ex.submit(_publish, job))
            idle = not busy and not [p for p in pending if p.name not in seen]
            if closed and idle:
                break
            if not idle:
                last_active = time.monotonic()
            elif time.monotonic() - last_active > IDLE_S:
                print(
                    f"::error ::upload pool: queue never closed, idle {IDLE_S:.0f}s; giving up",
                    flush=True,
                )
                return 1
            time.sleep(POLL_S)
    n = len(seen) - len(failed)
    print(f"[upload] pool: {n} dataset(s) published, {len(failed)} failed", flush=True)
    for name in failed:
        print(f"::error ::upload failed: {name}", flush=True)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cfb_data_build.upload_pool")
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    args.queue.mkdir(parents=True, exist_ok=True)
    return run_pool(args.queue, args.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
