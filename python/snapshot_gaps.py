"""Say which UTC days are missing from the snapshot files a run just built.

Last step of ``espn_daily_snapshots.yml``. The injuries, depth-chart, coaches, futures and
odds files gain one ``as_of_date`` per run, and their endpoints have no archive, so a day
on which no run started is lost for good. GitHub starts scheduled runs hours late and can
skip one; nothing fails when that happens. This reads the files the run wrote and puts any
missing day in the job summary, so a lost day is visible on the next day's run.

The transaction ledgers are left out: their feeds list past events, so the next run still
collects them, and their ``as_of_date`` is when a row was last seen, not a daily series.
So are the :data:`NOT_DAILY` directories.
A league that was not written today (failed, or listed nothing) has no file here; its gap
shows on the next run that writes it. Days between one season's last snapshot and the next
season's first are not reported: each file is checked from its own first day.

Example:
    After a local build::

        uv run --no-sync python python/snapshot_gaps.py out
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import polars as pl
from daily_snapshots import SURFACES, WEEKLY_WEEKDAY

#: Directories under ``out`` that are no daily series: a surface built but not published yet
#: (its prior days are nowhere to read), and finished seasons read once.
NOT_DAILY = {"preview", "finished_seasons"}

LEDGER_TAGS = {
    s.tag.format(league=lg)
    for s in SURFACES.values()
    if s.ledger_key
    for lg in s.leagues
}
WEEKLY_TAGS = {
    s.tag.format(league=lg) for s in SURFACES.values() for lg in s.weekly_leagues
}


def missing_days(
    held: list[date], *, weekly: bool = False
) -> tuple[list[date], list[date]]:
    """``(new, earlier)`` days absent between the first and last day held.

    ``new`` are the ones since the previous snapshot. A weekly file owes only its weekday.
    """
    held = sorted(set(held))
    if len(held) < 2:
        return [], []
    span = (held[0] + timedelta(days=n) for n in range((held[-1] - held[0]).days))
    gaps = [
        d
        for d in span
        if d not in held and (not weekly or d.weekday() == WEEKLY_WEEKDAY)
    ]
    return [d for d in gaps if d > held[-2]], [d for d in gaps if d < held[-2]]


def as_text(days: list[date]) -> str:
    """``2026-12-07, 2026-12-09 to 2026-12-11``."""
    runs: list[list[date]] = []
    for day in days:
        if runs and day - runs[-1][-1] == timedelta(days=1):
            runs[-1].append(day)
        else:
            runs.append([day])
    return ", ".join(str(r[0]) if len(r) == 1 else f"{r[0]} to {r[-1]}" for r in runs)


def report(out: Path) -> tuple[str, list[str]]:
    """The summary's markdown and one plain line per problem to warn about."""
    new: dict[str, list[str]] = defaultdict(list)
    earlier: dict[str, list[str]] = defaultdict(list)
    single: list[str] = []
    unreadable: list[str] = []
    files = 0
    for path in sorted(out.rglob("*.parquet")):
        tag = path.parent.name
        if tag in LEDGER_TAGS or NOT_DAILY & set(path.relative_to(out).parts):
            continue
        files += 1
        name = f"{tag}/{path.name}"
        try:
            days = pl.read_parquet(path, columns=["as_of_date"])["as_of_date"]
            held = days.drop_nulls().unique().to_list()
        except Exception as exc:  # noqa: BLE001 - one bad file must not hide the others' gaps
            unreadable.append(f"{name}: {str(exc)[:120]}")
            continue
        if len(held) == 1:
            single.append(name)
        recent, old = missing_days(held, weekly=tag in WEEKLY_TAGS)
        if recent:
            new[as_text(recent)].append(name)
        if old:
            earlier[as_text(old)].append(name)

    lines = ["## Missing days", ""]
    gaps = [f"{days} (UTC) missing from {len(names)} of {files} files" for days, names in new.items()]
    if not files:
        lines.append("This run built no daily snapshot file, so there is nothing to check.")
    elif not gaps:
        lines.append(f"No new gap in the {files} files built by this run.")
    for gap, names in zip(gaps, new.values()):
        lines += [f"**{gap}.** Nothing was saved: no run finished, the league or its upload failed,"]
        lines += ["or the source listed nothing.", ""]
        lines += [f"- `{name}`" for name in names] + [""]
    if unreadable:
        lines += ["", "**Could not be read:**", ""] + [f"- {name}" for name in unreadable]
    if single:
        lines += ["", "**Files holding one day only.** Normal for a new tag or season; otherwise the earlier"]
        lines += ["days were lost, and the previous run's artifact has them.", ""]
        lines += [f"- `{name}`" for name in single]
    if earlier:
        lines += ["", "<details><summary>Days already missing before the last snapshot</summary>", ""]
        lines += [f"- {days}: {', '.join(f'`{n}`' for n in names)}" for days, names in earlier.items()]
        lines += ["", "</details>"]
    warn = gaps + [f"could not read {name}" for name in unreadable]
    if single:
        warn.append(f"{len(single)} files hold one day only: a new tag or season, or lost history")
    return "\n".join(lines) + "\n", warn


def main(argv: list[str]) -> int:
    text, gaps = report(Path(argv[0] if argv else "out"))
    print(text)
    for gap in gaps:
        print(f"::warning title=Missing snapshot day::{gap}")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
