"""Builder: ESPN league-wide injury report, daily append snapshot (8 leagues).

ESPN's ``/injuries`` endpoint is **league-level, takes no arguments, and reports
CURRENT STATE ONLY** -- there is no history behind it. The whole value of this
dataset is therefore the ``as_of_date`` time series, so every run **appends**
today's snapshot to the prior release asset rather than replacing it.

Why this cross-league stage lives in the CFB producer: ``espn_cfb_injuries`` is
the only injuries tag in the ecosystem, and its per-game producer
(``espn_cfb_14_injuries_creation.py``) is *structurally incapable* of emitting
rows -- ESPN's game summary always ships ``injuries: []`` (verified across the
12 most-recent raw finals; ClaudeCowork ledger L53). Rather than spread eight
near-identical stages across eight ``-data`` repos, injuries keep one owner here
and the league endpoint feeds all eight tags. See CLAUDE.md.

One call per league per day -- ~8 requests total, not a per-team fan-out.

The flatten (and the athlete-id recovery ESPN forces on it) lives ONCE, in
``sportsdataverse.espn_snapshots.parse_injuries_snapshot``; this stage owns only
what is producer-specific: the season that names the asset, the Int64 id
convention, the append, the empty-league skip and the publish.

Output: one row per ``(as_of_date, league, team, athlete, injury)``, published as
``espn_{league}_injuries`` / ``injuries_{season}.parquet`` (the ``{season}``
asset template every other release uses, so a YAML loader row works later).

A league that returns zero athlete rows is **skipped and logged** -- a zero-row
asset is never written and never published (84 schema-only ``ncaa_baseball``
assets reached a release that way; ledger L54). Offseason leagues (mbb/wbb in
September) hit this every day, by design.

Example:
    Build every league into ``out/injuries`` without publishing::

        uv run python python/espn_injuries_daily_snapshot.py

    One league, then publish::

        uv run python python/espn_injuries_daily_snapshot.py -l nfl --publish
"""

from __future__ import annotations

import argparse
import importlib
import io
import logging
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import polars as pl
import requests
from sportsdataverse.espn_snapshots import (
    INJURY_SNAPSHOT_SCHEMA,
    parse_injuries_snapshot,
)

logger = logging.getLogger(__name__)

#: Wall-clock bound on `gh release create`. Deliberately far shorter than the
#: 1800s the artifacts publisher allows: that budget is sized for UPLOADING
#: large assets over a slow link, while this call creates an empty release and
#: sends no payload. Unbounded, a stalled auth or network hangs the whole stage
#: -- `_publish` could not move on to later leagues, which is the property this
#: module is built to keep.
RELEASE_CREATE_TIMEOUT_SECONDS = int(os.getenv("CFB_GH_CREATE_TIMEOUT_SECONDS", "120"))

REPO = "sportsdataverse/sportsdataverse-data"
LEAGUES: tuple[str, ...] = ("nfl", "nba", "wnba", "cfb", "mbb", "wbb", "nhl", "mlb")

#: Every id ESPN ships on this endpoint. The library parser emits them as Utf8
#: (ESPN's own wire form); this producer publishes Int64 because every other
#: published ESPN asset does -- ``espn_cfb_rosters/cfb_rosters_2025.parquet``
#: carries ``team_id``/``athlete_id``/``position_id`` as Int64, and an injuries
#: asset keyed Utf8 would not join to it. The cast happens exactly once, here at
#: the producer boundary, and never inside a second parser.
ID_COLUMNS = ("team_id", "athlete_id", "injury_id", "type_id", "source_id")

#: The published frame contract: the library's
#: :data:`~sportsdataverse.espn_snapshots.INJURY_SNAPSHOT_SCHEMA` with the ids
#: re-pinned to Int64 and ``season`` added (it names the release asset).
#: Deriving it from the library's schema is what keeps the two in step -- a
#: column added upstream arrives here instead of silently going missing.
SCHEMA: dict[str, pl.DataType] = {
    "as_of_date": pl.Date,
    "league": pl.Utf8,
    "season": pl.Int64,
    **{
        name: (pl.Int64 if name in ID_COLUMNS else dtype)
        for name, dtype in INJURY_SNAPSHOT_SCHEMA.items()
        if name not in ("as_of_date", "league")
    },
}

SORT_KEYS = ["as_of_date", "league", "team_id", "athlete_id", "injury_id"]


def fetch_league(league: str) -> dict[str, Any]:
    """Raw ``espn_{league}_injuries()`` payload (the parsed frame stringifies
    the nested ``injuries`` list, which is exactly what we need to explode)."""
    mod = importlib.import_module(f"sportsdataverse.{league}")
    fn = getattr(mod, f"espn_{league}_injuries")
    return fn(return_parsed=False)


def _int(value: Any) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def athlete_id_coverage(frame: pl.DataFrame) -> float:
    """Share of rows carrying an athlete_id. 1.0 on every league on 2026-09-02.

    ESPN omits ``athlete.id`` on this endpoint (0 of 1,291 records across all 8
    leagues carried one on 2026-09-02), so the id is RECOVERED from the
    player-card link by the library parser. That makes it fragile in a specific
    way: if ESPN reshapes those links, every id silently becomes null, the rows
    stay joinable-looking, and nothing fails -- the snapshot just quietly stops
    being usable as a player time series. Measure it so a drop is visible.
    """
    if not frame.height or "athlete_id" not in frame.columns:
        return 1.0
    return 1.0 - frame["athlete_id"].null_count() / frame.height


def _cast_ids(frame: pl.DataFrame) -> pl.DataFrame:
    """Re-pin the parser's Utf8 ids to this repo's published Int64.

    polars parses ``Utf8 -> Int64`` as an integer, so the float route that turns
    ``123`` into ``"123.0"`` is never taken. A value that is not an integer
    becomes null under ``strict=False`` -- and that silent loss is exactly what a
    join key must not do, so it is asserted against rather than trusted.
    """
    cast = frame.with_columns(pl.col(list(ID_COLUMNS)).cast(pl.Int64, strict=False))
    for column in ID_COLUMNS:
        lost = cast[column].null_count() - frame[column].null_count()
        if lost:
            raise ValueError(f"{column}: {lost} id(s) did not survive the Int64 cast")
    return cast


def explode(payload: dict[str, Any], league: str, as_of: Any) -> pl.DataFrame:
    """Flatten the nested payload to one row per (team, athlete, injury).

    The flatten itself -- including recovering ``athlete_id`` from the player-card
    link, which ESPN omits from every record on this endpoint -- belongs to
    :func:`sportsdataverse.espn_snapshots.parse_injuries_snapshot`; this producer
    only adds what is its own: the ``season`` that names the release asset, and
    the Int64 id convention its other published assets join on.
    """
    season = _int((payload.get("season") or {}).get("year"))
    parsed = parse_injuries_snapshot(payload, league=league, as_of_date=as_of)
    return (
        _cast_ids(parsed)
        .with_columns(pl.lit(season, dtype=pl.Int64).alias("season"))
        .select(list(SCHEMA))
    )


def read_prior(tag: str, asset: str, *, repo: str = REPO) -> Optional[pl.DataFrame]:
    """Prior release asset, or ``None`` when the tag/asset does not exist yet.

    A 404 is "nothing published yet"; any other failure is unknown and raises,
    so a rate limit can never be mistaken for an empty history and silently
    truncate the time series. A timeout or a 5xx is tried three times: without the
    prior asset the league is not written, and most surfaces cannot get the day back.
    """
    url = f"https://github.com/{repo}/releases/download/{tag}/{asset}"
    for wait in (5, 15, None):
        try:
            # seconds to connect, then without a byte: a dead read must not eat the step
            resp = requests.get(url, timeout=(10, 45))
            if resp.status_code < 500 or wait is None:
                break
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if wait is None:
                raise
        time.sleep(wait)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return pl.read_parquet(io.BytesIO(resp.content))


def append_snapshot(
    prior: Optional[pl.DataFrame],
    today: pl.DataFrame,
    sort_keys: Optional[list[str]] = None,
) -> pl.DataFrame:
    """Append today's rows, replacing any existing rows for the same date.

    Idempotent: re-running on the same day replaces that day's rows instead of
    duplicating them. ``sort_keys`` defaults to this dataset's grain; the depth
    charts stage passes its own, so the append lives in one place for both.

    The merged frame is normalized back to TODAY's contract. In an append
    dataset the prior asset is by construction older than the current schema, so
    drift is the normal case, not a hypothesis: ``diagonal_relaxed`` would
    otherwise carry a retired column into every future write (all-null from here
    on) and could widen a join key's dtype to the prior asset's. Columns that
    are genuinely gone are logged as they are dropped -- never silently.
    """
    sort_keys = sort_keys or SORT_KEYS
    if prior is None or prior.is_empty():
        return today.sort(sort_keys, maintain_order=True)
    as_of = today["as_of_date"][0]
    keep = prior.filter(pl.col("as_of_date") != as_of)
    merged = pl.concat([keep, today], how="diagonal_relaxed")
    # sort AFTER the cast, never before: `diagonal_relaxed` promotes a prior Utf8
    # id column to Utf8, and sorting there is lexical -- "10" lands before "2" and
    # the cast to Int64 preserves that wrong order.
    return conform_to(merged, today).sort(sort_keys, maintain_order=True)


def carry_over(prior: pl.DataFrame, today: pl.DataFrame, entity: str) -> pl.DataFrame:
    """Add to a re-run the same day's held rows whose ``entity`` it did not fetch.

    A read can drop whole players, teams or events, and which ones differs between runs, so
    neither run alone is the complete day. Rows the re-run did fetch win.
    """
    held = prior.filter(pl.col("as_of_date") == today["as_of_date"][0])
    held = held.with_columns(pl.col(entity).cast(today.schema[entity]))
    missed = held.join(today.select(entity).unique(), on=entity, how="anti", nulls_equal=True)
    return conform_to(pl.concat([today, missed], how="diagonal_relaxed"), today)


def keep_unlisted_players(prior: pl.DataFrame, today: pl.DataFrame) -> pl.DataFrame:
    """Add to a same-day re-run the players held for today that it did not list.

    Players match on ``athlete_id``. The id is recovered from a link and can be missing from
    one of the two reads, so a pair lacking it on either side matches on team and name; two
    known ids never do (the NHL has had two players named Sebastian Aho).
    """
    held = prior.filter(pl.col("as_of_date") == today["as_of_date"][0])
    held = conform_to(held, today) if held.height else today.clear()
    name = ["team_id", "athlete_display_name"]
    no_id = pl.col("athlete_id").is_null()
    held = held.join(today.filter(~no_id), on="athlete_id", how="anti")
    held = held.join(today.filter(no_id), on=name, how="anti", nulls_equal=True)
    nameless = held.filter(no_id).join(today, on=name, how="anti", nulls_equal=True)
    return pl.concat([today, held.filter(~no_id), nameless])


def conform_to(merged: pl.DataFrame, today: pl.DataFrame) -> pl.DataFrame:
    """Normalize a prior-plus-today concat back to TODAY's columns and dtypes.

    Shared by :func:`append_snapshot` and the ledger merge in ``daily_snapshots.py``
    so the retired-column and dtype rules live in one place. A column present only
    in the prior asset is logged as it is dropped, never silently.
    """
    retired = [c for c in merged.columns if c not in today.columns]
    if retired:
        logger.warning(
            "append_dropped_retired_columns %s -- present in the prior asset, not in"
            " the current schema",
            retired,
        )
    return merged.select(today.columns).cast(dict(today.schema))


def build(
    leagues: list[str],
    out: Path,
    *,
    as_of: Optional[Any] = None,
    fetch: Optional[Callable[[str], dict[str, Any]]] = None,
    prior_reader: Optional[Callable[..., Optional[pl.DataFrame]]] = None,
    repo: str = REPO,
    failed: Optional[list[str]] = None,
) -> dict[str, int]:
    """Snapshot each league and append it to that league's release asset.

    Returns ``{"<tag>/<asset>": total_rows}`` for the leagues that produced
    rows. A league that errors, or that returns zero athlete rows, is skipped
    and logged -- never written.
    A league that errors anywhere -- the fetch, the prior read, the merge, the write --
    is also added to ``failed`` when the caller passes it.
    """
    # resolved here, not bound as default args, so a caller (or a test) can
    # swap either seam by patching the module attribute
    fetch = fetch or fetch_league
    prior_reader = prior_reader or read_prior
    as_of = as_of or datetime.now(timezone.utc).date()
    written: dict[str, int] = {}
    for league in leagues:
        tag = f"espn_{league}_injuries"
        try:
            today = explode(fetch(league), league, as_of)
            coverage = athlete_id_coverage(today)
            if coverage < 1.0:
                logger.warning(
                    "injuries_athlete_id_gap league=%s coverage=%.3f rows=%s -- the id is"
                    " recovered from ESPN player links; a drop here means that shape changed",
                    league,
                    coverage,
                    today.height,
                )
            if today.is_empty():
                logger.info(
                    "injuries_empty league=%s as_of=%s -- not written", league, as_of
                )
                continue
            season = today["season"][0]
            asset = f"injuries_{season}.parquet"
            prior = prior_reader(tag, asset, repo=repo)
            if prior is not None:
                # ESPN's list is not stable within a day: on 2026-12-16 a later read left out
                # 14 NHL players still on injured reserve. Who was listed today stays listed.
                today = keep_unlisted_players(prior, today)
            merged = append_snapshot(prior, today)
            dest = out / tag / asset
            dest.parent.mkdir(parents=True, exist_ok=True)
            merged.write_parquet(dest)
            written[f"{tag}/{asset}"] = merged.height
            logger.info(
                "injuries_write league=%s as_of=%s new=%s total=%s days=%s",
                league,
                as_of,
                today.height,
                merged.height,
                merged["as_of_date"].n_unique(),
            )
        except Exception as exc:  # noqa: BLE001 - best-effort: one bad league never sinks the run
            logger.warning("injuries_skip league=%s error=%s", league, str(exc)[:160])
            if failed is not None:
                failed.append(league)
    return written


def release_notes(tag: str) -> str:
    """The body of a release this stage cuts, worded for the tag's host and shape.

    The ESPN Daily Snapshots workflow also feeds ``yahoo_*`` tags and two transaction
    LEDGERS (``*_transactions``), which are deduplicated unions rather than one
    snapshot per day; describing those as ESPN append-only snapshots would
    misdescribe the release's own assets.
    """
    host = "Yahoo" if tag.startswith("yahoo_") else "ESPN"
    if tag.endswith("_transactions"):
        body = (
            f"`{tag}` -- daily {host} transaction ledger. The feed lists recent "
            "transactions only, so each run unions what it lists into the season asset, "
            "one row per `transaction_key`; the row kept for a key is the one with the "
            "latest `as_of_date` (the most recently observed wording)."
        )
    else:
        body = (
            f"`{tag}` -- daily append-only {host} snapshots. The endpoint reports current "
            "state only, so history exists only because it is snapshotted: every row "
            "carries `as_of_date` and each run appends to the season asset."
        )
    return body + "\n\nCreated automatically by the ESPN Daily Snapshots stage in `cfbfastR-cfb-data`."


def _create_release(tag: str, repo: str) -> bool:
    """Cut an empty release so the upload that follows has somewhere to go.

    Returns True when the tag is usable afterwards. A race with a concurrent run
    is treated as success: "already exists" means the postcondition holds, which
    is what the caller actually needs to know.

    Never raises, and never hangs. If ``gh`` cannot even be launched,
    ``subprocess.run`` raises ``OSError`` before the caller can count the
    failure; if auth or the network stalls it would otherwise wait forever.
    Either one would abandon every later league, the exact behaviour
    ``_publish`` is built to avoid, so both are reported and counted like any
    other failed create.
    """
    notes = release_notes(tag)
    try:
        proc = subprocess.run(
            ["gh", "release", "create", tag, "--repo", repo, "--title", tag, "--notes", notes],
            capture_output=True,
            text=True,
            timeout=RELEASE_CREATE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        # NOT an OSError, so the clause below would not have caught it.
        print(
            f"WARNING: gh release create timed out after "
            f"{RELEASE_CREATE_TIMEOUT_SECONDS}s for {tag}"
        )
        return False
    except OSError as exc:  # gh missing / not executable
        print(f"WARNING: could not run gh to create release {tag}: {str(exc)[:160]}")
        return False
    if proc.returncode == 0:
        print(f"created release {repo}:{tag}")
        return True
    if "already exists" in (proc.stderr or "").lower():
        return True
    print(f"WARNING: could not create release {tag}: {(proc.stderr or '').strip()[:160]}")
    return False


def _publish(out: Path, written: dict[str, int], repo: str, *, dry_run: bool) -> int:
    """Upload ONLY the assets this run wrote, one tag at a time.

    Two things this deliberately does not do:

    * It does not glob the tag directory. ``sportsdataverse_upload`` defaults to
      ``overwrite=True``, so a stale local parquet left by an earlier run would
      replace a good release asset -- the empty-league skip stops us WRITING a bad
      asset, not uploading an old one. ``written`` is keyed ``"<tag>/<asset>"`` and
      is the exact set this invocation produced.
    * It does not let one tag end the run. ``sportsdataverse_upload`` raises
      ``RuntimeError`` when its retries are exhausted, which would abandon every
      later league -- so a single rate-limited tag would silently cost seven
      others. Each failure is counted and the loop continues.

    One thing it DOES do, since 2026-09-07: create a release that does not exist
    yet. ``gh release upload`` will not create one, and ``sportsdataverse_upload``
    does not either, so a league whose tag had never been cut failed forever --
    and failed *slowly*, because the upload retries 20 times with exponential
    backoff against an error no retry can fix. That is exactly what happened
    between 09-03 and 09-07: every league except CFB had no tag, so this stage
    fetched all eight correctly, then burned ~55 minutes re-attempting seven
    impossible uploads and exited 1 every day.
    """
    from sportsdataverse.release import gh_cli_release_tags, sportsdataverse_upload

    failed = 0
    by_tag: dict[str, list[Path]] = {}
    for key in written:
        tag, _, asset = key.partition("/")
        # `written` is keyed "<tag>/<asset>" and <asset> already carries its
        # extension -- appending ".parquet" here made every path miss, so the
        # loop uploaded nothing and still returned 0 (a silent green publish).
        path = out / tag / asset
        if path.is_file():
            by_tag.setdefault(tag, []).append(path)

    # Cut any missing release ONCE, before the upload loop -- one tag listing
    # rather than an existence check per league. Listed on dry runs too: it is a
    # read-only call, and a dry run that labelled every tag "would be created"
    # regardless of whether it exists would be a plan nobody could trust.
    existing: set[str] = set()
    listed = False
    if by_tag:
        try:
            existing = set(gh_cli_release_tags(repo))
            listed = True
        except Exception as exc:  # noqa: BLE001 - fall through to upload and let it report
            print(f"WARNING: could not list releases on {repo} ({str(exc)[:120]}); "
                  "skipping the ensure-release step")
            existing = set(by_tag)  # assume present; upload will surface the truth

    for tag, files in sorted(by_tag.items()):
        if dry_run:
            if not listed:
                note = "  (release status unknown)"
            elif tag in existing:
                note = ""
            else:
                note = "  (release would be created first)"
            print(f"[dry-run] would upload to {tag}: {[f.name for f in sorted(files)]}{note}")
            continue
        if tag not in existing and not _create_release(tag, repo):
            failed += 1
            continue
        try:
            if not sportsdataverse_upload(sorted(files), tag, repo=repo):
                print(f"WARNING: upload failed for {tag}")
                failed += 1
        except RuntimeError as exc:  # retries exhausted for THIS tag only
            print(f"WARNING: upload raised for {tag}: {str(exc)[:160]}")
            failed += 1
    return failed


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument(
        "-l",
        "--leagues",
        nargs="+",
        choices=LEAGUES,
        default=list(LEAGUES),
        help="leagues to snapshot (default: all 8)",
    )
    ap.add_argument("--out", default="out/injuries", help="output directory")
    ap.add_argument("--repo", default=REPO, help="release repo")
    ap.add_argument("--publish", action="store_true", help="upload the built assets")
    ap.add_argument(
        "--dry-run", action="store_true", help="plan publish without uploading"
    )
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = _parser().parse_args(argv)
    out = Path(args.out)
    failed: list[str] = []
    written = build(args.leagues, out, repo=args.repo, failed=failed)
    for key, rows in sorted(written.items()):
        print(f"{key}: {rows} rows")
    if not written:
        print("no league produced rows -- nothing written, nothing published")
    elif (args.publish or args.dry_run) and _publish(out, written, args.repo, dry_run=args.dry_run):
        return 1
    if failed:
        print(f"FAILED for {failed} -- not saved by this run; re-run it today if no other run saved the day. See the warnings above")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
