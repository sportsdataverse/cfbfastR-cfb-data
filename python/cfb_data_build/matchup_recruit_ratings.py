"""Republish ``cfb_recruits`` and ``cfb_team_talent`` with the ratings from signing (NM-1060).

The daily build writes the current season only, so the past classes are rebuilt here, by the same
builder: see :mod:`cfb_data_build.recruit_signing` for what was wrong. ``build`` holds every file
against the released one and stops on a change the fix does not explain: a class has the same recruits
in the same order, and a rating that did not come from CollegeFootballData is the released one. The
released classes of 2002 and 2003 have ``team_id`` as text, unlike the others; it becomes a number.
A blank ``team_id`` that the school list has learned since may be filled, and is counted in the log (one
FIU recruit of 2002); an id that was there may not change.
``publish`` uploads what ``build`` wrote, the classes first.

It prints counts, never a recruit.

    python -m cfb_data_build.matchup_recruit_ratings build --released DIR --base OUT -s 2002 -e 2026
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from cfb_data_build.io import conform_ids
from cfb_data_build.publish import publish_dataset, require_same_release
from cfb_data_build.recruit_signing import FIRST_SEASON, KINDS
from cfb_data_build.recruiting import RECRUITING_SPECS, TALENT_WINDOW, build_recruiting

RECRUITS = RECRUITING_SPECS["recruits"]
TALENT = RECRUITING_SPECS["team_talent"]
FIRST_CLASS = 2002
#: Where the workflow puts cfbfastR-cfb-raw, beside the files it downloads.
RAW = "raw"


def path(root: Path, spec, season: int) -> Path:
    return root / spec.dataset / "parquet" / f"{spec.stem}_{season}.parquet"


def problems(old: pl.DataFrame, new: pl.DataFrame) -> list[str]:
    """What stops the upload of a class; empty = only ratings from CollegeFootballData are new."""
    if new.drop("rating_source").schema != old.schema or new.height != old.height:
        return ["the columns, types or number of recruits changed"]
    found = []
    rest = [c for c in old.columns if c not in ("stars", "grade")]
    if not new.select(rest).equals(old.select(rest)):
        found.append("a column that is not a rating changed")
    kept = new["rating_source"].ne_missing("cfbd")
    if not new.filter(kept).select(old.columns).equals(old.filter(kept)):
        found.append("a rating changed that is not from CollegeFootballData")
    if not new.filter(~kept)["stars"].is_between(1, 5).all():
        found.append("stars outside 1 to 5")
    return found


def counts(old: pl.DataFrame, new: pl.DataFrame) -> dict[str, int]:
    """What the fix did to one class."""
    was, now = old["stars"], new["stars"]
    source = new["rating_source"]
    both = was.is_not_null() & now.is_not_null()
    return {
        "class": new["season"][0],
        "recruits": new.height,
        "from_cfbd": (source == "cfbd").sum(),
        "blank_filled": (was.is_null() & now.is_not_null()).sum(),
        "still_blank": now.null_count(),
        "other_stars": (both & (was != now)).sum(),
        "over_3_points": (both & ((old["grade"] - new["grade"]).abs() > 3)).sum(),
        "four_five_before": (was >= 4).sum(),
        "four_five_after": (now >= 4).sum(),
        "moved_not_in_cfbd": (source == "247_moved").sum(),
    }


def talent_moves(old: pl.DataFrame, new: pl.DataFrame) -> dict[str, object]:
    """How far one season of team talent, and the rank it gives, moved."""
    both = old.select("team_id", was="talent_composite").join(
        new.select("team_id", now="talent_composite"), on="team_id"
    )
    share = pl.col("now") / pl.col("was") - 1
    places = (
        pl.col("was").rank("min", descending=True).cast(pl.Int64)
        - pl.col("now").rank("min", descending=True).cast(pl.Int64)
    ).abs()
    return {
        "season": new["season"][0],
        "teams_before": old.height,
        "teams": new.height,
        **both.select(
            changed=((pl.col("now") - pl.col("was")).abs() > 1e-9).sum(),
            # no share for a team without points before: it would be infinite or 0/0
            over_5_pct=(share.filter(pl.col("was") > 0).abs() > 0.05).sum(),
            most=share.filter(pl.col("was") > 0).abs().max().round(3),
            places_5=(places >= 5).sum(),
            most_places=places.max(),
        ).row(0, named=True),
    }


def talent_seasons(classes: range, released: Path) -> list[int]:
    """The released seasons that draw on a class whose ratings change."""
    first = max(classes[0], FIRST_SEASON)
    return [
        s
        for s in range(first, classes[-1] + TALENT_WINDOW)
        if path(released, TALENT, s).exists()
    ]


def build(classes: range, released: Path, base: Path) -> int:
    """Counts only, for a decision: what CFBD says of players listed in two classes."""
    from collections import Counter

    from cfb_data_build.matchup_side import _cfbd, fetch_cfbd_teams
    from cfb_data_build.recruit_signing import name_key
    from cfb_data_build.recruiting import load_year

    raw = released.parent / RAW
    rows = pl.concat([load_year(raw, y) for y in range(2011, 2027)])
    rows = rows.with_columns(
        key=pl.col("player_name").map_elements(name_key, return_dtype=pl.Utf8),
        n=pl.len().over("recruit_id"),
        last=pl.col("season") == pl.col("season").max().over("recruit_id"),
        first=pl.col("season").min().over("recruit_id"),
    )
    by, ids = {}, {}
    for y in range(2011, 2027):
        ids[y] = {t["school"]: str(t["id"]) for t in fetch_cfbd_teams(y)}
        for kind in KINDS:
            for r in _cfbd(f"/recruiting/players?year={y}&classification={kind}"):
                by.setdefault((y, name_key(r.get("name"))), []).append(r)
        print("CFBD", y, dict(Counter(r.get("recruitType") for k, v in by.items() if k[0] == y for r in v)))
    out = {k: Counter() for k in ("first", "last", "pair", "one class")}
    for r in rows.iter_rows(named=True):
        got = by.get((r["season"], r["key"]), [])
        team = [g for g in got if ids[r["season"]].get(g.get("committedTo")) == str(r["team_id"])]
        def near(g):
            return g.get("rating") is not None and r["grade"] is not None and abs(g["rating"] * 100 - r["grade"]) < 0.06
        where = "one class" if r["n"] == 1 else "last" if r["last"] else "first"
        kinds = "+".join(sorted(str(g.get("recruitType")) for g in got)) or "none"
        out[where][(kinds if len(got) < 3 else "3 or more", "same school" if team else "another" if any(g.get("committedTo") for g in got) else "no school",
                    "rating as on the page" if any(map(near, got)) else "other rating" if any((g.get("rating") or 0) > 0 for g in got) else "unrated")] += 1
        if r["n"] == 2 and r["last"]:
            a, b = by.get((r["first"], r["key"]), []), got
            if len(a) == 1 and len(b) == 1:
                x, z = (g[0].get("rating") or 0 for g in (a, b))
                out["pair"][(a[0].get("recruitType"), b[0].get("recruitType"), "same rating" if abs(x - z) < 0.0006 else "different",
                             "page=first" if near(a[0]) else "", "page=last" if near(b[0]) else "")] += 1
            else:
                out["pair"][("not one each", len(a), len(b))] += 1
    for k, c in out.items():
        print("##", k)
        for what, n in c.most_common(22):
            print("  ", n, what)
    return 0


def _old_build(classes: range, released: Path, base: Path) -> int:
    raw = released.parent / RAW
    seasons = talent_seasons(classes, released)
    failed = build_recruiting(
        "recruits", classes[0], classes[-1], raw_root=raw, base=str(base)
    )
    for s in seasons:
        failed += build_recruiting("team_talent", s, s, raw_root=raw, base=str(base))
    for season, what in failed:
        print(f"::error::{season} {what}", flush=True)
    if failed:
        return 1
    found, table, moves = [], [], []
    for s in classes:
        old, new = (pl.read_parquet(path(r, RECRUITS, s)) for r in (released, base))
        ids = conform_ids(old)
        if ids.schema != old.schema:
            print(
                f"  class {s}: the released team_id is text; it becomes a whole number"
            )
        if ids.height == new.height:
            filled = ids.with_columns(team_id=ids["team_id"].fill_null(new["team_id"]))
            learned = ids["team_id"].null_count() - filled["team_id"].null_count()
            if learned:
                print(f"  class {s}: {learned} blank team_id filled")
            ids = filled
        wrong = problems(ids, new)
        found += [f"class {s}: {p}" for p in wrong]
        if not wrong:
            table.append(counts(ids, new))
    for s in seasons:
        old, new = (pl.read_parquet(path(r, TALENT, s)) for r in (released, base))
        if old.schema != new.schema:
            found.append(f"talent {s}: the columns or types changed")
        moves.append(talent_moves(old, new))
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, tbl_width_chars=300, tbl_formatting="MARKDOWN"
    ):
        print("\nThe classes\n")
        print(pl.DataFrame(table))
        print("\nTeam talent\n")
        print(pl.DataFrame(moves))
    for p in found:
        print(f"::error::{p}", flush=True)
    return 1 if found else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("build", "publish"))
    ap.add_argument("-s", "--start-year", type=int, required=True)
    ap.add_argument("-e", "--end-year", type=int, required=True)
    ap.add_argument("--base", type=Path, required=True, help="the rebuilt tree")
    ap.add_argument(
        "--released", type=Path, required=True, help="the released parquets"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="publish: name the uploads only"
    )
    args = ap.parse_args(argv)
    classes = range(args.start_year, args.end_year + 1)
    if not classes or classes[0] < FIRST_CLASS:
        ap.error(f"the classes start in {FIRST_CLASS}")
    if args.action == "build":
        return build(classes, args.released, args.base)
    for spec, seasons in (
        (RECRUITS, classes),
        (TALENT, talent_seasons(classes, args.released)),
    ):
        for s in seasons:
            if not args.dry_run:
                require_same_release(
                    spec, s, path(args.released, spec, s), base=args.base
                )
            publish_dataset(spec, s, base=args.base, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
