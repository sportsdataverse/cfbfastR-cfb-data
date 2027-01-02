"""Count what CollegeFootballData would fill of the blank stars in ``cfb_recruits`` (NM-1060).

About 2,900 signees of the classes 2018 to 2022 have no star rating in the released files, and
``cfb_team_talent`` gives a blank no points. CFBD's recruit list carries stars. This matches it to
the released rows on name, school and class, and prints counts: blanks filled per class, how often
the two agree where both have a rating, and how far team talent would move. The released stars come
from pages saved in August 2026, where a player who changed schools since signing can have the later
transfer rating instead, so agreement is split by who moved. It writes no file and
it has no publish step; only counts reach the log, never a recruit's row.

    python -m cfb_data_build.matchup_recruit_stars build --released DIR --base OUT -s 2018 -e 2022
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import polars as pl

from cfb_data_build.matchup_side import _cfbd, fetch_cfbd_teams
from cfb_data_build.recruiting import (
    RECRUITING_SPECS,
    TALENT_WINDOW,
    build_team_talent,
)

SPEC = RECRUITING_SPECS["recruits"]
#: CFBD answers with high school recruits alone unless it is asked for the others
KINDS = ("HighSchool", "JUCO", "PrepSchool")
KEY = ["season", "team_id", "key"]
#: the saved class pages the released table is built from
PAGES = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-cfb-raw/main/cfb/recruits/json/{}/{}"
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def name_key(name: str | None) -> str | None:
    """Lower case letters without accents, punctuation and suffixes; None without a name."""
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode()
    words = re.sub(r"[^a-z ]", "", text.lower().replace("-", " ")).split()
    return " ".join(w for w in words if w not in _SUFFIXES) or None


def _keyed(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    return frame.with_columns(
        key=pl.col(column).map_elements(
            name_key, return_dtype=pl.Utf8, skip_nulls=False
        )
    )


def cfbd_recruits(rows: list[dict], teams: list[dict], season: int) -> pl.DataFrame:
    """One class of CFBD recruits with ESPN's ``team_id`` (null: no school, or one CFBD can't name)."""
    ids = {t["school"]: int(t["id"]) for t in teams}
    frame = pl.DataFrame(
        [
            {
                "season": season,
                "team_id": ids.get(r.get("committedTo")),
                "school": r.get("committedTo"),
                "name": r.get("name"),
                "cfbd_stars": r.get("stars"),
                "cfbd_rating": r.get("rating"),
            }
            for r in rows
        ],
        schema={
            "season": pl.Int64,
            "team_id": pl.Int64,
            "school": pl.Utf8,
            "name": pl.Utf8,
            "cfbd_stars": pl.Int64,
            "cfbd_rating": pl.Float64,
        },
    )
    return _keyed(frame, "name")


def fetch(season: int) -> pl.DataFrame:
    rows = [
        r
        for kind in KINDS
        for r in _cfbd(f"/recruiting/players?year={season}&classification={kind}")
    ]
    return cfbd_recruits(rows, fetch_cfbd_teams(season), season)


def fetch_moved(season: int) -> list[str]:
    """Ids of the recruits whose school on the saved pages is no longer the one they signed with."""

    def page(name: str) -> dict:
        with urllib.request.urlopen(PAGES.format(season, name), timeout=60) as answer:
            return json.load(answer)

    players = [
        p
        for n in range(1, page("_manifest.json")["pages"] + 1)
        for p in page(f"page_{n:04d}.json")["payload"]["players"]
    ]
    return [str(p["key"]) for p in players if _moved(p)]


def _moved(player: dict) -> bool:
    signed, now = (
        (player.get(k) or {}).get("institutionKey")
        for k in ("signedInstitution", "currentInstitution")
    )
    return bool(signed and now and signed != now)


def by_move(matched: pl.DataFrame, moved: list[str]) -> dict[str, object]:
    """Blanks, fills and agreement, for the recruits who moved and for the ones who stayed."""
    out: dict[str, object] = {"class": matched["season"][0]}
    left = pl.col("recruit_id").cast(pl.Utf8).is_in(moved)
    for who, rows in (
        ("moved", matched.filter(left)),
        ("stayed", matched.filter(~left)),
    ):
        both = rows.drop_nulls(["stars", "cfbd_stars"])
        blank = rows.filter(pl.col("stars").is_null())
        gap = (both["grade"] - both["cfbd_rating"] * 100).abs()
        out |= {
            who: rows.height,
            f"{who}_blank": blank.height,
            f"{who}_filled": blank["cfbd_stars"].count(),
            f"{who}_both": both.height,
            f"{who}_same_stars": round(
                (both["stars"] == both["cfbd_stars"]).mean() or 0.0, 4
            ),
            f"{who}_same_rating": round((gap <= 0.05).mean() or 0.0, 4),
            f"{who}_over_3_points": (gap > 3).sum(),
            f"{who}_4_5_ours": (both["stars"] >= 4).sum(),
            f"{who}_4_5_cfbd": (both["cfbd_stars"] >= 4).sum(),
        }
    return out


def match(released: pl.DataFrame, cfbd: pl.DataFrame) -> pl.DataFrame:
    """The released rows with ``cfbd_stars``; a name that is not unique on either side stays null."""
    rated = cfbd.filter(pl.col("cfbd_stars") > 0).drop_nulls(KEY)
    one = rated.group_by(KEY).agg(
        pl.col("cfbd_stars").first(),
        pl.col("cfbd_rating").first(),
        n=pl.col("cfbd_stars").n_unique(),
    )
    ours = _keyed(released, "player_name").with_columns(
        twins=pl.len().over(KEY),
    )
    return (
        ours.join(
            one.filter(pl.col("n") == 1).drop("n"),
            on=KEY,
            how="left",
            maintain_order="left",
        )
        .with_columns(
            pl.when(pl.col("twins") == 1).then(c).alias(c)
            for c in ("cfbd_stars", "cfbd_rating")
        )
        .drop("twins")
    )


def counts(matched: pl.DataFrame, cfbd: pl.DataFrame) -> dict[str, object]:
    """One class: blanks, blanks filled, and agreement where both have stars."""
    blank = matched.filter(pl.col("stars").is_null())
    got = blank.filter(pl.col("cfbd_stars").is_not_null())
    both = matched.drop_nulls(["stars", "cfbd_stars"])
    names = cfbd.filter(pl.col("cfbd_stars") > 0)["key"].drop_nulls().unique()
    unrated = cfbd.filter(pl.col("cfbd_stars").fill_null(0) <= 0).drop_nulls(KEY)
    left = blank.filter(pl.col("cfbd_stars").is_null())
    return {
        "class": matched["season"][0],
        "signees": matched.height,
        "cfbd_rows": cfbd.height,
        "cfbd_no_school_id": cfbd.filter(
            pl.col("school").is_not_null() & pl.col("team_id").is_null()
        ).height,
        "blank": blank.height,
        "blank_no_team_id": blank["team_id"].null_count(),
        "filled": got.height,
        "filled_2": got.filter(pl.col("cfbd_stars") <= 2).height,
        "filled_3": got.filter(pl.col("cfbd_stars") == 3).height,
        "filled_4_5": got.filter(pl.col("cfbd_stars") >= 4).height,
        "left_cfbd_unrated": left.join(unrated, on=KEY, how="semi").height,
        "left_name_elsewhere": left.filter(pl.col("key").is_in(names.implode())).height,
        "rated": matched["stars"].count(),
        "rated_matched": both.height,
        # the same stars by luck: what calling every rated recruit a 3 would get
        "all_threes": round((both["stars"] == 3).mean() or 0.0, 4),
        "one_star_off": round(
            ((both["stars"] - both["cfbd_stars"]).abs() == 1).mean() or 0.0, 4
        ),
        "cfbd_4_5_and_ours": round(
            (both.filter(pl.col("cfbd_stars") >= 4)["stars"] >= 4).mean() or 0.0, 4
        ),
        "ours_4_5_and_cfbd": round(
            (both.filter(pl.col("stars") >= 4)["cfbd_stars"] >= 4).mean() or 0.0, 4
        ),
        "same_stars": round((both["stars"] == both["cfbd_stars"]).mean() or 0.0, 4),
        "same_rating": round(
            ((both["grade"] - both["cfbd_rating"] * 100).abs() <= 0.05).mean() or 0.0, 4
        ),
    }


def talent_moves(
    before: pl.DataFrame, after: pl.DataFrame, seasons: list[int]
) -> pl.DataFrame:
    """Per season, how far the fill moves ``talent_composite`` and the rank it gives."""
    old, new = (build_team_talent(r, seasons) for r in (before, after))
    both = old.select("season", "team_id", old="talent_composite").join(
        new.select("season", "team_id", new="talent_composite"),
        on=["season", "team_id"],
    )
    ranks = both.with_columns(
        pl.col(c).rank("min", descending=True).over("season").alias(f"{c}_rank")
        for c in ("old", "new")
    ).with_columns(
        # no share for a team that had no points before: it would be infinite or 0/0
        share=pl.when(pl.col("old") > 0).then(pl.col("new") / pl.col("old") - 1),
        places=(
            pl.col("old_rank").cast(pl.Int64) - pl.col("new_rank").cast(pl.Int64)
        ).abs(),
    )
    return (
        ranks.group_by("season")
        .agg(
            teams=pl.len(),
            moved=((pl.col("new") - pl.col("old")).abs() > 1e-9).sum(),
            over_5_pct=(pl.col("share") > 0.05).sum(),
            most=pl.col("share").max().round(3),
            places_5=(pl.col("places") >= 5).sum(),
            most_places=pl.col("places").max(),
        )
        .sort("season")
    )


def released_path(root: Path, season: int) -> Path:
    return root / SPEC.dataset / "parquet" / f"{SPEC.stem}_{season}.parquet"


def main(argv: list[str] | None = None, *, get=fetch, gone=fetch_moved) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("build",))
    ap.add_argument("-s", "--start-year", type=int, required=True)
    ap.add_argument("-e", "--end-year", type=int, required=True)
    ap.add_argument(
        "--base", type=Path, required=True, help="unused: nothing is written"
    )
    ap.add_argument(
        "--released", type=Path, required=True, help="the released parquets"
    )
    args = ap.parse_args(argv)
    classes = list(range(args.start_year, args.end_year + 1))
    window = range(classes[0] - TALENT_WINDOW + 1, classes[-1] + TALENT_WINDOW)
    have = [y for y in window if released_path(args.released, y).exists()]
    before = pl.concat([pl.read_parquet(released_path(args.released, y)) for y in have])
    table, moves, parts, fixed, unknown = [], [], [], [], {}
    for y in have:
        ours = before.filter(pl.col("season") == y)
        if y not in classes:
            parts.append(ours)
            fixed.append(ours)
            continue
        cfbd = get(y)
        matched = match(ours, cfbd)
        if not matched.select(ours.columns).equals(ours):
            raise ValueError(f"{y}: matching changed the released rows")
        table.append(counts(matched, cfbd))
        moved = gone(y)
        moves.append(by_move(matched, moved))
        lost = cfbd.filter(pl.col("team_id").is_null()).drop_nulls("school")
        unknown[y] = dict(
            lost.group_by("school")
            .len()
            .sort("len", descending=True)
            .head(5)
            .iter_rows()
        )
        parts.append(
            matched.with_columns(stars=pl.coalesce("stars", "cfbd_stars")).select(
                ours.columns
            )
        )
        # the fill, and CFBD's rating for everyone who moved too
        swap = (
            pl.col("recruit_id").cast(pl.Utf8).is_in(moved) | pl.col("stars").is_null()
        )
        fixed.append(
            matched.with_columns(
                stars=pl.when(swap)
                .then(pl.coalesce("cfbd_stars", "stars"))
                .otherwise("stars")
            ).select(ours.columns)
        )
    # a season needs its whole window of classes, and only these draw on a filled one
    seasons = [
        y
        for y in range(classes[0], classes[-1] + TALENT_WINDOW)
        if set(range(y - TALENT_WINDOW + 1, y + 1)) <= set(have)
    ]
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, tbl_formatting="MARKDOWN"
    ):
        print(
            "Blank stars that CollegeFootballData would fill (nothing is published)\n"
        )
        for row in table:
            print("  ".join(f"{k}={v}" for k, v in row.items()))
        print(f"\nschools CFBD names that it gives no id: {unknown}")
        print("\nTeam talent, after the fill against now\n")
        print(talent_moves(before, pl.concat(parts), seasons))
        print(
            "\nThe recruits who changed schools since signing, and the ones who did not\n"
        )
        for row in moves:
            print("  ".join(f"{k}={v}" for k, v in row.items()))
        print(
            "\nTeam talent, with CFBD's rating for the blanks and for everyone who moved\n"
        )
        print(talent_moves(before, pl.concat(fixed), seasons))
    return 0


if __name__ == "__main__":
    sys.exit(main())
