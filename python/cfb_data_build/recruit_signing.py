"""The rating a football recruit had when he signed, and one class per signing, for ``cfb_recruits`` (NM-1060).

247 replaces a recruit's rating with his transfer rating, or empties it, when he enters the transfer
portal, and the saved class pages are from August 2026, so many players who have changed schools since
they signed show the wrong number. CollegeFootballData lists the same 247 average and keeps the one from
signing: of the class of 2022, 88% of the recruits who stayed have the same rating there as on the pages,
and 29% of those who moved.

:func:`with_signing_ratings` takes CFBD's stars and rating for every recruit who moved and for every
blank, where name, school and class find exactly one recruit. ``rating_source`` says what a row holds:

* ``247``: the saved page, for a recruit who is still at the school he signed with;
* ``cfbd``: CFBD's copy, from signing;
* ``247_moved``: the saved page of a player who moved and whom CFBD doesn't have: it can be his
  transfer rating;
* ``247_shared``: the saved page of a player in two classes whom CFBD doesn't have: see below;
* null: no rating.

247's transfer ratings hardly touch the classes before 2018, so movers and blanks there stay as they are.

About 3,000 players are in two classes, nearly all out of high school and again out of a junior college or
a prep year. 247 has one page for both, so both rows have the same rating, and the same school: the one of
the second signing. CFBD has a rating for each, and the page shows the first one for about half of them.
:func:`listed_again` marks the earlier row with ``later_class``, both take CFBD's rating for their own
class, and team talent leaves the earlier row out: the player signed there once, in the later class.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import cache
from pathlib import Path

import polars as pl

from cfb_data_build.matchup_side import _cfbd, fetch_cfbd_teams

#: CFBD answers with high school recruits alone unless it is asked for the others
KINDS = ("HighSchool", "JUCO", "PrepSchool")
#: The first class whose movers and blanks are repaired: 247's transfer ratings came later
FIRST_SEASON = 2018
#: CFBD's first whole class: it has 129 recruits of 2001
FIRST_CFBD = 2002
KEY = ["season", "team_id", "key"]
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
_CFBD_SCHEMA = {
    "season": pl.Int64,
    "team_id": pl.Int64,
    "name": pl.Utf8,
    "kind": pl.Utf8,
    "cfbd_stars": pl.Int64,
    "cfbd_grade": pl.Float64,
}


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


def cfbd_class(rows: list[dict], teams: list[dict], season: int) -> pl.DataFrame:
    """CFBD's rated recruits of a class with ESPN's ``team_id``; its 0 to 1 rating becomes 247's 0 to 100."""
    ids = {t["school"]: int(t["id"]) for t in teams}
    frame = pl.DataFrame(
        [
            {
                "season": season,
                "team_id": ids.get(r.get("committedTo")),
                "name": r.get("name"),
                "kind": r.get("recruitType"),
                "cfbd_stars": r.get("stars"),
                "cfbd_grade": None if r.get("rating") is None else r["rating"] * 100,
            }
            for r in rows
        ],
        schema=_CFBD_SCHEMA,
    )
    return _keyed(frame, "name").filter(
        pl.col("cfbd_stars") > 0, pl.col("cfbd_grade") > 0
    )


@cache  # team talent reads each class for four seasons
def fetch_class(season: int) -> pl.DataFrame:
    """One class from CFBD. Raises when it has almost nobody: a class without it would lose its repair."""
    rows = [
        r
        for kind in KINDS
        for r in _cfbd(f"/recruiting/players?year={season}&classification={kind}")
    ]
    out = cfbd_class(rows, fetch_cfbd_teams(season), season)
    if out["team_id"].count() < 500:
        raise ValueError(
            f"CFBD has {out.height} rated recruits for the class of {season}"
        )
    return out


def moved(raw_root: str | Path, season: int) -> list[str]:
    """247's ids of the class's players whose school is no longer the one they signed with."""

    def school(player: dict, when: str) -> object:
        return (player.get(f"{when}Institution") or {}).get("institutionKey")

    pages = sorted(
        (Path(raw_root) / "cfb/recruits/json" / str(season)).glob("page_*.json")
    )
    return [
        str(p["key"])
        for page in pages
        for p in json.loads(page.read_text(encoding="utf-8"))["payload"]["players"]
        if None not in (school(p, "signed"), school(p, "current"))
        and school(p, "signed") != school(p, "current")
    ]


def listed_again(recruits: pl.DataFrame, listings: pl.DataFrame) -> pl.DataFrame:
    """``recruits`` with ``later_class``: the next class that has the same player, or null.

    ``listings`` is ``season`` and ``recruit_id`` of every class there is."""
    ours = recruits.select("season", "recruit_id").unique()
    later = (
        ours.join(listings.select("recruit_id", later_class="season"), on="recruit_id")
        .filter(pl.col("later_class") > pl.col("season"))
        .group_by("season", "recruit_id")
        .agg(pl.col("later_class").min().cast(pl.Int64))
    )
    return recruits.join(
        later, on=["season", "recruit_id"], how="left", maintain_order="left"
    )


def _once(cfbd: pl.DataFrame, key: list[str]) -> pl.DataFrame:
    """CFBD's ratings with a ``key`` of their own. One rating listed twice is one player; two are two."""
    ratings = ["cfbd_stars", "cfbd_grade"]
    rated = cfbd.drop_nulls(key).unique([*key, *ratings])
    return rated.unique(key, keep="none").select(*key, *ratings)


def with_signing_ratings(
    recruits: pl.DataFrame,
    cfbd: pl.DataFrame,
    gone: list[str],
    twice: list[str] | None = None,
    blanks: bool = True,
) -> pl.DataFrame:
    """``recruits`` with the ratings from signing and ``rating_source``; rows and their order stay.

    ``gone`` are the ids of the players who moved and ``twice`` of those who are in two classes. ``blanks``:
    whether a recruit without a rating takes CFBD's."""
    rows = _keyed(recruits, "player_name").with_columns(
        _season=pl.col("season").cast(pl.Int64), _team=pl.col("team_id").cast(pl.Int64)
    )
    team, name = ["_season", "_team", "key"], ["_season", "key"]
    again = cfbd.filter(pl.col("kind") != "HighSchool")
    joined = rows.with_columns(
        alone=pl.struct(team).is_unique(), only=pl.struct(name).is_unique()
    )
    for table, left, suffix in (
        (_once(cfbd, KEY), team, ""),
        (_once(again, KEY), team, "_again"),
        (_once(cfbd, ["season", "key"]), name, "_name"),
    ):
        table = table.rename(
            {c: c + suffix for c in ("cfbd_stars", "cfbd_grade")}
        ).rename({"season": "_season"} | ({"team_id": "_team"} if left is team else {}))
        joined = joined.join(table, on=left, how="left", maintain_order="left")
    left, two = (
        pl.col("recruit_id").cast(pl.Utf8).is_in(ids) for ids in (gone, twice or [])
    )
    early = (
        pl.col("later_class").is_not_null()
        if "later_class" in recruits.columns
        else pl.lit(False)
    )

    def found(what: str) -> pl.Expr:
        by_team = pl.when("alone").then(what)
        by_name = pl.when("only").then(f"{what}_name")
        return (
            # the page has the school of the second signing: CFBD can have another one for the first
            pl.when(early)
            .then(pl.coalesce(by_name, by_team))
            .when(two)
            .then(pl.coalesce(pl.when("alone").then(f"{what}_again"), by_team, by_name))
            .otherwise(by_team)
        )

    joined = joined.with_columns(
        new_stars=found("cfbd_stars"), new_grade=found("cfbd_grade")
    )
    wanted = left | two | (pl.col("stars").is_null() & blanks)
    take = wanted & pl.col("new_stars").is_not_null()
    return joined.with_columns(
        rating_source=pl.when(take)
        .then(pl.lit("cfbd"))
        .when(pl.col("stars").is_null())
        .then(None)
        .when(two)
        .then(pl.lit("247_shared"))
        .when(left)
        .then(pl.lit("247_moved"))
        .otherwise(pl.lit("247")),
        stars=pl.when(take)
        .then("new_stars")
        .otherwise("stars")
        .cast(recruits.schema["stars"]),
        grade=pl.when(take)
        .then("new_grade")
        .otherwise("grade")
        .cast(recruits.schema["grade"]),
    ).select(*recruits.columns, "rating_source")


def signing_ratings(
    recruits: pl.DataFrame, raw_root: str | Path, listings: pl.DataFrame
) -> pl.DataFrame:
    """The classes as the saved pages have them, with ``later_class`` and every rating from its own signing."""
    classes = listings.group_by("recruit_id").agg(pl.col("season").n_unique())
    twice = classes.filter(pl.col("season") > 1)["recruit_id"].to_list()
    parts = []
    for (season,), rows in listed_again(recruits, listings).group_by(
        "season", maintain_order=True
    ):
        late = season >= FIRST_SEASON
        both = rows["recruit_id"].is_in(twice).any()
        if late or (both and season >= FIRST_CFBD):
            cfbd = fetch_class(int(season))
        else:
            cfbd = pl.DataFrame(schema=_CFBD_SCHEMA | {"key": pl.Utf8})
        gone = moved(raw_root, int(season)) if late else []
        parts.append(with_signing_ratings(rows, cfbd, gone, twice, blanks=late))
    return pl.concat(parts)
