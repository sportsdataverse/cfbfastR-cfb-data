"""The rating a football recruit had when he signed, for ``cfb_recruits`` (NM-1060).

247 replaces a recruit's rating with his transfer rating, or empties it, when he enters the transfer
portal, and the saved class pages are from August 2026. So a player who has changed schools since he
signed shows the wrong number, and one in three of the 2022 class has. CollegeFootballData lists the
same 247 average and keeps the one from signing: its 2026 class, where nobody has moved on yet, and
the players who stayed agree with the pages almost without exception, the ones who moved do not.

:func:`with_signing_ratings` takes CFBD's stars and rating for every recruit who moved and for every
blank, where name, school and class find exactly one recruit. ``rating_source`` says what a row holds:

* ``247``: the saved page, for a recruit who is still at the school he signed with;
* ``cfbd``: CFBD's copy, from signing;
* ``247_moved``: the saved page of a player who moved and whom CFBD doesn't have: it can be his
  transfer rating;
* null: no rating.

The classes before 2018 stay as they are: 247's transfer ratings came later, and hardly touch them.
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
#: the first class whose saved ratings were replaced by later ones in any number
FIRST_SEASON = 2018
KEY = ["season", "team_id", "key"]
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
_CFBD_SCHEMA = {
    "season": pl.Int64,
    "team_id": pl.Int64,
    "name": pl.Utf8,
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


def with_signing_ratings(
    recruits: pl.DataFrame, cfbd: pl.DataFrame, gone: list[str]
) -> pl.DataFrame:
    """``recruits`` with the ratings from signing and ``rating_source``; rows and their order stay."""
    ratings = ["cfbd_stars", "cfbd_grade"]
    # a player listed twice with one rating is one player; two ratings are two
    one = cfbd.drop_nulls(KEY).unique([*KEY, *ratings]).unique(KEY, keep="none")
    rows = _keyed(recruits, "player_name").with_columns(
        _season=pl.col("season").cast(pl.Int64), _team=pl.col("team_id").cast(pl.Int64)
    )
    here = ["_season", "_team", "key"]
    joined = rows.with_columns(alone=pl.struct(here).is_unique()).join(
        one.select(*KEY, *ratings),
        left_on=here,
        right_on=KEY,
        how="left",
        maintain_order="left",
    )
    left = pl.col("recruit_id").cast(pl.Utf8).is_in(gone)
    take = (
        (left | pl.col("stars").is_null())
        & pl.col("alone")
        & pl.col("cfbd_stars").is_not_null()
    )
    return joined.with_columns(
        rating_source=pl.when(take)
        .then(pl.lit("cfbd"))
        .when(pl.col("stars").is_null())
        .then(None)
        .when(left)
        .then(pl.lit("247_moved"))
        .otherwise(pl.lit("247")),
        stars=pl.when(take)
        .then("cfbd_stars")
        .otherwise("stars")
        .cast(recruits.schema["stars"]),
        grade=pl.when(take)
        .then("cfbd_grade")
        .otherwise("grade")
        .cast(recruits.schema["grade"]),
    ).select(*recruits.columns, "rating_source")


def signing_ratings(recruits: pl.DataFrame, raw_root: str | Path) -> pl.DataFrame:
    """The classes as the saved pages have them, with the ratings from signing from 2018 on."""
    parts = []
    for (season,), rows in recruits.group_by("season", maintain_order=True):
        if season < FIRST_SEASON:
            cfbd, gone = pl.DataFrame(schema=_CFBD_SCHEMA | {"key": pl.Utf8}), []
        else:
            cfbd, gone = fetch_class(int(season)), moved(raw_root, int(season))
        parts.append(with_signing_ratings(rows, cfbd, gone))
    return pl.concat(parts)
