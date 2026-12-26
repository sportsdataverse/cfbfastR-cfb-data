"""Build the unified 2006-2025 ``cfb_line_odds`` archive with real game_id + team_id.

Inputs
------
* ``cfbfastR-data/betting/parquet/cfb_line_odds.parquet`` -- the historical
  multi-book line archive (2006-2019). ~25% of rows have a NULL ``game_id``
  (mostly FCS games with no ESPN schedule entry, plus a few FBS alias misses).
* ``betting/.cache/cfbd_lines/*.json`` -- CFBD ``/lines`` chunks (2020-2025),
  fetched by :mod:`betting.fetch_cfbd_lines`. CFBD's game ``id`` IS the ESPN
  game_id, so the modern era is natively keyed.
* ``cfbfastR-cfb-raw/cfb/cfb_schedule_master.parquet`` -- the ESPN schedule
  (2004-2025); the authority for ``game_id -> (home_id, away_id)`` team ids and
  for resolving the archive's NULL game_ids by the two team names and the date.

Output (same dir as the input parquet)
------
``cfb_line_odds.parquet`` + ``cfb_line_odds.csv.gz`` -- the archive's 14 columns
plus ``home_team_id`` / ``away_team_id`` (the real ESPN team ids).

What the archive needs before it can be stacked (NM-0879):

* its bowls list the two teams in either order, so a game is matched on the pair of
  names and the kickoff nearest the listed one, at most three days off. Names alone put a bowl's lines on the same
  teams' September game (Central Michigan at Purdue, 2007);
* where the archive's order is the reverse of ESPN's, ``game_desc`` is rewritten to
  ESPN's ``away@home``: readers take the home side from it;
* a row that got its ``game_id`` here has no ``season_type`` / ``week`` of its own, and
  takes the schedule's, or a filter on postseason would drop it;
* whole rows repeat up to nine times, and are kept once.

Usage::

    uv run python -m betting.build_line_odds            # build + write
    uv run python -m betting.build_line_odds --dry-run  # validate only, no write
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import unicodedata
from pathlib import Path

import polars as pl

from betting._paths import legacy_data_root, raw_root, require
from betting.books import one_row_per_book

_HERE = Path(__file__).resolve().parent
ARCHIVE = legacy_data_root() / "betting/parquet/cfb_line_odds.parquet"
SCHED = raw_root() / "cfb/cfb_schedule_master.parquet"
CACHE = _HERE / ".cache" / "cfbd_lines"
OUT_PARQUET = ARCHIVE
OUT_CSV = ARCHIVE.parent.parent / "csv" / "cfb_line_odds.csv.gz"
# Pristine historical archive (2006-2019). build() ALWAYS reads from here, never from
# the output, so re-runs are idempotent (reading the merged output would re-append the
# CFBD era and double-count). Created on first run from the original input.
SOURCE = ARCHIVE.parent / "cfb_line_odds.source.parquet"

# A name after _norm's clean-up -> the one form both sides compare in. The archive's names and ESPN's
# "location" both pass through it (ESPN's own form changes by season: "UT San Antonio", then "UTSA").
_ALIAS = {
    "texas christian": "tcu",
    "louisiana state": "lsu",
    "southern methodist": "smu",
    "central florida": "ucf",
    "miami florida": "miami",
    "miami fl": "miami",
    "miami ohio": "miami oh",
    "brigham young": "byu",
    "alabama birmingham": "uab",
    "nevada las vegas": "unlv",
    "texas el paso": "utep",
    "texas san antonio": "utsa",
    "ut san antonio": "utsa",
    "louisiana lafayette": "louisiana",
    "ul lafayette": "louisiana",
    "louisiana monroe": "ul monroe",
    "north carolina state": "nc state",
    "mississippi": "ole miss",
    "southern mississippi": "southern miss",
    "southern california": "usc",
    "florida international": "fiu",
    "florida intl": "fiu",
    "middle tennessee state": "middle tennessee",
    "tennessee martin": "ut martin",
    "tenn martin": "ut martin",
    "virginia military": "vmi",
    "virginia military institute": "vmi",
    "central connecticut state": "central connecticut",
    "pittsburgh": "pitt",
}

_PUNCT = re.compile(r"[^a-z0-9 ]+")
_WS = re.compile(r"\s+")


def _norm(name: str | None) -> str | None:
    """Normalize a team name for cross-source matching."""
    if name is None:
        return None
    # "San José St" / "Hawai'i" in the schedule, "San Jose State" / "Hawaii" in the archive
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = s.strip().lower().replace("'", "")
    s = s.replace("&", " and ").replace(".", "")
    s = s.replace(" st ", " state ")
    if s.endswith(" st"):
        s = s[:-3] + " state"
    s = _PUNCT.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    return _ALIAS.get(s, s)


# ---------------------------------------------------------------------------
# schedule_master: the team-id authority + the (season, names) -> game_id map
# ---------------------------------------------------------------------------
def load_sched() -> pl.DataFrame:
    sch = pl.read_parquet(require(SCHED, "CFB_RAW_ROOT")).select(
        "game_id", "season", "week", "season_type",
        "home_id", "away_id", "home_location", "away_location", "start_date",
    ).with_columns(
        pl.col("game_id").cast(pl.Int64),
        pl.col("home_id").cast(pl.Int64, strict=False),
        pl.col("away_id").cast(pl.Int64, strict=False),
        pl.col("season").cast(pl.Int64),
    )
    return sch


def _team_id_map(sch: pl.DataFrame) -> pl.DataFrame:
    """game_id -> (home_team_id, away_team_id)."""
    return sch.select(
        "game_id",
        pl.col("home_id").alias("home_team_id"),
        pl.col("away_id").alias("away_team_id"),
    ).unique(subset="game_id")


def _pair(df: pl.DataFrame, away: str, home: str) -> pl.DataFrame:
    """Normalized names, plus the order-free pair (``_lo``, ``_hi``) a game is matched on."""
    return df.with_columns(
        _away=pl.col(away).str.strip_chars().map_elements(_norm, return_dtype=pl.Utf8),
        _home=pl.col(home).str.strip_chars().map_elements(_norm, return_dtype=pl.Utf8),
    ).with_columns(
        _lo=pl.min_horizontal("_away", "_home"), _hi=pl.max_horizontal("_away", "_home")
    )


# The archive's clock is UTC-5 all year: 10,173 of the 10,506 listings within three days of ESPN's kickoff are
# exactly five hours behind it. The same two teams never meet twice inside three days, and a game moved by
# weather stays inside them (Texas-San Antonio at South Alabama, 2012).
_ARCHIVE_UTC_OFFSET_HOURS = 5
_MAX_HOURS = 72


def _match_games(desc: pl.DataFrame, sch: pl.DataFrame) -> pl.DataFrame:
    """The schedule game behind each distinct archive ``(season, game_desc, date_time)``.

    ``desc`` carries the archive's own ``game_id`` too (null where it has none), which always wins. The rest
    match on the pair of names in either order and on kickoff, at most :data:`_MAX_HOURS` apart. Where two
    schedule rows fit, the nearer kickoff wins, then the lower id: ESPN lists ten games of 2008 to 2013 under two
    ids, and the play-by-play uses the lower one.

    Returns:
        ``desc``'s columns with ``game_id`` filled, plus ``_flip``: the archive lists the sides the other way
        round from the schedule.
    """
    parts = desc.with_columns(
        _a=pl.col("game_desc").str.split_exact("@", 1).struct.field("field_0"),
        _h=pl.col("game_desc").str.split_exact("@", 1).struct.field("field_1"),
        _kickoff=pl.col("date_time").str.to_datetime("%Y-%m-%d %H:%M:%S")
        + pl.duration(hours=_ARCHIVE_UTC_OFFSET_HOURS),
        _season=pl.col("season").cast(pl.Int64),
    )
    parts = _pair(parts, "_a", "_h")
    games = _pair(sch, "away_location", "home_location").select(
        "_lo", "_hi",
        pl.col("season").alias("_season"),
        pl.col("game_id").alias("_gid"),
        pl.col("_home").alias("_sch_home"),
        pl.col("start_date").str.to_datetime("%Y-%m-%dT%H:%MZ", strict=False).alias("_sch_kickoff"),
    )
    keys = ["season", "game_desc", "date_time"]
    named = (
        parts.join(games, on=["_season", "_lo", "_hi"], how="inner")
        .with_columns(_off=(pl.col("_sch_kickoff") - pl.col("_kickoff")).dt.total_minutes().abs())
        .filter(pl.col("_off") <= _MAX_HOURS * 60)
        .sort("_off", "_gid")
        .unique(keys, keep="first", maintain_order=True)
        .select(*keys, "_gid")
    )
    out = parts.join(named, on=keys, how="left", nulls_equal=True).with_columns(
        game_id=pl.coalesce(pl.col("game_id").cast(pl.Int64), "_gid")
    )
    # the order of the sides, for every keyed game whose two names are the schedule's
    sides = games.select(
        pl.col("_gid").alias("game_id"), "_sch_home", pl.col("_lo").alias("_slo"), pl.col("_hi").alias("_shi")
    ).unique("game_id")
    return (
        out.join(sides, on="game_id", how="left")
        .with_columns(
            _flip=(
                (pl.col("_lo") == pl.col("_slo"))
                & (pl.col("_hi") == pl.col("_shi"))
                & (pl.col("_home") != pl.col("_sch_home"))
            ).fill_null(False)
        )
        .select(*desc.columns, "_flip")
    )


# ---------------------------------------------------------------------------
# CFBD cache -> archive long schema (native game_id)
# ---------------------------------------------------------------------------
def normalize_cfbd() -> pl.DataFrame:
    """Flatten cached CFBD /lines games into the archive's long row shape."""
    rows: list[dict] = []
    for f in sorted(CACHE.glob("*.json")):
        for g in json.loads(f.read_text() or "[]"):
            gid = g.get("id")
            home, away = g.get("homeTeam"), g.get("awayTeam")
            base = dict(
                id=float(gid) if gid is not None else None,
                game_id=gid,
                season=float(g.get("season")) if g.get("season") is not None else None,
                game_desc=f"{away}@{home}",
                date_time=g.get("startDate"),
                season_type=g.get("seasonType"),
                week=g.get("week"),
                home_team_id=g.get("homeTeamId"),
                away_team_id=g.get("awayTeamId"),
            )
            for ln in g.get("lines") or []:
                book = ln.get("provider")
                sp, spo = ln.get("spread"), ln.get("spreadOpen")
                ou, ouo = ln.get("overUnder"), ln.get("overUnderOpen")
                hml, aml = ln.get("homeMoneyline"), ln.get("awayMoneyline")
                # spread: home line (= CFBD spread) + away line (= -spread)
                if sp is not None:
                    rows.append({**base, "market_type": "spread", "abbr": home,
                                 "lines": float(sp), "odds": None,
                                 "opening_lines": float(spo) if spo is not None else None,
                                 "opening_odds": None, "book": book})
                    rows.append({**base, "market_type": "spread", "abbr": away,
                                 "lines": -float(sp), "odds": None,
                                 "opening_lines": -float(spo) if spo is not None else None,
                                 "opening_odds": None, "book": book})
                # total: over + under both carry the same number
                if ou is not None:
                    for side in ("over", "under"):
                        rows.append({**base, "market_type": "total", "abbr": side,
                                     "lines": float(ou), "odds": None,
                                     "opening_lines": float(ouo) if ouo is not None else None,
                                     "opening_odds": None, "book": book})
                # money_line: home + away prices
                if hml is not None:
                    rows.append({**base, "market_type": "money_line", "abbr": home,
                                 "lines": None, "odds": int(hml),
                                 "opening_lines": None, "opening_odds": None, "book": book})
                if aml is not None:
                    rows.append({**base, "market_type": "money_line", "abbr": away,
                                 "lines": None, "odds": int(aml),
                                 "opening_lines": None, "opening_odds": None, "book": book})
    # explicit schema: list-of-dicts inference trips over None-then-float columns
    # (e.g. money_line rows carry lines=None before a spread row's float appears).
    schema = {
        "id": pl.Float64, "game_id": pl.Int64, "season": pl.Float64,
        "game_desc": pl.Utf8, "date_time": pl.Utf8, "season_type": pl.Utf8,
        "week": pl.Int64, "home_team_id": pl.Int64, "away_team_id": pl.Int64,
        "market_type": pl.Utf8, "abbr": pl.Utf8, "lines": pl.Float64,
        "odds": pl.Int64, "opening_lines": pl.Float64, "opening_odds": pl.Int64,
        "book": pl.Utf8,
    }
    # empty cache (no chunks fetched): return the full schema with 0 rows so build()'s
    # downstream .drop()/join/_shape don't crash on a 0-column frame.
    if not rows:
        return pl.DataFrame(schema=schema)
    # the team ids CFBD ships are its own; override with ESPN ids via game_id below.
    # one row per game, market, side and book, with one spelling per book
    return one_row_per_book(
        pl.DataFrame(rows, schema=schema),
        "book",
        ["game_id", "market_type", "abbr"],
        opening=("opening_lines", "opening_odds"),
        closing=("lines", "odds"),
    )


# ---------------------------------------------------------------------------
# archive: add team ids for matched games + resolve NULL game_ids by name
# ---------------------------------------------------------------------------
# ESPN's season_type codes as the archive and CFBD spell them. 4 (off-season) and 5 are all-star games: left null.
_SEASON_TYPE = {2: "regular", 3: "postseason"}


def key_archive(arc: pl.DataFrame, sch: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """The archive with repeated rows dropped, every game keyed that can be, and team ids added."""
    n0, null0 = len(arc), arc["game_id"].null_count()
    arc = arc.unique(maintain_order=True)
    n1, null1 = len(arc), arc["game_id"].null_count()

    keys = ["season", "game_desc", "date_time", "game_id"]
    index = arc.select(keys).unique(maintain_order=True).with_row_index("_g")
    games = _match_games(index, sch)
    kind = sch.select(
        "game_id",
        pl.col("season_type").replace_strict(_SEASON_TYPE, default=None, return_dtype=pl.Utf8).alias("_type"),
        pl.col("week").cast(pl.Int64).alias("_week"),
    ).unique("game_id")
    games = games.join(kind, on="game_id", how="left").join(_team_id_map(sch), on="game_id", how="left")
    arc = (
        arc.join(index, on=keys, how="left", nulls_equal=True, maintain_order="left")
        .drop("game_id")
        .join(
            games.select("_g", "game_id", "_flip", "_type", "_week", "home_team_id", "away_team_id"),
            on="_g", how="left", maintain_order="left",
        )
        .with_columns(
            game_desc=pl.when("_flip")
            .then(pl.col("game_desc").str.replace(r"^\s*(.*?)\s*@\s*(.*?)\s*$", "${2}@${1}"))
            .otherwise("game_desc"),
            season_type=pl.coalesce("season_type", "_type"),
            week=pl.coalesce(pl.col("week").cast(pl.Int64), "_week"),
        )
        .drop("_g", "_flip", "_type", "_week")
    )
    stats = {
        "rows": n0,
        "repeated_rows_dropped": n0 - n1,
        "null_game_id_before": null0,
        "null_game_id_after_dedupe": null1,
        "null_game_id_after": arc["game_id"].null_count(),
        "games_with_sides_reversed": int(games["_flip"].sum()),
    }
    return arc, stats


_FINAL_COLS = ["id", "game_id", "season", "game_desc", "date_time", "market_type",
               "abbr", "lines", "odds", "opening_lines", "opening_odds", "book",
               "season_type", "week", "home_team_id", "away_team_id"]


def build(dry_run: bool = False) -> dict:
    sch = load_sched()
    # Read the pristine 2006-2019 archive, never the (overwritten) output -- see SOURCE.
    arc = pl.read_parquet(SOURCE if SOURCE.exists() else require(ARCHIVE, "CFBFASTR_DATA_ROOT"))
    arc, arc_stats = key_archive(arc, sch)

    cfbd = normalize_cfbd()
    # override CFBD's own team ids with ESPN ids via game_id (authoritative)
    tid = _team_id_map(sch)
    cfbd = cfbd.drop("home_team_id", "away_team_id").join(tid, on="game_id", how="left")

    # align dtypes + column order, then stack
    def _shape(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            pl.col("game_id").cast(pl.Int64, strict=False),
            pl.col("season").cast(pl.Float64, strict=False),
            pl.col("week").cast(pl.Int64, strict=False),
            pl.col("home_team_id").cast(pl.Int64, strict=False),
            pl.col("away_team_id").cast(pl.Int64, strict=False),
            pl.col("lines").cast(pl.Float64, strict=False),
            pl.col("odds").cast(pl.Int64, strict=False),
            pl.col("opening_lines").cast(pl.Float64, strict=False),
            pl.col("opening_odds").cast(pl.Int64, strict=False),
            pl.col("id").cast(pl.Float64, strict=False),
        ).select(_FINAL_COLS)

    merged = pl.concat([_shape(arc), _shape(cfbd)], how="vertical_relaxed")

    summary = {
        "archive": arc_stats,
        "cfbd_rows": len(cfbd),
        "cfbd_games": cfbd["game_id"].n_unique(),
        "merged_rows": len(merged),
        "season_range": (int(merged["season"].min()), int(merged["season"].max())),
        "null_game_id_total": int(merged["game_id"].null_count()),
        "null_team_id_rows": int(merged["home_team_id"].null_count()),
        "rows_per_season": merged.group_by(pl.col("season").cast(pl.Int64))
            .len().sort("season").to_dicts(),
    }
    if not dry_run:
        OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        # Preserve the pristine 2006-2019 archive as the committed, immutable SOURCE the
        # next run reads from (only ever created once, from the original input).
        if ARCHIVE.exists() and not SOURCE.exists():
            shutil.copy2(ARCHIVE, SOURCE)
        merged.write_parquet(OUT_PARQUET)
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        # polars write_csv ignores the .gz extension -- compress through a gzip stream.
        import gzip
        with gzip.open(OUT_CSV, "wb") as fh:
            merged.write_csv(fh)
        summary["wrote"] = [str(OUT_PARQUET), str(OUT_CSV)]
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(prog="betting.build_line_odds")
    ap.add_argument("--dry-run", action="store_true", help="validate only; do not write")
    args = ap.parse_args()
    summary = build(dry_run=args.dry_run)
    import pprint
    pprint.pprint(summary, width=120, sort_dicts=False)


if __name__ == "__main__":
    main()
