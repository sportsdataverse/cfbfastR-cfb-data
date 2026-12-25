"""Interceptions and pass breakups the play text doesn't credit, from ESPN's game box.

``adv_defensive_players`` is built from the names in the play text. ESPN's text for
2021-2024 and for 2025 weeks 1-8 names almost no one on a breakup, and in 2021-2023 it
names the interceptor on fewer than half of the interceptions. The game box names them:
2021 carries 723 interceptions in the text file and 1,433 in the box (ACC-2026-0621).

:func:`fill_from_box` works one team-game and one stat at a time. Where the box counts
more than the text, the box's players replace the text's for that stat; everywhere else the
row is left as it was. So a team-game never mixes the two counts, and nothing the text
already had complete is touched.

What the box can't fix: ESPN's box itself charts breakups for 17% of 2021's team-games, 8%
of 2022's and 53% of 2023's (from week 5), against 95% or more from 2024. Breakup totals of
those three seasons stay incomplete. ESPN's ``passesDefended`` is breakups only, without
interceptions (:func:`cfb_data_build.team_summaries.team_pass_breakups`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

DATASET = "adv_defensive_players"

_TEAM_GAME = ["game_id", "def_pos_team_id"]
_ROW = [*_TEAM_GAME, "player_name"]


@dataclass(frozen=True)
class _Stat:
    """One stat: the box category and column, and the columns it fills (count first)."""

    category: str
    count: str
    fills: dict[str, str]


STATS = (
    _Stat(
        "interceptions",
        "interceptions",
        {"interceptions": "interceptions", "interceptions_yards": "interceptionYards"},
    ),
    _Stat("defensive", "pass_breakups", {"pass_breakups": "passesDefended"}),
)


def _name_key(name: pl.Expr) -> pl.Expr:
    """A name without case, suffix or punctuation, words kept apart ("d.j. shaw jr." -> "dj shaw")."""
    return (
        name.str.to_lowercase()
        .str.replace(r"^([a-z])\.\s*([a-z][a-z'\-]+)", "${1} ${2}")
        .str.replace_all(r"-", " ")
        .str.replace_all(r"[^a-z ]", "")
        .str.replace(r"\s+(jr|sr|ii|iii|iv|v)\s*$", "")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


def _initial_key(key: pl.Expr) -> pl.Expr:
    """First initial and everything after the first word: "koby bretz" -> "k bretz"."""
    return key.str.replace(r"^([a-z])[a-z]* ", "${1} ")


def _surname_key(key: pl.Expr) -> pl.Expr:
    return key.str.extract(r"([a-z]+)$")


#: ``(box key, file key)`` in the order tried. The last two are spellings the play text
#: uses: the surname alone ("EVANS"), and a team abbreviation run into the name ("Illin
#: Kerby Joseph"). Two full names with one surname are two players, never a match.
_NAME_KEYS = (
    (pl.col("_k"), pl.col("_k")),
    (_initial_key(pl.col("_k")), _initial_key(pl.col("_k"))),
    (_surname_key(pl.col("_k")), pl.col("_k").str.extract(r"^([a-z]+)$")),
    (pl.col("_k"), pl.col("_k").str.extract(r"^[a-z]+ ([a-z]+ [a-z]+)$")),
)


def _box_rows(player_box: pl.DataFrame, stat: _Stat) -> pl.DataFrame:
    """The box's players with at least one of the stat, under the file's column names."""
    if any(c not in player_box.columns for c in stat.fills.values()):
        return pl.DataFrame()
    return (
        player_box.filter(
            pl.col("category") == stat.category, pl.col("athlete_name").is_not_null()
        )
        .select(
            pl.col("game_id").cast(pl.Int64),
            pl.col("team_id").cast(pl.Int64).alias("def_pos_team_id"),
            pl.col("athlete_name").alias("player_name"),
            *[
                pl.col(src).cast(pl.Float64).cast(pl.Int64).alias(dst)
                for dst, src in stat.fills.items()
            ],
        )
        .group_by(_ROW, maintain_order=True)
        .agg(pl.col(list(stat.fills)).sum())
        .filter(pl.col(stat.count) > 0)
    )


def _match_names(box: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    """Give each box player the file's spelling of the name, where the file has the player.

    Within a team-game, by :data:`_NAME_KEYS` in turn. A key two players share on either
    side matches nobody.
    """
    left = box.with_row_index("_box").with_columns(
        _k=_name_key(pl.col("player_name")), _hit=pl.lit(None, dtype=pl.Utf8)
    )
    right = rows.select(_ROW).with_columns(_k=_name_key(pl.col("player_name")))
    for box_key, file_key in _NAME_KEYS:
        used = left.select(*_TEAM_GAME, player_name="_hit").drop_nulls()
        free = (
            right.join(used, on=_ROW, how="anti")
            .with_columns(_key=file_key)
            .filter(
                pl.col("_key").is_not_null(), pl.len().over(*_TEAM_GAME, "_key") == 1
            )
            .select(*_TEAM_GAME, "_key", _found="player_name")
        )
        open_box = (
            left.filter(pl.col("_hit").is_null())
            .with_columns(_key=box_key)
            .filter(pl.len().over(*_TEAM_GAME, "_key") == 1)
            .join(free, on=[*_TEAM_GAME, "_key"], how="inner")
            .select("_box", "_found")
        )
        left = (
            left.join(open_box, on="_box", how="left")
            .with_columns(_hit=pl.coalesce("_hit", "_found"))
            .drop("_found")
        )
    return left.with_columns(
        player_name=pl.coalesce("_hit", "player_name")
    ).drop("_box", "_k", "_hit")


def _fill_stat(
    df: pl.DataFrame, player_box: pl.DataFrame, teams: pl.DataFrame, stat: _Stat
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``(df, team-games filled)`` with one stat taken from the box where the box has more."""
    box = _box_rows(player_box, stat)
    none = teams.select(_TEAM_GAME).clear()
    if box.height == 0:
        return df, none
    cols = list(stat.fills)
    df = df.with_columns(
        pl.lit(None, dtype=pl.Int64).alias(c) for c in cols if c not in df.columns
    )
    text = df.group_by(_TEAM_GAME).agg(_text=pl.col(stat.count).sum())
    short = (
        box.group_by(_TEAM_GAME)
        .agg(_box=pl.col(stat.count).sum())
        # only games the play-by-play covers: the box alone never adds a game
        .join(teams, on=_TEAM_GAME, how="inner")
        .join(text, on=_TEAM_GAME, how="left")
        .filter(pl.col("_box") > pl.col("_text").fill_null(0))
        .select(_TEAM_GAME)
    )
    if short.height == 0:
        return df, none
    box = _match_names(
        box.join(short, on=_TEAM_GAME, how="semi"),
        df.join(short, on=_TEAM_GAME, how="semi"),
    )
    assert box.select(_ROW).is_unique().all(), "two box players took one name"
    new = (
        box.join(df, on=_ROW, how="anti")
        .select(_ROW)
        .join(teams, on=_TEAM_GAME, how="left", maintain_order="left")
        .sort(_ROW)
    )
    order = df.columns
    filled = (
        pl.concat([df, new.select(c for c in new.columns if c in order)], how="diagonal")
        .join(short.with_columns(_short=pl.lit(True)), on=_TEAM_GAME, how="left", maintain_order="left")
        .join(box, on=_ROW, how="left", suffix="_box", maintain_order="left")
        .with_columns(
            pl.when(pl.col("_short"))
            .then(pl.col(f"{c}_box").fill_null(0))
            .otherwise(pl.col(c))
            .alias(c)
            for c in cols
        )
        .select(order)
    )
    return filled, short


def fill_from_box(
    df: pl.DataFrame, player_box: pl.DataFrame, adv_team: pl.DataFrame
) -> pl.DataFrame:
    """``adv_defensive_players`` with the box's interceptions and breakups where it has more.

    Args:
        df: the season as built from the play text.
        player_box: the season's ``player_box``.
        adv_team: the season's ``adv_team``: which team-games have play-by-play, and the
            team name and week for a player the text never named.

    Returns:
        The same columns in the same order. Rows a fill leaves with no stat at all are
        dropped: their one interception now sits on the box's player.
    """
    if df.height == 0 or player_box.height == 0:
        return df
    teams = adv_team.select(
        pl.col("game_id").cast(pl.Int64),
        pl.col("pos_team_id").cast(pl.Int64).alias("def_pos_team_id"),
        pl.col("pos_team").alias("def_pos_team"),
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
    ).unique(_TEAM_GAME, keep="first", maintain_order=True)
    for c in _TEAM_GAME:
        assert df.schema[c] == pl.Int64, f"{c} is {df.schema[c]}, not Int64"
    touched = []
    for stat in STATS:
        df, short = _fill_stat(df, player_box, teams, stat)
        touched.append(short)
    games = pl.concat(touched).select("game_id").unique()
    ids = {*_ROW, "def_pos_team", "season", "week"}
    stats = [c for c in df.columns if c not in ids]
    hit = pl.col("game_id").is_in(games["game_id"].implode())
    # A stat no one in the game has is null, and 0 for the others where someone does.
    df = df.with_columns(
        pl.when(hit & pl.col(c).is_not_null().any().over("game_id"))
        .then(pl.col(c).fill_null(0))
        .otherwise(pl.col(c))
        .alias(c)
        for c in stats
    )
    empty = pl.all_horizontal(pl.col(c).fill_null(0) == 0 for c in stats)
    return df.filter(~(hit & empty))


def fill_season(df: pl.DataFrame, season: int, base: str | Path = "cfb") -> pl.DataFrame:
    """:func:`fill_from_box` on the season's ``player_box`` and ``adv_team`` under ``base``.

    Both are built before this dataset in the daily run. Without them the text-only frame
    comes back, and the log says so.
    """
    paths = [
        Path(base) / d / "parquet" / f"{d}_{season}.parquet"
        for d in ("player_box", "adv_team")
    ]
    if missing := [str(p) for p in paths if not p.exists()]:
        print(f"{DATASET} {season}: text only, no {', '.join(missing)}")
        return df
    out = fill_from_box(df, *[pl.read_parquet(p) for p in paths])
    print(f"{DATASET} {season}: {df.height} text rows, {out.height} with the game box")
    return out
