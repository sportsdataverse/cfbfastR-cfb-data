"""Interceptions and breakups from the game box (ACC-2026-0621), on real games.

Fixtures and their provenance: tests/fixtures/defensive_box_fill/README.md.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cfb_data_build.defensive_box_fill import (
    _match_names,
    _name_key,
    fill_from_box,
    fill_season,
)

FIX = Path(__file__).parents[1] / "fixtures" / "defensive_box_fill"
WKU, TOLEDO, ILLINOIS = 98, 2649, 356


def _season(season: int) -> list[pl.DataFrame]:
    return [
        pl.read_parquet(FIX / f"{d}_{season}.parquet")
        for d in ("adv_defensive_players", "player_box", "adv_team")
    ]


def _counts(df: pl.DataFrame, team: int, col: str) -> dict[str, int]:
    rows = df.filter(pl.col("def_pos_team_id") == team, pl.col(col) > 0)
    return dict(rows.select("player_name", col).rows())


def test_a_complete_text_game_is_untouched():
    text, box, team = _season(2012)
    assert fill_from_box(text, box, team).equals(text)


def test_the_boxs_players_replace_a_short_text_count():
    text, box, team = _season(2024)
    out = fill_from_box(text, box, team)
    assert out.schema == text.schema
    # "Mathews" in the text is the box's Devonte' Mathews: his own row, now with both
    assert _counts(text, WKU, "interceptions") == {"Mathews": 1}
    assert _counts(out, WKU, "interceptions") == {"Mathews": 2}
    assert _counts(out, TOLEDO, "interceptions") == {
        "Maxen Hook": 1,
        "Emmanuel McNeil-Warren": 1,
    }
    assert text["pass_breakups"].null_count() == text.height
    assert _counts(out, TOLEDO, "pass_breakups") == {
        "Avery Smith": 1,
        "Darius Alexander": 1,
        "Emmanuel McNeil-Warren": 1,
        "Zeke Blake": 1,
    }
    hook = out.filter(pl.col("player_name") == "Maxen Hook").to_dicts()[0]
    assert (hook["interceptions_yards"], hook["fumble_recoveries"]) == (18, 1)
    # nothing else about the players the text had moves
    same = [
        "def_pos_team_id",
        "def_pos_team",
        "player_name",
        "sacks",
        "sacks_yards",
        "fumble_recoveries",
        "week",
    ]
    assert out.head(text.height).select(same).equals(text.select(same))
    # a player the text never named takes the team name, season and week of the game
    new = out.filter(pl.col("player_name") == "Zeke Blake").to_dicts()[0]
    old = text.filter(pl.col("def_pos_team_id") == TOLEDO).to_dicts()[0]
    for c in ("def_pos_team", "season", "week", "game_id"):
        assert new[c] == old[c]
    assert (new["sacks"], new["interceptions"]) == (0, 0)


def test_a_stat_the_box_does_not_chart_stays_null():
    text, box, team = _season(2021)
    out = fill_from_box(text, box, team)
    assert _counts(out, ILLINOIS, "interceptions") == {"Keith Randolph": 1}
    assert out.filter(pl.col("game_id") == 401282219)["interceptions"].null_count() == 0
    assert out["pass_breakups"].null_count() == out.height


def test_filling_twice_changes_nothing_more():
    for season in (2012, 2021, 2024):
        text, box, team = _season(season)
        once = fill_from_box(text, box, team)
        assert fill_from_box(once, box, team).equals(once)


def test_the_box_never_adds_a_game_without_play_by_play():
    text, box, team = _season(2024)
    other = text.with_columns(game_id=pl.lit(1, dtype=pl.Int64))
    out = fill_from_box(other, box, team.clear())
    assert out.equals(other)


@pytest.mark.parametrize(
    ("box_name", "file_names", "found"),
    [  # spellings from the released files
        ("Koby Bretz", ["K.Bretz", "J.Smith"], "K.Bretz"),
        ("Dante Trader Jr.", ["Trader Jr."], "Trader Jr."),
        ("Akayleb Evans", ["EVANS"], "EVANS"),
        ("Kerby Joseph", ["Illin Kerby Joseph"], "Illin Kerby Joseph"),
        # two players with one surname are never merged
        ("Marcus Jones", ["D'Anthony Jones"], "Marcus Jones"),
        ("Miles Scott", ["Xavier Scott"], "Miles Scott"),
        # nor is a player guessed at between two that fit
        ("Tre Smith", ["T.Smith", "Tyler Smith"], "Tre Smith"),
    ],
)
def test_names_match_only_the_same_player(box_name, file_names, found):
    ids = {"game_id": 1, "def_pos_team_id": 2}
    box = pl.DataFrame([{**ids, "player_name": box_name, "interceptions": 1}])
    rows = pl.DataFrame([{**ids, "player_name": n} for n in file_names])
    assert _match_names(box, rows)["player_name"].to_list() == [found]


def test_name_key():
    names = ["D.J. Shaw Jr.", "K.Bretz", "Ja'Marr Smith-Njigba III", "SMITH"]
    keys = pl.DataFrame({"n": names}).select(_name_key(pl.col("n")))["n"].to_list()
    assert keys == ["dj shaw", "k bretz", "jamarr smith njigba", "smith"]


def test_fill_season_reads_the_tree_and_survives_a_missing_box(tmp_path, capsys):
    text, box, team = _season(2024)
    assert fill_season(text, 2024, tmp_path).equals(text)
    assert "text only" in capsys.readouterr().out
    for name, df in (("player_box", box), ("adv_team", team)):
        path = tmp_path / name / "parquet" / f"{name}_2024.parquet"
        path.parent.mkdir(parents=True)
        df.write_parquet(path)
    out = fill_season(text, 2024, tmp_path)
    assert out.equals(fill_from_box(text, box, team))
