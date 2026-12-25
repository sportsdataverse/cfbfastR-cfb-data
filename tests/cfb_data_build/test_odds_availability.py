"""ACC-2026-0112: the odds availability flags are a never-null Boolean on every output.

Built on the committed real game ``final_401628455.json`` (2024 wk 1, OSU -48.5 / 55.5). Its total
is a market one: ESPN BET's core-odds item in ``betting.odds_full`` carries ``overUnder`` 55.5, the
value the processor's default also takes, so only the raw payload tells the two apart.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import polars as pl
import pytest

from betting.build_odds_consensus import build
from cfb_data_build.pbp import build_pbp_frame
from cfb_data_build.reshapers import reshape_betting

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def game() -> dict:
    return json.loads((FIX / "final_401628455.json").read_text(encoding="utf-8"))


def _betting_flag(game: dict, edit=None) -> pl.Series:
    g = copy.deepcopy(game)
    (edit or (lambda b: None))(g["betting"])
    out = reshape_betting(g)["over_under_available"]
    assert out.dtype == pl.Boolean and out.null_count() == 0
    return out


def test_a_market_total_in_the_raw_core_odds_is_available(game):
    assert _betting_flag(game).to_list() == [True]


def test_no_raw_total_means_the_default(game):
    assert _betting_flag(game, lambda b: b.update(odds_full={})).to_list() == [False]


def test_a_non_default_total_without_raw_odds_is_a_market_one(game):
    """322590152's aux: a 51.0 total from the core odds endpoint, whose items were not banked."""
    assert _betting_flag(game, lambda b: b.update(odds_full={}, over_under=51.0)).to_list() == [True]
    assert _betting_flag(game, lambda b: b.update(odds_full={}, over_under=55.0)).to_list() == [False]


def test_a_stringified_total_is_read(game):
    """322430041's aux stores its total as "[47.]" (8,306 banked auxes do): read as 47.0, a market
    total, as cfb-raw's _odds_scalar reads it; the default "[55.5]" without raw odds is not one."""
    g = copy.deepcopy(game)
    g["betting"].update(odds_full={}, over_under="[47.]", game_spread="[-7.5]", home_team_spread="[-7.5]")
    row = reshape_betting(g).row(0, named=True)
    assert (row["over_under"], row["game_spread"], row["home_team_spread"]) == (47.0, -7.5, -7.5)
    assert row["over_under_available"] is True
    assert _betting_flag(game, lambda b: b.update(odds_full={}, over_under="[55.5]")).to_list() == [False]


def test_zero_and_minus_one_are_no_total(game):
    """401249011's aux holds 0 and 400935255's -1: no provider quoted a total."""
    for total in (0.0, -1.0, "[0.]"):
        g = copy.deepcopy(game)
        g["betting"].update(over_under=total, over_under_available=True)
        row = reshape_betting(g).row(0, named=True)
        assert (row["over_under"], row["over_under_available"]) == (None, False)


def test_a_default_line_keeps_its_opposite_signs(game):
    """The processor's default is 2.5 with a home favorite: nobody quoted it, nothing to fix."""
    g = copy.deepcopy(game)
    line = {"game_spread": 2.5, "home_team_spread": -2.5, "home_favorite": True}
    g["betting"].update(line, game_spread_available=False)
    row = reshape_betting(g).row(0, named=True)
    assert {c: row[c] for c in line} == line


def test_the_persisted_flag_wins(game):
    assert _betting_flag(
        game, lambda b: b.update(over_under_available=False)
    ).to_list() == [False]
    assert _betting_flag(
        game, lambda b: b.update(odds_full={}, over_under_available=True)
    ).to_list() == [True]


def test_a_null_total_is_never_available(game):
    assert _betting_flag(
        game, lambda b: b.update(over_under=None, over_under_available=True)
    ).to_list() == [False]


def test_a_pickcenter_total_counts(game):
    pick = [{"provider": {"id": "58"}, "spread": -48.5, "overUnder": 55.5}]
    assert _betting_flag(
        game, lambda b: b.update(odds_full={}, pickcenter=pick)
    ).to_list() == [True]


def test_pbp_flags_are_boolean_even_when_null_on_every_play(game):
    """A rev-23 ``final.json`` (the published rebuild) carries ``overUnderAvailable: null`` on every play
    (the fixture predates the key, so it is set the same way here). The column is still Boolean, so a
    season of such games no longer publishes ``overUnderAvailable`` as type null."""
    game = copy.deepcopy(game)
    for play in game["plays"]:
        play["overUnderAvailable"] = None
    frame = build_pbp_frame(game)
    assert frame["overUnderAvailable"].null_count() == frame.height
    assert frame.schema["overUnderAvailable"] == pl.Boolean
    assert frame.schema["gameSpreadAvailable"] == pl.Boolean


def test_consensus_flags_its_filled_totals(tmp_path, monkeypatch):
    """A consensus row with no totals market gets the 55.5 fill and ``overUnderAvailable`` False."""
    import betting.build_odds_consensus as mod

    cons = pl.DataFrame(
        {
            "game_id": [401628455, 401628456],
            "home_spread": [48.5, -3.0],
            "over_under": [55.5, None],
        }
    )
    monkeypatch.setattr(mod, "load_consensus_spreads", lambda _: cons)
    monkeypatch.setattr(mod, "OUT", tmp_path / "odds_consensus.parquet")
    (tmp_path / "cfb_line_odds.parquet").touch()  # the input guard only needs it to exist
    monkeypatch.setattr(mod, "ODDS", tmp_path / "cfb_line_odds.parquet")
    summary = build()
    out = pl.read_parquet(tmp_path / "odds_consensus.parquet").sort("game_id")
    assert out["overUnder"].to_list() == [55.5, 55.5]
    assert out["overUnderAvailable"].to_list() == [True, False]
    assert summary["total_filled"] == 1


def test_core_quote_release_columns(game):
    # Replay of final_401628455.json betting.odds_full through sportsdataverse-py
    # beda69f59ba and cfb_raw_scrape.capture_betting, projected to scalar fields.
    replay = json.loads((FIX / "core_401628455.json").read_text())
    cols = ["odds_provider", "odds_line_type"]
    row = reshape_betting(replay)
    assert row.select(cols).row(0) == ("ESPN BET", "close")
    assert row["game_spread"].item() == -48.5
    legacy = reshape_betting(game).select(cols)
    assert legacy.dtypes == [pl.String, pl.String]
    assert legacy.row(0) == (None, None)
