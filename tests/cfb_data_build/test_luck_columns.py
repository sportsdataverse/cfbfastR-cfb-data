"""rbsdm.com luck columns on ``team_summaries``: a port of nfl-data's ``rbsdm._luck``.

The names, directions and ``_n`` / ``_rank`` pairs are the NFL table's, so Game on
Paper's college Luck board can read the NFL board's columns. Two halves:

* synthetic frames, every value worked by hand (attribution, nullified plays,
  null-vs-zero, rank direction);
* real college plays, through ``prepare_plays_input``: ``fixtures/luck_pbp_2025.parquet``
  is three 2025 games of ``espn_cfb_pbp`` (401752741, 401752756, 401752781; every
  column as of 2026-12-11, sdv-py 9ee5e25e, the lock's pin; its luck inputs equal the
  local release copy's row for row, which predates 20 of the other columns),
  picked for a muffed punt lost by the receiving team, a blocked field goal ESPN typed
  as a kickoff, and a penalty-nullified try. ``luck_schedule_2025.parquet`` is those
  games' ``espn_cfb_schedule`` rows. ``luck_box_2025.parquet`` is ESPN's own box score
  for them: team ``fumblesLost`` from ``espn_cfb_team_box`` and the ``kicking`` line's
  made/attempted from ``espn_cfb_player_box``. The counts must match it exactly; over
  all of 2025 they match on 94.5% (lost) and 97.5% (attempts) of team-games
  (``tools/luck_match_rate.py``); these three are hand-picked edge cases.

The real half is the guard against counting after the scrimmage filter: the plays
``build_team_summaries`` sees hold no field-goal try and no special-teams fumble, so
counts taken there leave ``luck_opp_fg_pct_def`` null for every team.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from cfb_data_build.summaries_input import (
    LUCK_INPUTS,
    game_luck_counts,
    prepare_plays_input,
)
from cfb_data_build.team_summaries import (
    _clean_rank_columns,
    _luck,
    add_derived_metrics,
)

_FIX = Path(__file__).parent / "fixtures"


def _play(**kw) -> dict:
    base = {
        "game_id": "1",
        "pos_team_id": "10",
        "fumble_vec": 0.0,
        "fumble_lost": False,
        "fumbling_team": None,
        "fg_attempt": False,
        "fg_made": False,
        "fg_team": None,
        "text": "run",
    }
    return base | kw


def _counts(rows: list[dict]) -> dict[tuple[str, str], dict]:
    df = pl.DataFrame(
        rows,
        schema_overrides={"fumbling_team": pl.Int64, "fg_team": pl.Int64},
    )
    out = game_luck_counts(df)
    return {(r["game_id"], r["pos_team_id"]): r for r in out.iter_rows(named=True)}


def test_a_muff_is_the_fumblers_not_the_offenses():
    """A muffed punt is the RECEIVING team's fumble (``fumbling_team``) even though the
    kicking team is on offense; nfl-data files it under ``fumbled_1_team`` the same way."""
    c = _counts(
        [
            _play(fumble_vec=1.0, fumble_lost=False, fumbling_team=10),  # 10 keeps it
            _play(fumbling_team=20, fumble_lost=True, text="punt, muffed"),  # 20 muffs
            _play(fumble_vec=1.0, fumble_lost=True),  # no fumbling_team: the offense
            # a penalty wiped the play out: no fumble at all
            _play(
                fumble_vec=1.0, fumble_lost=True, text="fumbles ... Holding, NO PLAY."
            ),
            # the fumble stood; only the return touchdown after it was wiped out
            _play(
                fumble_vec=1.0,
                fumble_lost=True,
                fumbling_team=10,
                text="fumbles, recovered by USA, return for a TOUCHDOWN nullified by "
                "penalty, PENALTY USA Personal Foul",
            ),
        ]
    )
    assert (c[("1", "10")]["game_fumbles"], c[("1", "10")]["game_fumbles_lost"]) == (
        3,
        2,
    )
    assert (c[("1", "20")]["game_fumbles"], c[("1", "20")]["game_fumbles_lost"]) == (
        1,
        1,
    )


def test_field_goal_tries_belong_to_the_kicker_and_nullified_ones_do_not_count():
    c = _counts(
        [
            _play(fg_attempt=True, fg_made=True, fg_team=10),
            # ESPN typed a blocked try as the opponent's kickoff: fg_team decides
            _play(
                pos_team_id="20", fg_attempt=True, fg_team=10, text="NO GOOD blocked"
            ),
            _play(
                fg_attempt=True,
                fg_team=10,
                text="Field Goal attempt from 42 yards nullified by penalty",
            ),
            _play(fg_attempt=True, fg_team=10, text="GOOD, PENALTY ... NO PLAY."),
            # the note on the play that stood describes the one replaced: still a try
            _play(
                fg_attempt=True,
                fg_team=10,
                text="FG missed (Original Play: Field Goal attempt from 40 yards "
                "nullified by penalty)",
            ),
            # the try stood; only the block's return touchdown was wiped out
            _play(
                fg_attempt=True,
                fg_team=10,
                text="field goal attempt from 47 yards NO GOOD blocked, return 75 yards "
                "for a TOUCHDOWN nullified by penalty, PENALTY WFU Holding",
            ),
        ]
    )
    assert (c[("1", "10")]["game_fg_att"], c[("1", "10")]["game_fg_made"]) == (4, 1)
    assert ("1", "20") not in c


def test_an_older_asset_without_the_columns_gets_no_counts():
    df = pl.DataFrame({"game_id": ["1"], "pos_team_id": ["10"], "fumble_vec": [1.0]})
    assert game_luck_counts(df) is None


def test_a_float_team_id_is_refused_not_stringified():
    """A Float64 id would cast to "10.0" and never join the Utf8 pos_team_id."""
    df = pl.DataFrame([_play(fumble_vec=1.0)]).with_columns(
        fumbling_team=pl.lit(10.0, dtype=pl.Float64)
    )
    with pytest.raises(TypeError, match="fumbling_team"):
        game_luck_counts(df)
    # the same id already stringified from a float
    with pytest.raises(TypeError, match="fumbling_team"):
        game_luck_counts(df.with_columns(fumbling_team=pl.lit("10.0")))


def _team_off(counts: dict[tuple[str, str], tuple[int, int, int, int]]) -> pl.DataFrame:
    """Two plays per team-game (counts repeat per play, as prepare_plays_input attaches them)."""
    games = {g: sorted(t for gg, t in counts if gg == g) for g, _ in counts}
    rows = []
    for (g, t), vals in counts.items():
        opp = next(o for o in games[g] if o != t)
        rows += [
            {"game_id": g, "pos_team_id": t, "def_pos_team_id": opp}
            | dict(zip(LUCK_INPUTS, vals))
        ] * 2
    return pl.DataFrame(rows)


def test_luck_shares_counts_and_rank_directions():
    # (fumbles, lost, fg tries, fg made) per (game, team)
    off = _team_off(
        {
            ("g1", "A"): (2, 1, 3, 2),
            ("g1", "B"): (1, 1, 4, 4),
            ("g2", "A"): (2, 0, 0, 0),
            ("g2", "C"): (0, 0, 2, 1),
        }
    )
    out = {r["pos_team_id"]: r for r in _luck(off).iter_rows(named=True)}
    a, b, c = out["A"], out["B"], out["C"]
    # A kept 3 of its 4 fumbles; recovered 1 of B's 1 (C had none); B made 4/4, C 1/2
    assert (a["fumbles_off"], a["luck_fumble_rec_pct_off"]) == (4, pytest.approx(0.75))
    assert (a["fumbles_forced_def"], a["luck_fumble_rec_pct_def"]) == (1, 1.0)
    assert (a["opp_fg_att_def"], a["luck_opp_fg_pct_def"]) == (6, pytest.approx(5 / 6))
    assert a["luck_fumble_rec_pct_off_n"] == 4 and a["luck_opp_fg_pct_def_n"] == 6
    # B lost its only fumble; against A's 2 fumbles in g1 it took 1
    assert b["luck_fumble_rec_pct_off"] == 0.0
    assert b["luck_fumble_rec_pct_def"] == pytest.approx(0.5)
    # C never fumbled and A never lost one against it: a 0 count is a null share
    assert (c["fumbles_off"], c["luck_fumble_rec_pct_off"]) == (0, None)
    assert (c["fumbles_forced_def"], c["luck_fumble_rec_pct_def"]) == (2, 0.0)
    assert c["luck_opp_fg_pct_def"] is None  # A tried none in g2
    # own recovery and opponent recovery rank high-first; opponents' FG% LOW-first
    assert (a["luck_fumble_rec_pct_off_rank"], b["luck_fumble_rec_pct_off_rank"]) == (
        1.0,
        2.0,
    )
    assert c["luck_fumble_rec_pct_off_rank"] is None
    assert a["luck_fumble_rec_pct_def_rank"] == 1.0
    assert (a["luck_opp_fg_pct_def_rank"], b["luck_opp_fg_pct_def_rank"]) == (2.0, 1.0)
    assert {k: v for k, v in _luck(off).schema.items() if k.endswith("_n")} == {
        "luck_fumble_rec_pct_off_n": pl.Int64,
        "luck_fumble_rec_pct_def_n": pl.Int64,
        "luck_opp_fg_pct_def_n": pl.Int64,
    }


def test_missing_inputs_give_null_columns_not_zeros():
    off = _team_off({("g1", "A"): (1, 0, 1, 1), ("g1", "B"): (0, 0, 0, 0)}).drop(
        *LUCK_INPUTS
    )
    out = _luck(off)
    assert out.height == 2
    assert out["fumbles_off"].null_count() == 2
    assert out["luck_opp_fg_pct_def"].null_count() == 2


# --- real college plays ---------------------------------------------------------

#: the luck columns Game on Paper's Luck board reads (astro/src/utils/constants.ts)
_GOP_LUCK = (
    "luck_fumble_rec_pct_off",
    "luck_fumble_rec_pct_def",
    "luck_opp_fg_pct_def",
)


@pytest.fixture(scope="module")
def real_plays() -> pl.DataFrame:
    pbp = pl.read_parquet(_FIX / "luck_pbp_2025.parquet")
    schedule = pl.read_parquet(_FIX / "luck_schedule_2025.parquet")
    return prepare_plays_input(pbp, schedule, 2025)


def test_real_counts_equal_espns_box_on_every_team_game():
    """All six team-games, FBS-vs-FCS 401752781 too (``prepare_plays_input`` drops it)."""
    box = pl.read_parquet(_FIX / "luck_box_2025.parquet")
    pbp = pl.read_parquet(_FIX / "luck_pbp_2025.parquet")
    ours = game_luck_counts(
        pbp.with_columns(pl.col("game_id", "pos_team_id").cast(pl.Utf8))
    ).rename({"pos_team_id": "team_id"})
    j = box.join(ours, on=["game_id", "team_id"], how="left", validate="1:1")
    j = j.with_columns(pl.col(c).fill_null(0) for c in LUCK_INPUTS)
    assert j.height == box.height == 6
    assert j["game_fumbles_lost"].to_list() == j["box_fumbles_lost"].to_list()
    assert j["game_fg_att"].to_list() == j["box_fg_att"].to_list()
    assert j["game_fg_made"].to_list() == j["box_fg_made"].to_list()


def test_real_plays_carry_every_plays_counts_not_the_scrimmage_rows(real_plays):
    """Counted before the scrimmage filter: each team-game's counts equal ESPN's box."""
    box = pl.read_parquet(_FIX / "luck_box_2025.parquet")
    # field-goal tries never survive into the plays the builder sees
    assert real_plays.filter(pl.col("fg_attempt").fill_null(False)).height == 0
    ours = real_plays.unique(["game_id", "pos_team_id"]).select(
        "game_id", team_id="pos_team_id", *LUCK_INPUTS
    )
    assert ours.schema["team_id"] == box.schema["team_id"] == pl.Utf8
    j = box.join(ours, on=["game_id", "team_id"], how="inner", validate="1:1")
    assert j.height == 4, j  # the two FBS-vs-FBS games; 401752781 is FBS-vs-FCS
    assert j["game_fumbles_lost"].to_list() == j["box_fumbles_lost"].to_list()
    assert j["game_fg_att"].to_list() == j["box_fg_att"].to_list()
    assert j["game_fg_made"].to_list() == j["box_fg_made"].to_list()
    assert j["game_fg_att"].sum() > 0
    # the muffed punt in 401752756 is the receiving team's (2579): 3 fumbles there;
    # a posteam grouping (nfl-data before #112) would file it under the kicker (145)
    by_team = {(r["game_id"], r["team_id"]): r for r in j.iter_rows(named=True)}
    assert by_team[("401752756", "2579")]["game_fumbles"] == 3
    assert by_team[("401752756", "145")]["game_fumbles"] == 1


def test_real_luck_columns_are_filled_and_named_for_the_board(real_plays):
    out = _clean_rank_columns(_luck(add_derived_metrics(real_plays)))
    for c in _GOP_LUCK:
        assert {c, f"{c}_rank", f"{c}_n"} <= set(out.columns), c
    rows = {r["pos_team_id"]: r for r in out.iter_rows(named=True)}
    # 2579 kept 2 of its 3 (the muff was lost); 145 made 3 of 3 against it
    assert rows["2579"]["luck_fumble_rec_pct_off"] == pytest.approx(2 / 3)
    assert rows["2579"]["luck_fumble_rec_pct_off_n"] == 3
    assert rows["2579"]["luck_opp_fg_pct_def"] == 1.0
    assert rows["2579"]["opp_fg_att_def"] == 3
    # 145 took 1 of 2579's 3; 57's opponent (344) made 0 of 1
    assert rows["145"]["luck_fumble_rec_pct_def"] == pytest.approx(1 / 3)
    assert rows["57"]["luck_opp_fg_pct_def"] == 0.0
    # not degenerate: every team with an opponent try has a share, and they differ
    assert out["luck_opp_fg_pct_def"].drop_nulls().n_unique() > 1


@pytest.mark.integration
def test_a_real_season_fills_the_luck_columns():
    """2025 end to end from the releases (network): non-null and spread across teams."""
    from sportsdataverse.cfb import load_cfb_pbp, load_cfb_schedule

    plays = prepare_plays_input(
        load_cfb_pbp(seasons=[2025]), load_cfb_schedule(seasons=[2025]), 2025
    )
    out = _luck(add_derived_metrics(plays))
    assert out.height > 120
    for c in _GOP_LUCK:
        assert out[c].null_count() <= 3, c
        assert out[c].std() > 0.05, c
