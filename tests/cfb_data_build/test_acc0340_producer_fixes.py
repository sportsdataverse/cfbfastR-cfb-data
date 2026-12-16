"""ACC-2026-0340 producer fixes on real release rows (C12 conference, C13 min ranks, C14/C15 drive points).

Fixtures (``fixtures/acc0340_*``), cut 2026-12-15 from the sportsdataverse-data releases:

* ``acc0340_pbp_2022.parquet``: every column of ``espn_cfb_pbp`` ``play_by_play_2022``
  (asset updated 2026-12-14T12:29Z) for game 401403867, Florida State vs LSU at the
  Superdome. The pbp lists LSU (99) as home, the schedule Florida State (52).
  ``acc0340_schedule_2022.parquet`` is its ``cfb_schedules_2022`` row (2026-10-28T09:08Z).
* ``acc0340_pbp_2025.parquet``: every column of ``play_by_play_2025`` (2026-12-14T10:44Z)
  for games 401757224 and 401754523, with their ``cfb_schedules_2025`` rows
  (2026-10-27T21:08Z) in ``acc0340_schedule_2025.parquet``. Drive 40175722411 is ESPN
  "TD" whose touchdown is an interception return by the defense; drive 40175452311 is
  "END OF HALF" over a made field goal.
* ``acc0340_own_recovery_td_2018.parquet``: the scoring-flag columns of ``play_by_play_2018``
  (2026-12-14) for game 401012295, Georgia vs Tennessee.
* ``acc0340_blocked_fg_td_2010.parquet``: the same columns of ``play_by_play_2010`` for drive
  30247200619, Akron's field goal run back for a touchdown and typed "Field Goal Good".
* ``acc0340_merged_drive_{pbp,schedule}_2025.parquet``: game 401757277, Liberty-UTEP 2025, from the
  same releases and columns as the 2025 pair above.
* ``acc0340_ranks_2025.parquet``: ``team_id`` and two tied metrics with their released
  ``_rank`` from ``espn_cfb_team_summaries`` ``cfb_team_summaries_2025`` (2026-12-15T03:33Z),
  still on the average method: 70 and 54 x.5 ranks.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from cfb_data_build.summaries_input import drive_scoring, prepare_plays_input
from cfb_data_build.team_summaries import (
    _build_schools,
    _drive_owners,
    _drive_points,
    _pct,
    _rank,
    _summarize_drives,
    add_derived_metrics,
)

_FIX = Path(__file__).parent / "fixtures"
_FLAGS = ["drive_off_td", "drive_fg_made"]


def _plays(season: int, kind: str = "acc0340") -> pl.DataFrame:
    return add_derived_metrics(
        prepare_plays_input(
            pl.read_parquet(_FIX / f"{kind}_pbp_{season}.parquet"),
            pl.read_parquet(_FIX / f"{kind}_schedule_{season}.parquet"),
            season,
        )
    )


# --- C12: a neutral site must not hand a team its opponent's conference -------------


def test_neutral_site_conference_is_each_teams_own():
    # cfb_groups rows for the two teams (only fbs_class reads them)
    groups = pl.DataFrame(
        {
            "season": [2022, 2022],
            "team_id": ["52", "99"],
            "team_id_source": ["espn", "espn"],
            "subdivision_id": ["cfb:fbs", "cfb:fbs"],
            "conference_id": ["cfb:acc", "cfb:sec"],
        }
    )
    schools = _build_schools(_plays(2022), 2022, groups)
    got = dict(zip(schools["pos_team_id"], schools["pos_team_conference"]))
    # published before the fix: Florida State "SEC", LSU "ACC"
    assert got == {"52": "ACC", "99": "SEC"}
    divisions = dict(zip(schools["pos_team_id"], schools["pos_team_division"]))
    assert divisions == {"52": "fbs", "99": "fbs"}


def test_a_pbp_team_missing_from_the_schedule_pair_raises():
    # the real 2022 game with LSU's schedule id replaced: a stale schedule must
    # fail loudly, not null the division and drop the game at the FBS filter
    sched = pl.read_parquet(_FIX / "acc0340_schedule_2022.parquet").with_columns(
        away_id=pl.lit(2509, dtype=pl.Int64)
    )
    pbp = pl.read_parquet(_FIX / "acc0340_pbp_2022.parquet")
    with pytest.raises(ValueError, match="not in the schedule's pair"):
        prepare_plays_input(pbp, sched, 2022)


# --- C14 / C15: every drive is scored from its plays, not ESPN's drive.result -----------


def _drive_table(plays: pl.DataFrame) -> pl.DataFrame:
    p = plays.join(_drive_owners(plays), on="drive_id", how="left").filter(
        pl.col("drive_id").is_not_null()
    )
    own = p.filter(pl.col("pos_team_id") == pl.col("_drive_owner"))
    return own.group_by("drive_id").agg(
        res=pl.col("drive.result").first(),
        new=_drive_points(own),
        old=_drive_points(own.drop(_FLAGS)),
    )


@pytest.fixture(scope="module")
def drives_2025() -> pl.DataFrame:
    return _drive_table(_plays(2025))


def test_a_defensive_touchdown_is_not_the_offenses_drive_points(drives_2025):
    row = drives_2025.filter(pl.col("drive_id") == "40175722411").row(0, named=True)
    # the label alone gave the team that threw the pick-six 7
    assert (row["res"], row["old"], row["new"]) == ("TD", 7.0, 0.0)


def test_a_field_goal_under_a_clock_label_scores_three(drives_2025):
    row = drives_2025.filter(pl.col("drive_id") == "40175452311").row(0, named=True)
    assert (row["res"], row["old"], row["new"]) == ("END OF HALF", 0.0, 3.0)


def test_an_own_fumble_recovered_for_a_touchdown_is_the_offenses():
    # Georgia-Tennessee 2018, drive 4010122952 ("TD"): Fromm sacked, Nauta recovers in
    # the end zone. The release flags it a DEFENSIVE score; the play type is the
    # offense's, so the drive keeps its 7 (10 such plays 2004-2026)
    g = pl.read_parquet(_FIX / "acc0340_own_recovery_td_2018.parquet").with_columns(
        pl.col("drive.id").alias("drive_id"), pl.col("pos_team_id").cast(pl.Utf8)
    )
    row = drive_scoring(g).filter(
        (pl.col("drive_id") == "4010122952") & (pl.col("pos_team_id") == "61")
    )
    assert row["drive_off_td"].to_list() == [True]


def test_a_blocked_kick_returned_for_a_touchdown_is_not_the_kicking_teams():
    g = pl.read_parquet(_FIX / "acc0340_blocked_fg_td_2010.parquet").with_columns(
        pl.col("drive.id").alias("drive_id")
    )
    assert g.filter(pl.col("fg_made") & pl.col("td_play")).height == 1
    scored = drive_scoring(g)
    assert not scored["drive_off_td"].any() and not scored["drive_fg_made"].any()


def test_a_pbp_without_the_scoring_flags_scores_from_the_label():
    g = pl.read_parquet(_FIX / "acc0340_own_recovery_td_2018.parquet").with_columns(
        pl.col("drive.id").alias("drive_id")
    )
    assert drive_scoring(g.drop("fg_made")) is None


def test_a_drive_with_no_label_scores_from_its_plays():
    # 12 drives in the 2006-2012 releases carry a null drive.result
    plays = _plays(2025).with_columns(
        pl.when(pl.col("drive_id") == "40175452311")
        .then(None)
        .otherwise(pl.col("drive.result"))
        .alias("drive.result")
    )
    row = (
        _drive_table(plays)
        .filter(pl.col("drive_id") == "40175452311")
        .row(0, named=True)
    )
    assert (row["res"], row["old"], row["new"]) == (None, 0.0, 3.0)


def test_a_touchdown_label_over_a_field_goal_scores_three(drives_2025):
    # UNLV-Sam Houston 2025: ESPN headed UNLV's field-goal drive "TD"
    row = drives_2025.filter(pl.col("drive_id") == "4017572249").row(0, named=True)
    assert (row["res"], row["old"], row["new"]) == ("TD", 7.0, 3.0)


def test_every_other_drive_scores_what_its_label_said(drives_2025):
    moved = drives_2025.filter(pl.col("new") != pl.col("old"))
    assert sorted(moved["drive_id"]) == ["40175452311", "40175722411", "4017572249"]
    # and the ordinary scores are still on the board
    assert drives_2025.filter(pl.col("res") == "TD")["new"].sum() > 0
    assert drives_2025.filter(pl.col("res") == "FG")["new"].min() == 3.0


def test_a_possession_merged_into_the_other_teams_drive_id_counts_as_a_drive():
    """Liberty kicked field goals in drive ids ESPN filed under UTEP ("INT", "PUNT")."""
    plays = _plays(2025, "acc0340_merged_drive")
    cols = ["pts_per_drive_off", "pts_per_drive_n_off"]
    new = {
        r[0]: r[1:]
        for r in _summarize_drives(plays).select("pos_team_id", *cols).iter_rows()
    }
    old = {
        r[0]: r[1:]
        for r in _summarize_drives(plays.drop(_FLAGS))
        .select("pos_team_id", *cols)
        .iter_rows()
    }
    liberty, utep = "2335", "2638"
    assert old[liberty] == (pytest.approx(13 / 9), 9)
    # 6 more points on 3 more drives: the two field goals and a scoreless possession
    assert new[liberty] == (pytest.approx(19 / 12), 12)
    # UTEP's scoreless possession inside a Liberty drive id counts against it too
    assert (old[utep][1], new[utep][1]) == (12, 13)


def test_the_published_drive_columns_move_only_for_those_drives():
    """Through ``_summarize_drives``, the path ``build_team_summaries`` publishes."""
    plays = _plays(2025)
    owner = dict(
        _drive_owners(plays)
        .filter(pl.col("drive_id").is_in(["40175722411", "40175452311", "4017572249"]))
        .iter_rows()
    )
    new = _summarize_drives(plays).sort("pos_team_id")
    old = _summarize_drives(plays.drop(_FLAGS)).sort("pos_team_id")
    assert new["pos_team_id"].to_list() == old["pos_team_id"].to_list()
    delta = {
        r["pos_team_id"]: r
        for r in new.select(
            "pos_team_id",
            *[
                (pl.col(c) - old[c]).alias(c)
                for c in ("pts_per_drive_off", "pts_per_drive_def")
            ],
        )
        .filter((pl.col("pts_per_drive_off") != 0) | (pl.col("pts_per_drive_def") != 0))
        .iter_rows(named=True)
    }
    pick_six, fg, td_label_fg = (
        owner["40175722411"],
        owner["40175452311"],
        owner["4017572249"],
    )
    # 7 taken back from the offense that threw the pick-six, 4 from UNLV's "TD"
    # field goal; 3 given to TCU's kick under "END OF HALF"
    assert delta[pick_six]["pts_per_drive_off"] < 0
    assert delta[td_label_fg]["pts_per_drive_off"] < 0
    assert delta[fg]["pts_per_drive_off"] > 0
    # ...and the same points on the other side of each game: two games, four teams
    assert len(delta) == 4
    assert sum(r["pts_per_drive_def"] < 0 for r in delta.values()) == 2
    assert sum(r["pts_per_drive_def"] > 0 for r in delta.values()) == 1


# --- C13: `_rank` ties share the best place; the percentile keeps the mid-rank ---------


@pytest.mark.parametrize(
    "metric,descending", [("turnovers_off", False), ("drivesgame_off", True)]
)
def test_rank_ties_take_the_min_rank(metric, descending):
    t = pl.read_parquet(_FIX / "acc0340_ranks_2025.parquet")
    released = t[f"{metric}_rank"]
    assert (released % 1 != 0).any(), "the fixture must hold ties"
    out = t.select(metric, _rank(metric, descending=descending).alias(f"{metric}_rank"))
    # same order as the release, ties at the best place: no x.5 left
    assert (
        out[f"{metric}_rank"].to_list()
        == released.rank("min").cast(pl.Float64).to_list()
    )
    assert (out[f"{metric}_rank"] % 1 == 0).all()
    # the percentile beside it is unchanged: still read at the released mid-rank
    n = t[metric].is_not_null().sum()
    want = (100 * (n + 1 - released) / (n + 1)).to_list()
    assert out.select(_pct(metric).alias("p"))["p"].to_list() == pytest.approx(want)
