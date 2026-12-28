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
* ``acc0340_flagged_kicks.parquet``: the scoring-flag and scoreboard columns around five kicks
  flagged good, from ``play_by_play_2005``, ``_2009``, ``_2011`` and ``_2021``, with the drive
  and home ids named as in the summaries input.
* ``acc0340_ranks_2025.parquet``: ``team_id`` and two tied metrics with their released
  ``_rank`` from ``espn_cfb_team_summaries`` ``cfb_team_summaries_2025`` (2026-12-15T03:33Z),
  still on the average method: 70 and 54 x.5 ranks.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import polars as pl
import pytest
from cfb_data_build import summaries_input, team_summaries
from sportsdataverse.football.drive_points import DRIVE_RESULT_POINTS, with_drive_points
from cfb_data_build.summaries_input import prepare_plays_input
from cfb_data_build.team_summaries import (
    _build_schools,
    _drive_owners,
    _pct,
    _rank,
    _summarize_drives,
    add_derived_metrics,
)

_FIX = Path(__file__).parent / "fixtures"


def _plays(season: int) -> pl.DataFrame:
    return add_derived_metrics(
        prepare_plays_input(
            pl.read_parquet(_FIX / f"acc0340_pbp_{season}.parquet"),
            pl.read_parquet(_FIX / f"acc0340_schedule_{season}.parquet"),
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


def _label(result: pl.Expr) -> pl.Expr:
    return result.replace_strict(DRIVE_RESULT_POINTS, default=0.0)


def _drive_table(plays: pl.DataFrame) -> pl.DataFrame:
    p = plays.join(_drive_owners(plays), on="drive_id", how="left").filter(
        pl.col("drive_id").is_not_null()
    )
    own = p.filter(pl.col("pos_team_id") == pl.col("_drive_owner"))
    return own.group_by("drive_id").agg(
        res=pl.col("drive.result").first(),
        new=pl.col("drive_pts").first(),
        old=_label(pl.col("drive.result").first()),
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


def test_the_published_drive_columns_move_only_for_those_drives():
    """Through ``_summarize_drives``, the path ``build_team_summaries`` publishes."""
    plays = _plays(2025)
    owner = dict(
        _drive_owners(plays)
        .filter(pl.col("drive_id").is_in(["40175722411", "40175452311", "4017572249"]))
        .iter_rows()
    )
    new = _summarize_drives(plays).sort("pos_team_id")
    old = _summarize_drives(
        plays.with_columns(drive_pts=_label(pl.col("drive.result")))
    ).sort("pos_team_id")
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


@pytest.mark.parametrize(
    ("fixture", "drive", "team", "points"),
    [
        # Georgia-Tennessee 2018: Fromm sacked, Nauta recovers in the end zone; the
        # release flags it a DEFENSIVE score, the play type is the offense's
        ("acc0340_own_recovery_td_2018", "4010122952", "61", 7.0),
        ("acc0340_blocked_fg_td_2010", "30247200619", "2006", 0.0),
    ],
)
def test_a_fumble_or_kick_touchdown_goes_to_the_team_that_scored(
    fixture, drive, team, points
):
    g = pl.read_parquet(_FIX / f"{fixture}.parquet").with_columns(
        pl.col("pos_team_id").cast(pl.Utf8)
    )
    rows = with_drive_points(g, team="pos_team_id").filter(
        (pl.col("drive.id") == drive) & (pl.col("pos_team_id") == team)
    )
    assert rows.height and rows["drive_pts"].unique().to_list() == [points]


@pytest.mark.parametrize(
    ("drive", "points"),
    [
        # Toledo 2011: a good kick on a drive labeled PUNT, beside a board that dips
        ("31259264912", 3.0),
        # Kansas State 2021, labeled FG: the board beside it shows no 3 for Kansas State
        ("40128793026", 3.0),
        # BYU 2021, labeled END OF HALF: both scores rose, BYU's by this kick
        ("4013099124", 3.0),
        # Nevada 2005, labeled FG MISSED: Nevada's score never rose by it
        ("25260244011", 0.0),
        # Houston 2009, labeled TURNOVER ON DOWNS: a second copy of drive 29276263804's kick
        ("29276263806", 0.0),
    ],
)
def test_a_flagged_kick_the_board_and_the_label_both_deny_scores_nothing(drive, points):
    g = pl.read_parquet(_FIX / "acc0340_flagged_kicks.parquet")
    rows = with_drive_points(g, drive="drive_id", team="pos_team_id").filter(
        (pl.col("drive_id") == drive) & (pl.col("fg_made") == True)  # noqa: E712
    )
    assert rows.height and rows["drive_pts"].unique().to_list() == [points]


def test_the_summaries_input_reads_the_scoreboard(caplog):
    """The schedule join renames the home id; a blind check would let wrong play flags stand."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert "drive_pts" in _plays(2025).columns
    assert "play flags are not checked" not in caplog.text
    # nor is it cut to snaps before the drive points are read
    assert "no special-teams rows" not in caplog.text
    assert all("no special-teams rows" not in str(w.message) for w in caught)


def test_both_summary_paths_use_the_package_drive_rule():
    assert summaries_input.with_drive_points is with_drive_points
    assert team_summaries.with_drive_points is with_drive_points
