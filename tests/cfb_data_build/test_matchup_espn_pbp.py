"""The older plays in the R release's columns, on real games both releases have.

``fixtures/matchup/espn_as_cfbfastr_*``: two games of 2015 as ``espn_cfb_pbp`` and
``cfbfastR_cfb_pbp`` have them, one of 2010, which only the first has, and three drives of 2004 to 2011.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cfb_data_build import matchup_build
from cfb_data_build.matchup_espn_pbp import as_cfbfastr_plays

FIX = Path(__file__).parent / "fixtures" / "matchup"


@pytest.fixture(scope="module")
def adapted() -> pl.DataFrame:
    return as_cfbfastr_plays(
        pl.read_parquet(FIX / "espn_as_cfbfastr_plays.parquet"),
        pl.read_parquet(FIX / "espn_as_cfbfastr_games.parquet"),
    )


@pytest.fixture(scope="module")
def both(adapted) -> pl.DataFrame:
    r = pl.read_parquet(FIX / "espn_as_cfbfastr_2015_r.parquet").unique(["game_id", "id_play"], keep="first")
    both = r.join(adapted, on=["game_id", "id_play"], suffix="_ours").filter((pl.col("rush") == 1) | (pl.col("pass") == 1))
    assert both.height > 250 and both["game_id"].n_unique() == 2
    return both


@pytest.mark.parametrize(
    "column",
    """home away pos_team def_pos_team offense_play defense_play play_type rush pass sack fumble_vec period half
    down distance yards_to_goal Goal_To_Go rz_play TimeSecsRem adj_TimeSecsRem start_date
    drive_result penalty_detail success""".split(),
)
def test_a_play_reads_as_the_r_release_has_it(both, column):
    ours, theirs = (both[c].cast(pl.Utf8) if both[c].dtype == pl.Utf8 else both[c].cast(pl.Float64) for c in (f"{column}_ours", column))
    assert ours.eq_missing(theirs).mean() >= 0.98


@pytest.fixture(scope="module")
def scored_right(both) -> pl.DataFrame:
    """Without 400787302, where the R release has the score at 16-1 when it was 7-0."""
    return both.filter(pl.col("game_id") != 400787302)


def test_the_margin_is_the_r_releases_where_its_score_is_right(scored_right):
    assert (scored_right["score_diff"] == scored_right["score_diff_ours"]).mean() >= 0.98


@pytest.mark.parametrize("column", ["wp_before", "wp_after", "ep_before", "EPA"])
def test_the_model_columns_are_the_same_models(scored_right, column):
    assert scored_right.select(pl.corr(column, f"{column}_ours")).item() > 0.98


def test_ppa_marks_the_same_plays(adapted):
    # the averages are over the plays CFBD gives a ppa, not over kicks, penalties and timeouts
    r = pl.read_parquet(FIX / "espn_as_cfbfastr_2015_r.parquet").unique(["game_id", "id_play"], keep="first")
    every = r.join(adapted, on=["game_id", "id_play"], suffix="_ours")
    assert every["ppa_ours"].null_count() > 60 and every["ppa_ours"].count() > 250
    assert (every["ppa"].is_null() == every["ppa_ours"].is_null()).mean() > 0.98


def test_a_kickoff_is_the_kicking_teams_play(adapted):
    kicks = adapted.filter(pl.col("play_type").str.starts_with("Kickoff"))
    assert kicks.height > 20
    assert (kicks["offense_play"] == kicks["def_pos_team"]).all() and (kicks["defense_play"] == kicks["pos_team"]).all()


def test_an_older_drive_has_its_points(adapted):
    old = adapted.filter(pl.col("start_date").str.starts_with("2010"))
    scored = dict(old.select("drive_result", "new_drive_pts").unique().iter_rows())
    assert scored["RUSHING TD"] == scored["PASSING TD"] == 7 and scored["FG GOOD"] == 3 and scored["PUNT"] == 0
    assert old.select(pl.col("pos_team_timeouts", "def_pos_team_timeouts").is_between(0, 3).all()).row(0) == (True, True)


def test_a_score_counts_when_the_drives_label_misses_it():
    """Three real drives: 2004's own word for a field goal, one that ended a half, and one with no result."""
    drives = pl.read_parquet(FIX / "espn_as_cfbfastr_drives.parquet")
    games = drives.select("game_id", home_id="homeTeamId", away_id="awayTeamId").unique().with_columns(
        start_date=pl.lit("2004-09-04T23:00Z"), home_team=pl.lit("Home"), away_team=pl.lit("Away")
    )
    points = as_cfbfastr_plays(drives, games).group_by("drive_result").agg(pl.col("new_drive_pts").unique())
    assert dict(points.iter_rows()) == {"MADE FG": [3], "END OF HALF": [3], "NOT PROVIDED": [7]}


def test_the_season_picks_the_release(monkeypatch):
    plays = pl.read_parquet(FIX / "espn_as_cfbfastr_plays.parquet")
    games = pl.read_parquet(FIX / "espn_as_cfbfastr_games.parquet")
    r = pl.read_parquet(FIX / "espn_as_cfbfastr_2015_r.parquet").with_columns(season=2015, week=1)
    asked = []
    monkeypatch.setattr("sportsdataverse.cfb.load_cfb_pbp", lambda s: asked.append(("espn", *s)) or plays)
    monkeypatch.setattr("sportsdataverse.cfb.load_cfb_pbp_r", lambda s: asked.append(("r", *s)) or r)
    assert matchup_build.load_pbp(2013, games)["game_id"].n_unique() == 3
    assert matchup_build.load_pbp(2014, games)["game_id"].n_unique() == 2
    assert asked == [("espn", 2013), ("r", 2014)]
