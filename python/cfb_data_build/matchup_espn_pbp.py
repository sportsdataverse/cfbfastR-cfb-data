"""The ``espn_cfb_pbp`` release in the columns the matchup units read, for seasons before 2014.

``cfbfastR_cfb_pbp`` starts in 2014. This repo's own play-by-play goes back to 2004 and is
scored with the same models, so the matchup features of 2004 to 2013 are built from it. Only the
columns the units read are here, under the names and with the meaning they have in the R release.

Teams are matched by id and named as CFBD's ``/games`` names them, so the plays and the schedule
share one spelling. ``position_rush`` is null before 2014, when ESPN names no positions; the one
flag that reads it then has no say in WEPA.
"""

from __future__ import annotations

import polars as pl

#: the plays CFBD gives a ``ppa``; the matchup EPA averages are over these alone
_SCORED_PLAY = (pl.col("rush") == True) | (pl.col("pass") == True) | (pl.col("type.text") == "Field Goal Good")  # noqa: E712
#: a drive that ended in the offense's touchdown or field goal, in ESPN's words
_TOUCHDOWN = ("TD", "PASSING TD", "RUSHING TD", "PASSING TOUCHDOWN", "RUSHING TOUCHDOWN", "TOUCHDOWN")
_FIELD_GOAL = ("FG", "FG GOOD", "FIELD GOAL", "MADE FG")  # the last is 2004's
#: the same two on the drive's plays, for the drives whose label misses them ("NOT PROVIDED", "END OF HALF")
_TOUCHDOWN_PLAY = ("Passing Touchdown", "Rushing Touchdown", "Fumble Recovery (Own) Touchdown")
_FLAGS = ("rush", "pass", "sack", "fumble_vec")
_SOURCE = [
    "id",
    "game_id",
    "season",
    "week",
    "game_play_number",
    "type.text",
    "penalty_detail",
    *_FLAGS,
    "period",
    "half",
    "homeTeamId",
    "awayTeamId",
    "pos_team_id",
    "def_pos_team_id",
    "pos_team_score",
    "def_pos_team_score",
    "kickoff_play",
    "start.down",
    "start.distance",
    "start.yardsToEndzone",
    "start.TimeSecsRem",
    "start.adj_TimeSecsRem",
    "start.posTeamTimeouts",
    "start.defPosTeamTimeouts",
    "clock.minutes",
    "clock.seconds",
    "EPA",
    "EP_start",
    "success_yards",
    "wp_before_naive",
    "wp_after_naive",
    "rusher_player_position",
    "drive.id",
    "drive.result",
]


def as_cfbfastr_plays(pbp: pl.DataFrame, games: pl.DataFrame) -> pl.DataFrame:
    """``pbp`` (one season of ``espn_cfb_pbp``) renamed to the R release's columns (pure).

    ``games`` is :func:`cfb_data_build.matchup_build.tidy_cfbd_games`; a game it lacks is dropped,
    since the units read the schedule from it.
    """
    c = pl.col
    names = games.select("game_id", "start_date", "home_id", "home_team", "away_id", "away_team")
    df = pbp.join(names, on="game_id", how="inner", maintain_order="left")
    has_ball = c("pos_team_id") == c("home_id")
    drive = ["game_id", "drive.id"]
    result = c("drive.result").str.to_uppercase()
    drive_points = pl.max_horizontal(
        pl.when(result.is_in(_TOUCHDOWN)).then(7.0).when(result.is_in(_FIELD_GOAL)).then(3.0).otherwise(0.0),
        pl.when(c("type.text").is_in(_TOUCHDOWN_PLAY)).then(7.0).otherwise(0.0).max().over(drive),
        pl.when(c("type.text") == "Field Goal Good").then(3.0).otherwise(0.0).max().over(drive),
    )
    kicks = c("kickoff_play") == True  # noqa: E712
    return df.select(
        "game_id",
        "season",
        "week",
        "game_play_number",
        "period",
        "start_date",
        "penalty_detail",
        "EPA",
        "pos_team_score",
        "def_pos_team_score",
        *(c(f).cast(pl.Float64) for f in _FLAGS),
        id_play=c("id").cast(pl.Utf8),
        play_type="type.text",
        home="home_team",
        away="away_team",
        pos_team=pl.when(has_ball).then("home_team").otherwise("away_team"),
        def_pos_team=pl.when(has_ball).then("away_team").otherwise("home_team"),
        # cfbfastR's offense on a kickoff is the kicking team
        offense_play=pl.when(has_ball != kicks).then("home_team").otherwise("away_team"),
        defense_play=pl.when(has_ball != kicks).then("away_team").otherwise("home_team"),
        score_diff=pl.when(kicks).then(-1).otherwise(1) * (c("pos_team_score") - c("def_pos_team_score")),
        half=pl.when(c("period") <= 2).then(1.0).otherwise(2.0),
        down=c("start.down").cast(pl.Float64),
        distance=c("start.distance").cast(pl.Float64),
        yards_to_goal=c("start.yardsToEndzone").cast(pl.Float64),
        Goal_To_Go=c("start.distance") >= c("start.yardsToEndzone"),
        rz_play=(c("start.yardsToEndzone") <= 20).cast(pl.Float64),
        ppa=pl.when(_SCORED_PLAY).then("EPA"),
        # its win probability has no spread in it, and its success is by yards
        wp_before="wp_before_naive",
        wp_after="wp_after_naive",
        success=c("success_yards").fill_null(0).cast(pl.Float64),
        ep_before="EP_start",
        position_rush="rusher_player_position",
        TimeSecsRem=c("start.TimeSecsRem").cast(pl.Float64),
        adj_TimeSecsRem=c("start.adj_TimeSecsRem").cast(pl.Float64),
        clock_minutes="clock.minutes",
        clock_seconds="clock.seconds",
        # 2010 and a few older games count past three, or below none
        pos_team_timeouts=c("start.posTeamTimeouts").clip(0, 3),
        def_pos_team_timeouts=c("start.defPosTeamTimeouts").clip(0, 3),
        drive_id=c("drive.id").cast(pl.Int64, strict=False).cast(pl.Float64),
        drive_result=result,
        drive_start_period=c("period").first().over(drive),
        drive_end_yards_to_goal=pl.lit(None, pl.Int32),  # carried by the drive frame, read by nothing
        new_drive_pts=drive_points,
    )


def load_espn_plays(season: int, games: pl.DataFrame) -> pl.DataFrame:
    """One season of the release, adapted by :func:`as_cfbfastr_plays`."""
    from sportsdataverse.cfb import load_cfb_pbp

    return as_cfbfastr_plays(load_cfb_pbp([season]).select(_SOURCE), games)
