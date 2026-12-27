"""PBP output schema -- polars port of cfbfastR ``.pbp_apply_output_schema``.

The R ``conform_pbp`` (``R/espn_cfb_01_pbp_creation.R:34-44``) delegates to
``cfbfastR:::.pbp_apply_output_schema`` (``cfbfastR/R/pbp_output_schema.R``) when
that function is available -- which it is in the producing CI, so the released
``espn_cfb_pbp`` frame is the *conformed* schema, not the raw 380-column flatten.

This is **pure column manifest logic** -- no value recomputation. EPA/WP/series
columns are already present in the enriched ``final.json`` plays; this module
only drops alias/intermediate columns by tier and reorders to the canonical
tier. The constants below are transcribed verbatim from
``cfbfastR/R/pbp_output_schema.R`` (commit on branch refactor/pbp-epa-wpa-modular).

Output tiers (``output=``):
  * ``"default"`` -- drop player-name aliases + lag/lead intermediates +
    redundant alternates + drive-result aliases. (The released tier.)
  * ``"lean"``    -- everything ``"default"`` drops, plus the WPA scratchpad.
  * ``"full"``    -- drop only the player-name aliases.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from cfb_data_build.reshape import flat_block_frame

# .pbp_output_order (pbp_output_schema.R:11-149) -- canonical column order.
# Known columns appear in this order; unknown columns are kept and trailed.
PBP_OUTPUT_ORDER: list[str] = [
    # play_columns
    "season",
    "wk",
    "id_play",
    "game_id",
    "game_play_number",
    "half_play_number",
    "drive_play_number",
    "pos_team",
    "def_pos_team",
    "pos_team_score",
    "def_pos_team_score",
    "half",
    "period",
    "clock_minutes",
    "clock_seconds",
    "play_type",
    "play_text",
    "down",
    "distance",
    "yards_to_goal",
    "yards_gained",
    # model_columns
    "EPA",
    "ep_before",
    "ep_after",
    "wpa",
    "wp_before",
    "wp_after",
    "def_wp_before",
    "def_wp_after",
    "penalty_detail",
    "yds_penalty",
    "penalty_1st_conv",
    # series_columns
    "new_series",
    "firstD_by_kickoff",
    "firstD_by_poss",
    "firstD_by_penalty",
    "firstD_by_yards",
    # epa_flag_columns
    "def_EPA",
    "home_EPA",
    "away_EPA",
    "home_EPA_rush",
    "away_EPA_rush",
    "home_EPA_pass",
    "away_EPA_pass",
    "total_home_EPA",
    "total_away_EPA",
    "total_home_EPA_rush",
    "total_away_EPA_rush",
    "total_home_EPA_pass",
    "total_away_EPA_pass",
    "net_home_EPA",
    "net_away_EPA",
    "net_home_EPA_rush",
    "net_away_EPA_rush",
    "net_home_EPA_pass",
    "net_away_EPA_pass",
    "success",
    "epa_success",
    "rz_play",
    "scoring_opp",
    "middle_8",
    "stuffed_run",
    # team_columns
    "change_of_pos_team",
    "downs_turnover",
    "turnover",
    "pos_score_diff_start",
    "pos_score_pts",
    "log_ydstogo",
    "ExpScoreDiff",
    "ExpScoreDiff_Time_Ratio",
    "half_clock_minutes",
    "TimeSecsRem",
    "adj_TimeSecsRem",
    "Goal_To_Go",
    "Under_two",
    "home",
    "away",
    "home_wp_before",
    "away_wp_before",
    "home_wp_after",
    "away_wp_after",
    "end_of_half",
    "pos_team_receives_2H_kickoff",
    "lead_pos_team",
    "lead_play_type",
    "lag_pos_team",
    "lag_play_type",
    "orig_play_type",
    "Under_three",
    # model_end_columns
    "down_end",
    "distance_end",
    "log_ydstogo_end",
    "yards_to_goal_end",
    "TimeSecsRem_end",
    "Goal_To_Go_end",
    "Under_two_end",
    "offense_score_play",
    "defense_score_play",
    "ppa",
    "yard_line",
    "scoring",
    "pos_team_timeouts_rem_before",
    "def_pos_team_timeouts_rem_before",
    "pos_team_timeouts",
    "def_pos_team_timeouts",
    "pos_score_diff",
    "pos_score_diff_start_end",
    "offense_play",
    "defense_play",
    "offense_receives_2H_kickoff",
    "change_of_poss",
    "score_pts",
    "score_diff_start",
    "score_diff",
    "offense_score",
    "defense_score",
    "offense_conference",
    "defense_conference",
    "off_timeout_called",
    "def_timeout_called",
    "offense_timeouts",
    "defense_timeouts",
    "off_timeouts_rem_before",
    "def_timeouts_rem_before",
    # player_name_columns
    "rusher_player_name",
    "yds_rushed",
    "passer_player_name",
    "receiver_player_name",
    "yds_receiving",
    "yds_sacked",
    "sack_players",
    "sack_player_name",
    "sack_player_name2",
    "pass_breakup_player_name",
    "interception_player_name",
    "yds_int_return",
    "fumble_player_name",
    "fumble_forced_player_name",
    "fumble_recovered_player_name",
    "yds_fumble_return",
    "punter_player_name",
    "yds_punted",
    "punt_returner_player_name",
    "yds_punt_return",
    "yds_punt_gained",
    "punt_block_player_name",
    "punt_block_return_player_name",
    "fg_kicker_player_name",
    "yds_fg",
    "fg_block_player_name",
    "fg_return_player_name",
    "kickoff_player_name",
    "yds_kickoff",
    "kickoff_returner_player_name",
    "yds_kickoff_return",
    "new_id",
    # drive_columns
    "orig_drive_number",
    "drive_number",
    "drive_result_detailed",
    "new_drive_pts",
    "drive_id",
    "drive_result",
    "drive_start_yards_to_goal",
    "drive_end_yards_to_goal",
    "drive_yards",
    "drive_scoring",
    "drive_pts",
    "drive_start_period",
    "drive_end_period",
    "drive_time_minutes_start",
    "drive_time_seconds_start",
    "drive_time_minutes_end",
    "drive_time_seconds_end",
    "drive_time_minutes_elapsed",
    "drive_time_seconds_elapsed",
    "drive_numbers",
    "number_of_drives",
    "pts_scored",
    "drive_result_detailed_flag",
    "drive_result2",
    "drive_num",
    "lag_drive_result_detailed",
    "lead_drive_result_detailed",
    "lag_new_drive_pts",
    "id_drive",
    # play_flag_columns
    "rush",
    "rush_td",
    "pass",
    "pass_td",
    "completion",
    "pass_attempt",
    "target",
    "sack_vec",
    "sack",
    "int",
    "int_td",
    "turnover_vec",
    "turnover_vec_lag",
    "turnover_indicator",
    "kickoff_play",
    "receives_2H_kickoff",
    "missing_yard_flag",
    "scoring_play",
    "td_play",
    "touchdown",
    "safety",
    "fumble_vec",
    "kickoff_tb",
    "kickoff_onside",
    "kickoff_oob",
    "kickoff_fair_catch",
    "kickoff_downed",
    "kickoff_safety",
    "kick_play",
    "punt",
    "punt_play",
    "punt_tb",
    "punt_oob",
    "punt_fair_catch",
    "punt_downed",
    "punt_safety",
    "punt_blocked",
    "penalty_safety",
    "fg_inds",
    "fg_made",
    "fg_make_prob",
    # model_prob_columns
    "No_Score_before",
    "FG_before",
    "Opp_FG_before",
    "Opp_Safety_before",
    "Opp_TD_before",
    "Safety_before",
    "TD_before",
    "No_Score_after",
    "FG_after",
    "Opp_FG_after",
    "Opp_Safety_after",
    "Opp_TD_after",
    "Safety_after",
    "TD_after",
    # penalty_columns
    "penalty_flag",
    "penalty_declined",
    "penalty_no_play",
    "penalty_offset",
    "penalty_text",
    "penalty_play_text",
    # wpa_extra_columns
    "lead_wp_before2",
    "wpa_half_end",
    "wpa_base",
    "wpa_base_nxt",
    "wpa_change",
    "wpa_change_nxt",
    "wpa_base_ind",
    "wpa_base_nxt_ind",
    "wpa_change_ind",
    "wpa_change_nxt_ind",
    "lead_wp_before",
    "lead_pos_team2",
    # lag_series_columns
    "row",
    "drive_event_number",
    "lag_play_type2",
    "lag_play_type3",
    "lag_play_text",
    "lag_play_text2",
    "lead_play_text",
    "lag_first_by_penalty",
    "lag_first_by_penalty2",
    "lag_first_by_yards",
    "lag_first_by_yards2",
    "first_by_penalty",
    "first_by_yards",
    "play_after_turnover",
    "lag_change_of_poss",
    "lag_change_of_pos_team",
    "lag_change_of_pos_team2",
    "lag_kickoff_play",
    "lag_punt",
    "lag_punt2",
    "lag_scoring_play",
    "lag_turnover_vec",
    "lag_downs_turnover",
    "lag_defense_score_play",
    # lag_lead_columns
    "lag_score_diff",
    "lag_offense_play",
    "lead_offense_play",
    "lead_offense_play2",
    "lag_pos_score_diff",
    "lag_off_timeouts",
    "lag_def_timeouts",
    "lag_TimeSecsRem2",
    "lag_TimeSecsRem",
    "lead_TimeSecsRem",
    "lead_TimeSecsRem2",
    "lag_yards_to_goal2",
    "lag_yards_to_goal",
    "lead_yards_to_goal",
    "lead_yards_to_goal2",
    "lag_down2",
    "lag_down",
    "lead_down",
    "lead_down2",
    "lead_distance",
    "lead_distance2",
    "lead_play_type2",
    "lead_play_type3",
    "lag_ep_before3",
    "lag_ep_before2",
    "lag_ep_before",
    "lead_ep_before",
    "lead_ep_before2",
    "lag_ep_after",
    "lag_ep_after2",
    "lag_ep_after3",
    "lead_ep_after",
    "lead_ep_after2",
]

# .pbp_drop_player_aliases (pbp_output_schema.R:154-160) -- always dropped.
# `*_return_player` are the raw regex intermediates and `rush_player_name`
# duplicates `rusher_player_name`, so all three are genuine aliases. The two
# `*_return_player_name` columns were dropped here historically but are NOT
# aliases: the released pbp ships `punt_return_player_id` /
# `kickoff_return_player_id`, so withholding the name twin made returners the
# only credited role identifiable by id alone. Retained as of this change so
# every role ships id *and* name. Mirrors cfbfastR `pbp_output_schema.R`.
PBP_DROP_PLAYER_ALIASES: list[str] = [
    "punt_return_player",
    "kickoff_return_player",
    "rush_player_name",
]

# .pbp_drop_lag_lead (pbp_output_schema.R:171-212) -- dropped in default + lean.
PBP_DROP_LAG_LEAD: list[str] = [
    "lag_play_type",
    "lag_play_type2",
    "lag_play_type3",
    "lead_play_type",
    "lead_play_type2",
    "lead_play_type3",
    "lag_play_text",
    "lag_play_text2",
    "lag_play_text3",
    "lead_play_text",
    "lead_play_text2",
    "lead_play_text3",
    "lag_down",
    "lag_down2",
    "lead_down",
    "lead_down2",
    "lag_distance",
    "lag_distance2",
    "lag_distance3",
    "lead_distance",
    "lead_distance2",
    "lag_yards_to_goal",
    "lag_yards_to_goal2",
    "lead_yards_to_goal",
    "lead_yards_to_goal2",
    "lag_yards_gained",
    "lag_yards_gained2",
    "lag_yards_gained3",
    "lead_yards_gained",
    "lead_yards_gained2",
    "lag_TimeSecsRem",
    "lag_TimeSecsRem2",
    "lead_TimeSecsRem",
    "lead_TimeSecsRem2",
    "lag_pos_team",
    "lead_pos_team",
    "lag_offense_play",
    "lead_offense_play",
    "lead_offense_play2",
    "lag_off_timeouts",
    "lag_def_timeouts",
    "lag_change_of_poss",
    "lag_change_of_poss2",
    "lag_change_of_poss3",
    "lag_change_of_pos_team",
    "lag_change_of_pos_team2",
    "lag_change_of_pos_team3",
    "lag_kickoff_play",
    "lag_kickoff_play2",
    "lag_kickoff_play3",
    "lag_punt",
    "lag_punt2",
    "lag_punt3",
    "lag_scoring_play",
    "lag_scoring_play2",
    "lag_scoring_play3",
    "lag_turnover_vec",
    "lag_turnover_vec2",
    "lag_turnover_vec3",
    "lag_downs_turnover",
    "lag_downs_turnover2",
    "lag_downs_turnover3",
    "lag_first_by_penalty",
    "lag_first_by_penalty2",
    "lag_first_by_penalty3",
    "lag_first_by_yards",
    "lag_first_by_yards2",
    "lag_first_by_yards3",
    "lag_ep_before",
    "lag_ep_before2",
    "lag_ep_before3",
    "lead_ep_before",
    "lead_ep_before2",
    "lag_ep_after",
    "lag_ep_after2",
    "lag_ep_after3",
    "lead_ep_after",
    "lead_ep_after2",
    "lag_defense_score_play",
    "lag_score_diff",
    "lag_pos_score_diff",
    "turnover_vec_lag",
]

# .pbp_drop_redundant (pbp_output_schema.R:225-230) -- dropped in default + lean.
PBP_DROP_REDUNDANT: list[str] = [
    "sack_vec",
    "turnover_indicator",
    "kick_play",
    "missing_yard_flag",
]

# .pbp_drop_drive_aliases (pbp_output_schema.R:242-248) -- dropped in default + lean.
PBP_DROP_DRIVE_ALIASES: list[str] = [
    "drive_result_detailed_flag",
    "drive_result2",
    "lag_drive_result_detailed",
    "lead_drive_result_detailed",
    "lag_new_drive_pts",
]

# .pbp_drop_wpa_scratch (pbp_output_schema.R:259-267) -- dropped in lean only.
PBP_DROP_WPA_SCRATCH: list[str] = [
    "wpa_base",
    "wpa_base_nxt",
    "wpa_base_ind",
    "wpa_base_nxt_ind",
    "wpa_change",
    "wpa_change_nxt",
    "wpa_change_ind",
    "wpa_change_nxt_ind",
    "wpa_half_end",
    "lead_wp_before",
    "lead_wp_before2",
    "lead_pos_team2",
]

_VALID_OUTPUTS = ("default", "lean", "full")


def apply_pbp_output_schema(df: pl.DataFrame, output: str = "default") -> pl.DataFrame:
    """Drop tiered columns and reorder to the canonical tier (port of the R fn).

    Drops are name-set membership (``dplyr::any_of`` -- missing columns ignored);
    reorder puts known columns in :data:`PBP_OUTPUT_ORDER` order, then trails
    unknown columns in their existing order (drift-safe).
    """
    if output not in _VALID_OUTPUTS:
        raise ValueError(f"output must be one of {_VALID_OUTPUTS!r}; got {output!r}")
    if df.width == 0:
        return df

    drop: set[str] = set(PBP_DROP_PLAYER_ALIASES)
    if output != "full":
        drop |= (
            set(PBP_DROP_LAG_LEAD)
            | set(PBP_DROP_REDUNDANT)
            | set(PBP_DROP_DRIVE_ALIASES)
        )
    if output == "lean":
        drop |= set(PBP_DROP_WPA_SCRATCH)

    kept = [c for c in df.columns if c not in drop]
    kept_set = set(kept)
    seen: set[str] = set()
    known: list[str] = []
    for c in PBP_OUTPUT_ORDER:  # intersect, preserving order + uniqueness
        if c in kept_set and c not in seen:
            known.append(c)
            seen.add(c)
    unknown = [c for c in kept if c not in seen]
    return df.select(known + unknown)


#: The per-game odds provenance flags sdv-py writes on every play (True = a market line).
PBP_ODDS_FLAGS: tuple[str, ...] = ("gameSpreadAvailable", "overUnderAvailable")
PLAY_METADATA = ("mediaId", "teamParticipants")


def pin_play_metadata(frame: pl.DataFrame) -> pl.DataFrame:
    """Restore string types lost in final.json after nested cells have been encoded.

    sdv-py #2166 supplies a nullable mediaId even in games without a media clip.
    JSON nulls have no type, so a whole season can otherwise ship a Null column.
    Preserve legacy omissions and never stringify a malformed scalar.
    """
    casts = []
    for name in PLAY_METADATA:
        if name not in frame:
            continue
        dtype = frame[name].dtype
        if dtype == pl.Null:
            casts.append(pl.col(name).cast(pl.String))
        elif dtype != pl.String:
            raise TypeError(f"{name} must be text or null after JSON encoding, got {dtype}")
    return frame.with_columns(casts) if casts else frame


def build_pbp_frame(game: dict[str, Any], output: str = "default") -> pl.DataFrame:
    """Build the conformed pbp frame for one game (reshape ``plays`` -> schema).

    Port of ``conform_pbp(reshape_pbp(g))`` -- the generic flatten of the
    ``plays`` block followed by the canonical output schema.
    """
    frame = apply_pbp_output_schema(
        flat_block_frame(game.get("plays"), game), output=output
    )
    # one dtype at the boundary: a game whose flag is null on every play (a final.json from
    # before sdv-py resolved it) inferred a Null column, and the whole season published
    # overUnderAvailable as type null (ACC-2026-0112)
    casts = [pl.col(c).cast(pl.Boolean) for c in PBP_ODDS_FLAGS if c in frame.columns]
    return pin_play_metadata(frame.with_columns(casts) if casts else frame)
