# special_teams_phase fixtures

`sec_2025_st_plays.parquet`: the punt, kickoff and FG rows (garbage time kept, so sdv-py's filter is exercised) of the
141 games of 2025 with an SEC team, 3,205 rows, down-selected to the 13 columns `cfb_special_teams_phase` reads plus
`season` and `start.yardsToEndzone`, which rate the field goals tried before fourth down.
`sec_2025_schedule.parquet`: the same 141 games' schedule rows (`game_id`, divisions, conferences); 15 are against FCS
teams, so `fbs_plays` keeps 126. Source: the released `play_by_play_2025` asset (`load_cfb_pbp([2025])`) and
`load_cfb_schedule([2025])`, read 2026-11-29; the plays were read again 2026-12-25 from the asset as it then stood. Nothing is edited. Used by
`tests/cfb_data_build/test_special_teams_phase.py`.
