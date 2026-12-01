# gamelog_2026_fcs_playoff_tbd

Cut on 2026-12-01 from real data, for `tests/cfb_data_build/test_gamelog_placeholder_schedule.py`:

- `cfb_schedule_master.parquet`: cfbfastR-cfb-raw `cfb/cfb_schedule_master.parquet` (commit d604f39e5a,
  2026-11-30), season 2026, the `build_gamelog` context columns, for 10 games: the eight 2026 FCS
  Championship first-round games (401934095-401934102), whose rows still hold ESPN's bracket placeholders
  (home_id -1, away_id -2, "TBD", 0-0), and two ordinary week-13 games (401856756, 401856757).
- `adv_team_2026.parquet`: this repo's `cfb/adv_team/parquet/adv_team_2026.parquet`, the same 10 games
  (20 team-games), columns season, week, game_id, pos_team_id, pos_team, scrimmage_plays, EPA_per_play.
