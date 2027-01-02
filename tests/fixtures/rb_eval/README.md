# rb_eval fixtures

- `synth_plays.json` — hand-crafted rush plays for offline testing of fo_success, is_rush_opp,
  and highlight_yards reuse. Contains: one non-rush play (filtered), one TEAM rusher (filtered),
  one negative-yardage rush, plays from two seasons for Rusher A to verify lag logic.
  Not sourced from ESPN; values are synthetic.
- `rush_plays.parquet`: real plays of the published `rb_eval_rush_plays_<season>.parquet` files on the
  `espn_cfb_model_pbp` release (as committed on 2027-01-02), 14 of their columns: the 4 quarterbacks and
  the 12 other rushers with the largest `weight` in the 2015 predictions, seasons 2014 and 2015 (7,683
  plays).
- `rusher_seasons.parquet` (32 rows), `xrepa_loso.parquet` (16 rows), `next_season.parquet` (32 rows):
  `build_rusher_seasons`, `back_test` and `next_season` run on every published play of 2014 to 2025, cut
  to those rushers and seasons. They are not the published files, which come from the older model.
- `rush_plays_2016_weeks_2_5.parquet`: every published rush play of 2016 regular-season weeks 2 to 5
  (20,609 rows), five columns, same download.
