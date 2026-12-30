# rb_eval fixtures

- `synth_plays.json` — hand-crafted rush plays for offline testing of fo_success, is_rush_opp,
  and highlight_yards reuse. Contains: one non-rush play (filtered), one TEAM rusher (filtered),
  one negative-yardage rush, plays from two seasons for Rusher A to verify lag logic.
  Not sourced from ESPN; values are synthetic.
- `rush_plays.parquet`, `rusher_seasons.parquet`, `xrepa_loso.parquet`: real rows of the published
  `rb_eval_<family>_<season>.parquet` files on the `espn_cfb_model_pbp` release, downloaded 2026-12-30:
  the 12 rushers with the largest `weight` in `xrepa_loso` 2015, seasons 2014 and 2015 (6,286 plays,
  24 rusher-seasons, 12 predictions). The plays keep 11 of their columns; the other two are whole.
- `rush_plays_2016_weeks_2_5.parquet`: every published rush play of 2016 regular-season weeks 2 to 5
  (20,609 rows), five columns, same download.
