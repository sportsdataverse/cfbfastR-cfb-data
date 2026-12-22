# forward_check fixtures

Two frames from the `sportsdataverse-data` releases, read on 2026-12-22 with the locked sportsdataverse-py. No
scores are kept. The snapshots and corpora the tests use are the committed files in `models/hierarchical_forward/`.

- `schedule_slots_2026.parquet` (123 rows): `game_id`, `season`, `week`, `season_type` from `load_cfb_schedule([2026])`
  for every game in the week 13 (69), week 14 (10) and second bowl (44) snapshots.
- `ratings_weekly_2026.parquet`: every column of `load_cfb_ratings_weekly([2026])` at `through_week` 12 and 13.

Used by `tests/test_forward_check.py`.
