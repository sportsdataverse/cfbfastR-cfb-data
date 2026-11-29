# adjusted_breakdowns fixtures

`sec_2025_plays.parquet`: every row of `prepare_plays_input` for the 67 SEC-vs-SEC games of 2025 (the same game ids as
`../adjustment_ledger/sec_2025_plays.parquet`), 8,854 rows, down-selected to the 25 columns `cfb_adjusted_epa` /
`cfb_adjusted_breakdowns` read (plus ids and context). Source: the released `play_by_play_2025` asset and
`load_cfb_schedule([2025])`, read 2026-11-29, through `cfb_data_build.summaries_input.prepare_plays_input`. The column
subset gives the same breakdowns as the full frame to 1e-12 (float summation order only). Nothing is edited. Used by
`tests/cfb_data_build/test_adjusted_breakdowns.py`.
