"""Builder: adjusted team breakdowns -- success rate, down, half and play-type splits, opponent-adjusted and shrunk.

Thin entrypoint. The build lives in ``cfb_data_build``; this file exists so
the directory listing is the pipeline and each dataset is runnable on its own.
Computed at build time (``sportsdataverse.cfb.cfb_adjusted_breakdowns``) from the same
released pbp + schedule frame ``team_summaries`` (stage 15) is built from.

Example:
    One season, built but not published::

        uv run python python/espn_cfb_69_adjusted_breakdowns_creation.py -s 2025 -e 2025
"""

from __future__ import annotations

from _shim import run_dataset

DATASET = "adjusted_breakdowns"

if __name__ == "__main__":
    raise SystemExit(run_dataset(DATASET))
