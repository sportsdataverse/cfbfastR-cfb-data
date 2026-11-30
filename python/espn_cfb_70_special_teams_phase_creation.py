"""Builder: special teams by phase -- punt, kickoff, punt and kick return EPA shrunk per phase, FG makes over expected.

Thin entrypoint. The build lives in ``cfb_data_build``; this file exists so
the directory listing is the pipeline and each dataset is runnable on its own.
Computed at build time (``sportsdataverse.cfb.cfb_special_teams_phase``) from the
released pbp of the season's FBS-vs-FBS games, every play type.

Example:
    One season, built but not published::

        uv run python python/espn_cfb_70_special_teams_phase_creation.py -s 2025 -e 2025
"""

from __future__ import annotations

from _shim import run_dataset

DATASET = "special_teams_phase"

if __name__ == "__main__":
    raise SystemExit(run_dataset(DATASET))
