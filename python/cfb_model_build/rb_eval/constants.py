"""Constants for the RB-Eval xREPA pipeline.

The rush-play features mirror the DAKOTA R source. The expected EPA does not: see ``estimate.py``.
"""
from __future__ import annotations

# A rusher-season needs more rushes than this to be a target of the estimate (any number counts
# towards a rusher's record)
RB_EVAL_MIN_PLAYS: int = 100

# EPA per-play clamp floor (plays below this are clamped before averaging)
RB_EVAL_EPA_CLAMP: float = -4.5

# Minimum yards for a rush to count as a "rush opportunity" (for highlight_yards)
RB_EVAL_RUSH_OPP_THRESHOLD: int = 4

# Share of a season's rush plays that must list the rusher's position. Without the label every rusher
# silently becomes a non-quarterback, and position carries most of the estimate. Observed on the
# published 2014-2025 rush plays: 0.933 (2014) and 0.977 to 0.999 since.
RB_EVAL_POSITION_SHARE_MIN: float = 0.9

# Column name of the estimate in xrepa_loso
RB_EVAL_PRED_COL: str = "exp_rb_epa"

# The estimate (estimate.py): a rusher's record shrunk towards the average of his position. Fitted by
# ``python -m cfb_model_build.rb_eval fit`` on the published rush plays of 2014-2025, the 2,019
# rusher-seasons of more than 100 rushes from 2015 on, each weighted by its rushes. Written
# (everyone else, quarterbacks). A record is worth half as much per season of age. Walk forward (every
# constant refitted on the earlier seasons only, 2018-2025, 1,413 rows) R2 is 0.273 against 0.221 for
# the position average. Before a refit includes 2026, score 2026 once with these numbers.
RB_EVAL_DECAY: float = 0.5
RB_EVAL_PRIOR_RUSHES: tuple[float, float] = (350.0, 200.0)
RB_EVAL_POSITION_MEAN: tuple[float, float] = (0.042, 0.219)
# Half-width of the 80% range. The 80th percentile of the walk-forward misses of 2018-2025 is 0.139 and
# 0.194; these two cover 80.5% of those rows, and 78.8% of all rows from 2015 on.
RB_EVAL_RANGE: tuple[float, float] = (0.14, 0.20)

# Per-season level gate on the rush plays (validate.assert_rush_play_levels), run before
# anything is written or aggregated. Observed on the rev-21 pbp, 2014-2025: mean play EPA
# +0.012..+0.049 and corr(epa, yds_rushed) 0.700..0.736. The corrupted 2016 shards this
# gate exists for had -0.192 and 0.575, and shipped because nothing checked the level.
# Pooled over a season, a shift like 2016's (-0.192 against a healthy +0.033) in under ~37%
# of the plays passes, so the same bounds are also applied to each week below. Bounds were
# measured on 2014-2025 only. Never loosen these to make a build pass: re-measure on the
# seasons in question and record the observed values here.
RB_EVAL_EPA_MEAN_BAND: tuple[float, float] = (-0.05, 0.12)
RB_EVAL_EPA_YDS_CORR_MIN: float = 0.65
# A season needs this many rush plays for its level to be judged (observed minimum 43,383, in 2020).
RB_EVAL_LEVEL_MIN_PLAYS: int = 1000
# A (season, season_type, week) is judged on the same bounds once it has this many rush plays.
# Observed on the published 2014-2025 rush plays: 171 of 215 weeks have them (smallest 2,041;
# 97.3% of all plays), mean play EPA -0.028..+0.089 and corr 0.660..0.758. Smaller weeks
# (championship weekend, bowls, week 0) are too noisy to judge alone: 2017 week 14, with 1,076
# plays, has a healthy corr of 0.628. They are covered by the season check only, and a shift in
# under ~37% of every week's plays still passes both.
RB_EVAL_WEEK_MIN_PLAYS: int = 1500
