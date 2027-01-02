"""Constants for the RB-Eval xREPA pipeline.

These mirror the spec §5 design document and the DAKOTA R source, except that the model also
knows who is a quarterback (``is_qb``), which the R source does not.
"""
from __future__ import annotations

# Model inputs, all from the rusher's last earlier qualifying season (post-lag and rename)
RB_EVAL_FEATURES: list[str] = ["epa_per_play", "success", "is_qb"]

# Target column (current-season unadjusted/unclamped EPA per play)
RB_EVAL_TARGET: str = "unadjusted_epa"

# Minimum rushing plays for a rusher-season to be included in the model
RB_EVAL_MIN_PLAYS: int = 100

# EPA per-play clamp floor (plays below this are clamped before averaging)
RB_EVAL_EPA_CLAMP: float = -4.5

# Minimum yards for a rush to count as a "rush opportunity" (for highlight_yards)
RB_EVAL_RUSH_OPP_THRESHOLD: int = 4

# Share of a season's rush plays that must list the rusher's position. Without the label every rusher
# silently becomes a non-quarterback, and that term carries most of the model. Observed on the
# published 2014-2025 rush plays: 0.933 (2014) and 0.977 to 0.999 since.
RB_EVAL_POSITION_SHARE_MIN: float = 0.9

# A prediction outside +/- this is no rushing EPA per play (observed 2015-2025: -0.06 to 0.36)
RB_EVAL_PRED_MAX: float = 1.0

# Column name written by loso_cv for out-of-fold predictions
RB_EVAL_PRED_COL: str = "exp_rb_epa"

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
