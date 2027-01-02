"""CFB RB-eval (DAKOTA xREPA) model — Track 3 of the CFB Modeling Suite.

Usage:
    from cfb_model_build.rb_eval.features import load_rush_plays
    from cfb_model_build.rb_eval.aggregate import build_rusher_seasons, rusher_season_totals
    from cfb_model_build.rb_eval.estimate import back_test, next_season, walk_forward, fit
    from cfb_model_build.rb_eval.validate import calibration_table, player_scores, weighted_cal_error
    from cfb_model_build.rb_eval.figures import write_xrepa_calibration
"""
from __future__ import annotations

__version__ = "0.1.0"

from .aggregate import add_season_lag, build_rusher_seasons, rusher_season_totals, summarize_rusher_seasons
from .estimate import back_test, fit, next_season, walk_forward
from .features import add_fo_success, filter_rush_plays, load_rush_plays
from .validate import calibration_table, player_scores, weighted_cal_error

__all__ = [
    "__version__",
    "add_fo_success", "filter_rush_plays", "load_rush_plays",
    "add_season_lag", "summarize_rusher_seasons", "build_rusher_seasons", "rusher_season_totals",
    "back_test", "next_season", "walk_forward", "fit",
    "calibration_table", "player_scores", "weighted_cal_error",
]
