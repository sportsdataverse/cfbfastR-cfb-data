"""The FG refit rule (refit_checks.fg_passed) and its rise detector."""

import json
from pathlib import Path

import numpy as np

from cfb_model_build.model_training import constants as C

from cfb_model_build.model_training.refit_checks import fg_passed, rises


def _rec(**over):
    rec = {
        "rises_by_era": {f"era{e}": [] for e in range(4)},
        "paired": {"new-previous_recipe": {"hi": -0.00002}, "new-base": {"hi": -0.02}},
        "arms": {"new": {"slope": 0.98, "mean_pred": 0.734, "observed": 0.735}},
    }
    for k, v in over.items():
        rec[k] = v
    return rec


def test_rises_reports_the_kick_distance_where_the_curve_goes_up():
    p = np.array([0.9, 0.8, 0.85, 0.7, 0.7])  # yards_to_goal 1..5
    assert rises(p) == [20]  # yards_to_goal 3 -> a 20-yard kick
    assert rises(np.array([0.9, 0.9, 0.5])) == []


def test_fg_rule_passes_a_clean_record_and_fails_each_clause():
    assert fg_passed(_rec())
    assert not fg_passed(
        _rec(rises_by_era={"era0": [], "era1": [], "era2": [], "era3": [56]})
    )
    assert not fg_passed(
        _rec(paired={"new-previous_recipe": {"hi": 0.001}, "new-base": {"hi": -0.02}})
    )
    assert not fg_passed(
        _rec(paired={"new-previous_recipe": {"hi": -0.001}, "new-base": {"hi": 0.0}})
    )
    assert not fg_passed(
        _rec(arms={"new": {"slope": 0.8, "mean_pred": 0.734, "observed": 0.735}})
    )
    assert not fg_passed(
        _rec(arms={"new": {"slope": 0.98, "mean_pred": 0.70, "observed": 0.735}})
    )
    assert not fg_passed(
        _rec(arms={"new": {"slope": None, "mean_pred": 0.734, "observed": 0.735}})
    )


def test_the_committed_record_is_for_the_current_recipe_and_passes():
    """Reverting FG_PARAMS without a new record fails here (sdv-py #1632)."""
    root = Path(__file__).resolve().parents[2] / "models" / "refit_checks"
    rec = json.loads(max(root.glob("*.json")).read_text(encoding="utf-8"))
    assert rec["fg"]["params"] == json.loads(json.dumps(C.FG_PARAMS))
    assert fg_passed(rec["fg"]) and rec["fg"]["fg_passed"]
