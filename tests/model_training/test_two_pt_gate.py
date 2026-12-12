"""The two-point gate rule (sdv-py #457): each clause can fail the record on its own."""

import copy

import numpy as np
import pytest

from cfb_model_build.model_training.two_pt_gate import _slope, gate

PASSING = {
    "arms": {"new": {"slope": 0.98, "mean_pred": 0.4287, "observed": 0.4294}},
    "paired": {"new-base": {"hi": -0.0002}, "new-incumbent_served": {"hi": -0.0036}},
}


def test_the_shipped_record_passes():
    assert gate(PASSING)


@pytest.mark.parametrize(
    "path,value",
    [
        (("paired", "new-base", "hi"), 0.0001),  # no better than the base rate
        (("paired", "new-incumbent_served", "hi"), 0.0),  # no better than the model it replaces
        (("arms", "new", "slope"), 0.82),  # over-confident
        (("arms", "new", "slope"), None),  # constant prediction
        (("arms", "new", "mean_pred"), 0.49),  # off the observed rate
    ],
)
def test_each_clause_fails_the_record(path, value):
    rec = copy.deepcopy(PASSING)
    rec[path[0]][path[1]][path[2]] = value
    assert not gate(rec)


def test_the_slope_is_one_for_calibrated_predictions_and_none_for_a_constant():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.7, 20000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    assert _slope(p, y) == pytest.approx(1.0, abs=0.1)
    assert _slope(np.full(10, 0.4), y[:10]) is None
