"""The two-point gate rule (sdv-py #457): each clause can fail the record on its own."""

import copy
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cfb_model_build.model_training import two_pt_gate as gate_mod
from cfb_model_build.model_training.two_pt_gate import _slope, gate

#: Two games of the released 2025 play file (espn_cfb_pbp), only the columns the gate reads.
GAMES = Path(__file__).parent / "fixtures" / "two_point_games_2025.parquet"

PASSING = {
    "arms": {"new": {"slope": 0.98, "mean_pred": 0.4287, "observed": 0.4294}},
    "paired": {"new-base": {"hi": -0.0002}, "new-incumbent_served": {"hi": -0.0036}},
}


def test_the_shipped_record_passes():
    assert gate(PASSING)


def test_a_refit_of_the_same_recipe_skips_only_the_in_sample_incumbent_clause():
    rec = copy.deepcopy(PASSING)
    rec["paired"]["new-incumbent_served"]["hi"] = 0.002
    assert not gate(rec)
    assert gate({**rec, "same_recipe_as_incumbent": True})
    rec["paired"]["new-base"]["hi"] = 0.0001
    assert not gate({**rec, "same_recipe_as_incumbent": True})


@pytest.mark.parametrize(
    "path,value",
    [
        (("paired", "new-base", "hi"), 0.0001),  # no better than the base rate
        (("paired", "new-incumbent_served", "hi"), 0.0),  # no better than the model it replaces
        (("arms", "new", "slope"), 0.82),  # over-confident
        (("arms", "new", "slope"), 1.2),  # under-confident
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


def test_the_t_interval_is_wider_than_the_bootstrap_at_few_seasons():
    """Few clusters: the t interval (G-1 df) is reported because the percentile bootstrap runs narrow."""
    from cfb_model_build.model_training.two_pt_gate import _paired

    rng = np.random.default_rng(1)
    season = np.repeat(np.arange(13), 250)
    y = (rng.uniform(size=season.size) < 0.43).astype(float)
    ref = np.full(season.size, 0.43)
    new = np.clip(ref + rng.normal(0, 0.03, season.size), 0.01, 0.99)
    r = _paired(new, ref, y, season)
    assert r["t_lo"] < r["brier_diff"] < r["t_hi"]
    assert r["t_hi"] - r["t_lo"] > r["hi"] - r["lo"]
    assert r["seasons"] == 13


def test_summary_of_a_tiny_group_is_strict_json():
    """by_row_kind can hold a kind with a few rows: no NaN may reach the gate record."""
    import json

    import numpy as np

    from cfb_model_build.model_training.two_pt_gate import _summary

    s = _summary(np.array([0.4]), np.array([1.0]))
    assert abs(s["ece"] - 0.6) < 1e-12 and s["auc"] is None
    json.dumps(s, allow_nan=False)


def test_the_card_counts_the_tries_and_not_the_plays(tmp_path, monkeypatch):
    """Two released 2025 games: ESPN's text shows 3 tries in 401754528 and 5 in 401752937 (sdv-py #457)."""
    monkeypatch.setattr(gate_mod.C, "TWO_PT_NROUNDS", 2)
    plays, tries, n_rows = gate_mod.fit_with_card(str(GAMES), tmp_path)

    card = json.loads((tmp_path / "two_pt_model.json").read_text(encoding="utf-8"))
    in_text = plays.filter(pl.col("text").str.contains("(?i)two-point")).height
    assert n_rows == card["n_training_rows"] == tries.height == in_text == 8
    assert plays.height > 300
    assert card["label_rows_by_season"] == {"2025": 8}
    assert "n_training_rows = 8 is that filter" in card["in_sample_reason"]
