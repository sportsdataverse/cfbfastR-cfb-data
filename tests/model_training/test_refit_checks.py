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


def _tiny_pbp(tmp_path):
    import polars as pl

    rng = np.random.default_rng(0)
    n = 4000
    ytg = rng.integers(1, 56, n)
    df = pl.DataFrame({
        "fg_attempt": [True] * n,
        "fg_made": (rng.random(n) < 1 - ytg / 70).astype(int),
        "start.yardsToEndzone": ytg,
        "season": rng.choice([2005, 2010, 2016, 2023], n),
    })
    path = tmp_path / "pbp.parquet"
    df.write_parquet(path)
    return path, df


def test_fg_check_refuses_a_candidate_its_loso_arms_do_not_describe(tmp_path):
    """A min_child_weight 30 booster is not C.FG_PARAMS, so the check raises before any LOSO fit."""
    import pytest
    import xgboost as xgb
    from cfb_model_build.model_training.features import fg_matrix
    from cfb_model_build.model_training.refit_checks import fg_check
    from cfb_model_build.model_training.train_fg import train_fg

    pbp, df = _tiny_pbp(tmp_path)
    X, y, _ = fg_matrix(df, era_onehot=True)
    bad = xgb.train({**C.FG_PARAMS, "min_child_weight": 30}, xgb.DMatrix(X, label=y), C.FG_NROUNDS)
    bad.save_model(str(tmp_path / "bad.ubj"))
    with pytest.raises(ValueError, match="is not C.FG_PARAMS"):
        fg_check(str(pbp), str(tmp_path / "bad.ubj"))
    train_fg(df).save_model(str(tmp_path / "good.ubj"))
    assert "previous_booster" not in fg_check(str(pbp), str(tmp_path / "good.ubj"))
    # the replaced booster's curve is computed into the record, not typed into prose
    rec = fg_check(str(pbp), str(tmp_path / "good.ubj"), str(tmp_path / "bad.ubj"))
    from cfb_model_build.model_training.two_pt_gate import _sha

    prev = rec["previous_booster"]
    assert prev["sha256"] == _sha(tmp_path / "bad.ubj") != rec["candidate_sha256"]
    assert set(prev["rises_by_era"]) == set(prev["p_make_by_kick_distance"]) == {f"era{e}" for e in range(4)}
    assert prev["p_make_by_kick_distance"] != rec["p_make_by_kick_distance"]


def test_check_record_refuses_other_bytes_and_a_failed_record(tmp_path):
    import pytest
    from cfb_model_build.model_training.refit_checks import check_record
    from cfb_model_build.model_training.two_pt_gate import _sha

    model = tmp_path / "fg.ubj"
    model.write_bytes(b"booster")
    rec_path = tmp_path / "fg_refit_checks.json"
    with pytest.raises(RuntimeError, match="no refit_checks record"):
        check_record(model, rec_path)
    rec = {**_rec(), "candidate_sha256": _sha(model), "fg_passed": True}
    rec_path.write_text(json.dumps({"fg": rec}))
    check_record(model, rec_path)
    model.write_bytes(b"other booster")
    with pytest.raises(RuntimeError, match="checked other bytes"):
        check_record(model, rec_path)
    rec_path.write_text(json.dumps({"fg": {**rec, "candidate_sha256": _sha(model), "rises_by_era": {"era3": [56]}}}))
    with pytest.raises(RuntimeError, match="failed refit_checks"):
        check_record(model, rec_path)


def test_record_path_is_beside_the_model():
    from cfb_model_build.model_training.refit_checks import record_path

    assert record_path(Path("artifacts") / "fg.ubj") == Path("artifacts") / "fg.refit_checks.json"


def test_the_narratives_cite_the_committed_record():
    """The 2026-12-01 fit's rises and the two-point non-touchdown rows are read from the record."""
    from cfb_model_build.cfb_model_reports.narratives import NARRATIVES

    root = Path(__file__).resolve().parents[2] / "models" / "refit_checks"
    rec = json.loads(max(root.glob("*.json")).read_text(encoding="utf-8"))
    rises_by_era = rec["fg"]["previous_booster"]["rises_by_era"]
    text = " ".join(NARRATIVES["fg"].model.split())
    groups = {}
    for era, r in rises_by_era.items():
        groups.setdefault(tuple(r), []).append(era)
    for r, eras in groups.items():
        listed = ", ".join(map(str, r[:-1])) + " and " + str(r[-1])
        assert f"{listed} yards in {' and '.join(eras)}" in text or f"{listed} in {' and '.join(eras)}" in text
    other = rec["two_pt_same_folds"]["other_rows"]["every_row"]
    lim = NARRATIVES["two_pt"].limitations
    assert f"The {other['n']} tries" in lim
    for v in (other["mean_pred"], other["observed"], other["ece"]):
        assert f"**{v:.3f}**" in lim
