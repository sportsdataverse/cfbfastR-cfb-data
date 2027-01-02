"""Tests for cfb_model_reports.metrics — pure + hermetic."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cfb_model_build.cfb_model_reports.metrics import (
    FD_RECORDS,
    binary_loso_metrics,
    compute_classification_metrics,
    ep_class_metrics,
    ep_loso_metrics,
    fd_gate_metrics,
    panel_calibration_note,
    provenance_from_card,
    pts_r2,
    qbr_loso_metrics,
    rb_eval_metrics,
    wp_loso_metrics,
)
from cfb_model_build.model_training.constants import EP_CLASS_TO_SCORE
from cfb_model_build.model_training.validate import calibration_caption

FIGURES = Path(__file__).resolve().parents[2] / "docs" / "models" / "figures"


def test_provenance_from_card_tolerates_missing():
    """provenance_from_card extracts keys with safe defaults."""
    p = provenance_from_card(
        {
            "features": ["a", "b"],
            "training_seasons": [2014, 2024],
            "trained_date": "2026-06-17",
        }
    )
    assert p["features"] == ["a", "b"]
    assert p["training_seasons"] == [2014, 2024]
    assert p["trained_date"] == "2026-06-17"

    # Empty card returns defaults.
    p_empty = provenance_from_card({})
    assert p_empty == {
        "features": [],
        "hyperparameters": {},
        "training_seasons": None,
        "trained_date": None,
        "xgboost_version": None,
    }

    # A card that names its training run leads with it.
    p_run = provenance_from_card(
        {"run_id": "retrain_20261201_v3", "trained_date": "2026-12-01"}
    )
    assert next(iter(p_run)) == "run_id"
    assert p_run["run_id"] == "retrain_20261201_v3"


def test_compute_classification_metrics_binary():
    """compute_classification_metrics returns n, log_loss, and brier_score for binary."""
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2])
    m = compute_classification_metrics(y, p)
    assert m["n"] == 4
    assert 0.0 <= m["brier_score"] <= 1.0
    assert m["log_loss"] > 0.0


@pytest.mark.parametrize(
    "y,p,expected_brier",
    [
        (np.array([1, 0]), np.array([1.0, 0.0]), 0.0),  # Perfect predictions
        (np.array([1, 0]), np.array([0.5, 0.5]), 0.25),  # Worst-case binary
    ],
)
def test_compute_classification_metrics_values(y, p, expected_brier):
    """Brier score matches expected values."""
    m = compute_classification_metrics(y, p)
    assert np.isclose(m["brier_score"], expected_brier)


def test_compute_classification_metrics_single_class_no_raise():
    """log_loss with labels=[0,1] doesn't raise when y_true is all-ones."""
    y = np.array([1, 1, 1])
    p = np.array([0.8, 0.9, 0.7])
    m = compute_classification_metrics(y, p)
    assert np.isfinite(m["log_loss"])
    assert m["n"] == 3


def test_compute_classification_metrics_empty():
    """Empty arrays return early with {n: 0}."""
    m = compute_classification_metrics(np.array([]), np.array([]))
    assert m == {"n": 0}


def test_rb_eval_metrics_from_loso(tmp_path):
    """rb_eval_metrics reads parquet and computes weighted_r2 + weighted_cal_error."""
    lp = tmp_path / "xrepa_loso.parquet"
    pl.DataFrame(
        {
            "exp_rb_epa": [0.1, 0.2, 0.3, 0.4],
            "target": [0.12, 0.18, 0.31, 0.39],
        }
    ).write_parquet(lp)
    m = rb_eval_metrics(lp)
    assert "weighted_r2" in m
    assert "weighted_cal_error" in m
    assert "n" in m
    assert m["n"] == 4
    assert isinstance(m["weighted_r2"], float)
    assert isinstance(m["weighted_cal_error"], float)


def test_rb_eval_player_numbers_score_single_rushers():
    """On real published rows: the player numbers equal the textbook R^2 and RMSE of the 12 rushers."""
    path = Path(__file__).resolve().parents[1] / "fixtures" / "rb_eval" / "xrepa_loso.parquet"
    cv = pl.read_parquet(path)
    y, p = cv["target"].to_numpy(), cv["exp_rb_epa"].to_numpy()
    m = rb_eval_metrics(path)
    assert m["n"] == m["n_players"] == 12
    assert m["player_rmse"] == pytest.approx(np.sqrt(np.mean((y - p) ** 2)), abs=5e-5)
    assert m["player_r2"] == pytest.approx(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2), abs=5e-5)


def test_rb_eval_player_numbers_leave_team_rows_out(tmp_path):
    """Team rows (the published 2017 to 2019 values) stay in the bins and out of the player numbers."""
    path = Path(__file__).resolve().parents[1] / "fixtures" / "rb_eval" / "xrepa_loso.parquet"
    cv = pl.read_parquet(path).select("rusher_player_name", "target", "exp_rb_epa")
    team = pl.DataFrame({
        "rusher_player_name": ["Team"] * 3,
        "target": [-1.058698, -1.083664, -1.076443],
        "exp_rb_epa": [-1.154504, -1.281061, -1.137461],
    })
    pl.concat([cv, team]).write_parquet(tmp_path / "loso.parquet")
    with_team, without = rb_eval_metrics(tmp_path / "loso.parquet"), rb_eval_metrics(path)
    assert (with_team["n"], with_team["n_players"]) == (15, 12)
    assert with_team["player_r2"] == without["player_r2"]
    assert with_team["weighted_r2"] > without["weighted_r2"]


def test_ep_loso_metrics(tmp_path):
    """ep_loso_metrics computes weighted EP calibration MAE + means from OOF."""
    lp = tmp_path / "loso_ep_oof.parquet"
    pl.DataFrame(
        {
            "season": [2024, 2024, 2024, 2024],
            "y": [0, 1, 2, 6],
            "ep_pred": [2.0, 2.0, 1.0, 1.0],
            "realized": [7.0, -7.0, 3.0, 0.0],
        }
    ).write_parquet(lp)
    m = ep_loso_metrics(lp)
    assert m["n"] == 4
    assert {"ep_cal_mae", "mean_pred_ep", "mean_realized"} <= set(m)
    assert m["mean_pred_ep"] == 1.5


def test_wp_loso_metrics(tmp_path):
    """wp_loso_metrics returns logloss/brier/auc from binary OOF."""
    lp = tmp_path / "loso_wp_oof.parquet"
    pl.DataFrame(
        {"season": [2024] * 4, "y": [1, 0, 1, 0], "wp_pred": [0.9, 0.1, 0.8, 0.2]}
    ).write_parquet(lp)
    m = wp_loso_metrics(lp)
    assert m["n"] == 4
    assert m["logloss"] > 0 and 0 <= m["brier"] <= 1
    assert m["auc"] == 1.0  # perfectly separable
    # bins 0.9/0.1/0.8/0.2 miss their 0/1 outcome by 0.1/0.1/0.2/0.2
    assert m["weighted_cal_err"] == pytest.approx(0.15)


def _ep_class_frame():
    probs = {f"p{i}": [0.0, 0.0, 0.0] for i in range(7)}
    probs["p2"] = [0.6, 0.7, 0.0]  # row 1 y=2 hit; row 2 y=5 miss (argmax 2)
    probs["p5"] = [0.4, 0.3, 0.0]
    probs["p6"] = [0.0, 0.0, 0.9]  # row 3 y=6 hit
    probs["p0"] = [0.0, 0.0, 0.1]
    return pl.DataFrame({"season": [2024, 2024, 2025], "y": [2, 5, 6], **probs})


def test_ep_class_metrics(tmp_path):
    """mlogloss and top-1 accuracy come from the per-class OOF, indexed by each row's class."""
    lp = tmp_path / "loso_ep_class_oof.parquet"
    _ep_class_frame().write_parquet(lp)
    m = ep_class_metrics(lp)
    assert m["mlogloss_pooled"] == pytest.approx(round(-(np.log(0.6) + np.log(0.3) + np.log(0.9)) / 3, 4))
    assert m["accuracy_pooled"] == pytest.approx(round(2 / 3, 4))


def test_ep_class_metrics_requires_aligned_rows_and_columns(tmp_path):
    """A class OOF whose (season, y) rows differ from the EP OOF, or that lacks p0..p6, yields {}."""
    lp = tmp_path / "loso_ep_class_oof.parquet"
    ep = tmp_path / "loso_ep_oof.parquet"
    _ep_class_frame().write_parquet(lp)
    pl.DataFrame({"season": [2024, 2024, 2025], "y": [2, 5, 6]}).write_parquet(ep)
    assert ep_class_metrics(lp, ep)  # aligned
    pl.DataFrame({"season": [2024, 2025, 2025], "y": [2, 5, 6]}).write_parquet(ep)
    assert ep_class_metrics(lp, ep) == {}  # season order differs
    pl.DataFrame({"season": [2024, 2024, 2025], "y": [2, 5, 0]}).write_parquet(ep)
    assert ep_class_metrics(lp, ep) == {}  # labels differ
    _ep_class_frame().drop("p6").write_parquet(lp)
    assert ep_class_metrics(lp) == {}  # missing a class column


def test_ep_class_metrics_refuses_another_fit(tmp_path):
    """The class file must be the fit the EP file came from: ep_pred is its expected value."""
    lp = tmp_path / "loso_ep_class_oof.parquet"
    ep = tmp_path / "loso_ep_oof.parquet"
    cls = _ep_class_frame()
    cls.write_parquet(lp)
    ev = sum(cls[f"p{c}"] * EP_CLASS_TO_SCORE[c] for c in range(7))
    same = cls.select("season", "y").with_columns(ep_pred=ev)
    same.write_parquet(ep)
    assert ep_class_metrics(lp, ep) == ep_class_metrics(lp)
    same.with_columns(pl.col("ep_pred") + 0.01).write_parquet(ep)
    assert ep_class_metrics(lp, ep) == {}


def test_pts_r2(tmp_path):
    """1 - SS_res/SS_tot of the predicted margin; a perfect fit is 1."""
    lp = tmp_path / "loso_pgwp_oof.parquet"
    pl.DataFrame(
        {"pred_pts": [1.0, 2.0, 3.0], "actual_pts": [1.0, 2.0, 3.0]}
    ).write_parquet(lp)
    assert pts_r2(lp) == 1.0
    pl.DataFrame(
        {"pred_pts": [2.0, 2.0, 2.0], "actual_pts": [1.0, 2.0, 3.0]}
    ).write_parquet(lp)
    assert pts_r2(lp) == 0.0


def test_binary_loso_metrics(tmp_path):
    """binary_loso_metrics returns logloss/brier/auc/base_rate/weighted_cal_err."""
    lp = tmp_path / "loso_fg_oof.parquet"
    pl.DataFrame(
        {
            "season": [2024] * 4,
            "yards_to_goal": [18.0, 25.0, 40.0, 50.0],
            "made": [1, 1, 0, 0],
            "fg_pred": [0.9, 0.8, 0.2, 0.1],
        }
    ).write_parquet(lp)
    m = binary_loso_metrics(lp, pred_col="fg_pred", event_col="made")
    assert m["n"] == 4
    assert m["logloss"] > 0 and 0 <= m["brier"] <= 1
    assert m["auc"] == 1.0  # perfectly separable
    assert m["base_rate"] == 0.5
    assert m["weighted_cal_err"] >= 0.0


def test_binary_loso_metrics_custom_cols(tmp_path):
    """The pred/event column names are parameterised (xpass uses is_pass/xpass)."""
    lp = tmp_path / "loso_xpass_oof.parquet"
    pl.DataFrame(
        {"season": [2024] * 4, "down": [1.0, 2.0, 3.0, 1.0], "is_pass": [1, 0, 1, 0], "xpass": [0.8, 0.3, 0.7, 0.2]}
    ).write_parquet(lp)
    m = binary_loso_metrics(lp, pred_col="xpass", event_col="is_pass")
    assert m["n"] == 4 and "weighted_cal_err" in m and "base_rate" in m


def test_qbr_loso_metrics(tmp_path):
    """qbr_loso_metrics returns rmse/mae/r2/corr from regression OOF."""
    lp = tmp_path / "loso_qbr_oof.parquet"
    pl.DataFrame(
        {"season": [2024] * 4, "y": [50.0, 60.0, 70.0, 80.0], "qbr_pred": [52.0, 58.0, 71.0, 79.0]}
    ).write_parquet(lp)
    m = qbr_loso_metrics(lp)
    assert m["n"] == 4
    assert m["rmse"] > 0 and m["mae"] > 0
    assert 0.9 < m["r2"] <= 1.0
    assert 0.9 < m["corr"] <= 1.0


def _fd_record(folder, name, booster_bytes, **changes):
    """The committed R3 record, re-pointed at ``booster_bytes``."""
    rec = json.loads((FD_RECORDS / "fd_refit_r3.gate.json").read_text())
    rec |= {"candidate_sha256": hashlib.sha256(booster_bytes).hexdigest(), **changes}
    (folder / name).write_text(json.dumps(rec))
    return rec


def test_fd_gate_metrics_reads_only_the_record_that_scored_this_booster(tmp_path):
    """The number belongs to the exact bytes: another booster gets none, not a fixed 0.005."""
    model = tmp_path / "fd_model.ubj"
    assert fd_gate_metrics(model) == {}  # no model
    model.write_bytes(b"booster")
    assert fd_gate_metrics(model) == {}  # the committed records name other boosters
    records = tmp_path / "records"
    records.mkdir()
    rec = _fd_record(records, "fd_refit_r3.gate.json", b"booster")
    m = fd_gate_metrics(model, records)
    assert m["holdout_first_down_cal_err"] == round(rec["arms"]["R3"]["cal_err"], 4) == 0.0144
    assert (m["holdout_n_plays"], m["holdout_n_games"]) == (25326, 824)
    assert m["gate_record"] == "fd_refit_r3.gate.json"


def test_fd_gate_metrics_prefers_the_publish_gate_record_beside_the_model(tmp_path):
    """`rebuild_gate.py gate` writes <stem>.gate.json with a "candidate" arm; a refused one has no arms."""
    model = tmp_path / "fd_model.ubj"
    model.write_bytes(b"new")
    arm = {"brier": 0.2, "cal_err": 0.01, "mean_p": 0.4}
    _fd_record(tmp_path, "fd_model.gate.json", b"new", chosen=None, arms={"candidate": arm, "live": {}})
    assert fd_gate_metrics(model)["holdout_first_down_cal_err"] == 0.01
    _fd_record(tmp_path, "fd_model.gate.json", b"new", chosen=None, arms=None)
    assert fd_gate_metrics(model) == {}


@pytest.mark.parametrize(
    ("figure", "averaged", "pooled"),
    [("xpass", 0.0084, 0.0072), ("wp_spread", 0.0046, 0.0036), ("wp_naive", 0.0057, 0.0038)],
)
def test_panel_calibration_note_names_both_errors(figure, averaged, pooled):
    """On the published tables: the figure's caption prints the first number, the text the second."""
    note = panel_calibration_note(FIGURES / f"{figure}_calibration.csv")
    assert note == (
        f"The figure's caption averages the calibration error of its 4 panels ({averaged:.4f}). "
        f"Over all plays pooled it is {pooled:.4f}."
    )


def test_panel_calibration_note_is_silent_without_a_second_number(tmp_path):
    for one_panel in ("fg", "two_pt", "pregame_wp"):
        assert panel_calibration_note(FIGURES / f"{one_panel}_calibration.csv") == ""
    assert panel_calibration_note(tmp_path / "absent.csv") == ""


def test_calibration_caption_says_when_it_averages_panels():
    xpass = pl.read_csv(FIGURES / "xpass_calibration.csv")
    assert calibration_caption(xpass, 0.0084) == (
        "Weighted calibration error, averaged over the 4 panels: 0.0084"
    )
    fg = pl.read_csv(FIGURES / "fg_calibration.csv")
    assert calibration_caption(fg, 0.006) == "Weighted calibration error: 0.006"
