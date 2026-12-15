"""EP half feature (ACC-2026-0311): the opt-in feature set, the gate's helpers and the committed record."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cfb_model_build.model_training import constants as C
from cfb_model_build.model_training import ep_half_gate as g
from cfb_model_build.model_training.cli import build_parser
from cfb_model_build.model_training.features import ep_matrix
from cfb_model_build.model_training.train_ep import train_ep

RECORD = Path(__file__).resolve().parents[2] / "models" / "ep" / "ep_half.gate.json"


def _frame(n=280):
    rng = np.random.default_rng(311)
    rows = {src: rng.random(n) for src in C.EP_SOURCE.values()}
    rows.update(label=rng.integers(0, 7, n), ScoreDiff_W=rng.random(n), period=np.arange(n) % 4 + 1)
    return pl.DataFrame(rows)


def test_half_feature_set_is_the_shipped_eight_plus_the_half():
    assert C.EP_FEATURE_SETS["shipped"] == C.EP_FEATURES
    assert C.EP_HALF_FEATURES == [*C.EP_FEATURES, "is_second_half"]


def test_ep_matrix_half_reads_the_period():
    df = _frame(8)
    X, y, w = ep_matrix(df, feature_set="half")
    assert list(X.columns) == C.EP_HALF_FEATURES
    assert X["is_second_half"].tolist() == [0, 0, 1, 1, 0, 0, 1, 1]
    X8, _, _ = ep_matrix(df)
    assert list(X8.columns) == C.EP_FEATURES  # the default stays the shipped contract
    with pytest.raises(ValueError, match="Unknown EP feature set"):
        ep_matrix(df, feature_set="period")
    with pytest.raises(ValueError, match="era_onehot"):
        ep_matrix(df, feature_set="half", era_onehot=True)


def test_train_ep_half_fits_nine_features():
    m = train_ep(_frame(), nrounds=3, feature_set="half")
    assert list(m.feature_names) == C.EP_HALF_FEATURES


def test_cli_train_ep_defaults_to_the_shipped_set():
    p = build_parser()
    assert p.parse_args(["train-ep", "--out", "x.ubj"]).features == "shipped"
    assert p.parse_args(["train-ep", "--out", "x.ubj", "--features", "half"]).features == "half"
    assert p.parse_args(["loso", "--model", "ep", "--ep-features", "half"]).ep_features == "half"


def test_end_of_half_cells():
    period = np.array([2, 2, 2, 2, 4, 4, 1, 3, 2])
    secs = np.array([0, 15, 16, 120, 1, 105.5, 10, 10, 121])
    assert g.eoh_cell(period, secs).tolist() == [0, 0, 1, 7, 8, 15, -1, -1, -1]


def test_cal_err_is_n_weighted_gap():
    n = np.array([2.0, 0.0, 6.0])
    # cell means: EP 1.0 vs 2.0 (gap 1), empty, EP 0.5 vs 0.0 (gap 0.5)
    assert g.cal_err(n, np.array([2.0, 0.0, 3.0]), np.array([4.0, 0.0, 0.0])) == pytest.approx((2 * 1 + 6 * 0.5) / 8)


def test_compare_of_identical_arms_is_zero():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(7), 500)
    frame = {
        "game": np.repeat(np.arange(50), 10),
        "period": rng.integers(1, 5, 500),
        "secs": rng.integers(0, 900, 500).astype(float),
        "y": rng.integers(0, 7, 500),
        "P_inc": P,
        "P_cand": P,
    }
    r = g.compare(frame, g.boot_weights(50, n_boot=20))
    for block in r["logloss"].values():
        assert block["diff_cand_minus_inc"] == {"point": 0.0, "lo_2.5": 0.0, "hi_97.5": 0.0}
    assert r["end_of_half_cal_err"]["diff_cand_minus_inc"]["hi_97.5"] == 0.0
    assert r["rest_ep_cal_mae"]["diff_cand_minus_inc"] == {"point": 0.0, "lo_2.5": 0.0, "hi_97.5": 0.0}


def test_compare_credits_the_better_arm():
    """cand puts 0.9 on the realized class, inc is uniform: cand's log loss must win, with an interval below 0."""
    rng = np.random.default_rng(1)
    y = rng.integers(0, 7, 600)
    inc = np.full((600, 7), 1 / 7)
    cand = np.full((600, 7), 0.1 / 6)
    cand[np.arange(600), y] = 0.9
    frame = {
        "game": np.repeat(np.arange(60), 10),
        "period": np.tile([1, 2, 3, 4], 150),
        "secs": np.tile([60.0, 60.0, 900.0, 60.0], 150),
        "y": y,
        "P_inc": inc,
        "P_cand": cand,
    }
    r = g.compare(frame, g.boot_weights(60, n_boot=50))
    for block in r["logloss"].values():
        assert block["cand"] < block["inc"]
        assert block["diff_cand_minus_inc"]["hi_97.5"] < 0


def test_loso_cv_passes_the_feature_set(monkeypatch):
    from cfb_model_build.model_training import validate

    seen = []
    real = train_ep

    def spy(df, nrounds=C.EP_NROUNDS, *, feature_set="shipped"):
        seen.append(feature_set)
        return real(df, nrounds=2, feature_set=feature_set)

    monkeypatch.setattr("cfb_model_build.model_training.train_ep.train_ep", spy)
    df = _frame().with_columns(season=pl.Series(np.arange(280) % 2 + 2024))
    res = validate.loso_cv(df, "ep", log=lambda *_: None, ep_feature_set="half")
    assert seen == ["half", "half"]
    assert res["oof"].height == 280


def _oof(label, season, ep):
    return pl.DataFrame({"season": season, "y": label, "ep_pred": ep, "realized": g.SCORES[label]})


def test_loso_regions_refuses_a_misaligned_frame():
    label = np.array([0, 6, 2, 1])
    season = np.array([2024, 2024, 2025, 2025])
    period = np.array([2, 1, 4, 3])
    secs = np.array([10.0, 1000.0, 20.0, 1000.0])
    ok = g.loso_regions(_oof(label, season, g.SCORES[label].astype(float)), period, secs, label, season)
    assert ok["end_of_half_cal_err"] == 0.0 and ok["rest_ep_cal_mae"] == 0.0 and ok["n_end_of_half"] == 2
    off = _oof(label, season, g.SCORES[label] + 1.0)
    assert g.loso_regions(off, period, secs, label, season)["end_of_half_cal_err"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="line up"):
        g.loso_regions(_oof(label[::-1], season, g.SCORES[label[::-1]]), period, secs, label, season)
    with pytest.raises(ValueError, match="line up"):
        g.loso_regions(_oof(label, season[::-1], g.SCORES[label]), period, secs, label, season)


def test_card_names_the_feature_set(tmp_path, monkeypatch):
    from cfb_model_build.model_training import cli

    from cfb_model_build.model_training import train_ep as te

    pbp = tmp_path / "pbp.parquet"
    _frame(70).with_columns(season=pl.lit(2024)).write_parquet(pbp)
    monkeypatch.setattr(cli, "add_winner", lambda df: df)
    monkeypatch.setattr(te, "train_ep", lambda df, **kw: train_ep(df, nrounds=2, **kw))
    out = tmp_path / "ep.ubj"
    assert cli.main(["train-ep", "--pbp", str(pbp), "--out", str(out), "--features", "half"]) == 0
    card = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert card["features"] == C.EP_HALF_FEATURES
    assert "train-ep --features half" in card["in_sample_reason"]


def test_code_version_reports_the_checkout():
    v = g.code_version()
    assert set(v) == {"code_sha", "code_dirty"}
    assert v["code_sha"] is None or len(v["code_sha"]) == 40


def test_committed_record_rederives_its_decision():
    """The 2026-12-15 run (models/ep/ep_half.gate.json): the half feature FAILED its pre-registered gates."""
    rec = json.loads(RECORD.read_text(encoding="utf-8"))
    d = g.decide(rec)
    assert d == rec["decision"]
    assert d["passed"] is False
    assert d["gates"] == {
        "G1_eoh_cal": True,
        "G1_eoh_logloss": True,
        "G2_rest_logloss": True,
        "G2_rest_cal": False,
        "G3_all_logloss": True,
        "G4_loso_cal": False,
        "G4_loso_logloss": True,
    }
    assert rec["margins"] == {"logloss": g.LOGLOSS_MARGIN, "cal": g.CAL_MARGIN, "loso_cal_mae_bound": g.LOSO_CAL_MAE_BOUND}
    assert rec["corpus"]["sha256"] == "2792b17e8a15c1d7d5dd02721e66a1a9bad2c7e19bcca0e0c9f436bcb6de2410"
    assert rec["arms"]["cand"]["features"] == C.EP_HALF_FEATURES
    assert rec["env"]["device"] == "cuda" and rec["candidate"]["card"]["xgb_device"] == "cuda"
