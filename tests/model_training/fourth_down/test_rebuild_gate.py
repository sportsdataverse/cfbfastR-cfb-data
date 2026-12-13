"""The fd rebuild gate's rule, metrics and row bookkeeping (the gate itself runs once, on real data)."""

import hashlib
import json
import pathlib

import numpy as np
import polars as pl

from cfb_model_build.model_training.fourth_down import rebuild_gate as g
from cfb_model_build.model_training.fourth_down.features import fd_features

FIX = (
    pathlib.Path(__file__).parent.parent.parent
    / "fixtures"
    / "model_training"
    / "fd_fixture_plays.json"
)


def test_cal_err_bins_and_weights() -> None:
    # bin 0.1 holds 3 plays with rate 1/3; bin 0.5 holds 1 play with rate 1
    p = np.array([0.1, 0.1, 0.11, 0.5])
    y = np.array([1.0, 0.0, 0.0, 1.0])
    assert abs(g.cal_err(p, y) - (3 * abs(0.1 - 1 / 3) + 1 * 0.5) / 4) < 1e-12


def test_paired_is_zero_for_identical_predictions_and_signs_a_better_arm() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 600).astype(float)
    games = np.repeat(np.arange(60), 10)
    base = np.full(600, 0.5)
    same = g.paired(y, base, base, games, n_boot=50)
    assert (
        same["brier_diff"] == 0
        and same["brier_diff_hi"] == 0
        and same["cal_err_diff"] == 0
    )
    better = g.paired(y, 0.5 + 0.4 * (y - 0.5), base, games, n_boot=50)
    assert better["brier_diff_hi"] < 0


def test_decide_needs_both_baselines_on_both_metrics() -> None:
    win = {"brier_diff_hi": -1e-4, "cal_err_diff_hi": 0.001}
    rec = {
        "arms": {"R1": {"brier": 0.20}, "R2": {"brier": 0.19}},
        "paired": {
            "R1-A": win,
            "R1-B": win,
            "R2-A": win,
            "R2-B": {**win, "cal_err_diff_hi": g.CAL_MARGIN},
        },
    }
    assert (
        g.decide(rec) == "R1" and rec["arms"]["R2"]["passed"] is False
    )  # R2 fails the margin vs B
    rec["paired"]["R1-B"] = {**win, "brier_diff_hi": 0.0}
    assert g.decide(rec) is None


def test_game_ids_follow_the_kept_rows() -> None:
    plays = pl.DataFrame(json.loads(FIX.read_text()), infer_schema_length=None)
    gid = np.arange(plays.height) + 400_000_000
    plays = plays.with_columns(pl.Series("_gid", gid, dtype=pl.Int64))
    raw = dict(
        zip(plays["_gid"].to_list(), plays["start.distance"].to_list(), strict=True)
    )
    for one_hot in (False, True):
        X, y, games = g.holdout_frame(plays, one_hot=one_hot)
        assert len(games) == len(X) == len(y) > 0
        # row order is kept, and each kept row's id points back at a raw row with its distance
        assert np.all(np.diff(games) > 0)
        assert [raw[int(k)] for k in games] == X["distance"].tolist()
        # the rows the gate scores are exactly fd_features' rows
        X0, y0 = fd_features(plays, era_onehot=one_hot)
        assert X.equals(X0) and np.array_equal(y, y0)


def test_first_down_boundary_is_gain_at_least_distance() -> None:
    dist = np.array([5, 5])
    probs = np.zeros((2, g.FD_NUM_CLASS))
    probs[0, 5 + g.FD_LABEL_OFFSET] = 1.0  # gain exactly the distance: converts
    probs[1, 4 + g.FD_LABEL_OFFSET] = 1.0  # one yard short: does not
    assert g.p_first_down(probs, dist).tolist() == [1.0, 0.0]
    labels = np.array([5, 4]) + g.FD_LABEL_OFFSET
    assert g.first_down_event(labels, dist).tolist() == [1.0, 0.0]


def test_run_refuses_a_second_look(tmp_path) -> None:
    (tmp_path / g.GATE).write_text("{}")
    assert g.run(tmp_path, tmp_path / "x", tmp_path / "y", tmp_path) == 2


def test_run_refuses_inputs_other_than_the_preregistered(tmp_path) -> None:
    for name in (g.MANIFEST, "pbp.parquet", "fd.ubj"):
        (tmp_path / name).write_text("not the registered file")
    assert g.run(tmp_path, tmp_path / "pbp.parquet", tmp_path / "fd.ubj", tmp_path) == 2


def test_r3_rule_is_non_inferiority_on_both_metrics() -> None:
    """R3 ships a refresh that is not worse: a tie passes, a worse Brier or calibration fails."""
    ok = {"brier_diff_hi": 0.0, "cal_err_diff_hi": 0.001}
    assert g.decide_r3(ok) is True  # a tie is non-inferior
    assert g.decide_r3({**ok, "brier_diff_hi": g.R3_BRIER_MARGIN}) is False
    assert g.decide_r3({**ok, "cal_err_diff_hi": g.CAL_MARGIN}) is False
    assert g.R3_UPPER_PCT == 97.5 and g.R3_BRIER_MARGIN == 0.0005  # the registered numbers


def test_paired_upper_pct_widens_with_the_percentile() -> None:
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 600).astype(float)
    games = np.repeat(np.arange(60), 10)
    p, q = rng.random(600), rng.random(600)
    lo = g.paired(y, p, q, games, n_boot=200, upper_pct=97.5)
    hi = g.paired(y, p, q, games, n_boot=200, upper_pct=98.75)
    assert hi["brier_diff_hi"] >= lo["brier_diff_hi"] and hi["brier_diff"] == lo["brier_diff"]


def test_refit_r3_refuses_a_second_look_and_unregistered_inputs(tmp_path) -> None:
    (tmp_path / g.R3_GATE).write_text("{}")
    assert g.refit_r3(tmp_path, tmp_path / "x", tmp_path / "y", tmp_path) == 2
    (tmp_path / g.R3_GATE).unlink()
    for name in (g.MANIFEST, "pbp.parquet", "fd.ubj"):
        (tmp_path / name).write_text("not the registered file")
    assert g.refit_r3(tmp_path, tmp_path / "pbp.parquet", tmp_path / "fd.ubj", tmp_path) == 2
    assert not (tmp_path / g.R3_GATE).exists()


def test_r3_pins_the_first_look_holdout_and_shipped_booster() -> None:
    """R3 re-uses the frozen holdout and baseline by sha; only the training corpus is new."""
    assert g.R3_SHA256["holdout_manifest"] == g.PREREG_SHA256["holdout_manifest"]
    assert g.R3_SHA256["shipped"] == g.PREREG_SHA256["shipped"]
    assert g.R3_SHA256["pbp"] != g.PREREG_SHA256["pbp"]


def test_refit_r3_claims_the_look_before_reading_the_holdout(tmp_path, monkeypatch) -> None:
    """A run that dies after the input check still leaves a record, so it cannot be re-run for a second look."""
    for name in (g.MANIFEST, "pbp.parquet", "fd.ubj"):
        (tmp_path / name).write_text(name)
    monkeypatch.setattr(
        g,
        "R3_SHA256",
        {"holdout_manifest": g.sha256(tmp_path / g.MANIFEST), "pbp": g.sha256(tmp_path / "pbp.parquet"),
         "shipped": g.sha256(tmp_path / "fd.ubj")},
    )

    def boom(*a, **k):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(g, "holdout_plays", boom)
    (tmp_path / g.MANIFEST).write_text(json.dumps({"game_ids": [1]}))
    g.R3_SHA256["holdout_manifest"] = g.sha256(tmp_path / g.MANIFEST)
    try:
        g.refit_r3(tmp_path, tmp_path / "pbp.parquet", tmp_path / "fd.ubj", tmp_path)
    except RuntimeError:
        pass
    rec = json.loads((tmp_path / g.R3_GATE).read_text())
    assert rec["status"] == "started" and "passed" not in rec
    assert g.refit_r3(tmp_path, tmp_path / "pbp.parquet", tmp_path / "fd.ubj", tmp_path) == 2


def _publish_record(**over) -> dict:
    rec = {
        "rule": g.PUBLISH_RULE,
        "holdout_manifest_sha256": g.PREREG_SHA256["holdout_manifest"],
        "holdout_excluded_manifest_sha256": g.PREREG_SHA256["holdout_manifest"],
        "training_seasons": [2004, 2025],
        "n_plays": g.MIN_PLAYS,
        "n_games": g.MIN_GAMES,
        "r1_baseline_sha256": g.R1_BASELINE_SHA256,
        "paired": {g.PUBLISH_PAIR: {"brier_diff_hi": 0.0004, "cal_err_diff_hi": 0.004}, g.R1_PAIR: {"brier_diff_hi": 0.0004, "cal_err_diff_hi": 0.004}},
    }
    return {**rec, **over}


def test_publish_gate_uses_r3_bars_and_its_holdout_only() -> None:
    """The publish rule is R3's non-inferiority on the frozen holdout, re-derived from the numbers."""
    assert g.publish_passed(_publish_record())
    ok = {"brier_diff_hi": 0.0004, "cal_err_diff_hi": 0.004}
    worse = {"brier_diff_hi": g.R3_BRIER_MARGIN, "cal_err_diff_hi": 0.0}
    miscal = {"brier_diff_hi": 0.0, "cal_err_diff_hi": g.CAL_MARGIN}
    for bad in (
        _publish_record(paired={g.PUBLISH_PAIR: worse, g.R1_PAIR: ok}),
        _publish_record(paired={g.PUBLISH_PAIR: miscal, g.R1_PAIR: ok}),
        _publish_record(paired={g.PUBLISH_PAIR: ok, g.R1_PAIR: worse}),  # the drift guard
        _publish_record(paired={g.PUBLISH_PAIR: ok, g.R1_PAIR: miscal}),
        _publish_record(paired={g.PUBLISH_PAIR: ok}),
        _publish_record(r1_baseline_sha256="0" * 64),
        _publish_record(paired={}),
        _publish_record(training_seasons=[2004, 2026]),
        _publish_record(training_seasons=None),
        _publish_record(holdout_manifest_sha256="0" * 64),
        _publish_record(holdout_excluded_manifest_sha256=None),
        _publish_record(rule="a looser rule"),
        _publish_record(n_plays=g.MIN_PLAYS - 1),
        _publish_record(n_games=g.MIN_GAMES - 1),
    ):
        assert not g.publish_passed({**bad, "passed": True})


class _Booster:
    def __init__(self, model_file):
        self.path, self.feature_names = model_file, ["era0", "distance"]


def _gate_inputs(tmp_path, monkeypatch, seasons=(2004, 2025)):
    (tmp_path / g.MANIFEST).write_text(json.dumps({"game_ids": [1, 2]}))
    monkeypatch.setitem(g.PREREG_SHA256, "holdout_manifest", g.sha256(tmp_path / g.MANIFEST))
    for gid in (1, 2):
        (tmp_path / f"{gid}.json").write_text("{}")
    for name in ("cand.ubj", "live.ubj", "r1.ubj"):
        (tmp_path / name).write_bytes(name.encode())
    monkeypatch.setattr(g, "R1_BASELINE_SHA256", g.sha256(tmp_path / "r1.ubj"))
    card = {"training_seasons": list(seasons), "holdout_excluded_manifest_sha256": g.sha256(tmp_path / g.MANIFEST)}
    (tmp_path / "cand.json").write_text(json.dumps(card))
    monkeypatch.setattr(g, "MIN_PLAYS", 4)
    monkeypatch.setattr(g, "MIN_GAMES", 2)
    n = 400
    X = pl.DataFrame({"distance": np.full(n, 5.0)})
    y = np.where(np.arange(n) % 2 == 0, g.FD_LABEL_OFFSET + 10, g.FD_LABEL_OFFSET)  # half reach the line
    games = np.repeat(np.arange(40), 10)
    monkeypatch.setattr(g, "holdout_plays", lambda final_dir, ids: pl.DataFrame({"x": [0]}))
    monkeypatch.setattr(g, "holdout_frame", lambda plays, one_hot: (X, y, games))
    monkeypatch.setattr(g.xgb, "Booster", _Booster)


def test_gate_publish_passes_a_candidate_no_worse_than_live(tmp_path, monkeypatch) -> None:
    _gate_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(g, "_first_down_probs", lambda booster, frames, dist: np.full(len(dist), 0.5))
    assert g.gate_publish(tmp_path / "cand.ubj", tmp_path, tmp_path / "live.ubj", tmp_path, baseline=tmp_path / "r1.ubj") == 0
    rec = json.loads((tmp_path / "cand.gate.json").read_text())
    assert rec["passed"] and rec["candidate_sha256"] == g.sha256(tmp_path / "cand.ubj")
    assert rec["incumbent_sha256"] == g.sha256(tmp_path / "live.ubj") and rec["n_games"] == 40
    assert g.check_publish_gate(tmp_path / "cand.ubj", tmp_path / "live.ubj")["passed"]


def test_gate_publish_refuses_a_worse_candidate(tmp_path, monkeypatch) -> None:
    _gate_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(
        g, "_first_down_probs",
        lambda booster, frames, dist: np.full(len(dist), 0.9 if booster.path.endswith("cand.ubj") else 0.5),
    )
    assert g.gate_publish(tmp_path / "cand.ubj", tmp_path, tmp_path / "live.ubj", tmp_path, baseline=tmp_path / "r1.ubj") == 3
    assert not json.loads((tmp_path / "cand.gate.json").read_text())["passed"]


def test_gate_publish_refuses_a_fit_on_the_holdout_season_or_a_partial_holdout(tmp_path, monkeypatch) -> None:
    _gate_inputs(tmp_path, monkeypatch, seasons=(2004, 2026))
    assert g.gate_publish(tmp_path / "cand.ubj", tmp_path, tmp_path / "live.ubj", tmp_path, baseline=tmp_path / "r1.ubj") == 3
    assert "do not end before 2026" in json.loads((tmp_path / "cand.gate.json").read_text())["refused"]
    card = {"training_seasons": [2004, 2025]}
    (tmp_path / "cand.json").write_text(json.dumps(card))  # not fit with --exclude-holdout
    assert g.gate_publish(tmp_path / "cand.ubj", tmp_path, tmp_path / "live.ubj", tmp_path, baseline=tmp_path / "r1.ubj") == 3
    assert "--exclude-holdout" in json.loads((tmp_path / "cand.gate.json").read_text())["refused"]
    card["holdout_excluded_manifest_sha256"] = g.sha256(tmp_path / g.MANIFEST)
    (tmp_path / "cand.json").write_text(json.dumps(card))
    (tmp_path / "2.json").unlink()
    assert g.gate_publish(tmp_path / "cand.ubj", tmp_path, tmp_path / "live.ubj", tmp_path, baseline=tmp_path / "r1.ubj") == 3
    assert "1 of the 2 frozen holdout games" in json.loads((tmp_path / "cand.gate.json").read_text())["refused"]


def test_first_down_probs_scores_each_booster_in_its_own_era_encoding() -> None:
    class Fake:
        def __init__(self, cols):
            self.feature_names, self.seen = cols, None

        def predict(self, dm):
            self.seen = dm.feature_names
            return np.full((dm.num_row(), g.FD_NUM_CLASS), 1 / g.FD_NUM_CLASS)

    frames = {False: pl.DataFrame({"era": [1.0], "distance": [5.0]}),
              True: pl.DataFrame({"era_1": [1.0], "distance": [5.0]})}
    for cols in (["era", "distance"], ["era_1", "distance"]):
        b = Fake(cols)
        g._first_down_probs(b, frames, np.array([5.0]))
        assert b.seen == cols


def test_gate_publish_refuses_a_candidate_in_another_era_encoding(tmp_path, monkeypatch) -> None:
    """Real boosters: sdv-py serves fd_model with the live booster's one-hot era, so an ordinal fit is refused."""
    import xgboost as xgb

    real = xgb.Booster
    _gate_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(g.xgb, "Booster", real)
    for name, cols in (("cand.ubj", ["era", "distance"]), ("live.ubj", ["era0", "distance"]),
                       ("r1.ubj", ["era0", "distance"])):
        X = pl.DataFrame({c: [0.0, 1.0] for c in cols}).to_pandas()
        xgb.train({"objective": "reg:squarederror"}, xgb.DMatrix(X, label=[0.0, 1.0]), 1).save_model(
            str(tmp_path / name)
        )
    monkeypatch.setattr(g, "R1_BASELINE_SHA256", g.sha256(tmp_path / "r1.ubj"))
    assert g.gate_publish(tmp_path / "cand.ubj", tmp_path, tmp_path / "live.ubj", tmp_path, baseline=tmp_path / "r1.ubj") == 3
    assert "are not the live booster's" in json.loads((tmp_path / "cand.gate.json").read_text())["refused"]


def test_gate_publish_refuses_a_candidate_that_beats_live_but_drifted_from_r1(tmp_path, monkeypatch) -> None:
    """Owner 2026-12-13, "Pin R1 too": non-inferior to the live booster is not enough."""
    _gate_inputs(tmp_path, monkeypatch)
    p = {"cand.ubj": 0.7, "live.ubj": 0.9, "r1.ubj": 0.5}  # half the plays convert: 0.5 is calibrated
    monkeypatch.setattr(g, "_first_down_probs", lambda b, frames, dist: np.full(len(dist), p[pathlib.Path(b.path).name]))
    assert g.gate_publish(tmp_path / "cand.ubj", tmp_path, tmp_path / "live.ubj", tmp_path, baseline=tmp_path / "r1.ubj") == 3
    rec = json.loads((tmp_path / "cand.gate.json").read_text())
    assert g.decide_r3(rec["paired"][g.PUBLISH_PAIR]) and not g.decide_r3(rec["paired"][g.R1_PAIR])
    assert not rec["passed"]


def test_pipeline_downloads_the_asset_the_gate_pins() -> None:
    wf = pathlib.Path(__file__).parents[3] / ".github" / "workflows" / "cfb_model_pipeline.yml"
    assert f"releases/download/cfb_model_artifacts/{g.R1_BASELINE_ASSET}" in wf.read_text(encoding="utf-8")


def test_gate_publish_refuses_a_missing_baseline_with_a_record(tmp_path, monkeypatch) -> None:
    _gate_inputs(tmp_path, monkeypatch)
    (tmp_path / "r1.ubj").unlink()
    assert g.gate_publish(tmp_path / "cand.ubj", tmp_path, tmp_path / "live.ubj", tmp_path, baseline=tmp_path / "r1.ubj") == 3
    assert "not the pinned R1 baseline" in json.loads((tmp_path / "cand.gate.json").read_text())["refused"]


def test_gate_publish_refuses_a_baseline_that_is_not_the_pinned_r1(tmp_path, monkeypatch) -> None:
    _gate_inputs(tmp_path, monkeypatch)
    (tmp_path / "r1.ubj").write_bytes(b"some other booster")
    assert g.gate_publish(tmp_path / "cand.ubj", tmp_path, tmp_path / "live.ubj", tmp_path, baseline=tmp_path / "r1.ubj") == 3
    assert "not the pinned R1 baseline" in json.loads((tmp_path / "cand.gate.json").read_text())["refused"]


def test_r1_baseline_is_the_booster_r1_kept() -> None:
    """Against the committed R1 and R3 records, not the constant it is defined from."""
    fd = pathlib.Path(__file__).parents[3] / "models" / "fourth_down"
    for rec in ("fd_rebuild.gate.json", "fd_refit_r3.gate.json"):
        assert json.loads((fd / rec).read_text(encoding="utf-8"))["shipped_sha256"] == g.R1_BASELINE_SHA256


def test_registered_2027_holdout_is_refused_as_training_data(monkeypatch) -> None:
    """While 2027 is a registered holdout no fit may train on it, also after 2026 stops being the active one."""
    assert 2027 in g.RESERVED_SEASONS and not g._trains_on_reserved([2004, 2025])
    for bad in ([2004, 2026], [2027, 2027], [2027, 2025], None, [None, 2025]):
        assert g._trains_on_reserved(bad)
    monkeypatch.setattr(g, "HOLDOUT_SEASON", 2030)  # a later active holdout: 2027 is still reserved
    monkeypatch.setattr(g, "RESERVED_SEASONS", (2030, *g.NEXT_HOLDOUTS))
    assert g._trains_on_reserved([2025, 2028]) and not g._trains_on_reserved([2028, 2029])


def test_2027_preregistration_is_committed_and_pinned() -> None:
    doc, pinned = g.NEXT_HOLDOUTS[2027]
    body = (pathlib.Path(__file__).parents[3] / doc).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(body).hexdigest() == pinned == g.HOLDOUT_2027_PREREG_SHA256
    assert b"Committed 2026-12-13, before any 2027 game is played" in body


def _schedule(tmp_path, last_date: str, monkeypatch=None):
    if monkeypatch is not None:  # freeze compares against today: pin it to just after the 2027 season

        class _Now(g.datetime):
            @classmethod
            def now(cls, tz=None):
                return g.datetime(2027, 12, 20, tzinfo=tz)

        monkeypatch.setattr(g, "datetime", _Now)
    final = tmp_path / "cfb" / "json" / "final"
    final.mkdir(parents=True)
    pl.DataFrame({"id": [7, 8], "season": [2027, 2027], "season_type": [2, 2], "date": ["2027-09-01T23:00Z", last_date]}).write_parquet(
        tmp_path / "cfb" / "cfb_schedule_master.parquet"
    )
    return final


def test_freeze_refuses_an_edited_preregistration(tmp_path, monkeypatch, capsys) -> None:
    final = _schedule(tmp_path, "2027-11-30T20:00Z", monkeypatch)
    monkeypatch.setattr(g, "holdout_games", lambda final_dir, season: [7, 8])
    monkeypatch.setattr(g, "MIN_GAMES", 2)
    monkeypatch.setitem(g.NEXT_HOLDOUTS, 2027, (g.NEXT_HOLDOUTS[2027][0], "0" * 64))
    assert g.freeze(final, tmp_path, 2027) == 2 and not (tmp_path / "fd_holdout_2027.json").exists()
    assert "not the pinned pre-registration" in capsys.readouterr().out


def test_freeze_refuses_an_unposted_or_partial_schedule(tmp_path, monkeypatch, capsys) -> None:
    """No 2027 rows (today), a schedule ending before mid-November, or a last kickoff inside the buffer."""
    monkeypatch.setattr(g, "holdout_games", lambda final_dir, season: [7, 8])
    monkeypatch.setattr(g, "MIN_GAMES", 2)
    for i, last in enumerate(("2027-10-01T20:00Z", "2027-12-18T20:00Z")):  # partial; inside the 7-day buffer
        final = _schedule(tmp_path / str(i), last, monkeypatch)
        assert g.freeze(final, tmp_path, 2027) == 2 and "is not over" in capsys.readouterr().out
    final = tmp_path / "none" / "cfb" / "json" / "final"
    final.mkdir(parents=True)
    pl.DataFrame({"id": [1], "season": [2026], "season_type": [2], "date": ["2026-11-30T20:00Z"]}).write_parquet(
        tmp_path / "none" / "cfb" / "cfb_schedule_master.parquet"
    )
    assert g.freeze(final, tmp_path, 2027) == 2 and "is not over" in capsys.readouterr().out
    assert not (tmp_path / "fd_holdout_2027.json").exists()


def test_freeze_refuses_2027_before_the_regular_season_ends(tmp_path, monkeypatch, capsys) -> None:
    """Freezing mid-season would spend H27 on a partial season, and a holdout is frozen once."""
    final = _schedule(tmp_path, "2099-12-01T20:00Z", monkeypatch)
    monkeypatch.setattr(g, "holdout_games", lambda final_dir, season: [7, 8])
    monkeypatch.setattr(g, "MIN_GAMES", 2)
    assert g.freeze(final, tmp_path, 2027) == 2 and not (tmp_path / "fd_holdout_2027.json").exists()
    assert "is not over" in capsys.readouterr().out


def test_freeze_refuses_a_holdout_below_the_game_floor(tmp_path, monkeypatch, capsys) -> None:
    final = _schedule(tmp_path, "2027-11-30T20:00Z", monkeypatch)  # a schedule already over
    monkeypatch.setattr(g, "holdout_games", lambda final_dir, season: [7])
    monkeypatch.setattr(g, "MIN_GAMES", 2)
    assert g.freeze(final, tmp_path, 2027) == 2 and not (tmp_path / "fd_holdout_2027.json").exists()
    assert "below the 2-game floor" in capsys.readouterr().out


def test_freeze_writes_a_registered_holdout_once(tmp_path, monkeypatch) -> None:
    final = _schedule(tmp_path, "2027-11-30T20:00Z", monkeypatch)  # a schedule already over
    monkeypatch.setattr(g, "holdout_games", lambda final_dir, season: [7, 8])
    monkeypatch.setattr(g, "MIN_GAMES", 2)
    assert g.freeze(final, tmp_path, 2027) == 0
    body = json.loads((tmp_path / "fd_holdout_2027.json").read_text())
    assert body["season"] == 2027 and body["game_ids"] == [7, 8]
    assert g.freeze(final, tmp_path, 2027) == 2  # frozen once
    assert g.freeze(final, tmp_path, 2031) == 2  # not registered
    (tmp_path / g.MANIFEST).write_text("{}")
    assert g.freeze(final, tmp_path) == 2  # the 2026 manifest is never rewritten
