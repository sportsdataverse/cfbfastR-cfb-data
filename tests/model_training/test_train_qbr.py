"""xQBR trainer: served-feature join, the game-clustered gate, the choice rule, the publish check."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import xgboost as xgb
from cfb_model_build.model_training import train_qbr as T
from cfb_model_build.model_training.qbr_labels import parse_week

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "model_training"


def test_parse_week_reads_ids_and_qbr_from_a_real_payload():
    payload = json.loads((FIX / "qbr_week_2024_w1_sample.json").read_text())
    rows = parse_week(payload, 2024, 2, 1)
    assert [r["game_id"] for r in rows] == [401628460, 401632062, 401643776]
    assert [r["QBR"] for r in rows] == [65.613, 94.469, 85.816]
    assert all(isinstance(r["athlete_id"], int) and r["TQBR"] is not None for r in rows)


def test_parse_week_refuses_a_second_page():
    with pytest.raises(ValueError, match="pages"):
        parse_week({"pageCount": 2, "items": []}, 2024, 2, 1)


def test_gate_resamples_whole_games():
    """99 improved rows in one game, 1 worse row in another: a row-level bootstrap would
    pass (mean -9.8, tight CI); resampling the two games leaves {B, B} a quarter of the
    time, so the upper bound is the worse game's +10 and the gate must not pass."""
    y = np.zeros(100)
    inc = np.full(100, np.sqrt(10.0))
    arm = np.zeros(100)
    arm[99] = np.sqrt(20.0)
    games = np.array([1] * 99 + [2])
    g = T.paired_gate(y, arm, inc, games)
    assert g["delta_mse"] == pytest.approx(-9.8) and g["n_games"] == 2
    assert g["ci_hi"] == pytest.approx(10.0)


def test_gate_is_strict_an_identical_model_never_passes():
    rng = np.random.default_rng(1)
    y, p = rng.normal(50, 20, 600), rng.normal(50, 20, 600)
    g = T.paired_gate(y, p, p, np.arange(600) // 2)
    assert g["delta_mse"] == 0 and g["ci_hi"] == 0  # not < 0


@pytest.mark.parametrize(
    ("ns", "sp", "want"),
    [
        ((True, 14.00), (True, 13.80), "no_spread"),  # costs 0.20 <= 0.30
        ((True, 14.00), (True, 13.50), "spread"),  # costs 0.50 > 0.30
        ((True, 99.00), (False, 1.00), "no_spread"),  # spread failed its gate
        ((False, 1.00), (True, 99.00), "spread"),
        ((False, 1.00), (False, 1.00), None),
    ],
)
def test_choice_rule(ns, sp, want):
    res = {
        "no_spread": {"passed": ns[0], "rmse": ns[1]},
        "spread": {"passed": sp[0], "rmse": sp[1]},
    }
    assert T.choose(res) == want


def _booster(path: Path) -> Path:
    X = np.random.default_rng(0).random((50, 2))
    xgb.train(
        {"objective": "reg:squarederror"}, xgb.DMatrix(X, label=X[:, 0]), 2
    ).save_model(str(path))
    return path


def _record(model: Path, incumbent: Path, **over) -> dict:
    """A record that meets the gate; ``over`` breaks one piece of it."""
    arm = {"ci_hi": -1.0, "n": T.MIN_HOLDOUT}
    rec = {
        "passed": True,
        "candidate_sha256": T.sha256(model),
        "incumbent_sha256": T.sha256(incumbent),
        "chosen": "no_spread",
        "arms": {"no_spread": arm},
        "holdout": {**T.HOLDOUT, "weeks": list(T.HOLDOUT["weeks"]), "match_rate": T.MIN_MATCH_RATE},
    }
    for k, v in over.items():
        if k in arm:
            arm[k] = v
        elif k in ("match_rate", "weeks", "season", "season_type"):
            rec["holdout"][k] = v
        else:
            rec[k] = v
    return rec


def test_check_gate_refuses_missing_failed_and_swapped_models(tmp_path):
    """Never loosen these checks to publish a model; a changed gate is a new PREREG."""
    m, inc = _booster(tmp_path / "qbr.ubj"), tmp_path / "inc.ubj"
    inc.write_bytes(b"the incumbent")  # _booster is seeded: a second one is the same bytes
    with pytest.raises(RuntimeError, match="no gate record"):
        T.check_gate(m, inc)
    rec = tmp_path / "qbr.gate.json"
    cases = [
        ({"passed": False}, "passed=False"),
        ({"candidate_sha256": "0" * 64}, "sha256 differs"),
        ({"ci_hi": 0.0}, "do not meet the gate"),  # a tie is not a win
        ({"n": T.MIN_HOLDOUT - 1}, "do not meet the gate"),
        ({"match_rate": T.MIN_MATCH_RATE - 0.01}, "do not meet the gate"),
        ({"weeks": [1, 2, 3, 4, 5]}, "holdout other than"),
        ({"incumbent_sha256": "0" * 64}, "other than the incumbent"),
    ]
    for over, msg in cases:
        rec.write_text(json.dumps(_record(m, inc, **over)))
        with pytest.raises(RuntimeError, match=msg):
            T.check_gate(m, inc)
    rec.write_text(json.dumps(_record(m, inc)))
    assert T.check_gate(m, inc)["passed"] is True


def test_check_gate_after_the_swap_reads_the_replaced_model_from_the_bundle(tmp_path):
    """Once sdv-py ships the candidate, the installed bundle IS the candidate.

    The model it beat is then named by the bundle's own gate record (sdv-py pins it in
    test_qbr_model_gate), so publishing from either side of the lock bump works, and a
    record gated against some other model is still refused.
    """
    m, old = _booster(tmp_path / "qbr.ubj"), tmp_path / "old.ubj"
    old.write_bytes(b"the replaced model")
    (tmp_path / "qbr.gate.json").write_text(json.dumps(_record(m, old)))
    bundle = tmp_path / "site" / "qbr_model.ubj"
    bundle.parent.mkdir()
    bundle.write_bytes(m.read_bytes())
    with pytest.raises(RuntimeError, match="other than the incumbent"):
        T.check_gate(m, bundle)  # no shipped record: nothing says what it replaced
    bundle.with_suffix(".gate.json").write_text(json.dumps(_record(m, old)))
    assert T.check_gate(m, bundle)["passed"] is True
    bundle.with_suffix(".gate.json").write_text(json.dumps(_record(m, old, incumbent_sha256="0" * 64)))
    with pytest.raises(RuntimeError, match="other than the incumbent"):
        T.check_gate(m, bundle)


def _write_season(root: Path, season: int, games: list[int], rng) -> None:
    """One adv_passing + pbp parquet pair: two passers per game, ids recoverable from pbp."""
    adv, pbp = [], []
    for g in games:
        for t in (1, 2):
            name, pid = f"qb{g}_{t}", g * 10 + t
            feats = {f: float(rng.normal()) for f in T.SERVED[:6]}
            adv.append(
                {
                    "game_id": g,
                    "pos_team_id": t,
                    "passer_player_name": name,
                    "season": season,
                    **feats,
                    "era0": 0,
                    "era1": 0,
                    "era2": 0,
                    "era3": 1,
                    "exp_qbr": 50.0,
                }
            )
            pbp += [
                {
                    "game_id": g,
                    "pos_team_id": t,
                    "passer_player_name": name,
                    "passer_player_id": pid,
                }
            ] * 3
    for ds, rows, stem in (
        ("adv_passing", adv, "adv_passing"),
        ("pbp", pbp, "play_by_play"),
    ):
        d = root / ds / "parquet"
        d.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows).write_parquet(d / f"{stem}_{season}.parquet")


def test_served_features_takes_the_id_mode_and_drops_ambiguous_rows(tmp_path):
    _write_season(tmp_path, 2025, [7], np.random.default_rng(0))
    p = tmp_path / "pbp" / "parquet" / "play_by_play_2025.parquet"
    pbp = pl.read_parquet(p)
    # a stray wrong id on one play: the mode still wins
    pbp = pl.concat(
        [pbp, pbp.head(1).with_columns(passer_player_id=pl.lit(999, pl.Int64))]
    )
    # a second spelling of qb7_1 on team 1 maps to the same athlete -> ambiguous, both dropped
    adv = pl.read_parquet(
        tmp_path / "adv_passing" / "parquet" / "adv_passing_2025.parquet"
    )
    adv = pl.concat(
        [adv, adv.head(1).with_columns(passer_player_name=pl.lit("Q. B. Seven"))]
    )
    pbp = pl.concat(
        [pbp, pbp.head(1).with_columns(passer_player_name=pl.lit("Q. B. Seven"))]
    )
    adv.write_parquet(tmp_path / "adv_passing" / "parquet" / "adv_passing_2025.parquet")
    pbp.write_parquet(p)
    out, stats = T.served_features(tmp_path, [2025])
    assert out["athlete_id"].to_list() == [72]
    assert stats == {"adv_rows": 3, "no_athlete_id": 0, "ambiguous_dropped": 2}
    assert out.schema["athlete_id"] == pl.Int64


def _toy_corpus(tmp_path, monkeypatch, n_holdout_games=300):
    """Two train seasons + a 2026 holdout (300 games = 600 QB-games >= MIN_HOLDOUT)."""
    rng = np.random.default_rng(3)
    monkeypatch.setattr(T, "TRAIN_SEASONS", (2024, 2025))
    seasons = {
        2024: list(range(1000, 1400)),
        2025: list(range(2000, 2400)),
        2026: list(range(3000, 3000 + n_holdout_games)),
    }
    for s, g in seasons.items():
        _write_season(tmp_path, s, g, rng)
    feats, _ = T.served_features(tmp_path, list(seasons))
    # the label is a smooth function of the served features, so a retrain learns it
    lab = (
        pl.DataFrame(
            [
                {
                    "season": s,
                    "season_type": 2,
                    "week": 1 + i % 4,
                    "game_id": g,
                    "athlete_id": g * 10 + t,
                }
                for s, games in seasons.items()
                for i, g in enumerate(games)
                for t in (1, 2)
            ]
        )
        .join(
            feats.select("game_id", "athlete_id", "qbr_epa", "rush_epa"),
            on=["game_id", "athlete_id"],
        )
        .with_columns(
            QBR=50 + 20 * pl.col("qbr_epa") + 10 * pl.col("rush_epa"),
            TQBR=50 + 20 * pl.col("qbr_epa"),
        )
    )
    lp = tmp_path / "labels.parquet"
    lab.drop("qbr_epa", "rush_epa").write_parquet(lp)
    return lp


def _flat_incumbent(tmp_path) -> Path:
    """An incumbent that predicts a constant: any retrain on the served features beats it."""
    X = pl.DataFrame({f: np.zeros(10) for f in T.SERVED}).to_pandas()
    inc = tmp_path / "flat.ubj"
    xgb.train({"objective": "reg:squarederror"}, xgb.DMatrix(X, label=np.zeros(10)), 1).save_model(str(inc))
    return inc


def test_train_qbr_ships_a_passing_arm_with_its_record(tmp_path, monkeypatch):
    lp = _toy_corpus(tmp_path, monkeypatch)
    inc = _flat_incumbent(tmp_path)
    out = tmp_path / "art" / "qbr.ubj"
    assert T.train_qbr(tmp_path, lp, inc, out) == 0
    rec = T.check_gate(out, inc)
    assert rec["join"] == {"adv_rows": 2200, "no_athlete_id": 0, "ambiguous_dropped": 0}
    assert rec["holdout"]["train_match_rate_by_season"] == {"2024": 1.0, "2025": 1.0}
    assert (
        rec["chosen"] == "no_spread"
    )  # spread carries no signal here, so it cannot cost > 0.30
    assert (
        rec["holdout"]["holdout_matched"] == 600 and rec["holdout"]["match_rate"] == 1.0
    )
    part = pl.read_parquet(out.parent / "qbr_partition.parquet")
    assert set(part.filter(pl.col("split") == "holdout")["season"]) == {2026}
    assert set(part.filter(pl.col("split") == "train")["season"]) == {2024, 2025}
    m = xgb.Booster()
    m.load_model(str(out))
    assert "spread" not in m.feature_names and "rush_epa" in m.feature_names
    assert (out.parent / "loso_qbr_oof.parquet").exists()
    card = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert card["holdout_seasons"] == [2026, 2026] and card["holdout_weeks"] == [1, 4]
    assert "weeks 1-4" in card["holdout_scope"] and "in_sample" not in card
    assert card["training_seasons"][1] < 2026


def test_train_qbr_writes_no_model_when_nothing_beats_the_incumbent(tmp_path, monkeypatch):
    lp = _toy_corpus(tmp_path, monkeypatch)
    # an incumbent fitted on train AND holdout has seen the answers: no arm beats it
    feats, _ = T.served_features(tmp_path, [2024, 2025, 2026])
    frame, _ = T.labelled(feats, pl.read_parquet(lp))
    inc = tmp_path / "inc.ubj"
    T.fit(frame, T.ARMS["no_spread"]).save_model(str(inc))
    out = tmp_path / "art" / "qbr.ubj"
    out.parent.mkdir()
    out.write_bytes(b"a previous run's model")  # must not survive a failing run
    assert T.train_qbr(tmp_path, lp, inc, out) == T.GATE_EXIT
    assert not out.exists()
    rec = json.loads(out.with_suffix(".gate.json").read_text())
    assert rec["passed"] is False and rec["chosen"] is None
    assert rec["arms"]["no_spread"]["ci_hi"] > 0 and rec["arms"]["spread"]["ci_hi"] > 0


def test_an_arm_identical_to_the_incumbent_does_not_pass(tmp_path, monkeypatch):
    """Retraining the same recipe on the same rows reproduces the incumbent bit for bit;
    a tie is not a win, so a re-run with nothing new can never publish."""
    lp = _toy_corpus(tmp_path, monkeypatch)
    feats, _ = T.served_features(tmp_path, [2024, 2025, 2026])
    frame, stats = T.labelled(feats, pl.read_parquet(lp))
    inc = T.fit(frame.filter(pl.col("split") == "train"), T.ARMS["no_spread"])
    results, _ = T.evaluate(frame, stats, inc)
    assert results["no_spread"]["delta_mse"] == 0 and results["no_spread"]["passed"] is False


@pytest.mark.parametrize("case", ["too_few_rows", "too_many_unmatched_labels", "no_holdout_rows"])
def test_a_better_arm_still_fails_below_the_size_or_match_floor(tmp_path, monkeypatch, case):
    """PREREG section 4: passing also needs >= MIN_HOLDOUT matched QB-games and a label
    match rate >= MIN_MATCH_RATE, whatever the CI says. Never lower either floor to let
    a model through; a changed floor is a new pre-registration."""
    lp = _toy_corpus(tmp_path, monkeypatch, n_holdout_games=240 if case == "too_few_rows" else 300)
    lab = pl.read_parquet(lp)
    if case == "too_many_unmatched_labels":  # 600 matched of 660 labels = 0.909
        ghosts = lab.filter(pl.col("season") == 2026).head(60).with_columns(athlete_id=pl.col("athlete_id") + 10**7)
        pl.concat([lab, ghosts]).write_parquet(lp)
    if case == "no_holdout_rows":  # every holdout label fails to join
        lab.with_columns(
            athlete_id=pl.when(pl.col("season") == 2026).then(pl.col("athlete_id") + 10**7).otherwise(pl.col("athlete_id"))
        ).write_parquet(lp)
    inc, out = _flat_incumbent(tmp_path), tmp_path / "art" / "qbr.ubj"
    assert T.train_qbr(tmp_path, lp, inc, out) == T.GATE_EXIT
    rec = json.loads(out.with_suffix(".gate.json").read_text())
    assert rec["passed"] is False and not out.exists()
    if case != "no_holdout_rows":  # the floor, not the model, is what stopped it
        monkeypatch.setattr(T, "MIN_HOLDOUT", 1)
        monkeypatch.setattr(T, "MIN_MATCH_RATE", 0.0)
        assert T.train_qbr(tmp_path, lp, inc, out) == 0


# --- R2: a fresh holdout for an already-fit candidate (PREREG_xqbr_regate_2026_r2.md) ---------


def _qbr_payload(rows):
    """A weekly ESPN QBR payload: ids only in the $ref links, as ESPN ships them."""
    base = "http://sports.core.api.espn.com/v2/sports/football/leagues/college-football"
    return {
        "pageCount": 1,
        "items": [
            {
                "event": {"$ref": f"{base}/events/{g}?lang=en"},
                "athlete": {"$ref": f"{base}/seasons/2026/athletes/{a}?lang=en"},
                "team": {"$ref": f"{base}/seasons/2026/teams/{t}?lang=en"},
                "splits": {"categories": [{"stats": [{"abbreviation": "QBR", "value": q}, {"abbreviation": "TQBR", "value": q - 5}]}]},
            }
            for g, a, t, q in rows
        ],
    }


def test_append_weeks_adds_new_weeks_and_never_touches_existing_rows(tmp_path):
    """The R1 holdout rows (2026 weeks 1-4) are frozen; an ESPN revision must not move them."""
    from cfb_model_build.model_training.qbr_labels import append_weeks

    old = pl.DataFrame(
        {
            "season": [2025, 2026, 2026],
            "season_type": [2, 2, 2],
            "week": [3, 1, 4],
            "game_id": [11, 21, 24],
            "athlete_id": [1, 2, 3],
            "team_id": [7, 7, 8],
            "QBR": [55.5, 61.0, 40.25],
            "TQBR": [50.0, 58.0, 39.0],
            "captured_at": ["2026-09-30"] * 3,
        }
    )
    lp = tmp_path / "labels.parquet"
    old.write_parquet(lp)
    calls = []

    def fetch(season, week, season_type):
        calls.append((season, season_type, week))
        # ESPN would also re-serve week 1 with a revised value; only the asked-for weeks are read
        return _qbr_payload([(30 + week, 40 + week, 9, 70.0 + week)])

    new = append_weeks(2026, [5, 6], out=lp, fetch=fetch, pause=0)
    assert calls == [(2026, 2, 5), (2026, 2, 6)]
    assert new.height == 2 and new["week"].to_list() == [5, 6]
    got = pl.read_parquet(lp)
    assert got.height == 5
    frozen = got.filter(~pl.col("week").is_in([5, 6])).select(old.columns)
    assert frozen.equals(old.sort("season", "season_type", "week", "game_id", "athlete_id"))
    with pytest.raises(ValueError, match="already holds"):
        append_weeks(2026, [6, 7], out=lp, fetch=fetch, pause=0)
    assert pl.read_parquet(lp).equals(got)  # the refused append wrote nothing


def _r2_corpus(tmp_path, monkeypatch):
    """The toy corpus with its 2026 labels moved to weeks 5-14 (the R2 holdout weeks)."""
    lp = _toy_corpus(tmp_path, monkeypatch)
    lab = pl.read_parquet(lp)
    lab = lab.with_columns(
        week=pl.when(pl.col("season") == 2026).then(5 + pl.col("game_id") % 10).otherwise(pl.col("week"))
    )
    lab.write_parquet(lp)
    feats, _ = T.served_features(tmp_path, [2024, 2025, 2026])
    frame, _ = T.labelled(feats, lab, T.HOLDOUT_R2)
    good = tmp_path / "good.ubj"
    T.fit(frame.filter(pl.col("split") == "train"), T.ARMS["no_spread"]).save_model(str(good))
    return lp, good, _flat_incumbent(tmp_path)


def _register(monkeypatch, cand, inc):
    monkeypatch.setattr(T, "R2_CANDIDATE_SHA256", T.sha256(cand))
    monkeypatch.setattr(T, "R2_INCUMBENT_SHA256", T.sha256(inc))


def test_regate_passes_the_registered_candidate_on_the_r2_weeks(tmp_path, monkeypatch):
    lp, good, flat = _r2_corpus(tmp_path, monkeypatch)
    _register(monkeypatch, good, flat)
    before = good.read_bytes()
    rec_path = tmp_path / "art" / "qbr.gate.json"
    assert T.regate_qbr(tmp_path, lp, good, flat, rec_path) == 0
    assert good.read_bytes() == before  # nothing is refit
    rec = json.loads(rec_path.read_text())
    assert rec["prereg"] == T.PREREG_R2 and rec["refit"] is False
    assert rec["holdout"]["weeks"] == list(range(5, 15)) and rec["holdout"]["holdout_matched"] == 600
    assert "train_match_rate_by_season" not in rec["holdout"]
    assert rec["chosen"] == "no_spread" and set(rec["arms"]) == {"incumbent", "no_spread"}
    # the publisher's check reads the record beside the model
    model = tmp_path / "art" / "qbr.ubj"
    model.write_bytes(before)
    assert T.check_gate(model, flat)["prereg"] == T.PREREG_R2


def test_regate_fails_a_candidate_that_does_not_beat_the_incumbent(tmp_path, monkeypatch):
    lp, good, flat = _r2_corpus(tmp_path, monkeypatch)
    _register(monkeypatch, flat, good)  # the roles swapped: the flat model is the candidate
    rec_path = tmp_path / "art" / "qbr.gate.json"
    assert T.regate_qbr(tmp_path, lp, flat, good, rec_path) == T.GATE_EXIT
    rec = json.loads(rec_path.read_text())
    assert rec["passed"] is False and rec["chosen"] is None and rec["arms"]["no_spread"]["ci_hi"] > 0
    model = tmp_path / "art" / "qbr.ubj"
    model.write_bytes(flat.read_bytes())
    with pytest.raises(RuntimeError, match="passed=False"):
        T.check_gate(model, good)


def test_regate_refuses_models_other_than_the_registered_pair(tmp_path, monkeypatch):
    """R2 is about two fixed files; another candidate or incumbent needs a new registration."""
    lp, good, flat = _r2_corpus(tmp_path, monkeypatch)
    _register(monkeypatch, good, flat)
    other = _booster(tmp_path / "other.ubj")
    for cand, inc in ((other, flat), (good, other)):
        with pytest.raises(RuntimeError, match="R2 gates"):
            T.regate_qbr(tmp_path, lp, cand, inc, tmp_path / "r.gate.json")
    assert not (tmp_path / "r.gate.json").exists()


def test_check_gate_reads_the_holdout_of_the_registration_the_record_names(tmp_path, monkeypatch):
    """An R2 record must carry R2's weeks, an R1 record R1's; an unknown registration is refused."""
    m, inc = _booster(tmp_path / "qbr.ubj"), tmp_path / "inc.ubj"
    inc.write_bytes(b"the incumbent")
    rec = tmp_path / "qbr.gate.json"
    _register(monkeypatch, m, inc)
    r2 = {"prereg": T.PREREG_R2, "season": 2026, "season_type": 2}
    rec.write_text(json.dumps(_record(m, inc, **r2, weeks=list(range(5, 15)))))
    assert T.check_gate(m, inc)["passed"] is True
    rec.write_text(json.dumps(_record(m, inc, **r2, weeks=[1, 2, 3, 4])))  # R1's spent weeks
    with pytest.raises(RuntimeError, match="holdout other than"):
        T.check_gate(m, inc)
    rec.write_text(json.dumps(_record(m, inc, prereg="models/qbr/PREREG_made_up.md")))
    with pytest.raises(RuntimeError, match="unregistered"):
        T.check_gate(m, inc)
    rec.write_text(json.dumps(_record(m, inc, prereg=T.PREREG_R1)))
    assert T.check_gate(m, inc)["passed"] is True


def test_check_gate_refuses_an_r2_record_for_a_pair_r2_did_not_register(tmp_path, monkeypatch):
    """A record naming R2 must be for R2's candidate AND incumbent, not just R2's weeks."""
    m, inc = _booster(tmp_path / "qbr.ubj"), tmp_path / "inc.ubj"
    inc.write_bytes(b"the incumbent")
    rec = tmp_path / "qbr.gate.json"
    r2 = {"prereg": T.PREREG_R2, "season": 2026, "season_type": 2, "weeks": list(range(5, 15))}
    rec.write_text(json.dumps(_record(m, inc, **r2)))
    with pytest.raises(RuntimeError, match="did not register"):
        T.check_gate(m, inc)  # the real R2 pins are other bytes
    monkeypatch.setattr(T, "R2_CANDIDATE_SHA256", T.sha256(m))
    with pytest.raises(RuntimeError, match="did not register"):
        T.check_gate(m, inc)  # right candidate, wrong incumbent
    monkeypatch.setattr(T, "R2_INCUMBENT_SHA256", T.sha256(inc))
    assert T.check_gate(m, inc)["passed"] is True
