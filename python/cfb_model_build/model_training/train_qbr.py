"""xQBR: XGBoost regression of ESPN raw QBR on the SERVED per-QB-game features, gated.

Pre-registration: ``models/qbr/PREREG_xqbr_retrain.md``. The shape of it:

* **Features are the served rows.** The trainer reads the published ``adv_passing``
  box score, which is sdv-py's ``advBoxScore.pass`` block, i.e. the same rows GOP scores.
  The previous trainer rebuilt the features from the EP/WP frame by passer name, so QB
  runs never reached ``rush_epa``, overtime games were missing, and penalty plays were
  handled differently from serving. Re-implementing the served aggregation here would
  just grow a second copy that drifts; reading the served output cannot drift.
* **Labels** are the committed ESPN labels (``qbr_labels.LABELS_PATH``), joined on
  ``(game_id, athlete_id)``.
* **Gate.** Every arm is scored against the incumbent on the frozen holdout, paired,
  with a game-clustered bootstrap CI. An arm that is not strictly better does not ship.
  ``check_gate`` is what the publisher imports, so an artifact whose sha256 has no
  passing record cannot be uploaded.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from . import constants as C
from cfb_model_build._xgb import effective_device, with_device

SERVED = [
    "qbr_epa",
    "sack_epa",
    "pass_epa",
    "rush_epa",
    "pen_epa",
    "spread",
    "era0",
    "era1",
    "era2",
    "era3",
]
ARMS = {"spread": SERVED, "no_spread": [f for f in SERVED if f != "spread"]}
TRAIN_SEASONS = tuple(range(2004, 2026))
# Frozen 2026-09-30 (PREREG section 2). Changing any of these is a new pre-registration.
HOLDOUT = {"season": 2026, "season_type": 2, "weeks": (1, 2, 3, 4)}
MIN_HOLDOUT = 500  # 549 matched at registration
MIN_MATCH_RATE = 0.95  # 0.998 at registration
SPREAD_COST_TOLERANCE = (
    0.30  # RMSE points no_spread may give up to spread (PREREG section 5)
)
N_BOOT, SEED = 2000, 0
GATE_EXIT = 3  # train-qbr's exit code when no arm passes: the incumbent stays

# Registrations: each pre-registration freezes its own holdout, and a gate record is checked
# against the holdout of the registration it names. R1 (HOLDOUT above) chose between arms, so it
# is spent (R1 section 7). R2 re-gates one already-fit candidate on weeks that no one had
# scored, without refitting it.
PREREG_R1 = "models/qbr/PREREG_xqbr_retrain.md"
PREREG_R2 = "models/qbr/PREREG_xqbr_regate_2026_r2.md"
HOLDOUT_R2 = {"season": 2026, "season_type": 2, "weeks": tuple(range(5, 15))}
# R2 gates exactly this candidate (the 2026-12-02 no_spread refit, sdv-py #1460) against exactly
# this incumbent (the R1-gated model that refit replaced). Other bytes need a new registration.
R2_CANDIDATE_SHA256 = "1b91924bb5457a0d49aaca1ca84c4085c8d078e2b6a44043e1d3cbfee0ae76ad"
R2_INCUMBENT_SHA256 = "0e8726fe6addfb140d6e5e18d36d10d9ec1ffb52568c6f7042cb4943f399e96b"


def registrations() -> dict:
    """``{prereg path: its frozen holdout}``, read at call time so tests can patch ``HOLDOUT``."""
    return {PREREG_R1: HOLDOUT, PREREG_R2: HOLDOUT_R2}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bundled_qbr_model() -> Path:
    """The model serving uses today: the installed sdv-py bundle, i.e. the incumbent."""
    import sportsdataverse

    return Path(sportsdataverse.__file__).parent / "cfb" / "models" / "qbr_model.ubj"


def served_features(data_dir, seasons) -> tuple[pl.DataFrame, dict]:
    """Published ``adv_passing`` rows for ``seasons`` + the passer's ESPN athlete id.

    The id is the per-(game, team, name) mode of pbp ``passer_player_id``; a row whose id
    repeats within its game (two name spellings, one athlete) is dropped as ambiguous.
    Both drops are counted in the returned stats (they land in the gate record).
    """
    key = ["game_id", "pos_team_id", "passer_player_name"]
    out = []
    for s in seasons:
        adv = pl.read_parquet(
            Path(data_dir) / "adv_passing" / "parquet" / f"adv_passing_{s}.parquet",
            columns=[*key, "season", *SERVED, "exp_qbr"],
        )
        ids = (
            pl.read_parquet(
                Path(data_dir) / "pbp" / "parquet" / f"play_by_play_{s}.parquet",
                columns=[*key, "passer_player_id"],
            )
            .drop_nulls(["passer_player_name", "passer_player_id"])
            .group_by(key)
            .agg(
                athlete_id=pl.col("passer_player_id")
                .mode()
                .sort()
                .first()
                .cast(pl.Int64, strict=True)
            )
        )
        for k in key:
            assert adv.schema[k] == ids.schema[k], (s, k, adv.schema[k], ids.schema[k])
        out.append(adv.join(ids, on=key, how="left"))
    df = pl.concat(out, how="vertical_relaxed")
    with_id = df.drop_nulls("athlete_id")
    kept = with_id.filter(~pl.struct("game_id", "athlete_id").is_duplicated())
    stats = {
        "adv_rows": df.height,
        "no_athlete_id": df.height - with_id.height,
        "ambiguous_dropped": with_id.height - kept.height,
    }
    return kept, stats


def labelled(
    features: pl.DataFrame, labels: pl.DataFrame, holdout: dict | None = None
) -> tuple[pl.DataFrame, dict]:
    """Inner-join served features to ESPN labels; tag each row train / holdout / unused.

    ``holdout`` is a registration's frozen holdout (default: R1's ``HOLDOUT``).
    """
    holdout = HOLDOUT if holdout is None else holdout
    lab = labels.select(
        "game_id", "athlete_id", "season_type", "week", "QBR", "TQBR"
    ).drop_nulls("QBR")
    for k in ("game_id", "athlete_id"):
        assert features.schema[k] == lab.schema[k] == pl.Int64, (
            k,
            features.schema[k],
            lab.schema[k],
        )
    j = features.join(lab, on=["game_id", "athlete_id"], how="inner")
    in_h = (
        (pl.col("season") == holdout["season"])
        & (pl.col("season_type") == holdout["season_type"])
        & pl.col("week").is_in(list(holdout["weeks"]))
    )
    j = j.with_columns(
        split=pl.when(in_h)
        .then(pl.lit("holdout"))
        .when(pl.col("season").is_in(TRAIN_SEASONS))
        .then(pl.lit("train"))
        .otherwise(pl.lit("unused"))
    ).sort("game_id", "athlete_id")
    # ESPN's holdout labels are counted from the label file, not the joined frame, so an id
    # that fails to join still counts against the match rate.
    n_h_labels = labels.filter(
        (pl.col("season") == holdout["season"])
        & (pl.col("season_type") == holdout["season_type"])
        & pl.col("week").is_in(list(holdout["weeks"]))
        & pl.col("QBR").is_not_null()
    ).height
    n_h = j.filter(pl.col("split") == "holdout").height
    # reported, not gated: early seasons join worse (ESPN spellings, missing pbp ids)
    lab_n = labels.filter(pl.col("season").is_in(TRAIN_SEASONS) & pl.col("QBR").is_not_null()).group_by("season").len()
    got_n = j.filter(pl.col("split") == "train").group_by("season").len()
    by_season = lab_n.join(got_n, on="season", how="left", suffix="_matched").sort("season")
    return j, {
        "holdout_labels": n_h_labels,
        "holdout_matched": n_h,
        "match_rate": n_h / max(n_h_labels, 1),
        "train_match_rate_by_season": {
            str(r["season"]): round((r["len_matched"] or 0) / r["len"], 4) for r in by_season.to_dicts()
        },
    }


def fit(frame: pl.DataFrame, features: list[str]) -> xgb.Booster:
    X = frame.select(features).to_pandas()
    return xgb.train(
        with_device(C.QBR_PARAMS),
        xgb.DMatrix(X, label=frame["QBR"].to_numpy()),
        num_boost_round=C.QBR_NROUNDS,
    )


def predict(model: xgb.Booster, frame: pl.DataFrame) -> np.ndarray:
    """Score with the model's own feature list, as serving does."""
    return model.predict(xgb.DMatrix(frame.select(model.feature_names).to_pandas()))


def paired_gate(
    y, pred, pred_incumbent, clusters, *, n_boot: int = N_BOOT, seed: int = SEED
) -> dict:
    """Δ = mean(SE_arm − SE_incumbent) with a percentile bootstrap resampling whole games."""
    y, pred, inc = (np.asarray(a, dtype=float) for a in (y, pred, pred_incumbent))
    d = (pred - y) ** 2 - (inc - y) ** 2
    _, g = np.unique(np.asarray(clusters), return_inverse=True)
    sums, counts = np.bincount(g, weights=d), np.bincount(g)
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "delta_mse": float(d.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n": len(d),
        "n_games": len(sums),
    }


def _fit_stats(y, p, total) -> dict:
    y, p, total = (np.asarray(a, dtype=float) for a in (y, p, total))
    ok = ~np.isnan(total)
    return {
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "mae": float(np.mean(np.abs(p - y))),
        "r": float(np.corrcoef(p, y)[0, 1]),
        "bias": float(np.mean(p - y)),
        "r_total_qbr": float(np.corrcoef(p[ok], total[ok])[0, 1]),
    }


def choose(results: dict) -> str | None:
    """PREREG section 5: prefer no_spread when it passes and costs <= the tolerance."""
    ns, sp = results["no_spread"], results["spread"]
    if ns["passed"] and (
        not sp["passed"] or ns["rmse"] - sp["rmse"] <= SPREAD_COST_TOLERANCE
    ):
        return "no_spread"
    if sp["passed"]:
        return "spread"
    return None


def evaluate(
    frame: pl.DataFrame, join_stats: dict, incumbent: xgb.Booster
) -> tuple[dict, dict]:
    """Fit both arms on train, score all three on the holdout, apply the gate + choice rule."""
    train, hold = (
        frame.filter(pl.col("split") == "train"),
        frame.filter(pl.col("split") == "holdout"),
    )
    assert set(train["season"].unique()).isdisjoint(set(hold["season"].unique())), (
        "train/holdout share a season"
    )
    if hold.height < MIN_HOLDOUT or join_stats["match_rate"] < MIN_MATCH_RATE:
        # below the pre-registered floor nothing is scored and nothing can pass (an
        # empty holdout would otherwise crash before the record is written)
        failed = {"passed": False, "n": hold.height, "below_floor": True}
        return {"incumbent": {"n": hold.height}, **{a: dict(failed) for a in ARMS}}, {}
    y, tot, games = (
        hold["QBR"].to_numpy(),
        hold["TQBR"].to_numpy(),
        hold["game_id"].to_numpy(),
    )
    p_inc = predict(incumbent, hold)
    # When the published exp_qbr was scored by this incumbent, a ~0 gap proves the frame IS
    # the served input. After a model swap it measures the swap instead: reported, not asserted.
    gap = np.abs(p_inc - hold["exp_qbr"].to_numpy().astype(float))
    results = {
        "incumbent": {
            **_fit_stats(y, p_inc, tot),
            "max_abs_gap_to_published_exp_qbr": float(np.nanmax(gap)),
        }
    }
    models = {}
    for arm, feats in ARMS.items():
        models[arm] = fit(train, feats)
        p = predict(models[arm], hold)
        g = paired_gate(y, p, p_inc, games)
        results[arm] = {
            **_fit_stats(y, p, tot),
            **g,
            "passed": bool(g["ci_hi"] < 0),
        }
    return results, models


def loso_oof(train: pl.DataFrame, features: list[str]) -> pl.DataFrame:
    """Leave-one-season-out predictions on the training seasons (report input)."""
    out = []
    for s in sorted(train["season"].unique()):
        m = fit(train.filter(pl.col("season") != s), features)
        te = train.filter(pl.col("season") == s)
        out.append(
            te.select("season", pl.col("QBR").alias("y")).with_columns(
                qbr_pred=pl.Series(predict(m, te))
            )
        )
    return pl.concat(out)


def check_gate(model_path, incumbent_path=None) -> dict:
    """Refuse a QBR model without a passing gate record for exactly these bytes.

    The record is ``<stem>.gate.json`` beside the model. Imported by the artifact
    publisher -- a gate re-implemented at the call site is how a doc once passed a frame
    the publisher refused. The record's own ``passed`` flag is not trusted: the pass
    condition is re-derived from its numbers against the frozen constants, and with
    ``incumbent_path`` the model it beat must be that incumbent (else a record gated
    against a hand-picked weak model would pass).
    """
    model_path = Path(model_path)
    rec_path = model_path.with_suffix(".gate.json")
    if not rec_path.exists():
        raise RuntimeError(
            f"{model_path.name}: no gate record {rec_path.name}; refusing to publish"
        )
    rec = json.loads(rec_path.read_text())
    if rec.get("passed") is not True:
        raise RuntimeError(
            f"{model_path.name}: gate record says passed={rec.get('passed')!r}; refusing"
        )
    if rec.get("candidate_sha256") != sha256(model_path):
        raise RuntimeError(
            f"{model_path.name}: sha256 differs from the gated candidate; refusing"
        )
    h, arm = rec.get("holdout", {}), rec.get("arms", {}).get(rec.get("chosen"), {})
    # a record without "prereg" predates R2 and was written under R1
    reg = registrations().get(rec.get("prereg", PREREG_R1))
    if reg is None:
        raise RuntimeError(f"{model_path.name}: gated under an unregistered pre-registration {rec.get('prereg')!r}; refusing")
    frozen = {**reg, "weeks": list(reg["weeks"])}
    if rec.get("prereg") == PREREG_R2 and (
        rec.get("candidate_sha256"), rec.get("incumbent_sha256")
    ) != (R2_CANDIDATE_SHA256, R2_INCUMBENT_SHA256):
        # R2 registered one candidate against one incumbent; any other pair needs a new registration
        raise RuntimeError(f"{model_path.name}: an R2 record for a model pair R2 did not register; refusing")
    if {k: h.get(k) for k in frozen} != frozen:
        raise RuntimeError(f"{model_path.name}: gated on a holdout other than the frozen one; refusing")
    if not (
        arm.get("ci_hi", 0) < 0
        and arm.get("n", 0) >= MIN_HOLDOUT
        and h.get("match_rate", 0) >= MIN_MATCH_RATE
    ):
        raise RuntimeError(f"{model_path.name}: the record's numbers do not meet the gate; refusing")
    if incumbent_path is not None:
        inc = sha256(incumbent_path)
        if inc == rec["candidate_sha256"]:
            # sdv-py already ships this model: its bundled record names the model it
            # replaced (pinned by sdv-py's test_qbr_model_gate), so read the incumbent there
            shipped = Path(incumbent_path).with_suffix(".gate.json")
            inc = json.loads(shipped.read_text()).get("incumbent_sha256") if shipped.exists() else None
        if rec.get("incumbent_sha256") != inc:
            raise RuntimeError(f"{model_path.name}: gated against a model other than the incumbent; refusing")
    return rec


def _versions() -> dict:
    from importlib.metadata import version

    return {"xgboost": xgb.__version__, "polars": pl.__version__, "sportsdataverse": version("sportsdataverse")}


def train_qbr(data_dir, labels_path, incumbent_path, out) -> int:
    """Fit, gate, choose, and write the chosen arm's artifacts to ``out`` (a ``.ubj`` path).

    Always writes ``<stem>.gate.json``. The model, its card, the partition and the LOSO
    frame are written only when an arm passes; otherwise returns ``GATE_EXIT``.
    """
    from .model_card import write_xgb_model_card
    from .qbr_labels import load_labels

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # a previous run's outputs must not survive beside this run's record
    for stale in (out, out.with_suffix(".json"), out.parent / "qbr_partition.parquet", out.parent / "loso_qbr_oof.parquet"):
        stale.unlink(missing_ok=True)
    labels = load_labels(labels_path)
    feats, feat_stats = served_features(data_dir, [*TRAIN_SEASONS, HOLDOUT["season"]])
    frame, join_stats = labelled(feats, labels)
    incumbent = xgb.Booster()
    incumbent.load_model(str(incumbent_path))
    results, models = evaluate(frame, join_stats, incumbent)
    chosen = choose(results)
    record = {
        "prereg": PREREG_R1,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "holdout": {**HOLDOUT, "weeks": list(HOLDOUT["weeks"]), **join_stats},
        "train_seasons": [TRAIN_SEASONS[0], TRAIN_SEASONS[-1]],
        "n_train": frame.filter(pl.col("split") == "train").height,
        "join": feat_stats,
        "gate": f"95% game-clustered bootstrap upper bound of mean(SE_arm - SE_incumbent) < 0 (B={N_BOOT}, seed={SEED})",
        "spread_cost_tolerance_rmse": SPREAD_COST_TOLERANCE,
        "labels_sha256": sha256(labels_path),
        # the exact served feature files; pbp only supplies the id crosswalk
        "adv_passing_sha256": {
            s: sha256(
                Path(data_dir) / "adv_passing" / "parquet" / f"adv_passing_{s}.parquet"
            )
            for s in [*TRAIN_SEASONS, HOLDOUT["season"]]
        },
        "incumbent_sha256": sha256(incumbent_path),
        "versions": _versions(),
        "arms": results,
        "chosen": chosen,
        "passed": chosen is not None,
        "candidate_sha256": None,
    }
    if chosen is not None:
        model = models[chosen]
        model.save_model(str(out))
        record["candidate_sha256"] = sha256(out)
        train = frame.filter(pl.col("split") == "train")
        write_xgb_model_card(
            out,
            model_type="qbr",
            label="qbr",
            device=effective_device(),
            model=model,
            hyperparams=C.QBR_PARAMS,
            n_rows=train.height,
            seasons=TRAIN_SEASONS,
            source="adv_passing (served box score) + models/qbr/espn_qbr_labels.parquet",
            extra={
                "num_boost_round": C.QBR_NROUNDS,
                "arm": chosen,
                "gate_record": out.with_suffix(".gate.json").name,
                "holdout_seasons": [HOLDOUT["season"], HOLDOUT["season"]],
                "holdout_weeks": [min(HOLDOUT["weeks"]), max(HOLDOUT["weeks"])],
                "holdout_scope": (
                    f"season {HOLDOUT['season']}, season_type {HOLDOUT['season_type']}, "
                    f"weeks {min(HOLDOUT['weeks'])}-{max(HOLDOUT['weeks'])} (HOLDOUT in "
                    "train_qbr.py, frozen by the R1 pre-registration and already used to choose "
                    "the arm of an earlier model, R1 section 7); disjoint from training_seasons. "
                    "Record in gate_record."
                ),
            },
        )
        frame.filter(pl.col("split") != "unused").select(
            "game_id", "athlete_id", "season", "week", "split"
        ).write_parquet(out.parent / "qbr_partition.parquet")
        loso_oof(train, ARMS[chosen]).write_parquet(out.parent / "loso_qbr_oof.parquet")
    out.with_suffix(".gate.json").write_text(json.dumps(record, indent=2) + "\n")
    for arm, r in results.items():
        print(f"[qbr] {arm:10s} " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    print(f"[qbr] chosen: {chosen}")
    return 0 if chosen is not None else GATE_EXIT


def regate_qbr(data_dir, labels_path, candidate_path, incumbent_path, record_path) -> int:
    """R2: score the registered candidate against the registered incumbent on ``HOLDOUT_R2``.

    Nothing is refit and there is one arm (``no_spread``), so there is no choice step. Always
    writes the record to ``record_path``. Returns 0 when the candidate passes, else ``GATE_EXIT``.
    """
    from .qbr_labels import load_labels

    cand_sha, inc_sha = sha256(candidate_path), sha256(incumbent_path)
    if (cand_sha, inc_sha) != (R2_CANDIDATE_SHA256, R2_INCUMBENT_SHA256):
        raise RuntimeError(
            f"R2 gates candidate {R2_CANDIDATE_SHA256[:12]} against incumbent {R2_INCUMBENT_SHA256[:12]}; "
            f"got {cand_sha[:12]} vs {inc_sha[:12]} (other models need a new pre-registration)"
        )
    season = HOLDOUT_R2["season"]
    feats, feat_stats = served_features(data_dir, [season])
    frame, join_stats = labelled(feats, load_labels(labels_path), HOLDOUT_R2)
    # only the holdout season was read, so the per-training-season match rates are empty here
    join_stats.pop("train_match_rate_by_season", None)
    hold = frame.filter(pl.col("split") == "holdout")
    cand, inc = xgb.Booster(), xgb.Booster()
    cand.load_model(str(candidate_path))
    inc.load_model(str(incumbent_path))
    if hold.height < MIN_HOLDOUT or join_stats["match_rate"] < MIN_MATCH_RATE:
        results = {
            "incumbent": {"n": hold.height},
            "no_spread": {"passed": False, "n": hold.height, "below_floor": True},
        }
    else:
        y, tot, games = (hold["QBR"].to_numpy(), hold["TQBR"].to_numpy(), hold["game_id"].to_numpy())
        p_inc, p = predict(inc, hold), predict(cand, hold)
        g = paired_gate(y, p, p_inc, games)
        results = {
            "incumbent": _fit_stats(y, p_inc, tot),
            "no_spread": {**_fit_stats(y, p, tot), **g, "passed": bool(g["ci_hi"] < 0)},
        }
    passed = results["no_spread"]["passed"]
    record = {
        "prereg": PREREG_R2,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "holdout": {**HOLDOUT_R2, "weeks": list(HOLDOUT_R2["weeks"]), **join_stats},
        "train_seasons": [TRAIN_SEASONS[0], TRAIN_SEASONS[-1]],
        "refit": False,
        "join": feat_stats,
        "gate": f"95% game-clustered bootstrap upper bound of mean(SE_arm - SE_incumbent) < 0 (B={N_BOOT}, seed={SEED})",
        "labels_sha256": sha256(labels_path),
        "adv_passing_sha256": {
            season: sha256(Path(data_dir) / "adv_passing" / "parquet" / f"adv_passing_{season}.parquet")
        },
        "incumbent_sha256": inc_sha,
        "versions": _versions(),
        "arms": results,
        "chosen": "no_spread" if passed else None,
        "passed": passed,
        # the registered candidate's bytes, written pass or fail; check_gate refuses a failed record
        "candidate_sha256": cand_sha,
    }
    Path(record_path).parent.mkdir(parents=True, exist_ok=True)
    Path(record_path).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    for arm, r in results.items():
        print(f"[qbr-r2] {arm:10s} " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    print(f"[qbr-r2] passed: {passed}")
    return 0 if passed else GATE_EXIT
