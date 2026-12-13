"""Leave-one-season-out checks for a refit FG model and the two-point row set (sdv-py #1632, #1634).

The FG model has no registered gate (``two_pt_gate`` and ``train_qbr`` are the gated ones), so a
refit is checked here and the record is committed beside the registry:

    python -m cfb_model_build.model_training.refit_checks --pbp pbp_full.parquet \
        --fg-model fg_model.ubj --previous-fg-model <the booster it replaces> \
        --out ../models/refit_checks/<date>.json

The publisher reads the record beside the model as ``<stem>.refit_checks.json`` (``fg.ubj`` ->
``fg.refit_checks.json``) and ships it with the model, as QBR and two-point ship their gate records.
It also writes ``loso_fg_oof.parquet`` (``season``, ``yards_to_goal``, ``made``, ``fg_pred``) beside
the record: the out-of-fold predictions the report's metrics table and calibration figure read.
Exit 0 when the rule passes, 3 when it fails (the record is still written); any other code is a crash.

FG rule (``fg_passed``):
  1. the fitted booster never rises with distance on a 1..55 yards_to_goal grid, in any era;
  2. LOSO Brier, current recipe minus the 2026-12-01 recipe (``min_child_weight`` 30, no
     constraint) on the same season folds: season-clustered bootstrap upper bound < +0.0005
     (committed with the rule without a stated derivation; it is about 1/40 of the 0.021 Brier
     gain over the base rate that the first record then measured);
  3. LOSO Brier, current recipe minus the base rate: upper bound < 0;
  4. LOSO calibration slope in [0.9, 1.1] and |mean prediction - observed| <= 0.01;
  5. the record covers era0..era3, at least 40,000 attempts and at least 20 held-out seasons
     (the 2026-12-12 record: 44,835 and 23), so a short slice such as a dry run's 2023-25
     cannot pass. Added after the first record, in PR #210; it only raises the bar.
Clause 4 is ``two_pt_gate``'s calibration clause (``RULE``, sdv-py #457), copied unchanged; it and
clauses 1-3 were committed in 297451dd8 (PR #210) before the first record applying them was written. Never
lower a clause to pass a fit: a fit that fails is dropped (``cfb_model_pipeline.yml``), and a
looser rule needs its own commit, stated reason and a new record.
``min_child_weight`` 5 was picked (owner, 2026-12-12) from a 30/10/5 comparison on these same
folds, so clause 2 is a non-inferiority check of a recipe chosen on them, not an out-of-sample
selection test; clause 4 is the one a bad fit would fail. Clause 1 cannot fail while
``C.FG_PARAMS`` carries the monotone constraint (the candidate must reproduce that recipe); it
guards against the constraint being dropped. ``by_band`` reports LOSO
observed vs predicted make rate by era and kick distance, where pooled Brier cannot see the tail.
``previous_booster`` (with ``--previous-fg-model``) reports the replaced booster's rises and curve,
so a claim about the old fit cites the record instead of being typed by hand; when the booster's
``<stem>.card.json`` sits beside it, its ``trained_date`` and ``hyperparameters`` are recorded too.

The two-point section fits the shipped recipe per held-out season on the other seasons' rows
(every try ``two_pt_rows`` keeps) and on their touchdown rows only, and scores both on the
held-out season. It is reported; ``two_pt_gate`` decides.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import constants as C
from .features import _with_two_point_attempt, fg_matrix, two_pt_rows
from .two_pt_gate import COLS, _lineage, _paired, _sha, _summary

# the 2026-12-01 recipe the current one replaced
PREVIOUS_FG_PARAMS = {
    **{k: v for k, v in C.FG_PARAMS.items() if k != "monotone_constraints"},
    "min_child_weight": 30,
}
_BANDS = ((17, 39), (40, 49), (50, 54), (55, 57), (58, 60), (61, 72))


def record_path(model_path) -> Path:
    """Where the publisher looks for a model's record: ``fg.ubj`` -> ``fg.refit_checks.json``."""
    return Path(model_path).with_suffix(".refit_checks.json")


def rises(p: np.ndarray, first_ytg: int = 1) -> list[int]:
    """Kick distances (yards_to_goal + 17) where ``p`` (indexed by yards_to_goal) goes up."""
    return [int(first_ytg + i + 1 + 17) for i, d in enumerate(np.diff(p)) if d > 1e-9]


def fg_passed(rec: dict) -> bool:
    """The FG rule above, applied to a written record."""
    new = rec["arms"]["new"]
    return bool(
        set(rec["rises_by_era"]) == {f"era{e}" for e in range(4)}
        # attempts per era from by_band (_curve writes every era key whatever the rows hold)
        and all(sum(b["n"] for b in rec["by_band"].get(f"era{e}", {}).values()) > 0 for e in range(4))
        and rec["n"] >= 40_000
        and rec["paired"]["new-base"]["seasons"] >= 20
        and not any(rec["rises_by_era"].values())
        and rec["paired"]["new-previous_recipe"]["hi"] < 0.0005
        and rec["paired"]["new-base"]["hi"] < 0
        and new["slope"] is not None
        and 0.9 <= new["slope"] <= 1.1
        and abs(new["mean_pred"] - new["observed"]) <= 0.01
    )


def _fit_predict(params, X, y, train, test, feats, rounds):
    import xgboost as xgb

    from cfb_model_build._xgb import with_device

    b = xgb.train(
        with_device(params),
        xgb.DMatrix(X[train], label=y[train], feature_names=feats),
        num_boost_round=rounds,
    )
    return b.predict(xgb.DMatrix(X[test], feature_names=feats))


_FEATS = ["yards_to_goal", *C.ERA_ONEHOT_COLS]
_CURVE_YTG = (23, 33, 38, 41, 43, 44, 48, 55)


def _curve(booster) -> tuple[dict, dict]:
    """Per era: the kick distances where ``booster`` rises, and its make probability at a few."""
    import xgboost as xgb

    ytg = np.arange(1, 56, dtype=float)
    rise, curve = {}, {}
    for e in range(4):
        grid = np.zeros((len(ytg), 5))
        grid[:, 0], grid[:, 1 + e] = ytg, 1
        p = booster.predict(xgb.DMatrix(grid, feature_names=_FEATS))
        rise[f"era{e}"] = rises(p)
        curve[f"era{e}"] = {int(k + 17): round(float(p[k - 1]), 4) for k in _CURVE_YTG}
    return rise, curve


def fg_check(
    pbp: str, model_path: str, previous_model: str | None = None, oof_out: str | None = None
) -> dict:
    import xgboost as xgb

    # hashed before reading and checked again after, so the record names the bytes it checked
    shas = (_sha(model_path), _sha(pbp), _sha(previous_model) if previous_model else None)

    df = (
        pl.scan_parquet(pbp)
        .select("fg_attempt", "fg_made", "start.yardsToEndzone", "season")
        .collect()
    )
    X, y, _ = fg_matrix(df, era_onehot=True)
    season = df.filter(
        pl.col("fg_attempt").cast(pl.Boolean).fill_null(False)
        & pl.col("start.yardsToEndzone").is_between(1, 55)
    )["season"].to_numpy()
    assert len(season) == len(y), "fg_matrix rows are not the attempt filter's"
    feats = _FEATS
    X = np.asarray(X, dtype=float)
    booster = xgb.Booster()
    booster.load_model(model_path)
    # the LOSO arms refit C.FG_PARAMS, so the candidate must be that recipe on these rows:
    # train_fg's own fit (deterministic at TRAIN_NTHREAD=1) must reproduce it on every row
    full = _fit_predict(C.FG_PARAMS, X, y, np.ones(len(y), bool), np.ones(len(y), bool), feats, C.FG_NROUNDS)
    cand = booster.predict(xgb.DMatrix(X, feature_names=booster.feature_names))
    if not np.allclose(full, cand, atol=1e-6):
        raise ValueError(f"{model_path} is not C.FG_PARAMS fit on {pbp}; the LOSO arms would not describe it")
    oof = {
        "new": np.empty(len(y)),
        "previous_recipe": np.empty(len(y)),
        "base": np.empty(len(y)),
    }
    for s in np.unique(season):
        tr, te = season != s, season == s
        oof["base"][te] = y[tr].mean()
        oof["new"][te] = _fit_predict(C.FG_PARAMS, X, y, tr, te, feats, C.FG_NROUNDS)
        oof["previous_recipe"][te] = _fit_predict(
            PREVIOUS_FG_PARAMS, X, y, tr, te, feats, C.FG_NROUNDS
        )

    era = X[:, 1:].argmax(axis=1)
    kick = X[:, 0] + 17
    rise, curve = _curve(booster)
    band = {}
    for e in range(4):
        band[f"era{e}"] = {
            f"{lo}-{hi}": {
                "n": int(m.sum()),
                "observed": round(float(y[m].mean()), 4),
                "new": round(float(oof["new"][m].mean()), 4),
                "previous_recipe": round(float(oof["previous_recipe"][m].mean()), 4),
            }
            for lo, hi in _BANDS
            if (m := (era == e) & (kick >= lo) & (kick <= hi)).any()
        }
    rec = {
        "candidate_sha256": shas[0],
        "pbp_sha256": shas[1],
        "params": {k: v for k, v in C.FG_PARAMS.items()},
        "previous_params": PREVIOUS_FG_PARAMS,
        "n": int(len(y)),
        "arms": {k: _summary(p, y) for k, p in oof.items()},
        "paired": {
            f"new-{k}": _paired(oof["new"], oof[k], y, season)
            for k in ("previous_recipe", "base")
        },
        "rises_by_era": rise,
        "p_make_by_kick_distance": curve,
        "by_band": band,
    }
    if previous_model:
        prev = xgb.Booster()
        prev.load_model(previous_model)
        prev_rise, prev_curve = _curve(prev)
        rec["previous_booster"] = {
            "sha256": shas[2],
            "rises_by_era": prev_rise,
            "p_make_by_kick_distance": prev_curve,
        }
        card = Path(previous_model).with_suffix(".card.json")
        if card.exists():
            c = json.loads(card.read_text(encoding="utf-8"))
            rec["previous_booster"]["card"] = {k: c.get(k) for k in ("trained_date", "hyperparameters")}
    if (_sha(model_path), _sha(pbp), _sha(previous_model) if previous_model else None) != shas:
        raise RuntimeError("the candidate or the training frame changed during the check")
    rec["fg_passed"] = fg_passed(rec)
    if oof_out:
        pl.DataFrame(
            {"season": season, "yards_to_goal": X[:, 0], "made": y.astype(int), "fg_pred": oof["new"]}
        ).write_parquet(oof_out)
    return rec


def check_record(model_path, record_path) -> None:
    """Raise unless ``record_path`` is a passing refit_checks record for these exact bytes."""
    p = Path(record_path)
    if not p.exists():
        raise RuntimeError(f"{model_path}: no refit_checks record at {p}; run refit_checks first")
    fg = json.loads(p.read_text(encoding="utf-8"))["fg"]
    if fg["candidate_sha256"] != _sha(model_path):
        raise RuntimeError(f"{p} checked other bytes than {model_path}")
    if not (fg_passed(fg) and fg["fg_passed"]):
        raise RuntimeError(f"{model_path} failed refit_checks ({p})")


def two_pt_same_folds(pbp: str) -> dict:
    rows = two_pt_rows(
        _with_two_point_attempt(pl.scan_parquet(pbp).select(COLS).collect())
    )
    feats = list(C.TWO_PT_FEATURES)
    X = rows.select(feats).to_numpy().astype(float)
    y = rows["two_pt_made"].to_numpy().astype(float)
    season = rows["season"].to_numpy()
    td = rows["two_pt_kind"].to_numpy() == "touchdown"
    every, td_only = np.empty(len(y)), np.empty(len(y))
    for s in np.unique(season):
        tr, te = season != s, season == s
        every[te] = _fit_predict(C.TWO_PT_PARAMS, X, y, tr, te, feats, C.TWO_PT_NROUNDS)
        td_only[te] = _fit_predict(
            C.TWO_PT_PARAMS, X, y, tr & td, te, feats, C.TWO_PT_NROUNDS
        )
    out = {"n": int(len(y)), "n_touchdown": int(td.sum())}
    for name, m in (
        ("all_rows", np.ones(len(y), bool)),
        ("touchdown_rows", td),
        ("other_rows", ~td),
    ):
        out[name] = {
            "every_row": _summary(every[m], y[m]),
            "touchdown_only": _summary(td_only[m], y[m]),
            "paired_every_minus_touchdown_only": _paired(
                every[m], td_only[m], y[m], season[m]
            ),
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pbp", required=True, help="training frame (pbp_full.parquet)")
    ap.add_argument("--fg-model", required=True, help="the refit fg_model.ubj")
    ap.add_argument(
        "--previous-fg-model", default=None, help="the booster the refit replaces (its curve is recorded)"
    )
    ap.add_argument("--out", required=True, help="record path (.json)")
    args = ap.parse_args(argv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "rule": __doc__.split("FG rule")[1].split("The two-point section")[0].strip(),
        "fg": fg_check(
            args.pbp,
            args.fg_model,
            args.previous_fg_model,
            oof_out=str(Path(args.out).with_name("loso_fg_oof.parquet")),
        ),
        "two_pt_same_folds": two_pt_same_folds(args.pbp),
        "lineage": _lineage(),
        "run_utc": datetime.now(timezone.utc).isoformat(),
    }
    Path(args.out).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"fg_passed": rec["fg"]["fg_passed"], "rises": rec["fg"]["rises_by_era"]}
        )
    )
    return 0 if rec["fg"]["fg_passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
