"""Retrain the two-point model and gate it against the bundled one (sdv-py #457).

    python -m cfb_model_build.model_training.two_pt_gate --pbp pbp_full.parquet \
        --incumbent <sdv-py>/sportsdataverse/cfb/models/two_pt_model.ubj --out <dir>

Writes ``two_pt_model.ubj`` + its card, ``two_pt_model.gate.json`` and the leave-one-season-out
predictions to ``--out``. Every season is held out once (``validate.loso_cv``), so each
score comes from a model that never saw that season. The incumbent is scored on the
same rows twice: as trained (the margin before the touchdown) and as served (both
libraries feed it the margin after the touchdown), and the gate compares against the
served one. The rule is in ``gate``; sdv-py re-derives it from the written record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import constants as C
from .features import _with_two_point_attempt, two_pt_matrix

# Columns two_pt_matrix and sdv-py's two_point_attempt rule read.
COLS = [
    "season",
    "text",
    "type.text",
    "td_play",
    "period.number",
    "pointAfterAttempt.text",
    "two_point_conv_result",
    "pass_td",
    "rush_td",
    "offense_score_play",
    "pos_score_pts",
    "start.pos_team_spread",
    "homeTeamSpread",
    "overUnder",
    "start.is_home",
    "pos_score_diff_start",
]
RULE = (
    "season-clustered bootstrap (B=4000, seed 457) of mean(Brier_new - Brier_ref): 97.5th percentile < 0 "
    "against the LOSO base rate and against the incumbent as served; calibration slope in [0.9, 1.1]; "
    "|mean prediction - observed rate| <= 0.01"
)


def _sha(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Count-weighted |mean p - mean y| over equal-count bins."""
    idx = np.minimum(np.argsort(np.argsort(p)) * bins // len(p), bins - 1)
    return float(
        sum(
            abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
            for b in range(bins)
        )
    )


def _slope(p: np.ndarray, y: np.ndarray) -> float | None:
    """Calibration slope: the coefficient of logit(p) in a logistic fit of y (None for a constant p)."""
    if np.ptp(p) < 1e-9:
        return None
    x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    a = np.c_[np.ones_like(x), x]
    b = np.zeros(2)
    for _ in range(50):
        mu = 1 / (1 + np.exp(-a @ b))
        b = b + np.linalg.solve(
            a.T @ (a * (mu * (1 - mu))[:, None]) + 1e-9 * np.eye(2), a.T @ (y - mu)
        )
    return float(b[1])


def _summary(p: np.ndarray, y: np.ndarray) -> dict:
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "n": int(len(y)),
        "observed": float(y.mean()),
        "mean_pred": float(p.mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "logloss": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
        "ece": _ece(p, y),
        "slope": _slope(p, y),
        "sd_pred": float(p.std()),
        "p05": float(np.quantile(p, 0.05)),
        "p95": float(np.quantile(p, 0.95)),
    }


def _paired(
    new: np.ndarray, ref: np.ndarray, y: np.ndarray, season: np.ndarray
) -> dict:
    """Season-clustered bootstrap of mean(Brier_new - Brier_ref); negative favors new."""
    d = (new - y) ** 2 - (ref - y) ** 2
    seasons = np.unique(season)
    rows = {s: np.flatnonzero(season == s) for s in seasons}
    rng = np.random.default_rng(457)
    draws = [
        d[np.concatenate([rows[s] for s in rng.choice(seasons, len(seasons))])].mean()
        for _ in range(4000)
    ]
    return {
        "brier_diff": float(d.mean()),
        "lo": float(np.quantile(draws, 0.025)),
        "hi": float(np.quantile(draws, 0.975)),
    }


def gate(rec: dict) -> bool:
    """The pass rule (``RULE``), applied to a written record."""
    new = rec["arms"]["new"]
    return (
        rec["paired"]["new-base"]["hi"] < 0
        and rec["paired"]["new-incumbent_served"]["hi"] < 0
        and new["slope"] is not None
        and 0.9 <= new["slope"] <= 1.1
        and abs(new["mean_pred"] - new["observed"]) <= 0.01
    )


def run(pbp: str, incumbent: str, out: str) -> dict:
    import xgboost as xgb

    from .model_card import write_xgb_model_card
    from .train_two_pt import train_two_pt
    from .validate import loso_cv

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = _with_two_point_attempt(pl.scan_parquet(pbp).select(COLS).collect())

    model = train_two_pt(df)
    ubj = out_dir / "two_pt_model.ubj"
    model.save_model(ubj)
    _, y_all, _ = two_pt_matrix(df)
    write_xgb_model_card(
        ubj,
        model_type="two_pt",
        label="two_point_success",
        model=model,
        n_rows=len(y_all),
        hyperparams=dict(C.TWO_PT_PARAMS),
        device="cpu",
        seasons=sorted(df["season"].unique().to_list()),
        extra={"num_boost_round": C.TWO_PT_NROUNDS, "training_frame": Path(pbp).name},
    )

    oof = loso_cv(df, "two_pt", log=lambda *_: None)["oof"]
    y = oof["made"].to_numpy().astype(float)
    season = oof["season"].to_numpy()
    # loso_cv appends each season's two_pt_matrix rows in season order; rebuild them to score the incumbent
    X = pl.concat(
        [
            pl.from_pandas(two_pt_matrix(df.filter(pl.col("season") == s))[0])
            for s in np.unique(season)
        ]
    )
    assert X.height == len(y)
    inc = xgb.Booster()
    inc.load_model(incumbent)
    era = np.select([season <= 2006, season <= 2013, season <= 2020], [0, 1, 2], 3)

    def inc_pred(shift: float) -> np.ndarray:
        m = np.c_[
            X["posteam_spread"], X["posteam_total"], X["pos_score_diff"] + shift, era
        ].astype(float)
        return inc.predict(
            xgb.DMatrix(
                m,
                feature_names=[
                    "posteam_spread",
                    "posteam_total",
                    "pos_score_diff",
                    "era",
                ],
            )
        )

    base = np.empty(len(y))
    for s in np.unique(season):
        base[season == s] = y[season != s].mean()
    preds = {
        "new": oof["two_pt_pred"].to_numpy(),
        "base": base,
        "incumbent_served": inc_pred(0.0),
        "incumbent_trained": inc_pred(-6.0),
    }
    rec = {
        "rule": RULE,
        "pbp_sha256": _sha(pbp),
        "incumbent_sha256": _sha(incumbent),
        "candidate_sha256": _sha(ubj),
        "features": list(C.TWO_PT_FEATURES),
        "n_training_rows": int(len(y_all)),
        "arms": {k: _summary(p, y) for k, p in preds.items()},
        "paired": {
            f"new-{k}": _paired(preds["new"], p, y, season)
            for k, p in preds.items()
            if k != "new"
        },
        "by_era": {
            name: {k: _summary(p[m], y[m]) for k, p in preds.items()}
            for name, m in (
                ("2014-2020", (season >= 2014) & (season <= 2020)),
                (">=2021", season >= 2021),
            )
        },
        "by_season": {
            int(s): {
                "n": int((season == s).sum()),
                "observed": float(y[season == s].mean()),
                **{k: float(p[season == s].mean()) for k, p in preds.items()},
            }
            for s in np.unique(season)
        },
        "run_utc": datetime.now(timezone.utc).isoformat(),
    }
    rec["passed"] = gate(rec)
    (out_dir / "two_pt_model.gate.json").write_text(
        json.dumps(rec, indent=1), encoding="utf-8"
    )
    pl.DataFrame({"season": season, "made": y, **preds}).write_parquet(
        out_dir / "two_pt_loso_oof.parquet"
    )
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pbp", required=True, help="training frame (pbp_full.parquet)")
    ap.add_argument(
        "--incumbent", required=True, help="the bundled two_pt_model.ubj being replaced"
    )
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args(argv)
    rec = run(args.pbp, args.incumbent, args.out)
    print(
        json.dumps(
            {
                "passed": rec["passed"],
                "paired": rec["paired"],
                "new": rec["arms"]["new"],
            },
            indent=1,
        )
    )
    return 0 if rec["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
