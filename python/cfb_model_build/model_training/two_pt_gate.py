"""Retrain the two-point model and gate it against the bundled one (sdv-py #457).

    python -m cfb_model_build.model_training.two_pt_gate --pbp pbp_full.parquet \
        --incumbent <sdv-py>/sportsdataverse/cfb/models/two_pt_model.ubj --out <dir>

Writes ``two_pt_model.ubj`` + its card, ``two_pt_model.gate.json`` and the leave-one-season-out
predictions to ``--out``. Every season is held out once (``validate.loso_cv``), so each
score comes from a model that never saw that season. The incumbent is scored on the same
rows as served (both libraries feed it the margin after the touchdown); the pre-#457
booster, fit on the margin before it, is also scored as trained. The rule is in ``gate``;
the publisher (``check_gate``) and sdv-py re-derive it from the written record.

The feature set and round count were chosen on these same folds, so the record carries a
``selection`` block recomputing every option chosen between, and a few-cluster t interval
beside the bootstrap one: the base-rate margin is small and should be read as such.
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
from .features import _with_two_point_attempt, two_pt_matrix, two_pt_rows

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
    "against the LOSO base rate, and against the incumbent as served unless the incumbent's card has the "
    "candidate's recipe (features, hyperparameters, rounds: a refit, whose incumbent is scored in-sample); "
    "calibration slope in [0.9, 1.1]; |mean prediction - observed rate| <= 0.01"
)
_FEATURES_PRE_457 = ["posteam_spread", "posteam_total", "pos_score_diff", "era"]


def _sha(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Count-weighted |mean p - mean y| over equal-count bins."""
    idx = np.minimum(np.argsort(np.argsort(p)) * bins // len(p), bins - 1)
    return float(
        sum(
            abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
            for b in range(bins)
            if (idx == b).any()  # a small group (by_row_kind) leaves bins empty
        )
    )


def _auc(p: np.ndarray, y: np.ndarray) -> float | None:
    """Rank (Mann-Whitney) AUC, ties averaged (None without both labels)."""
    from scipy.stats import rankdata

    r = rankdata(p)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return None
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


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
        "auc": _auc(p, y),
        "slope": _slope(p, y),
        "sd_pred": float(p.std()),
        "p05": float(np.quantile(p, 0.05)),
        "p95": float(np.quantile(p, 0.95)),
    }


def _paired(
    new: np.ndarray, ref: np.ndarray, y: np.ndarray, season: np.ndarray
) -> dict:
    """mean(Brier_new - Brier_ref), negative favors new: season-clustered bootstrap and t intervals.

    The gate reads the bootstrap. The t interval (cluster-robust SE, t with G-1 df) is the
    honest one at 18 seasons, five of them under 10 rows, and is reported beside it;
    ``seasons_better`` counts those small seasons too. (The base arm's calibration slope is
    meaningless: its out-of-season rate moves against the held-out season.)
    """
    from scipy.stats import t as student_t

    d = (new - y) ** 2 - (ref - y) ** 2
    seasons = np.unique(season)
    rows = {s: np.flatnonzero(season == s) for s in seasons}
    rng = np.random.default_rng(457)
    draws = [
        d[np.concatenate([rows[s] for s in rng.choice(seasons, len(seasons))])].mean()
        for _ in range(4000)
    ]
    g, n, mean = len(seasons), len(d), d.mean()
    resid = np.array([d[rows[s]].sum() - len(rows[s]) * mean for s in seasons])
    se = float(np.sqrt(g / (g - 1) * (resid**2).sum()) / n)
    half = float(student_t.ppf(0.975, g - 1) * se)
    return {
        "brier_diff": float(mean),
        "lo": float(np.quantile(draws, 0.025)),
        "hi": float(np.quantile(draws, 0.975)),
        "t_lo": float(mean - half),
        "t_hi": float(mean + half),
        "seasons_better": int(sum(d[rows[s]].mean() < 0 for s in seasons)),
        "seasons": g,
    }


def gate(rec: dict) -> bool:
    """The pass rule (``RULE``), applied to a written record."""
    new = rec["arms"]["new"]
    return (
        rec["paired"]["new-base"]["hi"] < 0
        and (rec["paired"]["new-incumbent_served"]["hi"] < 0 or rec.get("same_recipe_as_incumbent") is True)
        and new["slope"] is not None
        and 0.9 <= new["slope"] <= 1.1
        and abs(new["mean_pred"] - new["observed"]) <= 0.01
    )


def check_gate(model_path, incumbent_path=None) -> dict:
    """Refuse a two-point model without a passing gate record for exactly these bytes.

    The record is ``<stem>.gate.json`` beside the model. The pass is re-derived from the
    record's numbers (its own ``passed`` flag is not trusted); with ``incumbent_path`` the
    model it beat must be that one.
    """
    model_path = Path(model_path)
    rec_path = model_path.with_suffix(".gate.json")
    if not rec_path.exists():
        raise RuntimeError(
            f"{model_path.name}: no gate record {rec_path.name}; refusing to publish"
        )
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    if not gate(rec):
        raise RuntimeError(
            f"{model_path.name}: the gate record does not pass; refusing"
        )
    if rec.get("candidate_sha256") != _sha(model_path):
        raise RuntimeError(
            f"{model_path.name}: not the model the gate record passed; refusing"
        )
    if incumbent_path is not None and rec.get("incumbent_sha256") != _sha(
        incumbent_path
    ):
        raise RuntimeError(
            f"{model_path.name}: gated against another incumbent; refusing"
        )
    return rec


def bundled_two_pt_model() -> Path:
    """The model serving uses today: the installed sdv-py bundle, i.e. the incumbent."""
    import sportsdataverse

    return Path(sportsdataverse.__file__).parent / "cfb" / "models" / "two_pt_model.ubj"


def _same_recipe(incumbent: str) -> bool:
    """True when the incumbent's card (beside it, as sdv-py bundles it) has this recipe.

    A refit's incumbent was trained on most of the rows it is scored on here, so it cannot be
    beaten out of season by the same recipe; the base-rate and calibration clauses still apply.
    """
    card = Path(incumbent).with_name(Path(incumbent).stem + ".card.json")
    if not card.exists():
        return False
    c = json.loads(card.read_text(encoding="utf-8"))
    return (
        c.get("features") == list(C.TWO_PT_FEATURES)
        and c.get("hyperparameters") == dict(C.TWO_PT_PARAMS)
        and c.get("num_boost_round") == C.TWO_PT_NROUNDS
    )


def _lineage() -> dict:
    import importlib.metadata
    import subprocess

    import xgboost as xgb

    def git(*a):
        try:
            return subprocess.run(
                ["git", *a],
                cwd=Path(__file__).parent,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    # the whole checkout's tracked files, not just this package (untracked run outputs are not lineage)
    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "producer_commit": git("rev-parse", "HEAD"),
        "producer_dirty": None if status is None else bool(status),
        "sportsdataverse": importlib.metadata.version("sportsdataverse"),
        "xgboost": xgb.__version__,
        "polars": pl.__version__,
    }


def _selection(X: pl.DataFrame, y: np.ndarray, season: np.ndarray) -> dict:
    """LOSO for every option chosen between on these folds (the spec's era options, the rounds)."""
    import xgboost as xgb

    from cfb_model_build._xgb import with_device

    base = list(C.TWO_PT_FEATURES)
    relaxed = {**C.TWO_PT_PARAMS, "min_child_weight": 20}
    options = {
        "shipped": (base, C.TWO_PT_PARAMS, C.TWO_PT_NROUNDS),
        "40 rounds (the pre-#457 count)": (base, C.TWO_PT_PARAMS, 40),
        "+ season (numeric trend)": (
            [*base, "season"],
            C.TWO_PT_PARAMS,
            C.TWO_PT_NROUNDS,
        ),
        "+ era (ordinal), min_child_weight 20, 100 rounds": (
            [*base, "era"],
            relaxed,
            100,
        ),
    }
    out = {}
    for name, (feats, params, rounds) in options.items():
        m = X.select(feats).to_numpy().astype(float)
        p = np.empty(len(y))
        for s in np.unique(season):
            tr, te = season != s, season == s
            bst = xgb.train(
                with_device(params),
                xgb.DMatrix(m[tr], label=y[tr], feature_names=feats),
                num_boost_round=rounds,
            )
            p[te] = bst.predict(xgb.DMatrix(m[te], feature_names=feats))
        s = _summary(p, y)
        out[name] = {k: s[k] for k in ("brier", "ece", "auc", "slope", "mean_pred")}
    return out


def _label_audit(df: pl.DataFrame, rows: pl.DataFrame) -> dict:
    """How the scoreboard label meets ``two_point_conv_result``, and which flagged tries are not rows.

    Since sdv-py #1644 (locked here from a3047fcd) ``two_point_conv_result`` follows the scoreboard
    where ESPN's tag disagrees, so this is not an independent ESPN-vs-scoreboard check: agreement is
    near-total by construction and the mismatch counts are tries the scoreboard could not settle.
    """
    tagged = rows.filter(pl.col("two_point_conv_result").is_not_null())
    made = tagged["two_pt_made"] == 1
    conv_made = tagged["two_point_conv_result"] == "success"
    flagged = df.filter(pl.col("two_point_attempt").fill_null(False))
    return {
        "rows": rows.height,
        "rows_with_conv_result": tagged.height,
        "agree": int((made == conv_made).sum()),
        "scoreboard_failed_conv_success": int((~made & conv_made).sum()),
        "scoreboard_made_conv_not_success": int((made & ~conv_made).sum()),
        "two_point_attempt_rows": flagged.height,
        "two_point_attempt_rows_not_used_by_season": {
            str(k): v
            for k, v in flagged.join(rows.select("__rid"), on="__rid", how="anti")
            .group_by("season")
            .len()
            .sort("season")
            .iter_rows()
        },
    }


def fit_with_card(pbp: str, out_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """Fit the candidate on every try in ``pbp`` and write ``two_pt_model.ubj`` with its card.

    Returns:
        The frame, its tries (``two_pt_rows``) and the training row count the card states: the
        tries, not the plays of the frame (sdv-py #457).
    """
    from .model_card import season_span, write_xgb_model_card
    from .train_two_pt import train_two_pt

    out_dir.mkdir(parents=True, exist_ok=True)
    df = _with_two_point_attempt(pl.scan_parquet(pbp).select(COLS).collect())
    rows = two_pt_rows(df.with_row_index("__rid"))

    model = train_two_pt(df)
    ubj = out_dir / "two_pt_model.ubj"
    model.save_model(ubj)
    _, y_all, _ = two_pt_matrix(df)
    n_by_season = dict(rows.group_by("season").len().sort("season").iter_rows())
    seasons = sorted(df["season"].unique().to_list())
    write_xgb_model_card(
        ubj,
        model_type="two_pt",
        label="two_point_success",
        model=model,
        n_rows=len(y_all),
        hyperparams=dict(C.TWO_PT_PARAMS),
        device="cpu",
        seasons=seasons,
        extra={
            "num_boost_round": C.TWO_PT_NROUNDS,
            "training_frame": Path(pbp).name,
            "label_seasons": [min(n_by_season), max(n_by_season)],
            "label_rows_by_season": {str(k): v for k, v in n_by_season.items()},
            "in_sample": True,
            "in_sample_reason": (
                "Fit by cfbfastR-cfb-data python -m cfb_model_build.model_training.two_pt_gate on the rows of "
                f"the training_frame ({Path(pbp).name}: {df.height:,} rows, {season_span(seasons)}) that "
                "two_pt_matrix keeps: every try sdv-py flags two_point_attempt (folded into an offensive or "
                "defensive touchdown row, or on its own row), seen from the trying team and labelled from the "
                "scoreboard (pos_score_pts 8/6, -8/-6 or 2/0 = made/failed). No season was withheld, so every "
                f"score this booster produces on {season_span(n_by_season)} is in-sample. "
                f"n_training_rows = {len(y_all):,} is that filter applied to the frame. Out-of-season error is "
                "the leave-one-season-out record in two_pt_model.gate.json, not a holdout of this artifact. "
                "ESPN's 2004-13 touchdown rows rarely carry the try, so "
                f"{sum(v for k, v in n_by_season.items() if k >= 2014):,} of the rows are 2014-"
                f"{max(n_by_season)}; earlier scores are out-of-label extrapolation."
            ),
        },
    )

    return df, rows, len(y_all)


def run(pbp: str, incumbent: str, out: str) -> dict:
    import xgboost as xgb

    from .validate import loso_cv

    out_dir = Path(out)
    df, rows, n_rows = fit_with_card(pbp, out_dir)
    ubj = out_dir / "two_pt_model.ubj"

    oof = loso_cv(df, "two_pt", log=lambda *_: None)["oof"]
    y = oof["made"].to_numpy().astype(float)
    season = oof["season"].to_numpy()
    # loso_cv appends each season's two_pt_matrix rows in season order; rebuild them to score the incumbent
    parts = [
        (s, two_pt_matrix(df.filter(pl.col("season") == s))) for s in np.unique(season)
    ]
    X = pl.concat(
        [pl.from_pandas(m[0]).with_columns(season=pl.lit(int(s))) for s, m in parts],
        how="vertical_relaxed",
    ).with_columns(
        era=pl.when(pl.col("season") <= 2006)
        .then(0)
        .when(pl.col("season") <= 2013)
        .then(1)
        .when(pl.col("season") <= 2020)
        .then(2)
        .otherwise(3)
    )
    assert np.array_equal(np.concatenate([m[1] for _, m in parts]), y), (
        "rebuilt rows are not loso_cv's"
    )
    kind = np.concatenate(
        [two_pt_rows(df.filter(pl.col("season") == s))["two_pt_kind"].to_numpy() for s, _ in parts]
    )
    assert len(kind) == len(y), "row kinds are not loso_cv's rows"
    inc = xgb.Booster()
    inc.load_model(incumbent)
    inc_feats = list(inc.feature_names or [])

    def inc_pred(shift: float) -> np.ndarray:
        m = (
            X.select(inc_feats)
            .with_columns(pl.col("pos_score_diff") + shift)
            .to_numpy()
            .astype(float)
        )
        return inc.predict(xgb.DMatrix(m, feature_names=inc_feats))

    base = np.empty(len(y))
    for s in np.unique(season):
        base[season == s] = y[season != s].mean()
    preds = {
        "new": oof["two_pt_pred"].to_numpy(),
        "base": base,
        "incumbent_served": inc_pred(0.0),
    }
    if inc_feats == _FEATURES_PRE_457:
        # that booster was fit on the margin before the touchdown; in-sample on ~1,860 of these rows
        preds["incumbent_trained"] = inc_pred(-6.0)
    rec = {
        "rule": RULE,
        "pbp_sha256": _sha(pbp),
        "incumbent_sha256": _sha(incumbent),
        "candidate_sha256": _sha(ubj),
        "features": list(C.TWO_PT_FEATURES),
        "n_training_rows": n_rows,
        "same_recipe_as_incumbent": _same_recipe(incumbent),
        "lineage": _lineage(),
        "labels": _label_audit(df.with_row_index("__rid"), rows),
        "arms": {k: _summary(p, y) for k, p in preds.items()},
        "paired": {
            f"new-{k}": _paired(preds["new"], p, y, season)
            for k, p in preds.items()
            if k != "new"
        },
        "selection": _selection(X, y, season),
        "by_era": {
            name: {k: _summary(p[m], y[m]) for k, p in preds.items()}
            for name, m in (
                ("2014-2020", (season >= 2014) & (season <= 2020)),
                (">=2021", season >= 2021),
            )
        },
        # the decision surface scores touchdown rows only; the other kinds are training rows (#1634)
        "by_row_kind": {
            name: {"n": int(m.sum()), **{k: _summary(p[m], y[m]) for k, p in preds.items()}}
            for name in ("touchdown", "own_row", "defense_touchdown")
            if (m := kind == name).any()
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
