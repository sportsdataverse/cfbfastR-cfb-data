"""Metric runners for model reports — provenance extraction, classification metrics, importance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def provenance_from_card(card: dict) -> dict:
    """Extract provenance fields from a model card, tolerating missing keys.

    Args:
        card: Model card dict with optional keys (run_id, features, hyperparameters,
            training_seasons, trained_date, xgboost_version).

    Returns:
        Dict with keys (features, hyperparameters, training_seasons, trained_date,
        xgboost_version), using safe defaults for missing keys; ``run_id`` leads when
        the card names the training run.
    """
    prov = {
        "features": card.get("features") or [],
        "hyperparameters": card.get("hyperparameters") or {},
        "training_seasons": card.get("training_seasons"),
        "trained_date": card.get("trained_date"),
        "xgboost_version": card.get("xgboost_version"),
    }
    return {"run_id": card["run_id"], **prov} if card.get("run_id") else prov


def compute_classification_metrics(y_true, y_pred) -> dict:
    """Compute classification metrics: log-loss and Brier score (binary only).

    Args:
        y_true: True labels (array-like, 0/1).
        y_pred: Predicted probabilities (array-like, shape same as y_true).

    Returns:
        Dict with keys: n (sample count), log_loss (sklearn), brier_score (binary only).
    """
    import numpy as np
    from sklearn.metrics import log_loss

    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape[0] == 0:
        return {"n": 0}
    if yp.ndim == 1:  # binary
        out = {"n": int(yt.shape[0]), "log_loss": float(log_loss(yt, yp, labels=[0, 1]))}
        out["brier_score"] = float(np.mean((yp - yt) ** 2))
    else:  # multiclass
        out = {"n": int(yt.shape[0]), "log_loss": float(log_loss(yt, yp))}
    return out


def xgb_importance(model_path, top_n: int = 15) -> dict:
    """Extract XGBoost model feature importance (gain).

    Args:
        model_path: Path to XGBoost model file (.ubj, .json, etc.).
        top_n: Number of top features to return (default: 15).

    Returns:
        Dict mapping feature names to importance scores (rounded to 4 decimals).
    """
    import xgboost as xgb

    b = xgb.Booster()
    b.load_model(str(model_path))
    score = b.get_score(importance_type="gain")
    top = sorted(score.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    return {k: round(float(v), 4) for k, v in top}


def _bin_logloss(y, p):
    import numpy as np

    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _auc(y, p):
    import numpy as np

    order = np.argsort(p, kind="mergesort")
    r = np.empty(len(p), float)
    r[order] = np.arange(1, len(p) + 1)
    npos, nneg = float(y.sum()), float((1 - y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def ep_loso_metrics(oof_parquet) -> dict:
    """Pooled EP metrics from the LOSO out-of-fold parquet.

    Args:
        oof_parquet: parquet with columns ``ep_pred`` (predicted EP) and
            ``realized`` (realized next-score points).

    Returns:
        Dict: ``n``, ``ep_cal_mae`` (weighted, points), ``mean_pred_ep``,
        ``mean_realized``.
    """
    import numpy as np
    import polars as pl

    df = pl.read_parquet(oof_parquet)
    ep_pred = df["ep_pred"].to_numpy()
    realized = df["realized"].to_numpy()
    b = np.round(ep_pred).astype(int)
    wsum = werr = 0.0
    for bb in np.unique(b):
        mm = b == bb
        n = int(mm.sum())
        wsum += n
        werr += n * abs(ep_pred[mm].mean() - realized[mm].mean())
    return {
        "n": int(len(ep_pred)),
        "ep_cal_mae": round(float(werr / wsum), 4),
        "mean_pred_ep": round(float(ep_pred.mean()), 4),
        "mean_realized": round(float(realized.mean()), 4),
    }


def ep_class_metrics(class_oof_parquet, ep_oof_parquet=None) -> dict:
    """Pooled 7-class EP metrics from the LOSO per-class out-of-fold parquet.

    Args:
        class_oof_parquet: parquet with ``y`` (next-score class 0-6) and the
            per-class probabilities ``p0`` .. ``p6``.
        ep_oof_parquet: optional ``loso_ep_oof.parquet``; when given, its ``season`` and
            ``y`` rows must line up with the class OOF (same corpus, same order), and its
            ``ep_pred`` must be the expected value of the class probabilities (same fit).

    Returns:
        Dict: ``mlogloss_pooled``, ``accuracy_pooled`` — or ``{}`` when a column is
        missing, the rows do not line up with ``ep_oof_parquet``, or it is another fit's.
    """
    import numpy as np
    import polars as pl

    df = pl.read_parquet(class_oof_parquet)
    if any(c not in df.columns for c in ("season", "y", *(f"p{i}" for i in range(7)))):
        return {}
    if ep_oof_parquet is not None:
        ep = pl.read_parquet(ep_oof_parquet)
        for c in ("season", "y"):
            if not np.array_equal(ep[c].to_numpy().astype(int), df[c].to_numpy().astype(int)):
                return {}
    y = df["y"].to_numpy().astype(int)
    prob = df.select([f"p{i}" for i in range(7)]).to_numpy().astype(float)
    if ep_oof_parquet is not None and "ep_pred" in ep.columns:
        from cfb_model_build.model_training.constants import EP_CLASS_TO_SCORE

        ev = prob @ np.array([EP_CLASS_TO_SCORE[c] for c in range(7)], float)
        # The tolerance is for the float32 probabilities; two fits differ by far more.
        if np.abs(ev - ep["ep_pred"].to_numpy()).max(initial=0.0) > 1e-4:
            return {}
    p_true = np.clip(prob[np.arange(len(y)), y], 1e-15, 1.0)
    return {
        "mlogloss_pooled": round(float(-np.mean(np.log(p_true))), 4),
        "accuracy_pooled": round(float(np.mean(prob.argmax(axis=1) == y)), 4),
    }


def wp_loso_metrics(oof_parquet) -> dict:
    """Pooled spread-WP metrics from the LOSO out-of-fold parquet.

    Args:
        oof_parquet: parquet with columns ``y`` (win label) and ``wp_pred``.

    Returns:
        Dict: ``n``, ``logloss``, ``brier``, ``auc``, ``weighted_cal_err``.
    """
    import numpy as np
    import polars as pl

    df = pl.read_parquet(oof_parquet)
    y = df["y"].to_numpy().astype(int)
    p = df["wp_pred"].to_numpy()
    return {
        "n": int(len(y)),
        "logloss": round(_bin_logloss(y, p), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "auc": round(_auc(y, p), 4),
        "weighted_cal_err": round(_weighted_cal_err(p, y), 4),
    }


def qbr_loso_metrics(oof_parquet) -> dict:
    """Pooled QBR metrics from the LOSO out-of-fold parquet.

    Args:
        oof_parquet: parquet with columns ``y`` (ESPN raw QBR) and ``qbr_pred``.

    Returns:
        Dict: ``n``, ``rmse``, ``mae``, ``r2``, ``corr``.
    """
    import numpy as np
    import polars as pl

    df = pl.read_parquet(oof_parquet)
    y = df["y"].to_numpy()
    pj = df["qbr_pred"].to_numpy()
    ss_res = float(np.sum((y - pj) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": int(len(y)),
        "rmse": round(float(np.sqrt(np.mean((pj - y) ** 2))), 4),
        "mae": round(float(np.mean(np.abs(pj - y))), 4),
        "r2": round((1 - ss_res / ss_tot) if ss_tot else float("nan"), 4),
        "corr": round(float(np.corrcoef(pj, y)[0, 1]), 4),
    }


def wp_naive_metrics(model_path, pbp_parquet, wp_oof_parquet) -> dict:
    """In-sample naive-WP calibration + correlation with the spread WP.

    No LOSO OOF is shipped for the naive variant, so this predicts naive WP over
    the full ``pbp_full`` corpus (the naive feature matrix is deterministic from
    game state), pairs it with the spread OOF's win label (same season-sorted row
    order), and reports calibration plus correlation against the spread WP.

    Args:
        model_path: ``wp_naive.ubj``.
        pbp_parquet: ``pbp_full.parquet``.
        wp_oof_parquet: ``loso_wp_oof.parquet`` (supplies ``y`` and ``wp_pred``).

    Returns:
        Dict: ``n``, ``logloss``, ``brier``, ``corr_vs_spread``,
        ``q1_abs_div``, ``q4_abs_div`` — or ``{}`` if inputs/deps are missing.
    """
    from pathlib import Path

    import numpy as np
    import polars as pl

    if not (
        Path(model_path).exists()
        and Path(pbp_parquet).exists()
        and Path(wp_oof_parquet).exists()
    ):
        return {}
    try:
        import xgboost as xgb

        import cfb_model_build.model_training.constants as C
    except Exception:
        return {}
    df = pl.read_parquet(pbp_parquet)
    oof = pl.read_parquet(wp_oof_parquet)
    seasons = sorted(df["season"].unique().to_list())
    df_ord = pl.concat([df.filter(pl.col("season") == s) for s in seasons])
    if df_ord.height != oof.height:
        return {}
    feats = C.WP_NAIVE_FEATURES
    source = {k: v for k, v in C.WP_SOURCE.items() if k in feats}
    X = df_ord.select(
        [pl.col(src).alias(name) for name, src in source.items()]
    ).to_pandas()[feats]
    b = xgb.Booster()
    b.load_model(str(model_path))
    p = b.predict(xgb.DMatrix(X))
    spread = oof["wp_pred"].to_numpy()
    y = oof["y"].to_numpy().astype(int)
    period_src = C.WP_SOURCE.get("period", "period")
    period = (
        df_ord[period_src].to_numpy()
        if period_src in df_ord.columns
        else np.zeros(len(p))
    )
    out = {
        "n": int(len(p)),
        "logloss": round(_bin_logloss(y, p), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "corr_vs_spread": round(float(np.corrcoef(p, spread)[0, 1]), 4),
    }
    for q, key in ((1, "q1_abs_div"), (4, "q4_abs_div")):
        m = period == q
        if m.sum():
            out[key] = round(float(np.mean(np.abs(p[m] - spread[m]))), 4)
    return out


def _weighted_cal_err(pred, event, *, bin_size: float = 0.05) -> float:
    """Single-facet weighted calibration error: bin the predicted prob into
    ``bin_size`` buckets and weight ``|bin - empirical|`` by per-bin ``n``."""
    import numpy as np

    b = np.round(pred / bin_size) * bin_size
    wsum = werr = 0.0
    for bb in np.unique(b):
        mm = b == bb
        n = int(mm.sum())
        wsum += n
        werr += n * abs(float(bb) - float(event[mm].mean()))
    return float(werr / wsum) if wsum else float("nan")


def binary_loso_metrics(oof_parquet, *, pred_col: str, event_col: str) -> dict:
    """Pooled binary-classifier LOSO metrics from an out-of-fold parquet.

    Shared runner for the fg / xpass / two_pt heads — each ships an OOF parquet
    with a predicted-probability column and a 0/1 outcome column. Returns the
    pooled log-loss, Brier, AUC, base rate, and the binned weighted calibration
    error (the same 0.05-bucket recipe the calibration figures use).

    Args:
        oof_parquet: parquet with the prediction + event columns.
        pred_col: predicted-probability column name (e.g. ``fg_pred``).
        event_col: 0/1 outcome column name (e.g. ``made``).

    Returns:
        Dict: ``n``, ``logloss``, ``brier``, ``auc``, ``base_rate``,
        ``weighted_cal_err``.
    """
    import numpy as np
    import polars as pl

    df = pl.read_parquet(oof_parquet)
    y = df[event_col].to_numpy().astype(int)
    p = df[pred_col].to_numpy().astype(float)
    return {
        "n": int(len(y)),
        "logloss": round(_bin_logloss(y, p), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "auc": round(_auc(y, p), 4),
        "base_rate": round(float(y.mean()), 4),
        "weighted_cal_err": round(_weighted_cal_err(p, y), 4),
    }


def pts_r2(oof_parquet, *, pred_col: str = "pred_pts", actual_col: str = "actual_pts") -> float:
    """Out-of-fold R^2 (``1 - SS_res / SS_tot``) of a predicted point margin."""
    import numpy as np
    import polars as pl

    df = pl.read_parquet(oof_parquet)
    a = df[actual_col].to_numpy().astype(float)
    p = df[pred_col].to_numpy().astype(float)
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    return round(1 - float(np.sum((a - p) ** 2)) / ss_tot, 4) if ss_tot else float("nan")


def rb_eval_metrics(loso_parquet) -> dict:
    """Score the RB evaluation's estimates of past seasons, one rusher-season at a time.

    The position average (every quarterback gets the quarterbacks' mean of the other seasons, every
    other rusher the rest's) is reported beside the model, because a model of a rusher's own record
    has to beat it. The estimates see earlier seasons only; their constants were fitted on all of them.

    Args:
        loso_parquet: Path to xrepa_loso.parquet (str or Path).

    Returns:
        Dict of numbers rounded to 4 decimals: ``n`` rusher-seasons, ``player_r2`` and ``player_rmse``
        of the model, ``position_average_r2`` and ``position_average_rmse``; the same five for
        quarterbacks (``qb_``) and for everyone else (``non_qb_``); and ``weighted_cal_error``, which
        compares groups of rushers, not single ones.

    Raises:
        ValueError: If the file has no ``is_qb``: it is from the model of before January 2027.
    """
    import polars as pl
    from cfb_model_build.rb_eval.validate import (
        calibration_table,
        player_scores,
        weighted_cal_error,
    )

    cv = pl.read_parquet(loso_parquet)
    if "is_qb" not in cv.columns:
        raise ValueError(f"{loso_parquet} has no is_qb: re-run `python -m cfb_model_build.rb_eval` from aggregate")
    names = {"r2": "player_r2", "rmse": "player_rmse",
             "position_r2": "position_average_r2", "position_rmse": "position_average_rmse"}
    out: dict = {}
    for row in player_scores(cv).to_dicts():
        prefix = "" if row["group"] == "all" else f"{row['group']}_"
        out[f"{prefix}n"] = row["n"]
        for key, name in names.items():
            out[prefix + name] = float("nan") if row[key] is None else round(row[key], 4)
    out["weighted_cal_error"] = round(float(weighted_cal_error(calibration_table(cv))), 4)
    return out


FD_RECORDS = Path(__file__).resolve().parents[3] / "models" / "fourth_down"


def fd_gate_metrics(model_path, records: Path | str = FD_RECORDS) -> dict:
    """Held-out numbers of the fourth-down gate record that scored exactly this booster.

    A gate record names the booster it scored by sha256 (``candidate_sha256``). A booster no record
    names gets no number: one gated on other plays, or never gated, must not borrow another's.

    Args:
        model_path: ``fd_model.ubj`` path.
        records: Folder of ``*.gate.json`` records (the committed ``models/fourth_down/``), read
            after the record beside the model.

    Returns:
        Dict: ``holdout_first_down_cal_err``, ``holdout_first_down_brier``, ``holdout_n_plays``,
        ``holdout_n_games``, ``gate_record``; ``{}`` when the model is missing or no record names it.

    Example:
        Quick start::

            fd_gate_metrics("artifacts/fd_model.ubj")
    """
    mp = Path(model_path)
    if not mp.is_file():
        return {}
    sha = hashlib.sha256(mp.read_bytes()).hexdigest()
    # rebuild_gate.py `gate` writes its record beside the candidate, as arm "candidate"; the
    # committed refit records name the winning arm in "chosen".
    for path in [mp.with_suffix(".gate.json"), *sorted(Path(records).glob("*.gate.json"))]:
        if not path.is_file():
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        arm = (rec.get("arms") or {}).get(rec.get("chosen") or "candidate")
        if rec.get("candidate_sha256") != sha or not arm:
            continue
        return {
            "holdout_first_down_cal_err": round(arm["cal_err"], 4),
            "holdout_first_down_brier": round(arm["brier"], 4),
            "holdout_n_plays": rec["n_plays"],
            "holdout_n_games": rec["n_games"],
            "gate_record": path.name,
        }
    return {}


def panel_calibration_note(calibration_csv) -> str:
    """One sentence for a report whose calibration figure has panels.

    The figure's caption averages the panels' errors, and the text quotes the error of all plays
    pooled. This names both, so the two numbers don't read as a contradiction.

    Args:
        calibration_csv: the figure's sidecar table (``by``, ``bin``, ``n_plays``, ``actual``).

    Returns:
        The sentence, or ``""`` for one panel, for equal numbers or without the table.
    """
    import polars as pl

    path = Path(calibration_csv)
    if not path.exists():
        return ""
    t = pl.read_csv(path)
    if any(c not in t.columns for c in ("by", "bin", "n_plays", "actual")):
        return ""
    t = t.with_columns(n_pos=pl.col("actual") * pl.col("n_plays"))
    panels = t["by"].n_unique()
    averaged = _weighted_cal_error(t)
    # Bins carry float noise, so the same bin of two panels must be rounded to meet.
    pooled = _weighted_cal_error(
        t.group_by(pl.col("bin").round(3), maintain_order=True)
        .agg(pl.col("n_plays", "n_pos").sum())
        .with_columns(by=pl.lit("all"), actual=pl.col("n_pos") / pl.col("n_plays"))
    )
    if panels < 2 or f"{averaged:.4f}" == f"{pooled:.4f}":
        return ""
    return (
        f"The figure's caption averages the calibration error of its {panels} panels "
        f"({averaged:.4f}). Over all plays pooled it is {pooled:.4f}."
    )


def _weighted_cal_error(table) -> float:
    from cfb_model_build.model_training.validate import weighted_cal_error

    return weighted_cal_error(table)
