"""EP half-feature gate (ACC-2026-0311): does ``is_second_half`` fix the end-of-half miscalibration?

The shipped EP booster has no half feature. ``TimeSecsRem`` counts the seconds left in the half, so the
last two minutes of Q2 and of Q4 are one state to it, and the investigation of the 2026-12-01 retrain
found it under-predicting Q2 there by 0.6-1.0 points and over-predicting Q4 by 0.3-0.9
(ClaudeCowork notes/2026-12-01-cfb-retrain-gate-investigation.md, section C2). The design and every
gate below were written down in ``models/ep/PREREG_ep_half.md`` before any fit ran.

Two arms share one recipe (``C.EP_PARAMS`` / ``C.EP_NROUNDS``, xgboost's default seed 0, one device):
``inc`` = the shipped 8 features, ``cand`` = those plus ``is_second_half``. Each arm is fit on
``TRAIN_SEASONS`` and scored on ``HOLDOUT_SEASONS``; intervals are game-clustered percentile bootstraps.

Gates (``decide``), all on the holdout unless named LOSO:

- G1 end of half (Q2/Q4, ``TimeSecsRem <= 120``): calibration error CE (n-weighted mean over the 16
  period x 15-second cells of |mean EP - mean realized points|) improves, 97.5th pct of
  CE_cand - CE_inc < 0; and multiclass log loss improves there, 97.5th pct of the diff < 0.
- G2 rest of the game: log loss non-inferior (97.5th pct of the diff < ``LOGLOSS_MARGIN``) and
  rounded-EP calibration (``validate.loso_cv``'s ``ep_cal_mae`` bins) non-inferior (< ``CAL_MARGIN``).
- G3 the whole holdout: log loss non-inferior (97.5th pct of the diff < ``LOGLOSS_MARGIN``).
- G4 LOSO (the registry's EP gate): pooled ``ep_cal_mae`` of cand <= ``LOSO_CAL_MAE_BOUND`` and pooled
  mlogloss of cand <= inc.

Usage (GPU optional: ``CFB_XGB_DEVICE=cuda``)::

    python -m cfb_model_build.model_training.ep_half_gate holdout --pbp pbp_full.parquet \
        --shipped <sdv-py>/sportsdataverse/cfb/models/ep_model.ubj --record models/ep/ep_half.gate.json
    python -m cfb_model_build.model_training.ep_half_gate loso --pbp pbp_full.parquet --record models/ep/ep_half.gate.json
    python -m cfb_model_build.model_training train-ep --features half --pbp pbp_full.parquet --out ep_half.ubj
    python -m cfb_model_build.model_training.ep_half_gate candidate --model ep_half.ubj --record models/ep/ep_half.gate.json
    python -m cfb_model_build.model_training.ep_half_gate check --record models/ep/ep_half.gate.json [--model ep_half.ubj]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from . import constants as C
from .features import ep_matrix
from .train_ep import train_ep

TRAIN_SEASONS = tuple(range(2004, 2024))  # 2004-2023
HOLDOUT_SEASONS = (2024, 2025, 2026)
N_BOOT = 2000
SEED = 311
UPPER_PCT = 97.5
END_OF_HALF_SECS = 120
CELL_SECS = 15
N_EOH_CELLS = 2 * (END_OF_HALF_SECS // CELL_SECS)  # 16: Q2 cells 0-7, Q4 cells 8-15
LOGLOSS_MARGIN = 0.0005
CAL_MARGIN = 0.01
LOSO_CAL_MAE_BOUND = 0.014  # the registry's "LOSO EP cal-MAE 0.014 pts" (models/REGISTRY.md, ep row)
ARMS = {"inc": "shipped", "cand": "half"}
SCORES = np.array([C.EP_CLASS_TO_SCORE[c] for c in range(7)], float)
_COLS = sorted({*C.EP_SOURCE.values(), "season", "game_id", "period", "label", "ScoreDiff_W"})


def sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load(pbp: Path | str) -> pl.DataFrame:
    return pl.read_parquet(pbp, columns=_COLS)


def row_logloss(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1.0))


def end_of_half(period: np.ndarray, secs: np.ndarray) -> np.ndarray:
    return np.isin(period, (2, 4)) & (secs <= END_OF_HALF_SECS)


def eoh_cell(period: np.ndarray, secs: np.ndarray) -> np.ndarray:
    """Cell 0..15 inside the end-of-half region (Q2 0-7, Q4 8-15; [0,15], (15,30], ... seconds), else -1."""
    k = END_OF_HALF_SECS // CELL_SECS
    b = np.clip(np.ceil(np.maximum(secs, 1) / CELL_SECS).astype(int) - 1, 0, k - 1)
    cell = np.where(period == 4, k, 0) + b
    return np.where(end_of_half(period, secs), cell, -1)


def ep_bin(ep: np.ndarray) -> np.ndarray:
    """``validate.loso_cv``'s calibration bins: EP rounded to the point, shifted to 0..14."""
    return np.clip(np.round(ep).astype(int), -7, 7) + 7


def game_sums(game_idx: np.ndarray, n_games: int, cell: np.ndarray, n_cells: int, values: np.ndarray) -> np.ndarray:
    """Sum ``values`` by (game, cell) into a dense ``n_games x n_cells`` matrix; rows with cell < 0 drop."""
    keep = cell >= 0
    out = np.zeros((n_games, n_cells))
    np.add.at(out, (game_idx[keep], cell[keep]), values[keep])
    return out


def boot_weights(n_games: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """``n_boot x n_games`` resample counts: each replicate draws ``n_games`` games with replacement."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_games, size=(n_boot, n_games))
    return np.stack([np.bincount(d, minlength=n_games) for d in draws]).astype(float)


def cal_err(n: np.ndarray, s_ep: np.ndarray, s_real: np.ndarray) -> np.ndarray:
    """n-weighted mean over cells of |mean EP - mean realized|; ``(cells,)`` or ``(B, cells)`` inputs."""
    safe = np.where(n > 0, n, 1.0)
    gap = np.where(n > 0, np.abs(s_ep - s_real) / safe, 0.0)
    return (gap * n).sum(-1) / n.sum(-1)


def _interval(point: float, boots: np.ndarray) -> dict:
    return {
        "point": float(point),
        "lo_2.5": float(np.percentile(boots, 100 - UPPER_PCT)),
        "hi_97.5": float(np.percentile(boots, UPPER_PCT)),
    }


def compare(frame: dict, W: np.ndarray) -> dict:
    """Paired inc-vs-cand comparison on one holdout frame (arrays game, period, secs, y, P_inc, P_cand).

    ``W`` is ``boot_weights`` over the frame's games in ``np.unique`` order.
    """
    _, game_idx = np.unique(frame["game"], return_inverse=True)
    G = W.shape[1]
    y = frame["y"]
    realized = SCORES[y]
    ep = {a: frame[f"P_{a}"] @ SCORES for a in ARMS}
    ll = {a: row_logloss(frame[f"P_{a}"], y) for a in ARMS}
    eoh = end_of_half(frame["period"], frame["secs"])
    ones = np.ones(len(y))
    out: dict = {"n_games": int(G), "n_rows": int(len(y))}

    def logloss_block(mask: np.ndarray) -> dict:
        c = np.where(mask, 0, -1)
        n = game_sums(game_idx, G, c, 1, ones)[:, 0]
        si = game_sums(game_idx, G, c, 1, ll["inc"])[:, 0]
        sc = game_sums(game_idx, G, c, 1, ll["cand"])[:, 0]
        diff_b = (W @ sc - W @ si) / (W @ n)
        return {
            "n": int(n.sum()),
            "inc": float(si.sum() / n.sum()),
            "cand": float(sc.sum() / n.sum()),
            "diff_cand_minus_inc": _interval((sc.sum() - si.sum()) / n.sum(), diff_b),
        }

    out["logloss"] = {
        "end_of_half": logloss_block(eoh),
        "rest": logloss_block(~eoh),
        "all": logloss_block(np.ones(len(y), bool)),
    }

    cell = eoh_cell(frame["period"], frame["secs"])
    n = game_sums(game_idx, G, cell, N_EOH_CELLS, ones)
    sr = game_sums(game_idx, G, cell, N_EOH_CELLS, realized)
    se = {a: game_sums(game_idx, G, cell, N_EOH_CELLS, ep[a]) for a in ARMS}
    ce = {a: float(cal_err(n.sum(0), se[a].sum(0), sr.sum(0))) for a in ARMS}
    bn, bsr = W @ n, W @ sr
    ce_b = {a: cal_err(bn, W @ se[a], bsr) for a in ARMS}
    out["end_of_half_cal_err"] = {
        **ce,
        "diff_cand_minus_inc": _interval(ce["cand"] - ce["inc"], ce_b["cand"] - ce_b["inc"]),
    }

    rest = ~eoh
    cal, cal_b = {}, {}
    for a in ARMS:
        b = np.where(rest, ep_bin(ep[a]), -1)
        na = game_sums(game_idx, G, b, 15, ones)
        sea = game_sums(game_idx, G, b, 15, ep[a])
        sra = game_sums(game_idx, G, b, 15, realized)
        cal[a] = float(cal_err(na.sum(0), sea.sum(0), sra.sum(0)))
        cal_b[a] = cal_err(W @ na, W @ sea, W @ sra)
    out["rest_ep_cal_mae"] = {
        **cal,
        "diff_cand_minus_inc": _interval(cal["cand"] - cal["inc"], cal_b["cand"] - cal_b["inc"]),
    }
    return out


def eoh_table(frame: dict, extra: dict[str, np.ndarray] | None = None, mask: np.ndarray | None = None) -> list[dict]:
    """Mean realized points vs each arm's mean EP by period x 15 s cell, then each quarter's other snaps."""
    realized = SCORES[frame["y"]]
    cols = {a: frame[f"P_{a}"] @ SCORES for a in ARMS}
    cols.update(extra or {})
    m = np.ones(len(realized), bool) if mask is None else mask
    cell = eoh_cell(frame["period"], frame["secs"])
    k = END_OF_HALF_SECS // CELL_SECS
    rows = []
    for c in range(N_EOH_CELLS):
        lo = (c % k) * CELL_SECS
        rows.append(_tab_row(f"Q{2 if c < k else 4} {lo}-{lo + CELL_SECS}s", m & (cell == c), realized, cols))
    for q in (1, 2, 3, 4):
        rows.append(_tab_row(f"Q{q} other snaps", m & (frame["period"] == q) & (cell < 0), realized, cols))
    return rows


def _tab_row(name: str, sel: np.ndarray, realized: np.ndarray, cols: dict) -> dict:
    n = int(sel.sum())
    r = {"cell": name, "n": n, "realized": float(realized[sel].mean()) if n else None}
    r["se"] = float(realized[sel].std(ddof=1) / np.sqrt(n)) if n > 1 else None
    for a, v in cols.items():
        r[f"ep_{a}"] = float(v[sel].mean()) if n else None
    return r


def env() -> dict:
    from cfb_model_build._xgb import TRAIN_NTHREAD, effective_device

    return {
        "xgboost_version": xgb.__version__,
        "device": effective_device(),
        "seed": int(C.EP_PARAMS.get("seed", 0)),
        "nthread": TRAIN_NTHREAD,
        "python": platform.python_version(),
        **code_version(),
    }


def code_version() -> dict:
    """The commit this module ran from and whether its Python tree had uncommitted changes (None off git).

    Dirtiness is scoped to the ``python/`` tree, so the gate record this module rewrites does not count.
    """
    here = Path(__file__).resolve().parent
    if "site-packages" in here.parts:  # an installed copy: the enclosing checkout says nothing about it
        return {"code_sha": None, "code_dirty": None}

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    sha = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no", "--", str(here.parents[1]))
    return {"code_sha": sha, "code_dirty": None if status is None else bool(status)}


def down_of(df: pl.DataFrame) -> np.ndarray:
    dn = np.zeros(df.height, int)
    for d in (1, 2, 3, 4):
        dn = np.where(df[C.EP_SOURCE[f"down_{d}"]].to_numpy() == 1, d, dn)
    return dn


def holdout_frame(df: pl.DataFrame, models: dict[str, xgb.Booster]) -> dict:
    f = {
        "game": df["game_id"].to_numpy(),
        "period": df["period"].to_numpy().astype(int),
        "secs": df[C.EP_SOURCE["TimeSecsRem"]].to_numpy().astype(float),
        "y": df["label"].to_numpy().astype(int),
    }
    for a, fs in ARMS.items():
        X, _, _ = ep_matrix(df, feature_set=fs)
        f[f"P_{a}"] = models[a].predict(xgb.DMatrix(X))
    return f


def run_holdout(pbp: str, shipped: str | None, record: str, log=print) -> dict:
    df = load(pbp)
    train = df.filter(pl.col("season").is_in(TRAIN_SEASONS))
    test = df.filter(pl.col("season").is_in(HOLDOUT_SEASONS))
    models, fit_secs = {}, {}
    for a, fs in ARMS.items():
        t0 = datetime.now(timezone.utc)
        models[a] = train_ep(train, feature_set=fs)
        fit_secs[a] = round((datetime.now(timezone.utc) - t0).total_seconds(), 1)
        log(f"[holdout] fit {a} ({fs}, {len(models[a].feature_names)} features) in {fit_secs[a]}s")
    frame = holdout_frame(test, models)
    W = boot_weights(len(np.unique(frame["game"])))
    res = compare(frame, W)
    extra = {}
    if shipped:  # the shipped booster saw 2004-2026: on this holdout it is in-sample, a reference column only
        sb = xgb.Booster()
        sb.load_model(shipped)
        Xs, _, _ = ep_matrix(test, feature_set="shipped")
        extra["shipped_in_sample"] = sb.predict(xgb.DMatrix(Xs[sb.feature_names])) @ SCORES
    dn = down_of(test)
    ytg = test[C.EP_SOURCE["yards_to_goal"]].to_numpy().astype(float)
    c2 = (dn >= 1) & (dn <= 3) & (ytg >= 15) & (ytg <= 40)
    rec = {
        "task": "ACC-2026-0311",
        "prereg": "models/ep/PREREG_ep_half.md",
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus": {"path": Path(pbp).name, "sha256": sha256(pbp), "rows": df.height},
        "train_seasons": [TRAIN_SEASONS[0], TRAIN_SEASONS[-1]],
        "holdout_seasons": list(HOLDOUT_SEASONS),
        "n_train_rows": train.height,
        "recipe": {"params": C.EP_PARAMS, "nrounds": C.EP_NROUNDS},
        "arms": {a: {"feature_set": fs, "features": list(models[a].feature_names)} for a, fs in ARMS.items()},
        "env": {**env(), "fit_seconds": fit_secs},
        "bootstrap": {"unit": "game", "n_boot": N_BOOT, "seed": SEED, "upper_pct": UPPER_PCT},
        "margins": {"logloss": LOGLOSS_MARGIN, "cal": CAL_MARGIN, "loso_cal_mae_bound": LOSO_CAL_MAE_BOUND},
        "holdout": res,
        "tables": {
            "end_of_half_all_snaps": eoh_table(frame, extra),
            "end_of_half_c2_slice_downs1to3_ytg15to40": eoh_table(frame, extra, c2),
        },
    }
    if shipped:
        rec["shipped"] = {"file": Path(shipped).name, "sha256": sha256(shipped), "in_sample_on_holdout": True}
    old = json.loads(Path(record).read_text(encoding="utf-8")) if Path(record).exists() else {}
    rec["loso"] = old.get("loso")
    rec["candidate"] = old.get("candidate")
    write(rec, record)
    return rec


def run_loso(pbp: str, record: str, log=print) -> dict:
    from .validate import loso_cv

    df = load(pbp)
    # loso_cv scores the seasons in sorted order and keeps each season's row order, so the out-of-fold
    # frame lines up with this one
    order = pl.concat([df.filter(pl.col("season") == s) for s in sorted(df["season"].unique().to_list())])
    period = order["period"].to_numpy().astype(int)
    secs = order[C.EP_SOURCE["TimeSecsRem"]].to_numpy().astype(float)
    label = order["label"].to_numpy().astype(int)
    season = order["season"].to_numpy().astype(int)
    out = {}
    for a, fs in ARMS.items():
        res = loso_cv(df, "ep", log=log, ep_feature_set=fs)
        regions = loso_regions(res["oof"], period, secs, label, season)
        out[a] = {"pooled": res["pooled"], "per_season": res["per_season"], "regions": regions}
    out["env"] = env()
    rec = json.loads(Path(record).read_text(encoding="utf-8"))
    rec["loso"] = out
    write(rec, record)
    return rec


def loso_regions(
    oof: pl.DataFrame, period: np.ndarray, secs: np.ndarray, label: np.ndarray, season: np.ndarray
) -> dict:
    """Report-only (not a gate): the holdout's G1a/G2b calibration measures on the LOSO out-of-fold EP.

    ``period``/``secs``/``label``/``season`` are the corpus columns in ``loso_cv``'s scoring order; the
    out-of-fold labels and seasons must equal them row for row.
    """
    if (
        len(period) != oof.height
        or not np.array_equal(oof["y"].to_numpy().astype(int), label)
        or not np.array_equal(oof["season"].to_numpy().astype(int), season)
    ):
        raise ValueError("LOSO out-of-fold frame does not line up with the corpus order")
    ep, real = oof["ep_pred"].to_numpy(), oof["realized"].to_numpy()
    eoh = end_of_half(period, secs)
    cell = eoh_cell(period, secs)
    n = np.bincount(cell[eoh], minlength=N_EOH_CELLS).astype(float)
    ce = cal_err(n, np.bincount(cell[eoh], ep[eoh], N_EOH_CELLS), np.bincount(cell[eoh], real[eoh], N_EOH_CELLS))
    b = ep_bin(ep[~eoh])
    nb = np.bincount(b, minlength=15).astype(float)
    rc = cal_err(nb, np.bincount(b, ep[~eoh], 15), np.bincount(b, real[~eoh], 15))
    return {"end_of_half_cal_err": float(ce), "rest_ep_cal_mae": float(rc), "n_end_of_half": int(eoh.sum())}


def record_candidate(model: str, record: str) -> dict:
    """Pin the full-corpus candidate (``train-ep --features half``) and its card in the record."""
    b = xgb.Booster()
    b.load_model(model)
    if list(b.feature_names) != C.EP_HALF_FEATURES:
        raise SystemExit(f"{model}: features {b.feature_names} are not {C.EP_HALF_FEATURES}")
    card = Path(model).with_suffix(".json")
    rec = json.loads(Path(record).read_text(encoding="utf-8"))
    rec["candidate"] = {
        "file": Path(model).name,
        "sha256": sha256(model),
        "features": list(b.feature_names),
        "card_sha256": sha256(card) if card.exists() else None,
        "card": json.loads(card.read_text(encoding="utf-8")) if card.exists() else None,
    }
    write(rec, record)
    return rec


def decide(rec: dict) -> dict:
    """Re-derive every gate from the record's numbers and the module's margins, never a stored verdict."""
    h = rec["holdout"]
    ll = h["logloss"]
    g = {
        "G1_eoh_cal": h["end_of_half_cal_err"]["diff_cand_minus_inc"]["hi_97.5"] < 0,
        "G1_eoh_logloss": ll["end_of_half"]["diff_cand_minus_inc"]["hi_97.5"] < 0,
        "G2_rest_logloss": ll["rest"]["diff_cand_minus_inc"]["hi_97.5"] < LOGLOSS_MARGIN,
        "G2_rest_cal": h["rest_ep_cal_mae"]["diff_cand_minus_inc"]["hi_97.5"] < CAL_MARGIN,
        "G3_all_logloss": ll["all"]["diff_cand_minus_inc"]["hi_97.5"] < LOGLOSS_MARGIN,
    }
    lo = rec.get("loso")
    g["G4_loso_cal"] = lo["cand"]["pooled"]["ep_cal_mae"] <= LOSO_CAL_MAE_BOUND if lo else None
    g["G4_loso_logloss"] = lo["cand"]["pooled"]["mlogloss"] <= lo["inc"]["pooled"]["mlogloss"] if lo else None
    return {"gates": g, "passed": all(v is True for v in g.values())}


def check_gate(record: str, model: str | None = None) -> dict:
    """``decide`` on the record; with ``model``, also require it to be the pinned candidate bytes."""
    rec = json.loads(Path(record).read_text(encoding="utf-8"))
    d = decide(rec)
    if model is not None:
        d["candidate_matches"] = (rec.get("candidate") or {}).get("sha256") == sha256(model)
        d["passed"] = d["passed"] and d["candidate_matches"]
    return d


def write(rec: dict, record: str) -> None:
    rec["decision"] = decide(rec)
    Path(record).parent.mkdir(parents=True, exist_ok=True)
    Path(record).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ep_half_gate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("holdout", help="fit both arms on 2004-2023, gate on 2024-2026")
    h.add_argument("--pbp", required=True)
    h.add_argument("--shipped", default=None, help="shipped ep_model.ubj (an in-sample reference column)")
    h.add_argument("--record", required=True)
    lo = sub.add_parser("loso", help="leave-one-season-out for both arms (G4)")
    lo.add_argument("--pbp", required=True)
    lo.add_argument("--record", required=True)
    ca = sub.add_parser("candidate", help="pin the full-corpus candidate booster in the record")
    ca.add_argument("--model", required=True)
    ca.add_argument("--record", required=True)
    ck = sub.add_parser("check", help="re-derive the gates from the record (exit 1 unless all pass)")
    ck.add_argument("--record", required=True)
    ck.add_argument("--model", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        d = check_gate(a.record, a.model)
        print(json.dumps(d, indent=2))
        return 0 if d["passed"] else 1
    if a.cmd == "holdout":
        rec = run_holdout(a.pbp, a.shipped, a.record)
    elif a.cmd == "loso":
        rec = run_loso(a.pbp, a.record)
    else:
        rec = record_candidate(a.model, a.record)
    print(json.dumps(rec["decision"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
