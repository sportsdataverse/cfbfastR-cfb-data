"""Gated rebuild of the fourth-down yards model: candidates against both current variants, one look.

Pre-registration: ClaudeCowork ``specs/2026-11-25-cfb-fd-model-rebuild-prereg.md`` (committed
before ``run`` scored anything). The two committed era comparisons disagree on noise: both pooled
a 0.05-bin calibration error over 22 LOSO folds with no SE, their mlogloss is equal to the 4th
decimal, and the corpus changed between them (the spread backfill) by more than either era
delta. This gate scores every arm on the same frozen, never-trained-on season, paired and
clustered by game.

* **Holdout H** -- every 2026 regular-season (``season_type`` 2) game in cfb-raw's final.json
  directory at the freeze, listed in ``fd_rebuild_holdout.json`` (``freeze``). Rows are
  :func:`fd_features` rows after dropping the first-down-by-penalty flag, so they are the
  rush / pass rows the training corpus holds (it carries no penalty flag).
* **Arms** -- A the shipped one-hot booster (sdv-py ``cfb/models/fd_model.ubj``), B the
  ordinal-era recipe, R1 the one-hot recipe, R2 the one-hot recipe on 2014-2025 only; B, R1
  and R2 are refit on the training corpus (2004-2025) at seed 0, no tuning.
* **Gate** -- a candidate (R1, R2) passes when, against A AND against B, the upper 98.75th
  bootstrap percentile of mean(Brier_R - Brier_X) is below 0 and that of
  (cal_err_R - cal_err_X) is below the 0.005 margin; a game-clustered percentile bootstrap
  (2,000 draws, seed 0). 98.75 = one-sided 2.5% over the two candidates (Bonferroni). Among
  passing candidates the lower holdout Brier ships; none passing keeps A.

R3 (``models/fourth_down/PREREG_fd_refit_r3.md``, owner-approved second look at H): the R1 recipe
refit on the rebuilt corpus, gated once on non-inferiority to A (``refit-r3``).

Usage (from ``python/``)::

    python -m cfb_model_build.model_training.fourth_down.rebuild_gate freeze --final-dir <cfb-raw>/cfb/json/final
    python -m cfb_model_build.model_training.fourth_down.rebuild_gate run --final-dir ... --pbp <pbp_full_v2.parquet> \\
        --shipped <sdv-py>/sportsdataverse/cfb/models/fd_model.ubj --out-dir ../models/fourth_down
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from .constants import (
    FD_FEATURES,
    FD_FEATURES_ERA_ONEHOT,
    FD_FIRST_DOWN_PENALTY_COLS,
    FD_LABEL_OFFSET,
    FD_NROUNDS,
    FD_NUM_CLASS,
    FD_PARAMS,
)
from .features import fd_features
from cfb_model_build._xgb import with_device

HOLDOUT_SEASON, HOLDOUT_SEASON_TYPE = 2026, 2
TRAIN_SEASONS = tuple(range(2004, 2026))
ARMS = {  # name -> (one-hot?, train seasons); A is the shipped booster
    "B": (False, TRAIN_SEASONS),
    "R1": (True, TRAIN_SEASONS),
    "R2": (True, tuple(range(2014, 2026))),
}
CANDIDATES = ("R1", "R2")
BASELINES = ("A", "B")
N_BOOT, SEED = 2000, 0
UPPER_PCT = 98.75  # one-sided 2.5% over two candidates
CAL_MARGIN = 0.005
CAL_BIN = 0.05
MIN_PLAYS, MIN_GAMES = 15_000, 500
GAINS = np.arange(FD_NUM_CLASS) - FD_LABEL_OFFSET
MANIFEST = "fd_rebuild_holdout.json"
GATE = "fd_rebuild.gate.json"
# The pre-registered inputs (specs/2026-11-25-cfb-fd-model-rebuild-prereg.md): ``run`` refuses any other.
PREREG_SHA256 = {
    "holdout_manifest": "0f406c3a1797dff9d70ae5ca80b24987019dd76550480fc7cfdfcda4c5aa91fc",
    "pbp": "48d7e7c8561b33a8fdbdd4f1f53938b92b265e2d066ab52c2283f425e89bb9f9",
    "shipped": "31db81a09e6b03e4986df9cd5a401efee8fbc963588d1bf205ef1dc31b936504",
}


# --- R3: the owner-approved refit (models/fourth_down/PREREG_fd_refit_r3.md) ---------------------
# One candidate (the R1 recipe, refit on the rebuilt corpus) against the shipped booster on the same
# frozen holdout, gated on NON-INFERIORITY: the refit is a refresh with logged provenance, not an
# improvement claim. One candidate vs one baseline, so the one-sided limit is the 97.5th percentile.
R3_GATE = "fd_refit_r3.gate.json"
#: holdout plays R1 scored (fd_rebuild.gate.json n_plays); a reprocessed holdout scores a different count
FIRST_LOOK_N_PLAYS = 25326
R3_MODEL = "fd_refit_r3.ubj"
R3_PREREG = "models/fourth_down/PREREG_fd_refit_r3.md"
R3_UPPER_PCT = 97.5
R3_BRIER_MARGIN = 0.0005
R3_SHA256 = {
    "holdout_manifest": PREREG_SHA256["holdout_manifest"],
    "pbp": "2792b17e8a15c1d7d5dd02721e66a1a9bad2c7e19bcca0e0c9f436bcb6de2410",
    "shipped": PREREG_SHA256["shipped"],
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def holdout_games(final_dir: Path, season: int = HOLDOUT_SEASON) -> list[int]:
    """The season's regular-season game ids with a final.json, from cfb-raw's schedule master beside the directory."""
    master = Path(final_dir).parents[1] / "cfb_schedule_master.parquet"
    sched = pl.read_parquet(master, columns=["id", "season", "season_type"]).filter(
        (pl.col("season") == season)
        & (pl.col("season_type") == HOLDOUT_SEASON_TYPE)
    )
    have = {int(f.stem) for f in Path(final_dir).glob("*.json") if f.stem.isdigit()}
    return sorted(
        int(i) for i in sched["id"].cast(pl.Int64).to_list() if int(i) in have
    )


def holdout_plays(final_dir: Path, game_ids: list[int]) -> pl.DataFrame:
    """The frozen games' plays with ``season`` and ``game_id`` stamped, penalty flag dropped."""
    frames = []
    for gid in game_ids:
        obj = json.loads((Path(final_dir) / f"{gid}.json").read_text(encoding="utf-8"))
        plays = obj.get("plays") or []
        if plays:
            frames.append(
                pl.DataFrame(plays, infer_schema_length=None).with_columns(
                    pl.lit(HOLDOUT_SEASON).cast(pl.Int64).alias("season"),
                    pl.lit(gid).cast(pl.Int64).alias("_gid"),
                )
            )
    df = pl.concat(frames, how="diagonal_relaxed")
    return df.drop([c for c in FD_FIRST_DOWN_PENALTY_COLS if c in df.columns])


def p_first_down(probs: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """P(gain >= distance) from the 76-class yards distribution."""
    return (probs * (GAINS[None, :] >= distance[:, None])).sum(axis=1)


def first_down_event(labels: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """1.0 where the realised gain (class label minus the offset) reaches the distance."""
    return ((np.asarray(labels) - FD_LABEL_OFFSET) >= distance).astype(float)


def holdout_frame(plays: pl.DataFrame, *, one_hot: bool):
    """``fd_features`` rows plus each kept row's game id.

    fd_features filters but keeps row order and only selects ``start.pos_team_spread`` (its
    filters read homeTeamSpread / overUnder), so a copy carrying the game id there yields the
    game of each kept row.
    """
    X, y = fd_features(plays, era_onehot=one_hot)
    Xg, _ = fd_features(
        plays.with_columns(
            pl.col("_gid").cast(pl.Float64).alias("start.pos_team_spread")
        ),
        era_onehot=one_hot,
    )
    return X, y, Xg["posteam_spread"].to_numpy().astype(np.int64)


def cal_err(p: np.ndarray, y: np.ndarray) -> float:
    """Play-weighted mean |bin - event rate| over 0.05-wide bins of the predicted rate."""
    b = np.round(p / CAL_BIN).astype(np.int64)
    n = np.bincount(b)
    ok = n > 0
    rate = np.bincount(b, weights=y)[ok] / n[ok]
    return float((n[ok] * np.abs(np.nonzero(ok)[0] * CAL_BIN - rate)).sum() / n.sum())


def paired(y, p, q, games, *, n_boot: int = N_BOOT, seed: int = SEED, upper_pct: float = UPPER_PCT) -> dict:
    """Game-clustered percentile bootstrap of Brier(p) - Brier(q) and cal_err(p) - cal_err(q)."""
    y, p, q = (np.asarray(a, dtype=float) for a in (y, p, q))
    _, g = np.unique(np.asarray(games), return_inverse=True)
    n_g = g.max() + 1
    order = np.argsort(g, kind="stable")
    starts = np.searchsorted(g[order], np.arange(n_g))
    ends = np.r_[starts[1:], len(g)]
    d = (p - y) ** 2 - (q - y) ** 2
    rng = np.random.default_rng(seed)
    bd, bc = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, n_g, n_g)
        rows = order[np.concatenate([np.arange(starts[k], ends[k]) for k in pick])]
        bd[i] = d[rows].mean()
        bc[i] = cal_err(p[rows], y[rows]) - cal_err(q[rows], y[rows])
    return {
        "brier_diff": float(d.mean()),
        "brier_diff_lo": float(np.percentile(bd, 100 - upper_pct)),
        "brier_diff_hi": float(np.percentile(bd, upper_pct)),
        "cal_err_diff": cal_err(p, y) - cal_err(q, y),
        "cal_err_diff_lo": float(np.percentile(bc, 100 - upper_pct)),
        "cal_err_diff_hi": float(np.percentile(bc, upper_pct)),
    }


def fit(train: pl.DataFrame, one_hot: bool, seasons: tuple[int, ...]) -> xgb.Booster:
    X, y = fd_features(
        train.filter(pl.col("season").is_in(list(seasons))), era_onehot=one_hot
    )
    params = {**FD_PARAMS, "seed": SEED}
    return xgb.train(with_device(params), xgb.DMatrix(X, label=y), num_boost_round=FD_NROUNDS)


def decide(results: dict) -> str | None:
    """The pre-registered rule: a candidate beats both baselines on Brier and is non-inferior on cal error."""
    passing = []
    for c in CANDIDATES:
        ok = all(
            results["paired"][f"{c}-{b}"]["brier_diff_hi"] < 0
            and results["paired"][f"{c}-{b}"]["cal_err_diff_hi"] < CAL_MARGIN
            for b in BASELINES
        )
        results["arms"][c]["passed"] = ok
        if ok:
            passing.append(c)
    return min(passing, key=lambda c: results["arms"][c]["brier"]) if passing else None


def freeze(final_dir: Path, out_dir: Path, season: int = HOLDOUT_SEASON) -> int:
    """Write a holdout's game list once: the 2026 one is MANIFEST, a registered later one fd_holdout_<season>.json."""
    if season not in (HOLDOUT_SEASON, *NEXT_HOLDOUTS):
        print(f"{season} is not a registered fd holdout season")
        return 2
    path = out_dir / (MANIFEST if season == HOLDOUT_SEASON else f"fd_holdout_{season}.json")
    if path.exists():
        print(f"{path} exists: a holdout is frozen once")
        return 2
    if season in NEXT_HOLDOUTS:
        doc, pinned = NEXT_HOLDOUTS[season]
        path_ = Path(__file__).parents[4] / doc
        body_ = path_.read_bytes().replace(b"\r\n", b"\n") if path_.exists() else b""
        if hashlib.sha256(body_).hexdigest() != pinned:
            print(f"{doc} is not the pinned pre-registration")
            return 2
        # Frozen once, so wait until finals have landed: FREEZE_BUFFER_DAYS past the last scheduled kickoff, on a
        # schedule that already runs to mid-November (the full regular season, not only the games posted so far).
        master = Path(final_dir).parents[1] / "cfb_schedule_master.parquet"
        sched = pl.read_parquet(master, columns=["season", "season_type", "date"]).filter(
            (pl.col("season") == season) & (pl.col("season_type") == HOLDOUT_SEASON_TYPE)
        )
        last = sched["date"].cast(pl.Utf8).max()
        cutoff = (datetime.now(UTC) - timedelta(days=FREEZE_BUFFER_DAYS)).strftime("%Y-%m-%dT%H:%MZ")
        if last is None or last < f"{season}-11-15" or last >= cutoff:
            print(
                f"the {season} regular season is not over (last game {last}): freeze at least "
                f"{FREEZE_BUFFER_DAYS} days after its last game"
            )
            return 2
    ids = holdout_games(final_dir, season)
    if len(ids) < MIN_GAMES:
        print(f"{len(ids)} {season} games have a final.json, below the {MIN_GAMES}-game floor: not frozen")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    body = {
        "season": season,
        "season_type": HOLDOUT_SEASON_TYPE,
        "frozen_utc": datetime.now(UTC).isoformat(),
        "game_ids": ids,
    }
    path.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"froze {len(ids)} games -> {path} sha256 {sha256(path)}")
    return 0


def run(final_dir: Path, pbp: Path, shipped: Path, out_dir: Path) -> int:
    # one look: refuse a second run and any input other than the pre-registered ones
    if (out_dir / GATE).exists():
        print(
            f"{out_dir / GATE} exists: the gate has run; a rebuild needs a new pre-registration"
        )
        return 2
    got = {
        "holdout_manifest": sha256(out_dir / MANIFEST),
        "pbp": sha256(pbp),
        "shipped": sha256(shipped),
    }
    if got != PREREG_SHA256:
        print(
            "inputs differ from the pre-registration:",
            {k: v for k, v in got.items() if v != PREREG_SHA256[k]},
        )
        return 2
    manifest = json.loads((out_dir / MANIFEST).read_text(encoding="utf-8"))
    plays = holdout_plays(final_dir, manifest["game_ids"])
    rows = {one_hot: holdout_frame(plays, one_hot=one_hot) for one_hot in (False, True)}
    (Xo, yo, go), (Xh, yh, gh) = rows[False], rows[True]
    assert np.array_equal(yo, yh) and np.array_equal(go, gh), (
        "the two encodings kept different rows"
    )
    n_games = len(np.unique(gh))
    record: dict = {
        "prereg": "ClaudeCowork specs/2026-11-25-cfb-fd-model-rebuild-prereg.md",
        "holdout_manifest_sha256": sha256(out_dir / MANIFEST),
        "pbp_sha256": sha256(pbp),
        "shipped_sha256": sha256(shipped),
        "n_plays": len(yh),
        "n_games": n_games,
        "arms": {},
        "paired": {},
        "run_utc": datetime.now(UTC).isoformat(),
    }
    if len(yh) < MIN_PLAYS or n_games < MIN_GAMES:
        record["chosen"] = None
        record["below_floor"] = True
        (out_dir / GATE).write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(
            "below the pre-registered floor: nothing scored", record["n_plays"], n_games
        )
        return 3
    dist = Xh["distance"].to_numpy()
    event = first_down_event(yh, dist)
    train = pl.read_parquet(pbp)
    if "game_id" in train.columns:
        leaked = train.filter(
            pl.col("game_id").cast(pl.Int64).is_in(manifest["game_ids"])
        ).height
        assert leaked == 0, f"{leaked} training rows are holdout games"
    models = {"A": xgb.Booster(model_file=str(shipped))}
    for name, (one_hot, seasons) in ARMS.items():
        models[name] = fit(train, one_hot, seasons)
        print("fit", name, flush=True)
    preds, mll = {}, {}
    for name, m in models.items():
        X = Xh if name != "B" else Xo
        cols = FD_FEATURES_ERA_ONEHOT if name != "B" else FD_FEATURES
        probs = m.predict(xgb.DMatrix(X[cols])).reshape(-1, FD_NUM_CLASS)
        preds[name] = p_first_down(probs, dist)
        mll[name] = float(
            -np.mean(np.log(np.clip(probs[np.arange(len(yh)), yh], 1e-15, 1)))
        )
        record["arms"][name] = {
            "brier": float(np.mean((preds[name] - event) ** 2)),
            "cal_err": cal_err(preds[name], event),
            "mlogloss": mll[name],
            "mean_p": float(preds[name].mean()),
        }
    record["event_rate"] = float(event.mean())
    for c in CANDIDATES:
        for b in BASELINES:
            record["paired"][f"{c}-{b}"] = paired(event, preds[c], preds[b], gh)
    record["paired"]["A-B"] = paired(
        event, preds["A"], preds["B"], gh
    )  # reported: which encoding, as shipped
    chosen = decide(record)
    record["chosen"] = chosen
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ARMS:
        models[name].save_model(str(out_dir / f"fd_rebuild_{name}.ubj"))
    (out_dir / GATE).write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            {
                k: record[k]
                for k in ("n_plays", "n_games", "event_rate", "arms", "chosen")
            },
            indent=2,
        )
    )
    return 0 if chosen else 3


def decide_r3(pair: dict) -> bool:
    """R3's rule: non-inferior to the shipped booster on Brier (margin 0.0005) and on calibration (0.005)."""
    return pair["brier_diff_hi"] < R3_BRIER_MARGIN and pair["cal_err_diff_hi"] < CAL_MARGIN


def refit_r3(final_dir: Path, pbp: Path, shipped: Path, out_dir: Path) -> int:
    """R3: refit the R1 recipe on the rebuilt corpus and gate it once against the shipped booster."""
    if (out_dir / R3_GATE).exists():
        print(f"{out_dir / R3_GATE} exists: R3 has run; another refit needs a new pre-registration")
        return 2
    got = {"holdout_manifest": sha256(out_dir / MANIFEST), "pbp": sha256(pbp), "shipped": sha256(shipped)}
    if got != R3_SHA256:
        print("inputs differ from the R3 pre-registration:", {k: v for k, v in got.items() if v != R3_SHA256[k]})
        return 2
    # claim the one look before reading the holdout: a run that dies part-way leaves this record, and
    # the guard above then refuses a second attempt (an interrupted look is still a look)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = {"prereg": R3_PREREG, "status": "started", "started_utc": datetime.now(UTC).isoformat(), **{f"{k}_sha256": v for k, v in got.items()}}
    (out_dir / R3_GATE).write_text(json.dumps(started, indent=2) + "\n", encoding="utf-8", newline="\n")
    manifest = json.loads((out_dir / MANIFEST).read_text(encoding="utf-8"))
    plays = holdout_plays(final_dir, manifest["game_ids"])
    Xh, yh, gh = holdout_frame(plays, one_hot=True)
    n_games = len(np.unique(gh))
    one_hot, seasons = ARMS["R1"]
    record: dict = {
        "prereg": R3_PREREG,
        "rule": f"non-inferiority vs A: upper {R3_UPPER_PCT} pct of mean(Brier_R3 - Brier_A) < {R3_BRIER_MARGIN} "
        f"and of (cal_err_R3 - cal_err_A) < {CAL_MARGIN}; game-clustered bootstrap B={N_BOOT}, seed {SEED}",
        "holdout_manifest_sha256": got["holdout_manifest"],
        "pbp_sha256": got["pbp"],
        "shipped_sha256": got["shipped"],
        "train_seasons": [seasons[0], seasons[-1]],
        "n_plays": len(yh),
        "n_games": n_games,
        "first_look_n_plays": FIRST_LOOK_N_PLAYS,
        "arms": {},
        "run_utc": datetime.now(UTC).isoformat(),
    }
    if len(yh) < MIN_PLAYS or n_games < MIN_GAMES:
        record.update(chosen=None, passed=False, below_floor=True)
        (out_dir / R3_GATE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
        print("below the pre-registered floor: nothing scored", len(yh), n_games)
        return 3
    # the corpus runs through 2026: keep the training seasons BEFORE the leak check and the fit
    train = pl.read_parquet(pbp).filter(pl.col("season").is_in(list(seasons)))
    leaked = train.filter(pl.col("game_id").cast(pl.Int64).is_in(manifest["game_ids"])).height
    assert leaked == 0, f"{leaked} training rows are holdout games"
    _, y_train = fd_features(train, era_onehot=one_hot)
    record["n_training_rows"] = int(len(y_train))
    models = {"A": xgb.Booster(model_file=str(shipped)), "R3": fit(train, one_hot, seasons)}
    dist = Xh["distance"].to_numpy()
    event = first_down_event(yh, dist)
    preds = {}
    for name, m in models.items():
        probs = m.predict(xgb.DMatrix(Xh[FD_FEATURES_ERA_ONEHOT])).reshape(-1, FD_NUM_CLASS)
        preds[name] = p_first_down(probs, dist)
        record["arms"][name] = {
            "brier": float(np.mean((preds[name] - event) ** 2)),
            "cal_err": cal_err(preds[name], event),
            "mlogloss": float(-np.mean(np.log(np.clip(probs[np.arange(len(yh)), yh], 1e-15, 1)))),
            "mean_p": float(preds[name].mean()),
        }
    record["event_rate"] = float(event.mean())
    record["paired"] = {"R3-A": paired(event, preds["R3"], preds["A"], gh, upper_pct=R3_UPPER_PCT)}
    passed = decide_r3(record["paired"]["R3-A"])
    record.update(passed=passed, chosen="R3" if passed else None)
    out_dir.mkdir(parents=True, exist_ok=True)
    if passed:
        models["R3"].save_model(str(out_dir / R3_MODEL))
        record["candidate_sha256"] = sha256(out_dir / R3_MODEL)
    (out_dir / R3_GATE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: record[k] for k in ("n_plays", "n_games", "n_training_rows", "arms", "paired", "passed")}, indent=2))
    return 0 if passed else 3


# --- The publish gate (owner, 2026-12-13): an fd model publishes only with a passing record for exactly
# its bytes, scored against the live booster. No new bars: R3's non-inferiority rule, floors and
# bootstrap on the same frozen holdout. That holdout was already seen by R1 and R3, and the record says so.

# Registered later holdouts (models/fourth_down/PREREG_fd_holdout_<season>.md, sha pinned): no fit may train on
# them while they are registered, even before they gate anything.
NEXT_HOLDOUTS = {2027: ("models/fourth_down/PREREG_fd_holdout_2027.md", "c00bdd8b7b0f3fcb1385324b5205c57dcf05f52c8d2d20e9ae671f7bb2cf3722")}
HOLDOUT_2027_PREREG_SHA256 = NEXT_HOLDOUTS[2027][1]
RESERVED_SEASONS = (HOLDOUT_SEASON, *NEXT_HOLDOUTS)
PUBLISH_RULE = (
    f"non-inferiority vs the live booster on the frozen {HOLDOUT_SEASON} holdout ({MANIFEST}): upper "
    f"{R3_UPPER_PCT} pct of mean(Brier_candidate - Brier_live) < {R3_BRIER_MARGIN} and of "
    f"(cal_err_candidate - cal_err_live) < {CAL_MARGIN}, and the same against the pinned R1 baseline "
    f"(sha256 {PREREG_SHA256['shipped'][:12]}); game-clustered bootstrap B={N_BOOT}, seed {SEED}; "
    f"at least {MIN_PLAYS} plays and {MIN_GAMES} games; the candidate's training_seasons end before "
    f"{HOLDOUT_SEASON} and include no registered holdout season ({sorted(NEXT_HOLDOUTS)})"
)
PUBLISH_PAIR = "candidate-live"
# Drift guard (owner, 2026-12-13, "Pin R1 too"): each publish must also be non-inferior to the booster R1 kept
# (arm A, PREREG_SHA256["shipped"]), released as this asset, so losses cannot compound across refreshes.
R1_BASELINE_ASSET = "fd_model.r1_baseline.ubj"
R1_BASELINE_SHA256 = PREREG_SHA256["shipped"]
R1_PAIR = "candidate-r1"
FREEZE_BUFFER_DAYS = 7  # a registered holdout freezes this long after its last kickoff, once finals land


def _trains_on_reserved(seasons) -> bool:
    """True when a [lo, hi] training range is missing or reaches a holdout season, active or registered."""
    if not seasons or None in (seasons[0], seasons[-1]):
        return True
    lo, hi = min(seasons[0], seasons[-1]), max(seasons[0], seasons[-1])
    return any(lo <= s <= hi for s in RESERVED_SEASONS) or hi >= HOLDOUT_SEASON


def bundled_fd_model() -> Path:
    """The model serving uses today: the installed sdv-py bundle, i.e. the incumbent."""
    import sportsdataverse

    return Path(sportsdataverse.__file__).parent / "cfb" / "models" / "fd_model.ubj"


def publish_passed(rec: dict) -> bool:
    """Re-derive the publish gate from the record's numbers; its own ``passed`` flag is not trusted."""
    paired_ = rec.get("paired") or {}
    return (
        rec.get("holdout_manifest_sha256") == PREREG_SHA256["holdout_manifest"]
        and not _trains_on_reserved(rec.get("training_seasons"))
        and rec.get("rule") == PUBLISH_RULE
        and rec.get("r1_baseline_sha256") == R1_BASELINE_SHA256
        and R1_PAIR in paired_
        and decide_r3(paired_[R1_PAIR])
        and rec.get("holdout_excluded_manifest_sha256") == PREREG_SHA256["holdout_manifest"]
        and rec.get("n_plays", 0) >= MIN_PLAYS
        and rec.get("n_games", 0) >= MIN_GAMES
        and PUBLISH_PAIR in paired_
        and decide_r3(paired_[PUBLISH_PAIR])
    )


def _first_down_probs(booster: xgb.Booster, frames: dict, dist: np.ndarray) -> np.ndarray:
    """P(first down) from a booster in either era encoding: its own feature names pick the frame."""
    cols = booster.feature_names
    X = frames[True] if set(cols) <= set(frames[True].columns) else frames[False]
    return p_first_down(booster.predict(xgb.DMatrix(X[cols])).reshape(-1, FD_NUM_CLASS), dist)


def gate_publish(
    candidate: Path, final_dir: Path, incumbent: Path, manifest_dir: Path, out: Path | None = None, *, baseline: Path
) -> int:
    """Score a fit fd model against the live booster and the pinned R1 baseline on the frozen holdout.

    Returns 0 = publishable, 3 = not.

    Writes ``<candidate stem>.gate.json`` beside it (or ``out``), passing or not. The candidate's card
    (``<stem>.json``, as train-fd writes it) must say its training seasons end before the holdout season.
    """
    candidate, final_dir, manifest = Path(candidate), Path(final_dir), Path(manifest_dir) / MANIFEST
    out = Path(out) if out else candidate.with_suffix(".gate.json")
    card_path = candidate.with_suffix(".json")
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
    record: dict = {
        "rule": PUBLISH_RULE,
        "candidate_sha256": sha256(candidate),
        "incumbent_sha256": sha256(incumbent),
        "r1_baseline_sha256": sha256(baseline) if Path(baseline).exists() else None,
        "holdout_manifest_sha256": sha256(manifest),
        "holdout_already_seen_by": [GATE, R3_GATE],
        "holdout_note": (
            "the live booster was itself chosen on this holdout (R3), which flatters it in one look; each "
            "dispatch that names fd is another look at the same games, and this record cannot count them"
        ),
        "training_seasons": card.get("training_seasons"),
        "holdout_excluded_manifest_sha256": card.get("holdout_excluded_manifest_sha256"),
        "card_sha256": sha256(card_path) if card_path.exists() else None,
        "first_look_n_plays": FIRST_LOOK_N_PLAYS,
        "n_plays": 0,
        "n_games": 0,
        "run_utc": datetime.now(UTC).isoformat(),
    }

    def finish() -> int:
        record["passed"] = publish_passed(record)
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({k: record.get(k) for k in ("n_plays", "n_games", "arms", "paired", "passed", "refused")}, indent=2))
        return 0 if record["passed"] else 3

    seasons = record["training_seasons"]
    if record["holdout_manifest_sha256"] != PREREG_SHA256["holdout_manifest"]:
        record["refused"] = f"{MANIFEST} is not the frozen holdout"
        return finish()
    if _trains_on_reserved(seasons):
        record["refused"] = (
            f"the card's training_seasons {seasons} do not end before {HOLDOUT_SEASON} "
            f"or reach a registered holdout season {sorted(NEXT_HOLDOUTS)}"
        )
        return finish()
    if record["r1_baseline_sha256"] != R1_BASELINE_SHA256:
        record["refused"] = f"{Path(baseline).name} is not the pinned R1 baseline ({R1_BASELINE_SHA256[:12]})"
        return finish()
    if record["holdout_excluded_manifest_sha256"] != record["holdout_manifest_sha256"]:
        record["refused"] = "the card does not say train-fd --exclude-holdout dropped these holdout games"
        return finish()
    boosters = {
        name: xgb.Booster(model_file=str(path))
        for name, path in (("candidate", candidate), ("live", incumbent), ("r1", baseline))
    }
    names = {name: b.feature_names for name, b in boosters.items()}
    if not names["candidate"] or names["candidate"] != names["live"]:
        # sdv-py builds the live booster's features for fd_model, so another encoding cannot be served
        record["refused"] = f"the candidate's features {names['candidate']} are not the live booster's {names['live']}"
        return finish()
    ids = json.loads(manifest.read_text(encoding="utf-8"))["game_ids"]
    missing = [g for g in ids if not (final_dir / f"{g}.json").exists()]
    if missing:
        record["refused"] = f"{len(missing)} of the {len(ids)} frozen holdout games are not in {final_dir}"
        return finish()
    plays = holdout_plays(final_dir, ids)
    (Xo, yo, go), (Xh, yh, gh) = (holdout_frame(plays, one_hot=h) for h in (False, True))
    assert np.array_equal(yo, yh) and np.array_equal(go, gh), "the two encodings kept different rows"
    record.update(n_plays=len(yh), n_games=len(np.unique(gh)))
    if len(yh) < MIN_PLAYS or record["n_games"] < MIN_GAMES:
        record["refused"] = "below the floor"
        return finish()
    dist = Xh["distance"].to_numpy()
    event = first_down_event(yh, dist)
    frames = {False: Xo, True: Xh}
    preds = {name: _first_down_probs(b, frames, dist) for name, b in boosters.items()}
    record["event_rate"] = float(event.mean())
    record["arms"] = {
        name: {"brier": float(np.mean((p - event) ** 2)), "cal_err": cal_err(p, event), "mean_p": float(p.mean())}
        for name, p in preds.items()
    }
    record["paired"] = {
        pair: paired(event, preds["candidate"], preds[base], gh, upper_pct=R3_UPPER_PCT)
        for pair, base in ((PUBLISH_PAIR, "live"), (R1_PAIR, "r1"))
    }
    return finish()


def check_publish_gate(model_path, incumbent_path=None) -> dict:
    """Refuse an fd model without a passing publish-gate record (``<stem>.gate.json``) for exactly these bytes."""
    model_path = Path(model_path)
    rec_path = model_path.with_suffix(".gate.json")
    if not rec_path.exists():
        raise RuntimeError(f"{model_path.name}: no gate record {rec_path.name}; refusing to publish")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    if not publish_passed(rec):
        raise RuntimeError(f"{model_path.name}: the gate record does not pass; refusing")
    if rec.get("candidate_sha256") != sha256(model_path):
        raise RuntimeError(f"{model_path.name}: not the model the gate record passed; refusing")
    if incumbent_path is not None and rec.get("incumbent_sha256") != sha256(incumbent_path):
        raise RuntimeError(f"{model_path.name}: the gate record beat another model than the live one; refusing")
    card_path = model_path.with_suffix(".json")
    if rec.get("card_sha256") != (sha256(card_path) if card_path.exists() else None):
        raise RuntimeError(f"{model_path.name}: its card is not the one the gate read; refusing")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fd_rebuild_gate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--final-dir", type=Path, required=True)
    f.add_argument("--out-dir", type=Path, default=Path("../models/fourth_down"))
    f.add_argument("--season", type=int, default=HOLDOUT_SEASON, help="a registered holdout season")
    r = sub.add_parser("run")
    r.add_argument("--final-dir", type=Path, required=True)
    r.add_argument("--pbp", type=Path, required=True)
    r.add_argument("--shipped", type=Path, required=True)
    r.add_argument("--out-dir", type=Path, default=Path("../models/fourth_down"))
    r3 = sub.add_parser("refit-r3", help="R3: refit the R1 recipe on the rebuilt corpus, gate once on non-inferiority")
    r3.add_argument("--final-dir", type=Path, required=True)
    r3.add_argument("--pbp", type=Path, required=True)
    r3.add_argument("--shipped", type=Path, required=True)
    r3.add_argument("--out-dir", type=Path, default=Path("../models/fourth_down"))
    pg = sub.add_parser("gate", help="publish gate: a fit fd model vs the live booster on the frozen holdout")
    pg.add_argument("--candidate", type=Path, required=True)
    pg.add_argument("--final-dir", type=Path, required=True)
    pg.add_argument("--incumbent", type=Path, default=None, help="default: the installed sdv-py fd_model.ubj")
    pg.add_argument("--manifest-dir", type=Path, default=Path("../models/fourth_down"))
    pg.add_argument("--out", type=Path, default=None, help="default: <candidate stem>.gate.json")
    pg.add_argument("--baseline", type=Path, required=True,
                    help=f"the pinned R1 baseline ({R1_BASELINE_ASSET} from the cfb_model_artifacts release)")
    a = ap.parse_args(argv)
    if a.cmd == "gate":
        return gate_publish(
            a.candidate, a.final_dir, a.incumbent or bundled_fd_model(), a.manifest_dir, a.out, baseline=a.baseline
        )
    if a.cmd == "freeze":
        return freeze(a.final_dir, a.out_dir, a.season)
    if a.cmd == "refit-r3":
        return refit_r3(a.final_dir, a.pbp, a.shipped, a.out_dir)
    return run(a.final_dir, a.pbp, a.shipped, a.out_dir)


if __name__ == "__main__":
    sys.exit(main())
