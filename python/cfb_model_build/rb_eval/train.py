"""Training for xREPA: a line on prior-season epa_per_play and success, plus a quarterback term.

Port of rb_eval_model.R:
    dakota_model = mgcv::gam(target ~ s(epa_per_play) + s(success), data=train_data, weights=weight)

The R model and this port until January 2027 fitted two splines and did not know who is a quarterback.
Two independent reviews of the published rush plays of 2014 to 2025 (January 2027) found:

* Position is what was missing. Quarterbacks gain about 0.25 EPA a rush and everyone else about 0.04,
  and the published splines expected 0.10 too little of quarterbacks (a straight line without the
  term, 0.12). The held-out R² of single rusher-seasons is 0.14 for the published splines, 0.17 for
  that line and 0.27 with the term.
* The splines added nothing once position is known. Linear terms are simpler, and one unusual season
  moves them less; they are not shown to be more accurate.

The model is still a pygam LinearGAM, with linear terms, so the saved file keeps its form, but
``predict`` now takes three columns (``RB_EVAL_FEATURES``). LOSO CV by season replicates the R
cv_results loop. See ``docs/models/rb_eval.md``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from cfb_model_build.rb_eval.constants import RB_EVAL_FEATURES

# pygam (gam group) + joblib (dev group) are imported lazily inside the functions
# that need them, so this module imports cleanly without the optional gam group
# (and pytest can collect rb_eval tests without pygam installed).

_NEEDED = [*RB_EVAL_FEATURES, "target", "weight"]


def _inputs(df: pl.DataFrame) -> np.ndarray:
    return df.select(pl.col(RB_EVAL_FEATURES).cast(pl.Float64)).to_numpy()


def train_xrepa(model_data: pl.DataFrame) -> "LinearGAM":  # noqa: F821
    """Weighted least squares of target on ``RB_EVAL_FEATURES`` (linear terms, no penalty).

    ``is_qb`` shifts the level for quarterbacks. The two slopes are shared by all rushers.
    """
    try:
        from pygam import LinearGAM, l
    except ImportError as e:
        raise ImportError(
            "pygam is required for rb_eval training. Install with: uv sync --group gam"
        ) from e
    df = model_data.drop_nulls(_NEEDED)
    gam = LinearGAM(l(0, lam=0) + l(1, lam=0) + l(2, lam=0))
    gam.fit(_inputs(df), df["target"].to_numpy(), weights=df["weight"].to_numpy())
    return gam


def loso_cv(model_data: pl.DataFrame) -> pl.DataFrame:
    """Leave-one-season-out cross-validation for xREPA.

    For each held-out season, train on all other seasons and predict on the held-out set.
    Mirrors R cv_results map_dfr loop (lines 98-115 in rb_eval_model.R).
    """
    seasons = sorted(model_data["season"].drop_nulls().unique().to_list())
    parts: list[pl.DataFrame] = []
    for season in seasons:
        train = model_data.filter(pl.col("season") != season).drop_nulls(_NEEDED)
        test = model_data.filter(pl.col("season") == season).drop_nulls(_NEEDED)
        if train.is_empty() or test.is_empty():
            continue
        preds = train_xrepa(train).predict(_inputs(test))
        parts.append(test.with_columns(pl.Series("exp_rb_epa", preds, dtype=pl.Float64)))
    if not parts:
        return model_data.with_columns(pl.lit(None).cast(pl.Float64).alias("exp_rb_epa"))
    return pl.concat(parts, how="diagonal_relaxed")


def save_model(
    gam: "LinearGAM",
    path: str | Path,
    season_range: tuple[int, int],
    n_rushers: int,
) -> Path:
    """Persist the fitted GAM via joblib and write a model_card.json sidecar.

    Returns:
        Path to the model_card.json sidecar.
    """
    import pygam
    import joblib
    from datetime import date

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(gam, path)
    card = {
        "pygam_version": pygam.__version__,
        "season_range": list(season_range),
        "n_rushers": n_rushers,
        "trained_date": date.today().isoformat(),
        "model_formula": "LinearGAM(l(0) + l(1) + l(2))",
        "features": list(RB_EVAL_FEATURES),
        "target": "unadjusted_epa",
        "note": "xREPA analytical artifact — NOT bundled into sdv-py.",
    }
    card_path = path.with_suffix(".json")
    card_path.write_text(json.dumps(card, indent=2))
    return card_path


def load_model(path: str | Path) -> "LinearGAM":  # noqa: F821
    """Load a persisted GAM from disk."""
    import joblib
    return joblib.load(Path(path))
