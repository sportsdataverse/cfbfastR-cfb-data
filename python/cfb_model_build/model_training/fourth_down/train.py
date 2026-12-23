"""Fourth-down yards-gained model trainer.

Trains the 76-class multi:softprob XGBoost model that projects yards gained
on any 3rd/4th-down play, with the rule era one-hot (9 features, the published model) or ordinal (6). No sample weights (the original model trains without them,
unlike the EP/WP models in Track 1). Feature input is the X pandas DataFrame returned
by fd_features(); the caller is responsible for the df -> (X, y) split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

from .constants import FD_FEATURES, FD_FEATURES_ERA_ONEHOT, FD_NROUNDS, FD_PARAMS
from cfb_model_build._xgb import with_device


def train_fourth_down(
    X: pd.DataFrame,
    y: np.ndarray,
    nrounds: int = FD_NROUNDS,
) -> xgb.Booster:
    """Train the fourth-down yards-gained model.

    Args:
        X: Feature matrix holding FD_FEATURES (ordinal era) or FD_FEATURES_ERA_ONEHOT.
        y: Integer label array (class 0..75).
        nrounds: Number of boosting rounds (default 157, the confirmed recipe value).

    Returns:
        Trained xgboost.Booster with multi:softprob objective, 6 or 9 features, 76 classes.
    """
    cols = FD_FEATURES if "era" in X.columns else FD_FEATURES_ERA_ONEHOT
    dtrain = xgb.DMatrix(X[cols], label=y)
    return xgb.train(with_device(FD_PARAMS), dtrain, num_boost_round=nrounds)


def train_from_plays(
    plays: pl.DataFrame,
    nrounds: int = FD_NROUNDS,
    *,
    era_onehot: bool = True,
) -> xgb.Booster:
    """Filter plays, build features, and train in one step.

    Args:
        plays: polars DataFrame of final.json play records.
        nrounds: Number of boosting rounds.
        era_onehot: Fit the one-hot era features (the default, and the only contract sportsdataverse-py
            scores) or, when False, the ordinal ``era`` factor.

    Returns:
        Trained Booster.

    Raises:
        ValueError: if no training rows survive the fourth-down feature filter.
    """
    from .features import fd_features

    X, y = fd_features(plays, era_onehot=era_onehot)
    if len(X) == 0:
        raise ValueError(
            "No training rows survived the fourth-down feature filter. "
            "Check that plays include 3rd/4th-down rush/pass rows with "
            "overUnder, homeTeamSpread, and yardsGained present."
        )
    return train_fourth_down(X, y, nrounds=nrounds)
