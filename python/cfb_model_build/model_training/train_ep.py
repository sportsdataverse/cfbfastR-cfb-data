"""EP model trainer (port of keepers 02_epa_xgb_model.R / model_training.R)."""
from __future__ import annotations

import polars as pl
import xgboost as xgb

from . import constants as C
from .features import ep_matrix
from cfb_model_build._xgb import with_device


def train_ep(df: pl.DataFrame, nrounds: int = C.EP_NROUNDS, *, feature_set: str = "shipped") -> xgb.Booster:
    """Fit the EP recipe on ``df``; ``feature_set`` is a key of ``C.EP_FEATURE_SETS``."""
    X, y, w = ep_matrix(df, feature_set=feature_set)
    dtrain = xgb.DMatrix(X, label=y, weight=w)
    return xgb.train(with_device(C.EP_PARAMS), dtrain, num_boost_round=nrounds)
