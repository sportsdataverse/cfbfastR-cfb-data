"""xPass (pass-vs-rush tendency) model trainer (reproduces xpass_model.ubj)."""
from __future__ import annotations

import polars as pl
import xgboost as xgb

from . import constants as C
from .features import xpass_matrix
from cfb_model_build._xgb import with_device


def train_xpass(df: pl.DataFrame, nrounds: int = C.XPASS_NROUNDS) -> xgb.Booster:
    X, y, _ = xpass_matrix(df)
    dtrain = xgb.DMatrix(X, label=y)
    return xgb.train(with_device(C.XPASS_PARAMS), dtrain, num_boost_round=nrounds)
