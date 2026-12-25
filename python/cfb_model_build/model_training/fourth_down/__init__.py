"""CFB model-training Track 2: fourth-down yards-gained model (76-class multi:softprob, one-hot rule era).

Usage:
    from cfb_model_build.model_training.fourth_down import train_from_plays
    model = train_from_plays(plays_df)  # FD_FEATURES_ERA_ONEHOT, the published contract
    model.save_model("fd_model.ubj")
"""
from __future__ import annotations

__version__ = "0.1.0"

from .constants import FD_FEATURES, FD_FEATURES_ERA_ONEHOT, FD_NROUNDS, FD_NUM_CLASS, FD_PARAMS
from .features import fd_features
from .train import train_fourth_down, train_from_plays

__all__ = [
    "FD_FEATURES",
    "FD_FEATURES_ERA_ONEHOT",
    "FD_NROUNDS",
    "FD_NUM_CLASS",
    "FD_PARAMS",
    "fd_features",
    "train_fourth_down",
    "train_from_plays",
]
