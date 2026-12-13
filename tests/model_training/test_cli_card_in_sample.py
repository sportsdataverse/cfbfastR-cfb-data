"""Every train-* card states it is in-sample and why: sdv-py tests/cfb/test_model_cards.py fails a
bundled CFB card that has neither a holdout nor ``in_sample: true`` with a reason over 40 characters."""

import json

import numpy as np
import pandas as pd
import polars as pl
import pytest
import xgboost as xgb

from cfb_model_build.model_training import cli
from cfb_model_build.model_training import constants as C


def _booster(features):
    X = pd.DataFrame(np.arange(4 * len(features)).reshape(4, -1), columns=features)
    return xgb.train(
        {"objective": "binary:logistic"}, xgb.DMatrix(X, label=[0, 1, 0, 1]), 2
    )


@pytest.mark.parametrize(
    ("cmd", "module", "fn", "features", "kept", "oos"),
    [
        (
            "train-fg",
            "train_fg",
            "train_fg",
            C.FG_FEATURES,
            "fg_matrix",
            "fg_model.refit_checks.json",
        ),
        ("train-ep", "train_ep", "train_ep", ["down", "distance"], None, None),
    ],
)
def test_train_card_says_in_sample_and_why(
    tmp_path, monkeypatch, cmd, module, fn, features, kept, oos
):
    import importlib

    pbp = tmp_path / "pbp_full.parquet"
    pl.DataFrame({"season": [2004, 2015, 2026, 2026, 2026]}).write_parquet(pbp)
    monkeypatch.setattr(cli, "add_winner", lambda df: df)
    monkeypatch.setattr(
        importlib.import_module(f"cfb_model_build.model_training.{module}"),
        fn,
        lambda df: _booster(features),
    )
    feats = importlib.import_module("cfb_model_build.model_training.features")

    def fg_matrix(df):  # named: the card names the filter by __name__
        return None, np.zeros(3), None

    monkeypatch.setattr(feats, "fg_matrix", fg_matrix)
    out = tmp_path / "m.ubj"

    assert cli.main([cmd, "--pbp", str(pbp), "--out", str(out)]) == 0

    card = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert card["in_sample"] is True and "holdout_seasons" not in card
    reason = card["in_sample_reason"]
    assert len(reason) > 40
    assert (
        f"model_training {cmd} on " in reason
        and "pbp_full.parquet: 5 rows, 2004-2026" in reason
    )
    assert f"n_training_rows = {card['n_training_rows']:,}." in reason
    assert card["n_training_rows"] == (3 if kept else 5)
    assert (
        (f"that {kept} keeps" in reason)
        if kept
        else ("the whole training_frame" in reason)
    )
    assert (oos in reason) if oos else ("Out-of-season" not in reason)


def test_wp_reason_names_its_variant():
    r = cli._in_sample_reason(
        "train-wp --variant naive", "f.parquet", 10, [2004, 2026], 10, None
    )
    assert (
        "model_training train-wp --variant naive on the whole training_frame (f.parquet: 10 rows, 2004-2026)"
        in r
    )
    assert "Out-of-season" not in r
