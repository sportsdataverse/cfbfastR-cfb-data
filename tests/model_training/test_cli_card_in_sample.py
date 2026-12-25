"""Every trained card states its holdout status: sdv-py tests/cfb/test_model_cards.py fails a bundled
CFB card that has neither a holdout nor ``in_sample: true`` with a reason over 40 characters."""

import hashlib
import importlib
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


def _assert_in_sample(card):
    assert card["in_sample"] is True and "holdout_seasons" not in card
    assert len(card["in_sample_reason"]) > 40


def _fg_matrix(df):
    return None, np.zeros(3), None


def _xpass_matrix(df):
    return None, np.zeros(4), None


_fg_matrix.__name__, _xpass_matrix.__name__ = (
    "fg_matrix",
    "xpass_matrix",
)  # the card names the filter


@pytest.mark.parametrize(
    ("argv", "module", "features", "cmd", "kept", "rows", "oos", "rounds"),
    [
        (
            ["train-fg"],
            "train_fg",
            C.FG_FEATURES,
            "train-fg",
            "fg_matrix",
            3,
            "fg_model.refit_checks.json",
            C.FG_NROUNDS,
        ),
        (
            ["train-ep"],
            "train_ep",
            ["down", "distance"],
            "train-ep",
            None,
            5,
            "loso --model ep",
            C.EP_NROUNDS,
        ),
        (
            ["train-xpass"],
            "train_xpass",
            ["down", "distance"],
            "train-xpass",
            "xpass_matrix",
            4,
            "loso --model xpass",
            C.XPASS_NROUNDS,
        ),
        (
            ["train-wp", "--variant", "naive"],
            "train_wp",
            ["down", "distance"],
            "train-wp --variant naive",
            None,
            5,
            None,
            C.WP_NAIVE_NROUNDS,
        ),
        (
            ["--stage", "1", "train-wp", "--variant", "spread"],
            "train_wp",
            ["down", "distance"],
            "--stage 1 train-wp --variant spread",
            None,
            5,
            None,
            C.WP_SPREAD_NROUNDS_STAGE1,
        ),
    ],
)
def test_train_card_says_in_sample_and_why(
    tmp_path, monkeypatch, argv, module, features, cmd, kept, rows, oos, rounds
):
    pbp = tmp_path / "pbp_full.parquet"
    pl.DataFrame({"season": [2004, 2015, 2026, 2026, 2026]}).write_parquet(pbp)
    monkeypatch.setattr(cli, "add_winner", lambda df: df)
    mod = importlib.import_module(f"cfb_model_build.model_training.{module}")
    monkeypatch.setattr(mod, module, lambda df, **kw: _booster(features))
    feats = importlib.import_module("cfb_model_build.model_training.features")
    monkeypatch.setattr(feats, "fg_matrix", _fg_matrix)
    monkeypatch.setattr(feats, "xpass_matrix", _xpass_matrix)
    out = tmp_path / "m.ubj"

    assert cli.main([*argv, "--pbp", str(pbp), "--out", str(out)]) == 0

    card = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    _assert_in_sample(card)
    reason = card["in_sample_reason"]
    assert f"model_training {cmd} on " in reason
    assert "pbp_full.parquet: 5 rows, 2004, 2015, 2026" in reason
    assert card["n_training_rows"] == rows and f"n_training_rows = {rows:,}." in reason
    assert (
        (f"that {kept} keeps ({cli._KEPT_ROWS[kept]})" in reason)
        if kept
        else ("the whole training_frame" in reason)
    )
    assert ("Out-of-season error is " in reason and oos in reason) if oos else ("Out-of-season" not in reason)
    assert card["num_boost_round"] == rounds


def test_two_point_trains_only_through_its_gate():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["train-two-pt", "--out", "x.ubj"])


def test_cp_card_says_in_sample_and_why(tmp_path):
    from cfb_model_build.cpoe.train_cp import save_cp_model

    out = tmp_path / "cfb_cp_model.ubj"
    save_cp_model(
        _booster(["a", "b"]), out, features=["a", "b"], in_sample_reason="x" * 41
    )
    card = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    _assert_in_sample(card)


def test_fd_card_says_in_sample_and_why(tmp_path, monkeypatch):
    from cfb_model_build.model_training.fourth_down import cli as fd_cli
    from cfb_model_build.model_training.fourth_down import train
    from cfb_model_build.model_training.fourth_down.constants import FD_FEATURES_ERA_ONEHOT

    pbp = tmp_path / "plays.parquet"
    pl.DataFrame({"season": [2014, 2025, 2025, 2025], "game_id": [1, 2, 3, 9]}).write_parquet(pbp)
    manifest = tmp_path / "holdout.json"
    manifest.write_text(json.dumps({"game_ids": [9]}))
    fit = {}

    def fake_fit(plays, nrounds, era_onehot):
        fit.update(game_ids=plays["game_id"].to_list(), era_onehot=era_onehot)
        return _booster(FD_FEATURES_ERA_ONEHOT)

    monkeypatch.setattr(train, "train_from_plays", fake_fit)
    out = tmp_path / "fd_model.ubj"

    argv = ["train-fd", "--pbp", str(pbp), "--out", str(out), "--exclude-holdout", str(manifest)]
    assert fd_cli.main(argv) == 0

    assert fit == {"game_ids": [1, 2, 3], "era_onehot": True}  # the holdout game never reaches the fit
    card = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    _assert_in_sample(card)
    assert "keeps of 3 loaded plays, 2014, 2025" in card["in_sample_reason"]
    assert card["training_seasons"] == [2014, 2025]
    assert card["holdout_excluded_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()


def test_fd_run_never_leaves_a_stale_card_and_ignores_null_seasons(tmp_path, monkeypatch):
    from cfb_model_build.model_training import model_card
    from cfb_model_build.model_training.fourth_down import cli as fd_cli
    from cfb_model_build.model_training.fourth_down import train
    from cfb_model_build.model_training.fourth_down.constants import FD_FEATURES_ERA_ONEHOT

    pbp = tmp_path / "plays.parquet"
    pl.DataFrame({"season": [2014, None, 2025], "game_id": [1, 2, 3]}).write_parquet(pbp)
    monkeypatch.setattr(train, "train_from_plays", lambda plays, nrounds, era_onehot: _booster(FD_FEATURES_ERA_ONEHOT))
    out = tmp_path / "fd_model.ubj"
    out.with_suffix(".json").write_text(json.dumps({"from": "the last fit"}))

    def boom(*a, **k):
        raise RuntimeError("died writing the card")

    monkeypatch.setattr(model_card, "write_xgb_model_card", boom)
    with pytest.raises(RuntimeError, match="died writing"):
        fd_cli.main(["train-fd", "--pbp", str(pbp), "--out", str(out)])
    assert out.exists() and not out.with_suffix(".json").exists()
    monkeypatch.undo()
    monkeypatch.setattr(train, "train_from_plays", lambda plays, nrounds, era_onehot: _booster(FD_FEATURES_ERA_ONEHOT))
    assert fd_cli.main(["train-fd", "--pbp", str(pbp), "--out", str(out)]) == 0
    assert json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["training_seasons"] == [2014, 2025]
