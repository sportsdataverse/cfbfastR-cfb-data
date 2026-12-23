import json
import pathlib

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

from cfb_model_build.model_training.fourth_down import constants as C
from cfb_model_build.model_training.fourth_down.train import train_fourth_down

FIX = pathlib.Path(__file__).parent.parent.parent / "fixtures" / "model_training" / "fd_fixture_plays.json"


def _synth_fd_frame(n: int = 500) -> tuple:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {
            "down": rng.integers(3, 5, n),
            "distance": rng.integers(1, 20, n).astype(float),
            "yards_to_goal": rng.integers(5, 99, n).astype(float),
            "posteam_total": rng.uniform(20, 70, n),
            "posteam_spread": rng.uniform(-40, 40, n),
            "era": rng.integers(0, 4, n),
        }
    )
    y = rng.integers(0, 76, n)
    return X, y


def test_train_returns_booster():
    X, y = _synth_fd_frame()
    m = train_fourth_down(X, y, nrounds=3)
    assert isinstance(m, xgb.Booster)


def test_train_structure_6feat_76class_softprob():
    X, y = _synth_fd_frame()
    m = train_fourth_down(X, y, nrounds=3)
    cfg = json.loads(m.save_config())["learner"]
    assert m.num_features() == 6
    assert cfg["objective"]["name"] == "multi:softprob"
    assert cfg["learner_model_param"]["num_class"] == "76"


def test_train_nrounds_produces_expected_tree_count():
    X, y = _synth_fd_frame()
    m = train_fourth_down(X, y, nrounds=5)
    assert m.num_boosted_rounds() == 5


def test_train_feature_names_match_fd_features():
    X, y = _synth_fd_frame()
    m = train_fourth_down(X, y, nrounds=2)
    assert m.feature_names == C.FD_FEATURES


def test_train_from_plays_ordinal_era():
    from cfb_model_build.model_training.fourth_down.train import train_from_plays

    plays = pl.DataFrame(json.loads(FIX.read_text()), infer_schema_length=None)
    m = train_from_plays(plays, nrounds=2, era_onehot=False)
    assert isinstance(m, xgb.Booster)
    assert m.feature_names == C.FD_FEATURES


def test_train_from_plays_fits_the_one_hot_era_recipe_sdv_py_serves():
    from cfb_model_build.model_training.fourth_down.train import train_from_plays

    plays = pl.DataFrame(json.loads(FIX.read_text()), infer_schema_length=None).with_columns(season=pl.lit(2024))
    m = train_from_plays(plays, nrounds=2)  # the default: the only contract sdv-py scores
    assert m.feature_names == C.FD_FEATURES_ERA_ONEHOT


def test_train_fd_cli_real_path_skips_holdout_files_and_validates(tmp_path):
    """No stubs: --final-dir reads every file but the holdout's, fits one-hot, and --validate accepts it."""
    from cfb_model_build.model_training.fourth_down import cli as fd_cli

    plays = json.loads(FIX.read_text())
    final = tmp_path / "final"
    final.mkdir()
    for gid in (1, 9):
        (final / f"{gid}.json").write_text(json.dumps({"season": 2024, "plays": plays}))
    manifest = tmp_path / "holdout.json"
    manifest.write_text(json.dumps({"game_ids": [9]}))
    out = tmp_path / "fd_model.ubj"
    argv = ["train-fd", "--final-dir", str(final), "--out", str(out), "--nrounds", "1", "--validate",
            "--exclude-holdout", str(manifest)]
    assert fd_cli.main(argv) == 0
    card = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert f"of {len(plays)} loaded plays" in card["in_sample_reason"]  # game 9's copy was never read
    assert card["holdout_games_excluded"] == 1 and card["features"] == C.FD_FEATURES_ERA_ONEHOT
    assert xgb.Booster(model_file=str(out)).feature_names == C.FD_FEATURES_ERA_ONEHOT
