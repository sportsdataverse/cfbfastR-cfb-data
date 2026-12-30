"""EP's two out-of-fold files come from one leave-one-season-out fit.

The plays are three real games (one of 2022, two of 2025) from ``tests/cfb_data_build/fixtures``.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from cfb_model_build.cfb_model_reports.metrics import ep_class_metrics
from cfb_model_build.model_training import constants as C
from cfb_model_build.model_training import ingest, loso_oof_extra, train_ep
from cfb_model_build.model_training.cli import main

FIXTURES = Path(__file__).resolve().parents[1] / "cfb_data_build" / "fixtures"


@pytest.fixture(scope="module")
def pbp(tmp_path_factory):
    plays = [pl.read_parquet(FIXTURES / f"acc0340_pbp_{y}.parquet") for y in (2022, 2025)]
    df = ingest.clean_plays(pl.concat(plays, how="diagonal_relaxed"))
    df = ingest.add_weights(ingest.label_next_score_half(ingest._coerce_scoring_bools(df)))
    path = tmp_path_factory.mktemp("pbp") / "pbp_full.parquet"
    df.write_parquet(path)
    return path


def _count_fits(monkeypatch):
    fits = []
    real = train_ep.train_ep

    def fit(*args, **kwargs):
        fits.append(1)
        return real(*args, nrounds=5, **kwargs)

    monkeypatch.setattr(train_ep, "train_ep", fit)
    return fits


def _check_pair(folder):
    ep = pl.read_parquet(folder / "loso_ep_oof.parquet")
    cls = pl.read_parquet(folder / "loso_ep_class_oof.parquet")
    assert cls.columns == ["season", "y", *(f"p{k}" for k in range(7))]
    assert ep.height == cls.height > 400
    assert ep.select("season", "y").equals(cls.select("season", "y"))
    scores = np.array([C.EP_CLASS_TO_SCORE[c] for c in range(7)], float)
    prob = cls.select(f"p{k}" for k in range(7)).to_numpy()
    np.testing.assert_allclose(prob @ scores, ep["ep_pred"].to_numpy(), atol=1e-5)
    assert ep_class_metrics(folder / "loso_ep_class_oof.parquet", folder / "loso_ep_oof.parquet")


def test_cli_loso_ep_writes_both_files_from_one_fit(pbp, tmp_path, monkeypatch):
    fits = _count_fits(monkeypatch)
    main(["loso", "--pbp", str(pbp), "--model", "ep", "--oof-out", str(tmp_path / "loso_ep_oof.parquet")])
    assert len(fits) == 2  # one per held-out season
    _check_pair(tmp_path)


def test_loso_oof_extra_ep_writes_the_same_pair(pbp, monkeypatch):
    fits = _count_fits(monkeypatch)
    loso_oof_extra.main(["--artifacts", str(pbp.parent), "--targets", "ep"])
    assert len(fits) == 2
    _check_pair(pbp.parent)
