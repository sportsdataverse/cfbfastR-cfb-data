"""Sibling roots for the betting builders resolve on the droplet layout too (ACC-2026-0309)."""

from __future__ import annotations

from pathlib import Path

import pytest

from betting import _paths


def test_roots_sit_beside_this_repo(monkeypatch):
    monkeypatch.delenv("CFB_RAW_ROOT", raising=False)
    monkeypatch.delenv("CFBFASTR_DATA_ROOT", raising=False)
    here = Path(_paths.__file__).resolve().parents[2]  # this repo's checkout
    assert _paths.raw_root() == here.parent / "cfbfastR-cfb-raw"
    assert _paths.legacy_data_root() == here.parent / "cfbfastR-data"


def test_env_vars_win(monkeypatch, tmp_path):
    monkeypatch.setenv("CFB_RAW_ROOT", str(tmp_path / "raw"))
    monkeypatch.setenv("CFBFASTR_DATA_ROOT", str(tmp_path / "legacy"))
    assert _paths.raw_root() == tmp_path / "raw"
    assert _paths.legacy_data_root() == tmp_path / "legacy"


def test_require_names_the_env_var(tmp_path):
    assert _paths.require(tmp_path, "CFB_RAW_ROOT") == tmp_path
    with pytest.raises(FileNotFoundError, match="set CFB_RAW_ROOT"):
        _paths.require(tmp_path / "missing", "CFB_RAW_ROOT")


def test_consensus_refuses_a_wrong_raw_root(monkeypatch, tmp_path):
    """A wrong root must raise, not create ``cfb/`` under it (the old code mkdir'ed /mnt/cfbfastR-dev/...)."""
    import polars as pl

    import betting.build_odds_consensus as mod

    (tmp_path / "odds.parquet").touch()
    monkeypatch.setattr(mod, "ODDS", tmp_path / "odds.parquet")
    monkeypatch.setattr(mod, "OUT", tmp_path / "nowhere" / "cfb" / "odds_consensus.parquet")
    cons = pl.DataFrame({"game_id": [1], "home_spread": [-3.0], "over_under": [50.0]})
    monkeypatch.setattr(mod, "load_consensus_spreads", lambda _: cons)
    with pytest.raises(FileNotFoundError, match="CFB_RAW_ROOT"):
        mod.build()
    assert not (tmp_path / "nowhere").exists()
