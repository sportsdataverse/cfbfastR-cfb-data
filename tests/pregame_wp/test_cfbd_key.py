"""Both CFBD readers take the key name the workflows export (no network)."""

from __future__ import annotations

import pytest

from betting import fetch_cfbd_lines
from cfb_model_build.pregame_wp import data_ingest

NAMES = ("CFBD_API_KEY", "CFB_DATA_API_KEY", "CFBD_DATA_API_KEY")


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch, tmp_path):
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(fetch_cfbd_lines, "_ENV_FALLBACK", tmp_path / ".env")


@pytest.mark.parametrize("module", [data_ingest, fetch_cfbd_lines])
@pytest.mark.parametrize("name", NAMES)
def test_each_key_name_is_read(module, name, monkeypatch):
    monkeypatch.setenv(name, "test")
    assert module._api_key() == "test"


@pytest.mark.parametrize("module", [data_ingest, fetch_cfbd_lines])
def test_the_workflow_name_wins(module, monkeypatch):
    monkeypatch.setenv("CFB_DATA_API_KEY", "old")
    monkeypatch.setenv("CFBD_API_KEY", "new")
    assert module._api_key() == "new"


def test_the_cfb_raw_env_file_may_use_the_workflow_name(tmp_path):
    (tmp_path / ".env").write_text("CFBD_API_KEY=from-file\n")
    assert fetch_cfbd_lines._api_key() == "from-file"


def test_a_missing_key_names_the_workflow_name():
    with pytest.raises(EnvironmentError, match="^CFBD_API_KEY not set"):
        data_ingest._api_key()
    with pytest.raises(SystemExit, match="^CFBD_API_KEY not set"):
        fetch_cfbd_lines._api_key()
