"""Opt-in local cfb-raw reads (CFB_RAW_LOCAL_READS) and the xgboost device switch.

Both default to the old behaviour: HTTP reads, CPU training. Only a full-history
local rebuild sets them.
"""

from __future__ import annotations

import json

import polars as pl
import pytest

from cfb_data_build import rosters_espn as R
from cfb_data_build import teams as T
from cfb_data_ingest import RAW_BASE, default_raw_base
from cfb_model_build._xgb import with_device


@pytest.fixture
def raw_root(tmp_path, monkeypatch):
    (tmp_path / "cfb" / "teams" / "json").mkdir(parents=True)
    monkeypatch.delenv("CFB_RAW_LOCAL_READS", raising=False)
    monkeypatch.delenv("CFB_RAW_ROOT", raising=False)
    return tmp_path


def test_default_is_http(raw_root):
    assert default_raw_base() == RAW_BASE


def test_cfb_raw_root_alone_does_not_switch(raw_root, monkeypatch):
    # the daily driver always exports CFB_RAW_ROOT (for the schedule master)
    monkeypatch.setenv("CFB_RAW_ROOT", str(raw_root))
    assert default_raw_base() == RAW_BASE


def test_opt_in_reads_the_local_checkout(raw_root, monkeypatch):
    monkeypatch.setenv("CFB_RAW_ROOT", str(raw_root))
    monkeypatch.setenv("CFB_RAW_LOCAL_READS", "1")
    assert default_raw_base() == (raw_root / "cfb").as_posix()


@pytest.mark.parametrize("root", [None, "missing"])
def test_opt_in_without_a_checkout_raises_instead_of_reading_http(
    tmp_path, monkeypatch, root
):
    monkeypatch.delenv("CFB_RAW_ROOT", raising=False)
    if root:
        monkeypatch.setenv("CFB_RAW_ROOT", str(tmp_path / root))
    monkeypatch.setenv("CFB_RAW_LOCAL_READS", "1")
    with pytest.raises(RuntimeError, match="CFB_RAW_LOCAL_READS is set"):
        default_raw_base()


def test_teams_bundle_is_read_from_the_local_checkout(raw_root, monkeypatch):
    bundle = {"season": 2024, "teams": {"1": {"id": "1"}}}
    (raw_root / "cfb" / "teams" / "json" / "2024.json").write_text(
        json.dumps(bundle), encoding="utf-8"
    )
    monkeypatch.setenv("CFB_RAW_ROOT", str(raw_root))
    monkeypatch.setenv("CFB_RAW_LOCAL_READS", "1")

    def no_http(*a, **k):
        raise AssertionError("HTTP used in local mode")

    monkeypatch.setattr(T.urllib.request, "urlopen", no_http)
    assert T.load_bundle(2024) == bundle


def test_rosters_local_mode_reads_the_checkout_and_skips_the_cache(
    raw_root, monkeypatch
):
    seen: dict = {}

    def fake_fetch(ids, raw_base, *, cache_dir, **k):
        seen.update(raw_base=raw_base, cache_dir=cache_dir)
        return []

    monkeypatch.setattr(R, "load_positions", lambda *a, **k: {})
    monkeypatch.setattr(R, "load_divisions", lambda *a, **k: {})
    monkeypatch.setattr(
        R,
        "load_cfbd_rosters",
        lambda *a, **k: pl.DataFrame(
            schema={
                "athlete_id": pl.Int64,
                **{v: pl.Utf8 for v in R.CFBD_COLS.values()},
            }
        ),
    )
    monkeypatch.setattr(R, "season_game_ids", lambda *a, **k: [1])
    monkeypatch.setattr(R, "fetch_game_rosters", fake_fetch)
    monkeypatch.setattr(R, "season_completed_games", lambda *a, **k: 0)

    R.build_season(2026, write=False, publish=False)  # default: HTTP + cache
    assert seen == {"raw_base": RAW_BASE, "cache_dir": ".cache/cfb_game_rosters"}

    monkeypatch.setenv("CFB_RAW_ROOT", str(raw_root))
    monkeypatch.setenv("CFB_RAW_LOCAL_READS", "1")
    R.build_season(2026, write=False, publish=False)
    assert seen == {"raw_base": (raw_root / "cfb").as_posix(), "cache_dir": None}


def test_xgb_device_unset_adds_only_the_thread_count(monkeypatch):
    monkeypatch.delenv("CFB_XGB_DEVICE", raising=False)
    p = {"max_depth": 5}
    assert with_device(p) == {"max_depth": 5, "nthread": 1}
    assert p == {"max_depth": 5}  # the constants dict is not mutated
    # an explicit thread count wins (cfb_higher_models pins 4, hpo 0)
    assert with_device({"nthread": 4}) == {"nthread": 4}


def test_xgb_device_from_env(monkeypatch):
    monkeypatch.setenv("CFB_XGB_DEVICE", "cuda")
    assert with_device({"max_depth": 5}) == {"max_depth": 5, "device": "cuda", "nthread": 1}
    # an explicit device in the params wins
    assert with_device({"device": "cpu"}) == {"device": "cpu", "nthread": 1}


def _tiny_booster():
    import numpy as np
    import xgboost as xgb

    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    d = xgb.DMatrix(X, label=[0, 1, 0, 1], feature_names=["a", "b"])
    return xgb.train(
        {"objective": "binary:logistic", "max_depth": 1}, d, num_boost_round=2
    )


@pytest.mark.parametrize("env, expected", [(None, "cpu"), ("cuda", "cuda")])
def test_the_card_records_the_training_device(tmp_path, monkeypatch, env, expected):
    import json as _json

    from cfb_model_build._xgb import effective_device
    from cfb_model_build.model_training.model_card import write_xgb_model_card

    if env is None:
        monkeypatch.delenv("CFB_XGB_DEVICE", raising=False)
    else:
        monkeypatch.setenv("CFB_XGB_DEVICE", env)
    card = write_xgb_model_card(
        tmp_path / "m.ubj",
        model_type="ep",
        label="y",
        model=_tiny_booster(),
        device=effective_device(),
    )
    assert _json.loads(card.read_text(encoding="utf-8"))["xgb_device"] == expected


def test_rebuild_cards_keeps_the_recorded_device(tmp_path, monkeypatch):
    import json as _json

    from cfb_model_build.model_training import rebuild_cards

    monkeypatch.delenv("CFB_XGB_DEVICE", raising=False)
    path = tmp_path / "ep_model.ubj"
    _tiny_booster().save_model(str(path))
    path.with_suffix(".card.json").write_text(
        _json.dumps({"model_type": "ep", "xgb_device": "cuda"}), encoding="utf-8"
    )
    out = rebuild_cards.rebuild_card(path, model_type="ep", label="y")
    assert _json.loads(out.read_text(encoding="utf-8"))["xgb_device"] == "cuda"


def _call_args(text: str, start: int) -> str:
    """The argument text of the call whose ``(`` ends at ``start``."""
    depth, i = 1, start
    while depth:
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        i += 1
    return text[start : i - 1]


def _model_sources():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "python" / "cfb_model_build"
    return [
        (p.relative_to(root).as_posix(), p.read_text(encoding="utf-8"))
        for p in root.rglob("*.py")
    ]


def test_every_training_stage_routes_through_with_device():
    """No xgboost fit may bypass the device switch: native train/cv or the sklearn API."""
    import re

    bare = []
    for rel, text in _model_sources():
        for m in re.finditer(r"\b(?:xgb|xgboost)\.(?:train|cv)\(", text):
            if not _call_args(text, m.end()).lstrip().startswith("with_device("):
                bare.append(f"{rel}: {m.group(0)}")
        for m in re.finditer(r"\bXGB(?:Regressor|Classifier|Ranker)\(", text):
            args = _call_args(text, m.end()).strip()
            if args and not args.startswith(
                "**with_device("
            ):  # an empty ctor only loads a model
                bare.append(f"{rel}: {m.group(0)}")
        if re.search(r"from xgboost import [^\n]*\b(?:train|cv)\b", text):
            bare.append(f"{rel}: from xgboost import train/cv")
    assert bare == []


def test_every_training_card_writer_records_the_device():
    """A card written after a fit must say which device trained it (rebuild_cards carries it)."""
    import re

    missing = []
    for rel, text in _model_sources():
        if rel.endswith(("model_card.py", "rebuild_cards.py")):
            continue
        for m in re.finditer(r"\bwrite_xgb_model_card\(", text):
            if "device=" not in _call_args(text, m.end()):
                missing.append(rel)
    assert missing == []


@pytest.mark.parametrize("flag", ["1", "true", "Yes", " on "])
def test_common_truthy_opt_ins_read_the_checkout(raw_root, monkeypatch, flag):
    monkeypatch.setenv("CFB_RAW_ROOT", str(raw_root))
    monkeypatch.setenv("CFB_RAW_LOCAL_READS", flag)
    assert default_raw_base() == (raw_root / "cfb").as_posix()


@pytest.mark.parametrize("flag", ["0", "false", "no", "off", ""])
def test_explicit_opt_outs_stay_on_http(raw_root, monkeypatch, flag):
    monkeypatch.setenv("CFB_RAW_ROOT", str(raw_root))
    monkeypatch.setenv("CFB_RAW_LOCAL_READS", flag)
    assert default_raw_base() == RAW_BASE


def test_an_unrecognised_opt_in_raises_instead_of_guessing(raw_root, monkeypatch):
    monkeypatch.setenv("CFB_RAW_ROOT", str(raw_root))
    monkeypatch.setenv("CFB_RAW_LOCAL_READS", "maybe")
    with pytest.raises(ValueError, match="CFB_RAW_LOCAL_READS"):
        default_raw_base()
