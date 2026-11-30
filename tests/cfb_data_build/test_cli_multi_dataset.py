"""`--dataset a b c` builds several datasets in ONE process (shared usage-box cache).

The driver relies on this for the 22 usage-box datasets (PY_USAGE): one process
computes create_usage_box once per final instead of once per dataset.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cfb_data_build import build, cli
from cfb_data_build.config import REGISTRY

ARGS = ["-s", "2008", "-e", "2008", "--no-fetch", "--base", "out/cfb"]
DRIVER = Path(__file__).resolve().parents[2] / "scripts" / "daily_cfb_processor.sh"
FAIL: dict[str, BaseException] = {}


@pytest.fixture
def calls(monkeypatch):
    seen: list[tuple[str, tuple, dict]] = []

    def fake_build(dataset, *a, **k):
        seen.append((dataset, a, k))
        if dataset in FAIL:
            raise FAIL[dataset]

    monkeypatch.setattr(cli, "build_dataset", fake_build)
    FAIL.clear()
    return seen


def test_single_dataset_passes_a_string(calls):
    assert cli.main(["--dataset", "adv_st_kickers", *ARGS]) == 0
    assert [c[0] for c in calls] == ["adv_st_kickers"]


def test_several_datasets_build_in_order_with_the_same_arguments(calls):
    order = ["adv_player_usage", "usage_players", "adv_st_team"]
    assert cli.main(["--dataset", *order, *ARGS]) == 0
    assert [c[0] for c in calls] == order
    for _, a, k in calls:
        assert a == (2008, 2008)
        assert k["base"] == "out/cfb"
        assert k["fetch"] is False
        assert k["publish"] is False


def test_one_failure_does_not_cost_the_rest(calls, capsys):
    FAIL["usage_players"] = RuntimeError("boom usage_players")
    order = ["adv_player_usage", "usage_players", "adv_st_team"]
    assert cli.main(["--dataset", *order, *ARGS]) == 1
    assert [c[0] for c in calls] == order
    out = capsys.readouterr()
    assert "::error ::usage_players (2008-2008) failed" in out.out
    assert "boom usage_players" in out.err  # the traceback is kept


def test_a_usage_error_fails_only_its_dataset(calls, capsys):
    # ap.error raises SystemExit, which is not an Exception subclass
    FAIL["usage_players"] = SystemExit(2)
    order = ["adv_player_usage", "usage_players", "adv_st_team"]
    assert cli.main(["--dataset", *order, *ARGS]) == 1
    assert [c[0] for c in calls] == order
    assert "::error ::usage_players (2008-2008) failed" in capsys.readouterr().out


def test_a_nonzero_return_counts_as_a_failure(calls, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_run_derived", lambda args: 1)
    assert cli.main(["--dataset", "adv_team_usage", "gamelog", *ARGS]) == 1
    assert [c[0] for c in calls] == ["adv_team_usage"]
    assert "::error ::gamelog (2008-2008) failed" in capsys.readouterr().out


def test_single_dataset_failure_still_raises(calls):
    FAIL["adv_st_team"] = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        cli.main(["--dataset", "adv_st_team", *ARGS])


def test_unknown_dataset_is_rejected(calls):
    with pytest.raises(SystemExit):
        cli.main(["--dataset", "adv_player_usage", "not_a_dataset", *ARGS])
    assert calls == []


def test_driver_py_usage_lists_only_usage_box_datasets():
    # argparse rejects the whole list on one bad name, so a typo here would
    # stop all 22 from building: pin every name to a usage-box spec.
    m = re.search(r'^PY_USAGE="([^"]*)"', DRIVER.read_text(encoding="utf-8"), re.M)
    assert m, "PY_USAGE not found in daily_cfb_processor.sh"
    names = m.group(1).split()
    assert len(names) == len(set(names)) == 22
    for ds in names:
        assert ds in REGISTRY, ds
        assert REGISTRY[ds].usage_section is not None, ds
    usage_specs = {k for k, v in REGISTRY.items() if v.usage_section is not None}
    assert set(names) == usage_specs


def test_usage_box_is_computed_once_per_final_per_process(monkeypatch):
    import sportsdataverse.football.usage_box as ub

    n = {"calls": 0}

    def fake_create(plays, parts, **k):
        n["calls"] += 1
        return {"player_usage": [{"x": 1}]}

    monkeypatch.setattr(ub, "create_usage_box", fake_create)
    monkeypatch.setattr(build, "_USAGE_CACHE", {})
    game = {
        "id": 401,
        "plays": [{"id": 1}],
        "play_participants": [],
        "game_rosters": None,
    }
    first = build._usage_box(game)
    second = build._usage_box(game)  # a second dataset's read of the same final
    assert n["calls"] == 1
    assert first is second
