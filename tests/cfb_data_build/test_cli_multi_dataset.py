"""`--dataset a b c` builds several datasets in ONE process (shared usage-box cache).

The driver relies on this for the 22 usage-box datasets (PY_USAGE): one process
computes create_usage_box once per final instead of once per dataset.
"""

from __future__ import annotations

import pytest

from cfb_data_build import cli

ARGS = ["-s", "2008", "-e", "2008", "--no-fetch"]
FAIL: set[str] = set()


@pytest.fixture
def calls(monkeypatch):
    seen: list[object] = []

    def fake_build(dataset, *a, **k):
        seen.append(dataset)
        if dataset in FAIL:
            raise RuntimeError(f"boom {dataset}")

    monkeypatch.setattr(cli, "build_dataset", fake_build)
    FAIL.clear()
    return seen


def test_single_dataset_passes_a_string(calls):
    assert cli.main(["--dataset", "adv_st_kickers", *ARGS]) == 0
    assert calls == ["adv_st_kickers"]


def test_several_datasets_build_in_order_in_one_call(calls):
    order = ["adv_player_usage", "usage_players", "adv_st_team"]
    assert cli.main(["--dataset", *order, *ARGS]) == 0
    assert calls == order


def test_one_failure_does_not_cost_the_rest(calls, capsys):
    FAIL.add("usage_players")
    order = ["adv_player_usage", "usage_players", "adv_st_team"]
    assert cli.main(["--dataset", *order, *ARGS]) == 1
    assert calls == order
    out = capsys.readouterr()
    assert "::error ::usage_players failed" in out.out
    assert "boom usage_players" in out.err  # the traceback is kept


def test_single_dataset_failure_still_raises(calls):
    FAIL.add("adv_st_team")
    with pytest.raises(RuntimeError):
        cli.main(["--dataset", "adv_st_team", *ARGS])


def test_unknown_dataset_is_rejected(calls):
    with pytest.raises(SystemExit):
        cli.main(["--dataset", "adv_player_usage", "not_a_dataset", *ARGS])
    assert calls == []
