import json
from pathlib import Path

import pytest

from cfb_model_build.cfb_model_publish.artifacts import plan_uploads, upload_artifacts


#: what every bundled card must say when it names no holdout (the publisher checks it)
_IN = {"in_sample": True, "in_sample_reason": "x" * 41}


#: release metadata sidecars -- asserted separately, not a data asset
SIDECARS = ("timestamp.", "package_function.")


def _data_calls(calls):
    """gh calls minus the four release sidecars."""
    return [
        c
        for c in calls
        if not (c[:2] == ["release", "upload"] and Path(c[3]).name.startswith(SIDECARS))
    ]


def _seed(tmp_path):
    (tmp_path / "ep.ubj").write_bytes(b"x")
    (tmp_path / "ep.json").write_text(json.dumps({"model_type": "ep", **_IN}))
    (tmp_path / "xrepa_final.pkl").write_bytes(b"y")
    (tmp_path / "xrepa_final.json").write_text(json.dumps({"target": "x"}))
    return tmp_path


def test_plan_uploads_lists_models_and_cards(tmp_path):
    files = {p.name for p in plan_uploads(_seed(tmp_path))}
    assert files == {"ep.ubj", "ep.json", "xrepa_final.pkl", "xrepa_final.json"}


def test_plan_uploads_refuses_a_qbr_model_without_a_passing_gate(tmp_path):
    """A QBR model publishes only beside a passing gate record for its exact bytes."""
    import pytest

    from cfb_model_build.model_training.train_qbr import sha256

    (tmp_path / "qbr.ubj").write_bytes(b"model bytes")
    (tmp_path / "qbr.json").write_text(json.dumps({"model_type": "qbr", **_IN}))
    with pytest.raises(RuntimeError, match="no gate record"):
        plan_uploads(tmp_path)
    from cfb_model_build.model_training import train_qbr as T

    gate = {
        "passed": True,
        "candidate_sha256": sha256(tmp_path / "qbr.ubj"),
        "incumbent_sha256": sha256(T.bundled_qbr_model()),
        "chosen": "no_spread",
        "arms": {"no_spread": {"ci_hi": -1.0, "n": T.MIN_HOLDOUT}},
        "holdout": {**T.HOLDOUT, "weeks": list(T.HOLDOUT["weeks"]), "match_rate": 1.0},
    }
    (tmp_path / "qbr.gate.json").write_text(json.dumps(gate))
    assert {p.name for p in plan_uploads(tmp_path)} == {"qbr.ubj", "qbr.json", "qbr.gate.json"}
    (tmp_path / "qbr.ubj").write_bytes(b"a different model")
    with pytest.raises(RuntimeError, match="sha256"):
        plan_uploads(tmp_path)
    # a card without model_type falls back to the file stem ("qbr_model"): still gated
    other = tmp_path / "bundle"
    other.mkdir()
    (other / "qbr_model.ubj").write_bytes(b"model bytes")
    (other / "qbr_model.json").write_text(json.dumps({}))
    with pytest.raises(RuntimeError, match="no gate record"):
        plan_uploads(other)


def test_plan_uploads_refuses_two_retrains_in_one_folder(tmp_path):
    """A stale copy at the root and a new one in v2/ would both ship as ep_model.ubj."""
    _seed(tmp_path)
    v2 = tmp_path / "v2"
    v2.mkdir()
    (v2 / "ep_model.ubj").write_bytes(b"new")
    (v2 / "ep_model.json").write_text(json.dumps({"model_type": "ep", **_IN}))
    with pytest.raises(RuntimeError, match=r"ep\.ubj and .*ep_model\.ubj would both publish as ep_model\.ubj"):
        plan_uploads(tmp_path)
    assert {p.name for p in plan_uploads(v2)} == {"ep_model.ubj", "ep_model.json"}


def test_a_qbr_model_brings_its_committed_gate_record(tmp_path):
    """The live model's record is in models/qbr; the publisher finds it by the model's sha256 alone."""
    from cfb_model_build.cfb_model_publish import artifacts as A
    from cfb_model_build.model_training import train_qbr as T

    live = T.bundled_qbr_model()  # the exact bytes cfb_model_artifacts serves as qbr_model.ubj
    record = A.QBR_RECORDS / "qbr_r2.gate.json"
    assert json.loads(record.read_text())["candidate_sha256"] == T.sha256(live)
    (tmp_path / "qbr.ubj").write_bytes(Path(live).read_bytes())
    (tmp_path / "qbr.json").write_text(json.dumps({"model_type": "qbr", **_IN}))
    assert {p.name for p in plan_uploads(tmp_path)} == {"qbr.ubj", "qbr.json", "qbr.gate.json"}
    assert (tmp_path / "qbr.gate.json").read_bytes() == record.read_bytes()

    # any other bytes have no committed record, and stay refused
    other = tmp_path / "other"
    other.mkdir()
    (other / "qbr.ubj").write_bytes(b"ungated")
    (other / "qbr.json").write_text(json.dumps({"model_type": "qbr", **_IN}))
    with pytest.raises(RuntimeError, match="no gate record"):
        plan_uploads(other)


def _boom(*_a, **_k):
    raise AssertionError("should not be called")


def test_dry_run_uploads_nothing(tmp_path):
    calls = []
    # dry-run must be network-free: it must NOT probe for release existence.
    res = upload_artifacts(
        _seed(tmp_path),
        "test_model_artifacts",
        "owner/repo",
        dry_run=True,
        runner=lambda args: calls.append(args),
        exists_check=_boom,
    )
    assert res["uploaded"] == 0 and len(res["files"]) == 4 and calls == []
    assert res["created_release"] is False


def test_upload_invokes_runner_per_file(tmp_path):
    calls = []
    res = upload_artifacts(
        _seed(tmp_path),
        "test_model_artifacts",
        "owner/repo",
        dry_run=False,
        runner=lambda args: calls.append(args),
        exists_check=lambda tag, repo: True,
    )
    assert res["uploaded"] == 4 and len(_data_calls(calls)) == 4
    assert res["created_release"] is False
    assert not any(c[:2] == ["release", "create"] for c in calls)


def test_creates_release_when_missing(tmp_path):
    calls = []
    res = upload_artifacts(
        _seed(tmp_path),
        "test_model_artifacts",
        "owner/repo",
        dry_run=False,
        runner=lambda args: calls.append(args),
        exists_check=lambda tag, repo: False,
    )
    # first call creates the release, then one upload per file
    assert calls[0][:4] == ["release", "create", "test_model_artifacts", "--repo"]
    assert res["created_release"] is True
    assert res["uploaded"] == 4 and len(_data_calls(calls)) == 5


def test_skips_create_when_present(tmp_path):
    calls = []
    res = upload_artifacts(
        _seed(tmp_path),
        "test_model_artifacts",
        "owner/repo",
        dry_run=False,
        runner=lambda args: calls.append(args),
        exists_check=lambda tag, repo: True,
    )
    assert res["created_release"] is False
    assert all(c[0:2] != ["release", "create"] for c in calls)
    assert res["uploaded"] == 4 and len(_data_calls(calls)) == 4


# --- the exists check and the create race ----------------------------------------
# On 2026-10-03 the Saturday daily lost its adv_st_returners publish: a transient
# failure of the existence probe read as "missing", `gh release create` then got
# HTTP 422 "Release.tag_name already exists", and the retrying runner failed the
# step. Only a 404 means missing; losing the create race is a success.


class _Proc:
    def __init__(self, returncode, stderr=""):
        self.returncode, self.stderr, self.stdout = returncode, stderr, ""


def _fake_gh_api(outcomes):
    outcomes = list(outcomes)

    def run(cmd, **_k):
        assert cmd[:2] == ["gh", "api"]
        return outcomes.pop(0)

    return run


def test_exists_check_only_a_404_means_missing(monkeypatch):
    from cfb_model_build.cfb_model_publish import artifacts as mod

    monkeypatch.setattr(mod.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(mod.subprocess, "run", _fake_gh_api([_Proc(1, "gh: Not Found (HTTP 404)")]))
    assert mod._gh_release_exists("tag", "owner/repo") is False
    # a transient 502 is retried, and the release that IS there is reported as present
    monkeypatch.setattr(
        mod.subprocess, "run", _fake_gh_api([_Proc(1, "gh: HTTP 502"), _Proc(0)])
    )
    assert mod._gh_release_exists("tag", "owner/repo") is True


def test_exists_check_raises_instead_of_guessing_missing(monkeypatch):
    from cfb_model_build.cfb_model_publish import artifacts as mod

    monkeypatch.setattr(mod.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        _fake_gh_api([_Proc(1, "gh: HTTP 403 rate limit exceeded")] * mod.GH_RETRY_ATTEMPTS),
    )
    with pytest.raises(RuntimeError, match="cannot tell whether release"):
        mod._gh_release_exists("tag", "owner/repo")


def test_losing_the_create_race_is_a_success(tmp_path):
    import subprocess

    answers = iter([False, True])  # missing at the check, present after the failed create
    calls = []

    def runner(args):
        calls.append(args)
        if args[:2] == ["release", "create"]:
            raise subprocess.CalledProcessError(1, ["gh", *args])

    res = upload_artifacts(
        _seed(tmp_path),
        "test_model_artifacts",
        "owner/repo",
        dry_run=False,
        runner=runner,
        exists_check=lambda tag, repo: next(answers),
    )
    assert res["created_release"] is False
    assert res["uploaded"] == 4 and len(_data_calls(calls)) == 5


def test_a_failed_create_of_a_still_missing_release_propagates(tmp_path):
    import subprocess

    def runner(args):
        if args[:2] == ["release", "create"]:
            raise subprocess.CalledProcessError(1, ["gh", *args])

    with pytest.raises(subprocess.CalledProcessError):
        upload_artifacts(
            _seed(tmp_path),
            "test_model_artifacts",
            "owner/repo",
            dry_run=False,
            runner=runner,
            exists_check=lambda tag, repo: False,
        )


def test_stage_bundle_renames_and_rebuilds_the_manifest(tmp_path):
    """Trainer names map to bundle names, entries are recomputed, untrained entries are kept."""
    import hashlib

    import numpy as np
    import xgboost as xgb

    from cfb_model_build.cfb_model_publish.artifacts import bundle_name, stage_bundle

    art = tmp_path / "artifacts"
    art.mkdir()
    d = xgb.DMatrix(np.array([[0.0, 1.0], [1.0, 0.0]]), label=[0, 1], feature_names=["a", "b"])
    xgb.train({"objective": "binary:logistic"}, d, num_boost_round=1).save_model(str(art / "ep.ubj"))
    (art / "ep.json").write_text(json.dumps({"model_type": "ep", **_IN}))
    manifest = tmp_path / "MANIFEST.json"
    manifest.write_text(json.dumps({"bundle": "cfb_model_artifacts", "assets": {
        "ep_model.ubj": {"sha256": "old", "bytes": 1}, "wp_ot_reach.ubj": {"sha256": "keep", "bytes": 2}}}))

    files = stage_bundle(art, tmp_path / "out", manifest)

    assert [f.name for f in files] == ["ep_model.ubj", "ep_model.card.json", "MANIFEST.json"]
    m = json.loads(files[-1].read_text())
    ubj = m["assets"]["ep_model.ubj"]
    assert ubj["sha256"] == hashlib.sha256(files[0].read_bytes()).hexdigest()
    assert ubj["features"] == ["a", "b"] and ubj["objective"] == "binary:logistic"
    assert ubj["card"] == "ep_model.card.json" and "ep_model.card.json" in m["assets"]
    assert m["assets"]["wp_ot_reach.ubj"] == {"sha256": "keep", "bytes": 2}
    assert bundle_name("qbr.gate.json") == "qbr_model.gate.json"
    assert bundle_name("wp_spread.json") == "wp_spread.card.json"
    # the names cfbfastR and sdv-py read, not the trainers' output names
    assert bundle_name("fg.ubj") == "fg_model.ubj" and bundle_name("xpass.json") == "xpass_model.card.json"
    # the FG refit record keeps its suffix, as a gate record does
    assert bundle_name("fg.refit_checks.json") == "fg_model.refit_checks.json"


def test_artifacts_cli_defaults_to_the_bundle_tag():
    """`artifacts` without --tag targets cfb_model_artifacts, the one tag cfbfastR and sdv-py read."""
    from cfb_model_build.cfb_model_publish.cli import build_parser

    args = build_parser().parse_args(["artifacts", "--artifacts", "artifacts"])
    assert args.tag == "cfb_model_artifacts"


def test_artifacts_cli_refuses_the_bundle_tag_without_a_manifest(tmp_path):
    """A raw run (trainer names, no MANIFEST rebuild) must never reach the bundle tag."""
    from cfb_model_build.cfb_model_publish.cli import main

    (tmp_path / "wp_spread.ubj").write_bytes(b"x")
    with pytest.raises(ValueError, match="--bundle-manifest"):
        main(["artifacts", "--artifacts", str(tmp_path), "--dry-run"])


def test_upload_refuses_the_retired_tag(tmp_path):
    with pytest.raises(ValueError, match="retired"):
        upload_artifacts(tmp_path, "espn_cfb_model_artifacts", "o/r", dry_run=True)


@pytest.mark.parametrize("bad,rc", [([], 0), (["ep_model.ubj"], 1)])
def test_bundle_publish_verifies_and_fails_on_a_stale_manifest(monkeypatch, tmp_path, bad, rc):
    """A real bundle publish re-checks every asset against MANIFEST.json and exits 1 on a mismatch."""
    from cfb_model_build.cfb_model_publish import cli

    staged = [tmp_path / "ep_model.ubj", tmp_path / "MANIFEST.json"]
    monkeypatch.setattr(cli, "stage_bundle", lambda *a: staged)
    monkeypatch.setattr(cli, "upload_artifacts", lambda *a, **k: {"uploaded": 2, "files": staged, "tag": a[1]})
    calls = []
    monkeypatch.setattr(cli, "verify_bundle", lambda tag, repo: calls.append(tag) or bad)
    m = tmp_path / "prev.json"
    m.write_text("{}")
    assert cli.main(["artifacts", "--artifacts", str(tmp_path), "--bundle-manifest", str(m)]) == rc
    assert calls == ["cfb_model_artifacts"]


def test_plan_uploads_refuses_a_two_pt_model_without_a_passing_gate(tmp_path):
    """sdv-py #457: a two-point model publishes only beside a passing gate record for its bytes."""
    from cfb_model_build.model_training.two_pt_gate import _sha, bundled_two_pt_model

    (tmp_path / "two_pt_model.ubj").write_bytes(b"model bytes")
    (tmp_path / "two_pt_model.json").write_text(json.dumps({"model_type": "two_pt", **_IN}))
    with pytest.raises(RuntimeError, match="no gate record"):
        plan_uploads(tmp_path)
    rec = {
        "candidate_sha256": _sha(tmp_path / "two_pt_model.ubj"),
        "incumbent_sha256": _sha(bundled_two_pt_model()),
        "arms": {"new": {"slope": 1.0, "mean_pred": 0.43, "observed": 0.43}},
        "paired": {"new-base": {"hi": -0.001}, "new-incumbent_served": {"hi": -0.001}},
    }
    (tmp_path / "two_pt_model.gate.json").write_text(json.dumps(rec))
    assert {p.name for p in plan_uploads(tmp_path)} == {
        "two_pt_model.ubj",
        "two_pt_model.json",
        "two_pt_model.gate.json",
    }
    rec["paired"]["new-base"]["hi"] = 0.001  # its own "passed" flag is never read
    (tmp_path / "two_pt_model.gate.json").write_text(json.dumps({**rec, "passed": True}))
    with pytest.raises(RuntimeError, match="does not pass"):
        plan_uploads(tmp_path)
    rec["paired"]["new-base"]["hi"] = -0.001
    (tmp_path / "two_pt_model.gate.json").write_text(json.dumps({**rec, "incumbent_sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="another incumbent"):
        plan_uploads(tmp_path)
    (tmp_path / "two_pt_model.gate.json").write_text(json.dumps(rec))
    (tmp_path / "two_pt_model.ubj").write_bytes(b"a different model")
    with pytest.raises(RuntimeError, match="not the model"):
        plan_uploads(tmp_path)


def test_plan_uploads_refuses_an_fg_model_without_a_passing_record(tmp_path):
    """sdv-py #1632: an FG model publishes only beside a passing refit_checks record for its bytes."""
    from cfb_model_build.model_training.two_pt_gate import _sha

    (tmp_path / "fg.ubj").write_bytes(b"model bytes")
    (tmp_path / "fg.json").write_text(json.dumps({"model_type": "fg", **_IN}))
    with pytest.raises(RuntimeError, match="no refit_checks record"):
        plan_uploads(tmp_path)
    rec = {
        "candidate_sha256": _sha(tmp_path / "fg.ubj"),
        "rises_by_era": {f"era{e}": [] for e in range(4)},
        "paired": {"new-previous_recipe": {"hi": -0.00002}, "new-base": {"hi": -0.02, "seasons": 23}},
        "arms": {"new": {"slope": 0.98, "mean_pred": 0.734, "observed": 0.735}},
        "n": 44835,
        "by_band": {f"era{e}": {"17-39": {"n": 100}} for e in range(4)},
        "fg_passed": True,
    }
    (tmp_path / "fg.refit_checks.json").write_text(json.dumps({"fg": rec}))
    assert {p.name for p in plan_uploads(tmp_path)} == {"fg.ubj", "fg.json", "fg.refit_checks.json"}
    # a failed record: the rule is re-derived, its own fg_passed flag is not trusted
    failed = {**rec, "rises_by_era": {**rec["rises_by_era"], "era3": [56]}}
    (tmp_path / "fg.refit_checks.json").write_text(json.dumps({"fg": failed}))
    with pytest.raises(RuntimeError, match="failed refit_checks"):
        plan_uploads(tmp_path)
    # a passing record for other bytes
    (tmp_path / "fg.refit_checks.json").write_text(json.dumps({"fg": rec}))
    (tmp_path / "fg.ubj").write_bytes(b"a different model")
    with pytest.raises(RuntimeError, match="checked other bytes"):
        plan_uploads(tmp_path)

    # staged: the record ships as fg_model.refit_checks.json with a plain sha/bytes MANIFEST entry
    import numpy as np
    import xgboost as xgb

    from cfb_model_build.cfb_model_publish.artifacts import stage_bundle

    d = xgb.DMatrix(np.array([[0.0], [1.0]]), label=[0, 1], feature_names=["yards_to_goal"])
    xgb.train({"objective": "binary:logistic"}, d, num_boost_round=1).save_model(str(tmp_path / "fg.ubj"))
    rec["candidate_sha256"] = _sha(tmp_path / "fg.ubj")
    (tmp_path / "fg.refit_checks.json").write_text(json.dumps({"fg": rec}))
    manifest = tmp_path / "MANIFEST.json"
    manifest.write_text(json.dumps({"assets": {}}))
    files = stage_bundle(tmp_path, tmp_path / "out", manifest)
    assert {f.name for f in files} == {"fg_model.ubj", "fg_model.card.json", "fg_model.refit_checks.json", "MANIFEST.json"}
    assets = json.loads(files[-1].read_text())["assets"]
    staged = tmp_path / "out" / "fg_model.refit_checks.json"
    assert assets["fg_model.refit_checks.json"] == {"sha256": _sha(staged), "bytes": staged.stat().st_size}
    assert assets["fg_model.ubj"]["card"] == "fg_model.card.json"


def test_plan_uploads_refuses_a_card_without_its_holdout_status(tmp_path):
    """sdv-py fails a bundled card with no holdout unless it says in_sample and why; refuse it here first."""
    (tmp_path / "ep.ubj").write_bytes(b"x")
    card = tmp_path / "ep.json"
    reason = {"in_sample_reason": "x" * 41}
    for bad, match in (
        ({}, "neither holdout_seasons nor in_sample"),
        ({"in_sample": True, "holdout_seasons": [2026, 2026], **reason}, "both holdout_seasons and in_sample"),
        ({"holdout_seasons": [2026, 2026], "training_seasons": [2004, 2026]}, "must follow training_seasons"),
        ({"holdout_seasons": [2026, 2026]}, "must follow training_seasons"),  # no training range: no evidence
        (
            {"holdout_seasons": [2026, 2026], "training_seasons": [2004, 2025], "holdout_weeks": [1, 4],
             "holdout_scope": "weeks 5-14"},
            "does not name weeks 1-4",
        ),
        ({"in_sample": True, "in_sample_reason": "x" * 40}, "over 40 characters"),
    ):
        card.write_text(json.dumps({"model_type": "ep", **bad}))
        with pytest.raises(RuntimeError, match=match):
            plan_uploads(tmp_path)
    for good in ({"in_sample": True, **reason}, {"holdout_seasons": [2026, 2026], "training_seasons": [2004, 2025]}):
        card.write_text(json.dumps({"model_type": "ep", **good}))
        assert {p.name for p in plan_uploads(tmp_path)} == {"ep.ubj", "ep.json"}
    # pgwp is not in sdv-py's bundle, so its card is not held to the contract
    card.write_text(json.dumps({"model_type": "pregame_wp"}))
    assert {p.name for p in plan_uploads(tmp_path)} == {"ep.ubj", "ep.json"}


def test_plan_uploads_refuses_an_fd_model_without_a_passing_gate(tmp_path):
    """Owner 2026-12-13: an fd model publishes only beside a passing publish-gate record for its bytes."""
    from cfb_model_build.model_training.fourth_down import rebuild_gate as g

    (tmp_path / "fd_model.ubj").write_bytes(b"model bytes")
    (tmp_path / "fd_model.json").write_text(json.dumps({"model_type": "fourth_down", **_IN}))
    with pytest.raises(RuntimeError, match="no gate record"):
        plan_uploads(tmp_path)
    rec = {
        "rule": g.PUBLISH_RULE,
        "holdout_excluded_manifest_sha256": g.PREREG_SHA256["holdout_manifest"],
        "card_sha256": g.sha256(tmp_path / "fd_model.json"),
        "candidate_sha256": g.sha256(tmp_path / "fd_model.ubj"),
        "incumbent_sha256": g.sha256(g.bundled_fd_model()),
        "holdout_manifest_sha256": g.PREREG_SHA256["holdout_manifest"],
        "training_seasons": [2004, 2025],
        "n_plays": g.MIN_PLAYS,
        "n_games": g.MIN_GAMES,
        "r1_baseline_sha256": g.R1_BASELINE_SHA256,
        "paired": {
            g.PUBLISH_PAIR: {"brier_diff_hi": 0.0004, "cal_err_diff_hi": 0.004},
            g.R1_PAIR: {"brier_diff_hi": 0.0004, "cal_err_diff_hi": 0.004},
        },
    }
    (tmp_path / "fd_model.gate.json").write_text(json.dumps(rec))
    assert {p.name for p in plan_uploads(tmp_path)} == {"fd_model.ubj", "fd_model.json", "fd_model.gate.json"}
    rec["paired"][g.PUBLISH_PAIR]["brier_diff_hi"] = 0.0006  # its own "passed" flag is never read
    (tmp_path / "fd_model.gate.json").write_text(json.dumps({**rec, "passed": True}))
    with pytest.raises(RuntimeError, match="does not pass"):
        plan_uploads(tmp_path)
    rec["paired"][g.PUBLISH_PAIR]["brier_diff_hi"] = 0.0004
    (tmp_path / "fd_model.gate.json").write_text(json.dumps({**rec, "incumbent_sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="than the live one"):
        plan_uploads(tmp_path)
    (tmp_path / "fd_model.gate.json").write_text(json.dumps(rec))
    (tmp_path / "fd_model.json").write_text(json.dumps({"model_type": "fourth_down", "note": "edited", **_IN}))
    with pytest.raises(RuntimeError, match="not the one the gate read"):
        plan_uploads(tmp_path)
    (tmp_path / "fd_model.ubj").write_bytes(b"a different model")
    with pytest.raises(RuntimeError, match="not the model"):
        plan_uploads(tmp_path)
    for p in tmp_path.iterdir():
        p.unlink()
    (tmp_path / "fourth_down_era.ubj").write_bytes(b"era model")  # routed by model_type alone, no fd stem
    (tmp_path / "fourth_down_era.json").write_text(json.dumps({"model_type": "fourth_down_era", **_IN}))
    with pytest.raises(RuntimeError, match="no gate record"):
        plan_uploads(tmp_path)


def test_plan_uploads_refuses_a_model_named_for_another_family(tmp_path):
    """An FG booster saved as fd_model.ubj must not take the FG branch and ship as the fourth-down asset."""
    (tmp_path / "fd_model.ubj").write_bytes(b"fg booster")
    (tmp_path / "fd_model.json").write_text(json.dumps({"model_type": "fg", **_IN}))
    with pytest.raises(RuntimeError, match="model_type 'fg' on a fourth_down file name"):
        plan_uploads(tmp_path)
    (tmp_path / "fd_model.json").write_text(json.dumps({"model_type": "ep", **_IN}))
    with pytest.raises(RuntimeError, match="model_type 'ep' on a fourth_down file name"):
        plan_uploads(tmp_path)
