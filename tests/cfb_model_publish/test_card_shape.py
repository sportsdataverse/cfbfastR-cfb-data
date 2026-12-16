"""The card shape guard: a bundle card cfbfastR could not parse never reaches cfb_model_artifacts.

Real cards only: ``wp_ot_reach`` before and after the 2026-12-15 overtime refit, byte copies of
sportsdataverse-py's bundled card at 1f618145b7e and 95b52d352ec. The refit's 3 x 7 -> 3 x 8 drive-model
``coef`` broke every cfbfastR that downloads cards.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from cfb_model_build.cfb_model_publish import artifacts, card_shape, cli
from cfb_model_build.cfb_model_publish.artifacts import BUNDLE_TAG, upload_artifacts

_FIX = Path(__file__).parent / "fixtures" / "card_shape"
_PRE = (_FIX / "wp_ot_reach.pre_refit.card.json").read_bytes()
_REFIT = (_FIX / "wp_ot_reach.refit.card.json").read_bytes()
_OT = "wp_ot_reach.card.json"
_COEF = "$.overtime.drive_model.coef: array[3x7] of number -> array[3x8] of number"
_REASON = "wp_ot_reach: cfbfastR 9.9.9 reads the 3x8 drive-model coef"


class _Release:
    """A fake ``gh``: serves ``files``, records every call that would change the release."""

    def __init__(self, files: dict[str, bytes], *, manifest: bool = True, listed: tuple = ()):
        self.files = dict(files)
        if manifest:
            names = [*files, *listed]
            self.files["MANIFEST.json"] = json.dumps({"assets": {n: {} for n in names}}).encode()
        self.writes: list[list[str]] = []

    def assets(self, tag, repo):
        assert (tag, repo) == (BUNDLE_TAG, "o/r")
        return set(self.files)

    def run(self, args):
        if args[:2] != ["release", "download"]:
            self.writes.append(args)
            return
        name = args[args.index("-p") + 1]
        if name not in self.files:
            raise RuntimeError("no assets match the file pattern")
        (Path(args[args.index("-D") + 1]) / name).write_bytes(self.files[name])


def _publish(tmp_path, rel, card: bytes = _REFIT, **kw):
    staged = [tmp_path / "wp_ot_reach.ubj", tmp_path / _OT, tmp_path / "MANIFEST.json"]
    for path, data in zip(staged, (b"booster", card, b"{}")):
        path.write_bytes(data)
    return upload_artifacts(
        tmp_path, BUNDLE_TAG, "o/r", files=staged, runner=rel.run, list_assets=rel.assets,
        exists_check=lambda tag, repo: True, **kw,
    )


def _perturb(node):
    """``node`` with every number moved: a refit that changes values and no shape."""
    if isinstance(node, dict):
        return {k: _perturb(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_perturb(v) for v in node]
    return node + 1 if isinstance(node, (int, float)) and not isinstance(node, bool) else node


def test_the_refit_card_changes_only_the_drive_model():
    assert card_shape.shape_changes(json.loads(_PRE), json.loads(_REFIT)) == [
        _COEF,
        "$.overtime.drive_model.features: array[7] of string -> array[8] of string",
        "$.overtime.drive_model.spread_column: absent -> object{fit, fit_date, training_rows}",
    ]


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_shape_change_is_refused_before_anything_uploads(tmp_path, dry_run):
    rel = _Release({_OT: _PRE})
    with pytest.raises(RuntimeError, match="card shape guard refused the publish") as exc:
        _publish(tmp_path, rel, dry_run=dry_run)
    assert _COEF in str(exc.value) and "ship a cfbfastR that reads the new shape first" in str(exc.value)
    assert rel.writes == []


def test_new_values_in_the_same_shape_publish(tmp_path):
    rel = _Release({_OT: json.dumps(_perturb(json.loads(_REFIT))).encode()})
    assert _publish(tmp_path, rel)["uploaded"] == 3
    assert [Path(c[3]).name for c in rel.writes[:3]] == ["wp_ot_reach.ubj", _OT, "MANIFEST.json"]


def test_a_doc_only_difference_publishes(tmp_path):
    served = json.loads(_REFIT)
    for key in ("caveats", "holdout_metrics"):
        del served[key]
    for key in ("live_bound_train_logloss", "impossible_states"):
        del served["overtime"][key]
    assert _publish(tmp_path, _Release({_OT: json.dumps(served).encode()}))["uploaded"] == 3


def test_every_other_change_to_the_card_is_a_shape_change():
    """Dropping any key outside the skip list, at the top level or under ``overtime``, is named."""
    card = json.loads(_REFIT)
    for path, keys in (("$", []), ("$.overtime", ["overtime"])):
        node = card
        for k in keys:
            node = node[k]
        for key in node:
            new = copy.deepcopy(card)
            parent = new
            for k in keys:
                parent = parent[k]
            del parent[key]
            skipped = f"{path}.{key}" in card_shape.DOC_ONLY_PATHS
            assert bool(card_shape.shape_changes(card, new)) is not skipped, f"{path}.{key}"


def test_a_new_card_has_no_shape_to_keep(tmp_path, capsys):
    assert _publish(tmp_path, _Release({"ep_model.card.json": b"{}"}))["uploaded"] == 3
    assert f"{_OT} is new" in capsys.readouterr().out


@pytest.mark.parametrize("allow", [None, _REASON])
@pytest.mark.parametrize(
    "rel, why",
    [
        (_Release({_OT: b"not json"}), "could not read the card the release serves"),
        (_Release({"x.ubj": b""}, listed=(_OT,)), "the MANIFEST lists it but the release does not serve it"),
        (_Release({_OT: _REFIT}, manifest=False), "cannot read o/r:cfb_model_artifacts MANIFEST.json"),
        (_Release({}, manifest=False), "cannot read o/r:cfb_model_artifacts MANIFEST.json"),
    ],
    ids=["unparseable", "listed-not-served", "no-manifest", "empty-release"],
)
def test_an_unknown_old_shape_fails_closed(tmp_path, rel, why, allow):
    """With or without the override: nobody can vouch for a shape nobody read."""
    with pytest.raises(RuntimeError, match="refus") as exc:
        _publish(tmp_path, rel, allow_card_shape_change=allow)
    assert why in str(exc.value)
    assert rel.writes == []


@pytest.mark.parametrize("served", [{_OT: _REFIT}, {}], ids=["known-card", "new-card"])
def test_a_card_r_cannot_parse_is_refused(tmp_path, served):
    """Python writes and reads NaN; jsonlite fails on the whole card, even for a skipped key."""
    card = json.loads(_REFIT)
    card["holdout_metrics"] = {"logloss": float("nan")}
    rel = _Release(served)
    with pytest.raises(RuntimeError, match="NaN is not JSON"):
        _publish(tmp_path, rel, json.dumps(card).encode(), allow_card_shape_change=_REASON)
    assert rel.writes == []


def test_an_override_does_not_carry_an_unreadable_card_along():
    check = card_shape.ShapeCheck(changed=["wp_ot_reach changed"], changed_cards=[_OT], unreadable=["ep_model: ?"])
    refusals, warning = card_shape.shape_verdict(check, _REASON, BUNDLE_TAG)
    assert refusals[:2] == ["ep_model: ?", "wp_ot_reach changed"] and warning is None


def test_a_release_that_cannot_be_listed_fails_closed(tmp_path):
    rel = _Release({_OT: _REFIT})

    def down(tag, repo):
        raise RuntimeError("cannot list the assets")

    rel.assets = down
    with pytest.raises(RuntimeError, match="cannot list the assets"):
        _publish(tmp_path, rel)
    assert rel.writes == []


@pytest.mark.parametrize(
    "reason, why",
    [
        ("", ""),
        ("wp_ot_reach: cfbfastR#248 reads it", "names no cfbfastR version"),
        ("cfbfastR 9.9.9 reads the 3x8 coef", f"not named: {_OT}"),
        ("wp_ot_reach_v2: cfbfastR 9.9.9", f"not named: {_OT}"),
    ],
)
def test_the_override_must_name_the_card_and_a_cfbfastr_version(tmp_path, reason, why):
    rel = _Release({_OT: _PRE})
    with pytest.raises(RuntimeError, match="refused") as exc:
        _publish(tmp_path, rel, allow_card_shape_change=reason)
    assert why in str(exc.value)
    assert rel.writes == []


def test_the_override_publishes_with_a_loud_warning(tmp_path, capsys):
    rel = _Release({_OT: _PRE})
    assert _publish(tmp_path, rel, allow_card_shape_change=_REASON)["uploaded"] == 3
    err = capsys.readouterr().err
    assert "WARNING: PUBLISHING a card SHAPE CHANGE" in err and _COEF in err and _REASON in err


def test_other_tags_are_not_guarded(tmp_path):
    """Dataset tags carry no card cfbfastR parses, and their dry runs stay network-free."""
    (tmp_path / _OT).write_bytes(_REFIT)

    def boom(*_a):
        raise AssertionError("should not be called")

    upload_artifacts(tmp_path, "cfb_ratings", "o/r", files=[tmp_path / _OT], dry_run=True, runner=boom, list_assets=boom)


def test_the_cli_hands_the_reason_to_the_uploader(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(cli, "stage_bundle", lambda *a: [])
    monkeypatch.setattr(cli, "upload_artifacts", lambda *a, **k: seen.update(k) or {"uploaded": 0, "files": [], "tag": a[1]})
    base = ["artifacts", "--artifacts", str(tmp_path), "--bundle-manifest", "m.json", "--dry-run"]
    assert cli.main([*base, "--allow-card-shape-change", _REASON]) == 0
    assert seen["allow_card_shape_change"] == _REASON
    assert cli.main(base) == 0
    assert seen["allow_card_shape_change"] is None


class _Proc:
    def __init__(self, returncode, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def test_listing_assets_retries_then_raises(monkeypatch):
    outcomes = [_Proc(1, stderr="gh: HTTP 502"), _Proc(0, stdout="a.ubj\na.card.json\n")]
    monkeypatch.setattr(artifacts.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(artifacts.subprocess, "run", lambda *_a, **_k: outcomes.pop(0))
    assert artifacts._gh_release_assets("t", "o/r") == {"a.ubj", "a.card.json"}
    for err in ("gh: HTTP 403 rate limit exceeded", "gh: Not Found (HTTP 404)"):
        outcomes[:] = [_Proc(1, stderr=err)] * artifacts.GH_RETRY_ATTEMPTS
        with pytest.raises(RuntimeError, match="cannot list the assets"):
            artifacts._gh_release_assets("t", "o/r")


#: sportsdataverse-py tests/test_cfb_release_cards.py pins the same value over tools/cfb_release_cards.py.
SHARED_SHAPE_SHA256 = "5d35929358a249c6699b494a85330592c892e04785d5559da62bec4c768a448b"


def test_the_vendored_shape_code_matches_sportsdataverse_py():
    """An edit to the shape code goes red here until this pin moves: make the same edit in the other repo."""
    m = card_shape
    funcs = (m._kind, m._dims, m._child, m.card_shape, m._describe, m._parent, m.shape_changes, m._capped,
             m.format_shape_changes)
    text = "\n".join([m._KEY.pattern, str(m._SHAPE_LINES), *sorted(m.DOC_ONLY_PATHS), *map(inspect.getsource, funcs)])
    assert hashlib.sha256(text.encode()).hexdigest() == SHARED_SHAPE_SHA256, (
        "card_shape.py and sportsdataverse-py tools/cfb_release_cards.py must hold the same shape code"
    )
