"""Offline tests for the report-only QA stage (``cfb_data_build.qa``).

Real inputs only: the vendored ``final_401628455.json`` (a complete 2024 game)
for the per-game gate, and the real pbp frame cut from it for the drift gate.
No network -- the published comparison frame is passed in, never downloaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from cfb_data_build import publish, qa
from cfb_data_build.build import build_dataset_frame, build_season, qa_sidecar
from cfb_data_build.reshape import bind_games
from cfb_data_build.config import REGISTRY

FIX = Path(__file__).parent / "fixtures"
GID = 401628455


def _game() -> dict:
    return json.loads((FIX / f"final_{GID}.json").read_text(encoding="utf-8"))


def test_qa_row_shape_and_identity():
    df = build_dataset_frame(REGISTRY["qa"], _game())
    assert df.height == 1
    assert set(qa.QA_SCHEMA) <= set(df.columns)
    row = df.row(0, named=True)
    assert row["game_id"] == GID and row["season"] == 2024
    assert row["league"] == "cfb" and row["source"] == "espn"
    assert row["processing_version"] == _game().get("processing_version")
    assert row["n_rows"] > 100
    assert row["ok"] == (row["n_errors"] == 0)
    # flat strings, so parquet / csv / rds share one schema
    assert df.schema["failed_rule_ids"] == pl.Utf8
    assert df.schema["warned_rule_ids"] == pl.Utf8


def test_qa_row_agrees_with_validate_game():
    from sportsdataverse.validation import validate_game

    g = _game()
    report = validate_game(
        pl.from_dicts(g["plays"], infer_schema_length=None),
        "cfb",
        header=g.get("header"),
        summary=g,
        box=g.get("advBoxScore"),
    )
    row = build_dataset_frame(REGISTRY["qa"], g).row(0, named=True)
    assert row["ok"] is report.ok
    assert row["n_errors"] == len(report.errors)
    assert row["failed_rule_ids"] == ",".join(sorted(f.rule_id for f in report.errors))


def test_season_summary_and_sidecar(tmp_path, capsys):
    df = build_dataset_frame(REGISTRY["qa"], _game())
    path = qa_sidecar(df, 2024, base=tmp_path)
    s = json.loads(path.read_text())
    assert s["games"] == 1 and s["season"] == 2024 and s["league"] == "cfb"
    assert s["max_error_share"] == qa.MAX_ERROR_SHARE
    assert s["blocking"] is False, "V2 ships report-only"
    assert s["threshold_exceeded"] is (s["error_share"] > qa.MAX_ERROR_SHARE)
    assert s["drift"] == [] and s["drift_checked"] is False  # no season pbp under tmp_path
    for rule in filter(None, df.row(0, named=True)["failed_rule_ids"].split(",")):
        assert s["counts_by_rule"][rule] == 1
    # the build's one QA line reaches stdout (an unconfigured logger dropped it)
    line = capsys.readouterr().out
    assert "qa cfb 2024: 1 games" in line and "drift not checked" in line


def test_sidecar_survives_a_preseason_season_with_no_finished_games(tmp_path):
    """0 games binds to a frame with no columns at all -- not an empty schema.

    ``build_season`` hands ``qa_sidecar`` whatever ``bind_games`` returned, and
    for a season no game has finished yet that is ``pl.DataFrame()``. Reading
    ``processing_version`` off it used to raise ``ColumnNotFoundError`` and
    abort the build; the sidecar is report-only, so it writes the empty summary.
    """
    empty = bind_games([])
    assert empty.height == 0 and empty.columns == []
    s = json.loads(qa_sidecar(empty, 2027, base=tmp_path).read_text())
    assert s["games"] == 0 and s["games_error_free"] == 0
    assert s["error_free_share"] is None and s["error_share"] is None
    assert s["threshold_exceeded"] is None and s["blocking"] is False
    assert s["counts_by_rule"] == {} and s["drift"] == []
    assert s["processing_version"] == "unknown"

def test_drift_gate_reports_schema_null_constant_and_mean_shift():
    new = build_dataset_frame(REGISTRY["pbp"], _game())
    assert new.height > 100 and "EPA" in new.columns
    prev = (
        new.drop("period")
        .with_columns(
            pl.col("game_id").cast(pl.Utf8),
            (pl.col("EPA") * 0.5).alias("EPA"),
        )
        .with_columns(
            pl.Series("varies", [str(i % 7) for i in range(new.height)], dtype=pl.Utf8)
        )
    )
    new = new.with_columns(pl.lit("one", dtype=pl.Utf8).alias("varies"))
    found = qa.drift_findings(new, prev)
    by = {(f["check"], f["locator"].get("column")) for f in found}
    assert ("schema_contract", "period") in by
    assert ("schema_contract", "game_id") in by
    assert ("constant_column", "varies") in by
    assert ("rate_anomaly", "EPA") in by
    assert qa.drift_findings(new, None) == []


def test_published_frame_is_best_effort(tmp_path):
    assert qa.published_frame(str(tmp_path / "no-such-release.parquet")) is None


def _pbp_then_qa(tmp_path, monkeypatch, *, release: pl.DataFrame | None) -> dict:
    """Build + publish pbp, then qa, as the daily run does; returns the QA summary.

    The "release" is one local parquet: the pbp upload replaces it, as the real one does.
    """
    cache, base = tmp_path / "cache", tmp_path / "cfb"
    cache.mkdir(exist_ok=True)
    (cache / f"{GID}.json").write_bytes((FIX / f"final_{GID}.json").read_bytes())
    master = tmp_path / "master.parquet"
    teams = {
        f"{t['homeAway']}_{key}": [t["team"][field]]
        for t in _game()["header"]["competitions"][0]["competitors"]
        for key, field in (("id", "id"), ("display_name", "displayName"))
    }
    pl.DataFrame({"game_id": [GID], "season": [2024], "status_type_completed": [True], **teams}).write_parquet(master)
    released = tmp_path / "released.parquet"
    if release is not None:
        release.write_parquet(released)

    def upload(spec, season, *, base, **_):
        if spec.dataset == "pbp":
            built = Path(base) / "pbp" / "parquet" / f"{spec.stem}_{season}.parquet"
            released.write_bytes(built.read_bytes())

    monkeypatch.setattr(publish, "publish_dataset", upload)
    monkeypatch.setattr(qa, "published_url", lambda *_: str(released))
    for dataset in ("pbp", "qa"):
        build_season(
            REGISTRY[dataset], 2024, cache_dir=cache, schedule=master, fetch=False, publish=True, base=base
        )
    assert released.exists()
    return json.loads((base / "qa" / "parquet" / "espn_cfb_qa_2024_summary.json").read_text())


def test_drift_is_against_the_release_the_pbp_build_replaced(tmp_path, monkeypatch, capsys):
    """pbp uploads before qa runs: comparing at the qa step compares the new file with itself."""
    release = build_dataset_frame(REGISTRY["pbp"], _game()).with_columns(pl.col("EPA") * 0.5)
    s = _pbp_then_qa(tmp_path, monkeypatch, release=release.drop("period"))
    assert s["drift_checked"] is True
    by = {(f["check"], f["locator"].get("column")) for f in s["drift"]}
    assert {("schema_contract", "period"), ("rate_anomaly", "EPA")} <= by
    assert f"{len(s['drift'])} drift finding(s)" in capsys.readouterr().out


def test_first_publish_is_not_checked_then_an_unchanged_rebuild_is_clean(tmp_path, monkeypatch):
    first = _pbp_then_qa(tmp_path, monkeypatch, release=None)
    assert first["drift_checked"] is False and first["drift"] == []
    again = _pbp_then_qa(tmp_path, monkeypatch, release=None)  # the first build is the release now
    assert again["drift_checked"] is True and again["drift"] == []


def test_recorded_drift_belongs_to_one_parquet_and_never_raises(tmp_path, capsys):
    new = build_dataset_frame(REGISTRY["pbp"], _game())
    built, release = tmp_path / "play_by_play_2024.parquet", tmp_path / "release.parquet"
    new.write_parquet(built)
    new.drop("period").write_parquet(release)
    assert qa.record_drift(new, built, str(release)) == qa.drift_path(built)
    assert [f["locator"]["column"] for f in qa.read_drift(built)] == ["period"]
    # valid JSON of another shape is no verdict, but an empty list is one
    recorded = json.loads(qa.drift_path(built).read_text(encoding="utf-8"))
    for bad in (None, [], {**recorded, "drift": 1}, {**recorded, "drift": ["x"]}):
        qa.write_summary(bad, qa.drift_path(built))
        assert qa.read_drift(built) is None, bad
    qa.write_summary({**recorded, "drift": []}, qa.drift_path(built))
    assert qa.read_drift(built) == []
    # a rebuilt parquet does not inherit the findings of the one before it
    new.head(10).write_parquet(built)
    assert qa.read_drift(built) is None
    # an unreadable release drops the old verdict, says why, and does not fail the build
    assert qa.record_drift(new, built, str(tmp_path / "gone.parquet")) is None
    assert not qa.drift_path(built).exists()
    assert "previous release unreadable" in capsys.readouterr().out
    # neither does a parquet that is not there to stamp
    assert qa.record_drift(new, tmp_path / "missing.parquet", str(release)) is None
