"""Tests for the cfb_player_war builder, card, pbp-release record and upload quota guard.

One test runs sdv-py's real ``cfb_player_war`` on the 2004 weeks 1-2 slice copied from
sdv-py ``tests/cfb/fixtures/cfb_player_war`` (a ``qb`` season); the rest stub the compute
seam and assert orchestration, as ``test_builders.py`` does for the other tags.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from cfb_model_build.cfb_model_publish import builders

import cfb_model_build.cfb_model_publish.cli as cli
from cfb_model_build.cfb_model_publish.builders import (
    MIN_SEASON,
    PLAYER_WAR_SEED,
    build_player_war,
    pbp_release_assets,
    write_player_war_card,
)

FIXTURES = Path(__file__).parent / "fixtures" / "cfb_player_war"


def _fake_war(season: int, *, n_boot: int) -> pl.DataFrame:
    """A `cfb_player_war`-shaped slice: two players; module level so a worker process can pickle it."""
    return pl.DataFrame(
        {
            "season": [season, season],
            "player_id": [1, 2],
            "model_set": ["pass", "pass"],
            "war": [1.5, -0.2],
            "war_lower": [1.0, 0.0],  # the second point sits 0.2 below its interval
            "war_upper": [2.0, 0.5],
            "n_boot": [n_boot, n_boot],
        }
    )


def _fixture_war(season: int, *, n_boot: int) -> pl.DataFrame:
    from sportsdataverse.cfb import cfb_player_war

    read = lambda k: pl.read_parquet(FIXTURES / f"{k}_{season}_w01_02.parquet")  # noqa: E731
    return cfb_player_war(
        read("pbp"),
        read("rosters"),
        read("schedule"),
        n_boot=n_boot,
        seed=PLAYER_WAR_SEED,
    )


def _release(seasons, ts="2026-12-13T22:06:50Z") -> dict:
    return {
        "tag": "espn_cfb_pbp",
        "latest_season": max(seasons),
        "timestamp_json_updated_at": ts,
        "assets": {
            str(s): {"name": f"play_by_play_{s}.parquet", "updated_at": ts, "size": 1}
            for s in seasons
        },
    }


def test_build_player_war_writes_each_season_and_the_combined_file(tmp_path):
    results = build_player_war(
        [2023, 2024], tmp_path, n_boot=3, workers=1, compute=_fake_war
    )

    assert [(r["season"], r["rows"], r["model_set"]) for r in results] == [
        (2023, 2, "pass"),
        (2024, 2, "pass"),
    ]
    for s in (2023, 2024):
        assert pl.read_parquet(tmp_path / f"cfb_player_war_{s}.parquet")[
            "season"
        ].unique().to_list() == [s]
        assert (tmp_path / f"cfb_player_war_{s}.csv").exists() and (
            tmp_path / f"cfb_player_war_{s}.rds"
        ).exists()
    combined = pl.read_parquet(tmp_path / "cfb_player_war.parquet")
    assert combined["season"].to_list() == [2023, 2023, 2024, 2024]
    assert combined["n_boot"].unique().to_list() == [3]  # n_boot reaches the compute


def test_build_player_war_worker_pool_keeps_season_order(tmp_path):
    results = build_player_war(
        [2022, 2024, 2023], tmp_path, n_boot=0, workers=2, compute=_fake_war
    )

    # the pool submits latest-first, but results and the combined file keep the input order
    assert [r["season"] for r in results] == [2022, 2024, 2023]
    assert pl.read_parquet(tmp_path / "cfb_player_war.parquet")["season"].unique(
        maintain_order=True
    ).to_list() == [
        2022,
        2024,
        2023,
    ]


def test_build_player_war_refuses_an_empty_season_and_the_pbp_floor(tmp_path):
    empty = lambda s, *, n_boot: _fake_war(s, n_boot=n_boot).clear()  # noqa: E731
    with pytest.raises(ValueError, match="0 rows"):
        build_player_war([2024], tmp_path, n_boot=0, workers=1, compute=empty)
    assert not (tmp_path / "cfb_player_war.parquet").exists()
    with pytest.raises(ValueError, match=str(MIN_SEASON)):
        build_player_war(
            [MIN_SEASON - 1], tmp_path, n_boot=0, workers=1, compute=_fake_war
        )


def test_build_player_war_runs_the_real_model_on_the_2004_fixture(tmp_path):
    with pytest.warns(
        UserWarning
    ):  # auto fits 2004 with model_set="qb" and says so; n_boot=2 warns too
        results = build_player_war(
            [2004], tmp_path, n_boot=2, workers=1, compute=_fixture_war
        )

    df = pl.read_parquet(tmp_path / "cfb_player_war_2004.parquet")
    assert results[0]["model_set"] == "qb" and results[0]["rows"] == df.height > 0
    assert df["n_boot"].unique().to_list() == [2]
    assert (
        df["war_lower"].null_count() < df.height
    )  # the resample intervals were filled
    assert df.equals(pl.read_parquet(tmp_path / "cfb_player_war.parquet"))


def test_card_carries_release_seed_draws_and_retrain_note(tmp_path):
    results = build_player_war(
        [2024], tmp_path, n_boot=50, workers=1, compute=_fake_war
    )
    card = json.loads(
        write_player_war_card(
            results, tmp_path, n_boot=50, pbp_release=_release([2024])
        ).read_text()
    )

    assert card["tag"] == "cfb_player_war"
    assert card["rows_by_season"] == {"2024": 2} and card["model_set_by_season"] == {
        "2024": "pass"
    }
    assert (card["n_boot"], card["seed"]) == (50, 2018)
    assert card["pbp_release"]["assets"]["2024"]["name"] == "play_by_play_2024.parquet"
    assert card["measured_2026_full_season"]["split_ships"] == {
        "qb_war": 49.2,
        "skill_war": 256.4,
    }
    assert any("rev-23" in n and "#1655" in n and "#1659" in n for n in card["notes"])
    assert card["point_outside_interval"] == {
        "rows": 1,
        "share": 0.5,
        "median_gap_war": 0.2,
        "max_gap_war": 0.2,
    }


def test_pbp_release_assets_records_each_season_asset_and_the_stamp():
    payload = {
        "assets": [
            {
                "name": "play_by_play_2024.parquet",
                "updated_at": "2026-12-13T10:15:28Z",
                "size": 58181542,
            },
            {
                "name": "play_by_play_2023.parquet",
                "updated_at": "2026-12-12T01:00:00Z",
                "size": 5,
            },
            {
                "name": "timestamp.json",
                "updated_at": "2026-12-13T22:06:50Z",
                "size": 44,
            },
        ]
    }
    calls = []
    got = pbp_release_assets(
        [2024], run=lambda args: calls.append(args) or json.dumps(payload)
    )

    assert calls == [
        ["api", "repos/sportsdataverse/sportsdataverse-data/releases/tags/espn_cfb_pbp"]
    ]
    assert got["timestamp_json_updated_at"] == "2026-12-13T22:06:50Z"
    assert got["latest_season"] == 2024  # the newest play_by_play parquet on the tag
    assert got["assets"] == {
        "2024": {
            "name": "play_by_play_2024.parquet",
            "updated_at": "2026-12-13T10:15:28Z",
            "size": 58181542,
        }
    }


@pytest.mark.parametrize(("left", "ok"), [(999, False), (1000, True)])
def test_core_quota_guard_stops_under_1000(left, ok):
    limits = {"resources": {"core": {"remaining": left}}}
    if ok:
        assert cli._require_core_quota(limits=limits) == left
    else:
        with pytest.raises(RuntimeError, match="999 < 1000"):
            cli._require_core_quota(limits=limits)


def _patch_cli(monkeypatch, releases):
    seq = iter(releases)
    monkeypatch.setattr(cli, "pbp_release_assets", lambda seasons: next(seq))
    monkeypatch.setattr(
        cli,
        "build_player_war",
        lambda seasons, out, **kw: build_player_war(
            seasons, out, compute=_fake_war, **kw
        ),
    )


def test_cli_player_war_build_only_writes_files_and_card(tmp_path, monkeypatch):
    _patch_cli(monkeypatch, [_release([2024])] * 2)
    monkeypatch.setattr(
        cli,
        "upload_artifacts",
        lambda *a, **k: pytest.fail("--build-only must not upload"),
    )

    rc = cli.main(
        [
            "player-war",
            "--seasons",
            "2024",
            "--out",
            str(tmp_path),
            "--workers",
            "1",
            "--build-only",
        ]
    )

    assert rc == 0
    card = json.loads((tmp_path / "cfb_player_war_card.json").read_text())
    assert card["n_boot"] == 50  # the approved default
    assert (tmp_path / "cfb_player_war.parquet").exists()


def test_cli_player_war_stops_when_the_pbp_release_moves(tmp_path, monkeypatch):
    _patch_cli(
        monkeypatch, [_release([2024]), _release([2024], ts="2026-12-14T00:00:00Z")]
    )

    rc = cli.main(
        [
            "player-war",
            "--seasons",
            "2024",
            "--out",
            str(tmp_path),
            "--workers",
            "1",
            "--build-only",
        ]
    )

    assert rc == 1
    assert not (tmp_path / "cfb_player_war_card.json").exists()


def test_cli_player_war_checks_quota_before_uploading(tmp_path, monkeypatch):
    import sportsdataverse.release as rel

    _patch_cli(monkeypatch, [_release([2004, 2005])] * 2)
    monkeypatch.setattr(
        rel,
        "gh_cli_rate_limits",
        lambda verbose=False: {"resources": {"core": {"remaining": 10}}},
    )
    monkeypatch.setattr(
        cli,
        "upload_artifacts",
        lambda *a, **k: pytest.fail("uploaded under the quota floor"),
    )

    with pytest.raises(RuntimeError, match="10 < 1000"):
        cli.main(
            [
                "player-war",
                "--seasons",
                "2004:2005",
                "--out",
                str(tmp_path),
                "--workers",
                "1",
            ]
        )


def test_cli_player_war_uploads_files_card_and_combined(tmp_path, monkeypatch):
    _patch_cli(monkeypatch, [_release([2004, 2005])] * 2)
    (tmp_path / "cfb_player_war_2030.parquet").write_bytes(
        b"stale"
    )  # an older run's leftover
    calls = []
    res = {}

    def fake_upload(out, tag, repo, *, files, dry_run):
        assert all(f.exists() for f in files)
        res.update(files=[f.name for f in files])
        calls.append((tag, dry_run))
        return {"uploaded": 0, "files": res["files"], "tag": tag}

    monkeypatch.setattr(cli, "upload_artifacts", fake_upload)
    rc = cli.main(
        [
            "player-war",
            "--seasons",
            "2004:2005",
            "--out",
            str(tmp_path),
            "--workers",
            "1",
            "--dry-run",
        ]
    )

    assert rc == 0 and calls == [("cfb_player_war", True)]
    # named from the build (the stale 2030 file never ships); the combined file and card go last
    assert res["files"] == [
        "cfb_player_war_2004.parquet",
        "cfb_player_war_2004.csv",
        "cfb_player_war_2004.rds",
        "cfb_player_war_2005.parquet",
        "cfb_player_war_2005.csv",
        "cfb_player_war_2005.rds",
        "cfb_player_war.parquet",
        "cfb_player_war.csv",
        "cfb_player_war.rds",
        "cfb_player_war_card.json",
    ]


@pytest.mark.parametrize("seasons", ["2024", "2005:2026", "2004:2025", "2004"])
def test_cli_player_war_refuses_to_publish_a_partial_range(
    seasons, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        cli, "pbp_release_assets", lambda s: _release(range(2004, 2027))
    )
    monkeypatch.setattr(
        cli, "build_player_war", lambda *a, **k: pytest.fail("built a partial range")
    )
    monkeypatch.setattr(
        cli, "upload_artifacts", lambda *a, **k: pytest.fail("uploaded a partial range")
    )

    rc = cli.main(
        ["player-war", "--seasons", seasons, "--out", str(tmp_path), "--dry-run"]
    )

    assert rc == 1
    assert not list(tmp_path.iterdir())


def test_cli_player_war_stops_when_a_pbp_asset_vanishes_mid_build(
    tmp_path, monkeypatch
):
    calls = iter(
        [_release([2004]), ValueError("espn_cfb_pbp has no play_by_play parquet")]
    )

    def assets(seasons):
        got = next(calls)
        if isinstance(got, Exception):
            raise got
        return got

    monkeypatch.setattr(cli, "pbp_release_assets", assets)
    monkeypatch.setattr(
        cli,
        "build_player_war",
        lambda seasons, out, **kw: build_player_war(
            seasons, out, compute=_fake_war, **kw
        ),
    )

    rc = cli.main(
        [
            "player-war",
            "--seasons",
            "2004",
            "--out",
            str(tmp_path),
            "--workers",
            "1",
            "--build-only",
        ]
    )

    assert rc == 1
    assert not (tmp_path / "cfb_player_war_card.json").exists()


def test_seasons_rejects_a_backward_range():
    with pytest.raises(ValueError, match="runs backward"):
        cli._seasons("2026:2004")


def test_pbp_release_assets_raises_on_a_missing_season():
    payload = {
        "assets": [{"name": "play_by_play_2024.parquet", "updated_at": "t", "size": 1}]
    }

    with pytest.raises(ValueError, match=r"seasons \[2023\]"):
        pbp_release_assets([2023, 2024], run=lambda args: json.dumps(payload))


def test_card_without_draws_has_no_interval_notes_or_stat(tmp_path):
    results = build_player_war([2024], tmp_path, n_boot=0, workers=1, compute=_fake_war)
    card = json.loads(
        write_player_war_card(
            results, tmp_path, n_boot=0, pbp_release=_release([2024])
        ).read_text()
    )

    assert "point_outside_interval" not in card
    assert not any("percentile" in n for n in card["notes"])


def _threads_war(season: int, *, n_boot: int) -> pl.DataFrame:
    """Reports the thread caps the worker received (polars itself also caps at the machine's cores)."""
    import os

    return _fake_war(season, n_boot=n_boot).with_columns(
        pl.lit(os.environ.get("POLARS_MAX_THREADS")).alias("polars_threads"),
        pl.lit(os.environ.get("OMP_NUM_THREADS")).alias("omp"),
    )


def test_worker_pool_caps_threads_per_worker_and_restores_the_parent(
    tmp_path, monkeypatch
):
    import os

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(builders.os, "cpu_count", lambda: 8)
    want = 4  # 8 CPUs over the 2 processes that actually start; dividing by the 4 asked would give 2
    results = build_player_war(
        [2023, 2024], tmp_path, n_boot=0, workers=4, compute=_threads_war
    )  # 4 asked, 2 seasons: 2 processes, so each gets half the CPUs

    df = pl.read_parquet(tmp_path / "cfb_player_war.parquet")
    assert df["polars_threads"].unique().to_list() == [str(want)]
    assert df["omp"].unique().to_list() == [str(want)]
    assert [r["threads_per_worker"] for r in results] == [want, want]
    assert "OMP_NUM_THREADS" not in os.environ  # the parent's environment is put back


def test_card_records_the_installed_sdv_py_commit(tmp_path):
    from importlib.metadata import version

    results = build_player_war([2024], tmp_path, n_boot=0, workers=1, compute=_fake_war)
    card = json.loads(
        write_player_war_card(
            results, tmp_path, n_boot=0, pbp_release=_release([2024])
        ).read_text()
    )

    assert card["sdv_py"]["version"] == version("sportsdataverse")
    assert len(card["sdv_py"]["commit"]) == 40  # the lock pins a git commit
    assert card["threads_per_worker"] is None  # inline run: uncapped


def test_sdv_py_provenance_falls_back_to_unknown_with_a_reason(monkeypatch):
    import importlib.metadata

    from cfb_model_build.cfb_model_publish.builders import sdv_py_provenance

    class _Dist:
        version = "0.2.0"

        def read_text(self, name):
            return json.dumps({"url": "file:///x", "dir_info": {}})

    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: _Dist())
    got = sdv_py_provenance()
    assert got["commit"] == "unknown" and "vcs_info.commit_id" in got["commit_reason"]

    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: type(
            "D", (), {"version": "0.2.0", "read_text": lambda s, n: None}
        )(),
    )
    assert "no direct_url.json" in sdv_py_provenance()["commit_reason"]
