"""Hermetic tests for the cfb_ratings builder.

The sdv-py compute seam is stubbed, so these assert *orchestration* -- season
ordering, the empty-frame refusal, the card sidecar, and per-file upload -- not
the ratings math (that is gated in sdv-py's own oracle suite).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl
import pytest

from cfb_data_build.io import assert_int64_ids
from cfb_model_build.cfb_model_publish.artifacts import published_season_rows, upload_artifacts
from cfb_model_build.cfb_model_publish.builders import (
    MIN_SEASON,
    MIN_SEASON_RECRUITING,
    build_ratings,
    build_recruiting,
    shard_rb_eval,
    write_ratings_card,
    write_recruiting_card,
)
from cfb_model_build.cfb_model_publish.cli import _seasons, main


def _fake_ratings(season: int) -> pl.DataFrame:
    """A `cfb_ratings`-shaped frame: one row per team."""
    return pl.DataFrame(
        {
            "season": [season, season],
            "team_id": ["130", "194"],
            "adj_off_epa": [0.39, 0.26],
            "adj_net": [0.65, 0.49],
            "net_rank": [1, 2],
        }
    )


def test_build_ratings_writes_one_parquet_per_season_in_order(tmp_path):
    results = build_ratings([2022, 2023], tmp_path, compute=_fake_ratings)

    assert [r["season"] for r in results] == [2022, 2023]
    assert [r["rows"] for r in results] == [2, 2]
    for season in (2022, 2023):
        path = tmp_path / f"cfb_ratings_{season}.parquet"
        assert path.exists()
        # season round-trips -- guards against every file being the same season
        assert pl.read_parquet(path)["season"].unique().to_list() == [season]


def test_the_builders_publish_team_id_as_int64(tmp_path):
    """NM-0543: sdv-py types team_id as text, and all 23 published cfb_ratings seasons carried it while
    cfb_ratings_weekly (written by ``write_dataset``) is Int64, so a join on team_id raised."""
    build_ratings([2023], tmp_path, compute=_fake_ratings)
    build_recruiting([2023], tmp_path, compute=_fake_recruiting)

    for name in ("cfb_ratings_2023", "cfb_recruiting_proj_2023"):
        path = tmp_path / f"{name}.parquet"
        assert_int64_ids(path)
        assert pl.read_parquet(path)["team_id"].to_list() == [130, 194]
    # the csv and rds come from the same cast frame: an R character vector would hold the ids as text
    assert b"130" not in gzip.decompress((tmp_path / "cfb_ratings_2023.rds").read_bytes())


def test_a_team_id_that_is_no_integer_is_refused(tmp_path):
    bad = _fake_ratings(2023).with_columns(team_id=pl.Series(["130", "UNK"]))

    with pytest.raises(pl.exceptions.InvalidOperationError, match="team_id"):
        build_ratings([2023], tmp_path, compute=lambda s: bad)

    assert not (tmp_path / "cfb_ratings_2023.parquet").exists()


def test_the_history_pass_covers_both_tags():
    from cfb_data_build.migrate_ids import SPECS

    assert {"cfb_ratings", "cfb_recruiting_proj"} <= {s.tag for s in SPECS}


def test_build_ratings_refuses_an_empty_season(tmp_path):
    """sdv-py returns a typed EMPTY frame (it does not raise) when a season has
    no published pbp asset -- publishing that would ship a silently-empty tag.
    """
    empty = pl.DataFrame(schema={"season": pl.Int64, "team_id": pl.Utf8})

    with pytest.raises(ValueError, match="0 rows"):
        build_ratings([2023], tmp_path, compute=lambda s: empty)

    assert not (tmp_path / "cfb_ratings_2023.parquet").exists()


def test_build_ratings_rejects_seasons_below_the_pbp_floor(tmp_path):
    with pytest.raises(ValueError, match=str(MIN_SEASON)):
        build_ratings([MIN_SEASON - 1], tmp_path, compute=_fake_ratings)


def test_card_carries_seasons_and_parity_anchors(tmp_path):
    results = build_ratings([2023], tmp_path, compute=_fake_ratings)
    path = write_ratings_card(results, tmp_path)

    card = json.loads(path.read_text(encoding="utf-8"))
    assert card["tag"] == "cfb_ratings"
    assert card["seasons"] == [2023]
    assert card["rows_by_season"] == {"2023": 2}
    # the anchors are the point of the card -- they must be real numbers
    assert card["parity_anchors_2023"]["adj_net_vs_espn_fpi"] == pytest.approx(0.9259)


def test_upload_pattern_selects_parquet_and_card_not_models(tmp_path):
    """`pattern=` must bypass model discovery -- `discover_models` finds no
    parquet, so without it a dataset tag would upload nothing.
    """
    (tmp_path / "cfb_ratings_2023.parquet").write_bytes(b"x")
    (tmp_path / "cfb_ratings_card.json").write_text("{}")
    (tmp_path / "unrelated.txt").write_text("no")

    calls: list = []
    res = upload_artifacts(
        tmp_path,
        "cfb_ratings",
        "sportsdataverse/sportsdataverse-data",
        pattern="cfb_ratings_*.*",
        runner=lambda args: calls.append(args),
        exists_check=lambda tag, repo: True,
    )

    names = sorted(p.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for p in res["files"])
    assert names == ["cfb_ratings_2023.parquet", "cfb_ratings_card.json"]
    assert res["uploaded"] == 2
    assert all("--clobber" in c for c in calls)


def test_seasons_parses_range_and_single():
    assert _seasons("2023") == [2023]
    assert _seasons("2004:2007") == [2004, 2005, 2006, 2007]


def test_cli_build_only_writes_files_and_skips_upload(tmp_path, monkeypatch):
    import cfb_model_build.cfb_model_publish.cli as cli

    monkeypatch.setattr(
        cli,
        "build_ratings",
        lambda seasons, out, **kw: build_ratings(seasons, out, compute=_fake_ratings),
    )
    monkeypatch.setattr(
        cli,
        "upload_artifacts",
        lambda *a, **k: pytest.fail("--build-only must not upload"),
    )

    rc = main(["ratings", "--seasons", "2023", "--out", str(tmp_path), "--build-only"])

    assert rc == 0
    assert (tmp_path / "cfb_ratings_2023.parquet").exists()
    assert (tmp_path / "cfb_ratings_card.json").exists()


def _fake_recruiting(season: int) -> pl.DataFrame:
    """A `cfb_recruiting_projection`-shaped frame: one row per team."""
    return pl.DataFrame(
        {
            "season": [season, season],
            "team_id": ["130", "194"],
            "pred_wins": [9.4, 8.1],
            "pred_margin": [11.2, 6.5],
            "pred_net_epa": pl.Series([None, None], dtype=pl.Float64),
        }
    )


def test_build_recruiting_writes_one_parquet_per_season_in_order(tmp_path):
    results = build_recruiting([2022, 2023], tmp_path, compute=_fake_recruiting)

    assert [r["season"] for r in results] == [2022, 2023]
    assert [r["rows"] for r in results] == [2, 2]
    for season in (2022, 2023):
        path = tmp_path / f"cfb_recruiting_proj_{season}.parquet"
        assert path.exists()
        assert pl.read_parquet(path)["season"].unique().to_list() == [season]


def test_build_recruiting_refuses_an_empty_season(tmp_path):
    """sdv-py returns a typed EMPTY frame when a target has no trainable
    history -- publishing that would ship a silently-empty tag."""
    empty = pl.DataFrame(schema={"season": pl.Int64, "team_id": pl.Utf8})

    with pytest.raises(ValueError, match="0 rows"):
        build_recruiting([2023], tmp_path, compute=lambda s: empty)

    assert not (tmp_path / "cfb_recruiting_proj_2023.parquet").exists()


def test_build_recruiting_rejects_seasons_below_the_floor(tmp_path):
    with pytest.raises(ValueError, match=str(MIN_SEASON_RECRUITING)):
        build_recruiting(
            [MIN_SEASON_RECRUITING - 1], tmp_path, compute=_fake_recruiting
        )


def test_recruiting_card_carries_seasons_and_gate_anchors(tmp_path):
    results = build_recruiting([2023], tmp_path, compute=_fake_recruiting)
    path = write_recruiting_card(results, tmp_path)

    card = json.loads(path.read_text(encoding="utf-8"))
    assert card["tag"] == "cfb_recruiting_proj"
    assert card["seasons"] == [2023]
    assert card["rows_by_season"] == {"2023": 2}
    assert card["gate_anchors_t22"]["talent_spearman"] == pytest.approx(0.896)
    # the model leaves def_returning out; the card once listed it anyway
    assert card["features"] == ["talent_composite", "blue_chip_ratio", "off_returning", "prior_wins"]


@pytest.mark.parametrize(
    ("build", "write", "fake"),
    [(build_ratings, write_ratings_card, _fake_ratings), (build_recruiting, write_recruiting_card, _fake_recruiting)],
)
def test_a_one_season_card_keeps_the_seasons_already_published(tmp_path, build, write, fake):
    """The 2026 ratings card replaced one covering 2004-2025: a run's card listed only its own season."""
    path = write(build([2023], tmp_path, compute=fake), tmp_path, {2022: 130, 2023: 99, 2021: 128})

    card = json.loads(path.read_text(encoding="utf-8"))
    assert card["seasons"] == [2021, 2022, 2023]
    assert card["rows_by_season"] == {"2021": 128, "2022": 130, "2023": 2}  # this run's count wins


def _release(rows: dict[str, int], calls: list):
    """A `gh release download` stand-in that writes the picked season files, and records its calls."""

    def run(args):
        calls.append(args)
        out = Path(args[args.index("-D") + 1])
        for name in (args[i + 1] for i, a in enumerate(args) if a == "-p"):
            pl.DataFrame({"x": range(rows[name])}).write_parquet(out / name)

    return run


def test_published_season_rows_counts_the_season_files_and_skips_the_rebuilt_ones():
    rows = {"cfb_ratings_2025.parquet": 5, "cfb_ratings_2004.parquet": 3, "cfb_ratings_2026.parquet": 9}
    served = {*rows, "cfb_ratings_2004.csv", "cfb_ratings_card.json", "cfb_ratings_weekly_2004.parquet"}
    calls: list = []

    got = published_season_rows(
        "cfb_ratings",
        "o/r",
        "cfb_ratings",
        skip=[2026],
        run=_release(rows, calls),
        exists=lambda tag, repo: True,
        list_assets=lambda tag, repo: served,
    )

    assert got == {2004: 3, 2025: 5}
    assert len(calls) == 1 and "--clobber" in calls[0]  # the runner retries only repeatable calls


def test_published_season_rows_is_empty_only_when_nothing_is_published():
    def refuse(args):
        raise RuntimeError("HTTP 502")

    def ask(exists, served):
        return published_season_rows(
            "t", "o/r", "s", run=refuse, exists=lambda tag, repo: exists, list_assets=lambda tag, repo: served
        )

    assert ask(False, {"s_2024.parquet"}) == {}
    assert ask(True, {"s_card.json"}) == {}
    # a failed read is not an empty tag: it must stop the publish, not shrink the card
    with pytest.raises(RuntimeError, match="502"):
        ask(True, {"s_2024.parquet"})


def test_cli_recruiting_publish_writes_the_whole_tag_into_the_card(tmp_path, monkeypatch):
    import cfb_model_build.cfb_model_publish.cli as cli

    monkeypatch.setattr(
        cli, "build_recruiting", lambda seasons, out: build_recruiting(seasons, out, compute=_fake_recruiting)
    )
    asked: list = []
    monkeypatch.setattr(
        cli, "published_season_rows", lambda *a, **kw: asked.append((a, kw)) or {2022: 219, 2025: 232}
    )
    monkeypatch.setattr(cli, "upload_artifacts", lambda *a, **k: {"uploaded": 2, "files": [], "tag": a[1]})

    assert main(["recruiting", "--seasons", "2026", "--out", str(tmp_path)]) == 0

    card = json.loads((tmp_path / "cfb_recruiting_proj_card.json").read_text(encoding="utf-8"))
    assert card["seasons"] == [2022, 2025, 2026]
    assert asked == [
        (("cfb_recruiting_proj", "sportsdataverse/sportsdataverse-data", "cfb_recruiting_proj"), {"skip": [2026]})
    ]


def test_no_model_publish_workflow_installs_an_unlocked_sdv_py():
    """upload_artifacts' pin guard refuses such a venv, so the job can only fail once main passes the lock."""
    workflows = Path(__file__).resolve().parents[2] / ".github" / "workflows"
    text = {p.name: p.read_text(encoding="utf-8") for p in workflows.glob("*.yml")}
    publishers = {name for name, body in text.items() if "-m cfb_model_build.cfb_model_publish" in body}

    assert {"cfb_ratings_cron.yml", "cfb_recruiting_proj_cron.yml"} <= publishers
    assert [n for n in sorted(publishers) if "sportsdataverse-py.git@" in text[n]] == []


def test_cli_recruiting_build_only_writes_files_and_skips_upload(tmp_path, monkeypatch):
    import cfb_model_build.cfb_model_publish.cli as cli

    monkeypatch.setattr(
        cli,
        "build_recruiting",
        lambda seasons, out, **kw: build_recruiting(
            seasons, out, compute=_fake_recruiting
        ),
    )
    monkeypatch.setattr(
        cli,
        "upload_artifacts",
        lambda *a, **k: pytest.fail("--build-only must not upload"),
    )

    rc = main(
        ["recruiting", "--seasons", "2023", "--out", str(tmp_path), "--build-only"]
    )

    assert rc == 0
    assert (tmp_path / "cfb_recruiting_proj_2023.parquet").exists()
    assert (tmp_path / "cfb_recruiting_proj_card.json").exists()


def test_rb_eval_shards_per_season_and_publishes_without_restamping(tmp_path):
    """Each blob splits by season; the upload skips sidecars (the tag dates model_pbp)."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    pl.DataFrame({"season": [2024, 2025, 2025], "x": [1, 2, 3]}).write_parquet(src / "rush_plays.parquet")
    pl.DataFrame({"season": [2025], "x": [9]}).write_parquet(src / "xrepa_loso.parquet")

    res = shard_rb_eval(src, out)

    assert [(r["family"], r["season"], r["rows"]) for r in res] == [
        ("rush_plays", 2024, 1), ("rush_plays", 2025, 2), ("xrepa_loso", 2025, 1),
    ]
    assert pl.read_parquet(out / "rb_eval_rush_plays_2025.parquet")["season"].to_list() == [2025, 2025]

    calls = []
    up = upload_artifacts(
        out, "espn_cfb_model_pbp", "r/r", pattern="rb_eval_*.parquet",
        runner=calls.append, exists_check=lambda tag, repo: True, stamp=False,
    )
    assert up["uploaded"] == 3
    assert all(c[:2] == ["release", "upload"] and "--clobber" in c for c in calls)
    assert all(Path(c[3]).name.startswith("rb_eval_") for c in calls)


def test_rb_eval_refuses_a_null_season(tmp_path):
    pl.DataFrame({"season": [2025, None]}).write_parquet(tmp_path / "rusher_seasons.parquet")
    with pytest.raises(ValueError, match="null season"):
        shard_rb_eval(tmp_path, tmp_path / "out")


def _rush(season: int, shift: float = 0.0) -> pl.DataFrame:
    import numpy as np

    rng = np.random.default_rng(season)
    yds = rng.normal(4.5, 6.0, 2000)
    epa = 0.15 * (yds - 4.5) + 0.03 + shift + rng.normal(0.0, 0.5, 2000)
    return pl.DataFrame({
        "season": [season] * 2000, "season_type": ["regular"] * 2000, "week": [1] * 2000,
        "yds_rushed": yds, "epa": epa,
        "rusher_player_id": [1] * 2000, "rusher_player_name": ["A"] * 2000,
        "rusher_player_position": ["RB"] * 2000, "kneel_down": [False] * 2000, "is_rush_opp": yds >= 4, "fo_success": yds >= 5,
        "highlight_yards": np.maximum(yds - 4, 0.0),
    })


def _write_families(out: Path, plays: pl.DataFrame) -> None:
    """The rb_eval outputs of one build, all from ``plays``."""
    from cfb_model_build.rb_eval.aggregate import build_rusher_seasons
    from cfb_model_build.rb_eval.estimate import back_test, next_season

    frames = {"rush_plays": plays, "rusher_seasons": build_rusher_seasons(plays),
              "xrepa_loso": back_test(plays), "next_season": next_season(plays)}
    for fam, df in frames.items():
        df.write_parquet(out / f"{fam}.parquet")


def test_cli_rb_eval_refuses_a_bad_leftover_shard(tmp_path):
    """No fresh blob re-ships the shards already in --out; the level gate must see them."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(), out.mkdir()
    _write_families(src, pl.concat([_rush(2015), _rush(2016, shift=-0.22)]))
    shard_rb_eval(src, out)
    for blob in src.iterdir():
        blob.unlink()
    with pytest.raises(ValueError, match=r"\[2016\]"):
        main(["rb-eval", "--src", str(src), "--out", str(out), "--build-only"])


def test_cli_rb_eval_passes_healthy_shards(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _write_families(src, pl.concat([_rush(2015), _rush(2016)]))
    assert main(["rb-eval", "--src", str(src), "--out", str(out), "--build-only"]) == 0


def test_cli_rb_eval_passes_the_published_families(tmp_path):
    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "rb_eval"
    assert main(["rb-eval", "--src", str(fixtures), "--out", str(tmp_path), "--build-only"]) == 0


def test_cli_rb_eval_refuses_families_of_two_builds(tmp_path):
    """New plays with the last build's other families still in --out."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    plays = pl.concat([_rush(2015), _rush(2016)])
    _write_families(src, plays)
    shard_rb_eval(src, out)
    for fam in ("rusher_seasons", "xrepa_loso", "next_season"):
        (src / f"{fam}.parquet").unlink()
    plays.with_columns(epa=pl.col("epa") + 0.001).write_parquet(src / "rush_plays.parquet")
    with pytest.raises(ValueError, match=r"rusher_seasons was not built .* seasons \[2015, 2016\]"):
        main(["rb-eval", "--src", str(src), "--out", str(out), "--build-only"])


@pytest.mark.parametrize("family", ["xrepa_loso", "next_season"])
def test_cli_rb_eval_refuses_a_missing_family(tmp_path, family):
    src = tmp_path / "src"
    src.mkdir()
    _write_families(src, pl.concat([_rush(2015), _rush(2016)]))
    (src / f"{family}.parquet").unlink()
    with pytest.raises(ValueError, match=f"no {family} files"):
        main(["rb-eval", "--src", str(src), "--out", str(tmp_path / "out"), "--build-only"])


def test_cli_rb_eval_gates_the_blob_before_overwriting_shards(tmp_path):
    """A bad fresh blob must fail before shard_rb_eval rewrites the committed shards."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(), out.mkdir()
    good = out / "rb_eval_rush_plays_2016.parquet"
    _rush(2016).write_parquet(good)
    before = good.read_bytes()
    pl.concat([_rush(2015), _rush(2016, shift=-0.22)]).write_parquet(src / "rush_plays.parquet")
    with pytest.raises(ValueError, match=r"\[2016\]"):
        main(["rb-eval", "--src", str(src), "--out", str(out), "--build-only"])
    assert good.read_bytes() == before
    assert not (out / "rb_eval_rush_plays_2015.parquet").exists()
