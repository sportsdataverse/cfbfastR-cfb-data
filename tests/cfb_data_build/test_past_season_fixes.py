"""The guard in front of the past-season rebuild of three datasets, on real rows.

The tables are the ones the fixes' own tests use: ``fixtures/defensive_box_fill`` (the 2024
Toledo game), ``fixtures/paper_index`` (three games whose last play holds an old score) and
the built rosters under ``cfb/``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cfb_data_build import paper_index
from cfb_data_build import past_season_fixes as F
from cfb_data_build.paper_index import FINAL_SCORES, paper_index_games_table

ROOT = Path(__file__).parents[2]
FIX = ROOT / "tests" / "fixtures"
WORKFLOW = ROOT / ".github" / "workflows" / "republish_past_seasons.yml"
FLIPPED = 401643846


@pytest.fixture(scope="module")
def few_games_as_a_season():
    """A handful of games is no season: keep the season accuracy gate off them."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paper_index, "BRIER_CEILING", 1.0)
        yield


@pytest.fixture(scope="module")
def trees(few_games_as_a_season, tmp_path_factory) -> tuple[Path, Path, dict[str, list[str]]]:
    """2024 as released, laid out as the build's tree, and what the fixes make of it."""
    released, base = (tmp_path_factory.mktemp(d) for d in ("released", "after"))

    def put(df: pl.DataFrame, dataset: str, stem: str, season: int = 2024) -> None:
        path = F._path(released, dataset, stem, season)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(path)

    for d in ("adv_defensive_players", "player_box", "adv_team"):
        put(pl.read_parquet(FIX / "defensive_box_fill" / f"{d}_2024.parquet"), d, d)
    for s in (2024, 2025):
        rosters = pl.read_parquet(F._path(ROOT / "cfb", "cfb_rosters", "cfb_rosters", s))
        rosters = rosters.drop("details_season", strict=False)
        put(rosters, "cfb_rosters", "cfb_rosters", s)
    pbp = pl.concat(
        pl.read_parquet(FIX / "paper_index" / f"{f}.parquet").filter(
            pl.col("season") == 2024
        )
        for f in ("play_by_play_slice", "final_score_slice")
    )
    put(pbp, "pbp", "play_by_play")
    # the released table: the winner read from the last play's running score
    old = paper_index_games_table(pbp.drop(*FINAL_SCORES.values()))
    put(old, "paper_index_games", "cfb_paper_index_games")
    return released, base, F.build_season(2024, released, base)


def _tables(trees, dataset: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    stem = F.SPECS[dataset].stem
    return tuple(pl.read_parquet(F._path(t, dataset, stem, 2024)) for t in trees[:2])


def test_the_real_rebuild_has_nothing_unexplained(trees):
    assert trees[2] == {d: [] for d in F.SPECS}
    for dataset in F.SPECS:
        old, new = _tables(trees, dataset)
        assert not old.equals(new), f"{dataset}: the fix reached the file"


def test_every_file_the_upload_needs_is_written(trees):
    for dataset, spec in F.SPECS.items():
        csv = "csv.gz" if dataset == "cfb_rosters" else "csv"
        for sub, ext in (("parquet", "parquet"), ("rds", "rds"), ("csv", csv)):
            path = trees[1] / dataset / sub / f"{spec.stem}_2024.{ext}"
            assert path.is_file(), path


def test_defensive_counts_may_only_rise(trees):
    old, new = _tables(trees, "adv_defensive_players")
    fewer = new.with_columns(interceptions=pl.lit(0, dtype=new.schema["interceptions"]))
    assert F.defensive_problems(old, fewer) == ["interceptions: 2 team-games lost some"]
    other = new.with_columns(pl.col("fumble_recoveries").fill_null(0) + 1)
    assert len(F.defensive_problems(old, other)) == 1
    assert F.defensive_problems(old, pl.concat([new, new.head(1)]))[0] == (
        "a player has two rows in one game"
    )


def test_rosters_gain_one_column_and_nothing_else(trees):
    old, new = _tables(trees, "cfb_rosters")
    moved = new.with_columns(weight=pl.lit("200"))
    assert F.rosters_problems(old, moved) == ["a column other than details_season moved"]
    early = new.with_columns(details_season=pl.lit(2023, dtype=pl.Int64))
    assert len(F.rosters_problems(old, early)) == 1


def test_only_games_with_an_old_last_score_may_change(trees):
    old, new = _tables(trees, "paper_index_games")
    pbp = pl.read_parquet(F._path(trees[0], "pbp", "play_by_play", 2024))
    here = pl.col("game_id") == FLIPPED
    flipped = new.with_columns(won=pl.col("won") ^ here)
    assert F.paper_index_problems(old, flipped, pbp) == [
        "2 rows credit a team that did not win"
    ]
    assert F.paper_index_problems(old, new.filter(~here), pbp)[0].startswith("1 games lost")
    moved = new.with_columns(
        paper_share=pl.when(~here).then(pl.col("paper_share") + 0.01).otherwise("paper_share")
    )
    assert F.paper_index_problems(old, moved, pbp) == [
        "a game whose last play holds the final score moved"
    ]


def test_a_problem_fails_the_build(trees, tmp_path, monkeypatch):
    args = ["build", "--released", str(trees[0]), "--base", str(tmp_path)]
    args += ["-s", "2024", "-e", "2024"]
    assert F.main(args) == 0
    monkeypatch.setattr(F, "rosters_problems", lambda old, new: ["moved"])
    assert F.main(args) == 1


def test_the_workflow_downloads_every_table_the_build_reads():
    text = WORKFLOW.read_text(encoding="utf-8")
    tags = {s.tag for s in F.SPECS.values()}
    tags |= {"espn_cfb_player_box", "espn_cfb_adv_team", "espn_cfb_pbp"}
    assert [t for t in sorted(tags) if t not in text] == []
