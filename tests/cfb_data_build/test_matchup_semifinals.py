"""The CFP semifinals go back into a released line file and nothing else in it moves (NM-0879).

The rows are the released 2025 season's own: seven regular games, both semifinals and the title game.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cfb_data_build import matchup_build, publish
from cfb_data_build import matchup_semifinals as S

FIX = Path(__file__).parent / "fixtures" / "matchup"
WORKFLOWS = Path(__file__).parents[2] / ".github" / "workflows"


@pytest.fixture
def full() -> pl.DataFrame:
    return pl.read_parquet(FIX / "released_line_2025_semifinals.parquet")


@pytest.fixture
def semis(full) -> list[int]:
    playoff = full.filter(S.PLAYOFF).sort("start_date")
    assert playoff.height == 3
    return playoff["game_id"].to_list()[:2]


@pytest.fixture
def old(full, semis) -> pl.DataFrame:
    return full.filter(~pl.col("game_id").is_in(semis))


def test_only_the_semifinals_are_added(old, full):
    # a rebuild moves other columns too: none of that reaches the file
    drifted = full.with_columns(pl.col("home_pregame_elo") + 1)
    new = S.add_semifinals(old, drifted)
    assert new["game_id"].to_list() == full["game_id"].to_list()
    assert S.problems(old, new) == []
    assert S.drift(old, drifted) == {"home_pregame_elo": old["home_pregame_elo"].count()}
    assert S.drift(old, full) == {}


def test_a_bowl_is_never_added(old, full):
    as_bowls = full.with_columns(game_type=pl.lit("bowl"))
    assert S.add_semifinals(old, as_bowls).equals(old)


def test_problems_stop_the_upload(old, full, semis):
    changed = "a released row, its place or the schema changed"
    assert S.problems(old, full.with_columns(pl.col("spread") + 0.5)) == [changed]
    assert changed in S.problems(old, full.reverse())
    assert S.problems(old, old) == ["1 playoff games, expected 3"]
    assert "a game is listed twice" in S.problems(
        old, pl.concat([full, full.filter(pl.col("game_id") == semis[0])])
    )
    # the losers in the title game would mean wrong rows
    is_semi = pl.col("game_id").is_in(semis)
    swapped = full.with_columns(
        home_points=pl.when(is_semi).then("away_points").otherwise("home_points"),
        away_points=pl.when(is_semi).then("home_points").otherwise("away_points"),
    )
    assert S.problems(old, swapped) == [
        "the semifinal winners did not play the title game"
    ]


def _release(tree: Path, frame: pl.DataFrame, season: int) -> Path:
    path = S.released_path(tree, season)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return path


def test_the_season_is_written_and_checked(old, full, tmp_path, monkeypatch, capsys):
    _release(tmp_path / "before", old, 2023)
    monkeypatch.setattr(matchup_build, "build_matchup_line_season", lambda season: full)
    args = ["-s", "2023", "-e", "2023", "--base", str(tmp_path / "after")]
    args += ["--released", str(tmp_path / "before")]
    assert S.main(["build", *args]) == 0
    assert "::error" not in capsys.readouterr().out
    got = pl.read_parquet(S.released_path(tmp_path / "after", 2023))
    assert got["game_id"].to_list() == full["game_id"].to_list()
    # a rebuild without them stops the upload
    monkeypatch.setattr(matchup_build, "build_matchup_line_season", lambda season: old)
    assert S.main(["build", *args]) == 1
    assert "::error::2023 1 playoff games" in capsys.readouterr().out


def test_other_seasons_are_refused(tmp_path):
    for years in (("2014", "2014"), ("2023", "2024"), ("2023", "2022")):
        with pytest.raises(SystemExit):
            S.main(
                ["build", "-s", years[0], "-e", years[1], "--base", str(tmp_path)]
                + ["--released", str(tmp_path)]
            )


def test_a_release_that_moved_on_stops_the_upload(old, full, tmp_path):
    """Two republishes of one file: the second must not put the first one's input back."""
    was = _release(tmp_path / "before", old, 2023)
    new = _release(tmp_path / "after", full, 2023)
    live = {}

    def check() -> None:
        publish.require_same_release(
            S.SPEC,
            2023,
            was,
            base=tmp_path / "after",
            digests=lambda tag, repo: dict(live),
        )

    with pytest.raises(RuntimeError, match="build again"):
        check()
    live[was.name] = publish._sha256(was)
    check()
    live[was.name] = publish._sha256(new)  # this run's own upload, started again
    check()
    live[was.name] = "sha256:0"
    with pytest.raises(RuntimeError, match="build again"):
        check()


@pytest.mark.parametrize("module", ["matchup_semifinals", "matchup_epa"])
def test_both_republishes_check_before_uploading(module, tmp_path, monkeypatch):
    import importlib

    mod = importlib.import_module(f"cfb_data_build.{module}")
    calls = []
    monkeypatch.setattr(
        mod, "require_same_release", lambda spec, *a, **k: calls.append(spec.dataset)
    )
    monkeypatch.setattr(
        mod, "publish_dataset", lambda spec, *a, **k: calls.append("up")
    )
    args = ["publish", "-s", "2023", "-e", "2023", "--base", str(tmp_path)]
    assert mod.main([*args, "--released", str(tmp_path)]) == 0
    assert calls[-2:] == ["cfb_matchup_line", "up"] and calls.count("up") * 2 == len(
        calls
    )


def test_the_workflow_runs_every_fix_one_at_a_time():
    text = (WORKFLOWS / "republish_matchup_epa.yml").read_text(encoding="utf-8")
    options = "epa, semifinals, first_seasons, quarterbacks, recruit_ratings, portal_ratings"
    assert f"options: [{options}]" in text
    assert "group: republish-matchup-epa\n" in text
    build, publish_job = text.split("\n  publish:\n")
    assert '-m "cfb_data_build.matchup_$FIX" build' in build
    assert '-m "cfb_data_build.matchup_$FIX" publish' in publish_job
    assert "secrets.CFBD_API_KEY" in build and "CFBD_API_KEY" not in publish_job
