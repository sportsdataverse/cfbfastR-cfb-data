"""The empty quarterback cells of released line files are filled and nothing else moves (NM-1058).

The rows are the released files' own: every 2015 game of Connecticut, Florida International and
UT San Antonio, every 2019 game of San José State.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cfb_data_build import matchup_quarterbacks as Q
from cfb_data_build.matchup_reference import load_qb_starters

FIX = Path(__file__).parent / "fixtures" / "matchup"
STARTERS = {
    2015: {
        "Connecticut": "Bryant Shirreffs",
        "Florida International": "Alex McGough",
        "UT San Antonio": "Dalton Sturm",
    },
    2019: {"San José State": "Josh Love"},
}


@pytest.fixture(params=sorted(STARTERS))
def season(request) -> int:
    return request.param


@pytest.fixture
def old(season) -> pl.DataFrame:
    return pl.read_parquet(FIX / f"released_line_{season}_quarterbacks.parquet")


@pytest.fixture
def qbs(old, season) -> pl.DataFrame:
    return Q.quarterbacks(old, load_qb_starters().filter(pl.col("season") == season))


def _starters(frame: pl.DataFrame) -> dict[str, set]:
    found: dict[str, set] = {}
    for side in Q.SIDES:
        for team, name in frame.select(f"{side}_team", f"{side}_qb_name").iter_rows():
            found.setdefault(team, set()).add(name)
    return found


def test_the_missing_quarterbacks_are_filled(old, qbs, season):
    new = Q.fill(old, qbs)
    before, after = _starters(old), _starters(new)
    for team, name in STARTERS[season].items():
        assert before[team] == {None}
        assert after[team] == {name}
    assert set(Q.filled(old, new)) == set(STARTERS[season])
    assert Q.problems(old, new) == []
    assert Q.drift(old, qbs) == {}


def test_a_released_value_is_kept_and_named(old, qbs):
    moved = qbs.with_columns(pl.col("qb_games") + 1)
    new = Q.fill(old, moved)
    kept = old["home_qb_games"].is_not_null()
    assert new["home_qb_games"].filter(kept).equals(old["home_qb_games"].filter(kept))
    assert Q.drift(old, moved)["home_qb_games"] == kept.sum()


def test_problems_stop_the_upload(old, qbs):
    new = Q.fill(old, qbs)
    other = "a column that is not a quarterback one changed"
    assert Q.problems(old, new.with_columns(pl.col("spread") + 0.5)) == [other]
    assert other in Q.problems(old, new.reverse())
    assert Q.problems(old, new.head(3)) == [
        "the columns, types or number of games changed"
    ]
    assert "a released home_qb_games changed" in Q.problems(
        old, new.with_columns(pl.col("home_qb_games") + 1)
    )
    empty = old["home_qb_name"].is_null()
    part = new.with_columns(
        home_qb_name=pl.when(empty).then(None).otherwise("home_qb_name")
    )
    assert Q.problems(old, part) == ["a home quarterback is there in part"]


def test_only_a_filled_season_is_written_and_uploaded(
    old, season, tmp_path, monkeypatch, capsys
):
    before, after = tmp_path / "before", tmp_path / "after"
    path = Q.released_path(before, season)
    path.parent.mkdir(parents=True)
    old.write_parquet(path)
    args = ["-s", str(season), "-e", str(season), "--base", str(after)]
    args += ["--released", str(before)]
    calls = []
    monkeypatch.setattr(
        Q, "require_same_release", lambda *a, **k: calls.append("check")
    )
    monkeypatch.setattr(Q, "publish_dataset", lambda *a, **k: calls.append("up"))
    assert Q.main(["build", *args]) == 0
    built = Q.released_path(after, season)
    assert Q.problems(old, pl.read_parquet(built)) == []
    assert Q.main(["publish", *args]) == 0
    assert calls == ["check", "up"]
    # a second run on the filled file has nothing to do
    built.replace(path)
    assert Q.main(["build", *args]) == 0
    assert not built.exists()
    assert Q.main(["publish", *args]) == 1
    assert "no season was filled" in capsys.readouterr().out
    assert calls == ["check", "up"]


def test_other_seasons_are_refused(tmp_path):
    for years in (("2003", "2004"), ("2025", "2026"), ("2016", "2015")):
        with pytest.raises(SystemExit):
            Q.main(
                ["build", "-s", years[0], "-e", years[1], "--base", str(tmp_path)]
                + ["--released", str(tmp_path)]
            )
