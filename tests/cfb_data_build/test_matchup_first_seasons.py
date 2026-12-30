"""The first seasons of the line are added to the release and nothing on it is rewritten.

The rows are the released 2025 season's own, relabeled.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cfb_data_build import matchup_build
from cfb_data_build import matchup_first_seasons as F
from cfb_data_build.io import write_dataset
from cfb_data_build.publish import _dataset_files, _sha256

LIKE = Path(__file__).parent / "fixtures" / "matchup" / "released_line_2025_semifinals.parquet"


@pytest.fixture
def like() -> pl.DataFrame:
    return pl.read_parquet(LIKE)


@pytest.fixture
def new(like) -> pl.DataFrame:
    return like.filter(pl.col("game_type") == "regular").with_columns(
        season=pl.lit(2010, pl.Int64)
    )


def test_a_season_like_the_released_ones_passes(new, like):
    assert F.problems(new, like, 2010) == []


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda d: d.drop("spread"), "columns or types differ"),
        (lambda d: d.with_columns(pl.col("week").cast(pl.Float64)), "types differ"),
        (lambda d: pl.concat([d, d.head(1)]), "listed twice"),
        (lambda d: d.with_columns(season=pl.lit(2011, pl.Int64)), "another season"),
        (lambda d: d.with_columns(game_type=pl.lit("playoff")), "playoff games"),
        (lambda d: d.with_columns(home_points=pl.lit(None, pl.Int64)), "without a score"),
        (lambda d: d.with_columns(away_off_epa=pl.lit(None, pl.Float64)), "0.0% of away"),
        (lambda d: d.with_columns(pl.col("home_off_success_rate") * 100), "averages"),
    ],
)  # fmt: skip
def test_what_stops_an_upload(new, like, change, why):
    assert any(why in p for p in F.problems(change(new), like, 2010))


def test_2014_needs_both_semifinals(like):
    # ten games of 2025, half of the playoff field among them: bring the ratings to a season's level
    first = like.with_columns(
        pl.col("home_pregame_elo") - 100, season=pl.lit(2014, pl.Int64)
    )
    assert first.filter(pl.col("game_type") == "playoff").height == 3
    assert F.problems(first, like, 2014) == []
    final = first.filter(pl.col("game_type") == "playoff").sort("start_date").tail(1)
    alone = pl.concat([first.filter(pl.col("game_type") == "regular"), final])
    assert F.problems(alone, like, 2014) == ["1 playoff games"]


def test_a_missing_season_of_features_stops_the_build(new, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(matchup_build, "build_matchup_line_season", lambda season: new)
    like = F.released_path(tmp_path / "before", 2015)
    like.parent.mkdir(parents=True)
    like.write_bytes(LIKE.read_bytes())
    args = ["build", "-s", "2010", "-e", "2010", "--base", str(tmp_path / "after")]
    args += ["--released", str(tmp_path / "before")]
    assert F.main(args) == 0
    assert F.released_path(tmp_path / "after", 2010).exists()
    bare = new.with_columns(home_off_epa=pl.lit(None, pl.Float64))
    monkeypatch.setattr(matchup_build, "build_matchup_line_season", lambda season: bare)
    assert F.main(args) == 1
    assert "::error::2010 only 0.0% of home teams" in capsys.readouterr().out


@pytest.fixture
def release(new, tmp_path, monkeypatch) -> dict[str, str]:
    """The tag's files, over a tree with 2010 and 2011 built; an upload adds a season's three."""
    live = {"cfb_matchup_line_2015.parquet": "sha256:a", "timestamp.txt": "sha256:t"}
    for season in (2010, 2011):
        write_dataset(new, F.SPEC.dataset, season, F.SPEC.stem, base=tmp_path)

    def upload(spec, season, *, base, dry_run):
        live["timestamp.txt"] = "sha256:later"
        live.update((f.name, _sha256(f)) for f in _dataset_files(spec, season, base))

    monkeypatch.setattr(F, "publish_dataset", upload)
    real = F.released
    monkeypatch.setattr(F, "released", lambda: real(lambda tag, repo: dict(live)))
    return live


def test_new_seasons_are_added_and_a_restart_is_fine(release, tmp_path, capsys):
    assert F.publish(range(2010, 2011), tmp_path) == 0
    assert "3 files added, 1 of 1 earlier files unchanged" in capsys.readouterr().out
    assert F.publish(range(2010, 2012), tmp_path) == 0
    assert "3 files added, 4 of 4 earlier files unchanged" in capsys.readouterr().out


def test_a_released_season_is_never_rewritten(release, tmp_path, monkeypatch, capsys):
    release["cfb_matchup_line_2011.csv"] = "sha256:b"
    uploads = []
    monkeypatch.setattr(F, "publish_dataset", lambda *a, **k: uploads.append(a))
    assert F.publish(range(2010, 2012), tmp_path) == 1
    out = capsys.readouterr().out
    assert not uploads and "already has another cfb_matchup_line_2011.csv" in out


def test_an_earlier_file_that_moved_or_a_lost_upload_is_reported(
    release, tmp_path, monkeypatch, capsys
):
    def loses(spec, season, *, base, dry_run):
        release["cfb_matchup_line_2015.parquet"] = "sha256:c"

    monkeypatch.setattr(F, "publish_dataset", loses)
    assert F.publish(range(2010, 2011), tmp_path) == 1
    out = capsys.readouterr().out
    assert "changed: cfb_matchup_line_2015.parquet" in out
    assert "not uploaded: cfb_matchup_line_2010.csv, cfb_matchup_line_2010.parquet" in out


def test_a_release_that_lists_nothing_stops_it():
    with pytest.raises(RuntimeError, match="lists no files"):
        F.released(lambda tag, repo: {})


@pytest.mark.parametrize("years", [("2003", "2010"), ("2010", "2015"), ("2010", "2009")])
def test_only_the_missing_seasons_are_taken(years, tmp_path):
    with pytest.raises(SystemExit):
        F.main(
            ["publish", "-s", years[0], "-e", years[1], "--base", str(tmp_path)]
            + ["--released", str(tmp_path)]
        )
