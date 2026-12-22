"""Offline exercise of the as-of join and shipping provenance."""

import sys
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest

from cfb_model_build.cfb_higher_models import data, fit_pregame


def _loader(monkeypatch, ratings):
    package = ModuleType("sportsdataverse")
    cfb = ModuleType("sportsdataverse.cfb")
    calls = []

    def load(seasons):
        calls.append(seasons)
        return ratings

    cfb.load_cfb_ratings_weekly = load
    monkeypatch.setitem(sys.modules, "sportsdataverse", package)
    monkeypatch.setitem(sys.modules, "sportsdataverse.cfb", cfb)
    return calls


def _ratings():
    return pl.DataFrame(
        {
            "team_id": [1, 2, 3, 1, 2],
            "season": [2023, 2023, 2023, 2024, 2024],
            "through_week": [2, 2, 2, 2, 2],
            "adj_net": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )


def test_cache_does_not_reuse_legacy_or_cross_season_sets(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "_CACHE", tmp_path)
    pl.DataFrame({"rt_adj_net": [999.0]}).write_parquet(
        tmp_path / "ratings_2022_2024.parquet"
    )
    pl.DataFrame({"rt_adj_net": [888.0]}).write_parquet(
        tmp_path / "ratings_v2_2022-2024.parquet"
    )
    calls = _loader(monkeypatch, _ratings())
    loaded = data.load_ratings([2022, 2024])
    assert loaded["rt_adj_net"].to_list() == _ratings()["adj_net"].to_list()
    assert loaded.schema["ratings_engine"] == pl.String
    assert loaded["ratings_engine"].null_count() == loaded.height
    # Incomplete provenance must be refreshed after upstream adds a stamp.
    stamped = _ratings().with_columns(pl.lit("current").alias("ratings_engine"))
    assert calls == [[2022, 2024]]
    calls = _loader(monkeypatch, stamped)
    assert data.load_ratings([2024, 2022])["ratings_engine"].unique().to_list() == [
        "current"
    ]
    data.load_ratings([2022, 2024])
    data.load_ratings([2022, 2023, 2024])
    assert calls == [[2024, 2022], [2022, 2023, 2024]]


@pytest.mark.parametrize(
    ("ids", "expected"),
    [
        (["current", "current", "unused", "holdout", "holdout"], "current"),
        (["old", "old", None, "current", "current"], "old"),
        ([None, "current", None, None, None], None),
        (["", "current", None, None, None], None),
        (["old", "current", None, None, None], "mixed"),
        (None, None),
    ],
)
def test_selected_asof_rows_only(monkeypatch, ids, expected):
    raw = _ratings()
    # Same team and season, different sides of the as-of boundary.
    other_weeks = pl.concat(
        [
            raw.head(2).with_columns(pl.lit(week, dtype=pl.Int64).alias("through_week"))
            for week in (1, 3)
        ]
    )
    raw = pl.concat([raw, other_weeks])
    weekly = raw.drop("adj_net").with_columns(
        pl.lit(0.1).alias("net_adj_epa"),
        pl.lit(0.2).alias("adj_off_epa"),
        pl.lit(0.3).alias("adj_def_epa"),
        pl.lit(60.0).alias("playsgame_off"),
    )
    games = pl.DataFrame(
        {
            "game_id": [1, 2],
            "season": [2023, 2024],
            "week": [3, 3],
            "home_id": [1, 1],
            "away_id": [2, 2],
            "neutral_site": [False, False],
            "home_points": [28, 30],
            "away_points": [20, 21],
        }
    )
    monkeypatch.setattr(data, "load_weekly", lambda *a, **k: weekly)
    monkeypatch.setattr(data, "load_games", lambda *a, **k: games)
    # This assertion is separately tested upstream; toy games cannot establish
    # the global empirical as-of boundary.
    monkeypatch.setattr(data, "assert_asof_boundary", lambda *a, **k: {})
    _loader(monkeypatch, raw)
    baseline = data.build_game_frame([2023, 2024], cache=False)
    if ids is not None:
        raw = raw.with_columns(pl.Series("ratings_engine", ids + ["wrong-week"] * 4))
    _loader(monkeypatch, raw)
    frame = data.build_game_frame([2023, 2024], cache=False)
    assert frame.height == 2
    feats = data.paired_features(frame)
    assert feats == data.paired_features(baseline)
    assert frame.select(feats).equals(baseline.select(feats))
    assert fit_pregame.fit_for_ship(frame, [2024]) == fit_pregame.fit_for_ship(
        baseline, [2024]
    )
    train = frame.filter(pl.col("season") != 2024)
    if expected == "mixed":
        with pytest.raises(ValueError, match="mixed ratings-engine"):
            fit_pregame.fitted_ratings_engine(train)
    else:
        assert fit_pregame.fitted_ratings_engine(train) == expected


def test_pregame_main_writes_selected_provenance(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    rows = []
    for season in (2022, 2023, 2024):
        for game in range(4):
            rows.append(
                {
                    "season": season,
                    "week": 3,
                    "game_id": season * 100 + game,
                    "neutral_site": bool(game % 2),
                    "rt_adj_net_home": 0.1 * game,
                    "rt_adj_net_away": 0.2,
                    "net_adj_epa_home": 0.2 * game,
                    "net_adj_epa_away": 0.3,
                    "margin": float(4 + game),
                    "total": float(30 + game),
                    "playsgame_off_home": float(60 + game),
                    "playsgame_off_away": 62.0,
                    "adj_off_epa_home": 0.3,
                    "adj_off_epa_away": 0.4,
                    "home_won": True,
                    "_ratings_engine_home_metadata": "held-out"
                    if season == 2024
                    else "trained",
                    "_ratings_engine_away_metadata": "held-out"
                    if season == 2024
                    else "trained",
                }
            )
    frame = pl.DataFrame(rows)
    package = ModuleType("sportsdataverse.cfb.cfb_prediction_constants")
    config = SimpleNamespace(
        net_points_scale=25, hfa_points=3, margin_sd=12, slope_by_games={}
    )
    package.get_constants = lambda _: config
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setattr(fit_pregame, "build_game_frame", lambda _: frame)
    monkeypatch.setattr(fit_pregame, "shipped_predictor", lambda _: "mock incumbent")
    monkeypatch.setattr(fit_pregame, "by_week", lambda *args: "mock diagnostics")
    monkeypatch.setattr(fit_pregame, "_report", lambda *args: "mock diagnostics")
    monkeypatch.setattr(fit_pregame, "_sdv_sha", lambda: "package-sha-not-engine")
    assert fit_pregame.main([2022, 2023, 2024], str(tmp_path), [2024]) == 0
    record = json.loads((tmp_path / "pregame_fit.json").read_text())
    reference = fit_pregame.fit_for_ship(frame, [2024])
    assert record["seasons"] == reference.seasons == [2022, 2023]
    assert record["n_train"] == reference.n_train == 8
    assert record["net_points_scale"] == reference.net_points_scale
    assert record["ratings_engine"] == "trained"
    assert record["sportsdataverse_sha"] == "package-sha-not-engine"


def test_partial_write_never_replaces_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "_CACHE", tmp_path)
    key = tmp_path / "ratings_v2_2023.parquet"
    key.write_bytes(b"partial")
    ratings = _ratings().filter(pl.col("season") == 2023)
    _loader(
        monkeypatch, ratings.with_columns(pl.lit("current").alias("ratings_engine"))
    )

    def interrupt(self, path):
        path.write_bytes(b"interrupted")
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(pl.DataFrame, "write_parquet", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            data.load_ratings([2023])
    assert list(tmp_path.iterdir()) == [key]
    assert key.read_bytes() == b"partial"
    assert data.load_ratings([2023]).equals(pl.read_parquet(key))


def test_preserve_real_2024_fit_across_cache_upgrade(monkeypatch, tmp_path):
    """Exercise actual publisher parquet inputs. Never label the legacy file in place."""
    root = Path(__file__).resolve().parents[1] / "cfb"

    def read(family):
        return pl.read_parquet(root / family / "parquet" / f"{family}_2024.parquet")

    weekly = read("cfb_team_summaries_weekly")
    ratings = read("cfb_ratings_weekly").drop("ratings_engine", strict=False)
    games = read("cfb_schedules").filter(
        pl.col("home_points").is_not_null() & pl.col("away_points").is_not_null()
    )
    monkeypatch.setattr(data, "_CACHE", tmp_path)
    monkeypatch.setattr(data, "load_weekly", lambda *args, **kwargs: weekly)
    monkeypatch.setattr(data, "load_games", lambda *args, **kwargs: games)
    _loader(monkeypatch, ratings)
    legacy = data.build_game_frame([2024])
    assert fit_pregame.fitted_ratings_engine(legacy) is None
    # Stage a controlled metadata change on the same captured weekly rows.
    engine = "adj-epa-margin-2026-11-25"
    calls = _loader(
        monkeypatch, ratings.with_columns(pl.lit(engine).alias("ratings_engine"))
    )
    tagged = data.build_game_frame([2024])
    assert calls == [[2024]]
    # Compute the exact expected game set from both team-week keys and
    # non-null model inputs, independently of the Polars as-of join.
    eligible = set(
        weekly.drop_nulls([c for c in data.RATING_COLS if c in weekly.columns])
        .select("team_id", "through_week")
        .iter_rows()
    )
    eligible &= set(
        ratings.drop_nulls(
            [c.removeprefix("rt_") for c in data.RATING_COLS if c.startswith("rt_")]
        )
        .select("team_id", "through_week")
        .iter_rows()
    )
    expected = {
        int(game)
        for game, week, home, away in games.select(
            "game_id", "week", "home_id", "away_id"
        ).iter_rows()
        if week >= 2 and (home, week - 1) in eligible and (away, week - 1) in eligible
    }
    assert expected
    assert set(tagged["game_id"]) == expected == set(legacy["game_id"])
    assert tagged.height == legacy.height == len(expected)
    assert fit_pregame.fitted_ratings_engine(tagged) == engine
    assert fit_pregame.fit_for_ship(tagged, []) == fit_pregame.fit_for_ship(legacy, [])
    assert data.load_ratings([2024]).height == ratings.height
    assert calls == [[2024]]


def test_gop_candidate_uses_frozen_games_without_a_combined_fit(monkeypatch, tmp_path):
    import json

    root = Path(__file__).resolve().parents[1] / "cfb"
    seasons = [2023, 2024]

    def read(family):
        return pl.concat(
            [
                pl.read_parquet(
                    root / family / "parquet" / f"{family}_{season}.parquet"
                )
                for season in seasons
            ],
            how="diagonal_relaxed",
        )

    monkeypatch.setattr(data, "_CACHE", tmp_path)
    weekly, games, ratings = data._snapshot_paths(seasons)
    read("cfb_team_summaries_weekly").write_parquet(weekly)
    read("cfb_schedules").drop_nulls(["home_points", "away_points"]).write_parquet(
        games
    )
    calls = _loader(
        monkeypatch, read("cfb_ratings_weekly").drop("ratings_engine", strict=False)
    )
    frame = data.build_game_frame(seasons)
    assert fit_pregame.fitted_ratings_engine(frame) is None
    pinned = data.build_game_frame(seasons, snapshot_only=True)
    assert pinned.equals(frame)
    assert calls == [seasons]
    reference = fit_pregame.fit_for_ship(frame, [2024], rating="net_adj_epa")

    # Only the provenance changes. The captured coverage and numeric inputs stay fixed.
    pl.read_parquet(ratings).with_columns(
        pl.col("through_week").cast(pl.String).alias("ratings_engine")
    ).write_parquet(ratings)
    mixed = data.build_game_frame(seasons, snapshot_only=True)
    with pytest.raises(ValueError, match="mixed"):
        fit_pregame.fitted_ratings_engine(mixed.filter(pl.col("season") == 2023))
    assert fit_pregame.main(seasons, str(tmp_path), [2024], gop_only=True) == 0
    record = json.loads((tmp_path / "gop_pregame_fit.json").read_text())
    assert record["gop_net_adj_epa"] == fit_pregame._gop_record(reference)
    assert record["holdout_seasons"] == [2024]
    assert record["gop_frame_sha256"] == fit_pregame.gop_frame_digest(frame)
    assert record["gop_frame_sha256"] != fit_pregame.gop_frame_digest(frame.slice(1))
    held = fit_pregame.gop_holdout(frame, record, [2024])
    assert fit_pregame.gop_holdout(frame.reverse(), record, [2024]).equals(held)
    with pytest.raises(ValueError, match="cached games"):
        fit_pregame.gop_holdout(frame.slice(1), record, [2024])
    legacy = {k: v for k, v in record.items() if k != "gop_frame_sha256"}
    with pytest.raises(ValueError, match="Missing a held-out season"):
        fit_pregame.gop_holdout(frame.filter(pl.col("season") == 2023), legacy, [2024])
    assert not (tmp_path / "pregame_fit.json").exists()
    ratings.unlink()
    with pytest.raises(FileNotFoundError):
        data.build_game_frame(seasons, snapshot_only=True)
    assert calls == [seasons]
