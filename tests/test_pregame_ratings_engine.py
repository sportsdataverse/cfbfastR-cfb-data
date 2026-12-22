"""Offline exercise of the as-of join and shipping provenance."""

import sys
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
    data.load_ratings([2024, 2022])
    data.load_ratings([2022, 2023, 2024])
    assert calls == [[2022, 2024], [2022, 2023, 2024]]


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
        raw = raw.with_columns(pl.Series("ratings_engine", ids))
    _loader(monkeypatch, raw)
    frame = data.build_game_frame([2023, 2024], cache=False)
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
