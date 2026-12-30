"""Offline smoke of the two season builders (stages 41 / 42) on the committed fixtures.

The builders fetch CFBD and the pbp release; here those three fetchers are
replaced with the fixtures (CFBD games 2024/2025 and lines 2025 re-encoded as
the API payload; the 56-game pbp sample), so the whole production path --
load, dedupe, display-name mapping, schedule iteration, prior-season block,
column contract, id widths -- runs without a network. It is a structural
check, not a parity one (parity lives in the unit tests); it exists because
no parity test exercises ``build_matchup_features`` / ``build_matchup_line_season``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cfb_data_build import matchup_build, matchup_epa
from cfb_data_build.matchup_build import _GAME_FIELDS
from cfb_data_build.matchup_features import TEAM_FEATURE_COLUMNS
from cfb_data_build.matchup_line import FEATURE_COLS, LINE_COLUMNS

FIX = Path(__file__).parent / "fixtures" / "matchup"


def _games_payload(season: int) -> list[dict]:
    inverse = {out: src for src, out in _GAME_FIELDS.items()}
    frame = pl.read_parquet(FIX / f"cfbd_games_elo_{season}.parquet")
    return [{inverse[k]: v for k, v in row.items()} for row in frame.to_dicts()]


def _lines_payload(season: int) -> list[dict]:
    frame = pl.read_parquet(FIX / "cfbd_lines_2025.parquet")
    out: dict[int, dict] = {}
    for row in frame.to_dicts():
        game = out.setdefault(row["game_id"], {"id": row["game_id"], "lines": []})
        game["lines"].append(
            {
                "provider": row["provider"],
                "spread": row["spread"],
                "spreadOpen": row["spread_open"],
                "overUnder": row["over_under"],
                "overUnderOpen": row["over_under_open"],
            }
        )
    return list(out.values())


def _side_frames(season: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    from cfb_data_build.matchup_side import team_side_inputs

    from cfb_data_build.matchup_reference import season_reference

    teams = pl.read_parquet(FIX / f"cfbd_teams_{season}.parquet")
    side = team_side_inputs(
        season,
        talent=pl.read_parquet(FIX / f"cfbd_talent_{season}.parquet"),
        teams=teams,
        coaches=pl.read_parquet(FIX / f"cfbd_coaches_thru_{season}.parquet"),
        reference=season_reference(
            season, teams=teams, schools=teams["team"].to_list()
        ),
    )
    return side, pl.read_parquet(FIX / f"cfbd_weather_{season}.parquet")


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = pl.read_parquet(FIX / "pbp_input_2025_sample.parquet")
    monkeypatch.setattr(matchup_build, "fetch_cfbd_games", _games_payload)
    monkeypatch.setattr(matchup_build, "fetch_cfbd_lines", _lines_payload)
    # the sample stands in for both seasons; a duplicated slice proves the
    # load-time dedupe is on the production path
    monkeypatch.setattr(
        matchup_build, "load_pbp", lambda season, games: pl.concat([sample, sample.head(50)])
    )
    monkeypatch.setattr(matchup_build, "side_input_frames", _side_frames)
    monkeypatch.setattr(
        matchup_epa,
        "load_gamelog",
        lambda season: pl.read_parquet(FIX / f"adv_team_gamelog_{season}.parquet"),
    )


def test_build_matchup_features_offline(offline: None) -> None:
    out = matchup_build.build_matchup_features(2025)
    assert out.columns == [
        "season", "week", "season_type", "game_id", "start_date", "team_id", "team", *TEAM_FEATURE_COLUMNS,
    ]  # fmt: skip
    assert out.schema["game_id"] == pl.Int64 and out.schema["team_id"] == pl.Int64
    # every FBS team in an FBS-vs-FBS game has a row for every scheduled game
    assert out.height > 1_500 and out["team"].n_unique() >= 130
    assert out.unique(subset=["game_id", "team"]).height == out.height
    # no duplicate rows reach the aggregation (the 50 duplicated plays)
    assert out.filter(pl.col("off_plays_per_game") > 200).height == 0
    # the EPA columns are the game log's, on the rows that have features at all
    own = matchup_epa.asof_epa(out, matchup_epa.load_gamelog(2025))
    block = out.filter(pl.col("off_plays_per_game").is_not_null())
    want = block.select("game_id", "team_id").join(
        own, on=["game_id", "team_id"], how="left", maintain_order="left"
    )
    cols = list(matchup_epa.EPA_COLS)
    assert block.height > 300 and block.select(cols).equals(want.select(cols))
    # a row with no features stays without EPA too, though the log has those teams' games
    bare = out.filter(pl.col("off_plays_per_game").is_null())
    assert bare.join(own, on=["game_id", "team_id"], how="semi").height > 300
    assert bare.select(cols).null_count().row(0) == (bare.height,) * 6


def test_build_matchup_line_offline(offline: None) -> None:
    out = matchup_build.build_matchup_line_season(2025)
    assert out.columns == list(LINE_COLUMNS)
    assert (
        out.height == 773
    )  # the delivered 2025 line's row set (bowls dropped, CFP kept)
    assert out.schema["game_id"] == pl.Int64
    # side inputs + meta + weather are joined; the proprietary ones stay typed null
    assert out.schema["home_head_coach"] == pl.Utf8
    assert out["home_head_coach"].null_count() < out.height * 0.05
    assert out.schema["home_dome"] == pl.Boolean and out["home_dome"].null_count() == 0
    assert out.schema["temperature"] == pl.Float64
    assert out["temperature"].null_count() < out.height * 0.05
    assert out["home_talent"].null_count() < out.height * 0.05
    # the reference tables fill the remaining side inputs
    assert out.schema["home_oc_cont"] == pl.Int64
    assert out["home_oc_cont"].null_count() < out.height * 0.05
    assert out["home_qb_name"].null_count() < out.height * 0.05
    assert out["home_team_talent_weighted"].null_count() < out.height * 0.05
    assert out["spread"].null_count() < out.height
    # the prior season's block is the 2024 game log's, over the whole season
    last = matchup_epa.season_epa(matchup_epa.load_gamelog(2024))
    got = out.filter(pl.col("prev_home_off_plays_per_game").is_not_null()).join(
        last, left_on="home_team_id", right_on="team_id", how="left"
    )
    assert got.height > 100
    for c in matchup_epa.EPA_COLS:
        assert got[f"prev_home_{c}"].to_list() == got[c].to_list()


def test_the_first_season_does_without_a_prior_one(
    offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2004 has no 2003 plays: only the prior-season columns and the openers go null."""
    full = matchup_build.build_matchup_line_season(2025)
    monkeypatch.setattr(matchup_build, "ESPN_PBP_FLOOR", 2025)
    first = matchup_build.build_matchup_line_season(2025)
    assert first.schema == full.schema
    prev = [c for c in LINE_COLUMNS if c.startswith(("prev_home_", "prev_away_"))]
    assert first.select(prev).null_count().row(0) == (first.height,) * len(prev)
    block = [f"{s}_{c}" for s in ("home", "away") for c in TEAM_FEATURE_COLUMNS]
    kept = [c for c in LINE_COLUMNS if c not in {*prev, *block}]
    assert first.select(kept).equals(full.select(kept))
    openers = first.filter((pl.col("week") == 1) & (pl.col("season_type") == "regular"))
    assert openers.height > 20
    assert openers["home_off_epa"].null_count() == openers.height
    # a team with an earlier game reads the same in both
    seen = first.filter(pl.col("home_off_plays_per_game").is_not_null())
    home = ["game_id", *(f"home_{c}" for c in FEATURE_COLS)]
    assert seen.height > 150
    assert seen.select(home).equals(
        full.join(seen, on="game_id", how="semi").select(home)
    )


@pytest.mark.parametrize(
    "builder", ["build_matchup_features", "build_matchup_line_season"]
)
def test_builders_guard_a_schedule_spelling(
    offline: None, monkeypatch: pytest.MonkeyPatch, builder: str
) -> None:
    """A schedule name the plays do not carry raises, naming the team -- in BOTH stages.

    Mutation-proven: with the guard removed a build returns rows whose
    features are null for that team instead of failing.
    """
    sample = pl.read_parquet(FIX / "pbp_input_2025_sample.parquet")
    victim_game = int(sample["game_id"][0])
    games = pl.read_parquet(FIX / "cfbd_games_elo_2025.parquet")
    victim = games.filter(pl.col("game_id") == victim_game)["home_team"][0]

    def renamed(season: int) -> list[dict]:
        payload = _games_payload(season)
        for row in payload:
            for k in ("homeTeam", "awayTeam"):
                if row.get(k) == victim:
                    row[k] = victim + " Univ."
        return payload

    monkeypatch.setattr(matchup_build, "fetch_cfbd_games", renamed)
    with pytest.raises(RuntimeError, match="spelling mismatch"):
        getattr(matchup_build, builder)(2025)


def test_fetch_cfbd_games_rejects_an_error_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 200 with CFBD's error object is an error, not an empty season.

    Both matchup stages (and cfb_schedules) read this fetcher; `[]` here let a
    rate-limited run build zero rows and report success.
    """
    from cfb_data_build import schedules_unified

    monkeypatch.setenv("CFBD_API_KEY", "test")
    monkeypatch.setattr(
        schedules_unified, "_get", lambda *a, **k: '{"message": "rate limited"}'
    )
    with pytest.raises(RuntimeError, match="unexpected body"):
        schedules_unified.fetch_cfbd_games(2025)
    monkeypatch.setattr(schedules_unified, "_get", lambda *a, **k: "[]")
    assert schedules_unified.fetch_cfbd_games(2025) == []


def test_builders_skip_seasons_below_the_pbp_floor(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The play-by-play starts in 2004: 2003 must be skipped, not failed."""
    from cfb_data_build.derived import build_derived

    def boom(*_a: object, **_k: object) -> pl.DataFrame:
        raise AssertionError("builder called below the floor")

    monkeypatch.setattr(matchup_build, "build_matchup_features", boom)
    monkeypatch.setattr(matchup_build, "build_matchup_line_season", boom)
    assert build_derived("matchup_features", 2003, 2003, dry_run=True) == []
    assert build_derived("matchup_line", 2003, 2003, dry_run=True) == []
    out = capsys.readouterr().out
    assert "cfb_matchup_features 2003: 0 rows, skipped" in out
    assert "cfb_matchup_line 2003: 0 rows, skipped" in out
    # at the floor the real builder runs
    assert build_derived("matchup_line", 2004, 2004, dry_run=True) == [(2004, "AssertionError")]
