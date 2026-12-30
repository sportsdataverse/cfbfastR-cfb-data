"""The guard in front of the past-season rebuild of seven datasets, on real rows.

The tables are the ones the fixes' own tests use: ``fixtures/defensive_box_fill`` (the 2024
Toledo game), ``fixtures/paper_index`` (three games whose last play holds an old score),
the built rosters under ``cfb/`` and ``fixtures/past_season_fixes`` (six games' released
odds beside their banked ones, and six released schedule rows) and
``fixtures/special_teams_phase`` (the 2025 games with an SEC team). The coach tables have
``fixtures/past_season_fixes/coach_*_2011.parquet``: three teams' rows as released on
2026-12-28 and as rebuilt, Arizona and Toledo with two coaches and Alabama with one.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from sportsdataverse.cfb import cfb_special_teams_phase

from cfb_data_build import paper_index
from cfb_data_build import past_season_fixes as F
from cfb_data_build.paper_index import FINAL_SCORES, paper_index_games_table
from cfb_data_build.reshapers import reshape_schedules
from cfb_data_build.schedules_unified import (
    without_repeated_games,
    without_unplayed_scores,
)
from cfb_data_build.special_teams_phase import OUTPUT_SCHEMA, fbs_plays

ROOT = Path(__file__).parents[2]
FIX = ROOT / "tests" / "fixtures"
WORKFLOW = ROOT / ".github" / "workflows" / "republish_past_seasons.yml"
FLIPPED = 401643846
PICKCENTER, DRAFTKINGS = 401523986, 401778302
ODDS = ("betting", "cfb_schedules")
SPECIAL = "special_teams_phase"  # its rows are from 2025, the others from 2024
COACHES = "coach_tendencies"  # needs a whole season of plays: its check has tests of its own
TREES = tuple(d for d in F.SPECS if d != COACHES)
OTHERS = tuple(d for d in TREES if d != SPECIAL)
BANKED_ODDS = F.banked_odds  # the `banked` fixture replaces it


@pytest.fixture(scope="module")
def few_games_as_a_season():
    """A handful of games is no season: keep the season accuracy gate off them."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paper_index, "BRIER_CEILING", 1.0)
        yield


@pytest.fixture(scope="module")
def banked() -> dict[str, dict]:
    path = FIX / "past_season_fixes" / "betting_json.json"
    with pytest.MonkeyPatch.context() as mp:
        odds = json.loads(path.read_text(encoding="utf-8"))
        mp.setattr(F, "banked_odds", lambda game_id: odds[str(game_id)])
        yield odds


@pytest.fixture(scope="module")
def trees(
    few_games_as_a_season, banked, tmp_path_factory
) -> tuple[Path, Path, dict[str, list[str]]]:
    """The seasons as released, laid out as the build's tree, and what the fixes make of them."""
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
    # these rows come from several seasons: only the file name says 2024
    for d in ODDS:
        name = f"{d.removeprefix('cfb_')}_released.parquet"
        put(pl.read_parquet(FIX / "past_season_fixes" / name), d, d)
    put(pl.read_parquet(FIX / "past_season_fixes" / "espn_schedules_released.parquet"), "schedules", "cfb_schedule")
    plays = pl.read_parquet(FIX / SPECIAL / "sec_2025_st_plays.parquet")
    schedule = pl.read_parquet(FIX / SPECIAL / "sec_2025_schedule.parquet")
    put(plays, "pbp", "play_by_play", 2025)
    put(schedule, "cfb_schedules", "cfb_schedules", 2025)
    # the released table left out the kicks before fourth down: with no spot they stay unrated
    unrated = pl.col("fg_attempt").fill_null(False) & pl.col("fg_make_prob").is_null()
    spot = pl.when(~unrated).then("start.yardsToEndzone").otherwise(0).alias("start.yardsToEndzone")
    old = cfb_special_teams_phase(fbs_plays(plays, schedule).with_columns(spot))
    old = old.with_columns(season=pl.lit(2025), team_id=pl.col("team_id").cast(pl.Int64))
    old = old.select(pl.col(c).cast(t) for c, t in OUTPUT_SCHEMA.items())
    put(old, SPECIAL, F.SPECS[SPECIAL].stem, 2025)
    problems = F.build_season(2024, released, base, OTHERS)
    return released, base, problems | F.build_season(2025, released, base, [SPECIAL])


def _season(dataset: str) -> int:
    return 2025 if dataset == SPECIAL else 2024


def _tables(trees, dataset: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    stem = F.SPECS[dataset].stem
    return tuple(
        pl.read_parquet(F._path(t, dataset, stem, _season(dataset))) for t in trees[:2]
    )


def test_the_real_rebuild_has_nothing_unexplained(trees):
    assert trees[2] == {d: [] for d in TREES}
    for dataset in TREES:
        old, new = _tables(trees, dataset)
        assert not old.equals(new), f"{dataset}: the fix reached the file"


def test_every_file_the_upload_needs_is_written(trees):
    for dataset, spec in ((d, F.SPECS[d]) for d in TREES):
        csv = "csv.gz" if dataset in ("cfb_rosters", "cfb_schedules") else "csv"
        for sub, ext in (("parquet", "parquet"), ("rds", "rds"), ("csv", csv)):
            path = trees[1] / dataset / sub / f"{spec.stem}_{_season(dataset)}.{ext}"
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


def _row(df: pl.DataFrame, game_id: int) -> dict:
    return df.row(by_predicate=pl.col("game_id") == game_id, named=True)


def test_a_line_banked_as_text_comes_back(trees, banked):
    old, new = _tables(trees, "betting")
    assert banked["400869446"]["game_spread"].startswith("[")
    filled = old.filter(pl.col("game_spread").is_null())["game_id"].to_list()
    assert filled == [400869446, 401234566, 401249011]
    for g in filled:
        assert _row(new, g)["game_spread"] == _row(new, g)["home_team_spread"] is not None
    # a real line and a default one were already right
    kept = [c for c in old.columns if c != "over_under"]
    same = pl.col("game_id").is_in([400869447, 400869433, 400935255])
    assert old.filter(same).select(kept).equals(new.filter(same).select(kept))


def test_the_quoted_spread_decides_the_favorite(trees, banked):
    """Every provider with a number had Virginia Tech, at home, by 6 to 6.5."""
    odds = banked["401234566"]
    assert {p["spread"] < 0 for p in odds["pickcenter"] if p.get("spread")} == {True}
    row = _row(_tables(trees, "betting")[1], 401234566)
    assert (row["game_spread"], row["home_team_spread"], row["home_favorite"]) == (-6.5, -6.5, True)


def test_zero_and_minus_one_are_no_total(trees):
    old, new = _tables(trees, "betting")
    assert _row(old, 400935255)["over_under"] == -1.0
    for g in (400935255, 401249011):
        assert (_row(new, g)["over_under"], _row(new, g)["over_under_available"]) == (None, False)


def test_a_released_line_may_not_move(trees):
    old, new = _tables(trees, "betting")
    assert F.betting_problems(old, new.drop("odds_provider")) == ["columns differ"]
    assert F.betting_problems(old, new.reverse()) == ["games differ"]

    def edited(game_id: int, **values) -> list[str]:
        here = pl.col("game_id") == game_id
        return F.betting_problems(
            old,
            new.with_columns(
                pl.when(here).then(pl.lit(v, dtype=new.schema[c])).otherwise(pl.col(c)).alias(c)
                for c, v in values.items()
            ),
        )

    assert edited(400869433, over_under=60.0) == ["over_under: 1 released values moved"]
    assert edited(400869433, home_favorite=False) == ["home_favorite: 1 released values moved"]
    assert edited(401249011, over_under=0.0) == ["1 totals are not a total"]
    gone = edited(400869446, game_spread=None)
    assert gone == ["1 games with a spread available still have none"]
    assert edited(401234566, home_favorite=False) == ["1 spreads disagree with the favorite"]


@pytest.fixture
def late_odds(monkeypatch) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Five games of 2023 to 2025 as released, and with their line picked from the banked books."""
    monkeypatch.setattr(F, "MAX_MOVED", 0.5)  # five games are no season
    fix = FIX / "past_season_fixes"
    odds = json.loads((fix / "betting_json_late.json").read_text(encoding="utf-8"))
    old = pl.read_parquet(fix / "betting_released_late.parquet")
    return old, F.rebuild_betting(old, lambda game_id: odds[str(game_id)])


def test_a_late_line_is_a_named_books_close(late_odds):
    old, new = late_odds
    assert F.betting_problems(old, new) == []
    row = _row(new, 401520361)  # Army at Air Force: ESPN BET opened at -15.5 and closed at -18.5
    assert (_row(old, 401520361)["game_spread"], row["game_spread"]) == (-17.5, -18.5)
    assert row["game_spread"] == row["home_team_spread"] and row["home_favorite"] is True
    assert (row["odds_provider"], row["odds_line_type"]) == ("ESPN BET", "close")
    labels = {"odds_provider", "odds_line_type"}
    kept = [c for c in old.columns if c not in labels]
    for g in (401628455, DRAFTKINGS):  # the line was the close already
        assert [_row(old, g)[c] for c in kept] == [_row(new, g)[c] for c in kept]
        assert _row(new, g)["odds_line_type"] == "close"
    assert _row(new, DRAFTKINGS)["odds_provider"] == "DraftKings"
    # the summary's own line has no core quotes to pick from
    assert _row(old, PICKCENTER) == _row(new, PICKCENTER)


def test_an_in_game_line_is_no_line(late_odds):
    old, new = late_odds
    row = _row(new, 401628483)  # only "ESPN Bet - Live Odds" was banked: 31.5, opened at 14
    assert _row(old, 401628483)["game_spread"] == 31.5
    assert [row[c] for c in ("game_spread", "home_team_spread", "over_under", "home_favorite")] == [None] * 4
    assert row["game_spread_available"] is False and row["over_under_available"] is False


def test_a_late_line_may_not_move_far_or_often(late_odds, monkeypatch):
    old, new = late_odds
    here = pl.col("game_id") == 401520361
    far = [pl.when(here).then(-30.0).otherwise(pl.col(c)).alias(c) for c in ("game_spread", "home_team_spread")]
    assert F.betting_problems(old, new.with_columns(far)) == ["game_spread: 1 lines moved by more than 7.0 points"]
    unnamed = new.with_columns(odds_provider=pl.when(~here).then("odds_provider"))
    assert "game_spread: 1 released values moved" in F.betting_problems(old, unnamed)
    monkeypatch.setattr(F, "MAX_MOVED", 0.1)
    assert F.betting_problems(old, new) == [
        "game_spread: 1 lines moved, too many for a close beside a current line",
        "1 games lost their line",
    ]


def test_only_a_game_nobody_played_loses_its_score(trees):
    old, new = _tables(trees, "cfb_schedules")
    points = ["home_points", "away_points", "home_winner", "away_winner"]
    lost = {g for g in old["game_id"] if _row(old, g) != _row(new, g)}
    assert lost == {401207168, 401012796, 401421096}
    for g in lost:
        assert [_row(new, g)[c] for c in points] == [None] * 4
    # called off in the first quarter, 7-0: the score stands
    assert [_row(new, 401013038)[c] for c in points] == [7, 0, False, False]


def test_only_a_called_off_game_loses_its_espn_score(trees):
    """Four canceled or postponed games of 2020, three finals, and Iowa State's 7-0 of 2018, called off in the storm."""
    old, new = _tables(trees, "schedules")
    empty = new.filter(pl.col("home_score").is_null() & pl.col("away_score").is_null())
    assert empty.height == 4 and empty["status"].is_in(["STATUS_CANCELED", "STATUS_POSTPONED"]).all()
    assert [_row(new, 401013038)[c] for c in ("home_score", "away_score")] == [7, 0]
    assert F.espn_schedules_problems(old, old) == ["4 games are still 0-0"]
    bare = new.with_columns(home_score=pl.lit(None, dtype=new.schema["home_score"]))
    assert F.espn_schedules_problems(old, bare) == ["a game that was played moved"]
    assert F.espn_schedules_problems(old, new.with_columns(week=pl.col("week") + 1)) == [
        "a column other than the scores moved"
    ]


def test_the_espn_schedule_leaves_an_unplayed_score_empty():
    games = json.loads((FIX / "past_season_fixes" / "espn_called_off.json").read_text(encoding="utf-8"))
    rows = {g: reshape_schedules(game).row(0, named=True) for g, game in games.items()}
    assert (rows["401235433"]["home_score"], rows["401235433"]["away_score"]) == (None, None)
    assert {rows["401013038"]["home_score"], rows["401013038"]["away_score"]} == {7, 0}
    assert reshape_schedules(games["401235433"]).schema["home_score"] == pl.Int64


def test_a_real_score_may_not_be_dropped(trees):
    old, new = _tables(trees, "cfb_schedules")
    assert F.schedules_problems(old, old) == ["3 games are still 0-0"]
    bare = new.with_columns(home_points=pl.lit(None, dtype=new.schema["home_points"]))
    assert F.schedules_problems(old, bare) == ["a game with points on the board moved"]
    moved = new.with_columns(week=pl.col("week") + 1)
    assert F.schedules_problems(old, moved) == [
        "a column other than points and winners moved"
    ]


def test_only_the_second_row_of_a_game_may_go():
    old = pl.read_parquet(FIX / "repeated_games" / "schedules_released.parquet")
    new = without_repeated_games(old)
    assert old.height - new.height == 9
    assert F.schedules_problems(old, new) == []
    # a week before the title game, and a postponed game's row: neither has a second row
    for lost in (323290026, 63840):
        assert F.schedules_problems(old, new.filter(pl.col("game_id") != lost)) == [
            f"games dropped with no other row: [{lost}]"
        ]
    # nor may a row go whose score the other row contradicts
    other = old.with_columns(
        home_points=pl.col("home_points") + (pl.col("game_id") == 401806686).cast(pl.Int64)
    )
    assert F.schedules_problems(other, new) == [
        "games dropped with no other row: [401806686]"
    ]
    assert F.schedules_problems(new, old) == ["a game appeared"]
    assert F.schedules_problems(old, pl.concat([new, new.head(1)])) == [
        "a game appeared"
    ]
    # 401079833 had a venue; 323352309 had none and may only take its other row's, Ford Field
    for game_id in (401079833, 323352309):
        renamed = new.with_columns(
            venue=pl.when(pl.col("game_id") == game_id)
            .then(pl.lit("Elsewhere"))
            .otherwise("venue")
        )
        assert F.schedules_problems(old, renamed) == [
            "a venue moved that no dropped row gave"
        ]


def _set(df: pl.DataFrame, game_id: int, **values) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col("game_id") == game_id)
        .then(pl.lit(v, dtype=df.schema[c]))
        .otherwise(pl.col(c))
        .alias(c)
        for c, v in values.items()
    )


@pytest.mark.parametrize(
    ("lost", "values"),
    [
        (401806686, {"home_points": 3, "away_points": 43}),  # the same points the other way round
        (401873412, {"status": "STATUS_CANCELED"}),
        (401873412, {"home_id": -1, "away_id": -2}),
        (401873412, {"away_id": None}),
    ],
)
def test_a_row_that_is_not_the_same_game_must_stay(lost, values):
    old = _set(pl.read_parquet(FIX / "repeated_games" / "schedules_released.parquet"), lost, **values)
    new = without_repeated_games(old)
    assert lost in set(new["game_id"])
    assert F.schedules_problems(old, new) == []
    assert F.schedules_problems(old, new.filter(pl.col("game_id") != lost)) == [
        f"games dropped with no other row: [{lost}]"
    ]


def test_an_unplayed_score_does_not_make_it_another_game():
    old = _set(
        pl.read_parquet(FIX / "repeated_games" / "schedules_released.parquet"),
        401806686,
        home_points=0,
        away_points=0,
    )
    new = without_repeated_games(without_unplayed_scores(old))
    assert 401806686 not in set(new["game_id"])
    assert F.schedules_problems(old, new) == []


def test_a_row_naming_rhodes_college_may_go_for_rhode_islands_own():
    old = pl.read_parquet(FIX / "repeated_games" / "rhode_island_released.parquet")
    new = without_repeated_games(old)
    assert F.schedules_problems(old, new) == []
    # only the misnamed rows may go: not Rhodes' own game, nor Rhode Island's row
    assert F.schedules_problems(old, new.filter(pl.col("home_team") != "Rhodes"))
    assert F.schedules_problems(old, old.filter(pl.col("home_team") != "Rhode Island"))


def test_the_check_measures_the_gap_as_the_build_does():
    # 30 hours apart, but two calendar days
    old = _set(
        _set(
            pl.read_parquet(FIX / "repeated_games" / "schedules_released.parquet"),
            401873412,
            start_date="2026-11-13T23:00:00.000Z",
        ),
        401908984,
        start_date="2026-11-15T05:00:00.000Z",
    )
    new = without_repeated_games(old)
    assert 401873412 not in set(new["game_id"])
    assert F.schedules_problems(old, new) == []


def test_only_field_goals_may_move_in_special_teams(trees):
    old, new = _tables(trees, SPECIAL)
    pbp = pl.read_parquet(F._path(trees[0], "pbp", "play_by_play", 2025))
    schedule = pl.read_parquet(F._path(trees[0], "cfb_schedules", "cfb_schedules", 2025))
    plays = fbs_plays(pbp, schedule)
    assert new["fg_att"].sum() > old["fg_att"].sum()

    def edited(**values: pl.Expr) -> list[str]:
        return F.special_teams_problems(old, new.with_columns(**values), plays)

    assert edited() == []
    assert edited(punt_rank=pl.col("punt_rank") + 1) == [
        "a column other than the field goals moved"
    ]
    assert edited(fg_att=pl.lit(0, pl.Int64))[0].endswith("teams lost field goals")
    assert edited(fg_att=pl.col("fg_att") + 50) == [
        f"{new['fg_att'].count()} teams gained more field goals than were left out"
    ]
    assert edited(fg_moe_raw=pl.col("fg_moe_raw") + 0.01)[0].endswith("another raw value")
    # building it a second time, over the corrected release, changes nothing
    assert F.special_teams_problems(new, new, plays) == []


def test_a_missing_odds_file_stops_the_rebuild(monkeypatch):
    class Gone:
        status_code = 404
        text = ""

    monkeypatch.setattr("sportsdataverse.dl_utils.download", lambda url: Gone)
    with pytest.raises(RuntimeError, match="7.json answered 404"):
        BANKED_ODDS(7)


def test_datasets_limits_the_build_and_the_upload(trees, tmp_path, monkeypatch):
    args = ["--base", str(tmp_path), "-s", "2024", "-e", "2024", "--datasets", *ODDS]
    assert F.main(["build", "--released", str(trees[0]), *args]) == 0
    assert {p.name for p in tmp_path.iterdir()} == set(ODDS)
    sent = []
    monkeypatch.setattr(F, "publish_dataset", lambda spec, *a, **k: sent.append(spec.dataset))
    assert F.main(["publish", *args]) == 0
    assert sent == list(ODDS)


def test_a_problem_fails_the_build(trees, tmp_path, monkeypatch):
    args = ["build", "--released", str(trees[0]), "--base", str(tmp_path)]
    args += ["-s", "2024", "-e", "2024", "--datasets", *OTHERS]
    assert F.main(args) == 0
    monkeypatch.setattr(F, "rosters_problems", lambda old, new: ["moved"])
    assert F.main(args) == 1


def _coach_rows() -> list[pl.DataFrame]:
    path = FIX / "past_season_fixes"
    old, new, teams = (
        pl.read_parquet(path / f"coach_{n}_2011.parquet") for n in ("released", "rebuilt", "teams")
    )
    return [old, new, teams, teams.select("pos_team_id", all_named=pl.lit(True))]


def test_only_games_that_changed_coach_may_move():
    old, new, teams, named = _coach_rows()
    assert F.coach_problems(old, new, teams, named) == []
    games = new.select("pos_team", "coach", "games").sort("pos_team", "coach").rows()
    assert ("Toledo Rockets", "Matt Campbell", 1) in games and ("Toledo Rockets", "Tim Beckman", 12) in games
    assert old.filter(pl.col("pos_team") == "Toledo Rockets").select("coach", "games").rows() == [("Matt Campbell", 13)]

    saban = pl.col("coach") == "Nick Saban"
    value = next(c for c, t in new.schema.items() if t == pl.Float64 and new.filter(saban)[c].item() is not None)
    moved = new.with_columns(pl.when(saban).then(pl.col(value) + 1).otherwise(value).alias(value))
    assert F.coach_problems(old, moved, teams, named) == ["a coach with the same games and plays has other values"]
    # a play or a game too few, or handed out twice
    for off in (-1, 1):
        plays = (pl.col("plays") + pl.when(pl.col("coach") == "Tim Kish").then(off).otherwise(0)).cast(new.schema["plays"])
        short = new.with_columns(plays=plays)
        assert F.coach_problems(old, short, teams, named) == ["plays: 1 teams' coaches do not add up to the team"]
    assert F.coach_problems(old, new.filter(~saban), teams, named)[0].startswith("teams lost")
    assert F.coach_problems(old, pl.concat([new, new.filter(saban)]), teams, named) == ["a coach has two rows for one team"]


def test_the_workflow_downloads_every_table_the_build_reads():
    text = WORKFLOW.read_text(encoding="utf-8")
    tags = {s.tag for s in F.SPECS.values()}
    tags |= {"espn_cfb_player_box", "espn_cfb_adv_team", "espn_cfb_pbp", "espn_cfb_team_tendencies"}
    assert [t for t in sorted(tags) if t not in text] == []


@pytest.mark.parametrize("dataset", F.REBUILDS)
def test_the_workflow_keeps_a_copy_of_every_dataset_it_replaces(dataset):
    # the step fails when it finds nothing, so a dataset missing here can't be rebuilt alone
    assert f"${{{{ runner.temp }}}}/before/{dataset}\n" in WORKFLOW.read_text()


def test_a_released_game_the_schedule_lacks_stops_the_coach_rebuild():
    plays = pl.DataFrame({"game_id": [1, 1, 2, 3]})
    assert F.unlisted_games(plays, pl.DataFrame({"game_id": ["1", "2", "3", "4"]})) == []
    assert F.unlisted_games(plays, pl.DataFrame({"game_id": [1, 3]})) == ["1 released games are not in the schedule master: [2]"]
