"""Paper Index per game (stage 67) and the luck columns on team_summaries / _weekly.

Real rows only: tests/fixtures/paper_index/README.md has the provenance and the
hand numbers behind every literal here. Nothing in this module can publish or
reach the network; both are stubbed to fail for every test.
"""

from __future__ import annotations

import hashlib
import json
import math
import socket
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sportsdataverse.analytics import paper_index as t1

import cfb_data_build.paper_index as producer
import cfb_data_build.summaries_build as sb
from cfb_data_build import league_averages
from cfb_data_build.cli import DERIVED
from cfb_data_build.config import PKG_FUNCTION, SUMMARIES_REGISTRY
from cfb_data_build.derived import BUILDERS, SPECS, build_derived
from cfb_data_build.paper_index import (
    BRIER_CEILING,
    FINAL_SCORES,
    GATED_SPANS,
    LUCK_COLUMNS,
    OUTPUT_SCHEMA,
    attach_luck,
    build_paper_index_games,
    lineage,
    paper_index_games_table,
    paper_index_span,
    season_accuracy,
)
from cfb_data_build.pin_guard import installed_commit
from cfb_data_build.publish import RELEASE_NOTES
from cfb_model_build.cfb_higher_models import data as hm_data
from cfb_model_build.cfb_higher_models.train_game import (
    FAMILIES,
    LEAN_FAMILIES,
    family_of,
    lean_features,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "paper_index"
ASU, OKST, UCF, TEXAS, TTU = 9, 197, 2116, 251, 2641
TOLEDO, NORFOLK = 2649, 2450
#: Arizona State 2024: at Oklahoma State (week 10), UCF (week 11), Peach Bowl vs Texas
WK10, WK11, BOWL = 401636915, 401636917, 401677182
#: Texas Tech at Oklahoma State, week 13: a 56-48 road win on a 0.17 share
WK13 = 401636934
#: Toledo 2021: Norfolk State (11 and 18 snaps in the feed), at Notre Dame
UNDER_FLOOR, AT_ND = 401309543, 401282705
#: Arizona State's share in each of its three games (README, "hand numbers")
P_WK10, P_WK11, P_BOWL = 0.6810774289333384, 0.14429761531697294, 0.11293202841086192
#: Texas Tech's share in its one game
P_TTU = 0.16783202934365457
#: Game on Paper's own module on the same rows: Oklahoma State's home share
GOP_HOME_SHARE = {WK10: 0.3189225710666615, WK13: 0.8321679706563448}
#: Toledo's share at Notre Dame, a 29-32 loss
P_AT_ND = 0.6035737065562536


@pytest.fixture(autouse=True)
def _no_publish_no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a paper-index test reached a publish path or the network")

    monkeypatch.setattr("cfb_data_build.publish.publish_dataset", refuse)
    monkeypatch.setattr(sb, "publish_dataset", refuse)
    monkeypatch.setattr("cfb_data_build.publish._gh_runner", refuse)
    monkeypatch.setattr("cfb_data_build.publish.gh_retry", refuse)
    monkeypatch.setattr(socket, "socket", refuse)


@pytest.fixture
def four_games_as_a_season(monkeypatch):
    """Let the four-game slice through the season accuracy gate, for tests of what comes after it."""
    monkeypatch.setattr(producer, "BRIER_CEILING", 1.0)


def _pbp(season: int | None = None) -> pl.DataFrame:
    pbp = pl.read_parquet(FIX / "play_by_play_slice.parquet")
    return pbp if season is None else pbp.filter(pl.col("season") == season)


def _schedule() -> pl.DataFrame:
    return pl.read_parquet(FIX / "cfb_schedules_2024_slice.parquet")


@pytest.fixture(scope="module")
def games() -> pl.DataFrame:
    return paper_index_games_table(_pbp())


def _g24(games: pl.DataFrame) -> pl.DataFrame:
    return games.filter(pl.col("season") == 2024)


def _teams(*ids: int) -> pl.DataFrame:
    """A ``team_summaries``-shaped frame: text ``team_id``, one real-looking metric."""
    n = len(ids)
    return pl.DataFrame(
        {
            "team_id": [str(i) for i in ids],
            "season": [2024] * n,
            "EPAplay_off": [0.1 * (i + 1) for i in range(n)],
            "EPAplay_off_rank": [float(n - i) for i in range(n)],
        }
    )


def _row(df: pl.DataFrame, team: int) -> dict:
    rows = df.filter(pl.col("team_id") == str(team)).to_dicts()
    assert len(rows) == 1, rows
    return rows[0]


# --- the per-game table -------------------------------------------------------


def test_rows_are_sdv_pys_unchanged_plus_the_span(games):
    assert games.schema == pl.Schema(OUTPUT_SCHEMA)
    assert list(OUTPUT_SCHEMA) == [
        "game_id",
        "team_id",
        *t1.GAMES_SCHEMA,
        "paper_index_span",
    ]
    direct = t1.paper_index_games(_pbp().select(t1.PBP_COLUMNS), "cfb")
    assert_frame_equal(games.drop("paper_index_span"), direct)
    assert games.schema["game_id"] == games.schema["team_id"] == pl.Int64
    assert games.select("game_id", "team_id").is_duplicated().sum() == 0
    spans = dict(games.select("season", "paper_index_span").unique().iter_rows())
    assert spans == {2021: "train", 2024: "holdout"}


def test_the_winner_is_the_final_scores_not_the_last_plays():
    """ACC-2026-0624: ESPN's last play can carry an older score, or a level one."""
    late = pl.read_parquet(FIX / "final_score_slice.parquet")
    final = {282852084: 2711, 401416568: 2006, 401643846: 276}
    fixed = paper_index_games_table(late)
    winners = dict(fixed.filter("won").select("game_id", "team_id").iter_rows())
    assert winners == final

    # on the last play's score two games credit the loser and the level one is dropped
    running = paper_index_games_table(late.drop(*FINAL_SCORES.values()))
    assert dict(running.filter("won").select("game_id", "team_id").iter_rows()) == {
        282852084: 2084,
        401643846: 256,
    }
    # only the winner moves: the shares are the same, up to the order polars sums floats in
    both = fixed.join(running, on=["game_id", "team_id"], suffix="_running")
    assert both["paper_share"].to_list() == pytest.approx(both["paper_share_running"].to_list(), rel=1e-12)


def test_each_games_shares_sum_to_one_and_deserved_wins_sum_to_games(games):
    per_game = games.group_by("game_id").agg(
        sides=pl.len(), share=pl.col("paper_share").sum(), winners=pl.col("won").sum()
    )
    assert per_game["sides"].to_list() == [2] * 5
    assert per_game["winners"].to_list() == [1] * 5
    assert per_game["share"].to_list() == pytest.approx([1.0] * 5, abs=1e-12)
    rollup = t1.deserved_wins(games)
    assert rollup["deserved_wins"].sum() == pytest.approx(5.0, abs=1e-12)
    assert rollup["deserved_wins"].sum() == pytest.approx(games["game_id"].n_unique())


@pytest.mark.parametrize(("game", "away", "share"), [(WK10, ASU, P_WK10), (WK13, TTU, P_TTU)])
def test_the_reused_oracle_games_match_game_on_paper(games, game, away, share):
    row = games.filter((pl.col("game_id") == game) & (pl.col("team_id") == away))
    assert row["paper_share"].item() == pytest.approx(1 - GOP_HOME_SHARE[game], abs=1e-12)
    assert row["paper_share"].item() == pytest.approx(share, abs=1e-12)
    assert row["won"].item() is True


def test_a_game_under_the_snap_floor_is_in_neither_table(games, monkeypatch):
    pbp = _pbp()
    is_snap = pl.col("scrimmage_play") == True  # noqa: E712
    snaps = dict(
        pbp.filter((pl.col("game_id") == UNDER_FLOOR) & is_snap)
        .group_by("pos_team_id")
        .len()
        .iter_rows()
    )
    assert snaps == {TOLEDO: 11, NORFOLK: 18}
    assert max(snaps.values()) < t1.MIN_PLAYS_PER_TEAM
    assert UNDER_FLOOR not in games["game_id"].to_list()
    assert NORFOLK not in games["team_id"].to_list()

    toledo = _row(
        attach_luck(_teams(TOLEDO), games.filter(pl.col("season") == 2021), 2021),
        TOLEDO,
    )
    # one game counted (the loss at Notre Dame); the 49-10 win is not a win here
    assert toledo["paper_index_games_n"] == 1
    assert toledo["deserved_wins"] == pytest.approx(P_AT_ND, abs=1e-12)
    assert toledo["luck_wins"] == pytest.approx(0 - P_AT_ND, abs=1e-12)
    # the published wins follow the counted games, not the schedule: 0, though Toledo won 49-10
    assert toledo["paper_index_wins"] == 0

    # the floor is what drops it: lower the floor and the same rows are scored
    monkeypatch.setattr(t1, "MIN_PLAYS_PER_TEAM", 11)
    assert UNDER_FLOOR in paper_index_games_table(pbp)["game_id"].to_list()


# --- the season roll-up on team_summaries -------------------------------------


def test_luck_wins_is_wins_minus_deserved_on_a_three_game_team(games):
    # the record from the schedule, not from the code under test: W 42-21, W 35-31, L 31-39
    sched = _schedule().filter((pl.col("home_id") == ASU) | (pl.col("away_id") == ASU))
    at_home = pl.col("home_id") == ASU
    asu_pts = pl.when(at_home).then(pl.col("home_points")).otherwise(pl.col("away_points"))
    opp_pts = pl.when(at_home).then(pl.col("away_points")).otherwise(pl.col("home_points"))
    wins = sched.select((asu_pts > opp_pts).sum()).item()
    assert wins == 2 and sched.height == 3

    team = _teams(ASU, OKST, UCF, TEXAS, TTU, 9999)
    out = attach_luck(team, _g24(games), 2024)
    assert out.columns == [*team.columns, *LUCK_COLUMNS]
    # appended last: the seven columns #138 published keep their positions
    assert LUCK_COLUMNS == (
        "deserved_wins", "luck_wins", "luck_z", "luck_wins_rank", "luck_z_rank",
        "paper_index_games_n", "paper_index_span", "paper_index_wins",
    )
    assert out.schema["team_id"] == pl.Utf8
    assert out.schema["paper_index_games_n"] == pl.Int64
    assert out.schema["paper_index_wins"] == pl.Int64
    assert_frame_equal(out.select(team.columns), team)

    deserved = P_WK10 + P_WK11 + P_BOWL
    variance = sum(p * (1 - p) for p in (P_WK10, P_WK11, P_BOWL))
    asu = _row(out, ASU)
    assert asu["paper_index_games_n"] == 3
    # the published win count is the schedule's record over those three games
    assert asu["paper_index_wins"] == wins
    assert asu["deserved_wins"] == pytest.approx(deserved, abs=1e-12)
    assert asu["deserved_wins"] == pytest.approx(0.9383070726611733, abs=1e-12)
    assert asu["luck_wins"] == pytest.approx(wins - deserved, abs=1e-12)
    assert asu["luck_z"] == pytest.approx((wins - deserved) / math.sqrt(variance), abs=1e-12)
    assert asu["paper_index_span"] == "holdout"

    # a team with no scored game: a zero count, null luck, no rank, the same label
    none = _row(out, 9999)
    assert none["paper_index_games_n"] == 0
    assert none["paper_index_wins"] == 0
    assert [none[c] for c in LUCK_COLUMNS[:5]] == [None] * 5
    assert none["paper_index_span"] == "holdout"


def test_published_wins_are_deserved_plus_luck_on_every_row(games):
    """The invariant a consumer can rely on instead of adding two float columns.

    sdv-py defines ``luck_wins = wins - deserved_wins``, so the sum catches a wrong source
    column or a misaligned join; the bound catches wins drawn from outside the counted games.
    """
    out = attach_luck(_teams(ASU, OKST, UCF, TEXAS, TTU, 9999), _g24(games), 2024)
    scored = out.filter(pl.col("paper_index_games_n") > 0)
    assert scored.height == 5  # not vacuous: every fixture team but 9999 scored a game
    for r in scored.iter_rows(named=True):
        assert r["paper_index_wins"] == pytest.approx(r["deserved_wins"] + r["luck_wins"], abs=1e-9), r["team_id"]
        assert 0 <= r["paper_index_wins"] <= r["paper_index_games_n"], r["team_id"]


def test_each_rank_follows_its_own_metric(games):
    """The two orders differ on these rows, so a rank cut from the wrong column shows.

    Texas Tech's one win on a 0.17 share is fewer wins of luck than Arizona
    State's three games (0.83 vs 1.06) but more standard deviations (2.23 vs
    1.60). At the bottom Oklahoma State's two losses outweigh UCF's one in wins
    (-1.15 vs -0.86) and not in standard deviations (-1.93 vs -2.44).
    """
    out = attach_luck(_teams(ASU, OKST, UCF, TEXAS, TTU, 9999), _g24(games), 2024)
    by_team = {int(r["team_id"]): r for r in out.to_dicts()}
    ranked = (ASU, OKST, UCF, TEXAS, TTU)

    def order(col: str) -> list[int]:
        return [t for t in sorted(ranked, key=lambda t: by_team[t][col])]

    def by_value(col: str) -> list[int]:
        return [t for t in sorted(ranked, key=lambda t: -by_team[t][col])]

    assert by_value("luck_wins") == [ASU, TTU, TEXAS, UCF, OKST]
    assert by_value("luck_z") == [TTU, ASU, TEXAS, OKST, UCF]
    assert by_team[TTU]["luck_wins"] == pytest.approx(1 - P_TTU, abs=1e-12)
    assert by_team[TTU]["luck_z"] == pytest.approx(math.sqrt((1 - P_TTU) / P_TTU), abs=1e-12)

    # rank 1 = the luckiest, each rank in its own metric's order, 1..5, no ties
    assert order("luck_wins_rank") == by_value("luck_wins")
    assert order("luck_z_rank") == by_value("luck_z")
    assert order("luck_wins_rank") != order("luck_z_rank")
    for col in ("luck_wins_rank", "luck_z_rank"):
        assert sorted(by_team[t][col] for t in ranked) == [1, 2, 3, 4, 5]
        assert by_team[9999][col] is None


def test_another_seasons_games_are_refused(games):
    with pytest.raises(ValueError, match="other seasons"):
        attach_luck(_teams(ASU), games, 2024)


def test_a_full_season_where_no_team_matches_raises(games):
    """A left join and a zero fill would publish an id drift as zero counts and null luck."""
    g24 = _g24(games)
    drifted = _teams(ASU, OKST, UCF).with_columns(pl.col("team_id") + ".0")
    with pytest.raises(ValueError, match="none of the 3 team_summaries rows matched"):
        attach_luck(drifted, g24, 2024)
    with pytest.raises(ValueError, match="none of the 2 team_summaries rows matched"):
        attach_luck(_teams(9998, 9999), g24, 2024)

    # a weekly snapshot may be empty this early: zero counts, null luck, no raise
    early = attach_luck(_teams(9998, 9999), g24, 2024, through_week=1)
    assert early["paper_index_games_n"].to_list() == [0, 0]
    assert early["luck_wins"].null_count() == 2
    # one matched team is enough for a season; an empty team table is not this error
    assert attach_luck(_teams(ASU, 9999), g24, 2024)["luck_wins"].count() == 1
    assert attach_luck(_teams(ASU).head(0), g24, 2024).height == 0


def test_span_comes_from_the_sdv_py_fit_constants(monkeypatch):
    assert {s: paper_index_span(s) for s in (2015, 2020, 2024, 2026)} == {
        2015: "out_of_span",
        2020: "train",
        2024: "holdout",
        2026: "out_of_span",
    }
    assert [paper_index_span(s) for s in (2016, 2023, 2025)] == ["train", "train", "holdout"]
    # imported, not copied: move the sdv-py train span and the label moves with it
    monkeypatch.setitem(t1.TRAIN_SEASONS, "cfb", (2016, 2024))
    assert paper_index_span(2024) == "train"


def test_ids_stay_int64_and_a_float_or_text_id_raises(games):
    pbp = _pbp(2024)
    for col in ("game_id", "pos_team_id", "homeTeamId", "awayTeamId"):
        for bad in (pl.Float64, pl.Utf8):
            with pytest.raises(TypeError, match=col):
                paper_index_games_table(pbp.with_columns(pl.col(col).cast(bad)))
    g24 = _g24(games)
    with pytest.raises(TypeError, match="never a float"):
        attach_luck(_teams(ASU).with_columns(pl.col("team_id").cast(pl.Float64)), g24, 2024)
    with pytest.raises(TypeError, match="never a float"):
        attach_luck(_teams(ASU), g24.with_columns(pl.col("team_id").cast(pl.Float64)), 2024)
    # an integer team table joins too, with no cast through text
    as_int = attach_luck(_teams(ASU).with_columns(pl.col("team_id").cast(pl.Int64)), g24, 2024)
    assert as_int["paper_index_games_n"].item() == 3


# --- the weekly snapshot contract ---------------------------------------------


def _summaries(
    monkeypatch,
    tmp_path,
    through_week: int | None,
    schedule: pl.DataFrame | None = None,
    pbp: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """``team_summaries`` as ``build_summaries_season`` writes it for one snapshot.

    The play-side builder is faked (it needs ~60 pbp columns and a full slate);
    the per-game shares, the snapshot filter and the luck roll-up are the real ones.
    """
    seen: dict = {}

    # pass_breakups: the box-score passes defended the builder now takes (E7)
    def fake_build(plays, _season, *, through_week=None, rosters=None, pass_breakups=None):
        seen["play_games"] = set(plays["game_id"].to_list())
        return {k: None for k in SUMMARIES_REGISTRY} | {
            "team_summaries": _teams(ASU, OKST, UCF, TEXAS)
        }

    def spy_attach(team, shares, season, **kwargs):
        seen["share_games"] = set(shares["game_id"].cast(pl.Utf8).to_list())
        seen["attach_kwargs"] = kwargs
        return attach_luck(team, shares, season, **kwargs)

    monkeypatch.setattr(
        sb,
        "prepare_plays_input",
        lambda p, _s, _season: p.select(pl.col("game_id").cast(pl.Utf8)),
    )
    monkeypatch.setattr(sb, "build_team_summaries", fake_build)
    monkeypatch.setattr(sb, "attach_luck", spy_attach)
    monkeypatch.setattr(
        sb, "write_dataset", lambda df, dataset, *a, **k: seen.__setitem__(dataset, df)
    )
    sb.build_summaries_season(
        2024,
        through_week=through_week,
        base=str(tmp_path),
        pbp=_pbp(2024) if pbp is None else pbp,
        schedule=_schedule() if schedule is None else schedule,
        rosters=pl.DataFrame(),
        player_box=pl.DataFrame(),  # no box: keeps the stub offline (E7 loader)
    )
    # the plays and the shares were cut by the same games
    assert seen["share_games"] == seen["play_games"]
    # the luck roll-up knows whether it is a snapshot (the no-match guard reads it)
    assert seen["attach_kwargs"] == {"through_week": through_week}
    return seen["team_summaries"]


def test_weekly_snapshot_is_inclusive_and_never_holds_the_bowl(
    four_games_as_a_season, monkeypatch, tmp_path
):
    def snap(week, team=ASU):
        return _row(_summaries(monkeypatch, tmp_path, week), team)

    # through_week = W holds the week-W game: INCLUSIVE, unlike cfb_ratings_weekly
    w11 = snap(11)
    assert w11["paper_index_games_n"] == 2
    assert w11["deserved_wins"] == pytest.approx(P_WK10 + P_WK11, abs=1e-12)
    assert w11["luck_wins"] == pytest.approx(2 - (P_WK10 + P_WK11), abs=1e-12)
    assert w11["paper_index_wins"] == 2
    # ...and W - 1 does not
    w10 = snap(10)
    assert w10["paper_index_games_n"] == 1
    assert w10["paper_index_wins"] == 1
    assert w10["deserved_wins"] == pytest.approx(P_WK10, abs=1e-12)
    assert snap(11, UCF)["paper_index_games_n"] == 1
    assert snap(10, UCF)["paper_index_games_n"] == 0
    assert snap(13, OKST)["paper_index_games_n"] == 2
    assert snap(12, OKST)["paper_index_games_n"] == 1
    w9 = snap(9)
    assert w9["paper_index_games_n"] == 0 and w9["deserved_wins"] is None
    assert w9["paper_index_wins"] == 0

    # the Peach Bowl is postseason week 1: in the season table, in no snapshot
    season = snap(None)
    assert season["paper_index_games_n"] == 3
    assert season["paper_index_wins"] == 2  # W, W, then the bowl loss
    assert season["deserved_wins"] == pytest.approx(P_WK10 + P_WK11 + P_BOWL, abs=1e-12)
    assert snap(None, TEXAS)["paper_index_games_n"] == 1
    for week in range(1, 17):
        assert snap(week)["paper_index_games_n"] == (week >= 10) + (week >= 11), week
        assert snap(week, TEXAS)["paper_index_games_n"] == 0, week


def test_a_float_schedule_id_is_refused_not_cast(four_games_as_a_season, monkeypatch, tmp_path):
    """A float id cast to text reads "401636915.0" and matches no play: an empty snapshot."""
    floats = _schedule().with_columns(pl.col("game_id").cast(pl.Float64))
    with pytest.raises(TypeError, match="schedule game_id is Float64"):
        _summaries(monkeypatch, tmp_path, 11, schedule=floats)
    # text ids are an integer parse away, and cut the same games
    as_text = _schedule().with_columns(pl.col("game_id").cast(pl.Utf8))
    row = _row(_summaries(monkeypatch, tmp_path, 11, schedule=as_text), ASU)
    assert row["paper_index_games_n"] == 2


# --- leakage: no pattern-built list may take the outcome columns ---------------


def _weekly_like(games: pl.DataFrame) -> pl.DataFrame:
    """A ``team_summaries_weekly``-shaped frame carrying the real luck columns."""
    team = _teams(ASU, OKST, UCF, TEXAS)
    out = attach_luck(team, _g24(games), 2024)
    # the producer's list is everything attach_luck adds: a new column must join it
    assert [c for c in out.columns if c not in team.columns] == list(LUCK_COLUMNS)
    return out.with_columns(through_week=pl.lit(11, dtype=pl.Int32))


@pytest.mark.parametrize("keep_ranks", [False, True])
def test_no_luck_column_can_be_a_model_feature(games, monkeypatch, keep_ranks):
    weekly = _weekly_like(games)
    feats = hm_data.feature_columns(weekly, keep_ranks=keep_ranks)
    assert "EPAplay_off" in feats  # not vacuous: a real feature still passes
    assert ("EPAplay_off_rank" in feats) is keep_ranks
    assert not set(feats) & set(LUCK_COLUMNS)

    # the named exclusion is what keeps them out: without it they walk in
    monkeypatch.setattr(hm_data, "OUTCOME_FRAGMENTS", ())
    leaked = set(hm_data.feature_columns(weekly, keep_ranks=keep_ranks)) & set(LUCK_COLUMNS)
    expected = {"deserved_wins", "luck_wins", "luck_z", "paper_index_games_n", "paper_index_wins"}
    if keep_ranks:
        expected |= {"luck_wins_rank", "luck_z_rank"}
    assert leaked == expected


#: names a later change could derive from the luck columns (a cohort percentile if
#: luck were ever attached before the conference percentiles, a plain percentile,
#: a per-side split); none exists today
_DERIVED_NAMES = (
    "luck_z_conf_pct",
    "luck_wins_conf_pct",
    "deserved_wins_pct",
    "deserved_wins_rank",
    "luck_z_off",
    "paper_index_games_n_def",
)


@pytest.mark.parametrize("keep_ranks", [False, True])
def test_a_column_derived_from_a_luck_column_cannot_be_a_feature(keep_ranks):
    real = ("EPAplay_off", "turnover_luck_off", "turnover_luck")  # "luck" alone is not the rule
    frame = pl.DataFrame({c: [0.5, 1.5] for c in (*real, *_DERIVED_NAMES)})
    feats = hm_data.feature_columns(frame, keep_ranks=keep_ranks)
    assert feats == list(real)
    assert all(hm_data.is_outcome_derived(c) for c in (*LUCK_COLUMNS, *_DERIVED_NAMES))
    assert not any(hm_data.is_outcome_derived(c) for c in real)


def test_luck_columns_are_never_in_the_lean_model_set():
    # one tuple serves the feature exclusion and the family, so they cannot drift
    assert FAMILIES["outcome"] is hm_data.OUTCOME_FRAGMENTS
    diffs = [f"{c}_diff" for c in (*LUCK_COLUMNS, *_DERIVED_NAMES)]
    assert {family_of(d) for d in diffs} == {"outcome"}
    assert "outcome" not in LEAN_FAMILIES
    assert lean_features(diffs) == []


def test_league_averages_never_average_the_luck_columns(games):
    # league_averages reads the season table, which has no through_week
    weekly = _weekly_like(games).drop("through_week")
    metrics = league_averages.metric_columns(weekly)
    assert "EPAplay_off" in metrics
    assert not set(metrics) & set(LUCK_COLUMNS)
    out = league_averages.summarize(
        weekly, season=2024, level="all", entity="team", category="team_summaries"
    )
    assert out["metric"].to_list() == ["EPAplay_off"]
    # the count sits with the counts, by name and not only by its _n suffix
    assert "paper_index_games_n" in league_averages._NOT_METRICS
    assert "paper_index_wins" in league_averages._NOT_METRICS


# --- stage 67 wiring ----------------------------------------------------------


def _tree(root: Path, pbp: pl.DataFrame, season: int = 2024) -> str:
    """A ``base`` holding ``pbp`` where stage 67 reads it."""
    pbp_dir = root / "pbp" / "parquet"
    pbp_dir.mkdir(parents=True)
    pbp.write_parquet(pbp_dir / f"play_by_play_{season}.parquet")
    return str(root)


def test_stage_67_builds_from_the_tree_and_is_registered(games, four_games_as_a_season, tmp_path):
    spec = SPECS["paper_index_games"]
    assert (spec.dataset, spec.stem, spec.tag) == (
        "paper_index_games",
        "cfb_paper_index_games",
        "cfb_paper_index_games",
    )
    assert "paper_index_games" in DERIVED and "paper_index_games" in BUILDERS
    assert spec.tag in PKG_FUNCTION
    # the M-LUCK honesty rule is in the release note, with the sdv-py years
    note = RELEASE_NOTES[spec.tag]
    assert "`train` for 2016-2023" in note and "in-sample" in note
    assert "`holdout` for 2024-2025" in note and "not fully clean" in note

    base = _tree(tmp_path, _pbp(2024))
    built = build_paper_index_games(2024, base=base)
    assert_frame_equal(built, _g24(games))

    missing = build_paper_index_games(2023, base=base)
    assert missing.height == 0 and missing.schema == pl.Schema(OUTPUT_SCHEMA)

    # the stage driver writes it under the dataset's own directory, and does not publish
    assert build_derived("paper_index_games", 2024, 2024, base=base) == []
    written = pl.read_parquet(
        tmp_path / "paper_index_games" / "parquet" / "cfb_paper_index_games_2024.parquet"
    )
    assert_frame_equal(written, built)


def test_both_producers_fail_when_games_are_lost_to_the_feed(monkeypatch, tmp_path):
    """sdv-py only warns under its 98% keep-floor; a published season must not shrink quietly."""
    # one of the four 2024 games loses its drive ids, so its inputs cannot be computed
    lost = pl.when(pl.col("game_id") == WK11).then(None).otherwise(pl.col("drive.id"))
    degraded = _pbp(2024).with_columns(lost.alias("drive.id"))

    # the library call on its own: a warning, and the game is simply gone
    with pytest.warns(UserWarning, match="inputs computable for 3 of 4"):
        quiet = paper_index_games_table(degraded)
    assert quiet["game_id"].n_unique() == 3

    base = _tree(tmp_path, degraded)
    with pytest.raises(ValueError, match="paper_index_games 2024: .*computable for 3 of 4"):
        build_paper_index_games(2024, base=base)
    # through the stage driver: a recorded failure and nothing written
    assert build_derived("paper_index_games", 2024, 2024, base=base) == [(2024, "ValueError")]
    assert not (tmp_path / "paper_index_games").exists()
    # the summaries build used to drop the game from deserved wins without a word
    with pytest.raises(ValueError, match="paper_index_games 2024: .*computable for 3 of 4"):
        _summaries(monkeypatch, tmp_path, None, pbp=degraded)


def test_season_accuracy_is_the_brier_of_the_published_rows(games):
    got = {r["season"]: r for r in season_accuracy(games).iter_rows(named=True)}
    # by hand from one row a game: the two teams' rows carry the same squared error
    asu = games.filter((pl.col("season") == 2024) & (pl.col("team_id") == ASU))
    ttu = games.filter(pl.col("team_id") == TTU)
    one_a_game = pl.concat([asu, ttu])
    assert one_a_game["game_id"].to_list() == [WK10, WK11, BOWL, WK13]
    by_hand = ((1 - P_WK10) ** 2 + (1 - P_WK11) ** 2 + P_BOWL**2 + (1 - P_TTU) ** 2) / 4
    assert one_a_game["won"].cast(pl.Int8).to_list() == [1, 1, 0, 1]
    assert got[2024]["games"] == 4
    assert got[2024]["brier"] == pytest.approx(by_hand, abs=1e-12)
    assert got[2021]["brier"] == pytest.approx(P_AT_ND**2, abs=1e-12)
    assert (got[2024]["span"], got[2021]["span"]) == ("holdout", "train")


def test_both_producers_refuse_a_fitted_season_over_the_bar(monkeypatch, tmp_path):
    # the slice holds upsets, so as a "season" its Brier is 0.38
    base = _tree(tmp_path, _pbp(2024))
    refusal = r"2024: Brier 0\.3848 over 4 games is not under 0\.09"
    with pytest.raises(ValueError, match=refusal):
        build_paper_index_games(2024, base=base)
    # through the stage driver: a recorded failure and nothing written
    assert build_derived("paper_index_games", 2024, 2024, base=base) == [(2024, "ValueError")]
    assert not (tmp_path / "paper_index_games").exists()
    # the summaries build, for the season and for a weekly snapshot of it
    for through_week in (None, 11):
        with pytest.raises(ValueError, match=refusal):
            _summaries(monkeypatch, tmp_path, through_week)


def test_a_season_the_fit_never_saw_is_measured_not_gated(tmp_path):
    # the same four games filed under 2013, one of the six seasons over the bar
    pbp = _pbp(2024).with_columns(season=pl.lit(2013, dtype=_pbp().schema["season"]))
    built = build_paper_index_games(2013, base=_tree(tmp_path, pbp, season=2013))
    assert season_accuracy(built).row(0, named=True) | {"brier": None} == {
        "season": 2013,
        "games": 4,
        "brier": None,
        "span": "out_of_span",
        "under_ceiling": False,
    }


def test_the_committed_accuracy_file_is_these_weights_and_passes_the_gate():
    got = pl.read_csv(Path(__file__).resolve().parents[2] / "models" / "paper_index" / "accuracy.csv")
    # red after a weights bump until tools/paper_index_accuracy.py is rerun
    assert set(got["paper_index_weights_sha256"]) == {lineage()["paper_index_weights_sha256"]}
    assert got["season"].to_list() == list(range(2004, 2004 + got.height))
    assert got["span"].to_list() == [paper_index_span(s) for s in got["season"]]
    assert (got["under_ceiling"] == (got["brier"] < BRIER_CEILING)).all()
    assert got.filter(pl.col("span").is_in(GATED_SPANS))["under_ceiling"].all()


def test_each_parquet_names_the_weights_that_scored_it(four_games_as_a_season, tmp_path):
    assert build_derived("paper_index_games", 2024, 2024, base=_tree(tmp_path, _pbp(2024))) == []
    written = tmp_path / "paper_index_games" / "parquet" / "cfb_paper_index_games_2024.parquet"
    metadata = pl.read_parquet_metadata(written)
    weights = json.dumps(t1.WEIGHTS["cfb"], sort_keys=True).encode()
    assert metadata["paper_index_weights_sha256"] == hashlib.sha256(weights).hexdigest()
    assert metadata["sportsdataverse_commit"] == (installed_commit() or "unknown")


def test_publish_imports_on_an_sdv_py_without_paper_index(monkeypatch):
    # A build that started before the sdv-py pin moved keeps its old venv, and its
    # later publish steps (coach_careers, after the end-of-run rebase) import this
    # module. It must import there, and name the fit years where sdv-py has them.
    import importlib
    import sys

    import cfb_data_build.publish as publish

    key = "cfb_paper_index_games"
    assert "2016-2023" in publish.RELEASE_NOTES[key]
    monkeypatch.setitem(sys.modules, "sportsdataverse.analytics.paper_index", None)  # import -> ImportError
    try:
        old = importlib.reload(publish)
        assert "2016-2023" not in old.RELEASE_NOTES[key]
        assert "sportsdataverse.analytics.paper_index" in old.RELEASE_NOTES[key]
    finally:
        monkeypatch.undo()
        importlib.reload(publish)
    assert "2016-2023" in publish.RELEASE_NOTES[key]
