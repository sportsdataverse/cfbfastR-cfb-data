"""The guard in front of a team-summaries history republish (ACC-2026-0625), on real rows.

Fixtures (``fixtures/acc0625_*``), cut 2026-12-24:

* ``acc0625_team_summaries_2022_released.parquet``: all 131 teams of ``espn_cfb_team_summaries``
  ``cfb_team_summaries_2022`` (asset updated 2026-12-15T03:17Z), the points columns and a few others. Florida State
  is filed under the SEC and LSU under the ACC.
* ``acc0625_team_summaries_2022_rebuilt.parquet``: the same columns, built from the released
  play-by-play by this repo at 0889f83a.
* ``acc0625_schedule_2022.parquet``: the two teams' games in ``cfb_schedules_2022``.
* ``acc0625_weekly_2020_wk14_{released,rebuilt}.parquet``: week 14 of the 2020 weekly table (all teams, the
  strength-of-schedule and points columns), released and rebuilt from the released play-by-play at c525c852.
  Oklahoma and West Virginia are level on ``def_strength_faced``: 5e-17 apart in one file, equal in the other.
* ``acc0624_team_summaries_2013_{released,rebuilt}.parquet``: all 125 teams of ``cfb_team_summaries_2013`` as released
  on 2026-12-25, the points and deserved-win columns, and the same with the deserved-win columns attached from the
  2013 Paper Index games rebuilt on final scores. UAB (5) loses a win it never had, and five games are new.
* ``acc0624_weekly_2020_{released,rebuilt}.parquet``: weeks 6, 7, 14 and 15 of the 2020 weekly table, the week-14
  pair's columns and ``off_strength_faced``'s, as released on 2026-12-25T03:19Z (already on the best rank of a tie) and rebuilt at eb2d916.
  Six ranks of level Big 12 teams swap; other ties are exact in both files and hold still.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from cfb_data_build.summaries_republish import (
    SPECS,
    _released_schedule,
    average_problems,
    compare,
    wrong_conferences,
)

_FIX = Path(__file__).parent / "fixtures"
FSU, LSU = 52, 99


def _read(name: str) -> pl.DataFrame:
    return pl.read_parquet(_FIX / f"acc0625_{name}.parquet")


@pytest.fixture
def released() -> pl.DataFrame:
    return _read("team_summaries_2022_released")


@pytest.fixture
def rebuilt() -> pl.DataFrame:
    return _read("team_summaries_2022_rebuilt")


def test_the_real_rebuild_moves_only_what_the_fixes_explain(released, rebuilt):
    counts, problems = compare("team_summaries", released, rebuilt)
    assert problems == []
    assert counts["conference"] == 2
    assert set(counts) == {
        "conference",
        "conference percentile",
        "tied rank",
        "points per drive",
    }


def test_a_moved_metric_stops_the_upload(released, rebuilt):
    moved = rebuilt.with_columns(
        EPAplay_off=pl.when(pl.col("team_id") == FSU)
        .then(pl.col("EPAplay_off") + 0.001)
        .otherwise(pl.col("EPAplay_off"))
    )
    assert compare("team_summaries", released, moved)[1] == [
        "EPAplay_off: 1 rows moved"
    ]


def test_a_value_that_went_missing_stops_the_upload(released, rebuilt):
    gone = rebuilt.with_columns(
        EPAplay_off=pl.when(pl.col("team_id") != FSU).then(pl.col("EPAplay_off"))
    )
    assert "EPAplay_off: 1 rows moved" in compare("team_summaries", released, gone)[1]


def test_a_rank_that_moved_for_another_reason_stops_the_upload(released, rebuilt):
    swapped = rebuilt.with_columns(
        turnovers_off_rank=pl.when(pl.col("team_id") == FSU)
        .then(pl.col("turnovers_off_rank") + 1)
        .otherwise(pl.col("turnovers_off_rank"))
    )
    problems = compare("team_summaries", released, swapped)[1]
    assert len(problems) == 1 and problems[0].startswith("turnovers_off_rank:")


def test_conference_percentiles_may_move_only_with_a_conference(released, rebuilt):
    same_labels = (
        rebuilt.drop("conference")
        .join(released.select("team_id", "conference"), on="team_id")
        .select(rebuilt.columns)
    )
    problems = compare("team_summaries", released, same_labels)[1]
    assert any(p.startswith("EPAplay_off_conf_pct:") for p in problems)


def _set(df: pl.DataFrame, team: int, **values: pl.Expr) -> pl.DataFrame:
    here = pl.col("team_id") == team
    return df.with_columns(
        **{c: pl.when(here).then(v).otherwise(pl.col(c)) for c, v in values.items()}
    )


def test_a_percentile_outside_the_changed_conferences_stops_the_upload(
    released, rebuilt
):
    other = rebuilt.filter(pl.col("conference") == "Big Ten")["team_id"][0]
    for value in (pl.col("EPAplay_off_conf_pct") + 1, pl.lit(None, pl.Float64)):
        moved = _set(rebuilt, other, EPAplay_off_conf_pct=value)
        problems = compare("team_summaries", released, moved)[1]
        assert any(p.startswith("EPAplay_off_conf_pct:") for p in problems)
        # inside a changed conference it must still follow from the ranks
        inside = _set(rebuilt, LSU, EPAplay_off_conf_pct=value)
        assert compare("team_summaries", released, inside)[1] == [
            "EPAplay_off_conf_pct does not follow its rank: 1 rows"
        ]


@pytest.mark.parametrize(
    "change, says",
    [
        (
            {"pts_per_drive_off": pl.lit(None, pl.Float64)},
            "pts_per_drive_off: ",
        ),
        (
            {"pts_per_drive_off": pl.col("pts_per_drive_off") + 0.01},
            "pts_per_drive_off is not whole points over its drives",
        ),
        (
            {"pts_per_drive_off_n": pl.col("pts_per_drive_off_n") + 1},
            "pts_per_drive_off_n: 1 rows moved",
        ),
        (
            {"pts_per_opp_margin": pl.col("pts_per_opp_margin") + 1},
            "pts_per_opp_margin is not offense less defense",
        ),
        (
            {"pts_per_opp_def_rank": pl.col("pts_per_opp_def_rank") + 1},
            "pts_per_opp_def_rank does not follow its value",
        ),
    ],
)
def test_points_must_add_up(released, rebuilt, change, says):
    problems = compare("team_summaries", released, _set(rebuilt, FSU, **change))[1]
    assert any(p.startswith(says) for p in problems), problems


def test_league_averages_of_points_are_the_team_tables(released, rebuilt):
    metric = "pts_per_drive_off"

    def averages(teams: pl.DataFrame) -> pl.DataFrame:
        x = teams[metric]
        return pl.DataFrame(
            {
                "season": [2022],
                "level": ["fbs"],
                "metric": [metric],
                "mean": [x.mean()],
                "median": [x.median()],
                "sd": [x.std()],
                "n": [x.len()],
            }
        )

    new = averages(rebuilt)
    assert average_problems(new, rebuilt) == []
    assert average_problems(averages(released), rebuilt) != []
    assert compare("league_averages", averages(released), new)[1] == []
    for c, v in (("season", 2023), ("level", "p4"), ("n", 130)):
        wrong = new.with_columns(pl.lit(v, new.schema[c]).alias(c))
        assert compare("league_averages", averages(released), wrong)[1] == [
            f"{c}: 1 rows moved"
        ]


@pytest.mark.parametrize(
    "change, says",
    [
        (
            lambda d: d.filter(pl.col("team_id") != FSU),
            "131 released rows, 130 rebuilt",
        ),
        (lambda d: d.with_columns(team_id=pl.col("team_id") + 1), "no released row"),
        (lambda d: d.drop("EPAplay_off"), "schema differs"),
        (lambda d: d.with_columns(pl.col("season").cast(pl.Float64)), "schema differs"),
    ],
)
def test_rows_and_columns_must_match(released, rebuilt, change, says):
    counts, problems = compare("team_summaries", released, change(rebuilt))
    assert counts == {} and len(problems) == 1 and says in problems[0]


def test_wrong_conferences_reads_the_schedule(released, rebuilt):
    teams = pl.col("team_id").is_in([FSU, LSU])
    schedule = _read("schedule_2022")
    assert wrong_conferences(rebuilt.filter(teams), schedule) == []
    assert [r[:2] for r in wrong_conferences(released.filter(teams), schedule)] == [
        (FSU, "SEC"),
        (LSU, "ACC"),
    ]


OKLAHOMA, WEST_VIRGINIA = 201, 277
SOS = "def_strength_faced"


@pytest.fixture
def week14() -> tuple[pl.DataFrame, pl.DataFrame]:
    return tuple(_read(f"weekly_2020_wk14_{f}") for f in ("released", "rebuilt"))


def test_teams_level_but_for_float_noise_may_swap_places(week14):
    old, new = week14
    level = pl.col("team_id").is_in([OKLAHOMA, WEST_VIRGINIA])
    assert old.filter(level)[f"{SOS}_rank"].to_list() == [30, 31]
    assert new.filter(level)[f"{SOS}_rank"].to_list() == [30, 30]
    counts, problems = compare("team_summaries_weekly", old, new)
    assert problems == []
    assert counts["tied rank, level but for float noise"] >= 1
    assert counts["conference percentile of a rank level but for float noise"] == 2


@pytest.mark.parametrize(
    ("team", "change", "says"),
    [
        # a place outside the tie, for one of the level teams and for a team level with nobody
        (WEST_VIRGINIA, {f"{SOS}_rank": 33.0}, f"{SOS}_rank"),
        (333, {f"{SOS}_rank": 60.0}, f"{SOS}_rank"),
        # the value itself moved: no tie to speak of
        (WEST_VIRGINIA, {SOS: 0.02}, f"{SOS}: "),
        # another conference's percentile has no part in it
        (333, {f"{SOS}_conf_pct": 1.0}, f"{SOS}_conf_pct"),
    ],
)
def test_float_noise_excuses_nothing_else(week14, team, change, says):
    old, new = week14
    broken = new.with_columns(
        pl.when(pl.col("team_id") == team).then(v).otherwise(c).alias(c)
        for c, v in change.items()
    )
    assert not broken.equals(new)
    _, problems = compare("team_summaries_weekly", old, broken)
    assert any(p.startswith(says) for p in problems), problems


@pytest.mark.parametrize("places", [(31.0, 30.0), (30.0, 31.0), (29.0, 30.0)])
def test_the_rebuilt_places_follow_the_rebuilt_values(week14, places):
    """The rebuilt two are exactly level, so both are 30th; any other pair is a broken rank."""
    old, new = week14
    team = pl.col("team_id")
    broken = new.with_columns(
        pl.when(team == OKLAHOMA)
        .then(places[0])
        .when(team == WEST_VIRGINIA)
        .then(places[1])
        .otherwise(f"{SOS}_rank")
        .alias(f"{SOS}_rank")
    )
    _, problems = compare("team_summaries_weekly", old, broken)
    assert any(p.startswith(SOS) for p in problems), problems


def test_teams_the_released_file_told_apart_are_not_level(week14):
    """Each value moves by less than the tolerance, yet the released two were further apart."""
    old, new = week14
    value = new.filter(pl.col("team_id") == OKLAHOMA)[SOS].item()

    def put(df: pl.DataFrame, okla: float, wvu: float) -> pl.DataFrame:
        team = pl.col("team_id")
        return df.with_columns(
            pl.when(team == OKLAHOMA)
            .then(value + okla)
            .when(team == WEST_VIRGINIA)
            .then(value + wvu)
            .otherwise(SOS)
            .alias(SOS)
        )

    level = put(old, -0.4e-9, 0.4e-9), put(new, 0.1e-9, 0.1e-9)
    assert compare("team_summaries_weekly", *level)[1] == []
    apart = put(old, -0.75e-9, 0.75e-9), put(new, 0.1e-9, 0.1e-9)
    _, problems = compare("team_summaries_weekly", *apart)
    assert any(p.startswith(f"{SOS}_rank") for p in problems), problems


@pytest.fixture
def weekly_2020() -> tuple[pl.DataFrame, pl.DataFrame]:
    return tuple(
        pl.read_parquet(_FIX / f"acc0624_weekly_2020_{f}.parquet")
        for f in ("released", "rebuilt")
    )


def test_ties_the_released_file_already_ranks_best_may_hold_still(weekly_2020):
    """The Dec 24 republish put the released files on the best-rank rule: nothing left to average."""
    counts, problems = compare("team_summaries_weekly", *weekly_2020)
    assert problems == []
    assert counts == {
        "tied rank, level but for float noise": 6,
        "conference percentile of a rank level but for float noise": 7,
    }


def test_a_released_column_follows_one_tie_rule(weekly_2020):
    """One exact tie averaged among ties ranked best is neither rule: something else moved it."""
    old, new = weekly_2020
    rank = f"{SOS}_rank"
    # Oklahoma and West Virginia are exactly level in both files, 30th in both
    hit = (pl.col("through_week") == 14) & (pl.col(rank) == 30)
    assert old.filter(hit).height == new.filter(hit).height == 2
    averaged = old.with_columns(pl.when(hit).then(30.5).otherwise(rank).alias(rank))
    assert not averaged.equals(old)
    _, problems = compare("team_summaries_weekly", averaged, new)
    assert any(p.startswith(rank) for p in problems), problems


# --- deserved wins: the winner read from the final score (ACC-2026-0624) ----------------------

UAB, RICE, OREGON = 5, 242, 2483


@pytest.fixture
def luck() -> tuple[pl.DataFrame, pl.DataFrame]:
    return tuple(
        pl.read_parquet(_FIX / f"acc0624_team_summaries_2013_{k}.parquet")
        for k in ("released", "rebuilt")
    )


def test_a_corrected_winner_moves_the_deserved_win_columns(luck):
    old, new = luck
    counts, problems = compare("team_summaries", old, new)
    assert problems == []
    assert set(counts) == {"deserved wins"}
    wins = [
        dict(df.select("team_id", "paper_index_wins").rows())[UAB] for df in (old, new)
    ]
    assert wins == [3, 2]


@pytest.mark.parametrize(
    "team, change, says",
    [
        # no game of Oregon's changed, so nothing but a rank may move
        (OREGON, {"luck_z": pl.col("luck_z") + 0.1}, "luck_z: 13 rows moved"),
        (
            OREGON,
            {"deserved_wins": pl.lit(1.0), "luck_wins": pl.lit(10.0)},
            "deserved_wins: 11 rows moved",
        ),
        # a new winner moves no share: Rice played the same 14 games
        (
            RICE,
            {
                "deserved_wins": pl.col("deserved_wins") + 0.5,
                "luck_wins": pl.col("luck_wins") - 0.5,
            },
            "deserved_wins: 11 rows moved",
        ),
        (
            RICE,
            {"luck_wins": pl.col("luck_wins") + 0.01},
            "deserved_wins and luck_wins do not add up to the wins: 1 rows",
        ),
        (
            RICE,
            {"luck_wins_rank": pl.lit(1)},
            "luck_wins_rank does not follow its value: 1 rows",
        ),
        (
            RICE,
            {"paper_index_span": pl.lit("holdout")},
            "paper_index_span: 1 rows moved",
        ),
    ],
)
def test_anything_else_in_them_stops_the_upload(luck, team, change, says):
    old, new = luck
    assert says in compare("team_summaries", old, _set(new, team, **change))[1]


def test_the_workflow_downloads_every_tag_it_republishes():
    text = (
        Path(__file__).parents[2] / ".github" / "workflows" / "republish_summaries.yml"
    ).read_text(encoding="utf-8")
    assert [s.tag for s in SPECS.values() if s.tag not in text] == []


def test_a_schedule_missing_for_a_moment_is_read_again(monkeypatch):
    # an upload takes the released file down briefly, and the loader answers with no rows
    real = pl.DataFrame({"home_id": [52], "away_id": [59], "home_conference": ["ACC"]})
    answers = iter([pl.DataFrame(), real])
    monkeypatch.setattr("cfb_data_build.derived._RETRY_BACKOFF_S", 0)
    monkeypatch.setattr(
        "sportsdataverse.cfb.load_cfb_schedule", lambda seasons: next(answers)
    )
    assert _released_schedule(2016).equals(real)


def test_a_schedule_that_stays_missing_stops_the_check(monkeypatch):
    # not 640 teams "in the wrong conference"
    monkeypatch.setattr("cfb_data_build.derived._RETRY_BACKOFF_S", 0)
    monkeypatch.setattr(
        "sportsdataverse.cfb.load_cfb_schedule", lambda seasons: pl.DataFrame()
    )
    with pytest.raises(SystemExit, match="cfb_schedules 2016 could not be read"):
        _released_schedule(2016)
