"""Team / coach tendencies and the coach roster, offline over the fixture final."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
from cfb_data_build import coaches as coaches_mod
from cfb_data_build import tendencies as tend
from cfb_data_build.build import build_careers, build_dataset_frame
from cfb_data_build.config import PKG_FUNCTION, REGISTRY, TENDENCIES_ORDER
from cfb_data_build.io import dataset_stem, write_dataset

FIX = Path(__file__).parent / "fixtures" / "final_401628455.json"
NAMES_FIX = FIX.parent / "coach_school_names_schedule.parquet"


@pytest.fixture(scope="module")
def plays() -> pl.DataFrame:
    game = json.loads(FIX.read_text(encoding="utf-8"))
    return build_dataset_frame(REGISTRY["team_tendencies"], game)


def test_registry_and_sidecars_cover_the_tendencies_datasets():
    for key in TENDENCIES_ORDER:
        spec = REGISTRY[key]
        assert spec.tendencies is not None and spec.tag in PKG_FUNCTION, key
    assert dataset_stem("coach_careers", None) == "coach_careers"
    assert dataset_stem("coach_tendencies", 2024) == "coach_tendencies_2024"


def test_team_tendencies_from_the_fixture_final(plays):
    assert plays.height > 100 and {
        "pos_team",
        "def_pos_team",
        "season",
        "seasonType",
    } <= set(plays.columns)
    t = tend.team_tendencies(plays)
    assert t.height == 2 and set(t["pos_team"].to_list()) == {194, 2006}
    assert {
        "games",
        "plays",
        "pass_rate_neutral",
        "sec_per_play",
        "go_rate",
        "rz_td_rate",
        "def_epa_per_play",
    } <= set(t.columns)
    assert (t["games"] == 1).all()
    # preseason snaps never count
    assert tend.team_tendencies(plays.with_columns(seasonType=pl.lit(1))).height == 0


def test_coach_attribution_and_careers(plays, tmp_path):
    coaches = pl.DataFrame(
        {
            "season": [2024, 2024],
            "team_id": [194, 2006],
            "coach": ["Coach Home", "Coach Away"],
            "wins": [1, 0],
            "losses": [0, 1],
            "school_games": [1, 1],
        },
        schema=coaches_mod.TEAM_COACH_SCHEMA,
    )
    c = tend.coach_tendencies(plays, coaches)
    assert (
        c.columns[:4] == ["season", "pos_team", "coach", "role"]
        and (c["role"] == "HC").all()
    )
    assert set(c["coach"].to_list()) == {"Coach Home", "Coach Away"}
    t = tend.team_tendencies(plays)
    home_t = t.filter(pl.col("pos_team") == 194).row(0, named=True)
    home_c = c.filter(pl.col("coach") == "Coach Home").row(0, named=True)
    assert (
        home_c["plays"] == home_t["plays"]
        and abs(home_c["pass_rate"] - home_t["pass_rate"]) < 1e-12
    )
    # only the home side attributed: its row still equals the full team-season
    # (every snap it ran and every snap it faced); the other side forms no row
    partial = tend.coach_tendencies(plays, coaches.head(1))
    assert partial["coach"].to_list() == ["Coach Home"]
    p = partial.row(0, named=True)
    assert p["plays"] == home_t["plays"] and p["def_plays"] == home_t["def_plays"]
    assert abs(p["def_success_rate"] - home_t["def_success_rate"]) < 1e-12
    assert tend.coach_tendencies(plays, coaches.head(0)).height == 0
    # a season with no games binds to a frame with NO columns; still no rows
    bare = tend.attach_coaches(pl.DataFrame(), coaches)
    assert bare.height == 0 and {"coach", "def_coach"} <= set(bare.columns)
    assert tend.coach_tendencies(pl.DataFrame(), coaches).height == 0
    with pytest.raises(RuntimeError, match="cfb_data_build.coaches -s 2024"):
        tend.require_coaches(coaches.head(0), 2024)
    # careers: two written seasons of the same coach double the counts and keep the rates
    write_dataset(c, "coach_tendencies", 2024, "coach_tendencies", base=tmp_path)
    write_dataset(
        c.with_columns(season=pl.lit(2023)),
        "coach_tendencies",
        2023,
        "coach_tendencies",
        base=tmp_path,
    )
    careers = build_careers(base=tmp_path)
    assert (tmp_path / "coach_careers" / "parquet" / "coach_careers.parquet").exists()
    assert careers.columns[:6] == [
        "coach",
        "role",
        "teams",
        "seasons",
        "first_season",
        "last_season",
    ]
    row = careers.filter(pl.col("coach") == "Coach Home").row(0, named=True)
    assert (
        row["seasons"] == 2
        and row["plays"] == 2 * home_c["plays"]
        and abs(row["pass_rate"] - home_c["pass_rate"]) < 1e-12
    )
    assert row["teams"] == "194"
    assert tend.coach_careers([]).height == 0


def test_coach_seasons_cfbd_lacks_stay_in_the_roster():
    """Added by hand, and kept by a CFBD refresh (see the next test)."""
    roster = coaches_mod.load_coach_seasons()

    def rows(school, seasons):
        return (
            roster.filter(
                (pl.col("school") == school) & pl.col("season").is_in(seasons)
            )
            .select("season", "coach", "wins", "losses", "clean_attribution")
            .rows()
        )

    assert rows("Florida A&M", [2004]) == [(2004, "Billy Joe", 3, 8, True)]
    idaho = rows("Idaho", list(range(2007, 2013)))
    akey = [r for r in idaho if r[1] == "Robb Akey"]
    assert [r[0] for r in akey] == list(range(2007, 2013))
    # his career record; he led 8 of 12 games in 2012, so that season is nobody's
    assert (sum(r[2] for r in akey), sum(r[3] for r in akey)) == (20, 50)
    assert [r for r in idaho if r[0] == 2012] == [
        (2012, "Jason Gesser", 0, 4, False),
        (2012, "Robb Akey", 1, 7, False),
    ]


def test_a_refresh_keeps_the_hand_added_coaches(tmp_path):
    path = tmp_path / "coaches.csv"
    coaches_mod.load_coach_seasons().filter(pl.col("season") == 2009).write_csv(path)

    def cfbd(*names):
        def fetch(season, api_key=None):
            return [
                {
                    "firstName": "A",
                    "lastName": n,
                    "seasons": [{"year": season, "school": n, "games": 12, "wins": 12}],
                }
                for n in names
            ]

        return fetch

    out = coaches_mod.refresh_coach_seasons([2009], path=path, fetch=cfbd("Ohio State"))
    assert out.select("school", "coach").rows() == [
        ("Idaho", "Robb Akey"),
        ("Ohio State", "A Ohio State"),
    ]
    # once CFBD names a coach for the school, CFBD's row is the only one
    out = coaches_mod.refresh_coach_seasons(
        [2009], path=path, fetch=cfbd("Idaho", "Ohio State")
    )
    assert out.select("school", "coach").rows() == [
        ("Idaho", "A Idaho"),
        ("Ohio State", "A Ohio State"),
    ]


def test_vendored_roster_and_school_ids(tmp_path):
    roster = coaches_mod.load_coach_seasons()
    assert roster.height > 2500 and roster.schema == coaches_mod.COACH_SCHEMA
    # games is games coached: never smaller than the record
    assert (roster["games"] >= roster["wins"] + roster["losses"]).all()
    bad = tmp_path / "bad.csv"
    roster.head(2).with_columns(games=pl.lit(1)).write_csv(bad)
    with pytest.raises(ValueError, match="fewer games than wins"):
        coaches_mod.load_coach_seasons(bad)
    assert roster.filter(pl.col("season") == 2024).height > 100
    # school -> id through a schedule master shaped like the real one
    sched = pl.DataFrame(
        {
            "season": [2024, 2024],
            "home_id": ["194", "2006"],
            "home_location": ["Ohio State", "Akron"],
            "away_id": ["2006", "194"],
            "away_location": ["Akron", "Ohio State"],
        }
    )
    path = tmp_path / "sched.parquet"
    sched.write_parquet(path)
    ids = coaches_mod.school_team_ids(path, 2024)
    assert ids.schema == {"team_id": pl.Int64, "school": pl.Utf8} and ids.height == 2
    tc = coaches_mod.team_coaches(2024, path, roster)
    assert tc.schema == coaches_mod.TEAM_COACH_SCHEMA
    assert tc.filter(pl.col("team_id") == 194)["coach"].to_list() == ["Ryan Day"]
    assert coaches_mod.team_coaches(1999, path, roster).height == 0


#: ESPN id, the roster's (CFBD) school name, the older schedule spelling and a season that used it
RENAMED = [
    (23, "San José State", "San Jose State", 2004),
    (23, "San José State", "San José St", 2019),
    (2433, "UL Monroe", "Louisiana Monroe", 2010),
    (41, "UConn", "Connecticut", 2007),
    (2229, "Florida International", "Florida Intl", 2012),
    (2572, "Southern Miss", "Southern Mississippi", 2011),
    (2636, "UTSA", "UT San Antonio", 2015),
    (2026, "App State", "Appalachian State", 2020),
]


@pytest.mark.parametrize(("team_id", "school", "older", "season"), RENAMED)
def test_a_renamed_school_keeps_its_coach(team_id, school, older, season):
    sched = pl.read_parquet(NAMES_FIX)  # real schedule-master games
    sides = [
        sched.select(
            "season",
            team_id=pl.col(f"{s}_id").cast(pl.Int64),
            school=pl.col(f"{s}_location"),
        )
        for s in ("home", "away")
    ]
    used = pl.concat(sides).filter(
        (pl.col("season") == season) & (pl.col("team_id") == team_id)
    )
    assert used["school"].unique().to_list() == [older]
    roster = coaches_mod.load_coach_seasons().filter(
        (pl.col("season") == season) & (pl.col("school") == school)
    )
    clean = roster.filter(pl.col("clean_attribution"))["coach"].to_list()
    assert len(clean) == 1
    got = coaches_mod.team_coaches(season, NAMES_FIX)
    assert got.filter(pl.col("team_id") == team_id)["coach"].to_list() == clean


def test_older_names_only_add_coaches_and_never_share_a_name():
    """Every roster season: the same-season join's rows are unchanged, the rest are renames."""
    sched = pl.read_parquet(NAMES_FIX)
    clean = coaches_mod.load_coach_seasons().filter(pl.col("clean_attribution"))
    gained: dict[int, int] = {}
    for season in clean["season"].unique().sort().to_list():
        now = sched.filter(pl.col("season") == season)
        exact = pl.concat(
            [
                now.select(
                    team_id=pl.col(f"{s}_id").cast(pl.Int64), school=f"{s}_location"
                )
                for s in ("home", "away")
            ]
        ).unique()
        before = set(
            clean.filter(pl.col("season") == season)
            .join(exact, on="school")
            .select("team_id", "coach")
            .iter_rows()
        )
        got = coaches_mod.team_coaches(season, NAMES_FIX)
        after = set(got.select("team_id", "coach").iter_rows())
        assert before <= after, season
        assert got["team_id"].is_unique().all(), season
        assert (
            coaches_mod.school_team_ids(NAMES_FIX, season)["school"].is_unique().all()
        )
        for team_id, _ in after - before:
            gained[team_id] = gained.get(team_id, 0) + 1
    assert set(gained) == {t for t, *_ in RENAMED}
    assert sum(gained.values()) == 89  # 2003-2023, the two part-season coaches left out


def test_a_coach_fired_after_four_games_does_not_own_the_season():
    # CFBD names no interim, so each reads as the school's only coach (4 of 12 games)
    for season, team_id in ((2013, 41), (2016, 2229)):
        got = coaches_mod.team_coaches(season, NAMES_FIX)
        assert got.height > 100 and team_id not in got["team_id"].to_list()
    # the daily refresh rereads CFBD, which still lists the fired coach alone
    record = {"school": "UConn", "games": 4, "wins": 0, "losses": 4}
    payload = [
        {
            "firstName": "Paul",
            "lastName": "Pasqualoni",
            "seasons": [record | {"year": 2012}, record | {"year": 2013}],
        }
    ]
    clean = [
        coaches_mod.coach_rows_from_cfbd(payload, y)["clean_attribution"].to_list()
        for y in (2012, 2013)
    ]
    assert clean == [[True], [False]]


def test_careers_list_a_renamed_school_once(tmp_path):
    rows = [
        (2010, 41, "Connecticut Huskies"),
        (2011, 120, "Maryland Terrapins"),
        (2017, 41, "UConn Huskies"),
    ]
    files = []
    for season, team_id, name in rows:
        files.append(tmp_path / f"coach_tendencies_{season}.parquet")
        pl.DataFrame(
            {
                "season": [season],
                "pos_team_id": [team_id],
                "pos_team": [name],
                "coach": ["Randy Edsall"],
                "role": ["HC"],
                "games": [12],
                "plays": [800],
            }
        ).write_parquet(files[-1])
    out = tend.coach_careers(files)
    assert out["teams"].to_list() == ["UConn Huskies, Maryland Terrapins"]


def test_a_school_name_never_matches_two_teams(tmp_path, capsys):
    path = tmp_path / "sched.parquet"
    pl.DataFrame(
        {
            # 2010: 1 = "Old A", 2 = "Shared", 3 = "Shared", 4 = "Taken"
            # 2020: 1 = "New A", 2 = "B", 3 = "C", 5 = "Taken"; 6 and 7 both "Twin"
            # a "New A" row with no id is not a second team
            "season": [2010, 2010, 2020, 2020, 2020, 2020, 2020],
            "home_id": ["1", "3", "1", "3", "4", "6", None],
            "home_location": ["Old A", "Shared", "New A", "C", "D", "Twin", "New A"],
            "away_id": ["2", "4", "2", "5", "5", "7", "2"],
            "away_location": ["Shared", "Taken", "B", "Taken", "Taken", "Twin", "B"],
        }
    ).write_parquet(path)
    ids = dict(
        coaches_mod.school_team_ids(path, 2020).select("school", "team_id").iter_rows()
    )
    assert ids == {"New A": 1, "Old A": 1, "B": 2, "C": 3, "D": 4, "Taken": 5}
    # a later name resolves an earlier season too, and a team that did not play is absent
    ids = dict(
        coaches_mod.school_team_ids(path, 2010).select("school", "team_id").iter_rows()
    )
    assert ids == {"Old A": 1, "New A": 1, "B": 2, "C": 3, "Taken": 4, "D": 4}
    # a school the schedule never names is reported, not dropped in silence
    unseen = (
        coaches_mod.load_coach_seasons()
        .head(1)
        .with_columns(
            season=pl.lit(2020, pl.Int64),
            school=pl.lit("Unseen"),
            clean_attribution=True,
        )
    )
    assert coaches_mod.team_coaches(2020, path, unseen).height == 0
    assert "Unseen" in capsys.readouterr().out
    # a roster that names one team twice: the season's own name wins
    roster = pl.DataFrame(
        {
            "season": [2020, 2020],
            "coach": ["Older Name", "Season Name"],
            "school": ["Old A", "New A"],
            "wins": [9, 9],
            "losses": [3, 3],
            "clean_attribution": [True, True],
        }
    )
    assert coaches_mod.team_coaches(2020, path, roster)["coach"].to_list() == [
        "Season Name"
    ]


def test_cfbd_rows_and_refresh(tmp_path):
    payload = [
        {
            "first_name": "Full",
            "last_name": "Season",
            "seasons": [
                {"school": "Alpha", "year": 2026, "games": 12, "wins": 8, "losses": 4}
            ],
        },
        {
            "first_name": "Fired",
            "last_name": "Early",
            "seasons": [
                {"school": "Beta", "year": 2026, "games": 5, "wins": 1, "losses": 4}
            ],
        },
        {
            "first_name": "Interim",
            "last_name": "Guy",
            "seasons": [
                {"school": "Beta", "year": 2026, "games": 7, "wins": 3, "losses": 4}
            ],
        },
        {
            "first_name": "Other",
            "last_name": "Year",
            "seasons": [
                {"school": "Alpha", "year": 2025, "games": 12, "wins": 6, "losses": 6}
            ],
        },
    ]
    rows = coaches_mod.coach_rows_from_cfbd(payload, 2026)
    assert rows.schema == coaches_mod.COACH_SCHEMA and rows.height == 3
    assert rows.filter(pl.col("school") == "Alpha")["clean_attribution"].to_list() == [
        True
    ]
    assert rows.filter(pl.col("school") == "Beta")["clean_attribution"].to_list() == [
        False,
        False,
    ]

    # the live shape: camelCase names, conference on the season entry, games not yet counted
    def live_entry(first, last, school):
        season = {
            "school": school,
            "conference": "C",
            "year": 2026,
            "games": 0,
            "wins": 0,
            "losses": 0,
        }
        return {"firstName": first, "lastName": last, "seasons": [season]}

    live = [
        live_entry("Sole", "Coach", "Gamma"),
        live_entry("Shared", "One", "Delta"),
        live_entry("Shared", "Two", "Delta"),
    ]
    lrows = coaches_mod.coach_rows_from_cfbd(live, 2026)
    assert (
        lrows.filter(pl.col("school") == "Gamma").row(0, named=True)[
            "clean_attribution"
        ]
        is True
    )
    assert lrows.filter(pl.col("school") == "Gamma")["conference"].to_list() == ["C"]
    assert lrows.filter(pl.col("school") == "Delta")["clean_attribution"].to_list() == [
        False,
        False,
    ]
    csv = tmp_path / "roster.csv"
    pl.DataFrame(
        {
            "season": [2025],
            "coach": ["Kept Coach"],
            "school": ["Gamma"],
            "conference": ["C"],
            "games": [12],
            "wins": [9],
            "losses": [3],
            "clean_attribution": [True],
        }
    ).write_csv(csv)
    out = coaches_mod.refresh_coach_seasons(
        [2026],
        path=csv,
        api_key="not-a-real-key",
        fetch=lambda s, api_key=None: payload,
    )
    assert out.filter(pl.col("season") == 2025)["coach"].to_list() == ["Kept Coach"]
    assert out.filter(pl.col("season") == 2026).height == 3
    assert coaches_mod.load_coach_seasons(csv).schema == coaches_mod.COACH_SCHEMA
    assert coaches_mod.load_coach_seasons(tmp_path / "missing.csv").height == 0
    # an empty answer for a season keeps its existing rows instead of erasing them
    again = coaches_mod.refresh_coach_seasons(
        [2026], path=csv, api_key="k", fetch=lambda s, api_key=None: []
    )
    assert again.filter(pl.col("season") == 2026).height == 3


def test_cfbd_games_below_the_record_take_the_record_as_the_floor():
    """CFBD ships Todd Berry, UL Monroe 2015 as games=12 with a 2-11 record.

    `games` is games coached, so a row like that fails load_coach_seasons and
    takes coach_tendencies down for every season refreshed afterwards.
    """
    payload = [
        {
            "firstName": "Todd",
            "lastName": "Berry",
            "seasons": [
                {
                    "school": "UL Monroe",
                    "year": 2015,
                    "games": 12,
                    "wins": 2,
                    "losses": 11,
                }
            ],
        }
    ]
    row = coaches_mod.coach_rows_from_cfbd(payload, 2015).row(0, named=True)
    assert row["games"] == 13 and (row["wins"], row["losses"]) == (2, 11)

    # an in-progress season reports 0-0 and must stay 0, not become a played game
    live = [
        {
            "firstName": "In",
            "lastName": "Progress",
            "seasons": [
                {"school": "Alpha", "year": 2026, "games": 0, "wins": 0, "losses": 0}
            ],
        }
    ]
    assert coaches_mod.coach_rows_from_cfbd(live, 2026).row(0, named=True)["games"] == 0


def test_cfbd_error_envelope_is_an_error_not_an_empty_season(monkeypatch):
    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"error": "rate limited"}'

    monkeypatch.setattr(
        coaches_mod.urllib.request, "urlopen", lambda req, timeout=120: _Resp()
    )
    with pytest.raises(TypeError, match="unexpected payload shape"):
        coaches_mod.fetch_cfbd_coaches(2026, api_key="k")


# --- game context (ctx_* / def_ctx_*) --------------------------------------------
# Team 194's three games, the fixture final played three times: A home win 24-21
# (its opener), B away loss 14 days later, C at a neutral site 7 days after that
# against a home_rank=5 opponent. Every game is against 2006.
GAME_A, GAME_B, GAME_C = 401628455, 900000002, 900000003


def _schedule(**cols) -> pl.DataFrame:
    base = {
        "game_id": [GAME_A, GAME_B, GAME_C],
        "season": [2024, 2024, 2024],
        "season_type_id": [2, 2, 2],
        "start_date": [
            "2024-08-31T16:00:00.000Z",
            "2024-09-14T16:00:00.000Z",
            "2024-09-21T16:00Z",  # ESPN-only rows carry the coarser string
        ],
        "status": ["STATUS_FINAL", None, "STATUS_FINAL"],
        "neutral_site": [False, False, True],
        "home_id": [194, 2006, 2006],
        "away_id": [2006, 194, 194],
        "home_points": [24, 30, 31],
        "away_points": [21, 10, 10],
        "home_rank": [None, None, 5],
        "away_rank": [None, None, None],
    }
    return pl.DataFrame({**base, **cols}).with_columns(
        pl.col("home_rank", "away_rank").cast(pl.Int64)
    )


@pytest.fixture(scope="module")
def three_games(plays) -> pl.DataFrame:
    return pl.concat(
        [
            plays.with_columns(game_id=pl.lit(g, pl.Int64))
            for g in (GAME_A, GAME_B, GAME_C)
        ]
    )


def _true(df: pl.DataFrame, game: int, team: int, side: str = "off") -> set[str]:
    """The context flags true for ``team`` in ``game``: its offense snaps' ``ctx_*``,
    or (``side="def"``) its defensive snaps' ``def_ctx_*``."""
    key, prefix = (
        ("pos_team", "ctx_") if side == "off" else ("def_pos_team", "def_ctx_")
    )
    rows = df.filter((pl.col("game_id") == game) & (pl.col(key) == team)).select(
        pl.col(f"^{prefix}.*$")
    )
    assert rows.height and rows.unique().height == 1, (game, team, side)
    return {c.removeprefix(prefix) for c, v in rows.row(0, named=True).items() if v}


def test_attach_context_flags_each_game(three_games):
    ctx = tend.attach_context(three_games, _schedule())
    assert ctx.height == three_games.height
    assert all(dt == pl.Boolean for c, dt in ctx.schema.items() if "ctx_" in c) and {
        "ctx_home",
        "def_ctx_vs_ranked",
    } <= set(ctx.columns)
    assert _true(ctx, GAME_A, 194) == {"home", "one_score_game", "win", "opener"}
    # 14 days after A; A itself is NOT after a bye: the season's first game has
    # no previous game in the season
    assert _true(ctx, GAME_B, 194) == {"away", "after_bye"}
    assert _true(ctx, GAME_C, 194) == {"neutral_site", "vs_ranked"}
    # the opponent's own perspective
    assert _true(ctx, GAME_A, 2006) == {"away", "one_score_game", "opener"}
    assert _true(ctx, GAME_B, 2006) == {"home", "after_bye", "win"}
    assert _true(ctx, GAME_C, 2006) == {"neutral_site", "win"}
    # the defense twins are the DEFENDING team's context, i.e. the offense's opponent
    for g in (GAME_A, GAME_B, GAME_C):
        for team in (194, 2006):
            assert _true(ctx, g, team, "def") == _true(ctx, g, team), (g, team)


def test_attach_context_keys_are_int64_on_both_sides(three_games):
    # the raw master's shape: ids as String. The boundary casts them to Int64, so
    # the join still matches instead of silently matching nothing
    stringly = _schedule().with_columns(
        pl.col("game_id", "home_id", "away_id").cast(pl.Utf8)
    )
    ctx = tend.attach_context(three_games, stringly)
    assert {ctx.schema[k] for k in ("game_id", "pos_team", "def_pos_team")} == {
        pl.Int64
    }
    assert _true(ctx, GAME_C, 194) == {"neutral_site", "vs_ranked"}
    with pytest.raises(pl.exceptions.InvalidOperationError):
        tend.attach_context(three_games, _schedule(home_id=["194x", "2006", "2006"]))


def test_the_first_game_is_never_after_a_bye_and_the_opener_is_regular_season():
    # teams 9998 / 9999 play once, four weeks after every other game: that game
    # has no previous game in the season, so it is not after a bye
    extra = (
        _schedule()
        .head(1)
        .with_columns(
            game_id=pl.lit(900000004, pl.Int64),
            start_date=pl.lit("2024-10-19T16:00:00.000Z"),
            home_id=pl.lit(9998, pl.Int64),
            away_id=pl.lit(9999, pl.Int64),
        )
    )
    first = tend.game_context(pl.concat([_schedule(), extra])).filter(
        pl.col("game_id") == 900000004
    )
    assert first["after_bye"].to_list() == [False, False]
    assert first["opener"].to_list() == [True, True]
    # a postseason game is never the opener, even as a team's first game
    ctx = tend.game_context(_schedule(season_type_id=[3, 2, 2]))
    assert ctx.filter(pl.col("opener"))["game_id"].unique().to_list() == [GAME_B]


def _flags(ctx: pl.DataFrame, game: int, team: int = 194) -> dict:
    return ctx.filter((pl.col("game_id") == game) & (pl.col("team_id") == team)).row(
        0, named=True
    )


def test_after_bye_is_a_rounded_12_day_rest_before_a_regular_season_game():
    # rests of 11.4, 11.6 and 12.6 days, then a bowl weeks later
    starts = [
        "2024-08-31T16:00",
        "2024-09-12T01:36",  # +11.4 days: rounds to 11, not a bye
        "2024-09-23T16:00",  # +11.6 days: rounds to 12, a bye (needs the rounding)
        "2024-10-06T06:24",  # +12.6 days: rounds to 13, a bye
        "2024-12-07T16:00",  # postseason, 63 days later: never after a bye
    ]
    sched = pl.DataFrame(
        {
            "game_id": [1, 2, 3, 4, 5],
            "season_type_id": [2, 2, 2, 2, 3],
            "start_date": [f"{d}:00.000Z" for d in starts],
            "status": ["STATUS_FINAL"] * 5,
            "neutral_site": [False] * 5,
            "home_id": [194] * 5,
            "away_id": [2006] * 5,
            "home_points": [24] * 5,
            "away_points": [21] * 5,
        }
    )
    ctx = tend.game_context(sched)
    assert [_flags(ctx, g)["after_bye"] for g in (1, 2, 3, 4, 5)] == [
        False,
        False,
        True,
        True,
        False,
    ]


def test_one_score_rank_and_unscored_edges():
    # a margin of exactly 8 is one score, 9 is not
    ctx = tend.game_context(
        _schedule(home_points=[24, 30, 31], away_points=[16, 21, 10])
    )
    assert _flags(ctx, GAME_A)["one_score_game"] is True
    assert _flags(ctx, GAME_B)["one_score_game"] is False
    # a rank of 26 is not a top-25 rank
    ctx = tend.game_context(_schedule(home_rank=[None, None, 26]))
    assert _flags(ctx, GAME_C)["vs_ranked"] is False
    # an unscored game is neither a win nor a one-score game: both stay null
    ctx = tend.game_context(
        _schedule(home_points=[None, 30, 31], away_points=[None, 10, 10])
    )
    for team in (194, 2006):
        a = _flags(ctx, GAME_A, team)
        assert a["win"] is None and a["one_score_game"] is None


def test_kickoff_ties_break_on_game_id():
    # two rows at one kickoff (CFBD's phantom duplicates): the lower game_id is
    # the opener and the other is never "after a bye" of it, whatever the input order
    sched = _schedule().with_columns(
        start_date=pl.lit("2024-08-31T16:00:00.000Z"),
        game_id=pl.Series([9, 8, 7], dtype=pl.Int64),
    )
    ctx = tend.game_context(sched)
    assert ctx.filter(pl.col("opener"))["game_id"].unique().to_list() == [7]


def test_unmatched_team_games_are_logged(three_games, capsys):
    ctx = tend.attach_context(three_games, _schedule().head(2))
    assert "2 team-game(s) in 1 game(s) not in cfb_schedules" in capsys.readouterr().out
    assert ctx.filter(pl.col("game_id") == GAME_C)["ctx_home"].null_count() > 0
    tend.attach_context(three_games, _schedule())
    assert "not in cfb_schedules" not in capsys.readouterr().out


def test_a_tie_is_not_a_win(three_games):
    ctx = tend.attach_context(three_games, _schedule(home_points=[21, 30, 31]))
    assert _true(ctx, GAME_A, 194) == {"home", "one_score_game", "opener"}
    assert _true(ctx, GAME_A, 2006) == {"away", "one_score_game", "opener"}


def test_a_cancelled_game_is_not_a_previous_game(three_games):
    # a game called off between A and B does not shorten B's rest
    sched = pl.concat(
        [
            _schedule(),
            _schedule()
            .head(1)
            .with_columns(
                game_id=pl.lit(900000009, pl.Int64),
                start_date=pl.lit("2024-09-07T16:00:00.000Z"),
                status=pl.lit("STATUS_CANCELED"),
            ),
        ]
    )
    assert _true(tend.attach_context(three_games, sched), GAME_B, 194) == {
        "away",
        "after_bye",
    }


def test_schedule_without_ranks_emits_no_vs_ranked(three_games):
    for sched in (
        _schedule().drop("home_rank", "away_rank"),  # a pre-IF-0 release
        _schedule(home_rank=[None, None, None]),  # ranks unknown for the season
    ):
        ctx = tend.attach_context(three_games, sched)
        assert "ctx_vs_ranked" not in ctx.columns
        assert "def_ctx_vs_ranked" not in ctx.columns
        assert "ctx_home" in ctx.columns
        t = tend.team_tendencies(three_games, sched)
        assert "games_vs_ranked" not in t.columns and "games_home" in t.columns


def test_team_and_coach_tendencies_carry_game_context(three_games):
    t = tend.team_tendencies(three_games, _schedule())
    osu = t.filter(pl.col("pos_team") == 194).row(0, named=True)
    assert osu["games"] == 3
    assert (
        osu["games_home"] + osu["games_away"] + osu["games_neutral_site"]
        == osu["games"]
    )
    assert (osu["games_home"], osu["wins_home"], osu["win_rate_home"]) == (1, 1, 1.0)
    assert (osu["games_vs_ranked"], osu["wins_vs_ranked"]) == (1, 0)
    assert (
        osu["games_after_bye"],
        osu["games_opener"],
        osu["games_one_score_game"],
    ) == (1, 1, 1)
    # the defense's own perspective: 194 defended at home in A and won it
    assert (
        osu["def_games_home"],
        osu["def_wins_home"],
        osu["def_games_vs_ranked"],
    ) == (1, 1, 1)
    akron = t.filter(pl.col("pos_team") == 2006).row(0, named=True)
    assert (akron["games_home"], akron["wins_home"], akron["games_vs_ranked"]) == (
        1,
        1,
        0,
    )
    # without a schedule nothing changes and no context column appears
    assert not any(
        "ctx" in c or c.startswith("games_")
        for c in tend.team_tendencies(three_games).columns
    )
    coaches = pl.DataFrame(
        {
            "season": [2024, 2024],
            "team_id": [194, 2006],
            "coach": ["Coach Home", "Coach Away"],
            "wins": [1, 0],
            "losses": [0, 1],
            "school_games": [1, 1],
        },
        schema=coaches_mod.TEAM_COACH_SCHEMA,
    )
    c = tend.coach_tendencies(three_games, coaches, _schedule())
    home_c = c.filter(pl.col("coach") == "Coach Home").row(0, named=True)
    for k in (
        "games_home",
        "wins_home",
        "games_vs_ranked",
        "def_games_home",
        "games_after_bye",
    ):
        assert home_c[k] == osu[k], k


def test_build_season_joins_the_season_schedule(tmp_path, monkeypatch):
    """build_season reads ``{base}/cfb_schedules`` for the tendencies specs."""
    from cfb_data_build import build as build_mod

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"{GAME_A}.json").write_text(
        FIX.read_text(encoding="utf-8"), encoding="utf-8"
    )
    master = tmp_path / "master.parquet"
    pl.DataFrame(
        {
            "game_id": [GAME_A],
            "season": [2024],
            "home_id": ["194"],
            "home_display_name": ["Ohio State Buckeyes"],
            "away_id": ["2006"],
            "away_display_name": ["Akron Zips"],
        }
    ).write_parquet(master)
    base = tmp_path / "cfb"
    sched_dir = base / "cfb_schedules" / "parquet"
    sched_dir.mkdir(parents=True)
    _schedule().head(1).write_parquet(sched_dir / "cfb_schedules_2024.parquet")
    df = build_mod.build_season(
        REGISTRY["team_tendencies"],
        2024,
        cache_dir=cache,
        schedule=master,
        fetch=False,
        base=base,
    )
    osu = df.filter(pl.col("pos_team_id") == 194).row(0, named=True)
    assert (osu["games_home"], osu["wins_home"], osu["games_opener"]) == (1, 1, 1)
    # no schedule anywhere: the build still writes, without context columns
    monkeypatch.setattr(build_mod, "_release_schedule", lambda season: None)
    df = build_mod.build_season(
        REGISTRY["team_tendencies"],
        2024,
        cache_dir=cache,
        schedule=master,
        fetch=False,
        base=tmp_path / "bare",
    )
    assert df.height == 2 and "games_home" not in df.columns


def test_a_coach_season_carries_his_own_record(plays, tmp_path):
    # the fixture game is one game for each side; both schools changed coaches
    sched = tmp_path / "sched.parquet"
    pl.DataFrame(
        {
            "season": [2024],
            "home_id": ["194"],
            "home_location": ["Ohio State"],
            "away_id": ["2006"],
            "away_location": ["Akron"],
        }
    ).write_parquet(sched)
    roster = pl.DataFrame(
        [
            (2024, "Owner", "Ohio State", None, 11, 9, 2, True),
            (2024, "Interim", "Ohio State", None, 1, 1, 0, False),
            (2024, "Behind", "Akron", None, 0, 0, 0, True),
        ],
        schema=coaches_mod.COACH_SCHEMA,
        orient="row",
    )
    tc = coaches_mod.team_coaches(2024, sched, roster)
    # his own 9-2, not the school's 10-2; the interim's game still counts as played
    owner = tc.filter(pl.col("coach") == "Owner").row(0, named=True)
    assert (owner["wins"], owner["losses"], owner["school_games"]) == (9, 2, 12)

    def record(school_games):
        c = tend.coach_tendencies(
            plays.with_columns(season=pl.lit(2024)),
            tc.with_columns(
                school_games=pl.when(pl.col("coach") == "Owner")
                .then(pl.lit(school_games))
                .otherwise("school_games")
            ),
        )
        assert "school_games" not in c.columns and (c["games"] == 1).all()
        return {r["coach"]: (r["wins"], r["losses"]) for r in c.iter_rows(named=True)}

    # Akron's roster row counts no game yet, and the plays have one: null, not 0-0
    assert record(12) == {"Owner": (9, 2), "Behind": (None, None)}
    assert record(0)["Owner"] == (None, None)


def test_a_career_record_is_never_a_partial_sum(tmp_path):
    seasons = {
        2022: [("Whole", 9, 4), ("Gap", 8, 5), ("Older file", 7, 6)],
        2023: [("Whole", 10, 3), ("Gap", None, None)],
    }
    files = []
    for season, recs in seasons.items():
        files.append(tmp_path / f"coach_tendencies_{season}.parquet")
        pl.DataFrame(
            [(season, "Team", c, "HC", 13, 800, w, lo) for c, w, lo in recs],
            schema={
                "season": pl.Int64,
                "pos_team": pl.Utf8,
                "coach": pl.Utf8,
                "role": pl.Utf8,
                "games": pl.Int64,
                "plays": pl.Int64,
                "wins": pl.Int64,
                "losses": pl.Int64,
            },
            orient="row",
        ).write_parquet(files[-1])
    # a season file written before the record columns existed
    files.append(tmp_path / "coach_tendencies_2021.parquet")
    pl.read_parquet(files[0]).filter(pl.col("coach") == "Older file").with_columns(
        season=pl.lit(2021, pl.Int64)
    ).drop("wins", "losses").write_parquet(files[-1])
    out = tend.coach_careers(files)
    got = {r["coach"]: (r["wins"], r["losses"]) for r in out.iter_rows(named=True)}
    assert got == {
        "Whole": (19, 7),
        "Gap": (None, None),
        "Older file": (None, None),
    }
