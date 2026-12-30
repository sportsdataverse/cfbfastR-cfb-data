"""Season builders for the two matchup datasets (derived-dataset entry points).

``cfb_matchup_features`` -- one row per FBS team-game, the team's as-of
features for that game (``team_game_features`` with the strict rule: a team's
first game has no current-season input and is null).

``cfb_matchup_line`` -- one row per FBS-vs-FBS non-bowl game, the 268-column
matchup line (``build_matchup_line``).

Inputs per season: the ``cfbfastR_cfb_pbp`` release (sdv-py
``load_cfb_pbp_r``; ``espn_cfb_pbp`` before 2014, ``matchup_espn_pbp``), CFBD ``/games`` for the season and the prior one
(pregame ELO, divisions, points -- ``schedules_unified.fetch_cfbd_games``),
CFBD ``/lines``, and the stage-35 artifacts bundled at
``cfb_model_build/cfb_matchup/artifacts/``. The prior season's FULL-season
features and pace (the line's ``prev_*`` and week-1 fills) are computed here
too, from the prior season's release -- so a line build reads two seasons of
pbp. Everything network-facing is isolated in the ``fetch_*`` names.

The EPA columns are this repo's own EPA from ``espn_cfb_adv_team_gamelog``, not the
source's CFBD ``ppa``: ``matchup_epa`` replaces them after ``team_game_features``.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import polars as pl

from betting.books import one_row_per_book
from cfb_data_build.matchup_elo import line_number, matchup_scope
from cfb_data_build.matchup_features import (
    dedupe_plays,
    TEAM_FEATURE_COLUMNS,
    augment_plays,
    load_coefficients,
    load_wepa_weights,
    pace_history,
    play_pace,
    team_game_features,
    to_display_names,
)
from cfb_data_build.matchup_epa import with_gamelog_epa
from cfb_data_build.matchup_espn_pbp import load_espn_plays
from cfb_data_build.matchup_line import PACE_COLS, build_matchup_line
from cfb_data_build.schedules_unified import fetch_cfbd_games
from cfb_data_build.matchup_side import side_input_frames

ARTIFACTS = (
    Path(__file__).resolve().parents[1]
    / "cfb_model_build"
    / "cfb_matchup"
    / "artifacts"
)
#: first season of the ``cfbfastR_cfb_pbp`` release
CFBFASTR_PBP_FLOOR = 2014
#: first season of the ``espn_cfb_pbp`` release: its line has no prior season to read
ESPN_PBP_FLOOR = 2004
CFBD_LINES = "https://api.collegefootballdata.com/lines"

#: the columns the CFBD games payload contributes (``cfbd_games_elo_*`` shape)
_GAME_FIELDS = {
    "id": "game_id",
    "season": "season",
    "week": "week",
    "seasonType": "season_type",
    "startDate": "start_date",
    "neutralSite": "neutral_site",
    "conferenceGame": "conference_game",
    "venueId": "venue_id",
    "notes": "notes",
    "homeId": "home_id",
    "homeTeam": "home_team",
    "homeConference": "home_conference",
    "homeClassification": "home_division",
    "homePoints": "home_points",
    "homePregameElo": "home_pregame_elo",
    "homePostgameElo": "home_postgame_elo",
    "awayId": "away_id",
    "awayTeam": "away_team",
    "awayConference": "away_conference",
    "awayClassification": "away_division",
    "awayPoints": "away_points",
    "awayPregameElo": "away_pregame_elo",
    "awayPostgameElo": "away_postgame_elo",
}


def tidy_cfbd_games(payload: list[dict]) -> pl.DataFrame:
    """CFBD ``/games`` objects -> the frame every matchup unit reads (pure)."""
    rows = [{out: g.get(src) for src, out in _GAME_FIELDS.items()} for g in payload]
    return pl.DataFrame(
        rows,
        schema={
            "game_id": pl.Int64,
            "season": pl.Int64,
            "week": pl.Int64,
            "season_type": pl.Utf8,
            "start_date": pl.Utf8,
            "neutral_site": pl.Boolean,
            "conference_game": pl.Boolean,
            "venue_id": pl.Int64,
            "notes": pl.Utf8,
            "home_id": pl.Int64,
            "home_team": pl.Utf8,
            "home_conference": pl.Utf8,
            "home_division": pl.Utf8,
            "home_points": pl.Int64,
            "home_pregame_elo": pl.Int64,
            "home_postgame_elo": pl.Int64,
            "away_id": pl.Int64,
            "away_team": pl.Utf8,
            "away_conference": pl.Utf8,
            "away_division": pl.Utf8,
            "away_points": pl.Int64,
            "away_pregame_elo": pl.Int64,
            "away_postgame_elo": pl.Int64,
        },
    )


def _text(value) -> str | None:
    return None if value is None else str(value)


def tidy_cfbd_lines(payload: list[dict]) -> pl.DataFrame:
    """CFBD ``/lines`` objects -> one row per (game, provider) (pure).

    A book CFBD lists under two spellings counts once: the consensus line averages these rows
    (:func:`betting.books.one_row_per_book` says which price).
    """
    rows = [
        {
            "game_id": g["id"],
            "provider": ln.get("provider"),
            "spread": _text(ln.get("spread")),
            "spread_open": _text(ln.get("spreadOpen")),
            "over_under": _text(ln.get("overUnder")),
            "over_under_open": _text(ln.get("overUnderOpen")),
        }
        for g in payload
        for ln in (g.get("lines") or [])
    ]
    lines = pl.DataFrame(
        rows,
        schema={
            "game_id": pl.Int64,
            "provider": pl.Utf8,
            # kept as text: CFBD spells a pick'em "pk"; consensus_lines converts
            "spread": pl.Utf8,
            "spread_open": pl.Utf8,
            "over_under": pl.Utf8,
            "over_under_open": pl.Utf8,
        },
    )
    return one_row_per_book(
        lines,
        "provider",
        ["game_id"],
        opening=("spread_open", "over_under_open"),
        closing=("spread", "over_under"),
        is_price=lambda c: line_number(c).is_not_null(),
    )


def fetch_cfbd_lines(season: int, *, api_key: str | None = None) -> list[dict]:
    """CFBD ``/lines`` for a season, through the repo's pooled + retrying client.

    A 200 whose body is not a list is an error, not an empty season: it would
    otherwise publish a line with every spread null and no signal.
    """
    from sportsdataverse.dl_utils import download

    key = api_key or os.environ.get("CFBD_API_KEY")
    if not key:
        raise RuntimeError(
            "CFBD_API_KEY is not set -- cfb_matchup_line reads CFBD /lines"
        )
    payload = download(
        f"{CFBD_LINES}?year={season}&seasonType=both",
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
    ).json()
    if not isinstance(payload, list):
        raise RuntimeError(
            f"CFBD /lines {season}: unexpected body {type(payload).__name__}"
        )
    return payload


def load_pbp(season: int, games: pl.DataFrame) -> pl.DataFrame:
    """One season of plays in the ``cfbfastR_cfb_pbp`` release's columns, deduped as the source dedupes it.

    That release starts in :data:`CFBFASTR_PBP_FLOOR`; before it the plays are this repo's own
    (:mod:`cfb_data_build.matchup_espn_pbp`), named after ``games``, the season's CFBD schedule.

    The release carries ~10-20k duplicate play rows per season; every unit and
    every parity oracle sees the frame AFTER ``distinct(game_id, id_play,
    game_play_number)``, so the dedupe belongs at the load, not in each caller.
    """
    if season < CFBFASTR_PBP_FLOOR:
        return dedupe_plays(load_espn_plays(season, games))
    from sportsdataverse.cfb import load_cfb_pbp_r

    return dedupe_plays(load_cfb_pbp_r([season]))


def augmented_season(pbp: pl.DataFrame) -> pl.DataFrame:
    """``augment_plays`` with the bundled stage-35 artifacts."""
    return augment_plays(
        pbp,
        load_wepa_weights(ARTIFACTS / "wepa_weights.json"),
        load_coefficients(ARTIFACTS / "rush_expect_coef.json"),
    )


def fbs_teams(games: pl.DataFrame) -> list[str]:
    """Every team in an FBS-vs-FBS game, in the display spelling the plays carry."""
    scope = to_display_names(matchup_scope(games), "home_team", "away_team")
    return sorted(set(scope["home_team"]) | set(scope["away_team"]))


def schedule_games(games: pl.DataFrame) -> pl.DataFrame:
    """The (game_id, date, teams) list the as-of loop iterates: the CFBD schedule.

    The source iterates the schedule, not the plays, so a scheduled game whose
    plays never landed in the release still gets a row (features from the
    games before it). Display spellings, dates as UTC calendar days.
    """
    return to_display_names(games, "home_team", "away_team").select(
        "game_id",
        start_date=pl.col("start_date").str.slice(0, 10).str.to_date(),
        home_team="home_team",
        away_team="away_team",
    )


def played_games(plays: pl.DataFrame) -> pl.DataFrame:
    """The games present in the plays (what the R oracle capture iterated)."""
    return plays.unique(subset=["game_id"], maintain_order=True).select(
        "game_id", start_date=pl.col("play_date"), home_team="home", away_team="away"
    )


def full_season_features(plays: pl.DataFrame, teams: list[str]) -> pl.DataFrame:
    """Every team's features over its WHOLE season (the source's synthetic future game)."""
    synth = pl.DataFrame(
        {
            "game_id": list(range(-1, -len(teams) - 1, -1)),
            "start_date": [date(2100, 1, 1)] * len(teams),
            "home_team": teams,
            "away_team": ["SYNTH_FULL_SEASON"] * len(teams),
        }
    )
    # the synthetic game must come AFTER the team's real games: the loop's
    # first-game rule would otherwise see it as an opener with no prior plays
    games = pl.concat([played_games(plays), synth], how="vertical_relaxed")
    scoring = load_coefficients(ARTIFACTS / "scoring_opp_coef.json")
    out = team_game_features(plays, games, teams, scoring, first_game_same_day=False)
    return out.filter(pl.col("game_id") < 0).drop("game_id")


def full_season_pace(pbp: pl.DataFrame) -> pl.DataFrame:
    """Per team, the season's pace over ALL its plays (the source's ``team_pace_full``)."""
    paced = play_pace(pbp)
    parts = []
    for side, col in (("off", "offense_play"), ("def", "defense_play")):
        parts.append(
            paced.group_by(pl.col(col).alias("team"))
            .agg(
                pl.col("sec_since_prev").mean().alias(f"{side}_sec_per_play_mean"),
                pl.col("sec_since_prev").median().alias(f"{side}_sec_per_play_median"),
            )
            .drop_nulls("team")
        )
    return (
        parts[0]
        .join(parts[1], on="team", how="full", coalesce=True)
        .select(["team", *PACE_COLS])
    )


def assert_schedule_names(
    plays: pl.DataFrame, games: pl.DataFrame, teams: list[str], season: int
) -> None:
    """Raise when an FBS side's schedule name is not what its game's plays carry.

    Both season builders aggregate plays by the schedule's team name, so a
    spelling the plays do not use would still produce rows -- with null
    features (the source's failed joins). The check is per game that HAS
    plays: a team with no plays yet (bye week, game not built) is not a
    mismatch, so the stage survives an in-season run.
    """
    meta = to_display_names(games, "home_team", "away_team").select(
        "game_id", "home_team", "away_team"
    )
    named = plays.select("game_id", "home", "away").unique()
    assert meta.schema["game_id"] == named.schema["game_id"]
    both = meta.join(named, on="game_id", how="inner")
    unmatched: set[str] = set()
    for side in ("home_team", "away_team"):
        off = both.filter(
            pl.col(side).is_in(teams)
            & (pl.col(side) != pl.col("home"))
            & (pl.col(side) != pl.col("away"))
        )
        unmatched |= set(off[side].to_list())
    if unmatched:
        raise RuntimeError(
            f"{season}: FBS teams whose games have plays under another name "
            f"(spelling mismatch): {sorted(unmatched)}"
        )


def build_matchup_features(season: int, *, base: str = "cfb") -> pl.DataFrame:
    """Stage 41: one row per FBS team-game, features strictly prior to the game."""
    games = tidy_cfbd_games(fetch_cfbd_games(season))
    plays = augmented_season(load_pbp(season, games))
    scoring = load_coefficients(ARTIFACTS / "scoring_opp_coef.json")
    teams = fbs_teams(games)
    feats = team_game_features(
        plays, schedule_games(games), teams, scoring, first_game_same_day=False
    )
    assert_schedule_names(plays, games, teams, season)
    feats = with_gamelog_epa(
        feats, to_display_names(games, "home_team", "away_team"), season
    )
    meta = to_display_names(games, "home_team", "away_team").select(
        "game_id",
        "season",
        "week",
        "season_type",
        "start_date",
        "home_id",
        "home_team",
        "away_id",
        "away_team",
    )
    out = feats.join(meta, on="game_id", how="left").with_columns(
        team_id=pl.when(pl.col("team") == pl.col("home_team"))
        .then(pl.col("home_id"))
        .otherwise(pl.col("away_id"))
    )
    return out.select(
        [
            "season",
            "week",
            "season_type",
            "game_id",
            "start_date",
            "team_id",
            "team",
            *TEAM_FEATURE_COLUMNS,
        ]
    ).sort(["start_date", "game_id", "team"])


def prior_season(
    season: int, games: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``season``'s full-season features and pace per team, for the next season's line.

    Without plays (before :data:`ESPN_PBP_FLOOR`) both are empty, so the line's ``prev_*`` columns
    and its openers are null.
    """
    if season < ESPN_PBP_FLOOR:
        empty = pl.DataFrame(
            schema={"team": pl.Utf8, **dict.fromkeys(TEAM_FEATURE_COLUMNS, pl.Float64)}
        )
        return empty, empty.select("team", *PACE_COLS)
    pbp = load_pbp(season, games)
    feats = with_gamelog_epa(
        full_season_features(augmented_season(pbp), fbs_teams(games)),
        to_display_names(games, "home_team", "away_team"),
        season,
        whole_season=True,
    )
    return feats, full_season_pace(pbp)


def build_matchup_line_season(season: int, *, base: str = "cfb") -> pl.DataFrame:
    """Stage 42: the 268-column line for one season (reads the prior season too)."""
    games = tidy_cfbd_games(fetch_cfbd_games(season))
    prev_games = tidy_cfbd_games(fetch_cfbd_games(season - 1))
    lines = tidy_cfbd_lines(fetch_cfbd_lines(season))
    pbp = load_pbp(season, games)
    plays = augmented_season(pbp)
    scoring = load_coefficients(ARTIFACTS / "scoring_opp_coef.json")
    teams = fbs_teams(games)
    assert_schedule_names(plays, games, teams, season)
    feats = team_game_features(
        plays, schedule_games(games), teams, scoring, first_game_same_day=False
    )
    feats = with_gamelog_epa(
        feats, to_display_names(games, "home_team", "away_team"), season
    )
    prev_feats, prev_pace = prior_season(season - 1, prev_games)
    side, weather = side_input_frames(season)
    return build_matchup_line(
        games,
        prev_games,
        feats,
        prev_feats,
        pace_history(pbp),
        prev_pace,
        lines,
        side_inputs=side,
        weather=weather,
    )
