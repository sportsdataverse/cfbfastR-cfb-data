"""What a transfer was rated when he moved, for ``cfb_team_portal`` (NM-1060).

sdv-py's ``cfb_transfer_moves`` values every mover by the stars of his recruiting class. CollegeFootballData
lists the transfer portal since 2021 with 247's rating of each transfer, so from then on a mover takes the
stars he had for that move. One whom it lists without stars, or doesn't list, keeps those from signing.
"""

from __future__ import annotations

import polars as pl

from cfb_data_build.matchup_side import _cfbd, fetch_cfbd_teams
from cfb_data_build.recruit_signing import _keyed

#: CFBD's first portal season
FIRST_PORTAL = 2021
MOVE = ["player_id", "prior_team_id"]
_SCHEMA = {
    "name": pl.Utf8,
    "origin": pl.Int64,
    "destination": pl.Int64,
    "stars": pl.Int64,
}


def portal_entries(rows: list[dict], teams: list[dict]) -> pl.DataFrame:
    """CFBD's rated portal entries of a season, with ESPN's team ids."""
    ids = {t["school"]: int(t["id"]) for t in teams}
    frame = pl.DataFrame(
        [
            {
                "name": f"{r.get('firstName') or ''} {r.get('lastName') or ''}",
                "origin": ids.get(r.get("origin")),
                "destination": ids.get(r.get("destination")),
                "stars": r.get("stars"),
            }
            for r in rows
        ],
        schema=_SCHEMA,
    )
    return _keyed(frame, "name").filter(pl.col("stars") > 0)


def fetch_portal(season: int) -> pl.DataFrame:
    """A season's entries. Raises when there is almost nobody: every mover would fall back to signing."""
    rows = _cfbd(f"/player/portal?year={season}")
    if len(rows) < 500:
        raise ValueError(f"CFBD has {len(rows)} portal entries for {season}")
    return portal_entries(rows, fetch_cfbd_teams(season))


def rated_movers(
    moves: pl.DataFrame, rosters: pl.DataFrame, entries: pl.DataFrame
) -> pl.DataFrame:
    """The movers CFBD rates for their move: player, old team, ``stars``.

    An entry is a mover's when name and old school find exactly one of each, else when name and new
    school do."""
    names = _keyed(
        rosters.select(
            pl.col("athlete_id").cast(pl.Int64).cast(pl.Utf8).alias("player_id"),
            name=pl.concat_str(
                pl.col("first_name", "last_name").fill_null(""), separator=" "
            ),
        ).unique("player_id", keep="first", maintain_order=True),
        "name",
    ).select("player_id", "key")
    movers = (
        moves.filter(pl.col("direction") == "in")
        .select(
            *MOVE,
            origin=pl.col("prior_team_id").cast(pl.Int64),
            destination=pl.col("team_id").cast(pl.Int64),
        )
        .join(names, on="player_id", how="left")
    )
    for school in ("origin", "destination"):
        by = ["key", school]
        one = entries.drop_nulls(by).unique([*by, "stars"]).unique(by, keep="none")
        alone = pl.col("player_id").n_unique().over(by) == 1
        movers = movers.join(
            one.select(*by, pl.col("stars").alias(f"by_{school}")), on=by, how="left"
        ).with_columns(pl.when(alone).then(f"by_{school}").alias(f"by_{school}"))
    return (
        movers.with_columns(stars=pl.coalesce("by_origin", "by_destination"))
        .drop_nulls("stars")
        .unique(MOVE, keep="first", maintain_order=True)
        .select(*MOVE, "stars")
    )


def with_transfer_ratings(
    moves: pl.DataFrame, rated: pl.DataFrame, points: dict[int, float]
) -> pl.DataFrame:
    """``moves`` with the ``talent_points`` of the transfer's own stars, where he is in ``rated``.

    Both sides of a move take the same points. Rows and columns stay as they are."""
    now = rated.select(
        *MOVE,
        moved_at=pl.col("stars").replace_strict(points, return_dtype=pl.Float64),
    )
    return moves.join(now, on=MOVE, how="left", maintain_order="left").select(
        pl.coalesce("moved_at", "talent_points").alias(c) if c == "talent_points" else c
        for c in moves.columns
    )


def transfer_ratings(
    moves: pl.DataFrame, rosters: pl.DataFrame, season: int
) -> pl.DataFrame:
    """``moves`` of one season, each player valued at the time of that move; before 2021 as they come."""
    from sportsdataverse.cfb.cfb_projection_constants import get_constants

    if season < FIRST_PORTAL:
        return moves
    rated = rated_movers(moves, rosters, fetch_portal(season))
    out = with_transfer_ratings(moves, rated, get_constants("fbs").star_points)
    movers = moves.filter(pl.col("direction") == "in").unique(MOVE).height
    changed = (out["talent_points"] != moves["talent_points"]).sum()
    print(
        f"  cfb_team_portal {season}: {rated.height} of {movers} movers rated for the move; "
        f"{changed} of {moves.height} rows change value",
        flush=True,
    )
    return out
