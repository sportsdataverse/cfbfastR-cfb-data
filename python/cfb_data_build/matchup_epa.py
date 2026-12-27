"""The six EPA columns of the matchup files, on one scale for every season (ACC-2026-0623).

``{off,def}_{epa,pass_epa,rush_epa}`` were means of CFBD's ``ppa``, as in the source
pipeline. CFBD repriced turnovers for 2026, so the level of those columns fell between 2025
and 2026 for reasons that have nothing to do with the teams. The ``EPA`` column of the
``cfbfastR_cfb_pbp`` release is not steady either: its 2026 file is scored with a newer
expected points model than 2014 to 2025. ``espn_cfb_adv_team_gamelog`` sums this repo's own
EPA over a team-game's passes and rushes, scored with ONE model for every season, so the
columns come from there: summed EPA over plays, across the games before this one.

Only those six columns are replaced. The other features, ``wepa`` included, still come from
:func:`cfb_data_build.matchup_features.team_game_features`, which also keeps computing the
source's ``ppa`` version for the R-parity tests. A row whose other features are null (a
team's opener) stays null here too, and so does one whose earlier games are all missing from
the game log.

The daily build writes the current season alone. Finished seasons are rebuilt from released
files, without a CFBD call, and one difference outside these columns stops every upload:

    python -m cfb_data_build.matchup_epa build --released DIR --base OUT -s 2014 -e 2025
    python -m cfb_data_build.matchup_epa publish --released DIR --base OUT -s 2014 -e 2025
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from cfb_data_build.derived import SPECS
from cfb_data_build.io import dataset_stem, write_dataset
from cfb_data_build.publish import publish_dataset, require_same_release
from cfb_data_build.summaries_republish import _moved

EPA_COLS = tuple(
    f"{s}_{m}" for s in ("off", "def") for m in ("epa", "pass_epa", "rush_epa")
)
#: non-null as soon as a team has one earlier play: a row without it has no features at all
HAS_BLOCK = "off_plays_per_game"
LINE_FLOOR = 2015  # the line reads the prior season, and the files start in 2014
#: old and new values rank teams alike (0.89 to 0.99 a season, 2014 to 2026); a swapped side
#: or a wrong team id does not come near this
MIN_CORRELATION = 0.8

_SUMS = ("pass_n", "pass_sum", "rush_n", "rush_sum")


def _team_games(log: pl.DataFrame) -> pl.DataFrame:
    """Per team-game: plays and summed EPA, for the offense and against the defense."""
    own = log.select(
        "game_id",
        "team_id",
        "opponent_id",
        _played=pl.col("start_date").str.slice(0, 10).str.to_date(),
        pass_n="passes",
        pass_sum="EPA_passing_overall",
        rush_n="rushes",
        rush_sum="EPA_rushing_overall",
    )
    faced = own.select(
        "game_id", team_id="opponent_id", **{f"def_{c}": c for c in _SUMS}
    )
    own = own.rename({c: f"off_{c}" for c in _SUMS}).drop("opponent_id")
    return own.join(faced, on=["game_id", "team_id"], how="left", validate="1:1")


def _epa_means() -> list[pl.Expr]:
    """The six columns over a group of team-games: summed EPA over plays."""
    out = []
    for side in ("off", "def"):
        parts = {
            f"{side}_epa": ("pass", "rush"),
            f"{side}_pass_epa": ("pass",),
            f"{side}_rush_epa": ("rush",),
        }
        for name, kinds in parts.items():
            total = pl.sum_horizontal(pl.col(f"{side}_{k}_sum").sum() for k in kinds)
            plays = pl.sum_horizontal(pl.col(f"{side}_{k}_n").sum() for k in kinds)
            out.append(pl.when(plays > 0).then(total / plays).alias(name))
    return out


def asof_epa(rows: pl.DataFrame, log: pl.DataFrame) -> pl.DataFrame:
    """The six columns per ``game_id, team_id``, from games dated strictly before it.

    ``rows`` needs ``game_id``, ``team_id`` and ``start_date`` (ISO text), one row per
    team-game. Its date wins over the log's for a game in both: a moved game must sit on the
    same day whichever side of the comparison it is on. A game never sees itself.
    """
    days = rows.select(
        "game_id", "team_id", _day=pl.col("start_date").str.slice(0, 10).str.to_date()
    )
    played = (
        _team_games(log)
        .join(
            days.unique("game_id").select("game_id", _moved_to="_day"),
            on="game_id",
            how="left",
        )
        .with_columns(_played=pl.coalesce("_moved_to", "_played"))
        .drop("game_id")
    )
    return (
        days.join(played, on="team_id")
        .filter(pl.col("_played") < pl.col("_day"))
        .group_by("game_id", "team_id")
        .agg(_epa_means())
    )


def season_epa(log: pl.DataFrame) -> pl.DataFrame:
    """The six columns per ``team_id`` over its whole season."""
    return _team_games(log).group_by("team_id").agg(_epa_means())


def with_epa(frame: pl.DataFrame, epa: pl.DataFrame, on: list[str]) -> pl.DataFrame:
    """``frame`` with its six EPA columns taken from ``epa``; rows, order and the rest stay."""
    mine = frame.join(
        epa.rename({c: f"_{c}" for c in EPA_COLS}),
        on=on,
        how="left",
        validate="m:1",
        maintain_order="left",
    )
    has_block = pl.col(HAS_BLOCK).is_not_null()
    return mine.with_columns(
        pl.when(has_block).then(pl.col(f"_{c}")).alias(c) for c in EPA_COLS
    ).select(frame.columns)


def load_gamelog(season: int) -> pl.DataFrame:
    """The released ``espn_cfb_adv_team_gamelog`` for one season."""
    from sportsdataverse.cfb import load_cfb_adv_team_gamelog

    return load_cfb_adv_team_gamelog([season])


def with_gamelog_epa(
    feats: pl.DataFrame, games: pl.DataFrame, season: int, *, whole_season: bool = False
) -> pl.DataFrame:
    """``team_game_features`` output with the season's own-EPA columns.

    ``feats`` is keyed by the display ``team`` name (and ``game_id``, unless
    ``whole_season``); ``games`` is the CFBD schedule with display names, which holds the ids.
    """
    log = load_gamelog(season)
    if not log.height and feats[HAS_BLOCK].count():
        # published anyway, every EPA column would be null
        raise RuntimeError(f"espn_cfb_adv_team_gamelog has no {season} games")
    teams = pl.concat(
        games.select("game_id", "start_date", team_id=f"{s}_id", team=f"{s}_team")
        for s in ("home", "away")
    )
    if whole_season:
        ids = (
            teams.join(feats, on="team", how="semi").select("team", "team_id").unique()
        )
        epa = season_epa(log).join(ids, on="team_id").drop("team_id")
        return with_epa(feats, epa, ["team"])
    keys = ["game_id", "team"]
    epa = asof_epa(teams, log).join(teams.drop("start_date"), on=["game_id", "team_id"])
    out = with_epa(feats, epa.drop("team_id"), keys)
    unknown = out.filter(
        pl.col(HAS_BLOCK).is_not_null() & pl.col("off_epa").is_null()
    ).height
    print(
        f"  matchup EPA {season}: {unknown} of {out.height} team-games have no earlier game in the game log"
    )
    return out


# --- finished seasons ------------------------------------------------------------------------


def line_epa(
    line: pl.DataFrame, feats: pl.DataFrame, prev: pl.DataFrame
) -> pl.DataFrame:
    """The line with its EPA columns refilled the way ``build_matchup_line`` fills them.

    ``feats`` is that season's ``cfb_matchup_features`` and ``prev`` the prior season's six
    columns per ``team_id``. Regular-season week 1, and a later opener (no earlier plays),
    take the prior season's values.
    """
    out = line
    week1 = (pl.col("week") == 1) & (pl.col("season_type") == "regular")
    for side in ("home", "away"):
        key = f"{side}_team_id"
        asof = feats.select(
            "game_id",
            pl.col("team_id").alias(key),
            _block=HAS_BLOCK,
            **{f"_asof_{c}": c for c in EPA_COLS},
        )
        full = prev.select(
            pl.col("team_id").alias(key), **{f"_prev_{c}": c for c in EPA_COLS}
        )
        out = out.join(
            asof, on=["game_id", key], how="left", validate="1:1", maintain_order="left"
        ).join(full, on=key, how="left", validate="m:1", maintain_order="left")
        no_prev = pl.col(f"prev_{side}_{HAS_BLOCK}").is_null()
        opener = week1 | pl.col("_block").is_null()
        out = out.with_columns(
            pl.when(~no_prev).then(pl.col(f"_prev_{c}")).alias(f"prev_{side}_{c}")
            for c in EPA_COLS
        )
        out = out.with_columns(
            pl.when(opener)
            .then(pl.col(f"prev_{side}_{c}"))
            .otherwise(pl.col(f"_asof_{c}"))
            .alias(f"{side}_{c}")
            for c in EPA_COLS
        ).select(line.columns)
    return out


def line_prev(line: pl.DataFrame) -> pl.DataFrame:
    """The prior-season EPA a line carries, back as one row per ``team_id``."""
    return pl.concat(
        line.select(team_id=f"{s}_team_id", **{c: f"prev_{s}_{c}" for c in EPA_COLS})
        for s in ("home", "away")
    ).unique()


def problems(old: pl.DataFrame, new: pl.DataFrame, epa: list[str]) -> list[str]:
    """Anything but the ``epa`` columns moving, or those not measuring the same teams."""
    if old.schema != new.schema or old.height != new.height:
        return ["rows or schema differ"]
    found = [
        f"{c} moved"
        for c in old.columns
        if c not in epa and _moved(old[c], new[c]).any()
    ]
    for c in epa:
        if new.filter(pl.col(c).is_nan() | pl.col(c).is_infinite()).height:
            found.append(f"{c} is not a number")
        r = (
            pl.DataFrame({"a": old[c], "b": new[c]})
            .drop_nulls()
            .select(pl.corr("a", "b"))
            .item()
        )
        if r is None or not r >= MIN_CORRELATION:
            found.append(f"{c}: correlation with the replaced column is {r}")
    return found


def _path(tree: Path, dataset: str, stem: str, season: int) -> Path:
    return tree / dataset / "parquet" / f"{dataset_stem(stem, season)}.parquet"


def _read(tree: Path, dataset: str, stem: str, season: int) -> pl.DataFrame:
    return pl.read_parquet(_path(tree, dataset, stem, season))


def build_season(season: int, released: Path, base: Path) -> list[str]:
    """Rebuild and write both of a season's files from released ones; returns the problems."""

    def read(name: str, year: int = season) -> pl.DataFrame:
        return _read(released, SPECS[name].dataset, SPECS[name].stem, year)

    old = read("matchup_features")
    epa = asof_epa(old.select("game_id", "team_id", "start_date"), read("gamelog"))
    new = with_epa(old, epa, ["game_id", "team_id"])
    done = [("matchup_features", old, new, list(EPA_COLS))]
    found = []
    if season >= LINE_FLOOR:
        line = read("matchup_line")
        cols = [
            f"{p}{s}_{c}"
            for p in ("", "prev_")
            for s in ("home", "away")
            for c in EPA_COLS
        ]
        # first with the released values: the refill must reproduce the released line
        same = line_epa(line, old, line_prev(line))
        found += [
            f"the refill does not reproduce the released {c}"
            for c in cols
            if _moved(line[c], same[c]).any()
        ]
        full = line_epa(line, new, season_epa(read("gamelog", season - 1)))
        done.append(("matchup_line", line, full, cols))
    for name, before, after, cols in done:
        found += [f"{name}: {p}" for p in problems(before, after, cols)]
        write_dataset(after, SPECS[name].dataset, season, SPECS[name].stem, base=base)
        lost = max((before[c].is_not_null() & after[c].is_null()).sum() for c in cols)
        print(
            f"{season} {name}: {after.height} rows, pass EPA "
            f"{before[cols[1]].mean():.3f} to {after[cols[1]].mean():.3f}, "
            f"at most {lost} rows without an earlier game in the log",
            flush=True,
        )
    for p in found:
        print(f"::error::{season} {p}", flush=True)
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("build", "publish"))
    ap.add_argument("-s", "--start-year", type=int, required=True)
    ap.add_argument("-e", "--end-year", type=int, required=True)
    ap.add_argument("--base", type=Path, required=True, help="the rebuilt tree")
    ap.add_argument("--released", type=Path, help="the released parquets")
    ap.add_argument(
        "--dry-run", action="store_true", help="publish: name the uploads only"
    )
    args = ap.parse_args(argv)
    seasons = range(args.start_year, args.end_year + 1)
    if args.released is None and not (args.action == "publish" and args.dry_run):
        ap.error("--released is needed")
    if args.action == "build":
        bad = [p for s in seasons for p in build_season(s, args.released, args.base)]
        return 1 if bad else 0
    for season in seasons:
        for name in ("matchup_features", "matchup_line"):
            if name == "matchup_line" and season < LINE_FLOOR:
                continue
            spec = SPECS[name]
            if not args.dry_run:
                was = _path(args.released, spec.dataset, spec.stem, season)
                require_same_release(spec, season, was, base=args.base)
            publish_dataset(SPECS[name], season, base=args.base, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
