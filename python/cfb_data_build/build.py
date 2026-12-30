"""Per-season build driver -- polars port of ``build_season``.

Enumerate season game ids -> fetch/read each ``final.json`` -> reshape per the
:class:`~cfb_data_build.config.DatasetSpec` -> drift-safe union -> write -> (opt)
publish. Port of ``R/_data_utils.R:184-199``. Reuses
:func:`cfb_data_ingest.fetch.fetch_final` and
:func:`cfb_data_ingest.schedule.season_game_ids` for the network/enumeration
layer (kept isolated, exactly as the R side isolates ``fetch_*``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
from cfb_data_ingest.fetch import fetch_final
from cfb_data_ingest.play_metadata import PlayMetadataError
from cfb_data_ingest.schedule import default_schedule, season_game_ids

from cfb_data_build import reshapers
from cfb_data_build.coach_games import game_coaches
from cfb_data_build.config import REGISTRY, DatasetSpec
from cfb_data_build.io import conform_ids, dataset_stem, write_dataset
from cfb_data_build.reshape import bind_games, flat_block_frame
from cfb_data_build.tendencies import (
    coach_careers,
    coach_tendencies,
    require_coaches,
    team_tendencies,
)

# ESPN's advBoxScore blocks put a team ID in `pos_team` / `def_pos_team` -- a
# name-shaped column. We surface the ID as `<col>_id` and fill `<col>` with the
# readable display name, so the column finally means what it is named.
_TEAM_ID_COLS = ("pos_team", "def_pos_team")


# Team-name map per (schedule source, season), cached for the PROCESS. A
# multi-season run (`-s 2004 -e 2025`, what the daily cron uses) would otherwise
# rescan the schedule parquet once per dataset-season -- 220 scans instead of 22.
_TEAM_NAME_CACHE: dict[tuple[str, int], pl.DataFrame] = {}


def _team_names(schedule_path_or_url: str | Path | None, season: int) -> pl.DataFrame:
    """``(team_id, team_name)`` for one season, unioned over the home and away sides.

    The schedule master stores ``home_id`` / ``away_id`` as **String** while the
    advBoxScore blocks emit ``pos_team`` as **Int64**, so both sides are cast to
    Int64 before they are ever used as a join key (a raw join would silently
    match nothing).
    """
    src = (
        str(schedule_path_or_url) if schedule_path_or_url is not None else default_schedule()
    )
    cached = _TEAM_NAME_CACHE.get((src, season))
    if cached is not None:
        return cached
    lf = pl.scan_parquet(src).filter(pl.col("season") == season)
    sides = [
        lf.select(
            pl.col(f"{side}_id").cast(pl.Int64, strict=False).alias("team_id"),
            pl.col(f"{side}_display_name").cast(pl.Utf8).alias("team_name"),
        )
        for side in ("home", "away")
    ]
    names = pl.concat(sides).drop_nulls("team_id").unique(subset=["team_id"]).collect()
    _TEAM_NAME_CACHE[(src, season)] = names
    return names


def _resolve_team_names(
    df: pl.DataFrame, season: int, schedule: str | Path | None
) -> pl.DataFrame:
    """Split ``pos_team`` / ``def_pos_team`` into ``<col>_id`` + readable ``<col>``.

    No-op when the frame carries neither column or the season has no schedule
    rows, so a dataset without a possession team is untouched. The id column is
    kept adjacent to the name in the original position rather than appended, so
    the column order stays readable.
    """
    present = [c for c in _TEAM_ID_COLS if c in df.columns]
    if not present or df.height == 0:
        return df
    names = _team_names(schedule, season)
    if names.height == 0:
        print(f"  team names: no schedule rows for {season}, leaving {present} as ids")
        return df
    order: list[str] = []
    for col in df.columns:
        order.extend([f"{col}_id", col] if col in present else [col])
    for col in present:
        df = df.with_columns(
            pl.col(col).cast(pl.Int64, strict=False).alias(f"{col}_id")
        ).drop(col)
        df = df.join(
            names.rename({"team_id": f"{col}_id", "team_name": col}),
            on=f"{col}_id",
            how="left",
        )
        hit = df[col].drop_nulls().len() / df.height
        print(f"  {col}: {hit:.1%} of rows resolved to a team name")
    return df.select(order)


def _release_schedule(season: int) -> pl.DataFrame | None:
    """The published ``cfb_schedules`` season (sdv-py ``load_cfb_schedule``), or ``None``."""
    from sportsdataverse.cfb import load_cfb_schedule

    from cfb_data_build.derived import _retry

    return _retry(
        lambda: load_cfb_schedule(seasons=[season]), what=f"cfb_schedules {season}"
    )


def _context_schedule(season: int, base: str | Path) -> pl.DataFrame | None:
    """The season's ``cfb_schedules`` for the tendencies game-context splits.

    The tracked ``{base}/cfb_schedules`` parquet first (the daily driver's own
    last build), else the published release. Neither -> ``None`` and a warning:
    the season still builds, without the context columns.
    """
    local = Path(base) / "cfb_schedules" / "parquet" / f"cfb_schedules_{season}.parquet"
    sched = pl.read_parquet(local) if local.is_file() else _release_schedule(season)
    if sched is None or sched.height == 0:
        print(f"  context: no cfb_schedules for {season}; no game-context splits")
        return None
    return sched


def _resolve_block(game: dict[str, Any], path: tuple[str, ...]) -> Any:
    """Navigate a nested key path to a block; ``None`` if any level is missing."""
    node: Any = game
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
        if node is None:
            return None
    return node


def build_dataset_frame(
    spec: DatasetSpec, game: dict[str, Any], *, output: str = "default"
) -> pl.DataFrame:
    """Reshape one game's payload into the dataset's per-game frame (the ``reshape_fn``).

    ``output`` selects the pbp column tier (see
    :func:`cfb_data_build.pbp.apply_pbp_output_schema`); every other reshaper
    ignores it.

    PUBLISH espn_cfb_pbp WITH ``output="full"``. The ``default`` tier drops
    ``sack_vec`` (via ``PBP_DROP_REDUNDANT``), which ``team_summaries`` and
    ``summaries_input`` both consume -- publishing a default-tier pbp would
    break the summaries rebuild that reads it back.
    """
    if spec.usage_section is not None:
        return flat_block_frame(_usage_box(game).get(spec.usage_section), game)
    if spec.tendencies in ("team", "coach"):
        # the season's full-tier plays; the tendencies cut happens after bind
        return reshapers.RESHAPERS["pbp"](game, output="full")
    if spec.tendencies == "careers":
        raise ValueError(
            "coach_careers is cut from the written coach seasons; use build_careers"
        )
    if spec.reshaper is not None:
        fn = reshapers.RESHAPERS[spec.reshaper]
        return fn(game, output=output) if spec.reshaper == "pbp" else fn(game)
    if spec.block is not None:
        return flat_block_frame(_resolve_block(game, spec.block), game)
    raise ValueError(f"{spec.dataset}: spec has neither block nor reshaper")


# Usage box per game, memoised for the PROCESS so the 22 usage datasets of a
# season compute it once per final. The daily driver builds them in one
# invocation (`--dataset $PY_USAGE`); one process per dataset recomputed it 22x.
_USAGE_CACHE: dict[int, dict[str, list[dict[str, Any]]]] = {}


def _usage_box(game: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    key = int(game["id"])
    if key not in _USAGE_CACHE:
        from sportsdataverse.football.usage_box import create_usage_box

        plays = game.get("plays") or []
        parts = game.get("play_participants") or []
        if len(_USAGE_CACHE) > 2000:
            _USAGE_CACHE.clear()
        _USAGE_CACHE[key] = create_usage_box(
            pl.from_dicts(plays, infer_schema_length=None) if plays else pl.DataFrame(),
            pl.from_dicts(parts, infer_schema_length=None) if parts else None,
            league="cfb",
            # the stored participants predate *_position_id; the game roster
            # carries every athlete's position, so position groups come from it
            rosters=game.get("game_rosters"),
        )
    return _USAGE_CACHE[key]


# Released game-ids per season, cached for the PROCESS. The fan-out runs 10
# adv_* datasets x 22 seasons; without this the release parquet (~34 MB) would
# be re-downloaded 220 times (~7.5 GB) instead of 22.
_RELEASE_IDS_CACHE: dict[int, set[int]] = {}


def _union_release_ids(
    spec: DatasetSpec, season: int, ids: list[int], cache: Path
) -> list[int]:
    """Add game ids the CURRENT release has but the schedule master does not list.

    The master is not a superset of what was published: sampled 2004-2024 it
    misses 160 released games (2012: 54, 2008: 49, 2016: 33), while 2004's
    release conversely has FEWER games than the master. Enumerating from the
    master alone would silently DROP those games from the republished dataset,
    so a consumer querying one today would find it gone tomorrow.

    Only ids with a cached ``final.json`` can actually contribute rows; the rest
    are reported so the shortfall is visible rather than silent.
    """
    cached = _RELEASE_IDS_CACHE.get(season)
    if cached is None:
        try:
            import sportsdataverse.cfb as cfb

            released = cfb.load_cfb_pbp([season])
        except Exception as exc:  # noqa: BLE001 - never let this abort a build
            print(
                f"{spec.dataset} {season}: release id-union skipped ({type(exc).__name__})"
            )
            return ids

        import polars as _pl

        cached = {
            x for x in released["game_id"].cast(_pl.Int64).to_list() if x is not None
        }
        _RELEASE_IDS_CACHE[season] = cached
    released_ids = cached

    extra = sorted(released_ids - set(ids))
    if not extra:
        return ids
    have = [g for g in extra if (cache / f"{g}.json").exists()]
    print(
        f"{spec.dataset} {season}: +{len(have)} release-only games recovered "
        f"({len(extra) - len(have)} released ids have no cached final -- still absent)"
    )
    return list(ids) + have


def _season_parquet(spec: DatasetSpec, season: int, base: str | Path) -> Path:
    """Where :func:`write_dataset` puts a season's parquet."""
    return Path(base) / spec.dataset / "parquet" / f"{dataset_stem(spec.stem, season)}.parquet"


def pbp_drift(df: pl.DataFrame, season: int, *, base: str | Path = "cfb") -> None:
    """Record how a season pbp frame just written differs from the published one.

    Runs on every pbp build, published or not: under ``CFB_GATE=1`` the pbp is
    built here and uploaded later by :mod:`cfb_data_build.gate`.
    """
    from cfb_data_build import qa as _qa

    spec = REGISTRY["pbp"]
    _qa.record_drift(
        conform_ids(df),
        _season_parquet(spec, season, base),
        _qa.published_url(spec.tag, spec.stem, season),
    )


def qa_sidecar(
    qa_df: pl.DataFrame, season: int, *, base: str | Path = "cfb"
) -> "Path":
    """Write the season's QA ``_summary.json``: the aggregate + the drift gate.

    Report-only, and best-effort about its inputs. The drift findings are the
    ones the pbp build recorded before it published (:func:`pbp_drift`); with
    none for the season parquet on disk the list is empty and
    ``drift_checked`` is ``False``. A 0-row ``qa_df`` -- a preseason build,
    where no game has finished -- carries no columns at all, so the stamp is
    read defensively and the summary is the empty one (``games`` 0, the shares
    ``null``, ``counts_by_rule`` {}). Nothing here can fail a build.
    """
    from cfb_data_build import qa as _qa

    drift = _qa.read_drift(_season_parquet(REGISTRY["pbp"], season, base))
    stamps = (
        qa_df.get_column("processing_version").drop_nulls().to_list()
        if "processing_version" in qa_df.columns
        else []
    )
    version = stamps[0] if stamps else "unknown"
    summary = _qa.season_summary(qa_df, season, processing_version=version, drift=drift)
    _qa.log_summary(summary)
    out = _season_parquet(REGISTRY["qa"], season, base)
    return _qa.write_summary(summary, _qa.summary_path(out))


def build_season(
    spec: DatasetSpec,
    season: int,
    *,
    cache_dir: str | Path,
    schedule: str | Path | None = None,
    fetch: bool = True,
    publish: bool = False,
    base: str | Path = "cfb",
    output: str = "default",
    include_release_ids: bool = False,
) -> pl.DataFrame:
    """Build (and optionally publish) one dataset for one season.

    Args:
        spec: the dataset to build.
        season: season year.
        cache_dir: directory of cached ``{game_id}.json`` payloads.
        schedule: schedule master path/URL (``None`` -> the default raw URL).
        fetch: when ``True``, download any missing games into ``cache_dir`` first.
        publish: when ``True`` and the frame is non-empty, upload to the release.
        base: output root (``cfb`` by default).

    Returns:
        The bound, written per-season frame (possibly empty).
    """
    if fetch:
        fetch_final([season], cache_dir, schedule=schedule)
    ids = season_game_ids(schedule, [season])
    if include_release_ids:
        ids = _union_release_ids(spec, season, ids, Path(cache_dir))
    cache = Path(cache_dir)
    frames: list[pl.DataFrame | None] = []
    for gid in ids:
        path = cache / f"{gid}.json"
        if not path.exists():
            continue
        try:
            game = json.loads(path.read_text(encoding="utf-8"))
            frames.append(build_dataset_frame(spec, game, output=output))
        except PlayMetadataError as exc:
            # Publishing the other games would silently remove this game from the release.
            raise PlayMetadataError(f"{spec.dataset} {gid}: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 — one bad game cannot abort the season
            print(f"{spec.dataset} {gid}: {exc}")
    df = bind_games(frames)
    if spec.aggregate and df.height:
        from sportsdataverse.football.usage_box import aggregate_usage_box

        df = aggregate_usage_box(spec.usage_section, [df])  # type: ignore[arg-type]
    if spec.tendencies == "team":
        df = team_tendencies(df, _context_schedule(season, base))
    elif spec.tendencies == "coach":
        coaches = require_coaches(
            game_coaches(season, schedule if schedule is not None else default_schedule()),
            season,
        )
        print(f"  coaches: {coaches.height} attributed team-games for {season}")
        if df.height:
            unnamed = set(df["game_id"].cast(pl.Int64)) - set(coaches["game_id"])
            if unnamed:
                print(f"  coaches {season}: plays of {len(unnamed)} game(s) have no known coach: {sorted(unnamed)[:10]}")
        df = coach_tendencies(df, coaches, _context_schedule(season, base))
    df = _resolve_team_names(df, season, schedule)
    if spec.dataset == "adv_defensive_players":
        from cfb_data_build.defensive_box_fill import fill_season

        df = fill_season(df, season, base)
    print(f"{spec.dataset} {season}: {df.height} rows from {len(ids)} games")
    write_dataset(df, spec.dataset, season, spec.stem, base=base)
    if spec.dataset == "pbp" and df.height > 0:
        pbp_drift(df, season, base=base)  # before the upload below: it replaces the file compared
    if spec.dataset == "qa":
        qa_sidecar(df, season, base=base)
    if publish and df.height > 0:
        from cfb_data_build.publish import publish_dataset

        publish_dataset(spec, season, base=base)
    return df


def build_careers(*, base: str | Path = "cfb", publish: bool = False) -> pl.DataFrame:
    """``coach_careers`` from every ``coach_tendencies`` season parquet under ``base``.

    Season-less (one file), so it is built once per run, after the coach
    seasons; a partial tree yields partial careers and says so.
    """
    spec = REGISTRY["coach_careers"]
    src = REGISTRY["coach_tendencies"]
    files = sorted((Path(base) / src.dataset / "parquet").glob(f"{src.stem}_*.parquet"))
    seasons = [f.stem.rsplit("_", 1)[-1] for f in files]
    df = coach_careers(files)
    print(f"coach_careers: {df.height} coaches from {len(files)} season(s) {seasons}")
    write_dataset(df, spec.dataset, None, spec.stem, base=base)
    if publish and df.height > 0:
        from cfb_data_build.publish import publish_dataset

        publish_dataset(spec, None, base=base)
    return df


def build_rosters_season(
    season: int, *, base: str | Path = "cfb", publish: bool = False
) -> pl.DataFrame:
    """Season roster = dedup of the already-built game_rosters parquet (R espn_cfb_08).

    rosters is DERIVED from the whole-season game_rosters output (not per game),
    so build game_rosters for the season first. Reads its parquet, derives one
    row per athlete-team (latest game), writes + optionally publishes.
    """
    spec = REGISTRY["rosters"]
    gr_path = Path(base) / "game_rosters" / "parquet" / f"game_rosters_{season}.parquet"
    if not gr_path.exists():
        print(
            f"rosters {season}: no game_rosters parquet at {gr_path} (build game_rosters first)"
        )
        return pl.DataFrame()
    gr = pl.read_parquet(gr_path)
    df = reshapers.derive_rosters(gr)
    print(
        f"rosters {season}: {df.height} athlete-team rows (from {gr.height} game-roster rows)"
    )
    write_dataset(df, spec.dataset, season, spec.stem, base=base)
    if publish and df.height > 0:
        from cfb_data_build.publish import publish_dataset

        publish_dataset(spec, season, base=base)
    return df


def build_dataset(
    dataset: str,
    start_year: int,
    end_year: int,
    *,
    cache_dir: str | Path,
    schedule: str | Path | None = None,
    fetch: bool = True,
    publish: bool = False,
    base: str | Path = "cfb",
    output: str = "default",
    include_release_ids: bool = False,
) -> None:
    """Build a dataset across an inclusive season range (the R script ``main`` loop).

    ``output`` is the pbp column tier; publish espn_cfb_pbp with ``"full"``.
    """
    # rosters is a season-level derive over the game_rosters output, not a
    # per-game build -- route it to its dedicated season builder.
    if dataset == "rosters":
        for season in range(start_year, end_year + 1):
            build_rosters_season(season, base=base, publish=publish)
        return
    if (
        dataset == "coach_careers"
    ):  # one season-less file over every written coach season
        build_careers(base=base, publish=publish)
        return
    spec = REGISTRY[dataset]
    for season in range(start_year, end_year + 1):
        build_season(
            spec,
            season,
            cache_dir=cache_dir,
            schedule=schedule,
            fetch=fetch,
            output=output,
            include_release_ids=include_release_ids,
            publish=publish,
            base=base,
        )
