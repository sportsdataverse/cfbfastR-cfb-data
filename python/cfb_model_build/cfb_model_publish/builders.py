"""Build SDV-native CFB dataset parquet for the model-dataset release tags.

Thin orchestration over the ``sportsdataverse.cfb`` compute surface, mirroring
``nflverse-dev/nfl-data/python/nfl_model_publish/builders.py``:

* :func:`build_ratings` -> one ``cfb_ratings_{season}.parquet`` per season,
  plus a single ``cfb_ratings_card.json`` provenance sidecar.

The heavy lifting (loading the released play-by-play, the opponent-adjusted
ridge, FEI, special teams) lives in ``sportsdataverse.cfb.cfb_ratings``; this
module only sequences seasons, materializes frames to disk, and reports row
counts so the CLI can print a one-line summary.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import polars as pl
from sportsdataverse._rds import write_rds

from cfb_data_build.io import conform_ids

# One row per team per season, so a season that produces nothing is a real
# failure (an empty/absent pbp asset), not a quiet zero-row parquet. sdv-py's
# `cfb_ratings` returns a correctly-typed empty frame rather than raising when
# the season has no published asset -- catch that here instead of publishing it.
MIN_SEASON = 2004


def build_ratings(seasons: list[int], out_dir, *, compute=None) -> list[dict]:
    """Build per-season CFB ratings and write ``cfb_ratings_{season}.parquet``.

    Args:
        seasons: Seasons to build (one parquet per season).
        out_dir: Output directory (created if absent).
        compute: Injectable ``cfb_ratings``-shaped callable, for hermetic tests.
            Defaults to ``sportsdataverse.cfb.cfb_ratings``.

    Returns:
        List of ``{"season": int, "rows": int, "path": str}`` dicts, one per
        season, in input order.

    Raises:
        ValueError: If a season is below :data:`MIN_SEASON`, or if a season
            yields zero rows (an empty pbp asset -- publishing it would ship a
            silently-empty tag).
    """
    if compute is None:
        from sportsdataverse.cfb import cfb_ratings as compute

    too_old = [s for s in seasons if s < MIN_SEASON]
    if too_old:
        raise ValueError(
            f"cfb_ratings: seasons {too_old} predate the {MIN_SEASON} pbp floor"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for season in seasons:
        df = compute(season)
        if df.height == 0:
            raise ValueError(
                f"cfb_ratings: season {season} produced 0 rows -- refusing to publish an empty tag"
            )
        # sdv-py types team_id as text; the releases publish it Int64 (NM-0543)
        df = conform_ids(df)
        # Every release ships parquet + csv + rds (program plan P7). The upload
        # glob is cfb_ratings_*.* so all three ship without a publisher change;
        # this tag previously carried 22 parquet and ZERO csv/rds.
        path = out_dir / f"cfb_ratings_{season}.parquet"
        df.write_parquet(path)
        df.write_csv(out_dir / f"cfb_ratings_{season}.csv")
        write_rds(df, out_dir / f"cfb_ratings_{season}.rds")
        results.append({"season": season, "rows": df.height, "path": str(path)})
        print(f"ratings: season={season} rows={df.height} -> {path} (+csv +rds)")
    return results


def _season_rows(results: list[dict], published: dict[int, int] | None) -> dict:
    """A card's ``seasons`` and ``rows_by_season``: the tag's published seasons, then this run's over them."""
    rows = {**(published or {}), **{r["season"]: r["rows"] for r in results}}
    return {"seasons": sorted(rows), "rows_by_season": {str(s): rows[s] for s in sorted(rows)}}


def write_ratings_card(results: list[dict], out_dir, published: dict[int, int] | None = None) -> Path:
    """Write the ``cfb_ratings`` model card next to the season parquet.

    Carries the parity anchors the ratings were gated on, so a consumer can
    tell which oracle values this tag's numbers were validated against.
    ``published`` is the rows of the seasons already on the tag
    (:func:`.artifacts.published_season_rows`), so a one-season run keeps them listed.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    card = {
        "tag": "cfb_ratings",
        "grain": "one row per team per season",
        "source": "sdv-py sportsdataverse.cfb.cfb_ratings() over the released espn_cfb_pbp asset",
        **_season_rows(results, published),
        "parity_anchors_2023": {
            "note": "Spearman vs published oracles, measured on the released pbp (not the fixture)",
            "adj_net_vs_espn_fpi": 0.9259,
            "adj_net_vs_sp_plus_overall": 0.9355,
            "adj_off_epa_vs_sp_plus_off": 0.8464,
            "adj_def_epa_vs_sp_plus_def": 0.7929,
            "fei_net_vs_fei": 0.9644,
        },
        "notes": [
            "adj_net is offense-minus-defense only; special teams is a separate column.",
            "def_rank is a dense rank ascending -- fewer EPA allowed ranks better.",
            "Team set is every team with competitive scrimmage plays, FCS included;"
            " only ~133 of them join the FBS-only published oracles.",
        ],
    }
    path = out_dir / "cfb_ratings_card.json"
    path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"card: {path}")
    return path


# cfbfastR-data's player_stats floor is 2014, returning production needs the
# prior season's stats, and the ridge needs at least one trainable prior
# season -- so 2016 is the earliest target that can produce a projection.
MIN_SEASON_RECRUITING = 2016


def build_recruiting(seasons: list[int], out_dir, *, compute=None) -> list[dict]:
    """Build per-season projections and write ``cfb_recruiting_proj_{season}.parquet``.

    Args:
        seasons: Target seasons to project (one parquet per season).
        out_dir: Output directory (created if absent).
        compute: Injectable ``cfb_recruiting_projection``-shaped callable, for
            hermetic tests. Defaults to
            ``sportsdataverse.cfb.cfb_recruiting_projection``.

    Returns:
        List of ``{"season": int, "rows": int, "path": str}`` dicts, one per
        season, in input order.

    Raises:
        ValueError: If a season is below :data:`MIN_SEASON_RECRUITING`, or if a
            season yields zero rows (no trainable history / no recruit feed --
            publishing it would ship a silently-empty tag).
    """
    if compute is None:
        from sportsdataverse.cfb import cfb_recruiting_projection as compute

    too_old = [s for s in seasons if s < MIN_SEASON_RECRUITING]
    if too_old:
        raise ValueError(
            f"cfb_recruiting_proj: seasons {too_old} predate the "
            f"{MIN_SEASON_RECRUITING} floor (player_stats starts 2014 and the "
            "as-of ridge needs a trainable prior season)"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for season in seasons:
        df = compute(season)
        if df.height == 0:
            raise ValueError(
                f"cfb_recruiting_proj: season {season} produced 0 rows -- "
                "refusing to publish an empty tag"
            )
        df = conform_ids(df)  # as in build_ratings
        path = out_dir / f"cfb_recruiting_proj_{season}.parquet"
        df.write_parquet(path)
        results.append({"season": season, "rows": df.height, "path": str(path)})
        print(f"recruiting: season={season} rows={df.height} -> {path}")
    return results


def write_recruiting_card(results: list[dict], out_dir, published: dict[int, int] | None = None) -> Path:
    """Write the ``cfb_recruiting_proj`` model card next to the season parquet.

    Carries the T2.2 gate anchors and the documented data caveats so a consumer
    can tell what this tag's projections were validated against. ``published``
    is as in :func:`write_ratings_card`.
    """
    from importlib import import_module

    # the module, not the package attribute of the same name (the function)
    features = import_module("sportsdataverse.cfb.cfb_recruiting_projection").FEATURES
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    card = {
        "tag": "cfb_recruiting_proj",
        "grain": "one row per team per target season",
        "source": (
            "sdv-py sportsdataverse.cfb.cfb_recruiting_projection() -- an as-of "
            "ridge from preseason roster features to team-season outcomes"
        ),
        "features": list(features),
        **_season_rows(results, published),
        "gate_anchors_t22": {
            "note": "T2.2 oracle gates; wins MAE gated on the FBS 2018-2023 backtest window",
            "talent_spearman": 0.896,
            "retention_spearman": 0.229,
            "wins_mae_floor": 2.35,
        },
        "notes": [
            "pred_net_epa is null by design -- the adjusted-EPA target's hosted"
            " pbp source 404s (documented data block, not faked).",
            "The fit is strictly as-of: projecting season S trains only on"
            " seasons < S, so early seasons (2016-2017) train on fewer than the"
            " default six prior seasons and sit outside the validated window.",
            "Inputs are the published cfb_team_talent and cfb_returning_production"
            " releases plus ESPN schedules (results); no API key required.",
            "Seasons are built in separate runs, each on the inputs published at"
            " that time, so a rebuild of an older season can differ slightly.",
        ],
    }
    path = out_dir / "cfb_recruiting_proj_card.json"
    path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"card: {path}")
    return path


#: Drive-resample seed for ``cfb_player_war`` (sdv-py's default), fixed so a republish
#: reproduces the intervals; sdv-py draws each season from ``(seed, season)``.
PLAYER_WAR_SEED = 2018
PBP_TAG = "espn_cfb_pbp"


def player_war_season(season: int, *, n_boot: int) -> pl.DataFrame:
    """One regular season's cfbWAR from the released pbp; sdv-py loads the rosters and schedule."""
    from sportsdataverse.cfb import cfb_player_war, load_cfb_pbp
    from sportsdataverse.cfb.cfb_player_war import PBP_COLUMNS

    pbp = load_cfb_pbp([season])
    # keep only what the model reads, so the ~370-column season frame is freed before the fits
    pbp = pbp.select([c for c in (*PBP_COLUMNS, "fixed_drive") if c in pbp.columns])
    return cfb_player_war(pbp, n_boot=n_boot, seed=PLAYER_WAR_SEED)


def _below_normal_priority() -> None:
    """Pool initializer: each season worker yields the CPU to Plex and the scheduled pull job."""
    try:
        import psutil
    except (
        ImportError
    ):  # the CLI help documents the `start /belownormal` wrapper instead
        return
    psutil.Process().nice(
        getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10)
    )  # Windows class, else nice 10


#: Thread-pool variables capped per season worker so the pool does not oversubscribe the cores.
THREAD_VARS = (
    "POLARS_MAX_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def sdv_py_provenance() -> dict:
    """The installed sportsdataverse-py: its git commit (``direct_url.json``) and version.

    The version is ``sportsdataverse.__version__`` when the package defines one (c396b0a4 does
    not), else the distribution metadata's.
    """
    from importlib.metadata import PackageNotFoundError, distribution

    import sportsdataverse

    version = getattr(sportsdataverse, "__version__", None)
    try:
        dist = distribution("sportsdataverse")
    except PackageNotFoundError:
        raw, why = None, "no sportsdataverse distribution metadata"
    else:
        raw, why = (
            dist.read_text("direct_url.json"),
            "no direct_url.json: not a direct (git) install",
        )
        version = version or dist.version
    commit = (json.loads(raw).get("vcs_info") or {}).get("commit_id") if raw else None
    if raw and not commit:
        why = "direct_url.json has no vcs_info.commit_id: not a git install"
    out = {"commit": commit or "unknown", "version": version or "unknown"}
    return out if commit else {**out, "commit_reason": why}


def _write_frame(df: pl.DataFrame, out_dir: Path, stem: str) -> Path:
    """parquet + csv + rds, as every release ships (program plan P7)."""
    path = out_dir / f"{stem}.parquet"
    df.write_parquet(path)
    df.write_csv(out_dir / f"{stem}.csv")
    write_rds(df, out_dir / f"{stem}.rds")
    return path


def build_player_war(
    seasons: list[int], out_dir, *, n_boot: int, workers: int, compute=None
) -> list[dict]:
    """Build per-season cfbWAR, write ``cfb_player_war_{season}`` and the combined ``cfb_player_war``.

    Args:
        seasons: Seasons to build (one file set per season).
        out_dir: Output directory (created if absent).
        n_boot: Drive-level resamples per season for the interval columns.
        workers: Seasons fit in parallel. Above 1 they run in worker processes at
            below-normal priority; ``compute`` must then be picklable (module level).
        compute: Injectable ``(season, *, n_boot) -> pl.DataFrame``, for hermetic
            tests. Defaults to :func:`player_war_season`.

    Returns:
        ``{"season", "rows", "model_set", "threads_per_worker", "path"}`` per season, in input
        order; ``threads_per_worker`` is None when the seasons ran inline.

    Raises:
        ValueError: A season below :data:`MIN_SEASON`, or one that yields zero rows.
    """
    too_old = [s for s in seasons if s < MIN_SEASON]
    if too_old:
        raise ValueError(
            f"cfb_player_war: seasons {too_old} predate the {MIN_SEASON} pbp floor"
        )
    run = partial(compute or player_war_season, n_boot=n_boot)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    parts: list[pl.DataFrame] = []

    def collect(frames) -> None:
        for season, df in zip(seasons, frames, strict=True):
            if df.height == 0:
                raise ValueError(
                    f"cfb_player_war: season {season} produced 0 rows -- refusing to publish an empty tag"
                )
            path = _write_frame(df, out_dir, f"cfb_player_war_{season}")
            model_set = df["model_set"][0]
            results.append(
                {
                    "season": season,
                    "rows": df.height,
                    "model_set": model_set,
                    "threads_per_worker": threads,
                    "path": str(path),
                }
            )
            parts.append(df)
            print(
                f"player_war: season={season} rows={df.height} model_set={model_set} -> {path} (+csv +rds)"
            )

    threads = None  # inline: the process's own thread pools, uncapped
    if workers > 1 and len(seasons) > 1:
        pool_size = min(workers, len(seasons))
        threads = max(1, (os.cpu_count() or 1) // pool_size)
        saved = {v: os.environ.get(v) for v in THREAD_VARS}
        # spawn on every OS: a spawned worker reads this environment before polars/BLAS start, while a fork
        # inherits the parent's live pools and a forkserver (3.14's Linux default) an earlier environment
        os.environ.update(dict.fromkeys(THREAD_VARS, str(threads)))
        try:
            with ProcessPoolExecutor(
                max_workers=pool_size,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_below_normal_priority,
            ) as pool:
                # later seasons fit slowest (2026 ~3x 2004): submit them first so none runs alone at the end
                order = sorted(seasons, reverse=True)
                try:
                    by_season = dict(zip(order, pool.map(run, order), strict=True))
                    collect(by_season[s] for s in seasons)
                except BaseException:
                    pool.shutdown(
                        cancel_futures=True
                    )  # fail now, not after every queued season fits
                    raise
        finally:
            for v, old in saved.items():
                if old is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = old
    else:
        collect(map(run, seasons))
    combined = _write_frame(pl.concat(parts, how="vertical"), out_dir, "cfb_player_war")
    print(
        f"player_war: combined rows={sum(r['rows'] for r in results)} -> {combined} (+csv +rds)"
    )
    return results


def pbp_release_assets(
    seasons: list[int], *, repo: str = "sportsdataverse/sportsdataverse-data", run=None
) -> dict:
    """The ``espn_cfb_pbp`` assets a build reads: each season's ``updated_at`` and size, and the tag's timestamp.

    REST ``gh api`` (not ``gh release view``), so it spends core quota, not GraphQL. ``run`` is
    injectable: ``(args) -> str`` of JSON.
    """
    import subprocess

    def gh(args: list) -> str:
        return subprocess.run(
            ["gh", *args], check=True, capture_output=True, text=True, timeout=120
        ).stdout

    rel = json.loads((run or gh)(["api", f"repos/{repo}/releases/tags/{PBP_TAG}"]))
    by_name = {a["name"]: a for a in rel.get("assets", [])}
    missing = [s for s in seasons if f"play_by_play_{s}.parquet" not in by_name]
    if missing:
        # a season absent before and after compares equal, so the guard would pass blind
        raise ValueError(f"{PBP_TAG} has no play_by_play parquet for seasons {missing}")
    stamp = by_name.get("timestamp.json")
    published = [
        int(m.group(1))
        for n in by_name
        if (m := re.fullmatch(r"play_by_play_(\d{4})\.parquet", n))
    ]
    return {
        "tag": PBP_TAG,
        "latest_season": max(published, default=None),
        "timestamp_json_updated_at": stamp["updated_at"] if stamp else None,
        "assets": {
            str(s): {
                "name": n,
                "updated_at": by_name[n]["updated_at"],
                "size": by_name[n]["size"],
            }
            for s in seasons
            if (n := f"play_by_play_{s}.parquet") in by_name
        },
    }


def player_war_files(results: list[dict], out_dir) -> list[Path]:
    """The files a publish uploads, in upload order: each built season, then the combined file, then the card.

    Named from ``results`` rather than globbed, so stale files from an earlier run in ``out_dir``
    never ship; ordered so a mid-upload failure leaves the combined file and card at their old version.
    """
    out_dir = Path(out_dir)
    stems = [f"cfb_player_war_{r['season']}" for r in results] + ["cfb_player_war"]
    files = [
        out_dir / f"{stem}.{ext}" for stem in stems for ext in ("parquet", "csv", "rds")
    ]
    return files + [out_dir / "cfb_player_war_card.json"]


def write_player_war_card(
    results: list[dict], out_dir, *, n_boot: int, pbp_release: dict
) -> Path:
    """Write the ``cfb_player_war`` model card next to the season files.

    The 2026 numbers are the measured ones in sdv-py's
    ``tools/models/cfb_player_war/README.md`` model card (sdv-py #1657).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    card = {
        "tag": "cfb_player_war",
        "grain": "one row per season and rated FBS offensive player, regular season only",
        "source": (
            "sdv-py sportsdataverse.cfb.cfb_player_war() (nflWAR, Yurko, Ventura and Horowitz 2019, "
            "on naive chained WPA) over the released espn_cfb_pbp, rosters and schedule"
        ),
        "combined_asset": "cfb_player_war.parquet",
        "seasons": [r["season"] for r in results],
        "rows_by_season": {str(r["season"]): r["rows"] for r in results},
        "model_set_by_season": {str(r["season"]): r["model_set"] for r in results},
        "n_boot": n_boot,
        "seed": PLAYER_WAR_SEED,
        "threads_per_worker": results[0].get("threads_per_worker") if results else None,
        "sdv_py": sdv_py_provenance(),
        "pbp_release": pbp_release,
        "model_sets": {
            "split": "2026 on: air and yards-after-catch WPA models for receivers; QBs from the pass model",
            "pass": "2014-2025: one pass model of the whole play's WPA (needs roster positions)",
            "qb": "2004-2013: QBs only, inferred from usage (rosters carry no positions)",
        },
        "measured_2026_full_season": {
            "note": "point estimates, sdv-py README model card; QBs come from the pass model in every season",
            "split_ships": {"qb_war": 49.2, "skill_war": 256.4},
            "pass": {"qb_war": 49.2, "skill_war": 268.1},
            "split_qbs_from_air_yac_rejected": {"qb_war": -115.5, "skill_war": 262.8},
            "rejected_vs_pass_qb_war": {"pearson": 0.43, "spearman": 0.17, "qbs": 424},
            "shipped_split_qbs_equal_pass_run": {"qbs": 425, "max_war_difference": 0},
            "cost": {"seconds": 136.1, "plays": 49661, "levels": 1836, "peak_mb": 1257},
        },
        "notes": [
            "cfbWAR v1 trains on the rev-23 espn_cfb_pbp release. A later republish carrying sdv-py"
            " #1655 (parser fixes) and #1659 (overtime EP) means a retrain.",
            "pass_war is the column to compare across seasons; war = pass_war + rush_war.",
            "2021-2024: ESPN names the target on fewer incompletions (68.6-81.9% of attempts carry"
            " one, against 87.8-88.9% in 2014-2020), so receivers' WAR there leans on those that do.",
            "A pass with no target is charged to its passer alone.",
        ],
    }
    if n_boot > 0:
        card["notes"] += [
            f"Intervals (war_sd, war_lower, war_upper) are nflWAR's drive-resample percentiles over"
            f" n_boot={n_boot} draws; sdv-py advises 200 or more for a published interval, so the"
            " 2.5th/97.5th percentiles here sit close to the draws' extremes.",
            "The percentile interval is not centered on the point estimate: a resample repeats drives,"
            " which weakens the mixed models' shrinkage, so some points fall outside their own"
            " interval (point_outside_interval; share is of all rows). Read war as the estimate and"
            " war_sd as its spread.",
        ]
        frame = pl.concat([pl.read_parquet(r["path"]) for r in results], how="vertical")
        outside = frame.filter(
            (pl.col("war") < pl.col("war_lower"))
            | (pl.col("war") > pl.col("war_upper"))
        )
        gap = pl.max_horizontal(
            pl.col("war_lower") - pl.col("war"), pl.col("war") - pl.col("war_upper")
        )
        card["point_outside_interval"] = {
            "rows": outside.height,
            "share": round(outside.height / frame.height, 4) if frame.height else 0.0,
            "median_gap_war": round(outside.select(gap.median()).item() or 0.0, 4),
            "max_gap_war": round(outside.select(gap.max()).item() or 0.0, 4),
        }
    path = out_dir / "cfb_player_war_card.json"
    path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"card: {path}")
    return path


#: rb_eval outputs published as per-season assets on ``espn_cfb_model_pbp``.
#: ``python -m cfb_model_build.rb_eval`` writes each as ONE whole-corpus
#: ``<family>.parquet`` (rush_plays alone is ~190 MB, past GitHub's 100 MB
#: reject), so they ship sharded by their ``season`` column.
RB_EVAL_FAMILIES = ("rush_plays", "rusher_seasons", "xrepa_loso", "next_season")


def shard_rb_eval(src_dir, out_dir) -> list[dict]:
    """Split each rb_eval ``<family>.parquet`` in ``src_dir`` into ``rb_eval_<family>_<season>.parquet``.

    A family whose blob is absent is skipped, so a publish with no fresh build
    re-uploads the shards already in ``out_dir``. A null ``season`` raises: the
    row would otherwise land in no shard and vanish from the release.
    """
    import polars as pl

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for fam in RB_EVAL_FAMILIES:
        src = Path(src_dir) / f"{fam}.parquet"
        if not src.exists():
            continue
        df = pl.read_parquet(src)
        if df["season"].null_count():
            raise ValueError(
                f"{src}: {df['season'].null_count()} rows with a null season"
            )
        for season in df["season"].unique().sort().to_list():
            part = df.filter(pl.col("season") == season)
            part.write_parquet(out / f"rb_eval_{fam}_{season}.parquet")
            results.append({"family": fam, "season": season, "rows": part.height})
    return results
