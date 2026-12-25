"""Dataset IO -- polars port of ``write_dataset`` / ``.append_manifest``.

Writes the released formats under ``cfb/{dataset}/`` and maintains the per-season
manifest. Port of ``R/_data_utils.R:83-109``.

Python writes all three released formats — **parquet + rds + csv** — plus the
manifest, matching the R producer. ``.rds`` is written natively via
:func:`sportsdataverse._rds.write_rds` (no R round-trip). The parity bar is the
**parquet** (the canonical cross-engine format). List cells are already
JSON-encoded to strings by :mod:`cfb_data_build.reshape`, so all three
serializers share one schema.

Only the **parquet** and the manifest are committed to this repo; ``rds/`` and
``csv/`` are build artifacts that ship to the dataset releases and are
git-ignored (they bloat the tree and the release is the distribution channel).
"""

from __future__ import annotations

import gzip
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from sportsdataverse._rds import write_rds

# R writes these via plain ``saveRDS(df)`` on a data.table (R/_data_utils.R:92) —
# no custom S3 stamp — so mirror that class vector rather than a ``*_data`` one.
RDS_CLASS: tuple[str, ...] = ("data.table", "data.frame")

#: Join keys every release publishes as Int64, the dtype ``espn_cfb_team_box``,
#: ``espn_cfb_rosters`` and pbp already use. Eleven tags shipped ``team_id`` as
#: text (parity audit P1-8, 2026-10-31), so a join across tags raised or matched
#: nothing. Add a key here to pin it; :func:`write_dataset` casts it and
#: :func:`assert_int64_ids` refuses to upload a parquet that drifted.
#: ``player_id`` (the ESPN athlete id) joined it 2026-11-30 (ACC-2026-0088): it was
#: text in the ``adv_*``/``usage_*`` tags and Int64 in passing/rushing/receiving.
INT64_IDS: tuple[str, ...] = ("team_id", "player_id")

#: Suffix-matched ids pinned the same way: every ``*_player_id`` role column
#: (text in ``espn_cfb_play_participants``, Int64 in pbp). Every ESPN value in all
#: 1,609 committed season parquets parsed as an integer when this was added (max
#: 50,075,307, inside int32, so the rds stays an R integer). The plural
#: ``*_player_ids`` list columns do not match and stay JSON text.
INT64_ID_SUFFIXES: tuple[str, ...] = ("_player_id",)
#: ... including numbered repeats (pbp ``sack_player_id2``), which were Null-typed in some seasons.
_INT64_ID_SUFFIX_RE = re.compile(r"_player_id\d*$")

#: Other providers' player ids share the suffix but are not ESPN athlete ids and
#: are not integers (``cfb_players_crosswalk.yahoo_player_id`` is ``ncaaf.p.243714``).
FOREIGN_ID_PREFIXES: tuple[str, ...] = ("cbs_", "yahoo_", "fox_", "ncaa_", "cfbd_", "pff_")


def _int64_id_cols(names) -> list[str]:
    """The columns of ``names`` that :data:`INT64_IDS` / :data:`INT64_ID_SUFFIXES` pin."""
    return [
        c
        for c in names
        if c in INT64_IDS
        or (_INT64_ID_SUFFIX_RE.search(c) is not None and not c.startswith(FOREIGN_ID_PREFIXES))
    ]


def conform_ids(df: pl.DataFrame) -> pl.DataFrame:
    """Cast every pinned id column (:data:`INT64_IDS` + the ``*_player_id`` roles) to Int64.

    Text is parsed as an integer, strictly: ``"2.0"`` or ``"UNK"`` raises rather
    than nulling a join key, and nothing goes through float. A float id raises
    too -- it would have to be fixed where it became a float.
    """
    casts = []
    for col in _int64_id_cols(df.columns):
        dtype = df.schema[col]
        if dtype == pl.Int64:
            continue
        if dtype.is_float():
            raise TypeError(
                f"{col} is {dtype}; cast the id to an integer at its source"
            )
        if dtype == pl.String:
            s = df[col]
            bad = s.filter(s.is_not_null() & s.cast(pl.Int64, strict=False).is_null())
            if bad.len():
                raise pl.exceptions.InvalidOperationError(
                    f"{col}: {bad.len()} non-integer id value(s), e.g. "
                    f"{bad.unique(maintain_order=True).head(5).to_list()}"
                )
        casts.append(pl.col(col).cast(pl.Int64, strict=True))
    return df.with_columns(casts) if casts else df


def assert_int64_ids(parquet: str | Path) -> None:
    """Raise unless every pinned id column (:func:`conform_ids`) in ``parquet`` is Int64."""
    schema = pl.read_parquet_schema(parquet)
    bad = {c: str(schema[c]) for c in _int64_id_cols(schema) if schema[c] != pl.Int64}
    if bad:
        raise TypeError(f"{parquet}: id column(s) must be Int64, got {bad}")


def _utc_now_str() -> str:
    """UTC timestamp, mirroring R ``format(Sys.time(), tz='UTC', usetz=TRUE)``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _append_manifest(
    dataset: str, season: int, row_count: int, base: str | Path
) -> Path:
    """Upsert one ``(season, row_count, generated_at_utc)`` row, sorted by season.

    Port of ``.append_manifest`` -- replaces any existing row for ``season`` so
    a re-run is idempotent.
    """
    f = Path(base) / dataset / f"cfb_{dataset}_in_data_repo.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    row = pl.DataFrame(
        {
            "season": [int(season)],
            "row_count": [int(row_count)],
            "generated_at_utc": [_utc_now_str()],
        }
    )
    if f.exists():
        old = pl.read_csv(f).filter(pl.col("season") != int(season))
        row = pl.concat([old, row], how="diagonal_relaxed")
    row.sort("season").write_csv(f)
    return f


def dataset_stem(stem: str, season: int | None) -> str:
    """``{stem}_{season}``, or bare ``{stem}`` for a season-less dataset (coach careers)."""
    return stem if season is None else f"{stem}_{season}"


def write_dataset(
    df: pl.DataFrame,
    dataset: str,
    season: int | None,
    stem: str,
    *,
    base: str | Path = "cfb",
    metadata: dict[str, str] | None = None,
) -> dict[str, Path] | None:
    """Write parquet + rds + csv under ``base/{dataset}/`` and append the manifest.

    ``season=None`` writes a season-less file (``{stem}.parquet``) and skips
    the per-season manifest. ``metadata`` goes into the parquet's key-value
    metadata (``polars.read_parquet_metadata``); rds and csv do not carry it.

    Returns the written paths, or ``None`` for an empty frame (matches R's
    "0 rows, skipping write"). ``rds``/``csv`` are release artifacts (git-ignored);
    only the parquet and manifest are committed.
    """
    if df is None or df.height == 0:
        return None
    df = conform_ids(df)
    root = Path(base) / dataset
    name = dataset_stem(stem, season)
    parquet_path = root / "parquet" / f"{name}.parquet"
    rds_path = root / "rds" / f"{name}.rds"
    csv_path = root / "csv" / f"{name}.csv"
    for sub in ("parquet", "rds", "csv"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    df.write_parquet(parquet_path, metadata=metadata)
    write_rds(df, rds_path, cls=RDS_CLASS)
    df.write_csv(csv_path)
    out = {"parquet": parquet_path, "rds": rds_path, "csv": csv_path}
    if season is not None:
        out["manifest"] = _append_manifest(dataset, season, df.height, base)
    return out


def gzip_csv(paths: dict | None) -> None:
    """Replace a written ``.csv`` with ``.csv.gz`` in place.

    Every sibling ESPN tag (``espn_cfb_game_rosters`` and friends) publishes
    ``.csv.gz``; :func:`write_dataset` still emits plain csv because most
    datasets are small. A dataset whose season csv is large drops the plain file
    rather than shipping it alongside -- one csv artifact, one naming pattern.
    """
    if not paths:
        return
    csv_path = paths.get("csv")
    if csv_path is None or not Path(csv_path).exists():
        return
    csv_path = Path(csv_path)
    gz_path = csv_path.with_suffix(csv_path.suffix + ".gz")
    with open(csv_path, "rb") as src, gzip.GzipFile(gz_path, "wb", mtime=0) as dst:
        shutil.copyfileobj(src, dst)
    csv_path.unlink()
    paths["csv"] = gz_path
