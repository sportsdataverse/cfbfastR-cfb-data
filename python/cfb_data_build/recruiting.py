"""Compile the raw 247 recruit store into publishable datasets.

Reads ``cfb/recruits/json/{year}/page_*.json`` from cfbfastR-cfb-raw and emits
three tables, and publishes two more from the same roster-continuity family:

===========================  ====================================================
``cfb_recruits``             one row per recruit (season, team_id, stars, grade)
``cfb_team_talent``          one row per (season, team_id): talent composite,
                             blue-chip ratio, class counts
``cfb_returning_production`` one row per (season, team_id) -- off/def returning
``cfb_team_portal``          one row per (season, team_id): D-I transfers in/out
                             from ESPN roster diffs, portal share, talent moved
===========================  ====================================================

WHY THIS EXISTS
---------------
``cfb_roster_talent`` computed talent by hitting 247 live. A recruit class is
IMMUTABLE once signed, but the composite accumulates a 4-season window, so each
target season re-fetched the same frozen classes: ~96 pages / 20 minutes per
call, and ~3.3 hours to publish 2016-2025 -- against a host that resets
connections under sustained paging.

It also hid a failure. ``_PAGE_SIZE`` was 500, which exceeds what the RDB serves
inside the 3s client timeout, so every page raised curl(28) and talent returned
zero rows. That emptiness flowed into ``cfb_recruiting_projection``'s left join
(talent on the LEFT), producing zero output rows, and the ONLY thing that caught
it was ``build_recruiting``'s zero-row guard. With recruiting published as its
own dataset, "0 rows" is visible in the artifact instead of vanishing into a
downstream join.

THE PARSER IS NOT REIMPLEMENTED HERE. This module feeds sdv-py's own
``parse_sports247_result_set`` + ``_normalize_recruit_page`` from disk, so the
offline path cannot drift from the live one -- a second implementation would be
a second set of bugs, and this feed has already produced two (the unexpanded
``committed_institution`` on all-uncommitted pages, and the float team key that
stringifies to "71.0").
"""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path

import polars as pl

from cfb_data_build.config import DatasetSpec
from cfb_data_build.io import conform_ids
from cfb_data_build.recruit_signing import signing_ratings
from cfb_data_build.transfer_ratings import transfer_ratings

_RAW_SUBPATH = "cfb/recruits/json"
SCHOOL_IDS_CSV = (
    Path(__file__).resolve().parents[2] / "data" / "cfb_recruit_schools.csv"
)


def _sdv_bits():
    """sdv-py's parser + normalizer, imported lazily so tests can run without it."""
    from sportsdataverse.cfb.sports247_parsers import parse_sports247_result_set

    mod = sys.modules.get("sportsdataverse.cfb.cfb_roster_talent")
    if mod is None:
        import importlib

        mod = importlib.import_module("sportsdataverse.cfb.cfb_roster_talent")
    return parse_sports247_result_set, mod


def raw_year_dir(raw_root: str | Path, year: int) -> Path:
    return Path(raw_root) / _RAW_SUBPATH / str(year)


def available_years(raw_root: str | Path) -> list[int]:
    """Class years with a COMPLETE manifest. Incomplete years are not offered.

    The manifest is written only after the scraped row count matches the count
    the feed itself reports, so its presence is a checked claim rather than an
    inference from "the last page looked short".
    """
    base = Path(raw_root) / _RAW_SUBPATH
    if not base.is_dir():
        return []
    out = []
    for d in sorted(base.iterdir()):
        man = d / "_manifest.json"
        if not man.is_file():
            continue
        try:
            meta = json.loads(man.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("complete") and str(d.name).isdigit():
            out.append(int(d.name))
    return out


def load_year(raw_root: str | Path, year: int) -> pl.DataFrame:
    """Per-recruit rows for one class year, read from the raw store.

    Raises:
        FileNotFoundError: If the year has no complete manifest. Refusing here
            beats returning an empty frame that a downstream join would quietly
            turn into "this team signed nobody".
    """
    parse, talent_mod = _sdv_bits()
    ydir = raw_year_dir(raw_root, year)
    if not (ydir / "_manifest.json").is_file():
        raise FileNotFoundError(
            f"recruit class {year} has no complete manifest under {ydir}. "
            "Run cfbfastR-cfb-raw/python/scrape_cfb_recruits.py first."
        )
    frames = []
    for page_file in sorted(ydir.glob("page_*.json")):
        stored = json.loads(page_file.read_text(encoding="utf-8"))
        raw = parse(stored["payload"])
        if raw.height == 0:
            continue
        # Same normalizer the live path uses -- including its "an all-null
        # institution object means an all-uncommitted page, not schema drift"
        # handling, which is why pages deep in a class do not blow this up.
        frames.append(talent_mod._normalize_recruit_page(raw, year))
    if not frames:
        return pl.DataFrame(schema=talent_mod._RECRUIT_SCHEMA)
    # `_normalize_recruit_page` leaves `team_id` as a null placeholder -- the
    # ESPN id is resolved once, over the whole frame, in sdv-py's
    # `load_recruit_classes`. This producer assembles pages itself and so must
    # do the same, or every downstream join sees nulls. (247's own key stays in
    # `team_id_247`; the two are NOT interchangeable -- 247 key 71 is Michigan,
    # ESPN id 130 -- and a fraction of them collide, so mixing them returns
    # plausible rows for the wrong teams rather than failing.)
    return with_school_ids(talent_mod._add_espn_team_id(pl.concat(frames)))


def with_school_ids(recruits: pl.DataFrame) -> pl.DataFrame:
    """Fills a blank ``team_id`` from ``data/cfb_recruit_schools.csv``, by 247's name of the school.

    sdv-py looks a name up in the class's own ``cfb_team_info``. Hawai'i has another name there, and a school
    that sat the season out (UAB in 2015 and 2016, two dozen in 2020) isn't in it, so team talent never had
    them. sdv-py does this by itself since its #2404; the file can go when ``uv.lock`` is past that."""
    ids = pl.read_csv(SCHOOL_IDS_CSV).select(
        "team", known=pl.col("team_id").cast(recruits.schema["team_id"])
    )
    return (
        recruits.join(ids, on="team", how="left", maintain_order="left")
        .with_columns(pl.coalesce("team_id", "known").alias("team_id"))
        .drop("known")
    )


def build_recruits(
    raw_root: str | Path, years: list[int] | None = None
) -> pl.DataFrame:
    """``cfb_recruits``: every signed/committed recruit across the given class years."""
    have = available_years(raw_root)
    want = sorted(set(years) & set(have)) if years else have
    if not want:
        raise ValueError(
            f"no complete recruit classes under {raw_root} for years={years}; available={have}"
        )
    return pl.concat([load_year(raw_root, y) for y in want])


@cache  # every season asks for it
def class_listings(raw_root: str | Path) -> pl.DataFrame:
    """``season`` and ``recruit_id`` of every class in the store: who is in two of them."""
    return build_recruits(raw_root).select("season", "recruit_id")


def build_team_talent(
    recruits: pl.DataFrame,
    seasons: list[int],
    *,
    window: int = 4,
    max_class_size: int = 25,
    division: str = "fbs",
) -> pl.DataFrame:
    """``cfb_team_talent``: per (season, team_id) composite + blue-chip ratio.

    Delegates the arithmetic to sdv-py's ``cfb_roster_talent`` via its
    ``recruits=`` injection point, so the published dataset and a live call are
    the same computation over the same inputs. (An earlier draft swapped the
    module's ``load_recruit_classes`` global instead -- fragile, not
    thread-safe, and the same shim/monkeypatch trap that has bitten this
    ecosystem before. A real parameter is the honest seam.)
    """
    _, talent_mod = _sdv_bits()
    return talent_mod.cfb_roster_talent(
        seasons, division=division, max_class_size=max_class_size, recruits=recruits
    )


def build_team_portal(
    moves: pl.DataFrame, rosters: pl.DataFrame, season: int
) -> pl.DataFrame:
    """``cfb_team_portal``: per (season, team_id) transfer counts against the roster.

    Args:
        moves: sdv-py ``cfb_transfer_moves(season)`` rows (Utf8 ESPN ids, one
            ``in`` and one ``out`` row per move; identical rows already collapsed).
        rosters: sdv-py ``load_cfb_rosters(season)`` (Int64 ``team_id`` /
            ``athlete_id``) -- the denominator and the team list.
        season: the destination season S (moves compare the S-1 roster to S).

    Returns:
        One row per team on the season-S roster (FBS and FCS mixed): ``roster_n``,
        ``transfers_in_n`` / ``transfers_out_n`` (distinct players),
        ``portal_share`` (= in / roster_n), and the recruit-star talent points
        moved in, out, and net. Teams with no movers carry 0, not null.
    """
    roster_n = rosters.group_by("team_id").agg(
        pl.col("athlete_id").n_unique().cast(pl.Int64).alias("roster_n")
    )
    m = moves.filter(pl.col("season") == season).with_columns(
        pl.col("team_id").cast(pl.Int64)
    )

    def _side(direction: str, n_col: str, talent_col: str) -> pl.DataFrame:
        # a player counts once per team side, however many S-1/S rosters list him
        return (
            m.filter(pl.col("direction") == direction)
            .unique(["team_id", "player_id"], keep="first", maintain_order=True)
            .group_by("team_id")
            .agg(
                pl.len().cast(pl.Int64).alias(n_col),
                pl.col("talent_points").sum().alias(talent_col),
            )
        )

    ins = _side("in", "transfers_in_n", "transfer_talent_in")
    outs = _side("out", "transfers_out_n", "transfer_talent_out")
    assert (
        roster_n.schema["team_id"]
        == ins.schema["team_id"]
        == outs.schema["team_id"]
        == pl.Int64
    )
    return (
        roster_n.join(ins, on="team_id", how="left")
        .join(outs, on="team_id", how="left")
        .with_columns(
            pl.col("transfers_in_n", "transfers_out_n").fill_null(0),
            pl.col("transfer_talent_in", "transfer_talent_out").fill_null(0.0),
        )
        .select(
            pl.lit(season, dtype=pl.Int64).alias("season"),
            "team_id",
            "roster_n",
            "transfers_in_n",
            "transfers_out_n",
            (pl.col("transfers_in_n") / pl.col("roster_n")).alias("portal_share"),
            "transfer_talent_in",
            "transfer_talent_out",
            (pl.col("transfer_talent_in") - pl.col("transfer_talent_out")).alias(
                "net_transfer_talent"
            ),
        )
        .sort("team_id")
    )


#: Published recruiting datasets. Stems match the release tag, as elsewhere.
RECRUITING_SPECS = {
    "recruits": DatasetSpec("cfb_recruits", "cfb_recruits", "cfb_recruits"),
    "team_talent": DatasetSpec("cfb_team_talent", "cfb_team_talent", "cfb_team_talent"),
    # Not built from the recruit store at all -- returning production comes from
    # the ESPN player box (season S-1) plus the season-S roster. It lives here
    # because it is the same roster-continuity family and publishes the same way.
    "returning_production": DatasetSpec(
        "cfb_returning_production",
        "cfb_returning_production",
        "cfb_returning_production",
    ),
    # Also not from the recruit store: ESPN roster diffs (S-1 -> S) via sdv-py's
    # cfb_transfer_moves, with talent points from the cfb_recruits release, and
    # from CFBD's rating of the transfer itself where it has one (2021 on).
    "team_portal": DatasetSpec("cfb_team_portal", "cfb_team_portal", "cfb_team_portal"),
}

#: Datasets that need the 247 raw store. `returning_production` does not.
_NEEDS_RAW_STORE = ("recruits", "team_talent")

#: Class years behind a talent composite. A season's talent is built from this
#: many signing classes, so the raw store must reach back this far before the
#: earliest target season.
TALENT_WINDOW = 4

#: cfb_team_portal's first season. ESPN rosters before 2014 list ~55 players per FBS
#: team (players with stats), so a roster diff undercounts transfers, and 2014 diffs
#: against the thin 2013 rosters. scripts/10_build_recruiting.sh skips below it; the
#: builder refuses it, so a direct CLI call cannot publish an undercounted season.
TEAM_PORTAL_FIRST_SEASON = 2015


def published_nothing(res: object) -> bool:
    """True when a ``publish_dataset`` result put no file on any release.

    An asset skipped because its sha256 already matches the release IS published:
    a mid-season recruiting class rarely changes, so ``uploaded`` is 0 on most days.
    Counting only ``uploaded`` failed every unchanged season (2026-10-18), which
    left the build's outputs uncommitted and the cron refused every run after.
    """
    if not isinstance(res, dict):
        return True
    if res.get(
        "queued"
    ):  # handed to the season's upload pool, which reports its own failures
        return False
    return not any((res.get("uploaded") or {}).values()) and not any(
        (res.get("skipped") or {}).values()
    )


def build_recruiting(
    dataset: str,
    start_year: int,
    end_year: int,
    *,
    raw_root: str | Path,
    base: str = "cfb",
    publish: bool = False,
    dry_run: bool = False,
) -> list[tuple[int, str]]:
    """Build (and optionally publish) a recruiting dataset across a season range.

    Mirrors ``build_derived``'s contract: every season is isolated, failures are
    collected rather than raising, and the list of ``(season, error_type)`` is
    returned.

    Unlike the game-derived datasets this reads NO game data -- only the raw
    247 store -- so it can rebuild years after the fact. ``recruits`` and
    ``team_talent`` also need ``CFBD_API_KEY``: see :mod:`cfb_data_build.recruit_signing`;
    so does ``team_portal`` from 2021 on: see :mod:`cfb_data_build.transfer_ratings`.
    """
    from cfb_data_build.checks import (
        assert_portal_is_real,
        assert_returning_is_real,
        assert_talent_is_real,
    )
    from cfb_data_build.publish import publish_dataset

    if dataset not in RECRUITING_SPECS:
        raise ValueError(
            f"unknown recruiting dataset {dataset!r}; expected one of {sorted(RECRUITING_SPECS)}"
        )
    if dataset == "team_portal" and start_year < TEAM_PORTAL_FIRST_SEASON:
        raise ValueError(
            f"cfb_team_portal starts at {TEAM_PORTAL_FIRST_SEASON} (pre-2014 ESPN rosters are "
            f"partial, so a roster diff undercounts); got start_year={start_year}"
        )
    spec = RECRUITING_SPECS[dataset]
    have = set(available_years(raw_root)) if dataset in _NEEDS_RAW_STORE else set()
    failures: list[tuple[int, str]] = []

    for season in range(start_year, end_year + 1):
        try:
            # Talent for season S draws on classes S-window+1..S; a missing
            # class silently shrinks the composite, so require the full window
            # rather than quietly publishing a thinner number.
            if dataset == "returning_production":
                from sportsdataverse.cfb import cfb_returning_production

                df = cfb_returning_production(season)
                if not isinstance(df, pl.DataFrame):
                    df = pl.from_pandas(df)
                # Returning production joins season S-1 production to the season
                # S roster. Before a season's first kickoff the roster side does
                # not exist yet, so the frame is legitimately empty -- that is a
                # season not started, not a build that went wrong, and it should
                # read like build_derived's skip rather than failing the sweep.
                #
                # Only the height==0 case is downgraded. assert_returning_is_real
                # still runs on every non-empty frame, so the failure it actually
                # exists to catch -- a broken join yielding a well-formed table of
                # zeros and nulls -- keeps raising exactly as before.
                if df.height == 0:
                    print(
                        f"  {spec.dataset} {season}: 0 rows, skipped "
                        "(season has no roster data yet)",
                        flush=True,
                    )
                    continue
                assert_returning_is_real(df, label=f"{spec.dataset} {season}")
            elif dataset == "team_portal":
                from sportsdataverse.cfb import cfb_transfer_moves, load_cfb_rosters

                rosters = load_cfb_rosters(season)
                if not isinstance(rosters, pl.DataFrame):
                    rosters = pl.from_pandas(rosters)
                # Same "season not started" skip as returning production: no
                # season-S roster means nothing to diff yet.
                if rosters.height == 0:
                    print(
                        f"  {spec.dataset} {season}: 0 rows, skipped "
                        "(season has no roster data yet)",
                        flush=True,
                    )
                    continue
                moves = cfb_transfer_moves(season)
                if not isinstance(moves, pl.DataFrame):
                    moves = pl.from_pandas(moves)
                moves = transfer_ratings(moves, rosters, season)
                df = build_team_portal(moves, rosters, season)
                fbs = set(
                    rosters.filter(pl.col("division") == "fbs")["team_id"].to_list()
                )
                assert_portal_is_real(
                    df, fbs_team_ids=fbs, label=f"{spec.dataset} {season}"
                )
            else:
                # `recruits` is a per-season passthrough -- it needs ONLY its own
                # class. Talent draws on classes S-window+1..S, where a missing
                # class silently shrinks the composite, so only IT requires the
                # full window. Requiring the window for both made cfb_recruits
                # 2002-2004 fail on classes that predate the usable floor and
                # were never going to exist.
                years = (
                    [season]
                    if dataset == "recruits"
                    else list(range(season - TALENT_WINDOW + 1, season + 1))
                )
                missing = [y for y in years if y not in have]
                if missing:
                    raise FileNotFoundError(
                        f"{spec.dataset} {season}: raw store is missing complete classes {missing}. "
                        "Scrape them first -- a partial window understates talent without erroring."
                    )
                recruits = signing_ratings(
                    build_recruits(raw_root, years), raw_root, class_listings(raw_root)
                )
                if dataset == "recruits":
                    df = recruits.filter(pl.col("season") == season)
                else:
                    # a player in two classes signed there once, in the later one
                    once = recruits.filter(pl.col("later_class").is_null())
                    df = build_team_talent(once, [season])
                    assert_talent_is_real(df, label=f"{spec.dataset} {season}")
            if df.height == 0:
                raise ValueError(
                    f"{spec.dataset} {season}: 0 rows -- refusing to publish an empty season"
                )

            # MUST be the parquet/ subdir: publish._dataset_files looks for
            # {base}/{dataset}/parquet/{stem}_{season}.parquet. Writing flat
            # made the file list come back empty, so the tag was created and
            # NOTHING was uploaded -- silently, with the build still reporting
            # rows written and 0 failures.
            out = Path(base) / spec.dataset / "parquet"
            out.mkdir(parents=True, exist_ok=True)
            df = conform_ids(df)  # write_dataset does this for every other stage
            df.write_parquet(out / f"{spec.stem}_{season}.parquet")
            print(f"  {spec.dataset} {season}: {df.height} rows", flush=True)
            if publish:
                res = publish_dataset(spec, season, base=base, dry_run=dry_run)
                # A publish that uploaded nothing is a FAILURE, not a success.
                # Without this the tag exists, the log says "N rows", and the
                # release is empty -- which is how this shipped the first time.
                if not dry_run and published_nothing(res):
                    raise ValueError(
                        f"{spec.dataset} {season}: publish uploaded 0 files. Expected "
                        f"{Path(base) / spec.dataset / 'parquet'}/{spec.stem}_{season}.parquet"
                    )
        except Exception as exc:  # noqa: BLE001 - one bad season must not kill the sweep
            print(
                f"  {spec.dataset} {season}: FAILED ({type(exc).__name__}: {exc})",
                flush=True,
            )
            failures.append((season, type(exc).__name__))
    return failures
