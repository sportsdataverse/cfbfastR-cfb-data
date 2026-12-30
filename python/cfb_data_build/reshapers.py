"""Bespoke per-game reshapers (polars ports of the non-generic R creators).

Each function mirrors one ``reshape_*`` in ``R/espn_cfb_*_creation.R`` and is
registered in :data:`RESHAPERS` keyed by dataset name. The generic
block-flatten datasets do NOT appear here -- they are driven by
:func:`cfb_data_build.reshape.flat_block_frame` via a ``block`` path in the
registry. ``"pbp"`` maps to the conform builder in
:mod:`cfb_data_build.pbp`.

R ``%||%`` (null-coalesce), ``as.integer/as.numeric/as.logical/as.character``,
and ``isTRUE`` are reproduced by the small ``_*`` coercion helpers; nested
``a$b$c`` access by :func:`_dig`. Output column ORDER matches each R reshape
exactly (verified against the captured R oracle parquets).
"""

from __future__ import annotations

from typing import Any, Callable

import polars as pl

from cfb_data_build.pbp import build_pbp_frame
from cfb_data_build.reshape import flat_block_frame, stamp_identity


def _dig(node: Any, *keys: str) -> Any:
    """Nested ``a$b$c`` access; ``None`` if any level is missing/non-dict."""
    for k in keys:
        if not isinstance(node, dict):
            return None
        node = node.get(k)
        if node is None:
            return None
    return node


def _int(v: Any) -> int | None:
    """``as.integer`` -- ``None`` on null/uncoercible (R NA)."""
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _num(v: Any) -> float | None:
    """``as.numeric`` -- ``None`` on null/uncoercible."""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _bool(v: Any) -> bool | None:
    """``as.logical`` -- ``None`` on null; JSON bools pass through."""
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "t"):
            return True
        if s in ("false", "f"):
            return False
        return None
    return bool(v)


def _istrue(v: Any) -> bool:
    """R ``isTRUE`` -- only literal ``True`` is true; everything else is False."""
    return v is True


def _chr(v: Any) -> str | None:
    """``as.character`` -- ``None`` on null, else ``str``."""
    return None if v is None else str(v)


# --- team_box (R/espn_cfb_02) --------------------------------------------------
def reshape_qa(game: dict[str, Any]) -> pl.DataFrame:
    """One row: the game's report-only validation verdict (see :mod:`cfb_data_build.qa`).

    The plays are already enriched -- ``cfbfastR-cfb-raw`` runs
    ``CFBPlayProcess`` -- so the gate judges exactly what ``espn_cfb_pbp``
    publishes, and the row records the final's own ``processing_version``.
    """
    from cfb_data_build.qa import QA_SCHEMA, game_qa_row

    row = game_qa_row(
        game, processing_version=game.get("processing_version") or "unknown"
    )
    df = pl.DataFrame([{k: row.get(k) for k in QA_SCHEMA}], schema=QA_SCHEMA)
    return stamp_identity(df, game, week=True)


def reshape_team_box(game: dict[str, Any]) -> pl.DataFrame:
    """Pivot ``g$boxscore$teams[].statistics`` (name -> displayValue) per team."""
    teams = _dig(game, "boxscore", "teams")
    if not teams:
        return pl.DataFrame()
    rows: list[dict[str, Any]] = []
    for t in teams:
        row: dict[str, Any] = {}
        for s in t.get("statistics") or []:
            name = s.get("name") or s.get("label") or "stat"
            dv = s.get("displayValue")
            if dv is None:
                dv = s.get("value")
            row[name] = _chr(dv)
        row["team_id"] = _int(_dig(t, "team", "id"))
        row["team_abbreviation"] = _dig(t, "team", "abbreviation")
        row["team_name"] = _dig(t, "team", "displayName")
        row["home_away"] = t.get("homeAway")
        rows.append(row)
    return stamp_identity(
        pl.from_dicts(rows, infer_schema_length=None), game, week=False
    )


# --- player_box (R/espn_cfb_03) ------------------------------------------------
def reshape_player_box(game: dict[str, Any]) -> pl.DataFrame:
    """One row per athlete per stat category; category ``keys`` become columns."""
    groups = _dig(game, "boxscore", "players")
    if not groups:
        return pl.DataFrame()
    rows: list[dict[str, Any]] = []
    for grp in groups:
        tid = _int(_dig(grp, "team", "id"))
        for cat in grp.get("statistics") or []:
            keys = cat.get("keys") or []
            cname = cat.get("name")
            for a in cat.get("athletes") or []:
                vals = [_chr(x) for x in (a.get("stats") or [])]
                # ESPN drops a TRAILING stat it did not compute (adjQBR in a no-QBR
                # game) but keeps its key, so fewer values are the leading keys
                # (game-on-paper-app#328); only more values than keys is unalignable.
                if 0 < len(vals) <= len(keys):
                    row: dict[str, Any] = dict(zip(keys, vals))
                elif len(vals) > 0:
                    row = {f"stat_{i + 1}": v for i, v in enumerate(vals)}
                else:
                    row = {}
                row["category"] = cname
                row["athlete_id"] = _int(_dig(a, "athlete", "id"))
                row["athlete_name"] = _dig(a, "athlete", "displayName")
                row["jersey"] = _dig(a, "athlete", "jersey")
                row["team_id"] = tid
                rows.append(row)
    if not rows:
        return pl.DataFrame()
    return stamp_identity(
        pl.from_dicts(rows, infer_schema_length=None), game, week=False
    )


# --- drives (R/espn_cfb_06) ----------------------------------------------------
def _drive_to_row(d: dict[str, Any]) -> dict[str, Any]:
    """One ESPN drive object -> 1-row dict (nested plays[] dropped)."""
    return {
        "drive_id": d.get("id"),
        "team_id": _int(_dig(d, "team", "id")),
        "result": d.get("result"),
        "display_result": d.get("displayResult"),
        "short_display_result": d.get("shortDisplayResult"),
        "description": d.get("description"),
        "yards": d.get("yards"),
        "offensive_plays": d.get("offensivePlays"),
        "is_score": d.get("isScore"),
        "start_period": _dig(d, "start", "period", "number"),
        "start_yard_line": _dig(d, "start", "yardLine"),
        "start_clock": _dig(d, "start", "clock", "displayValue"),
        "start_text": _dig(d, "start", "text"),
        "end_period": _dig(d, "end", "period", "number"),
        "end_yard_line": _dig(d, "end", "yardLine"),
        "end_clock": _dig(d, "end", "clock", "displayValue"),
        "time_elapsed": _dig(d, "timeElapsed", "displayValue"),
        "n_plays": len(d.get("plays") or []),
    }


def reshape_drives(game: dict[str, Any]) -> pl.DataFrame:
    """Unroll ``g$drives`` ({previous, current} or bare list) to one row per drive."""
    dv = game.get("drives")
    if not dv:
        return pl.DataFrame()
    if isinstance(dv, dict) and ("previous" in dv or "current" in dv):
        all_drives = (dv.get("previous") or []) + (dv.get("current") or [])
    elif isinstance(dv, dict):
        all_drives = []
        for v in dv.values():
            all_drives.extend(v if isinstance(v, list) else [v])
    else:
        all_drives = []
        for v in dv:
            all_drives.extend(v if isinstance(v, list) else [v])
    all_drives = [
        d for d in all_drives if isinstance(d, dict) and d.get("id") is not None
    ]
    if not all_drives:
        return pl.DataFrame()
    rows = [_drive_to_row(d) for d in all_drives]
    # game_id + season (no week), per R
    return stamp_identity(
        pl.from_dicts(rows, infer_schema_length=None), game, week=False
    )


# --- betting (R/espn_cfb_09) ---------------------------------------------------
def reshape_betting(game: dict[str, Any]) -> pl.DataFrame:
    """One game-level row of the resolved scalar odds fields of ``g$betting``.

    Every quoted line is home-relative, so ``game_spread`` and ``home_team_spread`` are one
    number. The one aux where they are opposites (401234566, Virginia Tech -6.5) took the
    favorite from a provider that quoted no spread: ``game_spread`` is the quoted line, so it
    decides. A default line (no spread available) has opposite signs by design and is left alone.
    """
    b = game.get("betting")
    if b is None:
        return pl.DataFrame()
    spread, home_spread = _odds_num(b.get("game_spread")), _odds_num(b.get("home_team_spread"))
    home_favorite = _bool(b.get("home_favorite"))
    if spread and home_spread == -spread and _bool(b.get("game_spread_available")):
        home_spread, home_favorite = spread, spread < 0
    row = {
        "game_id": int(game["id"]),
        "season": int(game["season"]),
        "week": int(game["week"]) if game.get("week") is not None else None,
        "game_spread": spread,
        "over_under": _total(b),
        "home_favorite": home_favorite,
        "home_team_spread": home_spread,
        "game_spread_available": _bool(b.get("game_spread_available")),
        "over_under_available": _over_under_available(b),
        "odds_source": _chr(b.get("odds_source")),
        "odds_provider": _chr(b.get("odds_provider")),
        "odds_line_type": _chr(b.get("odds_line_type")),
    }
    # Keep legacy seasons readable alongside newly captured, identified quotes.
    return pl.from_dicts(
        [row], schema_overrides={"odds_provider": pl.String, "odds_line_type": pl.String}
    )


def _odds_num(v: Any) -> float | None:
    """A persisted odds number, or None.

    Older auxes store it as a stringified one-element array (``"[47.]"``, ``"[-7.5]"``) or a JSON
    list, which ``_num`` read as null (8,306 of 23,024 banked auxes). Mirrors cfb-raw's
    ``_odds_scalar`` and the R reshaper's ``.odds_num``.
    """
    if isinstance(v, (list, tuple)):
        v = v[0] if v else None
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().strip("[]").split(",")[0].strip()
    try:
        return float(s) if s else None
    except ValueError:
        return None


def _total(b: dict[str, Any]) -> float | None:
    """The game total; ESPN's 0 and -1 mean no provider quoted one."""
    total = _odds_num(b.get("over_under"))
    return total if total is not None and total > 0 else None


def _over_under_available(b: dict[str, Any]) -> bool:
    """True only when the betting aux saw a market total, never null (ACC-2026-0112).

    cfb-raw's ``capture_betting`` persists ``over_under_available`` from the processor's
    flag. An aux banked before that key is read off the raw odds payloads it keeps: a
    non-null ``overUnder`` on a ``pickcenter`` / ``odds`` provider or a core-odds item
    (``odds_core_items``, ``odds_full.items``). Without one, a total other than a processor
    default (55.5; 55.0 on the pickcenter path before sdv-py R828-3) still came from a market:
    the core odds endpoint's items were not always banked. A null ``over_under`` is never a
    market total. cfbfastR-cfb-raw's ``over_under_available`` reads the same way.
    """
    total = _total(b)
    if total is None:
        return False
    flag = _bool(b.get("over_under_available"))
    if flag is not None:
        return flag
    full = b.get("odds_full")
    items = [
        *(b.get("pickcenter") or []),
        *(b.get("odds") or []),
        *(b.get("odds_core_items") or []),
        *((full.get("items") or []) if isinstance(full, dict) else (full or [])),
    ]
    return total not in _DEFAULT_TOTALS or any(
        isinstance(i, dict) and _odds_num(i.get("overUnder")) is not None for i in items
    )


#: The totals the processor has filled in when no market had one.
_DEFAULT_TOTALS = (55.5, 55.0)


# --- schedules (R/espn_cfb_10) -------------------------------------------------
CALLED_OFF = ("STATUS_CANCELED", "STATUS_POSTPONED")


def reshape_schedules(game: dict[str, Any]) -> pl.DataFrame:
    """One game-meta row from ``g$header$competitions[[1]]`` + ``g$gameInfo``."""
    comps_list = _dig(game, "header", "competitions")
    comp = comps_list[0] if isinstance(comps_list, list) and comps_list else None
    if comp is None:
        return pl.DataFrame()
    comps = comp.get("competitors") or []

    def side(ha: str) -> dict[str, Any] | None:
        m = [c for c in comps if c.get("homeAway") == ha]
        return m[0] if m else None

    home, away = side("home"), side("away")
    row = {
        "game_id": int(game["id"]),
        "season": int(game["season"]),
        "week": int(game["week"]) if game.get("week") is not None else None,
        "season_type": int(game["season_type"])
        if game.get("season_type") is not None
        else None,
        "game_date": comp.get("date"),
        "neutral_site": _istrue(comp.get("neutralSite")),
        "conference_competition": _istrue(comp.get("conferenceCompetition")),
        "home_id": _int(_dig(home, "team", "id")) if home else None,
        "away_id": _int(_dig(away, "team", "id")) if away else None,
        "home_team": _dig(home, "team", "displayName") if home else None,
        "away_team": _dig(away, "team", "displayName") if away else None,
        "home_abbreviation": _dig(home, "team", "abbreviation") if home else None,
        "away_abbreviation": _dig(away, "team", "abbreviation") if away else None,
        "home_score": _int(home.get("score")) if home else None,
        "away_score": _int(away.get("score")) if away else None,
        "home_winner": _istrue(home.get("winner")) if home else False,
        "away_winner": _istrue(away.get("winner")) if away else False,
        "venue": _dig(game, "gameInfo", "venue", "fullName"),
        "attendance": _int(_dig(game, "gameInfo", "attendance")),
        "status": _dig(comp, "status", "type", "name"),
    }
    # ESPN fills a game nobody played with 0-0; one called off at 7-0 keeps its points
    if row["status"] in CALLED_OFF and row["home_score"] == row["away_score"] == 0:
        row["home_score"] = row["away_score"] = None
    return pl.from_dicts(
        [row], schema_overrides={"home_score": pl.Int64, "away_score": pl.Int64}, infer_schema_length=None
    )


# --- linescores (R/espn_cfb_11) ------------------------------------------------
def reshape_linescores(game: dict[str, Any]) -> pl.DataFrame:
    """Long per-(team, period) scoring from ``g$team_box_extra[[tid]]$linescores``."""
    tbe = game.get("team_box_extra")
    if not tbe:
        return pl.DataFrame()
    rows: list[dict[str, Any]] = []
    for tid, obj in tbe.items():
        # cfb-raw stamps game_id/season/week scalars alongside the team-id-keyed
        # dicts; skip anything that isn't a team block.
        if not isinstance(obj, dict):
            continue
        ls = obj.get("linescores")
        if not ls:
            continue
        for i, item in enumerate(ls, start=1):
            v = item.get("displayValue")
            if v is None:
                v = item.get("value")
            rows.append({"team_id": _int(tid), "period": i, "value": _chr(v)})
    if not rows:
        return pl.DataFrame()
    return stamp_identity(
        pl.from_dicts(rows, infer_schema_length=None), game, week=False
    )


# --- power_index (R/espn_cfb_12) ----------------------------------------------
def reshape_power_index(game: dict[str, Any]) -> pl.DataFrame:
    """Flatten the FPI ``items`` list; a no-FPI game yields an empty frame."""
    pidx = game.get("power_index")
    if not pidx:
        return pl.DataFrame()
    # A populated game carries the FPI rows under ``items``; a no-FPI game ships
    # a dict of only the stamped game_id/season/week scalars (no ``items``) ->
    # empty frame. Never iterate that dict as a block (its keys are strings).
    items = pidx.get("items") if isinstance(pidx, dict) else pidx
    if not items:
        return pl.DataFrame()
    return flat_block_frame(items, game)


# --- rosters (R/espn_cfb_08, derive_rosters) -----------------------------------
# Per-game circumstance columns dropped on the season dedup.
GAME_ROSTER_GAME_COLS: list[str] = [
    "game_id",
    "week",
    "starter",
    "did_not_play",
    "order",
    "home_away",
    "winner",
]
_ROSTER_KEYS = ("season", "team_id", "athlete_id")


def derive_rosters(gr: pl.DataFrame) -> pl.DataFrame:
    """Dedup game_rosters to one row per (season, team_id, athlete_id), latest game.

    Port of ``derive_rosters`` (``R/espn_cfb_08``): order by ``game_id`` and keep
    the last (most-recent) row per key, then drop per-game circumstance columns.
    """
    if gr is None or gr.height == 0:
        return pl.DataFrame()
    df = gr
    if "game_id" in df.columns:
        df = df.sort("game_id")
    keys = [k for k in _ROSTER_KEYS if k in df.columns]
    if keys:
        df = df.group_by(keys, maintain_order=True).last()
    drop = [c for c in GAME_ROSTER_GAME_COLS if c in df.columns]
    if drop:
        df = df.drop(drop)
    return df


def reshape_rosters(game: dict[str, Any]) -> pl.DataFrame:
    """Season-roster derive over one game's game_rosters (parity-correct for 1 game)."""
    return derive_rosters(flat_block_frame(game.get("game_rosters"), game))


RESHAPERS: dict[str, Callable[[dict[str, Any]], pl.DataFrame]] = {
    "pbp": build_pbp_frame,
    "qa": reshape_qa,
    "team_box": reshape_team_box,
    "player_box": reshape_player_box,
    "drives": reshape_drives,
    "betting": reshape_betting,
    "schedules": reshape_schedules,
    "linescores": reshape_linescores,
    "power_index": reshape_power_index,
    "rosters": reshape_rosters,
}
