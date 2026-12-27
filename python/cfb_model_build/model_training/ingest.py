"""Read final.json plays, clean, label, weight -> pbp_full.parquet (port of keepers 01)."""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from cfb_data_ingest.play_metadata import PLAY_METADATA, validate_play_metadata

from .constants import FIRST_TRAIN_SEASON
from .next_score import label_next_score_half

REMOVE_PLAYS = {
    "Extra Point Missed", "Extra Point Good", "Timeout", "Kickoff", "Penalty (Kickoff)",
    "Kickoff Return (Offense)", "Kickoff Return Touchdown", "Kickoff Team Fumble Recovery",
    "Kickoff Team Fumble Recovery Touchdown", "Kickoff Touchdown",
}


def _norm_inv(expr: pl.Expr, lo, hi) -> pl.Expr:
    """Inverted min-max: (hi - x) / (hi - lo).  Returns lit(1.0) when span is zero or bounds are null."""
    if lo is None or hi is None or hi == lo:
        return pl.lit(1.0)
    return (hi - expr) / (hi - lo)


def _minmax(expr: pl.Expr, lo, hi) -> pl.Expr:
    """Standard min-max: (x - lo) / (hi - lo).  Returns lit(1.0) when span is zero or bounds are null."""
    if lo is None or hi is None or hi == lo:
        return pl.lit(1.0)
    return (expr - lo) / (hi - lo)


def add_weights(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        abs_diff=pl.col("pos_score_diff_start").abs(),
        Drive_Score_Dist=(pl.col("score_drive").cast(pl.Int64) - pl.col("drive.id").cast(pl.Int64)),
    )
    dsd_min, dsd_max = df["Drive_Score_Dist"].min(), df["Drive_Score_Dist"].max()
    ad_min, ad_max = df["abs_diff"].min(), df["abs_diff"].max()
    df = df.with_columns(
        Drive_Score_Dist_W=_norm_inv(pl.col("Drive_Score_Dist"), dsd_min, dsd_max),
        ScoreDiff_W=_norm_inv(pl.col("abs_diff"), ad_min, ad_max),
    ).with_columns(
        Total_W=pl.col("Drive_Score_Dist_W") + pl.col("ScoreDiff_W"),
    )
    tw_min, tw_max = df["Total_W"].min(), df["Total_W"].max()
    return df.with_columns(
        Total_W_Scaled=_minmax(pl.col("Total_W"), tw_min, tw_max),
    )


def clean_plays(df: pl.DataFrame) -> pl.DataFrame:
    bad = (
        df.group_by("game_id")
        .agg(max_per=pl.col("period").max(), min_per=pl.col("period").min())
        .filter((pl.col("max_per") > 4) | (pl.col("min_per") < 1))
        .get_column("game_id")
    )
    df = df.filter(~pl.col("game_id").is_in(bad.to_list()))
    from .constants import BAD_GAME_IDS
    df = df.filter(~pl.col("game_id").is_in(list(BAD_GAME_IDS)))
    # ESPN partial games: keep only games whose 4th qtr reaches a 0-minute clock. The
    # column is `clock_minutes` in keepers' pbp_train but `clock.minutes` (ESPN dot-notation)
    # on CFBPlayProcess final.json -- support whichever is present.
    clock_col = next((c for c in ("clock_minutes", "clock.minutes") if c in df.columns), None)
    if clock_col is not None:
        full = (
            df.filter(pl.col("period") == 4)
            .group_by("game_id")
            .agg(min_clock=pl.col(clock_col).min())
            .filter(pl.col("min_clock") == 0)
            .get_column("game_id")
        )
        df = df.filter(pl.col("game_id").is_in(full.to_list()))
    df = df.filter(pl.col("start.down").is_between(1, 4))
    return df.filter(~pl.col("type.text").is_in(list(REMOVE_PLAYS)))


def _read_final_plays(final_dir, seasons, *, release_metadata: bool = False) -> pl.DataFrame:
    """Plays of every final in ``final_dir`` whose season is in ``seasons``.

    ``final_dir`` may also be a list of final paths: every file in a directory is parsed to read
    its season, so a caller that already knows one season's files (``cfb_model_pbp.seasons``)
    passes them instead of paying for a scan of the whole store.

    Only the training corpus carries optional metadata into its release.
    Scoring and fourth-down fitting do not use it, so omit it before inference.
    """
    frames = []
    paths = final_dir if isinstance(final_dir, (list, tuple)) else Path(final_dir).glob("*.json")
    for f in sorted(Path(p) for p in paths):
        obj = json.loads(f.read_text())
        season = obj.get("season")
        if seasons is not None and season not in seasons:
            continue
        plays = obj.get("plays") or []
        if plays:
            if release_metadata:
                validate_play_metadata(plays)
            else:
                for play in plays:
                    for name in PLAY_METADATA:
                        play.pop(name, None)
            frame = pl.DataFrame(plays, infer_schema_length=None)
            # Stamp the authoritative game-level season on every play row. Play
            # records don't carry it, and downstream consumers (per-season CV,
            # the fourth-down era factor) need a reliable season column.
            frame = frame.with_columns(pl.lit(season).cast(pl.Int64).alias("season"))
            frames.append(frame)
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")


def _coerce_scoring_bools(df: pl.DataFrame) -> pl.DataFrame:
    # final.json may carry scoring flags as int/null; label_next_score_half needs clean bools
    for c in ("scoring_play", "offense_score_play", "defense_score_play"):
        if c in df.columns:
            df = df.with_columns(pl.col(c).cast(pl.Boolean).fill_null(False).alias(c))
    return df


def build_training_frame(final_dir, seasons=None, *, odds_path=None) -> pl.DataFrame:
    """Build the pbp_full training frame.

    When ``odds_path`` is given (the ``cfb_line_odds`` parquet), the consensus
    spread backfill is applied as the final step — filling ``homeTeamSpread`` /
    ``start.pos_team_spread`` / ``start.spread_time`` for the games ESPN ships no
    line for (mostly 2006-2011), so every spread-dependent model (WP-spread, QBR,
    two-point, fourth-down) trains on a real spread instead of the flat default.
    Default ``None`` keeps the legacy behavior byte-identical.

    ``seasons=None`` means every season from ``FIRST_TRAIN_SEASON`` on (a final with no season is dropped);
    an explicit list is taken as given.
    """
    df = _read_final_plays(final_dir, seasons, release_metadata=True)
    if df.is_empty():
        return df
    if seasons is None:
        df = df.filter(pl.col("season") >= FIRST_TRAIN_SEASON)
        if df.is_empty():
            return df
    df = clean_plays(df)
    df = _coerce_scoring_bools(df)
    df = label_next_score_half(df)
    df = add_weights(df)
    if odds_path is not None:
        from .spread_backfill import apply_spread_backfill, load_consensus_spreads
        df, stats = apply_spread_backfill(df, load_consensus_spreads(odds_path))
        print(f"spread backfill applied: {stats}")
    return df


def write_training_frame(final_dir, out_path, seasons=None, *, odds_path=None) -> int:
    df = build_training_frame(final_dir, seasons, odds_path=odds_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    return df.height


def add_winner(df: pl.DataFrame) -> pl.DataFrame:
    # homeScore/awayScore on play records are running scores; the winner is decided by the
    # game's FINAL (max) score per game_id.
    return (
        df.with_columns(
            _home_final=pl.col("homeScore").max().over("game_id"),
            _away_final=pl.col("awayScore").max().over("game_id"),
        )
        .with_columns(
            winner=pl.when(pl.col("_home_final") > pl.col("_away_final"))
            .then(pl.col("homeTeamName"))
            .when(pl.col("_home_final") < pl.col("_away_final"))
            .then(pl.col("awayTeamName"))
            .otherwise(pl.lit("TIE")),
        )
        .drop(["_home_final", "_away_final"])
    )
