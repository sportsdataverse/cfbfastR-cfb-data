"""A leaked game stops the 2026 forward check (pre-registration amendment 3), on the committed snapshots.

The leak is real: the week-14 corpus holds the results of the week-13 games, so week-13 predictions made from
it would have read their own scores. Nothing here reads a score of a predicted game or prints a verdict.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pytest

from cfb_model_build.cfb_higher_models import forward_check as fc

FIX = Path(__file__).parent / "fixtures" / "forward_check"
SNAPS = Path(__file__).parents[1] / "models" / "hierarchical_forward"
# cfb_predict_games warns that the weekly ratings carry no prior_off_pace; only totals use it.
pytestmark = pytest.mark.filterwarnings("ignore:.*prior_off_pace.*:UserWarning")


def _snap(stem: str) -> pl.DataFrame:
    return pl.read_parquet(SNAPS / f"2026_t{stem}.parquet")


def _corpus(stem: str) -> pl.DataFrame:
    return pl.read_parquet(SNAPS / f"2026_t{stem}_corpus.parquet")


@pytest.fixture(scope="module")
def sched() -> pl.DataFrame:
    return pl.read_parquet(FIX / "schedule_slots_2026.parquet")


@pytest.fixture(scope="module")
def ratings() -> pl.DataFrame:
    return pl.read_parquet(FIX / "ratings_weekly_2026.parquet")


def test_clean_snapshot_passes_the_slot_check_and_still_reproduces(
    sched, ratings, recwarn
):
    """Week 13 reproduces to 2.5e-14 (observed 2026-12-22), with no "cannot check" warning left."""
    snap, gone = fc.game_slots(_snap("13"), sched, 2026, 13)
    assert gone == []
    assert fc.parity(_corpus("13"), 2026, 13, snap, ratings) <= fc.PARITY_TOL
    assert not [w for w in recwarn if "season / week / season_type" in str(w.message)]


def test_a_game_before_the_fits_slot_raises(sched, ratings):
    """The week-14 fit read the week-13 results; predicting week 13 from it must stop, not warn."""
    snap, _ = fc.game_slots(_snap("13"), sched, 2026, 14)
    with pytest.raises(
        ValueError, match=r"69 game\(s\) are before the hierarchical fit's slot"
    ):
        fc.parity(_corpus("14"), 2026, 14, snap, ratings)


def test_a_corpus_holding_its_own_games_raises():
    fc.refuse_leaks("t13", _corpus("13"), 2026, 13, _snap("13"))
    with pytest.raises(RuntimeError, match=r"at or after slot 13"):
        fc.refuse_leaks("t14", _corpus("14"), 2026, 13, _snap("13"))
    # the same games filed under week 1: every slot is "before" the snapshot's, the ids still match
    misfiled = _corpus("14").with_columns(
        pl.when((pl.col("season") == 2026) & (pl.col("week") == 13))
        .then(1)
        .otherwise("week")
        .alias("week")
    )
    with pytest.raises(RuntimeError, match=r"game\(s\) its snapshot predicts"):
        fc.refuse_leaks("t14", misfiled, 2026, 13, _snap("13"))


@pytest.mark.parametrize(("stem", "t"), [("14", 14), ("101_2", 101)])
def test_a_delisted_game_keeps_its_slot_and_is_listed(sched, stem, t):
    snap = _snap(stem)
    first = snap["game_id"][0]
    out, gone = fc.game_slots(snap, sched.filter(pl.col("game_id") != first), 2026, t)
    assert gone == [first]
    assert out["game_id"].to_list() == snap["game_id"].to_list()
    assert out.select(fc._slot(out).alias("s"))["s"].unique().to_list() == [t]


def test_a_listed_game_without_a_week_is_refused(sched, ratings):
    first = _snap("13")["game_id"][0]
    blank = sched.with_columns(
        pl.when(pl.col("game_id") != first).then("week").alias("week")
    )
    snap, gone = fc.game_slots(_snap("13"), blank, 2026, 13)
    assert gone == []
    with pytest.raises(ValueError, match=r"1 game\(s\) are before .* or have no slot"):
        fc.parity(_corpus("13"), 2026, 13, snap, ratings)


def test_main_stops_without_a_verdict(sched, ratings, monkeypatch, capsys):
    """The schedule files one predicted game a week early: the run raises and prints nothing."""
    first = _snap("13")["game_id"][0]
    early = sched.with_columns(
        pl.when(pl.col("game_id") == first).then(12).otherwise("week").alias("week")
    )
    name = f"{fc.REL}/2026_t13.parquet"
    monkeypatch.setattr(fc, "_schedule", lambda seasons: early)
    monkeypatch.setattr(fc, "_pushes", list)
    monkeypatch.setattr(fc, "_git", lambda *a: name)
    pub = datetime(2026, 11, 27, 8, 14, 59, tzinfo=timezone.utc)
    monkeypatch.setattr(fc, "_published", lambda path, pushes: ("sha", pub))
    monkeypatch.setattr(fc, "_read", lambda sha, path: pl.read_parquet(fc.ROOT / path))
    monkeypatch.setattr(
        "sportsdataverse.cfb.load_cfb_ratings_weekly", lambda s: ratings
    )
    with pytest.raises(ValueError, match=r"1 game\(s\) are before"):
        fc.main(["--season", "2026"])
    assert capsys.readouterr().out == ""
