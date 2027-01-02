"""The next-season estimate: its arithmetic by hand, and its fit and scores on real plays."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cfb_model_build.rb_eval import estimate as est
from cfb_model_build.rb_eval.aggregate import rusher_season_totals
from cfb_model_build.rb_eval.constants import (
    RB_EVAL_DECAY,
    RB_EVAL_POSITION_MEAN,
    RB_EVAL_PRIOR_RUSHES,
    RB_EVAL_RANGE,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "rb_eval"


@pytest.fixture(scope="module")
def plays() -> pl.DataFrame:
    return pl.read_parquet(FIX / "rush_plays.parquet")


def _totals(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["rusher_player_id", "season", "n_plays", "epa", "is_qb"], orient="row")


def test_records_weigh_each_season_by_its_age():
    totals = _totals([(1, 2019, 40, 0.5, True), (1, 2021, 200, 0.1, False), (1, 2022, 150, 9.0, False)])
    row = pl.DataFrame({"rusher_player_id": [1], "season": [2022], "is_qb": [True]})
    got = est.records(totals, row, decay=0.5).row(0, named=True)
    # 2021 in full, 2019 two years older, nothing of 2022 itself
    assert got["record_rushes"] == pytest.approx(200 + 0.25 * 40)
    assert got["record_epa"] == pytest.approx((200 * 0.1 + 10 * 0.5) / 210)
    assert got["is_qb"] is False  # the last earlier season's position, not the season's own


def test_a_rusher_without_a_record_gets_the_position_average():
    row = pl.DataFrame({"rusher_player_id": [7, 8], "season": [2022, 2022], "is_qb": [False, True]})
    got = est.records(_totals([(1, 2021, 200, 0.1, False)]), row).with_columns(e=est.expected_epa())
    assert got["record_rushes"].to_list() == [0.0, 0.0] and got["record_epa"].null_count() == 2
    assert got["e"].to_list() == pytest.approx(list(RB_EVAL_POSITION_MEAN))


@pytest.mark.parametrize("is_qb", [False, True])
def test_expected_epa_moves_from_the_average_to_the_record(is_qb):
    k, mean = RB_EVAL_PRIOR_RUSHES[is_qb], RB_EVAL_POSITION_MEAN[is_qb]
    frame = pl.DataFrame({"record_rushes": [0.0, k, 1e9], "record_epa": [None, 0.5, 0.5], "is_qb": [is_qb] * 3})
    assert frame.select(est.expected_epa()).to_series().to_list() == pytest.approx([mean, (mean + 0.5) / 2, 0.5])


def test_next_season_has_everyone_who_rushed(plays):
    got = est.next_season(plays)
    totals = rusher_season_totals(plays)
    assert got.height == totals.height and got.null_count().sum_horizontal().item() == 0
    assert (got["next_season"] == got["season"] + 1).all()
    half = got["next_epa_high"] - got["next_epa"]
    assert half.to_list() == pytest.approx([RB_EVAL_RANGE[q] for q in got["is_qb"]])
    # by hand for one rusher with both seasons
    who = totals.filter(pl.col("season") == 2015).sort("n_plays", descending=True).row(0, named=True)
    past = totals.filter(rusher_player_id=who["rusher_player_id"]).sort("season")
    w = np.array([RB_EVAL_DECAY, 1.0]) * past["n_plays"].to_numpy()
    k, mean = RB_EVAL_PRIOR_RUSHES[who["is_qb"]], RB_EVAL_POSITION_MEAN[who["is_qb"]]
    hand = ((w * past["epa"].to_numpy()).sum() + k * mean) / (w.sum() + k)
    row = got.filter(season=2015, rusher_player_id=who["rusher_player_id"])
    assert row["next_epa"].item() == pytest.approx(hand)


def test_back_test_is_last_years_estimate_and_never_sees_its_own_season(plays):
    past = est.back_test(plays)
    assert past["season"].unique().to_list() == [2015] and (past["n_plays"] > 100).all()
    made = est.next_season(plays).select("rusher_player_id", "next_epa", season="next_season")
    both = past.join(made, on=["rusher_player_id", "season"])
    assert both.height == past.height
    assert both["exp_rb_epa"].to_list() == pytest.approx(both["next_epa"].to_list())
    # other results in 2015 change the target, not the estimate
    moved = est.back_test(plays.with_columns(epa=pl.col("epa") + pl.when(pl.col("season") == 2015).then(0.3).otherwise(0.0)))
    assert moved["exp_rb_epa"].to_list() == past["exp_rb_epa"].to_list()
    assert (moved["target"] - past["target"]).to_list() == pytest.approx([0.3] * past.height)


def test_fit_beats_every_other_choice_on_its_grid(plays):
    """``fit`` against a plain search that solves for the two means by least squares."""
    totals, rows = rusher_season_totals(plays), est.back_test(plays)
    got = est.fit(totals, rows)
    y, n = rows["target"].to_numpy(), rows["n_plays"].to_numpy().astype(float)
    best = (np.inf,)
    for decay in est.DECAYS:
        rec = est.records(totals, rows.drop("record_rushes", "record_epa"), decay)
        r, e, q = rec["record_rushes"].to_numpy(), rec["record_epa"].fill_null(0.0).to_numpy(), rec["is_qb"].to_numpy()
        for k0 in est.PRIOR_RUSHES[0]:
            for k1 in est.PRIOR_RUSHES[1]:
                k = np.where(q, k1, k0)
                x = np.c_[~q, q] * (k / (r + k))[:, None] * np.sqrt(n)[:, None]
                rest = (y - e * r / (r + k)) * np.sqrt(n)
                mean = np.linalg.lstsq(x, rest, rcond=None)[0]
                loss = ((rest - x @ mean) ** 2).sum()
                if loss < best[0] - 1e-12:
                    best = (loss, decay, (k0, k1), mean)
    assert (got["decay"], got["prior_rushes"]) == best[1:3]
    assert got["position_mean"] == pytest.approx(tuple(best[3]))


def test_walk_forward_fits_on_earlier_seasons_only(plays):
    """A third season (2015's plays again, a year later) is scored with constants of the first two."""
    later = plays.filter(pl.col("season") == 2015).with_columns(season=pl.col("season") + 1)
    three = pl.concat([plays, later])
    scored = est.walk_forward(three, first_season=2016)
    c = est.fit(rusher_season_totals(plays), est.back_test(plays))
    rows = est.back_test(three).filter(pl.col("season") == 2016)
    want = est.records(rusher_season_totals(three), rows.drop("record_rushes", "record_epa"), c["decay"]).select(
        est.expected_epa(c["prior_rushes"], c["position_mean"])
    )
    assert scored["season"].unique().to_list() == [2016]
    earlier = est.back_test(plays).group_by("is_qb").agg(pl.col("target").mean())
    assert dict(scored.select("is_qb", "position_average").unique().rows()) == pytest.approx(dict(earlier.rows()))
    assert scored["exp_rb_epa"].to_list() == pytest.approx(want.to_series().to_list())
    assert scored["exp_rb_epa"].to_list() != pytest.approx(rows["exp_rb_epa"].to_list())


def test_the_card_holds_the_whole_formula(plays, tmp_path):
    past = est.back_test(plays)
    card = json.loads(est.write_card(tmp_path / "xrepa_final.json", past).read_text())
    c, qb = card["constants"], past["is_qb"].to_numpy().astype(int)
    assert c["position_order"] == ["non_qb", "qb"]
    k, mean = np.array(c["prior_rushes"])[qb], np.array(c["position_mean"])[qb]
    n, e = past["record_rushes"].to_numpy(), past["record_epa"].fill_null(0.0).to_numpy()
    np.testing.assert_allclose((e * n + k * mean) / (n + k), past["exp_rb_epa"].to_numpy())
    assert card["season_range"] == [2015, 2015] and card["n_rushers"] == past.height
