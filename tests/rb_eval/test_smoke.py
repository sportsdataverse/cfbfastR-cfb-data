"""Integration smoke: features -> aggregate -> estimate -> validate -> figures.

Skipped when no backfill final.json is present on disk.
"""
import os
import pathlib

import polars as pl  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("plotnine")  # renders a figure (optional `figures` group)

FINAL_DIR = pathlib.Path(
    os.environ.get(
        "CFB_FINAL_CACHE",
        pathlib.Path(__file__).resolve().parents[2] / "python" / ".cache" / "cfb_final",
    )
)


@pytest.mark.integration
@pytest.mark.skipif(
    not any(FINAL_DIR.glob("*.json")),
    reason="no backfill final.json on disk; run scrape_cfb_json.py + reprocess_cfb_json.py first",
)
def test_full_pipeline_runs_without_error(tmp_path):
    from cfb_model_build.rb_eval.aggregate import build_rusher_seasons
    from cfb_model_build.rb_eval.estimate import back_test, next_season
    from cfb_model_build.rb_eval.features import load_rush_plays
    from cfb_model_build.rb_eval.figures import write_xrepa_calibration
    from cfb_model_build.rb_eval.validate import calibration_table, player_scores, weighted_cal_error

    rush_df = load_rush_plays(FINAL_DIR, seasons=None)
    assert rush_df.height > 0, "No rush plays loaded from backfill"

    assert build_rusher_seasons(rush_df).height > 0
    assert next_season(rush_df)["next_epa"].null_count() == 0
    cv = back_test(rush_df)
    if cv.height < 5:
        pytest.skip("Too few rows for a meaningful smoke test with available backfill data")
    assert cv["exp_rb_epa"].null_count() == 0

    table = calibration_table(cv)
    err = weighted_cal_error(table)
    assert err >= 0.0
    assert player_scores(cv)["n"][0] == cv.height

    png, csv = write_xrepa_calibration(table, tmp_path / "xrepa_calibration", cal_error=err)
    assert png.exists()
    assert csv.exists()
