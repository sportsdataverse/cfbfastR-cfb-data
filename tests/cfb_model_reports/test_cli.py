import json

import polars as pl
import pytest

from cfb_model_build.cfb_model_reports.cli import build_parser, main


def test_parser_defaults():
    ns = build_parser().parse_args(["--artifacts", "a", "--out", "docs/models"])
    assert ns.artifacts == "a" and ns.out == "docs/models"


def test_main_writes_reports_and_index(tmp_path):
    art = tmp_path / "artifacts"
    art.mkdir()
    # rb_eval: card (it is the model) + a loso parquet (rb_eval_metrics path, no xgboost needed)
    (art / "xrepa_final.json").write_text(
        json.dumps(
            {
                "model_type": "rb_eval",
                "constants": {"decay": 0.5},
                "target": "unadjusted_epa",
                "features": ["record_epa", "record_rushes", "is_qb"],
                "trained_date": "2026-06-17",
                "run_id": "rb_test_run",
            }
        )
    )
    pl.DataFrame(
        {"season": [2023, 2023, 2024, 2024], "is_qb": [True, False] * 2,
         "exp_rb_epa": [0.1, 0.2, 0.3, 0.4], "target": [0.1, 0.2, 0.3, 0.4]}
    ).write_parquet(art / "xrepa_loso.parquet")
    out = tmp_path / "docs" / "models"
    rc = main(["--artifacts", str(art), "--out", str(out), "--no-figures",
               "--rb-loso", str(art / "xrepa_loso.parquet")])
    assert rc == 0
    assert (out / "rb_eval.md").exists() and (out / "README.md").exists()
    body = (out / "rb_eval.md").read_text()
    assert "player_r2" in body and "position_average_r2" in body and "weighted_r2" not in body
    # Enriched prose sections injected from narratives for rb_eval.
    assert "## Overview" in body and "## Recipe & lineage" in body
    assert "## Discussion" in body and "## Limitations" in body
    assert "xREPA" in body
    # The card run_id reaches the report: under the title and at the head of Metrics.
    assert "_Live model run: `rb_test_run`._" in body
    assert "Scores for run `rb_test_run`." in body


def test_main_refuses_two_retrains_of_one_model(tmp_path):
    """Two retrains under one folder used to write the same page twice, the last one winning."""
    for run in ("v1", "v2"):
        d = tmp_path / "artifacts" / run
        d.mkdir(parents=True)
        (d / "xrepa_final.json").write_text(json.dumps({"model_type": "rb_eval", "constants": {}, "run_id": run}))
    out = tmp_path / "docs"
    with pytest.raises(RuntimeError, match=r"v1.*and.*v2.*rb_eval\.md; point --artifacts"):
        main(["--artifacts", str(tmp_path / "artifacts"), "--out", str(out), "--no-figures"])
    assert not out.exists()  # refused before anything is written


def test_no_figures_flag_parses():
    ns = build_parser().parse_args(["--artifacts", "a", "--no-figures"])
    assert ns.no_figures is True
