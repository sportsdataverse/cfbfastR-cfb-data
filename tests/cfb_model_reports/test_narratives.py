"""Tests for cfb_model_reports.narratives — the authored prose blocks."""
from cfb_model_build.cfb_model_reports.narratives import NARRATIVES, ModelNarrative


def test_all_expected_models_have_narratives():
    for mt in ("ep", "wp_spread", "wp_naive", "qbr", "fourth_down", "rb_eval",
               "fg", "xpass", "two_pt", "pregame_wp"):
        assert mt in NARRATIVES, f"missing narrative for {mt}"


def test_every_narrative_has_four_nonempty_sections():
    for mt, n in NARRATIVES.items():
        assert isinstance(n, ModelNarrative)
        for field in ("summary", "recipe", "discussion", "limitations"):
            text = getattr(n, field)
            assert isinstance(text, str) and text.strip(), f"{mt}.{field} is empty"


def test_lineage_facts_present():
    """A few load-bearing lineage facts must appear verbatim in the prose."""
    assert "2,336,419" in NARRATIVES["ep"].recipe
    assert "760" in NARRATIVES["wp_spread"].recipe
    assert "65 trees" in NARRATIVES["wp_naive"].recipe
    assert "45 trees" in NARRATIVES["qbr"].recipe
    assert "76 classes" in NARRATIVES["fourth_down"].recipe
    assert "4th-most-important" in NARRATIVES["fourth_down"].recipe
    assert "2,019 rusher-seasons" in NARRATIVES["rb_eval"].recipe
    assert "about 27%" in NARRATIVES["rb_eval"].summary  # single rushers, not the binned R^2
    assert "**0.27** against 0.22" in NARRATIVES["rb_eval"].discussion  # beside the position average
    # New heads: fg / xpass / two_pt load-bearing facts.
    assert "44,835" in NARRATIVES["fg"].recipe
    assert "0.17389" in NARRATIVES["fg"].recipe
    assert "5-feature" in NARRATIVES["fg"].recipe
    assert "2.0M" in NARRATIVES["xpass"].recipe
    assert "pass_oe" in NARRATIVES["xpass"].summary
    assert "`distance` (882)" in NARRATIVES["xpass"].importance  # distance leads by gain
    assert "3,560 tries" in NARRATIVES["two_pt"].recipe
    assert "0.9851" in NARRATIVES["two_pt"].summary  # XP make rate
    # Track 4 pregame WP (Five Factors) load-bearing facts.
    assert "37,774" in NARRATIVES["pregame_wp"].recipe
    assert "5FRDiff" in NARRATIVES["pregame_wp"].summary
    assert "0.535" in NARRATIVES["pregame_wp"].recipe  # PtsDiff R^2
    assert "0.0115" in NARRATIVES["pregame_wp"].recipe  # WP cal-err
    assert "16.46" in NARRATIVES["pregame_wp"].model  # Gaussian std


def test_new_heads_have_methodology_sections():
    """fg / xpass / two_pt carry the full enriched methodology blocks."""
    for mt in ("fg", "xpass", "two_pt"):
        n = NARRATIVES[mt]
        assert n.features.strip() and "| Feature | Type |" in n.features, mt
        assert "XGBoost" in n.model and "binary:logistic" in n.model, mt
        assert n.importance.strip(), mt


def test_methodology_sections_present_for_core_models():
    """Each narrative carries the enriched methodology blocks: a per-feature
    'Model features' table, a 'The model' algorithm/CV block, and a 'Feature
    importance' note — the nflfastR-post structure.
    """
    for mt in ("ep", "wp_spread", "wp_naive", "qbr", "fourth_down", "rb_eval"):
        n = NARRATIVES[mt]
        assert n.features.strip(), f"{mt}.features empty"
        assert n.model.strip(), f"{mt}.model empty"
        assert n.importance.strip(), f"{mt}.importance empty"


def test_features_blocks_describe_each_feature_as_table():
    """The 'Model features' block is a Markdown table (one row per feature)."""
    for mt in ("ep", "wp_spread", "qbr", "fourth_down", "rb_eval"):
        feats = NARRATIVES[mt].features
        assert "| Feature | Type |" in feats, f"{mt} features not a table"


def test_model_blocks_name_algorithm_and_cv():
    """'The model' must name the algorithm and the leave-one-season-out CV."""
    for mt in ("ep", "wp_spread", "wp_naive", "qbr"):
        model = NARRATIVES[mt].model
        assert "XGBoost" in model, f"{mt} model missing algorithm"
        assert "eave-one-season-out" in model or "LOSO" in model, f"{mt} model missing CV"
    assert "525 boosting rounds" in NARRATIVES["ep"].model
    assert "760 boosting rounds" in NARRATIVES["wp_spread"].model


def test_qbr_narrative_numbers_come_from_the_committed_gate_record():
    """Every holdout number in the xQBR prose is the gate record's, so a re-gated model
    (a new record) fails here until the prose is rewritten -- no hand-typed drift."""
    import json
    from pathlib import Path

    rec = json.loads((Path(__file__).resolve().parents[2] / "models" / "qbr" / "qbr.gate.json").read_text())
    inc, arm = rec["arms"]["incumbent"], rec["arms"][rec["chosen"]]
    text = NARRATIVES["qbr"].discussion
    want = [
        f"{rec['holdout']['holdout_matched']} quarterback-games in {arm['n_games']} games",
        f"from {inc['rmse']:.2f} (previous model) to {arm['rmse']:.2f}",
        f"from {inc['r']:.3f} to {arm['r']:.3f}",
        f"{arm['delta_mse']:.1f}, 95% game-clustered bootstrap CI [{arm['ci_lo']:.1f}, {arm['ci_hi']:.1f}]",
        f"from {inc['r_total_qbr']:.3f} to {arm['r_total_qbr']:.3f}",
        f"scored {rec['arms']['spread']['rmse']:.2f}",
    ]
    for w in want:
        assert w in text, w
    assert rec["chosen"] == "no_spread" and "without it" in text


def test_fourth_down_narrative_numbers_come_from_the_committed_gate_record():
    """The fourth-down prose quotes the shipped booster's own holdout record, not a typed-in 0.005."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "models" / "fourth_down"
    rec = json.loads((root / "fd_refit_r3.gate.json").read_text())
    arm = rec["arms"][rec["chosen"]]
    text = NARRATIVES["fourth_down"].discussion
    want = [
        f"{rec['n_plays']:,} held-out third and fourth downs",
        f"{rec['n_games']} games of the 2026 regular season",
        f"calibration error of {arm['cal_err']:.4f}",
        f"Brier score of {arm['brier']:.4f}",
        "fd_refit_r3.gate.json",
    ]
    for w in want:
        assert w in text, w
    assert "0.005" not in text
