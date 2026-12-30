from __future__ import annotations

import argparse
import re
from dataclasses import replace
from pathlib import Path

from . import figures as figmod
from .discovery import discover_models
from .metrics import (
    binary_loso_metrics,
    ep_class_metrics,
    ep_loso_metrics,
    fd_gate_metrics,
    panel_calibration_note,
    provenance_from_card,
    pts_r2,
    qbr_loso_metrics,
    rb_eval_metrics,
    wp_loso_metrics,
    wp_naive_metrics,
    xgb_importance,
)
from .narratives import NARRATIVES
from .report import ModelReport, render_index, render_model_report

_SAFE_STEM = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_model_stem(model_type: str) -> str:
    stem = _SAFE_STEM.sub("_", model_type).strip("._")
    return stem or "model"


_TITLES = {
    "ep": "Expected Points (EP)",
    "wp_spread": "Win Probability (spread)",
    "wp_naive": "Win Probability (naive)",
    "qbr": "QBR",
    "cpoe": "CPOE",
    "fourth_down": "Fourth-Down Yards",
    "rb_eval": "RB Evaluation (xREPA)",
    "fg": "Field Goal (make prob)",
    "xpass": "Expected Pass",
    "two_pt": "Two-Point Conversion",
    "pregame_wp": "Pregame WP (Five Factors)",
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cfb_model_reports")
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--cache", default=None, help="warmed final.json cache for prediction-based metrics (optional)")
    ap.add_argument("--out", default="docs/models")
    ap.add_argument("--rb-loso", default=None, help="path to xrepa_loso.parquet (rb_eval metrics)")
    ap.add_argument("--no-figures", action="store_true", help="skip PNG figure generation (metrics + prose only)")
    return ap


def _art(args, name: str) -> Path:
    return Path(args.artifacts) / name


def _build_report(m, args, fig_dir: Path, out: Path) -> ModelReport:
    """Assemble an enriched ModelReport: real metrics + figures + authored prose."""
    metrics: dict = {}
    figures: list = []          # generic (Figures section)
    cal_figures: list = []      # -> "Calibration Results"
    imp_figures: list = []      # -> "Feature importance"
    notes: list = []
    prov = provenance_from_card(m.card)
    mt = m.model_type
    make_figs = not args.no_figures

    if mt == "ep":
        oof = _art(args, "loso_ep_oof.parquet")
        if oof.exists():
            metrics.update(ep_loso_metrics(oof))
            class_oof = _art(args, "loso_ep_class_oof.parquet")
            same_fit = False
            if class_oof.exists():
                cm = ep_class_metrics(class_oof, oof)
                same_fit = bool(cm)
                if cm:
                    metrics.update(cm)
                else:
                    notes.append(
                        "loso_ep_class_oof.parquet lacks y/p0..p6 or is not from the same fit as "
                        "loso_ep_oof.parquet; its pooled mlogloss, accuracy and calibration figure "
                        "are left out. `model_training loso --model ep --oof-out` writes both files."
                    )
            if make_figs:
                # The signature 7-class faceted calibration (cfbscrapR 02-EPA-Model.R)
                # needs per-class softprob, persisted in loso_ep_class_oof.parquet.
                if same_fit:
                    cal_figures += figmod.build_ep_class_calibration(class_oof, fig_dir, out)
                elif not class_oof.exists():
                    notes.append(
                        "7-class EP calibration figure requires loso_ep_class_oof.parquet "
                        "(`model_training loso --model ep --oof-out` writes it)."
                    )
                # Scalar EP-vs-realized calibration (kept as a secondary view).
                cal_figures += figmod.build_ep_calibration(oof, fig_dir, out)
        else:
            notes.append("EP LOSO metrics require artifacts/loso_ep_oof.parquet.")

    elif mt == "wp_spread":
        oof = _art(args, "loso_wp_oof.parquet")
        if oof.exists():
            metrics.update(wp_loso_metrics(oof))
        else:
            notes.append("WP LOSO metrics require artifacts/loso_wp_oof.parquet.")
        if make_figs:
            period_oof = _art(args, "loso_wp_spread_period_oof.parquet")
            if period_oof.exists():
                cal_figures += figmod.build_wp_quarter_calibration(
                    period_oof, fig_dir, out, stem="wp_spread_calibration",
                    title="Win Probability (spread) — LOSO Calibration",
                    subtitle="Predicted WP bin vs Observed win rate (faceted by quarter)",
                )
            elif oof.exists():
                by_q = figmod.derive_quarter_aligned(_art(args, "pbp_full.parquet"), oof)
                cal_figures += figmod.build_wp_calibration(
                    oof, fig_dir, out, stem="wp_spread_calibration",
                    title="Win Probability (spread) — LOSO Calibration",
                    subtitle="Predicted WP bin vs Observed win rate (faceted by quarter)",
                    by_quarter=by_q,
                )

    elif mt == "wp_naive":
        period_oof = _art(args, "loso_wp_naive_oof.parquet")
        if period_oof.exists():
            metrics.update(wp_loso_metrics(period_oof))  # y + wp_pred present
            if make_figs:
                cal_figures += figmod.build_wp_quarter_calibration(
                    period_oof, fig_dir, out, stem="wp_naive_calibration",
                    title="Win Probability (naive) — LOSO Calibration",
                    subtitle="Predicted WP bin vs Observed win rate (faceted by quarter)",
                )
        else:
            nm = wp_naive_metrics(
                m.model_path, _art(args, "pbp_full.parquet"), _art(args, "loso_wp_oof.parquet")
            )
            if nm:
                metrics.update(nm)
                notes.append(
                    "Naive-WP calibration fell back to in-sample (no LOSO OOF found). Regenerate "
                    "loso_wp_naive_oof.parquet via `python -m cfb_model_build.model_training.loso_oof_extra "
                    "--targets wp_naive` for the out-of-sample figure."
                )
            else:
                notes.append(
                    "Naive-WP metrics require loso_wp_naive_oof.parquet (preferred) or "
                    "wp_naive.ubj + pbp_full.parquet + loso_wp_oof.parquet."
                )

    elif mt == "qbr":
        oof = _art(args, "loso_qbr_oof.parquet")
        if oof.exists():
            metrics.update(qbr_loso_metrics(oof))
            if make_figs:
                cal_figures += figmod.build_qbr_scatter(oof, fig_dir, out)
        else:
            notes.append("QBR LOSO metrics require artifacts/loso_qbr_oof.parquet.")

    elif mt == "cpoe":
        try:
            imp = xgb_importance(m.model_path, top_n=8)
            metrics["importance_top"] = ", ".join(f"{k}:{v}" for k, v in imp.items())
        except Exception as e:  # noqa: BLE001
            notes.append(f"feature importance unavailable: {e}")
        notes.append(
            "No CPOE LOSO OOF parquet is shipped, so a per-play completion-probability "
            "calibration figure is not rendered here; see Provenance for the model card. "
            "CPOE is the percentage-point residual 100*(complete_pass - cp)."
        )

    elif mt == "fourth_down":
        try:
            imp = xgb_importance(m.model_path, top_n=8)
            metrics["importance_top"] = ", ".join(f"{k}:{v}" for k, v in imp.items())
        except Exception as e:  # noqa: BLE001
            notes.append(f"feature importance unavailable: {e}")
        gate = fd_gate_metrics(m.model_path)
        metrics.update(gate)
        if not gate:
            notes.append(
                "No gate record (beside the model or in models/fourth_down/) names this booster's sha256, "
                "so no held-out calibration number is reported for it."
            )
        if make_figs:
            figs = figmod.build_fd_figures(
                m.model_path, _art(args, "pbp_full.parquet"), fig_dir, out
            )
            if figs:
                # First is calibration, second (if present) is feature importance.
                cal_figures.append(figs[0])
                imp_figures += figs[1:]
            else:
                notes.append("Fourth-down figures require pbp_full.parquet + model_training on the path.")

    elif mt == "rb_eval":
        loso = args.rb_loso or str(_art(args, "xrepa_loso.parquet"))
        if Path(loso).exists():
            metrics.update(rb_eval_metrics(loso))
            if make_figs:
                cal_figures += figmod.build_rb_calibration(loso, fig_dir, out)
        else:
            notes.append("rb_eval LOSO metrics require xrepa_loso.parquet (run `python -m cfb_model_build.rb_eval train`).")

    elif mt == "fg":
        oof = _art(args, "loso_fg_oof.parquet")
        if oof.exists():
            metrics.update(binary_loso_metrics(oof, pred_col="fg_pred", event_col="made"))
            if make_figs:
                cal_figures += figmod.build_fg_calibration(oof, fig_dir, out)
        else:
            notes.append("FG LOSO metrics require artifacts/loso_fg_oof.parquet.")

    elif mt == "xpass":
        oof = _art(args, "loso_xpass_oof.parquet")
        if oof.exists():
            metrics.update(binary_loso_metrics(oof, pred_col="xpass", event_col="is_pass"))
            if make_figs:
                cal_figures += figmod.build_xpass_calibration(oof, fig_dir, out)
        else:
            notes.append("xPass LOSO metrics require artifacts/loso_xpass_oof.parquet.")
        try:
            imp = xgb_importance(m.model_path, top_n=8)
            metrics["importance_top"] = ", ".join(f"{k}:{v}" for k, v in imp.items())
        except Exception as e:  # noqa: BLE001
            notes.append(f"feature importance unavailable: {e}")

    elif mt == "two_pt":
        oof = _art(args, "loso_two_pt_oof.parquet")
        if oof.exists():
            metrics.update(binary_loso_metrics(oof, pred_col="two_pt_pred", event_col="made"))
            if make_figs:
                cal_figures += figmod.build_two_pt_calibration(oof, fig_dir, out)
        else:
            notes.append("two_pt LOSO metrics require artifacts/loso_two_pt_oof.parquet.")

    elif mt == "pregame_wp":
        oof = _art(args, "loso_pgwp_oof.parquet")
        if oof.exists():
            metrics.update(binary_loso_metrics(oof, pred_col="pred_wp", event_col="win"))
            metrics["pts_diff_r2_loso"] = pts_r2(oof)
            if make_figs:
                cal_figures += figmod.build_pregame_wp_calibration(oof, fig_dir, out)
        else:
            notes.append("pregame_wp LOSO metrics require artifacts/loso_pgwp_oof.parquet.")

    else:  # unknown model_type: best-effort importance
        if m.model_path.suffix == ".ubj":
            try:
                imp = xgb_importance(m.model_path, top_n=8)
                metrics["importance_top"] = ", ".join(f"{k}:{v}" for k, v in imp.items())
            except Exception as e:  # noqa: BLE001
                notes.append(f"feature importance unavailable: {e}")

    narr = NARRATIVES.get(mt)
    all_figs = figures + cal_figures + imp_figures
    # EP's seven panels are seven outcomes of one play, so pooling them says nothing.
    panel_note = ""
    if mt in ("wp_spread", "wp_naive", "xpass") and cal_figures:
        panel_note = panel_calibration_note((out / cal_figures[0]).with_suffix(".csv"))

    return ModelReport(
        model_type=mt,
        title=_TITLES.get(mt, mt),
        metrics=metrics,
        figures=all_figs,
        provenance=prov,
        notes=notes,
        summary=narr.summary if narr else "",
        recipe=narr.recipe if narr else "",
        discussion=narr.discussion if narr else "",
        limitations=narr.limitations if narr else "",
        features=narr.features if narr else "",
        model=narr.model if narr else "",
        importance=narr.importance if narr else "",
        calibration_figures=cal_figures,
        calibration_caption=panel_note,
        importance_figures=imp_figures,
        run_id=prov.get("run_id") or "",
    )


def _refuse_two_retrains(models) -> None:
    """Raise when two trained files would write one report.

    A folder holding more than one retrain is searched in full, so the last copy in sort order used
    to win, with the other's figures. The publisher refuses the same folder.
    """
    seen: dict[str, Path] = {}
    for m in models:
        stem = _safe_model_stem(m.model_type)
        if stem in seen:
            raise RuntimeError(
                f"{seen[stem]} and {m.model_path} would both write {stem}.md; "
                "point --artifacts at the folder of one retrain"
            )
        seen[stem] = m.model_path


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    found = discover_models(args.artifacts)
    _refuse_two_retrains(found)
    out = Path(args.out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for m in found:
        r = _build_report(m, args, fig_dir, out)
        safe_stem = _safe_model_stem(m.model_type)
        report_path = (out / f"{safe_stem}.md").resolve()
        if out.resolve() != report_path.parent:
            raise ValueError(f"Unsafe model_type for output path: {m.model_type}")
        r = replace(r, model_type=safe_stem)
        report_path.write_text(render_model_report(r), encoding="utf-8")
        reports.append(r)
    (out / "README.md").write_text(render_index(reports), encoding="utf-8")
    print(
        f"model_reports: wrote {len(reports)} report(s) -> {out} "
        f"(models: {', '.join(r.model_type for r in reports) or 'none'})"
    )
    return 0
