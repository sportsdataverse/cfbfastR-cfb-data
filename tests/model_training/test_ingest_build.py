import os
import pathlib
import pytest
from cfb_model_build.model_training.ingest import build_training_frame

FINAL_DIR = pathlib.Path(
    os.environ.get(
        "CFB_FINAL_CACHE",
        pathlib.Path(__file__).resolve().parents[2] / "python" / ".cache" / "cfb_final",
    )
)


@pytest.mark.integration
@pytest.mark.skipif(not any(FINAL_DIR.glob("*.json")), reason="no backfill final.json on disk")
def test_build_frame_has_labels_and_weights():
    df = build_training_frame(FINAL_DIR, seasons=None)
    assert df.height > 0
    assert df["label"].null_count() == 0
    assert df["label"].is_in([0, 1, 2, 3, 4, 5, 6]).all()
    for col in ["Total_W_Scaled", "ScoreDiff_W", "next_score_half"]:
        assert col in df.columns
    from cfb_model_build.model_training.constants import EP_SOURCE
    for src in EP_SOURCE.values():
        assert src in df.columns

def test_pipeline_ingest_pins_the_2004_floor():
    # cfb-raw holds 2001-2003 finals too; ERA_BOUNDS has no pre-2004 bucket, so CI must not train on them
    wf = pathlib.Path(__file__).resolve().parents[2] / ".github" / "workflows" / "cfb_model_pipeline.yml"
    ingest = [ln for ln in wf.read_text(encoding="utf-8").splitlines() if "model_training ingest" in ln]
    assert len(ingest) == 1
    assert '--seasons $(seq 2004 "$(date +%Y)")' in ingest[0]
