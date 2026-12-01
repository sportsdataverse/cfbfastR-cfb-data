"""Per-season model_pbp / training-frame write + publish (cfb_model_pbp.seasons)."""

import polars as pl

from cfb_model_build.cfb_model_pbp import seasons as S


def test_json_cells_encodes_nested_and_keeps_nulls():
    df = pl.DataFrame(
        {
            "id": [1, 2],
            "teamParticipants": [[{"id": "61", "order": 1, "type": "offense"}], None],
        }
    )
    out = S.json_cells(df)
    assert out.schema["teamParticipants"] == pl.Utf8
    assert out["teamParticipants"].to_list() == [
        '[{"id":"61","order":1,"type":"offense"}]',
        None,
    ]
    assert out["id"].to_list() == [1, 2]  # flat columns untouched


def test_run_season_writes_all_three_formats_and_publishes_each(tmp_path, monkeypatch):
    frames = {
        "model_pbp": pl.DataFrame({"game_id": [401], "id": [1], "season": [2025], "passer_player_id": [7]}),
        "pbp_train": pl.DataFrame({"game_id": [401], "id": [1], "season": [2025], "teamParticipants": ["[]"]}),
    }
    monkeypatch.setattr(S, "build_frames", lambda season, final_dir, **kw: frames)
    published = []
    import cfb_data_build.publish as P

    monkeypatch.setattr(
        P,
        "publish_dataset",
        lambda spec, season, base: published.append((spec.stem, season)),
    )
    rows = S.run_season(2025, tmp_path / "final", base=tmp_path / "cfb", cp_model="cp.ubj", publish=True)
    assert rows == {"model_pbp": 1, "pbp_train": 1}
    for ds, stem in (("model_pbp", "model_pbp"), ("pbp_train", "cfb_pbp_train")):
        root = tmp_path / "cfb" / ds
        assert (root / "parquet" / f"{stem}_2025.parquet").exists()
        assert (root / "rds" / f"{stem}_2025.rds").exists()
        assert (root / "csv" / f"{stem}_2025.csv.gz").exists()
        assert not (root / "csv" / f"{stem}_2025.csv").exists()  # gzipped, one csv artifact
        assert (root / f"cfb_{ds}_in_data_repo.csv").exists()
    assert published == [("model_pbp", 2025), ("cfb_pbp_train", 2025)]
    assert {s.tag for s in S.SPECS.values()} == {"espn_cfb_model_pbp"}


def test_run_season_without_publish_never_uploads(tmp_path, monkeypatch):
    monkeypatch.setattr(
        S,
        "build_frames",
        lambda season, final_dir, **kw: {"model_pbp": pl.DataFrame({"id": [1]})},
    )
    import cfb_data_build.publish as P

    def boom(*a, **k):
        raise AssertionError("published without --publish")

    monkeypatch.setattr(P, "publish_dataset", boom)
    assert S.run_season(2025, tmp_path, base=tmp_path / "cfb", cp_model="cp.ubj") == {"model_pbp": 1}


def test_pbp_train_is_a_season_slice_of_the_corpus(tmp_path):
    """The training frame is never rebuilt per season: its sample weights are corpus-wide."""
    corpus = tmp_path / "pbp_full.parquet"
    pl.DataFrame({"season": [2024, 2025, 2025], "id": [1, 2, 3], "Total_W_Scaled": [0.1, 0.5, 0.9]}).write_parquet(
        corpus
    )
    out = S.build_frames(2025, None, cp_model="cp.ubj", datasets=("pbp_train",), corpus=corpus)
    assert out["pbp_train"]["id"].to_list() == [2, 3]
    assert out["pbp_train"]["Total_W_Scaled"].to_list() == [0.5, 0.9]  # the corpus weights, unchanged


def test_pbp_train_without_a_corpus_refuses():
    import pytest

    with pytest.raises(ValueError, match="corpus"):
        S.build_frames(2025, None, cp_model="cp.ubj", datasets=("pbp_train",))
