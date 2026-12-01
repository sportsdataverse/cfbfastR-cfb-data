"""Per-season model_pbp / training-frame write + publish (cfb_model_pbp.seasons)."""

import json

import polars as pl
import pytest

from cfb_model_build.cfb_model_pbp import seasons as S


def _finals(tmp_path):
    """A final store + schedule master: 2025 = 101, 102 (listed) and 901 (off-schedule)."""
    fd = tmp_path / "final"
    fd.mkdir()
    for gid, season in {101: 2025, 102: 2025, 103: 2024, 901: 2025, 902: 2024}.items():
        (fd / f"{gid}.json").write_text(json.dumps({"season": season, "plays": []}))
    (fd / "notes.json").write_text("{}")  # not a final
    sched = tmp_path / "sched.parquet"
    pl.DataFrame({"game_id": [101, 102, 103], "season": [2025, 2025, 2024]}).write_parquet(sched)
    return fd, sched


def test_season_finals_is_master_plus_offschedule_of_that_season(tmp_path):
    fd, sched = _finals(tmp_path)
    got = S.season_finals(fd, 2025, schedule=sched)
    assert [p.name for p in got] == ["101.json", "102.json", "901.json"]
    assert [p.name for p in S.season_finals(fd, 2024, schedule=sched)] == [
        "103.json",
        "902.json",
    ]


def test_offschedule_seasons_are_cached_and_parsed_once(tmp_path):
    fd, sched = _finals(tmp_path)
    cache = tmp_path / "cfb" / "model_pbp" / ".offschedule_seasons.json"
    S.season_finals(fd, 2025, schedule=sched, cache=cache)
    assert json.loads(cache.read_text()) == {"901": 2025, "902": 2024}
    (fd / "901.json").write_text("not json")  # a re-parse would raise
    assert [p.name for p in S.season_finals(fd, 2025, schedule=sched, cache=cache)][-1] == "901.json"


def test_json_cells_encodes_lists_and_structs_and_keeps_nulls():
    df = pl.DataFrame(
        {
            "id": [1, 2],
            "teamParticipants": [[{"id": "61", "order": 1}], None],
            "start": [{"down": 1}, {"down": 2}],
        }
    )
    out = S.json_cells(df)
    assert out.schema["teamParticipants"] == pl.Utf8 and out.schema["start"] == pl.Utf8
    assert out["teamParticipants"].to_list() == ['[{"id":"61","order":1}]', None]
    assert out["start"].to_list() == ['{"down":1}', '{"down":2}']
    assert out["id"].to_list() == [1, 2]


def test_pbp_train_is_the_season_slice_with_int64_play_keys(tmp_path):
    """Never rebuilt per season: the corpus weights are corpus-wide, so they must come through as-is."""
    corpus = tmp_path / "pbp_full.parquet"
    pl.DataFrame(
        {
            "season": [2024, 2025, 2025, 2026],
            "id": ["1", "2", "3", "4"],
            "sequenceNumber": ["10", "20", "30", "40"],
            "Total_W_Scaled": [0.1, 0.5, 0.9, 0.3],
            "teamParticipants": [[{"id": "1"}], [{"id": "2"}], None, [{"id": "4"}]],
        }
    ).write_parquet(corpus)
    out = S.build_frames(2025, None, cp_model="cp.ubj", datasets=("pbp_train",), corpus=corpus)["pbp_train"]
    assert out["id"].to_list() == [2, 3] and out.schema["id"] == pl.Int64
    assert out.schema["sequenceNumber"] == pl.Int64
    assert out["Total_W_Scaled"].to_list() == [0.5, 0.9]
    assert out["teamParticipants"].to_list() == ['[{"id":"2"}]', None]


def test_pbp_train_without_a_corpus_refuses():
    with pytest.raises(ValueError, match="corpus"):
        S.build_frames(2025, None, cp_model="cp.ubj", datasets=("pbp_train",))


@pytest.mark.parametrize(
    "argv",
    [["-s", "2025"], ["-s", "2025", "--datasets", "pbp_train", "--final-dir", "x"]],
)
def test_main_refuses_missing_inputs(argv):
    with pytest.raises(SystemExit):
        S.main(argv)


def _frames(date="2026-12-01"):
    return {
        "model_pbp": pl.DataFrame({"game_id": [401], "id": [1], "epa": [0.5], "scored_date": [date]}),
        "pbp_train": pl.DataFrame({"game_id": [401], "id": [1], "season": [2025], "teamParticipants": ["[]"]}),
    }


def test_run_season_writes_all_three_formats_and_publishes_each_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "build_frames", lambda season, final_dir, **kw: _frames())
    published = []
    import cfb_data_build.publish as P

    monkeypatch.setattr(
        P,
        "publish_dataset",
        lambda spec, season, base: published.append((spec.dataset, season)),
    )
    rows = S.run_season(2025, "final", base=tmp_path / "cfb", cp_model="cp.ubj", publish=True)
    assert rows == {"model_pbp": 1, "pbp_train": 1}
    for ds, stem in (("model_pbp", "model_pbp"), ("pbp_train", "cfb_pbp_train")):
        root = tmp_path / "cfb" / ds
        assert (root / "parquet" / f"{stem}_2025.parquet").exists()
        assert (root / "rds" / f"{stem}_2025.rds").exists()
        assert (root / "csv" / f"{stem}_2025.csv.gz").exists()
        assert not (root / "csv" / f"{stem}_2025.csv").exists()  # gzipped: one csv artifact
    assert published == [("model_pbp", 2025), ("pbp_train", 2025)]
    assert {s.tag for s in S.SPECS.values()} == {"espn_cfb_model_pbp"}


def test_an_unchanged_season_is_not_rewritten_and_publish_only_reconciles(tmp_path, monkeypatch):
    """A nightly run with no new final adds no git history; publish_dataset's sha check uploads nothing."""
    import cfb_data_build.publish as P

    published = []
    monkeypatch.setattr(P, "publish_dataset", lambda spec, season, base: published.append(spec.dataset))
    monkeypatch.setattr(S, "build_frames", lambda season, final_dir, **kw: _frames("2026-12-01"))
    S.run_season(2025, "final", base=tmp_path / "cfb", cp_model="cp.ubj", publish=True)
    pq = tmp_path / "cfb" / "model_pbp" / "parquet" / "model_pbp_2025.parquet"
    before = pq.read_bytes()

    monkeypatch.setattr(S, "build_frames", lambda season, final_dir, **kw: _frames("2026-12-02"))  # only the stamp
    assert S.run_season(2025, "final", base=tmp_path / "cfb", cp_model="cp.ubj", publish=True) == {
        "model_pbp": 0,
        "pbp_train": 0,
    }
    assert pq.read_bytes() == before
    # still offered to publish_dataset (its own sha256 check uploads nothing when the release matches)
    assert published == ["model_pbp", "pbp_train", "model_pbp", "pbp_train"]

    changed = _frames("2026-12-03")
    changed["model_pbp"] = changed["model_pbp"].with_columns(epa=pl.lit(0.7))  # a real change
    monkeypatch.setattr(S, "build_frames", lambda season, final_dir, **kw: changed)
    assert S.run_season(2025, "final", base=tmp_path / "cfb", cp_model="cp.ubj", publish=True)["model_pbp"] == 1
    assert published[-2:] == ["model_pbp", "pbp_train"]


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
    assert S.run_season(2025, "final", base=tmp_path / "cfb", cp_model="cp.ubj") == {"model_pbp": 1}
