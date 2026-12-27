"""Optional metadata from real ESPN captures at sportsdataverse-py@7d8b52a58c2 (#2166).

fixtures/play_metadata.json takes drives.previous[].plays from tests/cfb/fixtures/
summary_{401628455,332990030}.json and summary_{242972641,401752671}_trimmed.json.gz.
Select id, mediaId and teamParticipants when present, run _stable_play_metadata
on each game's full projection and retain just the shown play by id.
"""

import json
from pathlib import Path

import polars as pl
import pytest

from cfb_data_build import build
from cfb_data_build.pbp import build_pbp_frame
from cfb_data_build.reshape import bind_games
from cfb_model_build.cfb_model_pbp import seasons
from cfb_model_build.model_training.ingest import _read_final_plays, build_training_frame


@pytest.fixture
def games():
    return json.loads((Path(__file__).parent / "fixtures/play_metadata.json").read_bytes())


@pytest.mark.parametrize("output", ["full", "default", "lean"])
def test_metadata_across_games(games, output):
    frames = [build_pbp_frame(g, output=output) for g in games.values()]
    for frame in frames:
        assert frame.schema["mediaId"] == frame.schema["teamParticipants"] == pl.String
    combined = bind_games(frames)
    expected = [g["plays"][0] for g in games.values()]
    assert combined["mediaId"].to_list() == [p["mediaId"] for p in expected]
    assert [json.loads(s) for s in combined["teamParticipants"]] == [
        p["teamParticipants"] for p in expected
    ]


def test_partial_fields_and_legacy_omission(games):
    game = games["401628455"]
    play = game["plays"][0]
    del play["mediaId"]
    assert "mediaId" not in build_pbp_frame(game).columns
    play["teamParticipants"] = None
    frame = build_pbp_frame(game)
    assert frame.schema["teamParticipants"] == pl.String
    assert frame["teamParticipants"].to_list() == [None]


@pytest.mark.parametrize("column", ["mediaId", "teamParticipants"])
def test_mixed_scalar_types_rejected_before_inference(games, column, tmp_path):
    game = games["332990030"]
    play = game["plays"][0]
    game["plays"].append({**play, column: int(play["mediaId"])})
    with pytest.raises(TypeError, match=column):
        build_pbp_frame(game)
    final = tmp_path / "332990030.json"
    final.write_text(json.dumps(game))
    with pytest.raises(TypeError, match=column):
        build_training_frame([final], [game["season"]])
    scoring = _read_final_plays([final], [game["season"]])
    assert scoring["id"].to_list() == [play["id"], play["id"]]
    assert column not in scoring


def test_one_rejected_game_blocks_the_entire_pbp_write(games, tmp_path, monkeypatch):
    bad = games["401628455"]
    bad["plays"][0]["mediaId"] = bad["plays"][0]["teamParticipants"]
    ids = [games["332990030"]["id"], bad["id"]]
    for gid in ids:
        (tmp_path / f"{gid}.json").write_text(json.dumps(games[str(gid)]))
    monkeypatch.setattr(build, "season_game_ids", lambda *_: ids)
    monkeypatch.setattr(build, "write_dataset", lambda *a, **kw: pytest.fail("partial write"))
    with pytest.raises(TypeError, match="401628455.*mediaId"):
        build.build_season(build.REGISTRY["pbp"], bad["season"], cache_dir=tmp_path, fetch=False, base=tmp_path)


def test_training_metadata_and_schema_only_change(games, tmp_path):
    game = games["401752671"]
    season = game["season"]
    final = tmp_path / "401752671.json"
    final.write_text(json.dumps(game))
    raw = _read_final_plays([final], [season], release_metadata=True)
    corpus = tmp_path / "sample.parquet"
    raw.write_parquet(corpus)
    frame = seasons.build_frames(
        season, None, cp_model="", datasets=("pbp_train",), corpus=corpus
    )["pbp_train"]
    assert frame.schema["mediaId"] == pl.String and frame["mediaId"][0] is None
    assert json.loads(frame["teamParticipants"][0]) == game["plays"][0]["teamParticipants"]
    path = tmp_path / "pbp_train" / "parquet" / f"cfb_pbp_train_{season}.parquet"
    path.parent.mkdir(parents=True)
    frame.with_columns(pl.lit(None).alias("mediaId")).write_parquet(path)
    assert not seasons.unchanged(frame, seasons.PBP_TRAIN, season, tmp_path)
    frame.write_parquet(path)
    assert seasons.unchanged(frame, seasons.PBP_TRAIN, season, tmp_path)


def test_existing_training_corpus_validated_before_json_encoding(games):
    raw = pl.DataFrame(games["401628455"]["plays"])
    teams = pl.col("teamParticipants")
    with pytest.raises(TypeError, match="mediaId"):
        seasons.json_cells(raw.with_columns(mediaId=teams))
    for malformed in (
        teams.list.first(),
        teams.list.eval(pl.element().struct.field("id")),
        teams.list.eval(pl.lit(None)),
        teams.list.eval(pl.when(pl.element().struct.field("order") == 1).then(pl.element())),
    ):
        with pytest.raises(TypeError, match="teamParticipants"):
            seasons.json_cells(raw.with_columns(teamParticipants=malformed))
    empty = raw.with_columns(teamParticipants=teams.list.head(0).cast(pl.List(pl.Null)))
    assert seasons.json_cells(empty)["teamParticipants"].to_list() == ["[]"]
