"""Join-key ids publish as Int64 everywhere (parity audit P1-8).

Eleven tags shipped ``team_id`` as text while ``espn_cfb_team_box`` and the rest
ship Int64, so a join across tags raised or matched nothing. ``write_dataset``
casts the key and ``publish_dataset`` refuses to upload a parquet that drifted.
"""

import polars as pl
import pytest

from cfb_data_build import publish
from cfb_data_build.config import SUMMARIES_REGISTRY
from cfb_data_build.io import assert_int64_ids, conform_ids, write_dataset


def test_text_team_id_is_parsed_to_int64_keeping_nulls():
    out = conform_ids(pl.DataFrame({"team_id": ["2", None, "2483"], "x": [1, 2, 3]}))
    assert out.schema["team_id"] == pl.Int64
    assert out["team_id"].to_list() == [2, None, 2483]


@pytest.mark.parametrize("bad", ["2.0", "UNK", " 2"])
def test_a_non_integer_text_id_raises_instead_of_nulling(bad):
    with pytest.raises(pl.exceptions.InvalidOperationError):
        conform_ids(pl.DataFrame({"team_id": ["2", bad]}))


def test_a_float_id_raises():
    with pytest.raises(TypeError, match="Float64"):
        conform_ids(pl.DataFrame({"team_id": [2.0]}))


def test_a_narrow_int_widens_and_a_frame_without_the_key_is_untouched():
    out = conform_ids(pl.DataFrame({"team_id": pl.Series([2], dtype=pl.Int32)}))
    assert out.schema["team_id"] == pl.Int64
    df = pl.DataFrame({"game_id": ["401"]})
    assert conform_ids(df) is df


def test_write_dataset_publishes_int64_team_id(tmp_path):
    paths = write_dataset(
        pl.DataFrame({"season": [2025], "team_id": ["333"]}),
        "team_summaries",
        2025,
        "cfb_team_summaries",
        base=tmp_path,
    )
    assert pl.read_parquet_schema(paths["parquet"])["team_id"] == pl.Int64
    assert_int64_ids(paths["parquet"])


def test_publish_refuses_a_text_team_id_before_uploading_anything(tmp_path):
    spec = SUMMARIES_REGISTRY["team_summaries"]
    d = tmp_path / spec.dataset / "parquet"
    d.mkdir(parents=True)
    pl.DataFrame({"team_id": ["333"]}).write_parquet(d / f"{spec.stem}_2025.parquet")
    calls: list[list[str]] = []

    with pytest.raises(TypeError, match="team_id"):
        publish.publish_dataset(
            spec, 2025, base=tmp_path, runner=calls.append, digests=lambda t, r: {}
        )
    assert calls == []


def test_migrate_casts_only_text_seasons_and_keeps_the_tag_formats(
    tmp_path, monkeypatch
):
    from cfb_data_build import migrate_ids

    spec = SUMMARIES_REGISTRY["passing"]
    src = {  # what the release holds: 2024 already Int64, 2025 still text
        2024: pl.DataFrame({"team_id": [2]}),
        2025: pl.DataFrame({"team_id": ["2", None]}),
    }
    assets = [f"{spec.stem}_{s}.parquet" for s in src] + [f"{spec.stem}_2025.rds"]
    monkeypatch.setattr(migrate_ids, "_assets", lambda tag, repo: assets)

    def fake_gh(args, check):  # `gh release download TAG --repo R -p NAME -D DIR`
        name, dest = args[args.index("-p") + 1], args[args.index("-D") + 1]
        src[int(name[-12:-8])].write_parquet(f"{dest}/{name}")

    monkeypatch.setattr(migrate_ids.subprocess, "run", fake_gh)
    out = tmp_path / "out"

    assert migrate_ids.migrate(spec, out, publish=False, repo="r") == [2025]
    pq = out / spec.dataset / "parquet" / f"{spec.stem}_2025.parquet"
    assert pl.read_parquet(pq)["team_id"].to_list() == [2, None]
    assert (out / spec.dataset / "rds" / f"{spec.stem}_2025.rds").exists()
    assert not (out / spec.dataset / "parquet" / f"{spec.stem}_2024.parquet").exists()
