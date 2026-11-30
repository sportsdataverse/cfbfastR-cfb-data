"""The ESPN athlete id publishes as Int64 everywhere (ACC-2026-0088).

``player_id`` was text in the ``adv_*`` / ``usage_*`` tags and Int64 in
passing / rushing / receiving; the ``*_player_id`` role columns were text in
``espn_cfb_play_participants`` and Int64 in pbp. A player join across those
tags raised or matched nothing.
"""

import polars as pl
import pytest

from cfb_data_build import publish
from cfb_data_build.config import REGISTRY
from cfb_data_build.io import assert_int64_ids, conform_ids, write_dataset


def test_player_id_and_role_ids_are_parsed_to_int64_keeping_nulls():
    df = pl.DataFrame(
        {
            "player_id": ["4711408", None],
            "fumbler_player_id": [None, "5079376"],
            "forced_by_player_id": ["12", "34"],
        }
    )
    out = conform_ids(df)
    assert out.schema == {
        "player_id": pl.Int64,
        "fumbler_player_id": pl.Int64,
        "forced_by_player_id": pl.Int64,
    }
    assert out["player_id"].to_list() == [4711408, None]
    assert out["fumbler_player_id"].to_list() == [None, 5079376]


@pytest.mark.parametrize("col", ["player_id", "recoverer_player_id"])
@pytest.mark.parametrize("bad", ["4711408.0", "UNK"])
def test_a_non_integer_player_id_raises_instead_of_nulling(col, bad):
    with pytest.raises(pl.exceptions.InvalidOperationError):
        conform_ids(pl.DataFrame({col: ["1", bad]}))


def test_other_athlete_identifiers_are_untouched():
    # athlete_uid / athlete_guid are not integers; athlete_id is already Int64
    df = pl.DataFrame(
        {
            "athlete_uid": ["s:20~l:23~a:4711408"],
            "athlete_guid": ["52d61943-1f7b-3e04-9f82-1f4c279e1f01"],
            "player_name": ["A Player"],
        }
    )
    assert conform_ids(df) is df


def test_write_dataset_publishes_int64_player_ids(tmp_path):
    paths = write_dataset(
        pl.DataFrame(
            {"season": [2025], "player_id": ["4711408"], "tackler_player_id": ["9"]}
        ),
        "adv_tackles",
        2025,
        "adv_tackles",
        base=tmp_path,
    )
    schema = pl.read_parquet_schema(paths["parquet"])
    assert schema["player_id"] == pl.Int64
    assert schema["tackler_player_id"] == pl.Int64
    assert_int64_ids(paths["parquet"])


def test_publish_refuses_a_text_role_player_id_before_uploading_anything(tmp_path):
    spec = REGISTRY["play_participants"]
    d = tmp_path / spec.dataset / "parquet"
    d.mkdir(parents=True)
    pl.DataFrame({"fumbler_player_id": ["5079376"]}).write_parquet(
        d / f"{spec.stem}_2025.parquet"
    )
    calls: list[list[str]] = []

    with pytest.raises(TypeError, match="fumbler_player_id"):
        publish.publish_dataset(
            spec, 2025, base=tmp_path, runner=calls.append, digests=lambda t, r: {}
        )
    assert calls == []


def test_plural_list_columns_and_foreign_ids_are_untouched():
    # *_player_ids are JSON-list text; yahoo/cbs ids are another namespace (real values)
    df = pl.DataFrame(
        {
            "tackler_player_ids": ['["4711408","5079376"]'],
            "yahoo_player_id": ["ncaaf.p.243714"],
            "cbs_player_id": ["2873045"],
            "fox_player_id": ["104"],
        }
    )
    assert conform_ids(df) is df


def test_a_bad_value_names_the_column_and_the_values():
    with pytest.raises(pl.exceptions.InvalidOperationError) as e:
        conform_ids(pl.DataFrame({"passer_player_id": ["1", "2.0", "UNK", None]}))
    msg = str(e.value)
    assert "passer_player_id" in msg and "'2.0'" in msg and "'UNK'" in msg


def test_publish_checks_every_pinned_column_not_just_the_first(tmp_path):
    spec = REGISTRY["play_participants"]
    d = tmp_path / spec.dataset / "parquet"
    d.mkdir(parents=True)
    pl.DataFrame(
        {
            "team_id": pl.Series([2], dtype=pl.Int64),
            "player_id": pl.Series([7], dtype=pl.Int64),
            "passer_player_id": pl.Series([8], dtype=pl.Int64),
            "recoverer_player_id": ["5079376"],
        }
    ).write_parquet(d / f"{spec.stem}_2025.parquet")
    calls: list[list[str]] = []
    with pytest.raises(TypeError, match="recoverer_player_id") as e:
        publish.publish_dataset(
            spec, 2025, base=tmp_path, runner=calls.append, digests=lambda t, r: {}
        )
    assert "passer_player_id" not in str(e.value)
    assert calls == []


def test_a_numbered_repeat_role_id_is_pinned_too():
    # pbp sack_player_id2 was Null-typed in some seasons, Int64 in others
    out = conform_ids(
        pl.DataFrame(
            {"sack_player_id2": ["4711408", None], "sack_player_ids": ['["1"]', None]}
        )
    )
    assert out.schema["sack_player_id2"] == pl.Int64
    assert (
        out.schema["sack_player_ids"] == pl.String
    )  # the plural list column stays text
