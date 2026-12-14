from cfb_model_build.model_training.fourth_down.cli import build_parser


def test_train_fd_subcommand_present():
    p = build_parser()
    choices = p._subparsers._group_actions[0].choices  # type: ignore[attr-defined]
    assert "train-fd" in choices


def test_train_fd_accepts_final_dir_and_out():
    p = build_parser()
    args = p.parse_args(["train-fd", "--final-dir", "/tmp/final", "--out", "/tmp/fd.ubj"])
    assert args.final_dir == "/tmp/final"
    assert args.out == "/tmp/fd.ubj"
    assert args.seasons is None


def test_train_fd_accepts_seasons():
    p = build_parser()
    args = p.parse_args(
        ["train-fd", "--final-dir", "cfb/json/final", "--out", "fd.ubj", "--seasons", "2018", "2019", "2020"]
    )
    assert args.seasons == [2018, 2019, 2020]


def _seasons_trained(tmp_path, monkeypatch, *extra):
    import polars as pl
    import pytest

    from cfb_model_build.model_training.fourth_down import cli, train

    pl.DataFrame({"season": [2003, 2004], "game_id": [1, 2]}).write_parquet(tmp_path / "pbp.parquet")
    seen = {}

    class _Stop(Exception):
        pass

    def fake(plays, **_):
        seen["seasons"] = plays["season"].to_list()
        raise _Stop

    monkeypatch.setattr(train, "train_from_plays", fake)
    with pytest.raises(_Stop):
        cli.main(["train-fd", "--pbp", str(tmp_path / "pbp.parquet"), "--out", str(tmp_path / "fd.ubj"), *extra])
    return seen["seasons"]


def test_train_fd_defaults_to_the_first_train_season(tmp_path, monkeypatch):
    assert _seasons_trained(tmp_path, monkeypatch) == [2004]
    assert _seasons_trained(tmp_path, monkeypatch, "--seasons", "2003") == [2003]  # explicit is kept
