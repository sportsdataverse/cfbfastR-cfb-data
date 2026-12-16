"""Offline tests for the ESPN depth-charts daily snapshot.

Covers the contracts that make the dataset trustworthy: the Int64 id boundary and
its no-silent-loss guarantee, the depth-chart grain (slot key, not position id),
same-day idempotency of the append, the hard rule that a zero-row league is never
written, and that the publish uploads the assets this run actually produced.

The payload flatten itself belongs to
``sportsdataverse.espn_snapshots.parse_depthchart_snapshot`` and is tested there
against real captures; these tests own the producer's half.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from sportsdataverse.espn_snapshots import DEPTHCHART_SNAPSHOT_SCHEMA

import espn_depthcharts_daily_snapshot as snap

STAMP = date(2026, 9, 2)

#: A real ESPN NHL depth-chart payload; provenance in the README beside it.
NHL_CAPTURE = Path(__file__).parent / "fixtures" / "espn_depthcharts" / "nhl_team_1_depthcharts_2026-12-15.json"
NHL_SWITCH = "SDV_DEPTHCHARTS_NHL"


@pytest.fixture(autouse=True)
def _nhl_switch_unset(monkeypatch):
    """Every test starts with the NHL switch off, whatever the runner's env holds."""
    monkeypatch.delenv(NHL_SWITCH, raising=False)


def _frame(*, teams: int = 2, season: int = 2026, as_of: date = STAMP) -> pl.DataFrame:
    """A parser-shaped frame: Utf8 ids, two teams, WR1/WR2 sharing a position id."""
    rows = []
    for team in range(1, teams + 1):
        for slot, rank_count in (("wr1", 2), ("wr2", 1)):
            for rank in range(1, rank_count + 1):
                rows.append(
                    {
                        "as_of_date": as_of,
                        "league": "nfl",
                        "season": season,
                        "season_type": 1,
                        "team_id": str(team),
                        "team_display_name": f"Team {team}",
                        "team_abbreviation": f"T{team}",
                        "group_id": "21",
                        "group_name": "3WR 1TE",
                        "position_slot": slot,
                        "position_id": "1",
                        "position_abbreviation": "WR",
                        "position_name": "Wide Receiver",
                        "depth_rank": rank,
                        "athlete_id": f"{4000000 + team * 10 + rank}",
                        "athlete_display_name": f"Player {team}-{slot}-{rank}",
                        "athlete_short_name": f"P. {rank}",
                        "espn_timestamp": "2026-09-02T18:02:40Z",
                    }
                )
    return pl.DataFrame(rows, schema=DEPTHCHART_SNAPSHOT_SCHEMA)


def _empty() -> pl.DataFrame:
    return pl.DataFrame([], schema=DEPTHCHART_SNAPSHOT_SCHEMA)


def test_schema_tracks_the_library_parser():
    """Derived from the parser's contract, not restated, so a column added
    upstream arrives here instead of being silently dropped."""
    assert list(snap.SCHEMA) == list(DEPTHCHART_SNAPSHOT_SCHEMA)
    assert all(snap.SCHEMA[c] == pl.Int64 for c in snap.ID_COLUMNS)
    assert all(snap.SCHEMA[c] == dtype for c, dtype in DEPTHCHART_SNAPSHOT_SCHEMA.items() if c not in snap.ID_COLUMNS)


def test_ids_are_cast_through_int_never_float():
    """``str(123.0)`` is ``"123.0"`` -- the trap the repo's id rule exists for.

    A float-shaped id must not round to 123 and must not vanish into a null join
    key either: it raises, and ``build`` skips that league with a log line.
    """
    cast = snap.cast_ids(_frame())
    assert all(cast.schema[c] == pl.Int64 for c in snap.ID_COLUMNS)
    assert cast["athlete_id"][0] == 4000011

    broken = _frame().with_columns(pl.lit("123.0").alias("athlete_id"))
    with pytest.raises(ValueError, match="did not survive the Int64 cast"):
        snap.cast_ids(broken)


def test_the_slot_key_survives_to_the_published_frame():
    """NFL ships wr1/wr2/wr3 slots that all carry position id 1. Without the slot
    key the grain is not unique and "who is the WR1" is unanswerable."""
    df = snap.cast_ids(_frame())

    assert df["position_id"].unique().to_list() == [1]
    assert sorted(df["position_slot"].unique().to_list()) == ["wr1", "wr2"]
    assert df.select(snap.SORT_KEYS).is_duplicated().sum() == 0


def test_empty_league_is_skipped_not_written(tmp_path):
    written = snap.build(
        ["nfl"],
        tmp_path,
        as_of=STAMP,
        fetch=lambda *_: _empty(),
        prior_reader=lambda *a, **k: None,
    )

    assert written == {}
    assert not list(tmp_path.rglob("*.parquet"))  # hard rule: no zero-row asset


def test_rerunning_the_same_day_is_idempotent():
    day1 = snap.cast_ids(_frame(as_of=date(2026, 9, 1)))
    day2 = snap.cast_ids(_frame(as_of=STAMP))
    history = snap.append_snapshot(day1, day2, snap.SORT_KEYS)

    assert history.height == 12  # 6 rows a day, two days
    assert history["as_of_date"].n_unique() == 2

    # the chart changed within the day: a team dropped out of the report
    day2_again = snap.cast_ids(_frame(teams=1, as_of=STAMP))
    rerun = snap.append_snapshot(history, day2_again, snap.SORT_KEYS)

    assert rerun.height == 9  # 6 from day 1 + 3 REPLACING day 2's 6, not 15
    assert rerun.filter(pl.col("as_of_date") == STAMP).height == 3
    assert rerun.filter(pl.col("as_of_date") == date(2026, 9, 1)).height == 6
    assert snap.append_snapshot(rerun, day2_again, snap.SORT_KEYS).equals(rerun)


def test_build_appends_to_the_prior_release_asset(tmp_path):
    prior = snap.append_snapshot(None, snap.cast_ids(_frame(as_of=date(2026, 9, 1))), snap.SORT_KEYS)
    seen: dict[str, str] = {}

    def prior_reader(tag, asset, **_):
        seen["tag"], seen["asset"] = tag, asset
        return prior

    written = snap.build(
        ["nfl"],
        tmp_path,
        as_of=STAMP,
        fetch=lambda *_: _frame(),
        prior_reader=prior_reader,
    )

    assert seen == {"tag": "espn_nfl_depthcharts", "asset": "depthcharts_2026.parquet"}
    assert written == {"espn_nfl_depthcharts/depthcharts_2026.parquet": 12}

    on_disk = pl.read_parquet(tmp_path / "espn_nfl_depthcharts" / "depthcharts_2026.parquet")
    assert on_disk["as_of_date"].n_unique() == 2
    assert on_disk.schema["athlete_id"] == pl.Int64


def test_one_failing_league_does_not_sink_the_run(tmp_path):
    def fetch(league, _as_of):
        if league == "nba":
            raise RuntimeError("boom")
        return _frame()

    written = snap.build(
        ["nba", "nfl"],
        tmp_path,
        as_of=STAMP,
        fetch=fetch,
        prior_reader=lambda *a, **k: None,
    )

    assert list(written) == ["espn_nfl_depthcharts/depthcharts_2026.parquet"]


def test_only_the_three_leagues_espn_publishes_are_wired_by_default():
    """wnba / cfb answer 200 with the ``depthchart`` key absent (probed live
    2026-09-02), so they are not wired at all. nhl publishes depth charts again
    (re-probed 2026-12-15) and is wired, but only behind its switch.
    ``team_transactions`` is dead ({} on 10/10 probes) and is not wired at all."""
    assert snap.LEAGUES == ("nfl", "nba", "mlb")
    assert snap.OPT_IN_LEAGUES == {"nhl": NHL_SWITCH}
    assert snap.ALL_LEAGUES == ("nfl", "nba", "mlb", "nhl")
    assert snap.REQUEST_DELAY >= 1.5


@pytest.mark.parametrize("value", [None, "", "0", "false", "no", " "])
def test_nhl_switch_off_leaves_nhl_out(value):
    env = {} if value is None else {NHL_SWITCH: value}
    assert snap.enabled_leagues(env) == ("nfl", "nba", "mlb")
    assert snap.select_leagues(None, env) == ["nfl", "nba", "mlb"]
    # naming it in -l does not bypass the switch (the workflow input is shared with injuries)
    assert snap.select_leagues(["nhl"], env) == []
    assert snap.select_leagues(["nfl", "nhl"], env) == ["nfl"]


def test_an_unrecognized_switch_value_stays_off_but_is_logged(caplog):
    with caplog.at_level("WARNING", logger=snap.logger.name):
        assert snap.enabled_leagues({NHL_SWITCH: "yes"}) == ("nfl", "nba", "mlb")
    assert "depthcharts_switch_unrecognized" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger=snap.logger.name):
        snap.enabled_leagues({NHL_SWITCH: "0"})
        snap.enabled_leagues({})
    assert "depthcharts_switch_unrecognized" not in caplog.text


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " 1 "])
def test_nhl_switch_on_includes_nhl(value):
    env = {NHL_SWITCH: value}
    assert snap.enabled_leagues(env) == ("nfl", "nba", "mlb", "nhl")
    assert snap.select_leagues(None, env) == ["nfl", "nba", "mlb", "nhl"]
    assert snap.select_leagues(["nhl"], env) == ["nhl"]


def test_default_run_is_unchanged_with_the_switch_off(tmp_path, monkeypatch):
    """No ``-l`` and no switch fetches exactly the three leagues it did before NHL was wired."""
    fetched: list[str] = []
    monkeypatch.setattr(snap, "fetch_league", lambda league, _as_of: fetched.append(league) or _frame())
    monkeypatch.setattr(snap, "read_prior", lambda *a, **k: None)
    monkeypatch.setattr(snap, "_publish", lambda *a, **k: pytest.fail("published without --publish"))

    assert snap.main(["--out", str(tmp_path)]) == 0
    assert fetched == ["nfl", "nba", "mlb"]


def test_main_with_nhl_named_but_switch_off_fetches_nothing(tmp_path, monkeypatch, capsys, caplog):
    monkeypatch.setattr(snap, "fetch_league", lambda *_: pytest.fail("fetched nhl with the switch off"))
    monkeypatch.setattr(snap, "_publish", lambda *a, **k: pytest.fail("published with the switch off"))

    with caplog.at_level("WARNING", logger=snap.logger.name):
        assert snap.main(["-l", "nhl", "--out", str(tmp_path), "--publish"]) == 0
    assert "nothing written, nothing published" in capsys.readouterr().out
    assert not list(tmp_path.rglob("*.parquet"))
    assert "depthcharts_switch_off league=nhl" in caplog.text


def test_the_workflow_reads_the_switch_from_the_repository_variable():
    """The CI switch is the ``SDV_DEPTHCHARTS_NHL`` repository variable, mapped into the
    depth-chart step only. A literal there (``'1'``) would publish NHL on merge with
    every other test green, so the mapping itself is pinned."""
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "espn_daily_snapshots.yml"
    lines = workflow.read_text(encoding="utf-8").splitlines()
    setters = [line.strip() for line in lines if line.strip().startswith(f"{NHL_SWITCH}:")]
    assert setters == [f"{NHL_SWITCH}: ${{{{ vars.{NHL_SWITCH} }}}}"]

    start = next(i for i, line in enumerate(lines) if line.strip() == "- name: Depth-chart snapshot")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip().startswith("- name:")), len(lines))
    assert any(line.strip() == setters[0] for line in lines[start:end])


def _patch_espn_nhl(monkeypatch, payload):
    """Serve the captured payload through the real sdv-py fetch path (no network)."""
    import sportsdataverse.nhl as nhl

    calls: list[str] = []

    def team_depthcharts(team_id, return_parsed=True, **_):
        assert return_parsed is False
        calls.append(str(team_id))
        return payload

    team_id = int(payload["team"]["id"])
    monkeypatch.setattr(nhl, "espn_nhl_teams", lambda *a, **k: pl.DataFrame({"team_id": [team_id]}))
    monkeypatch.setattr(nhl, "espn_nhl_team_depthcharts", team_depthcharts)
    return calls


def test_real_nhl_capture_builds_through_the_stage(tmp_path, monkeypatch, capsys):
    """A live NHL capture (2026-12-15) run through ``main`` with the switch on.

    Only the HTTP call is replaced: ``fetch_league`` -> ``espn_depthcharts_snapshot``
    -> ``parse_depthchart_snapshot`` -> ``cast_ids`` -> append -> write all run for
    real. The counts are the capture's own: 3 groups (Default 26 rows over 6 slots,
    Power Play 10 rows, Penalty Kill 8), 44 rows, every athlete id present.
    """
    payload = json.loads(NHL_CAPTURE.read_text(encoding="utf-8"))
    calls = _patch_espn_nhl(monkeypatch, payload)
    monkeypatch.setattr(snap, "read_prior", lambda *a, **k: None)
    monkeypatch.setattr(snap, "_publish", lambda *a, **k: pytest.fail("published without --publish"))
    monkeypatch.setenv(NHL_SWITCH, "1")

    assert snap.main(["-l", "nhl", "--out", str(tmp_path)]) == 0
    assert calls == ["1"]
    assert "espn_nhl_depthcharts/depthcharts_2027.parquet: 44 rows" in capsys.readouterr().out

    df = pl.read_parquet(tmp_path / "espn_nhl_depthcharts" / "depthcharts_2027.parquet")
    assert dict(df.schema) == snap.SCHEMA
    assert df["league"].unique().to_list() == ["nhl"]
    assert df["team_id"].unique().to_list() == [1]
    assert df["team_abbreviation"].unique().to_list() == ["BOS"]
    assert (df["season"].unique().to_list(), df["season_type"].unique().to_list()) == ([2027], [2])
    groups = df.group_by("group_id", "group_name").len().sort("group_id")
    assert groups.rows() == [(1, "Default", 26), (91, "Power Play", 10), (92, "Penalty Kill", 8)]
    default_slots = sorted(df.filter(pl.col("group_id") == 1)["position_slot"].unique().to_list())
    assert default_slots == ["c", "g", "ld", "lw", "rd", "rw"]
    assert snap.athlete_id_coverage(df) == 1.0
    assert df.select(snap.SORT_KEYS).is_duplicated().sum() == 0
    goalies = df.filter((pl.col("group_id") == 1) & (pl.col("position_slot") == "g")).sort("depth_rank")
    assert goalies["depth_rank"].to_list() == [1, 2]
    assert goalies["position_abbreviation"].unique().to_list() == ["G"]


def test_publish_is_opt_in(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(snap, "fetch_league", lambda *_: _frame())
    monkeypatch.setattr(snap, "read_prior", lambda *a, **k: None)
    monkeypatch.setattr(
        snap,
        "_publish",
        lambda *a, **k: pytest.fail("published without --publish"),
    )

    assert snap.main(["-l", "nfl", "--out", str(tmp_path)]) == 0
    assert "espn_nfl_depthcharts/depthcharts_2026.parquet: 6 rows" in capsys.readouterr().out


def test_build_output_is_publishable_end_to_end(tmp_path, monkeypatch):
    """``build`` writes the files and ``_publish`` uploads THOSE files.

    The injuries stage shipped a publish that matched no path and still returned
    0, because both of its tests hand-wrote a key shape ``build()`` never emits.
    Feed build()'s own return value in, or the handoff is untested.
    """
    import sportsdataverse.release as rel

    written = snap.build(
        ["nfl"],
        tmp_path,
        as_of=STAMP,
        fetch=lambda *_: _frame(),
        prior_reader=lambda *a, **k: None,
    )

    calls = []
    monkeypatch.setattr(
        rel,
        "sportsdataverse_upload",
        lambda files, tag, repo=None, **kw: calls.append((tag, sorted(f.name for f in files))) or True,
    )
    assert snap._publish(tmp_path, written, "r/r", dry_run=False) == 0
    assert calls == [("espn_nfl_depthcharts", ["depthcharts_2026.parquet"])]
