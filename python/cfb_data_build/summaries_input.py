"""Build the ``plays_input`` frame for :mod:`cfb_data_build.team_summaries`
from the PYTHON side (released ``espn_cfb_pbp`` + ``espn_cfb_schedule``),
replacing the R ``cfbfastR::load_cfb_pbp`` capture path.

Why: R's ``load_cfb_pbp`` floors at 2014, capping the released
``espn_cfb_team_summaries`` family there. The Python release covers 2004+,
so this prep unlocks the 2004-2013 backfill.

The contract this satisfies (``team_summaries.build_team_summaries`` input,
mirroring R build lines 519-553):

* schedule-joined (neutral_site, divisions, conferences, home/away ids)
* FBS-vs-FBS games only, pass|rush scrimmage plays only
* kneel-downs stripped (text regex + end-of-half anonymized-TEAM-run window)
* cfbfastR-schema column names (the released asset ships ESPN's dotted names
  for a handful; aliased here) plus the derived per-role receiver columns the
  R pbp carries natively (target/completion/incompletion/reception player,
  interception-thrown / sack-taken ids).

The bad-game exclusion list mirrors the R build (401635537: corrupt 2024 feed).
"""

from __future__ import annotations

import polars as pl

# Bad games excluded by the R build (espn_cfb_15_team_summaries_creation.R).
_BAD_GAME_IDS = ("401635537",)

# Kneel-down heuristics (gameonpaper team_agg.R / sdv-py cfb_ratings parity).
_KNEEL_TEXT = r"(?i)kneel|takes a knee"
_KNEEL_TEAM_RUN = r"(?i)^team run for a loss of (?:1 yard|2 yards)"

# released espn_cfb_pbp name -> cfbfastR-schema name the builder expects.
_ALIASES: dict[str, str] = {
    "statYardage": "yards_gained",
    "EPA_success": "epa_success",
    "drive.id": "drive_id",
    "start.yardsToEndzone": "yards_to_goal",
    "start.pos_team.id": "pos_team_id",
    "homeTeamId": "home_id",
    "awayTeamId": "away_id",
    "type.text": "play_type",
    "sack": "sack_vec",
    "drive.yards": "drive_yards",
    "rusher_player_id": "rush_player_id",
}


def game_giveaways(df: pl.DataFrame) -> pl.DataFrame:
    """Giveaways per ``(game_id, pos_team_id)`` over EVERY play, special teams included.

    Per side, as sdv-py flags them: the offense loses ``is_pos_team_turnover``
    (an interception, a fumble it lost -- on a kickoff the receiving team is
    the offense) and the defense ``is_def_pos_team_turnover`` (a fumble on the
    return, including a muffed punt, where the return team is the defense).
    A scrimmage-only count misses the special-teams ones and drifts from the
    official margin. The defense is the other of home / away, as
    ``team_summaries.add_derived_metrics`` derives it.
    """
    pos = pl.col("pos_team_id")
    def_ = (
        pl.when(pos == pl.col("home_id"))
        .then(pl.col("away_id"))
        .when(pos == pl.col("away_id"))
        .then(pl.col("home_id"))
    )
    flag = lambda c: pl.col(c).fill_null(False).cast(pl.Int64)  # noqa: E731
    return (
        pl.concat(
            [
                df.select("game_id", team=pos, n=flag("is_pos_team_turnover")),
                df.select("game_id", team=def_, n=flag("is_def_pos_team_turnover")),
            ]
        )
        .drop_nulls("team")
        .group_by("game_id", "team")
        .agg(pos_team_game_giveaways=pl.col("n").sum())
        .rename({"team": "pos_team_id"})
    )


#: per-(game, team) counts :func:`game_luck_counts` attaches, read by
#: ``team_summaries._luck``
LUCK_INPUTS = ("game_fumbles", "game_fumbles_lost", "game_fg_att", "game_fg_made")
#: a play a penalty wiped out (a field-goal "attempt from N yards nullified by penalty",
#: a fumble on a "NO PLAY") is no try and no fumble: ESPN's box score counts neither.
#: Matched outside ESPN's "(Original Play: ...)" note, which describes the replaced play.
_NULLIFIED = r"(?i)attempt from \d+ yards? nullified by penalty|\bno play\b"
_ORIGINAL_PLAY = r"(?i)\(Original Play:.*$"


def game_luck_counts(df: pl.DataFrame) -> pl.DataFrame | None:
    """Fumbles and field-goal tries per ``(game_id, pos_team_id)`` over EVERY play.

    The inputs of the rbsdm.com luck columns (``team_summaries._luck``, a port of
    nfl-data's ``rbsdm._luck``). Each count belongs to the team that did it:

    * ``game_fumbles`` / ``game_fumbles_lost``: the team's fumbles and muffs
      (``fumble_vec``, or any play sdv-py names a ``fumbling_team`` on), and how
      many of them it lost (sdv-py's ``fumble_lost``), less plays a penalty wiped
      out. The fumbler is
      ``fumbling_team``, not the offense: a muffed punt is the RECEIVING team's, as
      nfl-data files it under ``fumbled_1_team`` (before nfl-data #112 it grouped by
      ``posteam``, the kicking team).
    * ``game_fg_att`` / ``game_fg_made``: the kicking team's (``fg_team``) field-goal
      tries, less the ones a penalty nullified.

    Measured against ESPN's own box score, per team-game (``tools/luck_match_rate.py``,
    release files of 2026-12-11): on 2025 the lost count equals the team box
    ``fumblesLost`` on 94.5% of team-games and the attempts the player box ``kicking``
    line on 97.5% (made: 99.6%); FBS-vs-FBS 94.9%, 99.4% and 99.8% (season totals: 820
    lost counted, 834 in the box). The lost rate is season-dependent: FBS 97-99% in
    2014-2020 and 94-96% in 2012 and 2024-2026, but 78-93% in 2004-2011 and 2013 and 84-91% in
    2021-2023, always an undercount (the pbp has no fumble text on plays the box
    counts). Attempts match on 94.9-99.8% of FBS team-games in every season measured.

    ``None`` when the frame predates these sdv-py columns, so the luck columns come
    out null rather than zero.
    """
    if any(
        c not in df.columns
        for c in ("fumble_vec", "fumble_lost", "fg_attempt", "fg_made")
    ):
        return None

    def on(c: str) -> pl.Expr:
        return pl.col(c).cast(pl.Float64).fill_null(0) == 1

    def team(c: str) -> pl.Expr:
        if c not in df.columns:
            return pl.col("pos_team_id")
        # sdv-py ships these Int64; a float id would stringify as "123.0" and miss the join
        dtype = df.schema[c]
        if not (dtype.is_integer() or dtype == pl.Utf8) or (
            dtype == pl.Utf8 and df[c].str.ends_with(".0").any()
        ):
            raise TypeError(f"{c} must be an integer or string id, got {dtype}")
        return pl.coalesce(pl.col(c).cast(pl.Utf8), pl.col("pos_team_id"))

    muff = (
        pl.col("fumbling_team").is_not_null()
        if "fumbling_team" in df.columns
        else pl.lit(False)
    )
    nullified = (
        pl.col("text")
        .cast(pl.Utf8)
        .str.replace(_ORIGINAL_PLAY, "")
        .str.contains(_NULLIFIED)
        .fill_null(False)
        if "text" in df.columns
        else pl.lit(False)
    )
    keys = ["game_id", "pos_team_id"]
    fum = (
        df.filter((on("fumble_vec") | muff) & ~nullified)
        .group_by(pl.col("game_id"), team("fumbling_team").alias("pos_team_id"))
        .agg(
            game_fumbles=pl.len().cast(pl.Int64),
            game_fumbles_lost=on("fumble_lost").sum().cast(pl.Int64),
        )
    )
    fg = (
        df.filter(on("fg_attempt") & ~nullified)
        .group_by(pl.col("game_id"), team("fg_team").alias("pos_team_id"))
        .agg(
            game_fg_att=pl.len().cast(pl.Int64),
            game_fg_made=on("fg_made").sum().cast(pl.Int64),
        )
    )
    return fum.join(fg, on=keys, how="full", coalesce=True).drop_nulls("pos_team_id")


def _join_schedule_sides(df: pl.DataFrame, sched: pl.DataFrame) -> pl.DataFrame:
    """``{home,away}_team_{division,conference}`` from the schedule, matched by TEAM id.

    The pbp and the schedule can disagree on which team is home at a neutral
    site (ESPN lists the game one way, the schedule the other). Copying the
    schedule's home columns onto the pbp's home team then hands each team the
    OTHER team's conference: 5 published rows in 2022-23 (Florida State "SEC",
    LSU "ACC", North Carolina "SEC", South Carolina "ACC", Navy "FBS
    Independents"). Joining each side on ``(game_id, team id)`` cannot swap.
    """
    attrs = [
        a
        for a in ("division", "conference")
        if f"home_{a}" in sched.columns and f"home_team_{a}" not in df.columns
    ]
    if not attrs:
        return df
    sides = pl.concat(
        [
            sched.select(
                "game_id",
                # an integer id, never "52.0": through Int64 whatever dtype the schedule ships
                pl.col(f"{s}_id").cast(pl.Int64).cast(pl.Utf8).alias("team_id"),
                *[pl.col(f"{s}_{a}").alias(a) for a in attrs],
            )
            for s in ("home", "away")
        ]
    ).unique(subset=["game_id", "team_id"], keep="first")
    # a pbp team the schedule's pair lacks would come back with no division, and the
    # FBS filter would drop its game unseen (0 such games 2004-2026, 2026-12-15)
    for s in ("home", "away"):
        stray = (
            df.select("game_id", f"{s}_id")
            .unique()
            .drop_nulls()
            .join(sides.select("game_id").unique(), on="game_id", how="semi")
            .join(
                sides.select("game_id", pl.col("team_id").alias(f"{s}_id")),
                on=["game_id", f"{s}_id"],
                how="anti",
            )
        )
        if stray.height:
            raise ValueError(
                f"{stray.height} game(s) whose pbp {s} team is not in the schedule's pair, "
                f"e.g. {stray.row(0)}: stale schedule?"
            )
    for s in ("home", "away"):
        if not df.schema[f"{s}_id"] == sides.schema["team_id"] == pl.Utf8:
            raise TypeError(
                f"{s}_id is {df.schema[f'{s}_id']}, the schedule's team_id Utf8"
            )
        df = df.join(
            sides.rename({"team_id": f"{s}_id"} | {a: f"{s}_team_{a}" for a in attrs}),
            on=["game_id", f"{s}_id"],
            how="left",
            validate="m:1",
        )
    return df


def drive_scoring(df: pl.DataFrame) -> pl.DataFrame:
    """Per ``(drive_id, pos_team_id)``: did that offense score a TD / make a FG on the drive.

    Read over EVERY play (field goals and return touchdowns are not scrimmage
    plays), so it runs before the scrimmage filter. ``drive_def_td`` marks a drive
    in which the DEFENSE scored a touchdown (a pick-six, a fumble or punt return).
    ``team_summaries._drives`` scores a drive from these where ESPN's label
    misleads: a "TD" that was the other team's, a clock label over a field goal.
    """
    absent = [
        c
        for c in ("td_play", "offense_score_play", "defense_score_play", "fg_made")
        if c not in df.columns
    ]
    if absent:
        # every drive then keeps its label points, as before the play-level scoring
        print(
            f"  !! drive_scoring: no {absent} in the pbp; drives score from their label",
            flush=True,
        )
    flag = lambda c: (  # noqa: E731
        pl.col(c).fill_null(False).cast(pl.Boolean)
        if c in df.columns
        else pl.lit(False)
    )
    td = flag("td_play")
    # the release flags an offense that recovers its OWN fumble in the end zone as a
    # defensive score (Georgia-Tennessee 2018, drive 4010122952): the play type decides
    ptype = next((c for c in ("play_type", "type.text") if c in df.columns), None)
    own = (
        pl.col(ptype).cast(pl.Utf8).str.contains("(Own)", literal=True).fill_null(False)
        if ptype
        else pl.lit(False)
    )
    d = df.filter(pl.col("drive_id").is_not_null())
    return (
        d.group_by("drive_id", "pos_team_id")
        .agg(
            drive_off_td=(td & (flag("offense_score_play") | own)).any(),
            drive_fg_made=flag("fg_made").any(),
        )
        .join(
            d.group_by("drive_id").agg(
                drive_def_td=(td & flag("defense_score_play") & ~own).any()
            ),
            on="drive_id",
            how="left",
        )
    )


def prepare_plays_input(
    pbp: pl.DataFrame, schedule: pl.DataFrame, season: int
) -> pl.DataFrame:
    """Released pbp + schedule -> the ``build_team_summaries`` input frame."""
    df = pbp.with_columns(pl.col("game_id").cast(pl.Utf8))
    sched = schedule.with_columns(pl.col("game_id").cast(pl.Utf8))

    # --- aliases (only when the canonical name is absent) ---
    ren = {
        src: dst
        for src, dst in _ALIASES.items()
        if dst not in df.columns and src in df.columns
    }
    df = df.rename(ren)

    # --- old-era releases (2004+) ship down/distance ~96% null with the
    # start.* variants fully populated — coalesce so success/third-down
    # families survive ---
    if "start.down" in df.columns:
        df = df.with_columns(
            pl.coalesce(pl.col("down"), pl.col("start.down")).alias("down"),
            pl.coalesce(pl.col("distance"), pl.col("start.distance")).alias("distance"),
        )

    # --- pre-participants-era releases (2004-13) ship player NAMES but no
    # per-play athlete ids (and no pass_breakup_player_name). Null-fill so the
    # team tables build; the player tables filter to non-null ids and come out
    # empty for those seasons (write_dataset skips empty frames, matching R). ---
    _ATHLETE_FALLBACKS = (
        "receiver_player_id",
        "passer_player_id",
        "rush_player_id",
        "pass_breakup_player_name",
    )
    df = df.with_columns(
        [
            pl.lit(None, dtype=pl.Utf8).alias(c)
            for c in _ATHLETE_FALLBACKS
            if c not in df.columns
        ]
    )

    # --- cfbfastR pos_team/home/away are SCHOOL NAMES; the release pbp ships
    # pos_team as an id. homeTeamName matches R's namespace 100% (2024 check). ---
    df = df.with_columns(
        pl.col("pos_team_id").cast(pl.Utf8),
        pl.col("home_id").cast(pl.Utf8),
        pl.col("away_id").cast(pl.Utf8),
        pl.lit(season, dtype=pl.Int64).alias("season"),
    )

    # --- schedule join: neutral flag by game; divisions / conferences by TEAM ---
    if "neutral_site" in sched.columns and "neutral_site" not in df.columns:
        df = df.join(
            sched.select("game_id", "neutral_site").unique(subset=["game_id"]),
            on="game_id",
            how="left",
        )
    df = _join_schedule_sides(df, sched)
    if "home" not in df.columns:
        df = df.with_columns(
            pl.col("homeTeamName").cast(pl.Utf8).alias("home"),
            pl.col("awayTeamName").cast(pl.Utf8).alias("away"),
        )
    df = df.with_columns(
        pos_team=pl.when(pl.col("pos_team_id") == pl.col("home_id"))
        .then(pl.col("home"))
        .otherwise(pl.col("away"))
    )
    # R pbp carries BOTH home_id and home_team_id; the release ships one.
    if "home_team_id" not in df.columns:
        df = df.with_columns(
            pl.col("home_id").alias("home_team_id"),
            pl.col("away_id").alias("away_team_id"),
        )

    # --- 0/1 flag dtypes: the release ships Booleans; the R-schema builder does
    # arithmetic on doubles (bool * numeric is unsupported in polars) ---
    _FLAGS = (
        "pass",
        "rush",
        "pass_attempt",
        "completion",
        "target",
        "int",
        "sack_vec",
        "fumble_vec",
        "pass_td",
        "rush_td",
        "epa_success",
    )
    df = df.with_columns(
        [
            pl.col(c).cast(pl.Float64)
            for c in _FLAGS
            if c in df.columns and df.schema[c] != pl.Float64
        ]
    )

    # --- turnovers are counted over every play of the game, so this comes
    # before the scrimmage filter drops the special-teams ones. Each play then
    # carries its offense's giveaways for that game. ---
    df = df.join(
        game_giveaways(df),
        on=["game_id", "pos_team_id"],
        how="left",
        validate="m:1",
    )
    luck = game_luck_counts(df)
    if luck is not None:
        assert luck.schema["pos_team_id"] == df.schema["pos_team_id"], (
            "luck join key dtype"
        )
        df = df.join(luck, on=["game_id", "pos_team_id"], how="left", validate="m:1")
        # a team-game with no fumble or try has none: 0, not unknown
        df = df.with_columns(pl.col(c).fill_null(0) for c in LUCK_INPUTS)
    # --- each play carries its offense's scoring on its drive (C14/C15), read
    # before the scrimmage filter drops the field goals and return TDs ---
    if "drive_id" in df.columns:
        df = df.join(
            drive_scoring(df),
            on=["drive_id", "pos_team_id"],
            how="left",
            validate="m:1",
        )

    # --- scrimmage + FBS/FBS + bad games ---
    df = df.filter(
        ((pl.col("pass") == 1) | (pl.col("rush") == 1))
        & ~pl.col("game_id").is_in(list(_BAD_GAME_IDS))
        & (pl.col("home_team_division") == "fbs")
        & (pl.col("away_team_division") == "fbs")
    )

    # --- kneel-downs (regex on text + end-of-half TEAM-run window) ---
    text = pl.col("text").cast(pl.Utf8)
    clock = pl.col("start.adj_TimeSecsRem").cast(pl.Float64)
    half_end = ((clock <= 1860) & (clock >= 1800)) | ((clock <= 60) & (clock >= 0))
    kneel = text.str.contains(_KNEEL_TEXT).fill_null(False) | (
        half_end & text.str.contains(_KNEEL_TEAM_RUN)
    ).fill_null(False)
    df = df.filter((pl.col("pass") == 1) | (kneel == False))  # noqa: E712

    # --- rule-based success (cfbfastR `success`; absent from the release) ---
    if "success" not in df.columns:
        gain = pl.col("yards_gained").cast(pl.Float64)
        dist = pl.col("distance").cast(pl.Float64)
        df = df.with_columns(
            pl.when(pl.col("down") == 1)
            .then(gain >= 0.5 * dist)
            .when(pl.col("down") == 2)
            .then(gain >= 0.7 * dist)
            .when(pl.col("down").is_in([3, 4]))
            .then(gain >= dist)
            .otherwise(False)
            .cast(pl.Float64)
            .alias("success")
        )

    # --- per-side, per-type play EPA (R pbp natives home_EPA_pass etc.) ---
    is_home_off = pl.col("pos_team") == pl.col("home")
    epa = pl.col("EPA").cast(pl.Float64)
    df = df.with_columns(
        pl.when(is_home_off & (pl.col("pass") == 1)).then(epa).alias("home_EPA_pass"),
        pl.when(is_home_off & (pl.col("rush") == 1)).then(epa).alias("home_EPA_rush"),
        pl.when(~is_home_off & (pl.col("pass") == 1)).then(epa).alias("away_EPA_pass"),
        pl.when(~is_home_off & (pl.col("rush") == 1)).then(epa).alias("away_EPA_rush"),
    )

    # --- per-role receiver columns (R pbp natives; derived from flags here) ---
    recv, recv_id = pl.col("receiver_player_name"), pl.col("receiver_player_id")
    is_target = pl.col("target") == 1
    is_comp = pl.col("completion") == 1
    # CFBD stat-type semantics (cfbd_play.R pivot): completion/incompletion are
    # charged to the QB; reception/target to the receiver. INTs and sacks are
    # charged separately (interception_thrown / sack_taken), so incompletion
    # excludes them — the builder revives those via its name-map aggregation.
    psr, psr_id = pl.col("passer_player_name"), pl.col("passer_player_id")
    # fill_null: a null flag must read as 0 here, else the whole conjunction
    # goes null and the play silently drops from incompletion attribution.
    is_incomp = (
        (pl.col("pass_attempt") == 1)
        & (pl.col("completion").fill_null(0.0) == 0)
        & (pl.col("int").fill_null(0.0) == 0)
        & (pl.col("sack_vec").fill_null(0.0) == 0)
    )
    df = df.with_columns(
        pl.when(is_target).then(recv).alias("target_player"),
        pl.when(is_target).then(recv_id).alias("target_player_id"),
        pl.when(is_comp).then(psr).alias("completion_player"),
        pl.when(is_comp).then(psr_id).alias("completion_player_id"),
        pl.when(is_incomp).then(psr).alias("incompletion_player"),
        pl.when(is_incomp).then(psr_id).alias("incompletion_player_id"),
        pl.when(is_comp).then(recv).alias("reception_player"),
        pl.when(is_comp).then(recv_id).alias("reception_player_id"),
        pl.when(pl.col("int") == 1)
        .then(pl.col("passer_player_id"))
        .alias("interception_thrown_player_id"),
        pl.when(pl.col("sack_vec") == 1)
        .then(pl.col("passer_player_id"))
        .alias("sack_taken_player_id"),
    )

    # --- drive start position: possession-oriented yards-to-goal from the
    # drive header. (The R oracle's column is CFBD's native possession-oriented
    # drive field; validated empirically vs the released 2024 table — mean 71.6
    # vs R 71.8.) ---
    if "drive_start_yards_to_goal" not in df.columns:
        df = df.with_columns(drive_start_yards_to_goal=drive_start_yards_to_goal())

    return df.sort(["game_id", "game_play_number"])


def drive_start_yards_to_goal() -> pl.Expr:
    """The drive's starting yards-to-goal for the snapping team, from the drive header.

    ``drive.start.yardLine`` is the absolute coordinate from the HOME goal line,
    so the home offense flips it -- but not in every game: in 135 of 2019's games
    (and 142 of 2025's) the header is measured from the other end, and some
    headers carry a 0 placeholder (398 drives in 2025, a team's whole game for
    Miami (OH) 2025 weeks 1-3). Either way the available-yards share broke
    (Infinity, or Clemson 2019 at 1.60). So the orientation is the one that
    agrees with the drive's first snap (``yards_to_goal``, possession-oriented
    per play), and a header at a goal line (0 / 100 / null) falls back to that
    first snap.
    """
    yard = pl.col("drive.start.yardLine").cast(pl.Float64)
    header = (
        pl.when(pl.col("pos_team_id") == pl.col("home_id"))
        .then(100 - yard)
        .otherwise(yard)
    )
    first_snap = (
        pl.col("yards_to_goal")
        .cast(pl.Float64)
        .sort_by("game_play_number")
        .first()
        .over("drive_id", "pos_team_id")
    )
    agrees = (header - first_snap).abs() <= (100 - header - first_snap).abs()
    return (
        pl.when(yard.is_null() | (yard <= 0) | (yard >= 100))
        .then(first_snap)
        .when(first_snap.is_null() | agrees)
        .then(header)
        .otherwise(100 - header)
    )
