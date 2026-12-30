"""Release publishing -- generalizes the cfb_model_publish gh-release pattern.

R's ``publish_dataset`` (``R/_data_utils.R:170-181``) uploads each format to the
``sportsdataverse-data`` release under the dataset's tag, creating the release
if absent. ``cfb_model_publish.artifacts.upload_artifacts`` is model-discovery
specific, so we reuse its low-level gh helpers (``_gh_release_exists`` for the
create-if-missing guard; ``gh`` itself runs through :func:`gh_retry`, which keeps
``_gh_runner``'s retry knobs but never repeats a 4xx) with an explicit dataset file list. ``runner`` / ``exists_check`` are injectable for
hermetic tests (same convention as ``upload_artifacts``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from cfb_model_build.cfb_model_publish.artifacts import (
    GH_RETRY_ATTEMPTS,
    GH_RETRY_BACKOFF_S,
    GH_TIMEOUT_SECONDS,
    _gh_release_exists,
    _gh_runner,
    ensure_release,
)
from sportsdataverse.release import upload_release_sidecars

from cfb_data_build.config import PKG_FUNCTION, DatasetSpec
from cfb_data_build.io import assert_int64_ids, dataset_stem

# Mirror R PUBLISH_REPOS (``R/_data_utils.R:5``).
PUBLISH_REPOS: list[str] = ["sportsdataverse/sportsdataverse-data"]

# The Paper Index fit spans, so the release note names the years sdv-py does.
# Guarded on purpose: this module publishes EVERY dataset, and a build already
# running when the sdv-py pin moves keeps its old venv until the next
# `uv sync` (cron_daily_cfb.sh syncs at its start, not at its end-of-run
# rebase). Without the guard a later step of that run, such as the coach_careers
# publish, would die importing a module only one tag's description needs.
# cfb_paper_index_games itself cannot be built on such a venv, so the fallback
# text is never published.
try:
    from sportsdataverse.analytics.paper_index import HOLDOUT_SEASONS, TRAIN_SEASONS
except ImportError:  # sdv-py older than the paper_index port
    _PI_TRAIN_TEXT = _PI_HOLDOUT_TEXT = "the seasons `sportsdataverse.analytics.paper_index` names"
else:
    _PI_TRAIN_TEXT = "{}-{}".format(*TRAIN_SEASONS["cfb"])
    _PI_HOLDOUT_TEXT = "{}-{}".format(*HOLDOUT_SEASONS["cfb"])


def _dataset_files(
    spec: DatasetSpec, season: int | None, base: str | Path
) -> list[Path]:
    """The on-disk release files for one dataset+season (parquet + rds + csv).

    All three released formats ship to the tag — the release is the distribution
    channel (rds/csv are not committed to this repo). The csv is listed in both
    plain and gzipped form and filtered on existence, so a builder that gzips its
    csv (``cfb_rosters``) ships ``.csv.gz`` — matching what the sibling ESPN tags
    already publish — while every other dataset keeps shipping plain ``.csv``.
    ``gzip_csv`` removes the plain file, so a ``.csv.gz`` beside a plain ``.csv`` is
    left over from an older build and is not shipped (the December 28, 2026 rebuild
    put 36 deleted ones back on the releases that way).
    """
    root = Path(base) / spec.dataset
    name = dataset_stem(spec.stem, season)
    candidates = [
        root / "parquet" / f"{name}.parquet",
        root / "rds" / f"{name}.rds",
        root / "csv" / f"{name}.csv",
        root / "csv" / f"{name}.csv.gz",
        # the QA season summary (error-free share + drift findings) is part of
        # the espn_cfb_qa asset, not a build artefact
        root / "parquet" / f"{name}_summary.json",
    ]
    files = [f for f in candidates if f.exists()]
    plain = root / "csv" / f"{name}.csv"
    return [f for f in files if not (f.name == f"{name}.csv.gz" and plain in files)]


#: Per-tag release notes. The weekly datasets carry a LEAKAGE WARNING because
#: `through_week == W` is INCLUSIVE of week W -- verified empirically at 97.0%
#: against 58.7% for the exclusive reading. A consumer who filters
#: `through_week == W` to project week W is handed that week's results,
#: including the game being projected. The obvious usage is the wrong one, so
#: the note has to say so.
_WEEKLY_ASOF_WARNING = """
**As-of semantics -- read before using this for projections.**

`through_week == W` is **inclusive of week W**: the snapshot contains games
PLAYED in week W. To project week W, use the `through_week == W - 1` row.
Filtering `through_week == W` and predicting week W leaks that week's results.

Verified empirically (2024, delta between consecutive snapshots vs games
actually played): 97.0% consistent with the inclusive reading, 58.7% with the
exclusive one.
"""

RELEASE_NOTES: dict[str, str] = {
    "cfb_team_summaries_weekly": (
        "College Football team summaries as of the END OF EACH REGULAR-SEASON "
        "WEEK. LONG FORMAT: one asset per season carrying a `through_week` "
        "column with every week's cumulative snapshot stacked. The current "
        "season carries only the weeks played so far.\n" + _WEEKLY_ASOF_WARNING
    ),
    "cfb_ratings_weekly": (
        "College Football opponent-adjusted team ratings as of the END OF EACH "
        "REGULAR-SEASON WEEK. LONG FORMAT: one asset per season carrying a "
        "`through_week` column with every week's cumulative snapshot stacked. "
        "The ridge is refit on everything up to week W, so this is NOT "
        "derivable by summing per-game rows. The current season carries only "
        "the weeks played so far.\n" + _WEEKLY_ASOF_WARNING
    ),
    "cfb_matchup_features": (
        "College Football per-team, per-GAME matchup features (EPA / success / "
        "weighted EPA / scoring-opportunity rate over expected / rush rate over "
        "expected / pace), computed from the team's plays dated STRICTLY BEFORE "
        "the game. Keyed (season, game_id, team_id, team); a team's first game "
        "of the season is null. As-of by construction: the row for game G never "
        "contains G, so no `through_week` arithmetic is needed. The EPA columns "
        "(`epa`, `pass_epa`, `rush_epa`) are this project's own EPA per rush and "
        "pass, scored with one model for every season; until December 2026 they "
        "were CFBD's `ppa`, so a model fitted on the older files needs a refit."
    ),
    "cfb_matchup_line": (
        "College Football per-game matchup line (FBS vs FBS, bowls dropped, CFP "
        "kept): home / away as-of features, the prior season's full-season "
        "`prev_*` block, pace, CFBD pregame ELO with opponent-ELO rolls, "
        "consensus betting lines and game meta -- 268 columns. Regular-season "
        "week-1 (and any later opener's) features are the prior season's "
        "full-season values. Weather (CFBD /games/weather), team / venue meta "
        "(/teams), talent (/talent) and the head coach with tenure (/coaches) "
        "are filled from CFBD; roster talent, returning production, coach "
        "continuity and the QB block come from the versioned reference tables "
        "under data/ (the QB identity is the realized usage leader, post-hoc "
        "for the season it describes). The EPA columns are this project's own EPA "
        "per rush and pass, one model for every season; until December 2026 they "
        "were CFBD's `ppa`, so a model fitted on the older files needs a refit."
    ),
    "cfb_rolling_windows": (
        "College Football rolling event-count windows: per player (dropbacks, "
        "targets, carries) and team (plays), EPA/play and success rate over the "
        "last N events vs the previous N, the season start and the career "
        "baseline (2004+ history), with delta ranks and sample sizes. One asset "
        "per season, as of the season's last game."
    ),
    "cfb_metric_curves": (
        "College Football rate curves along a continuous axis, per SEASON, for "
        "the league, every team and every credited player (`entity_type`): "
        "`fg_pct_by_distance` (FG% by kick distance, 5-yard buckets 15-65 then "
        "65-80), `fourth_conv_by_ytg` (4th-down conversion by yards to go), "
        "`success_by_down_distance` (EPA success by down x distance; `down` is "
        "the second axis, 4 x 5 league rows), `cmp_pct_by_air_yards` and "
        "`epa_by_air_yards` (completion% / EPA success by air-yards bucket). "
        "Each populated bucket (`x_lo` inclusive, `x_hi` exclusive) carries "
        "attempts, successes, rate = successes / attempts and the mean EPA per "
        "attempt; an empty bucket has no row. Regular season + postseason; ids "
        "are ESPN (`id_source`). SPANS: FG, 4th-down and down x distance curves "
        "2004+ (`yds_fg` is present on 98.6-100% of FG attempts in every season "
        "2004-2013 -- 2004 100.0, 2005 98.6, 2006 100.0, 2007 99.8, 2008 99.7, "
        "2009 100.0, 2010 100.0, 2011 99.8, 2012 99.8, 2013 99.8 -- and 99.1%+ "
        "since 2014). AIR-YARDS curves 2025+ ONLY: `air_yards` is on 41% of "
        "2025 pass attempts and 96% of 2026's; every earlier season carries at "
        "most 32 stray air-yards plays, so the producer drops the two air-yards "
        "metrics before 2025 rather than publish a one-attempt curve."
    ),
    "cfb_defense_vs_position": (
        "College Football defense vs position: ONE ROW PER DEFENSE PER POSITION "
        "GROUP per season (`season`, `team_id`, `position_group` in QB / RB / WR "
        "/ TE) with the EPA per play, success rate and explosive rate that "
        "defense allowed to the group, plus QB dropbacks and sack rate, RB "
        "carries and yards per carry, WR / TE targets and yards per target "
        "(`sportsdataverse.analytics.defense_vs_position`). Every dropback is the QB's; a "
        "carry goes to the rusher's roster group and a target to the "
        "receiver's, so a completion counts for QB and for its receiver's "
        "group. Regular season + postseason, every game in the pbp (FBS and "
        "FCS defenses; `division` says which). `qualified` = 3 or more games. "
        "PERCENTILES: each `<metric>_pct` is among FBS qualifiers within the "
        "season's position group, 0-100, and HIGHER IS ALWAYS THE BETTER "
        "DEFENSE -- allowing less ranks higher, except `sack_rate_allowed` "
        "(sacks per dropback the defense got), where more ranks higher. "
        "Non-qualifiers and non-FBS defenses carry null percentiles. WR / TE "
        "CAVEAT: in 2024 ESPN names a receiver on only about 69% of throws "
        "(few incompletions, no interceptions), so the WR and TE rates are on "
        "targets naming a receiver, mostly completions, and read high; "
        "`unattributed_target_share` on the WR and TE rows is the share of "
        "throws against that defense with no receiver named (FBS median 0.12 "
        "in 2014, 0.33 in 2024). Nothing is imputed. SPAN: 2014+ only -- "
        "earlier rosters carry no positions."
    ),
    "cfb_paper_index_games": (
        "College Football Paper Index per game: ONE ROW PER TEAM PER SCORED "
        "GAME (`game_id`, `team_id`, both Int64) with `paper_share`, the "
        "team's deserved-win probability from eight performance margins "
        "(success rate, explosive rate, explosiveness, scoring-opportunity "
        "conversion, points per opportunity, starting field position, havoc, "
        "turnovers), `opp_share` (the two sum to 1), `won`, and the eight "
        "`<margin>_margin` columns, team minus opponent "
        "(`sportsdataverse.analytics.paper_index.paper_index_games`, Game on Paper's "
        "Paper Index). A game is scored when it is completed, has a winner "
        "and both sides ran at least 20 scrimmage snaps; regular season and "
        "postseason, FBS and FCS. The winner is the final score's, not the "
        "last play row's. Summed over a season the shares are the "
        "`deserved_wins` on espn_cfb_team_summaries / "
        "cfb_team_summaries_weekly, the wins over the same games are `paper_index_wins`, "
        "and wins minus that sum is `luck_wins`. "
        "`luck_z` there divides that gap by its binomial standard deviation; "
        "it reads like a z-score over a full season and is NOT on a normal "
        "scale below about 8 games (an early weekly snapshot can show +6). "
        "IN-SAMPLE LABEL: `paper_index_span` is `train` for "
        f"{_PI_TRAIN_TEXT} (the "
        "season's shares were part of the weight fit, so they are in-sample), "
        f"`holdout` for {_PI_HOLDOUT_TEXT} (scored out of sample "
        "at fit time, though not fully clean: the EP model behind the EPA, "
        "success and explosiveness inputs was trained on seasons that include "
        "them) and "
        "`out_of_span` for every other season (never seen by the fit, never "
        "evaluated). NOT A FEATURE: the shares are fitted on who won, so "
        "they describe results and must not enter a predictive model."
    ),
    "cfb_team_adjustment_ledger": (
        "College Football adjusted-EPA ledger: ONE ROW PER TEAM PER GAME the "
        "opponent-adjusted EPA fit rates (`game_id`, `team_id`, `opponent_id`, "
        "all Int64), laying out the season `net_adj_epa` of "
        "espn_cfb_team_summaries game by game "
        "(`sportsdataverse.cfb.cfb_adjusted_epa_ledger`): the team's raw net "
        "EPA per play on the fit's plays, the opponent's fitted offense and "
        "defense (`off_strength_faced` / `def_strength_faced`), the schedule "
        "term they add (`schedule_adj`), the adjusted values, the game's weight "
        "in each season mean and its `contribution`, split into "
        "`raw_contribution` + `schedule_contribution`. A team's contributions "
        "sum to its published `net_adj_epa` (the build fails a season that "
        "misses by more than 1e-9). `loo_net_adj_epa` refits the season as if "
        "the game had never been played and `game_influence` is how far the "
        "game moved the value; both null when the team would keep fewer than "
        "two valid games. Plays: FBS-vs-FBS passes and rushes that are not "
        "garbage time by the score-margin rule. The fitted home-field term is "
        "not netted out of a team's own EPA, so there is no home term; `site` "
        "records home / away / neutral."
    ),
    "cfb_adjusted_breakdowns": (
        "College Football adjusted team breakdowns: ONE ROW PER TEAM PER SEASON "
        "(`season`, `team_id` Int64, `pos_team`) from "
        "`sportsdataverse.cfb.cfb_adjusted_breakdowns`, run on the same "
        "FBS-vs-FBS pass / rush frame as espn_cfb_team_summaries (garbage time "
        "dropped by the score-margin rule). For each published breakdown "
        "(EPA and success rate on all plays, passes and rushes; early, "
        "standard, passing and late downs; first half, first and second "
        "quarters; explosive "
        "rate; EPA on successful plays) and side (`off` / `def`): `_raw` (the "
        "team's mean), `_adj` (opponent-adjusted, on the same scale; null when "
        "the breakdown is published raw because adjusting did not make it more "
        "reliable), `_shrunk` (the display value, pulled toward the league mean "
        "by n / (n + k) with a frozen k per breakdown and side), `_n` (plays) "
        "and `_rank` (on `_shrunk`; offense highest first, defense lowest "
        "first). Which breakdowns are published, and adjusted or raw, follows a "
        "pre-registered split-half reliability rule fitted on 2014-2023. "
        "Descriptive and in-sample: each value uses the whole season. "
        "SEASONS 2004+. 2004-2013 sit outside the tier fit (2014-2023): the "
        "frozen tiers and k apply to them unchanged. Play-by-play covers 67% "
        "of FBS-vs-FBS games in 2004 (50 teams have fewer than 6), 85% in "
        "2005, 87% in 2006 and 90% in 2007 (97-100% from 2008), so before 2008 "
        "the opponent adjustment rests on partial schedules. On split-half "
        "reliability 2004 (20 of the 26 published breakdown-sides at their "
        "tier's floor; standard-down defense 0.480) and 2007 (18 of 26; mean "
        "0.492) fall below every 2014-2025 season, and success_rush offense's "
        "adjusted value is below 0.50 in 2009 (0.465) and 2010 (0.461). "
        "Pre-2014 play-by-play yardage agrees poorly with the ESPN box score "
        "(2004-2006 near zero); these breakdowns use EPA, down and period, not "
        "yardage."
    ),
    "cfb_special_teams_phase": (
        "College Football special teams by phase: ONE ROW PER TEAM PER SEASON "
        "(`season`, `team_id` Int64, `pos_team`, `games`) from "
        "`sportsdataverse.cfb.cfb_special_teams_phase`, run on the released pbp "
        "of the season's FBS-vs-FBS games (every play type; garbage time dropped "
        "by the score-margin rule). Per phase (`punt`, `kickoff`, `punt_return`, "
        "`kick_return`), from the side of the team rated (the kicking team for "
        "punts and kickoffs, the returning team for returns; higher = better): "
        "`_n` (opportunities), `_epa_raw` (mean EPA per opportunity), "
        "`_epa_shrunk` (the display value, pulled toward the phase's league mean "
        "by n / (n + k) with a frozen k per phase), `_epa_per_game` (the shrunk "
        "deviation from the league mean per game) and `_rank`; "
        "`st_epa_per_game` sums the four phases. Field goals: `fg_att`, "
        "`fg_moe_raw` / `fg_moe_shrunk` (makes over expected per attempt, each "
        "kicker shrunk with a beta-binomial prior) and `fg_rank`; field goals "
        "tried before fourth down count too (left out before 2026-12-25). All four "
        "phases are low-reliability on one season; KICK RETURNS ARE LABELLED "
        "NOISIER: they are the one phase whose shrunk value's split-half "
        "reliability on 2014-2023 (.259) is below the raw value's (.267), the "
        "pre-registered check the other three pass. No opponent adjustment. "
        "Descriptive and "
        "in-sample: each value uses the whole season."
    ),
    "cfb_team_opponent_splits": (
        "College Football by-opponent team-game splits: ONE ROW PER TEAM PER "
        "GAME with season, season_type, week, game_id, team_id, opponent_id, "
        "opponent, is_home, points_for, points_against, plays, epa_per_play, "
        "success_rate, the pass/rush splits, and the game-set flags "
        "is_conference_game (ESPN's, null before 2014; false for title games and "
        "the CFP), neutral_site, opponent_fbs, game_date (US/Eastern) and win. "
        "A projection of espn_cfb_adv_team_gamelog plus "
        "espn_cfb_adv_situational's EPA success rate; every game is kept, FCS "
        "opponents and bowls included. `epa_per_play` has 0.01 resolution (the "
        "upstream gamelog rounds it). `season_type` includes 4 (all-star games) "
        "and 5 (the spring 2020-21 games). `is_home` is the listed home side, "
        "even at neutral sites."
    ),
    "cfb_poll_analytics": (
        "College Football weekly poll history: ONE ROW PER TEAM PER POLL PER "
        "WEEK for the AP (`ap`), AFCA Coaches (`coaches`) and CFP committee "
        "(`cfp`) polls, 2004+, from ESPN's core-v2 rankings. ESPN's week W poll "
        "is the one released ENTERING week W (week 1 = preseason, including 2025 "
        "and 2026, which ESPN files under season type 1); the "
        "postseason's week 1 is the final poll and sequences after the regular "
        "season's last published week. `prev_rank` is the rank in that poll's "
        "previous published week; `move = prev_rank - rank` (up is positive); "
        "`entered` is ranked now and not last week (never in a poll's first "
        "week); an `exited` row (rank null) is emitted for a team ranked last "
        "week and not this week; `weeks_ranked` is cumulative and carried on "
        "exit rows. Only the 25 ranked teams -- 'others receiving votes' are "
        "not captured. Every run rebuilds the season from ESPN: an idempotent "
        "refetch (ESPN keeps poll history), not an append-only capture like "
        "cfb_fpi_weekly."
    ),
    "cfb_poll_week_summary": (
        "College Football per poll-week movement summary over "
        "cfb_poll_analytics: `entries` / `exits` counts, `chaos` = sum of "
        "|prev_rank - rank| and `volatility` = population sd of (prev_rank - "
        "rank), both over the union of teams ranked in either week with an "
        "unranked side counted as 26, and both null in a poll's first week."
    ),
}


def release_notes(tag: str) -> str:
    """Release body for a tag, falling back to the generic one-liner."""
    return RELEASE_NOTES.get(tag, f"{tag} (CFB dataset, Python-built).")


def _stamp(tag: str, run: Callable[[list[str]], object], repo: str) -> None:
    """Re-stamp a tag's timestamp / package_function sidecars after an upload.

    R's sportsdataverse_save() attaches these to every published tag; the Python
    publisher dropped them, which left the tag carrying a timestamp.json frozen
    at the last R run while the data kept moving. Runs LAST so the stamp reflects
    the finished upload, and only when something actually uploaded -- a stamp on
    a no-op run would claim data moved when it did not. Goes through the same
    injected ``run`` as the data assets so tests stay offline.
    """
    upload_release_sidecars(
        tag, runner=run, pkg_function=PKG_FUNCTION.get(tag), repo=repo
    )


def _release_digests(tag: str, repo: str) -> dict[str, str] | None:
    """``{asset name: "sha256:<hex>"}`` for *tag* in ONE REST call; ``None`` = no release.

    The release object embeds its whole asset list, each asset with a
    GitHub-computed ``digest``, so this one call is both the create-if-missing
    probe and the change check. Same failure contract as ``_gh_release_exists``:
    only a 404 means "missing"; anything else is retried, then raised.
    """
    err = ""
    for attempt in range(1, GH_RETRY_ATTEMPTS + 1):
        r = subprocess.run(
            [
                "gh",
                "api",
                f"repos/{repo}/releases/tags/{tag}",
                "--jq",
                r'.assets[] | "\(.name)\t\(.digest)"',
            ],
            capture_output=True,
            text=True,
            timeout=GH_TIMEOUT_SECONDS,
        )
        if r.returncode == 0:
            return dict(ln.split("\t", 1) for ln in r.stdout.splitlines() if "\t" in ln)
        err = (r.stderr or "").strip()
        if "HTTP 404" in err:
            return None
        if attempt < GH_RETRY_ATTEMPTS:
            time.sleep(GH_RETRY_BACKOFF_S * attempt)
    raise RuntimeError(f"cannot list release {repo}:{tag} (gh: {err[:200]})")


#: Retry only what a repeat can fix: a 5xx or a dropped connection, never a 4xx.
_PERMANENT = re.compile(r"HTTP 4\d\d")
_TRANSIENT = re.compile(
    r"HTTP 5\d\d|connection (reset|refused)|timed? ?out|unexpected EOF|TLS handshake"
    r"|no such host|temporary failure|the release exists",
    re.IGNORECASE,
)
#: A 403/429 for GitHub's secondary (content-creation) rate limit IS worth repeating, after a
#: real pause: with steps and uploads side by side a season uploads faster than it used to.
_RATE_LIMITED = re.compile(r"secondary rate limit|rate limit exceeded|HTTP 429", re.IGNORECASE)
GH_RATE_LIMIT_WAIT_S = float(os.getenv("CFB_GH_RATE_LIMIT_WAIT_S", "60"))


def _why_not_found(args: list[str]) -> str:
    """The real reason behind a ``gh release`` command's "release not found".

    gh looks a tag up twice at once, REST for a published release and GraphQL for a draft, and says
    "release not found" when either one does. A spent hourly request limit (GraphQL has its own) or a
    5xx is hidden that way for a release that exists, so ask REST alone: only its 404 means missing.
    """
    flag = "--repo" if "--repo" in args else "-R"
    repo = args[args.index(flag) + 1]
    try:
        p = subprocess.run(
            ["gh", "api", f"repos/{repo}/releases/tags/{args[2]}", "--silent"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return "release lookup timed out"
    if p.returncode == 0:
        return "gh missed the tag, but the release exists"
    why = (p.stderr or "").strip()
    if "HTTP 404" in why:
        return "release not found"
    return why or "gh failed without a reason"


def gh_retry(args: list[str]) -> None:
    """Run ``gh``: up to GH_RETRY_ATTEMPTS tries with backoff on a transient failure.

    ``_gh_runner``'s attempt count and backoff, but classified: a 4xx (auth, 404,
    422 already_exists) raises at once, since repeating it cannot help.
    """
    for attempt in range(1, GH_RETRY_ATTEMPTS + 1):
        proc = subprocess.run(
            ["gh", *args], capture_output=True, text=True, timeout=GH_TIMEOUT_SECONDS
        )
        if proc.returncode == 0:
            return
        err = proc.stderr or ""
        if args[0] == "release" and "release not found" in err.lower():
            err = _why_not_found(args)
        limited = bool(_RATE_LIMITED.search(err))
        transient = limited or (not _PERMANENT.search(err) and _TRANSIENT.search(err))
        if attempt == GH_RETRY_ATTEMPTS or not transient:
            print(f"  gh {' '.join(args[:3])}: {err.strip()}", flush=True)  # the traceback leaves it out
            raise subprocess.CalledProcessError(proc.returncode, ["gh", *args], proc.stdout, err)
        print(
            f"  gh {' '.join(args[:2])}: {'rate-limited' if limited else 'transient failure'} "
            f"(attempt {attempt}/{GH_RETRY_ATTEMPTS}, retrying): {err.strip()[:200]}",
            flush=True,
        )
        wait = GH_RETRY_BACKOFF_S * attempt
        time.sleep(max(wait, GH_RATE_LIMIT_WAIT_S * attempt) if limited else wait)


log = logging.getLogger(__name__)


def report_missing(tag: str, repo: str, name: str, digests) -> None:
    """After a failed upload, say loudly if ``--clobber`` deleted the asset and nothing replaced it."""
    try:
        now = digests(tag, repo)
    except Exception as exc:  # noqa: BLE001 -- the upload error is what propagates
        log.error("%s: upload of %s failed and the tag cannot be re-listed: %s", tag, name, exc)
        return
    if now is None or name not in now:
        log.error(
            "ASSET MISSING: %s:%s was deleted by --clobber and not re-uploaded; "
            "consumers get a 404 until the next publish",
            tag,
            name,
        )


def _sha256(path: Path) -> str:
    with open(path, "rb") as fh:
        return "sha256:" + hashlib.file_digest(fh, "sha256").hexdigest()


#: Directory of the season's upload queue (scripts/daily_cfb_processor.sh sets it for the steps
#: whose releases nothing later in the season reads). When set, publish_dataset checks the
#: dataset and hands it to :mod:`cfb_data_build.upload_pool` instead of uploading in-process.
QUEUE_ENV = "CFB_PUBLISH_QUEUE"
#: How many of one dataset's files upload at once (rds + csv side by side, the parquet after
#: both); also the upload pool's size. Unset or 1 = one file at a time, as before.
UPLOAD_JOBS_ENV = "CFB_UPLOAD_JOBS"


#: Set to 1 (scripts/daily_cfb_processor.sh does), a dataset's rds and csv are deleted once every
#: repo has them. They are renditions of the parquet, git-ignored, and nothing reads the local copies.
DROP_UPLOADED_ENV = "CFB_DROP_UPLOADED"


def upload_jobs() -> int:
    """``CFB_UPLOAD_JOBS`` as a positive int (1 when unset or malformed)."""
    try:
        return max(1, int(os.environ.get(UPLOAD_JOBS_ENV, "1")))
    except ValueError:
        return 1


def enqueue_publish(
    spec: DatasetSpec, season: int | None, base: str | Path, repos: list[str], queue: str | Path
) -> Path:
    """Write one publish job to the upload queue; the file appears whole (temp + rename)."""
    q = Path(queue)
    q.mkdir(parents=True, exist_ok=True)
    job = {
        "dataset": spec.dataset,
        "stem": spec.stem,
        "tag": spec.tag,
        "season": season,
        "base": str(Path(base).resolve()),
        "repos": repos,
    }
    name = f"{time.time_ns():020d}-{os.getpid()}-{spec.tag}-{spec.dataset}-{season}.json"
    tmp = q / f".{name}.tmp"
    tmp.write_text(json.dumps(job), encoding="utf-8")
    os.replace(tmp, q / name)
    return q / name


def _upload_files(
    files: list[Path],
    pq: Path | None,
    *,
    tag: str,
    repo: str,
    run: Callable[[list[str]], object],
    digests: Callable[[str, str], dict[str, str] | None],
    jobs: int,
) -> None:
    """Upload ``files`` (``--clobber``), the parquet only after every other file succeeded.

    With ``jobs`` > 1 the non-parquet files (rds, csv) go up side by side. Any failure is
    re-listed for ASSET MISSING and raised; the parquet then never goes, so a matching parquet
    on the release still means the whole set finished.
    """

    def up(f: Path) -> None:
        try:
            run(["release", "upload", tag, str(f), "--repo", repo, "--clobber"])
        except subprocess.CalledProcessError:
            report_missing(tag, repo, f.name, digests)
            raise

    others = [f for f in files if f is not pq]
    workers = min(jobs, len(others))
    if workers > 1:
        errors: list[BaseException] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in [ex.submit(up, f) for f in others]:
                if (err := fut.exception()) is not None:
                    errors.append(err)
        if errors:
            raise errors[0]
    else:
        for f in others:  # a failed sibling raises before the parquet goes
            up(f)
    if pq is not None and pq in files:
        up(pq)


def require_same_release(
    spec: DatasetSpec,
    season: int,
    released: Path,
    *,
    base: str | Path,
    digests: Callable[[str, str], dict[str, str] | None] | None = None,
) -> None:
    """Raise unless the live parquet is the copy a republish was built from, or its own result.

    A republish rewrites the file it downloaded. If another one uploaded in between, or an old
    run's upload is started again later, it would put that older file back. *released* is the
    downloaded parquet, *base* the rebuilt tree.
    """
    pq = next(f for f in _dataset_files(spec, season, base) if f.suffix == ".parquet")
    for repo in PUBLISH_REPOS:
        live = ((digests or _release_digests)(spec.tag, repo) or {}).get(pq.name)
        if live not in (_sha256(released), _sha256(pq)):
            raise RuntimeError(
                f"{repo}:{spec.tag}/{pq.name} changed since this run downloaded it: build again"
            )


def publish_dataset(
    spec: DatasetSpec,
    season: int | None,
    *,
    base: str | Path = "cfb",
    repos: list[str] | None = None,
    dry_run: bool = False,
    runner: Callable[[list[str]], None] | None = None,
    exists_check: Callable[[str, str], bool] | None = None,
    digests: Callable[[str, str], dict[str, str] | None] | None = None,
) -> dict[str, object]:
    """Upload a dataset+season's files to each release tag (create-if-missing, clobber).

    Default ``gh`` transport is :func:`gh_retry` (CFB_GH_RETRY_ATTEMPTS /
    CFB_GH_RETRY_BACKOFF_S / CFB_GH_TIMEOUT_SECONDS, transient failures only).
    A final upload failure re-lists the tag and logs ASSET MISSING for a file
    ``--clobber`` deleted, then raises.

    Only what changed uploads: ONE release listing per tag gives every asset's
    sha256, and the rds/csv(.gz) -- whose bytes move every build (rds write
    time, gzip mtime) but are derived from the parquet -- are skipped whole when
    the parquet matches and every file is already on the release. The parquet
    uploads LAST, so a matching parquet always means the previous upload of the
    whole set finished. ``digests`` (``{name: "sha256:..."}`` or ``None`` = no
    release) is injectable for tests; an injected ``exists_check`` alone keeps
    the old probe-and-upload-everything behaviour.

    With ``CFB_UPLOAD_JOBS`` > 1 the rds and csv go up side by side, and the parquet only
    after both succeeded. With ``CFB_PUBLISH_QUEUE`` set (and the real transport), the
    dataset is checked (``assert_int64_ids``), written to that queue and left to
    :mod:`cfb_data_build.upload_pool`, which runs this function for it; the result then
    carries ``queued`` and empty ``uploaded`` / ``skipped``.

    With ``CFB_DROP_UPLOADED=1`` the local rds and csv are deleted after the last repo has
    them; a failed upload raises first, so it keeps its files.
    """
    target_repos = repos if repos is not None else PUBLISH_REPOS
    files = _dataset_files(spec, season, base)
    files.sort(key=lambda f: f.suffix == ".parquet")
    pq = next((f for f in files if f.suffix == ".parquet"), None)
    if pq is not None:
        assert_int64_ids(pq)  # before any upload: a drifted id ships nothing
    queue = os.environ.get(QUEUE_ENV) if runner is None and not dry_run else None
    if queue:
        # the season's upload pool publishes it (this same function, run there in-process)
        job = enqueue_publish(spec, season, base, target_repos, queue)
        print(f"{spec.tag}: queued for upload ({job.name})", flush=True)
        return {
            "tag": spec.tag,
            "files": [str(f) for f in files],
            "uploaded": {},
            "skipped": {},
            "queued": str(job),
        }
    if runner is None and not dry_run:
        # the real transport: never publish from an sdv-py that main no longer pins
        from cfb_data_build.pin_guard import require_current_pin

        require_current_pin()
    run = runner or gh_retry
    exists = exists_check or _gh_release_exists
    if digests is None:
        digests = (
            (lambda t, r: {} if exists_check(t, r) else None)
            if exists_check is not None
            else _release_digests
        )
    uploaded: dict[str, int] = {}
    skipped: dict[str, list[str]] = {}
    renditions = {f: f.stat().st_mtime_ns for f in files if f.parent.name in ("rds", "csv")}
    for repo in target_repos:
        if dry_run:
            print(f"[dry-run] would ensure release {repo}:{spec.tag} exists")
            for f in files:
                print(f"[dry-run] would upload {f} -> {repo}:{spec.tag}")
            uploaded[repo] = 0
            continue
        remote = digests(spec.tag, repo)
        if remote is None:
            ensure_release(spec.tag, repo, release_notes(spec.tag), run=run, exists=exists)
            remote = {}
        if (
            pq is not None
            and remote.get(pq.name) == _sha256(pq)
            and all(f.name in remote for f in files)
        ):
            todo: list[Path] = []
        else:
            todo = [f for f in files if f is pq or remote.get(f.name) != _sha256(f)]
        skipped[repo] = [f.name for f in files if f not in todo]
        # rds + csv side by side when CFB_UPLOAD_JOBS > 1; the parquet only after both
        _upload_files(todo, pq, tag=spec.tag, repo=repo, run=run, digests=digests, jobs=upload_jobs())
        if skipped[repo]:
            print(f"{spec.tag}: {len(skipped[repo])} unchanged asset(s) skipped, {len(todo)} uploaded")
        if todo:
            _stamp(spec.tag, run, repo)
        uploaded[repo] = len(todo)
    if not dry_run and os.environ.get(DROP_UPLOADED_ENV) == "1":
        for f, written in renditions.items():
            # a step that rebuilt the dataset during the upload still has to publish its own copy
            if f.exists() and f.stat().st_mtime_ns == written:
                f.unlink()
    return {
        "tag": spec.tag,
        "files": [str(f) for f in files],
        "uploaded": uploaded,
        "skipped": skipped,
    }
