from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from sportsdataverse.release import upload_release_sidecars

from cfb_model_build.cfb_model_reports.discovery import discover_models

# Upload timeout. 300s was too short once plain-csv artifacts entered the mix:
# a pbp season csv is ~347 MB (vs ~34 MB parquet) and reliably blew the limit,
# aborting a 22-season publish after one season. Sized for the largest artifact
# we ship on a slow link; override with CFB_GH_TIMEOUT_SECONDS.
GH_TIMEOUT_SECONDS = int(os.getenv("CFB_GH_TIMEOUT_SECONDS", "1800"))

# Publish-path retry. Transient 502/503s from the releases API are the observed
# failure (2 of the last 20 daily runs); a handful of seconds of backoff turns
# them into a blip instead of a red run and a missing asset.
GH_RETRY_ATTEMPTS = int(os.getenv("CFB_GH_RETRY_ATTEMPTS", "3"))
GH_RETRY_BACKOFF_S = float(os.getenv("CFB_GH_RETRY_BACKOFF_S", "5"))
# A zero/negative attempt count makes the retry range empty, so `_gh_runner`
# would return without ever invoking gh -- and the caller counts that as an
# upload. Silently publishing nothing is the failure this whole change exists to
# prevent, so an unusable setting fails at import rather than at publish time.
if GH_RETRY_ATTEMPTS < 1:
    raise ValueError(f"CFB_GH_RETRY_ATTEMPTS must be >= 1, got {GH_RETRY_ATTEMPTS}")
if not (GH_RETRY_BACKOFF_S >= 0) or GH_RETRY_BACKOFF_S == float("inf"):
    raise ValueError(
        f"CFB_GH_RETRY_BACKOFF_S must be finite and >= 0, got {GH_RETRY_BACKOFF_S}"
    )

# Release-notes body used when auto-creating a missing release. Keyed by tag;
# falls back to a generic note for any other tag.
_RELEASE_BODY = {
    "cfb_model_artifacts": (
        "CFB model bundle read by cfbfastR and sportsdataverse-py: boosters, cards, MANIFEST.json."
    ),
    "espn_cfb_model_pbp": (
        "College Football model play-by-play (EP/WP/QBR enriched; Python-built)."
    ),
    "cfb_ratings": (
        "College Football opponent-adjusted team ratings, one row per team per "
        "season (SP+-style): offensive/defensive/special-teams EPA, FEI, tempo, "
        "dense ranks, and a net z-score. Built by sdv-py `cfb_ratings()` over the "
        "released `espn_cfb_pbp` play-by-play."
    ),
    "espn_cfb_adv_team_gamelog": (
        "College Football advanced team box score, ONE ROW PER TEAM-GAME, "
        "2004-2025. The adv_team metrics plus the game context they lack: "
        "opponent id/name, home/away, neutral site, points for/against, "
        "margin, win, and kickoff date -- the columns needed for "
        "opponent-adjustment, strength-of-schedule, home/away splits and "
        "rolling in-season trends. Built from the rebuilt espn_cfb_pbp."
    ),
    "cfb_ratings_weekly": (
        "College Football opponent-adjusted team ratings as of the END OF EACH "
        "REGULAR-SEASON WEEK, 2004-2025. LONG FORMAT: one asset per season "
        "carrying a `through_week` column with every week's cumulative "
        "snapshot stacked -- filter `through_week == W` for that week's view. "
        "The ridge is refit on everything up to week W, so this is NOT "
        "derivable by summing per-game rows."
    ),
    "cfb_team_summaries_weekly": (
        "College Football team season summaries as of the END OF EACH "
        "REGULAR-SEASON WEEK, 2004-2025. LONG FORMAT: one asset per season "
        "with a `through_week` column stacking every week's cumulative "
        "state. Built by re-running the season aggregation on "
        "regular-season games with `week <= W`; postseason games (whose "
        "week numbering restarts at 1) are in no snapshot."
    ),
    "cfb_player_war": (
        "College Football player wins above replacement (cfbWAR), one row per season and rated FBS "
        "offensive player, regular season, 2004 on: the nflWAR method on naive chained WPA, with "
        "drive-resample intervals. Built by sdv-py `cfb_player_war()` over the released "
        "`espn_cfb_pbp`. One asset per season plus the combined `cfb_player_war`; see "
        "`cfb_player_war_card.json`."
    ),
    "cfb_recruiting_proj": (
        "College Football preseason team projections, one row per team per "
        "target season: predicted wins and scoring margin from an as-of ridge "
        "on roster features (247 talent composite, blue-chip ratio, returning "
        "production, prior wins). Built by sdv-py `cfb_recruiting_projection()`."
    ),
}


#: Release sidecar metadata: the loader a consumer reads each tag through.
#: R's sportsdataverse_save() writes this as package_function.txt/.json beside
#: every published asset; this publisher dropped it along with the timestamp
#: pair. Model tags with no loader name this producer instead -- the convention
#: the ncaa_*_rapm tags already carry on their published sidecars.
PKG_FUNCTION: dict[str, str] = {
    "cfb_crosswalk": "sportsdataverse.cfb.load_cfb_teams_crosswalk()",
    "cfb_fpi_weekly": "sportsdataverse.cfb.load_cfb_fpi_weekly()",
    "cfb_ratings": "sportsdataverse.cfb.load_cfb_ratings()",
    "cfb_ratings_weekly": "sportsdataverse.cfb.load_cfb_ratings_weekly()",
    "espn_cfb_model_pbp": "sportsdataverse.cfb.load_cfb_model_pbp()",
}
_PRODUCER = "python/cfb_model_build/cfb_model_publish/artifacts.py"


#: Cards sdv-py does not bundle, so its holdout-status test never reads them.
_NOT_BUNDLED = frozenset({"pregame_wp", "rb_eval"})


def _check_holdout_status(m) -> None:
    """Raise unless the card names a holdout or says in_sample and why: never both, never neither.

    The same holdout-status checks sdv-py tests/cfb/test_model_cards.py runs, but only after the
    card has shipped: a holdout after the training seasons, and holdout_weeks named in holdout_scope.
    """
    if m.model_type in _NOT_BUNDLED:
        return
    card, where = m.card, f"{m.card_path} (model_type {m.model_type})"
    has_holdout, in_sample = "holdout_seasons" in card, card.get("in_sample") is True
    if has_holdout == in_sample:
        what = "both holdout_seasons and" if has_holdout else "neither holdout_seasons nor"
        raise RuntimeError(f"{where}: {what} in_sample: true (sdv-py tests/cfb/test_model_cards.py)")
    if in_sample:
        if len(card.get("in_sample_reason") or "") <= 40:
            raise RuntimeError(f"{where}: in_sample needs an in_sample_reason over 40 characters")
        return
    lo, hi = card["holdout_seasons"]
    trained = card.get("training_seasons") or [None, None]
    if not (lo <= hi and trained[-1] is not None and trained[-1] < lo):
        raise RuntimeError(f"{where}: holdout_seasons {[lo, hi]} must follow training_seasons")
    if "holdout_weeks" in card:
        wlo, whi = card["holdout_weeks"]
        if f"weeks {wlo}-{whi}" not in (card.get("holdout_scope") or ""):
            raise RuntimeError(f"{where}: holdout_scope does not name weeks {wlo}-{whi}")


#: gated family -> (model_type prefix, file stem prefix)
_GATED = {"qbr": ("qbr", "qbr"), "two_pt": ("two_pt", "two_pt"), "fg": ("fg", "fg"), "fourth_down": ("fourth_down", "fd")}


def _gated_family(m) -> str | None:
    """The gate a model must pass, by its card's model_type or its file stem; refuse when they disagree.

    A booster saved under another family's name (train-fg --out fd_model.ubj) would otherwise take its
    card's gate and ship under the other family's bundle name.
    """
    declared = m.card.get("model_type")
    by_type = next((f for f, (t, _) in _GATED.items() if declared and declared.startswith(t)), None)
    by_stem = next((f for f, (_, s) in _GATED.items() if m.model_path.stem.startswith(s)), None)
    if declared and by_stem is not None and by_type != by_stem:
        raise RuntimeError(f"{m.card_path}: model_type {declared!r} on a {by_stem} file name {m.model_path.name}")
    return by_type or by_stem


def _refuse_two_retrains(models) -> None:
    """Raise when two trained files would ship under one bundle name.

    A folder that holds more than one retrain (``artifacts/ep.ubj`` beside ``artifacts/v2/ep_model.ubj``)
    is searched in full, so the last copy in sort order used to win whichever one it was.
    """
    seen: dict[str, Path] = {}
    for m in models:
        name = bundle_name(m.model_path)
        if name in seen:
            raise RuntimeError(
                f"{seen[name]} and {m.model_path} would both publish as {name}; "
                "point --artifacts at the folder of one retrain"
            )
        seen[name] = m.model_path


#: the QBR gate records this repository keeps, one per gated model
QBR_RECORDS = Path(__file__).resolve().parents[3] / "models" / "qbr"


def _bring_qbr_record(model_path: Path) -> None:
    """Put the committed gate record of exactly this QBR model beside it, when it has none there.

    ``train-qbr`` writes its record beside the model; a model gated later (``regate-qbr``, the live one) has
    its record in ``models/qbr/`` only. Only a record that names this file's sha256 is taken, and
    ``check_gate`` still judges it.
    """
    import json
    import shutil

    beside = model_path.with_suffix(".gate.json")
    if beside.exists():
        return
    sha = _sha256(model_path)
    for record in sorted(QBR_RECORDS.glob("*.gate.json")):
        if json.loads(record.read_text(encoding="utf-8")).get("candidate_sha256") == sha:
            shutil.copyfile(record, beside)
            print(f"{model_path.name}: gate record taken from {record}")
            return


def plan_uploads(artifacts_dir) -> list:
    """Every discovered model + card; QBR, two-point and FG models also need, and ship, their record.

    ``artifacts_dir`` is the folder of ONE retrain: two copies of a model in it are refused.

    ``check_gate`` raises unless the record says the model beat the incumbent AND its
    sha256 is the gated candidate's, so a failed or swapped QBR or two-point model cannot
    publish. An FG model has no gate: ``refit_checks.check_record`` raises unless its
    ``<stem>.refit_checks.json`` passes the refit rule for these exact bytes.
    """
    from cfb_model_build.model_training import refit_checks, two_pt_gate
    from cfb_model_build.model_training.fourth_down import rebuild_gate
    from cfb_model_build.model_training.train_qbr import bundled_qbr_model, check_gate

    files: list = []
    models = discover_models(artifacts_dir)
    _refuse_two_retrains(models)
    for m in models:
        files.append(m.model_path)
        if m.card_path != m.model_path:  # a model that is only a formula is its card
            files.append(m.card_path)
        family = _gated_family(m)
        if family == "qbr":
            _bring_qbr_record(m.model_path)
            check_gate(m.model_path, bundled_qbr_model())
            files.append(m.model_path.with_suffix(".gate.json"))
        elif family == "two_pt":
            two_pt_gate.check_gate(m.model_path, two_pt_gate.bundled_two_pt_model())
            files.append(m.model_path.with_suffix(".gate.json"))
        elif family == "fg":
            # no gate for FG: its refit_checks record must pass for these bytes, and ships beside it
            rec = refit_checks.record_path(m.model_path)
            refit_checks.check_record(m.model_path, rec)
            files.append(rec)
        elif family == "fourth_down":
            # the owner's gate (2026-12-13): beat-or-match the live booster on the frozen holdout
            rebuild_gate.check_publish_gate(m.model_path, rebuild_gate.bundled_fd_model())
            files.append(m.model_path.with_suffix(".gate.json"))
        _check_holdout_status(m)  # after the gates, so a refused gate reports itself
    # de-dup, stable order
    seen, out = set(), []
    for p in files:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _is_repeatable(args: list) -> bool:
    """True only for a `gh release upload` or `download` with `--clobber`, the safe-to-repeat calls.

    `gh release create` also routes through this runner and is NOT idempotent --
    it takes no --clobber, so if GitHub created the release but the command still
    exited nonzero, a second attempt fails with "already exists" and the publish
    dies anyway, having gained nothing (Sourcery + CodeRabbit on #76).

    --clobber is checked, not assumed: it is what makes a repeat safe when the
    failed attempt already landed the file. The 502 that motivated this retry
    was a `release upload`, so scoping it here fixes the observed failure and
    introduces no new one.
    """
    return (
        len(args) >= 2
        and args[0] == "release"
        and args[1] in ("upload", "download")
        and "--clobber" in args
    )


def _gh_runner(args: list) -> None:
    """Run one ``gh`` invocation, retrying transient GitHub API failures.

    A 502 from the releases API fails the ``gh`` call outright, and the publish
    stage that owns it dies with the asset unwritten -- run 34161449645 went red
    on exactly that, a 502 uploading ``timestamp.json`` for ``espn_cfb_team_box``
    AFTER the season's parquet had already landed. Every caller passes
    ``--clobber``, so re-running a whole invocation is idempotent even when the
    failed attempt did land the file.

    Deliberately NOT ``derived.py::_retry``, which returns ``None`` once the
    attempts run out. Swallowing a publish failure converts a lost release asset
    into a GREEN run -- the precise failure this repo's concurrency guards were
    written to prevent -- so the last attempt's exception propagates instead.

    ``TimeoutExpired`` is not retried: ``GH_TIMEOUT_SECONDS`` is already sized
    for the largest artifact on a slow link, and three of them back to back
    would stall a publish for an hour and a half rather than fail it.
    """
    attempts = GH_RETRY_ATTEMPTS if _is_repeatable(args) else 1
    for attempt in range(1, attempts + 1):
        try:
            subprocess.run(["gh", *args], check=True, timeout=GH_TIMEOUT_SECONDS)
            return
        except subprocess.CalledProcessError as exc:
            if attempt == attempts:
                raise
            print(
                f"  gh {' '.join(str(a) for a in args[:2])}: exit {exc.returncode} "
                f"(attempt {attempt}/{attempts}, retrying)",
                flush=True,
            )
            time.sleep(GH_RETRY_BACKOFF_S * attempt)


def _gh_release_exists(tag: str, repo: str) -> bool:
    """True if a GitHub release for ``tag`` already exists on ``repo``.

    Deliberately ``gh api`` (REST) and not ``gh release view``: the release
    commands go through GitHub's GraphQL endpoint, whose quota is a separate --
    and exhaustible -- budget. A publish must not fail its create-if-missing
    guard (and then create a duplicate release) because a GraphQL quota ran out.

    Only a 404 means "missing". Any other failure (a 5xx, a 403 rate limit, a
    network error) is retried and then raised: answering False there sends the
    caller into ``release create``, which GitHub rejects with HTTP 422
    "Release.tag_name already exists" -- the 2026-10-03 Saturday run lost its
    ``adv_st_returners`` publish exactly that way.
    """
    err = ""
    for attempt in range(1, GH_RETRY_ATTEMPTS + 1):
        r = subprocess.run(
            ["gh", "api", f"repos/{repo}/releases/tags/{tag}", "--silent"],
            capture_output=True,
            text=True,
            timeout=GH_TIMEOUT_SECONDS,
        )
        if r.returncode == 0:
            return True
        err = (r.stderr or "").strip()
        if "HTTP 404" in err:
            return False
        if attempt < GH_RETRY_ATTEMPTS:
            time.sleep(GH_RETRY_BACKOFF_S * attempt)
    raise RuntimeError(f"cannot tell whether release {repo}:{tag} exists (gh: {err[:200]})")


def ensure_release(tag: str, repo: str, body: str, *, run, exists) -> bool:
    """Create the release for ``tag`` if it is missing; True when this call created it.

    Losing the create race is a success: a concurrent publisher (two sessions, or
    the daily and a backfill) can create the tag between the check and the create,
    which ``gh`` reports as HTTP 422 "already exists". The tag being there is the
    goal, so the failure is confirmed against a second existence check before it
    propagates.
    """
    if exists(tag, repo):
        return False
    try:
        run(["release", "create", tag, "--repo", repo, "--title", tag, "--notes", body])
    except subprocess.CalledProcessError:
        if exists(tag, repo):
            return False
        raise
    return True


def _gh_release_assets(tag: str, repo: str) -> set[str]:
    """Names of the assets GitHub serves on ``tag``.

    REST, like :func:`_gh_release_exists`, so the GraphQL quota is not spent. A failure is retried and
    then raised, a missing release included, so the card shape guard fails closed.
    """
    err = ""
    for attempt in range(1, GH_RETRY_ATTEMPTS + 1):
        r = subprocess.run(
            ["gh", "api", f"repos/{repo}/releases/tags/{tag}", "--jq", ".assets[].name"],
            capture_output=True,
            text=True,
            timeout=GH_TIMEOUT_SECONDS,
        )
        if r.returncode == 0:
            return {line.strip() for line in r.stdout.splitlines() if line.strip()}
        err = (r.stderr or "").strip()
        if attempt < GH_RETRY_ATTEMPTS:
            time.sleep(GH_RETRY_BACKOFF_S * attempt)
    raise RuntimeError(f"cannot list the assets of release {repo}:{tag} (gh: {err[:200]})")


def published_season_rows(
    tag: str, repo: str, stem: str, *, skip=(), run=None, exists=None, list_assets=None
) -> dict[int, int]:
    """Rows of every ``{stem}_{season}.parquet`` already on ``tag``, except the seasons in ``skip``.

    A run usually builds one season, but the tag's card describes the whole tag. Counting the published
    files, rather than trusting the previous card, also repairs a card an earlier run cut down to its own
    season. Only a missing release or a tag with no season file is empty; a failed read raises, so a run
    never replaces the card with one that lost seasons. It only reads.

    Args:
        skip: Seasons this run is about to replace.
        run: ``gh`` runner (default :func:`_gh_runner`); injectable, as are ``exists`` and ``list_assets``.

    Returns:
        ``{season: rows}``, oldest season first.
    """
    import re
    import tempfile

    import polars as pl

    run, exists, list_assets = run or _gh_runner, exists or _gh_release_exists, list_assets or _gh_release_assets
    if not exists(tag, repo):
        return {}
    pattern = re.compile(rf"{re.escape(stem)}_(\d{{4}})\.parquet")
    names = {int(m[1]): m[0] for m in map(pattern.fullmatch, list_assets(tag, repo)) if m}
    names = {season: names[season] for season in sorted(names) if season not in set(skip)}
    if not names:
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        picks = [arg for name in names.values() for arg in ("-p", name)]
        run(["release", "download", tag, "--repo", repo, *picks, "-D", tmp, "--clobber"])
        return {
            season: pl.scan_parquet(Path(tmp) / name).select(pl.len()).collect().item()
            for season, name in names.items()
        }


def guard_card_shapes(files, tag: str, repo: str, *, run, list_assets, allow: str | None = None) -> None:
    """Refuse to publish a bundle card whose shape the release's card does not have (card_shape.py).

    Reads the live release (its served assets, its MANIFEST.json and each card about to be replaced)
    and raises before anything is uploaded when a card's shape changed, unless ``allow`` names every
    changed card and the cfbfastR version that reads the new shape; then it prints a loud warning.
    A card the release carries but that cannot be read refuses (fail closed); a new card passes.

    Raises:
        RuntimeError: A card shape changed without a valid override, or an old shape could not be read.
    """
    import json
    import tempfile

    from .card_shape import check_card_shapes, shape_verdict

    cards = [Path(f) for f in files if Path(f).name.endswith(".card.json")]
    if not cards:
        return
    served = list_assets(tag, repo)
    with tempfile.TemporaryDirectory() as tmp:

        def fetch(name: str):
            run(["release", "download", tag, "--repo", repo, "-p", name, "-D", tmp, "--clobber"])
            return json.loads((Path(tmp) / name).read_text(encoding="utf-8"))

        try:  # without the MANIFEST nothing says which cards are new, so an empty release refuses too
            listed = set(fetch("MANIFEST.json")["assets"])
        except Exception as exc:
            raise RuntimeError(
                f"card shape guard: cannot read {repo}:{tag} MANIFEST.json ({type(exc).__name__}: {exc}); "
                "refusing (fail closed)"
            ) from exc
        check = check_card_shapes(cards, listed=listed, served=served, fetch=fetch)
    for name in check.new:
        print(f"card shape guard: {name} is new on {tag}, so there is no shape to keep")
    refusals, warning = shape_verdict(check, allow, tag)
    if refusals:
        raise RuntimeError("card shape guard refused the publish:\n  " + "\n  ".join(refusals))
    if warning:
        print(warning, file=sys.stderr, flush=True)
    elif allow:
        print("card shape guard: --allow-card-shape-change given, but no card changes shape")


def upload_artifacts(
    artifacts_dir,
    tag: str,
    repo: str,
    *,
    pattern: str | None = None,
    dry_run: bool = False,
    runner=None,
    exists_check=None,
    stamp: bool = True,
    files: list | None = None,
    allow_card_shape_change: str | None = None,
    list_assets=None,
) -> dict:
    """Upload each discovered model + card to the ``tag`` release on ``repo``.

    The release is created if it does not already exist (``gh release upload``
    does not create one), so a single call is self-sufficient. ``runner`` and
    ``exists_check`` are injectable for hermetic testing.

    Args:
        pattern: When given, upload ``artifacts_dir.glob(pattern)`` (sorted)
            instead of running model discovery. Dataset tags publish parquet +
            a card sidecar, which ``discover_models`` -- which looks for model
            files -- would not find. Omit for the model-artifacts path.
        files: Upload exactly these, in this order (a staged bundle), instead of
            discovering them.
        stamp: Upload the release sidecars after the data. Pass False when
            adding assets to a tag another dataset owns (rb_eval on
            ``espn_cfb_model_pbp``): its ``timestamp.txt`` dates model_pbp,
            and restamping it would claim that dataset moved.
        allow_card_shape_change: The reason a bundle card may change shape
            (:func:`guard_card_shapes`); it must name every changed card and
            the cfbfastR version that reads the new shape.
        list_assets: ``(tag, repo) -> set of served asset names``; injectable
            for hermetic tests (default: the REST API through ``gh``).

    Anything bound for the bundle tag first passes :func:`guard_card_shapes`, dry
    runs included; it only reads the live release. Other tags' dry runs stay
    network-free.
    """
    if tag in RETIRED_TAGS:
        raise ValueError(f"{tag} is retired: every CFB model publishes to {BUNDLE_TAG}")
    if tag == BUNDLE_TAG and files is None:
        # raw trainer names would clobber live bundle boosters and leave MANIFEST.json stale
        raise ValueError(f"{BUNDLE_TAG} takes a staged bundle only (stage_bundle / --bundle-manifest)")
    if runner is None and not dry_run:
        # the real transport: never publish from an sdv-py that main no longer pins
        from cfb_data_build.pin_guard import require_current_pin

        require_current_pin()
    run = runner or _gh_runner
    exists = exists_check or _gh_release_exists
    if files is None:
        files = (
            sorted(Path(artifacts_dir).glob(pattern))
            if pattern
            else plan_uploads(artifacts_dir)
        )
    if tag == BUNDLE_TAG:
        # before the release is touched: a card of another shape than cfbfastR parses must never go up
        guard_card_shapes(
            files, tag, repo, run=run, list_assets=list_assets or _gh_release_assets, allow=allow_card_shape_change
        )
    created_release = False
    if dry_run:
        print(f"[dry-run] would ensure release {repo}:{tag} exists")
    else:
        body = _RELEASE_BODY.get(tag, f"{tag} (auto-created by cfb_model_publish).")
        created_release = ensure_release(tag, repo, body, run=run, exists=exists)
    uploaded = 0
    for f in files:
        if dry_run:
            print(f"[dry-run] would upload {f} -> {repo}:{tag}")
            continue
        run(["release", "upload", tag, str(f), "--repo", repo, "--clobber"])
        uploaded += 1
    # stamp LAST so the timestamp describes a finished upload, and only when
    # something actually uploaded -- a stamp on a no-op run would claim data
    # moved when it did not
    if uploaded and stamp:
        upload_release_sidecars(
            tag, runner=run, pkg_function=PKG_FUNCTION.get(tag, _PRODUCER), repo=repo
        )
    return {
        "uploaded": uploaded,
        "files": [str(f) for f in files],
        "tag": tag,
        "created_release": created_release,
    }


# --- the cfb_model_artifacts bundle ------------------------------------------------
# Both libraries (cfbfastR, sportsdataverse-py) read the cfb_model_artifacts bundle, not
# espn_cfb_model_artifacts: bundle names (<stem>.card.json, ep_model / qbr_model) and a
# MANIFEST.json whose every entry is derived from the file itself (cfbfastR-cfb-data#154).
BUNDLE_TAG = "cfb_model_artifacts"
#: holds only fd_model.ubj for the sportsdataverse-py <= 0.2.0b1 fallback; never published to
RETIRED_TAGS = frozenset({"espn_cfb_model_artifacts"})
#: trainer stem -> bundle stem; every other model keeps its stem
#: (train-fg / train-xpass write fg.ubj / xpass.ubj; both libraries read fg_model / xpass_model)
BUNDLE_STEM = {"ep": "ep_model", "qbr": "qbr_model", "fg": "fg_model", "xpass": "xpass_model"}


def bundle_name(path) -> str:
    """The bundle name of one trainer output: ``ep.json`` -> ``ep_model.card.json``.

    Gate and refit-check records keep their suffix: ``fg.refit_checks.json`` -> ``fg_model.refit_checks.json``.
    """
    name = Path(path).name
    suffixes = (
        (".gate.json", ".gate.json"),
        (".refit_checks.json", ".refit_checks.json"),
        (".json", ".card.json"),
        (".ubj", ".ubj"),
        (".pkl", ".pkl"),
    )
    for suffix, out in suffixes:
        if name.endswith(suffix):
            stem = name[: -len(suffix)]
            return BUNDLE_STEM.get(stem, stem) + out
    raise ValueError(f"not a model, card or gate file: {name}")


def _sha256(path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _booster_entry(path) -> dict:
    """The MANIFEST fields MANIFEST.R derives from a booster, read from the file itself."""
    import json

    import xgboost as xgb

    bst = xgb.Booster()
    bst.load_model(str(path))
    learner = json.loads(bst.save_config())["learner"]
    feats = list(bst.feature_names or [])
    return {
        "features": feats,
        "n_features": len(feats) or int(bst.num_features()),
        "num_class": int(learner["learner_model_param"].get("num_class", 0)),
        "objective": learner["objective"]["name"],
        "base_score": learner["learner_model_param"]["base_score"],
    }


def stage_bundle(artifacts_dir, out_dir, manifest_path) -> list:
    """Copy the trained models into ``out_dir`` under bundle names and rebuild MANIFEST.json.

    ``manifest_path`` is the bundle's current MANIFEST: entries for assets this run did not
    train (wp_ot_reach, punt_distribution, ...) are kept as they are; every staged file's entry
    is recomputed from the file. Returns the files to upload, MANIFEST.json last so a partial
    upload never advertises hashes that are not up yet.
    """
    import json
    import shutil
    from datetime import date

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    assets = manifest.setdefault("assets", {})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    staged = []
    for src in plan_uploads(artifacts_dir):  # raises on an ungated QBR model
        dst = out / bundle_name(src)
        shutil.copyfile(src, dst)
        entry = {"sha256": _sha256(dst), "bytes": dst.stat().st_size}
        if dst.suffix == ".ubj":
            entry.update(_booster_entry(dst), card=dst.name[: -len(".ubj")] + ".card.json")
        assets[dst.name] = entry
        staged.append(dst)
    today = date.today().isoformat()
    manifest.update(generated=today, model_version=today.replace("-", "."))
    mpath = out / "MANIFEST.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return [*staged, mpath]


def verify_bundle(tag: str, repo: str, *, names=None) -> list:
    """Download the published MANIFEST + assets and return the names whose sha256/bytes differ.

    ``names`` limits the check (default: every asset the MANIFEST lists).
    """
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        _gh_runner(["release", "download", tag, "--repo", repo, "-p", "MANIFEST.json", "-D", tmp, "--clobber"])
        assets = json.loads((Path(tmp) / "MANIFEST.json").read_text(encoding="utf-8"))["assets"]
        bad = []
        for name in names or sorted(assets):
            _gh_runner(["release", "download", tag, "--repo", repo, "-p", name, "-D", tmp, "--clobber"])
            f = Path(tmp) / name
            want = assets.get(name, {})
            if not f.exists() or want.get("sha256") != _sha256(f) or want.get("bytes") != f.stat().st_size:
                bad.append(name)
        return bad
