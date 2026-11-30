import os
from pathlib import Path

__version__ = "0.1.0"
RAW_BASE = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-cfb-raw/main/cfb"


def default_raw_base() -> str:
    """The cfb-raw ``cfb/`` root that the teams and rosters builders read.

    :data:`RAW_BASE` (HTTP) by default: the raw repo is the published input, so a
    build never silently depends on a sibling checkout being fresh. A full-history
    local rebuild that has just reprocessed and pushed its raw checkout opts in with
    ``CFB_RAW_LOCAL_READS=1`` plus ``CFB_RAW_ROOT`` (the checkout root), and reads
    ``$CFB_RAW_ROOT/cfb`` instead -- e.g. ~850 per-game roster requests a season
    become local file reads. ``CFB_RAW_ROOT`` alone (which the daily driver always
    exports for the schedule master) does not switch it. Resolved at call time.

    With the opt-in set, a missing or wrong ``CFB_RAW_ROOT`` raises rather than
    quietly reading HTTP: a local rebuild must never mix in a remote (possibly
    unpushed or CDN-stale) copy without saying so.
    """
    flag = os.environ.get("CFB_RAW_LOCAL_READS", "").strip().lower()
    if flag in ("", "0", "false", "no", "off"):
        return RAW_BASE
    if flag not in ("1", "true", "yes", "on"):
        raise ValueError(
            f"CFB_RAW_LOCAL_READS={flag!r}: use 1/true/yes/on, or 0/false/no/off"
        )
    root = os.environ.get("CFB_RAW_ROOT")
    if not root or not (Path(root) / "cfb").is_dir():
        raise RuntimeError(
            f"CFB_RAW_LOCAL_READS is set but CFB_RAW_ROOT={root!r} has no cfb/ directory"
        )
    return (Path(root) / "cfb").as_posix()
