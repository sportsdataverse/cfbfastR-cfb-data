"""Model-card shape guard for the ``cfb_model_artifacts`` bundle publish.

cfbfastR builds its inputs from a card's structure, and every cfbfastR that downloads cards reads
the release's card, so a card whose *shape* changes breaks the released cfbfastR (2026-12-15: a
``wp_ot_reach`` card whose drive-model ``coef`` went from 3 x 7 to 3 x 8 made every card-downloading
cfbfastR fail on overtime games with "non-conformable arguments"; cfbfastR #248). A card's shape is
its key sets at every level, every array's dimensions and every value's type (``number``,
``string``, ``bool``, ``null``); numeric and string values are not part of it, nor are the few
documentation-only paths in :data:`DOC_ONLY_PATHS` that no card reader uses.

Vendored from sportsdataverse-py ``tools/cfb_release_cards.py`` (sportsdataverse-py#1676), which guards
sdv-py's card re-upload the same way: that file is a repo tool, not part of the installed
``sportsdataverse`` package, so it cannot be imported here. Everything above the "publish-side" line is
copied verbatim; a test in each repo pins the shared code's hash, so change both together.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


#: Changed paths printed per card before the rest are counted.
_SHAPE_LINES = 20


#: Documentation-only card paths, left out of a card's shape (with everything under them): no
#: reader of a served card uses them, and they change on routine refits. Checked on 2026-12-16 with
#: ``git grep`` over cfbfastR's ``R/`` (it reads ``features``, ``era_contract`` and, under ``overtime``,
#: ``spread_slope``, ``p_extra_point``, ``p_two_point``, ``live_bound`` and ``drive_model``'s ``coef`` and
#: ``intercept``) and over the ``sportsdataverse`` package (the same keys). Only sdv-py's own fit, gate
#: and tests read the skipped ones, from the bundled card they ship with. Keep this short; every other
#: path must keep its shape, and a path added here must first be checked against both again, R's partial
#: matching included (``ot$live_bound`` would find the grid below on a card with no ``live_bound``, which
#: the guard never lets go).
DOC_ONLY_PATHS = frozenset(
    {
        "$.caveats",  # prose list (wp_ot_reach)
        "$.holdout_metrics",  # evaluation numbers (wp_ot_reach); cfbfastR reports none of them
        "$.overtime.live_bound_train_logloss",  # the grid the live bound was chosen on (wp_ot_reach)
        "$.overtime.impossible_states",  # prose describing the rule (wp_ot_reach)
        # carried by the served card, written by hand or per season: a plain refit's card lacks or grows them
        "$.feature_semantics",  # prose on what a feature means (wp_spread, wp_naive)
        "$.gate",  # the publish gate's record (fg_model)
        "$.label_rows_by_season",  # label counts, one key per training season (two_pt_model)
    }
)


def _kind(node: Any) -> str:
    """The shape of one JSON node: ``object``, ``array[d1xd2...]``, ``string``, ``number``, ``bool`` or ``null``.

    An array's dimensions run down while every element is an array of the same dimensions, so a
    3 x 7 coefficient matrix is ``array[3x7]`` and a ragged one stops at the ragged level. ``int`` and
    ``float`` are both ``number``: JSON does not tell them apart and R reads both as numeric.
    """
    if isinstance(node, dict):
        return "object"
    if isinstance(node, list):
        return f"array[{'x'.join(map(str, _dims(node)))}]"
    if isinstance(node, bool):
        return "bool"
    if isinstance(node, (int, float)):
        return "number"
    if isinstance(node, str):
        return "string"
    if node is None:
        return "null"
    return type(node).__name__


def _dims(node: list[Any]) -> list[int]:
    """``node``'s length, then the leading dimensions every element shares when all of them are arrays."""
    if not node or not all(isinstance(x, list) for x in node):
        return [len(node)]
    common = _dims(node[0])
    for x in node[1:]:
        d = _dims(x)
        k = 0
        while k < min(len(common), len(d)) and common[k] == d[k]:
            k += 1
        common = common[:k]
    return [len(node), *common]


def _child(path: str, key: str) -> str:
    return f"{path}.{key}" if _KEY.fullmatch(key) else f"{path}[{json.dumps(key, ensure_ascii=False)}]"


def card_shape(card: Any, path: str = "$") -> dict[str, str]:
    """Flatten ``card`` into ``{path: kind}`` for every node: its key sets, array dimensions and value types.

    Numeric (and string) values are left out, so two cards share a shape when a refit changed only
    numbers. Paths look like ``$.overtime.drive_model.coef[0]``; a key that is not an identifier is
    quoted (``$.corrects["wp_spread.ubj"]``). :data:`DOC_ONLY_PATHS` and everything under them are
    left out entirely, so adding, dropping or reshaping one is no shape change.

    Args:
        card: Parsed card JSON (any JSON node).
        path: The path of ``card`` itself.

    Returns:
        Every node's path mapped to its :func:`_kind`.
    """
    if path in DOC_ONLY_PATHS:
        return {}
    out = {path: _kind(card)}
    if isinstance(card, dict):
        for key, value in card.items():
            out.update(card_shape(value, _child(path, str(key))))
    elif isinstance(card, list):
        for i, value in enumerate(card):
            out.update(card_shape(value, f"{path}[{i}]"))
    return out


def _describe(shape: dict[str, str], path: str) -> str:
    """``path``'s kind for a message: ``absent``, an object's keys, or an array's dimensions and element kinds."""
    kind = shape.get(path)
    if kind is None:
        return "absent"
    if kind == "object":
        keys = [p for p in shape if p.startswith((f"{path}.", f"{path}[")) and _parent(p) == path]
        names = [k[len(path) :].lstrip(".") for k in keys]
        shown = ", ".join(names[:8]) + (f", +{len(names) - 8} more" if len(names) > 8 else "")
        return f"object{{{shown}}}"
    if kind.startswith("array["):
        leaf = path + "[0]" * kind.count("x")
        elems = sorted({v for p, v in shape.items() if _parent(p) == leaf}) if f"{leaf}[0]" in shape else []
        return kind + (f" of {'/'.join(elems)}" if elems else "")
    return kind


def _parent(path: str) -> str:
    """The parent path of ``path`` (``$`` for a top-level key)."""
    in_key, escaped, cut = False, False, 0
    for i, ch in enumerate(path):
        if in_key:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_key = False
        elif ch == '"':
            in_key = True
        elif ch in ".[" and i:
            cut = i
    return path[:cut]


def shape_changes(old: Any, new: Any) -> list[str]:
    """How ``new``'s shape differs from ``old``'s, one ``path: old -> new`` line per change.

    A change below a path that itself changed is left out (a matrix that gained a column is one
    line, not one per row). Values are ignored: a refit that moves only numbers has no shape change.

    Args:
        old: The card as cfbfastR reads it now (the release's).
        new: The card about to replace it.

    Returns:
        The changed paths, reshaped or retyped first, then removed, then added (each in path order);
        empty when the shapes agree.
    """
    a, b = card_shape(old), card_shape(new)
    changed = {p for p in set(a) | set(b) if a.get(p) != b.get(p)}

    def under_a_change(p: str) -> bool:
        while p := _parent(p):
            if p in changed:
                return True
        return False

    # Reshaped and retyped paths first, then removed ones (both break a parser), then added ones.
    top = sorted(
        (p for p in changed if not under_a_change(p)), key=lambda p: (0 if p in a and p in b else 1 if p in a else 2, p)
    )
    return [f"{p}: {_describe(a, p)} -> {_describe(b, p)}" for p in top]


def _capped(lines: list[str]) -> list[str]:
    """The first :data:`_SHAPE_LINES` of ``lines``, then a count of the rest."""
    extra = len(lines) - _SHAPE_LINES
    return lines[:_SHAPE_LINES] + ([f"... and {extra} more"] if extra > 0 else [])


def format_shape_changes(name: str, lines: list[str], against: str = "the release") -> str:
    """A refusal naming the card, what it was compared with, and its changed paths.

    Args:
        name: The card's asset name (``wp_ot_reach.card.json``).
        lines: :func:`shape_changes`' output (the first :data:`_SHAPE_LINES` are shown).
        against: What the old shape came from.

    Returns:
        A multi-line message: the card and baseline on the first line, one changed path per line after.
    """
    head = f"{name}: card shape changed vs {against} (cfbfastR parses the old shape):"
    return head + "\n    " + "\n    ".join(_capped(lines))


# ---- the publish-side check (cfbfastR-cfb-data only) --------------------------------------------


@dataclass
class ShapeCheck:
    """:func:`check_card_shapes`' verdict on the cards about to be uploaded."""

    changed: list[str] = field(default_factory=list)
    """One :func:`format_shape_changes` message per card whose shape differs from the release's."""
    changed_cards: list[str] = field(default_factory=list)
    """The asset names behind :attr:`changed`."""
    unreadable: list[str] = field(default_factory=list)
    """One refusal per card whose old shape could not be read, or that is not valid JSON itself (fail closed)."""
    new: list[str] = field(default_factory=list)
    """Cards the release carries in neither its MANIFEST nor its assets: no shape to keep."""


def _read_outgoing(path: Path) -> Any:
    """The card about to be uploaded, as strict JSON: Python reads ``NaN`` / ``Infinity``, R's jsonlite fails on them."""

    def refuse(token: str) -> Any:
        raise ValueError(f"{token} is not JSON (cfbfastR cannot parse the card)")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


def check_card_shapes(
    cards: Iterable[Path],
    *,
    listed: set[str],
    served: set[str],
    fetch: Callable[[str], Any],
) -> ShapeCheck:
    """Compare each card about to be uploaded with the card the release serves under the same name.

    A card in neither the live MANIFEST (``listed``) nor the served assets (``served``) is new. A card
    the MANIFEST lists but GitHub does not serve, or that cannot be downloaded or parsed, fails closed:
    its old shape is unknown, and cfbfastR may have read it.

    Args:
        cards: The ``<stem>.card.json`` files about to be uploaded (other files are ignored).
        listed: Asset names the live MANIFEST.json lists.
        served: Asset names GitHub serves on the release.
        fetch: Downloads one served asset by name and returns its parsed JSON; may raise.

    Returns:
        The changed, unreadable and new cards.

    Raises:
        OSError: A card about to be uploaded cannot be read.
    """
    out = ShapeCheck()
    for path in (Path(c) for c in cards):
        name = path.name
        if not name.endswith(".card.json"):
            continue
        try:
            card = _read_outgoing(path)
        except ValueError as exc:
            out.unreadable.append(f"{name}: the card to upload is not valid JSON: {exc}")
            continue
        if name not in served:
            if name in listed:
                out.unreadable.append(
                    f"{name}: the MANIFEST lists it but the release does not serve it, so its old shape is "
                    "unknown; refusing (fail closed): restore the asset on the release, then re-run"
                )
            else:
                out.new.append(name)
            continue
        try:
            old = fetch(name)
        except Exception as exc:  # noqa: BLE001 - any failure to read the live card fails closed
            out.unreadable.append(
                f"{name}: could not read the card the release serves to compare its shape "
                f"({type(exc).__name__}: {exc}); refusing (fail closed): re-run when the release is readable"
            )
            continue
        lines = shape_changes(old, card)
        if lines:
            out.changed.append(format_shape_changes(name, lines))
            out.changed_cards.append(name)
    return out


#: An override reason must name the cfbfastR version that reads the new shape ("cfbfastR X.Y.Z").
CFBFASTR_VERSION = re.compile(
    r"cfbfastR\W{0,3}(?:version\W{0,3})?v?(\d+\.\d+\.\d+(?:\.\d+)?)\b", re.IGNORECASE
)
_EXAMPLE = (
    'e.g. "wp_ot_reach: cfbfastR X.Y.Z reads the 3x8 drive-model coef" (X.Y.Z released)'
)


def shape_verdict(
    check: ShapeCheck, reason: str | None, tag: str
) -> tuple[list[str], str | None]:
    """Turn a :class:`ShapeCheck` and the operator's override into refusals and a warning.

    Unreadable cards always refuse. Shape changes refuse unless ``reason`` names every changed card
    (its stem, as a whole word) and a cfbfastR version; then they pass with a loud warning. The version
    is the operator's word: nothing here checks that it is released or reads the new shape.

    Args:
        check: :func:`check_card_shapes`' result.
        reason: The ``--allow-card-shape-change`` reason, or ``None`` when not given.
        tag: The release tag (for the warning).

    Returns:
        ``(refusals, warning)``: publish nothing when ``refusals`` is non-empty; print ``warning``
        (``None`` when there is nothing to warn about) before publishing.
    """
    reason = (reason or "").strip()
    refusals = list(check.unreadable)
    if not check.changed:
        return refusals, None
    version = CFBFASTR_VERSION.search(reason)
    unnamed = [
        n
        for n in check.changed_cards
        if not re.search(rf"\b{re.escape(n.removesuffix('.card.json'))}\b", reason)
    ]
    if refusals or not version or unnamed:
        why = (
            ""
            if not reason
            else " (the reason names no cfbfastR version)"
            if not version
            else f" (not named: {', '.join(unnamed)})"
        )
        return [
            *refusals,
            *check.changed,
            "a card shape change breaks every cfbfastR that parses the old shape: ship a cfbfastR that reads the "
            "new shape first, then re-run with --allow-card-shape-change naming each changed card and that "
            f"cfbfastR version, {_EXAMPLE}{why}",
        ], None
    bar = "!" * 100
    warning = "\n".join(
        [
            bar,
            f"WARNING: PUBLISHING a card SHAPE CHANGE to {tag} (--allow-card-shape-change):",
            *[f"  {p}" for p in check.changed],
            "Every cfbfastR that downloads cards from the release and parses the old shape breaks on these cards.",
            f"Ship a cfbfastR release that reads the new shape FIRST (the reason names cfbfastR {version.group(1)}), "
            "then publish.",
            f"Reason given: {reason}",
            bar,
        ]
    )
    return [], warning
