"""One spelling per sportsbook across CFBD's feeds.

CFBD's ``/lines`` names a provider the way its source did that day, so one book can arrive under two
spellings: from December 6, 2025 DraftKings came as ``Draft Kings`` beside ``DraftKings``, on the same game
for 56 of those 64 games. Anything that counts or averages books then takes DraftKings twice (NM-0879).

State variants (``Caesars (Pennsylvania)``) are separate books with their own prices and stay as they are.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import polars as pl

# the spelling with its spaces and case dropped -> the spelling we publish
_BOOKS = {"draftkings": "DraftKings", "espnbet": "ESPN Bet"}


def one_spelling(col: str) -> pl.Expr:
    """``col`` with a known book's name in its published spelling; every other name (and null) unchanged."""
    key = pl.col(col).str.to_lowercase().str.replace_all(r"\s+", "")
    return key.replace_strict(_BOOKS, default=pl.col(col), return_dtype=pl.Utf8).alias(col)


def one_row_per_book(
    df: pl.DataFrame,
    col: str,
    by: list[str],
    *,
    opening: Sequence[str] = (),
    closing: Sequence[str] = (),
    is_price: Callable[[str], pl.Expr] = lambda c: pl.col(c).is_not_null(),
) -> pl.DataFrame:
    """Rename books with :func:`one_spelling`, then keep one row per ``by`` + book.

    Where a book came under two spellings, the row that already had the published one is kept: in the
    December 2025 pairs it is the row with the moneyline and the opening prices. The ``closing`` columns
    take the other row's price: CFBD has since merged the pairs itself, and the 21 games in the released
    2025 ``cfb_matchup_line`` show it kept that one. ``opening`` columns take it only where the kept row
    has none. ``is_price(name)`` says whether a column holds a price. Row order is otherwise kept.
    """
    keys = [*by, col]
    rows = (
        df.with_row_index("_row")
        .with_columns(_renamed=~pl.col(col).eq_missing(one_spelling(col)), **{col: one_spelling(col)})
        .sort("_renamed", "_row")
    )
    other = {c: pl.col(c).filter(is_price(c) & pl.col("_renamed")).first().over(keys) for c in (*opening, *closing)}
    return (
        rows.with_columns(
            *(pl.when(is_price(c)).then(c).otherwise(pl.coalesce(other[c], c)).alias(c) for c in opening),
            *(pl.coalesce(other[c], c).alias(c) for c in closing),
        )
        .unique(keys, keep="first", maintain_order=True)
        .sort("_row")
        .drop("_row", "_renamed")
    )
