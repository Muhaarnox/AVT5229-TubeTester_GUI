"""Finding a tube by any name it is sold under, in any spelling.

A name and a query are compared through *keys*. Every key starts from
the folded text: compatibility-normalised (the full-width forms an input
method may produce fold to their plain letters and digits), case-folded,
letters and digits only (spaces, dashes and dots do not matter). From the folded text come up to three keys: the text
itself, the text with letters replaced by their transliteration, and the
text with letters replaced by the letters of another script they look
like. Both letter tables are catalogue data; this module applies them
without knowing which script they describe. A query finds a name when
one of its keys is a part of one of the name's keys.

Hits are ranked: a match on the tube's own type before a match on one of
its other names; within each, exact before prefix before anywhere.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Protocol, Sequence, Tuple

from lm19.tube_catalog import SearchTables

# ── module local constants ──
_RANK_TYPE_EXACT = 0
_RANK_TYPE_PREFIX = 1
_RANK_TYPE_ANYWHERE = 2
_RANK_NAME_EXACT = 3
_RANK_NAME_PREFIX = 4
_RANK_NAME_ANYWHERE = 5


class Searchable(Protocol):
    """What a searchable row offers: its own type and its other names."""

    @property
    def key(self) -> str: ...

    @property
    def names(self) -> Tuple[str, ...]: ...


@dataclass(frozen=True)
class Hit:
    """One row the query found: its position in the searched sequence,
    how well it matched, and the other name it was found by (``None``
    when its own type matched)."""

    index: int
    rank: int
    found_by: Optional[str]


def fold(text: str) -> str:
    """Width- and case-folded letters and digits of *text*."""
    normal = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in normal if ch.isalnum())


def _apply(text: str, table: Dict[str, str]) -> str:
    return "".join(table.get(ch, ch) for ch in text)


def spellings(text: str, tables: SearchTables) -> Tuple[str, ...]:
    """Every spelling *text* is found by (see the module docstring), the
    nearest to what was written first."""
    base = fold(text)
    keys = (base, _apply(base, tables.transliteration), _apply(base, tables.lookalike))
    return tuple(dict.fromkeys(key for key in keys if key))


def search_keys(text: str, tables: SearchTables) -> FrozenSet[str]:
    """The spellings of *text* as a set, for a match in any of them."""
    return frozenset(spellings(text, tables))


def _rank_of(query: FrozenSet[str], keys: FrozenSet[str], exact: int,
             prefix: int, anywhere: int) -> Optional[int]:
    best: Optional[int] = None
    for q in query:
        for k in keys:
            if q == k:
                rank = exact
            elif k.startswith(q):
                rank = prefix
            elif q in k:
                rank = anywhere
            else:
                continue
            best = rank if best is None else min(best, rank)
    return best


def match(row: Searchable, query: FrozenSet[str],
          tables: SearchTables) -> Optional[Tuple[int, Optional[str]]]:
    """(rank, found_by) of *row* for the query keys, ``None`` if missed."""
    own = _rank_of(query, search_keys(row.key, tables), _RANK_TYPE_EXACT,
                   _RANK_TYPE_PREFIX, _RANK_TYPE_ANYWHERE)
    if own is not None:
        return own, None
    best: Optional[Tuple[int, Optional[str]]] = None
    for name in row.names:
        rank = _rank_of(query, search_keys(name, tables), _RANK_NAME_EXACT,
                        _RANK_NAME_PREFIX, _RANK_NAME_ANYWHERE)
        if rank is not None and (best is None or rank < best[0]):
            best = (rank, name)
    return best


def search(rows: Sequence[Searchable], query: str,
           tables: SearchTables) -> List[Hit]:
    """The rows *query* finds, best first; an empty query finds every row
    in its own order."""
    keys = search_keys(query, tables)
    if not keys:
        return [Hit(i, _RANK_TYPE_EXACT, None) for i in range(len(rows))]
    hits = []
    for i, row in enumerate(rows):
        found = match(row, keys, tables)
        if found is not None:
            hits.append(Hit(i, found[0], found[1]))
    hits.sort(key=lambda h: (h.rank, h.index))
    return hits


def named_so(rows: Sequence[Searchable], name: str, tables: SearchTables) -> List[int]:
    """The positions of the rows *name* is a name of, in any spelling: those
    whose type it is or, where there is none, those it is another name of."""
    keys = search_keys(name, tables)
    return ([at for at, row in enumerate(rows) if keys & search_keys(row.key, tables)]
            or [at for at, row in enumerate(rows)
                if any(keys & search_keys(other, tables) for other in row.names)])


def is_type_hit(hit: Hit) -> bool:
    """True when the row was found by its own type, not another name."""
    return hit.found_by is None
