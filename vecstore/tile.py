"""Re-encoding a page column into a vector-scan tile.

The compressed pages are good for storage but a per-row Python loop over
decoded values is the slow way to evaluate a set rule.  A tile re-encodes the
driving column *for the duration of one page* into

* ``codes``  -- one integer per scalar row, or one per array element,
* ``offsets`` -- ``n+1`` boundaries into ``codes`` for array columns,
* ``keys``   -- the page-local value key of each distinct code.

Then membership of a literal rule is a single numpy gather: compute a boolean
per distinct code (exact, by value-key equality -- no hash collisions in the
decision), and index it with ``codes``.  Array rows reduce their element hits
with ``np.logical_or.at`` (any) or a per-row count (all).

Building a tile costs work and memory, which is exactly the "re-encode
expenditure" the caller records.  When the budget cannot hold a tile the
caller falls back to the pointwise path; a tile is an optimisation, never a
correctness dependency.
"""

from __future__ import annotations

import numpy as np

from . import dtypes, values


class Tile:
    """A page-local integer encoding of one column, built for vector scans."""

    def __init__(self, codes: np.ndarray, offsets: np.ndarray, keys: list,
                 is_array: bool, null_rows: np.ndarray | None = None):
        self.codes = codes                 # int32 codes of values / elements
        self.offsets = offsets             # len n+1 (array) or empty (scalar)
        self.keys = keys                   # list[value_key] per code
        self.is_array = is_array
        self.null_rows = null_rows         # bool per row; None when scalar

    def nbytes(self) -> int:
        return (self.codes.nbytes + self.offsets.nbytes
                + sum(8 for _ in self.keys)
                + (self.null_rows.nbytes if self.null_rows is not None else 0))

    def n_rows(self) -> int:
        return (len(self.offsets) - 1) if self.is_array else len(self.codes)


def build_tile(rows, kind: str) -> Tile:
    """Re-encode ``rows`` into a :class:`Tile`.  ``rows`` is already decoded."""
    is_array = kind == dtypes.OBJECT
    index: dict = {}
    keys: list = []
    codes: list = []

    if not is_array:
        n = len(rows)
        for row in rows:
            key = values.value_key(row)     # NEVER for null / NaN
            if key is values.NEVER:
                codes.append(-1)
                continue
            code = index.get(key)
            if code is None:
                code = len(keys)
                index[key] = code
                keys.append(key)
            codes.append(code)
        return Tile(np.asarray(codes, dtype=np.int32),
                    np.empty(0, dtype=np.int64), keys, False)

    # array column: one code per non-null element, offsets per row
    n = len(rows)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    null_rows = np.zeros(n, dtype=bool)
    for i, row in enumerate(rows):
        if row is None:
            null_rows[i] = True
            offsets[i + 1] = offsets[i]
            continue
        elems = row if isinstance(row, (list, tuple, set, frozenset)) else (row,)
        for elem in elems:
            key = values.value_key(elem)
            if key is values.NEVER:         # nulls inside arrays are ignored
                continue
            code = index.get(key)
            if code is None:
                code = len(keys)
                index[key] = code
                keys.append(key)
            codes.append(code)
        offsets[i + 1] = len(codes)
    return Tile(np.asarray(codes, dtype=np.int32), offsets, keys, True, null_rows)


def membership_mask(tile: Tile, rule_keys: frozenset, mode: str) -> np.ndarray:
    """Vectorised exact membership mask for a literal rule.

    ``rule_keys`` is the set of ``values.value_key`` of the rule members.
    """
    n = tile.n_rows()
    if len(tile.keys) == 0:
        if tile.is_array and mode == "all_elements":
            # empty pages: contained_by is vacuously true for non-null rows
            return ~tile.null_rows if tile.null_rows is not None else np.ones(n, bool)
        return np.zeros(n, dtype=bool)

    code_hit = np.fromiter((k in rule_keys for k in tile.keys),
                           dtype=bool, count=len(tile.keys))

    if not tile.is_array:
        hit = code_hit[tile.codes] if len(tile.codes) else np.zeros(0, bool)
        if mode == "scalar":
            return hit
        # a scalar tested against an element rule: treat the value as a
        # one-element array (consistent with the reference evaluator)
        if mode == "element":
            return hit
        if mode == "all_elements":
            return hit
        raise ValueError(f"unknown rule mode {mode!r}")

    if len(tile.codes):
        elem_hit = code_hit[tile.codes]
    else:
        elem_hit = np.zeros(0, dtype=bool)

    if mode == "element":
        out = np.zeros(n, dtype=bool)
        if len(tile.codes):
            owners = np.repeat(np.arange(n, dtype=np.int64), np.diff(tile.offsets))
            np.logical_or.at(out, owners, elem_hit)
        if tile.null_rows is not None:
            out &= ~tile.null_rows
        return out

    if mode == "all_elements":
        counts = np.diff(tile.offsets)
        hits = np.zeros(n, dtype=np.int64)
        if len(tile.codes):
            owners = np.repeat(np.arange(n, dtype=np.int64), counts)
            np.add.at(hits, owners, elem_hit.astype(np.int64))
        out = hits == counts                    # vacuous truth for empty rows
        if tile.null_rows is not None:
            out &= ~tile.null_rows
        return out

    raise ValueError(f"unknown rule mode {mode!r}")


def rule_key_set(rule) -> frozenset:
    return frozenset(values.value_key(m) for m in rule.members
                     if values.value_key(m) is not values.NEVER)
