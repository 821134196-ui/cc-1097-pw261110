"""Segments: immutable pages with encodings and a fragment summary.

A *page* (segment) is the unit the executor visits.  It holds one
:class:`~vecstore.encoding.Encoding` per column and can build, on demand:

* a **fragment summary** over the elements of its array columns -- a positive
  membership structure (exact set for small pages, Bloom filter for large
  ones) that can *prove* a target array cannot intersect the page, so the page
  is skipped without decoding a row;
* a **batch-local value index** (value-key -> row positions) for a column,
  used by the probe strategy when a set rule is selective;
* **decoded columns**, the row-major vectors the scan strategies read.

Only the encoded pages exist up front.  The three derived structures are
working memory: building them is charged to the budget as both *spend* (bytes
materialised) and *residency* (bytes kept).  If the budget refuses, the
structure is simply not built and the executor falls back to a slower but
still exact path.  Nothing here can make a query return a wrong row.
"""

from __future__ import annotations

import numpy as np

from . import dtypes, encoding as enc, sketch as sk, values

#: bytes charged per decoded object-array slot (one pointer)
_OBJECT_SLOT = 8


def _is_array(value) -> bool:
    return isinstance(value, (list, tuple, set, frozenset))


def _elements(row):
    if row is None:
        return ()
    if _is_array(row):
        return row
    return (row,)


def decoded_nbytes(kind: str, arr) -> int:
    """Working-memory cost of a decoded column (row-major)."""
    n = len(arr)
    if kind == dtypes.OBJECT:
        extra = sum(len(_elements(row)) for row in arr)
        return _OBJECT_SLOT * n + _OBJECT_SLOT * extra
    if kind == dtypes.BOOL:
        return n
    return 8 * n


class Segment:
    """One immutable page of rows."""

    def __init__(self, segment_id: int, columns: dict, kinds: dict,
                 budget=None):
        self.id = segment_id
        self.columns = dict(columns)          # name -> Encoding
        self.kinds = dict(kinds)              # name -> logical dtype
        self.n = max((e.n for e in self.columns.values()), default=0)
        self.budget = budget

        self._decoded: dict = {}
        self._decoded_bytes = 0
        self._index: dict = {}
        self._index_bytes = 0
        self._summary: dict = {}       # frozenset(columns) -> Summary
        self._summary_bytes = 0

    # -- construction ---------------------------------------------------

    @classmethod
    def build(cls, segment_id: int, columns: dict, kinds: dict | None = None,
              budget=None) -> "Segment":
        encodings = {}
        inferred = {}
        for name, rows in columns.items():
            kind = (kinds or {}).get(name) or dtypes.infer(rows)
            if kind in (dtypes.EMPTY, None):
                encodings[name] = enc.build_column(rows, None)
                inferred[name] = dtypes.EMPTY
            else:
                encodings[name] = enc.build_column(rows, kind)
                inferred[name] = kind
        return cls(segment_id, encodings, inferred, budget)

    # -- sizes ----------------------------------------------------------

    def encoded_bytes(self) -> int:
        return sum(e.nbytes() for e in self.columns.values())

    def attach(self, budget) -> int:
        """Charge the encoded pages to ``budget``; returns bytes charged.

        Only the *encoded* representation is charged -- that is the data the
        table owns.  All derived working memory is charged separately, when
        and if the executor builds it.
        """
        self.budget = budget
        total = self.encoded_bytes()
        budget.acquire(total, reason=f"encoded segment {self.id}")
        return total

    def working_bytes(self) -> int:
        return self._decoded_bytes + self._index_bytes + self._summary_bytes

    # -- decoding -------------------------------------------------------

    def decode(self, name: str, budget=None) -> np.ndarray:
        """Decoded, row-major array for ``name`` (cached in working memory)."""
        arr = self._decoded.get(name)
        if arr is not None:
            return arr
        budget = budget if budget is not None else self.budget
        e = self.columns[name]
        arr = e.decode()
        kind = self.column_kind(name)
        cost = decoded_nbytes(kind, arr)
        if budget is not None:
            if not budget.fits(cost):
                # cannot cache it: decode, use it, and hand it back untracked
                budget.charge(cost, reason="decode")
                return arr
            budget.acquire(cost, reason=f"decode {self.id}.{name}")
            budget.charge(cost, reason="decode")
        self._decoded[name] = arr
        self._decoded_bytes += cost
        return arr

    def column_kind(self, name: str) -> str:
        return self.kinds.get(name, dtypes.OBJECT)

    # -- batch-local index ---------------------------------------------

    def index_for(self, name: str, budget=None):
        """``value_key -> positions`` for ``name``, or ``None`` if it does not
        fit.  For an array column the index is over element values and maps to
        every row containing that element (existential)."""
        if name in self._index:
            return self._index[name]
        budget = budget if budget is not None else self.budget
        data = self.decode(name, budget)
        index: dict = {}
        array = self.column_kind(name) == dtypes.OBJECT
        for pos, row in enumerate(data):
            elems = _elements(row) if array else ((row,) if row is not None else ())
            for item in elems:
                key = values.value_key(item)
                if key is values.NEVER:
                    continue
                bucket = index.get(key)
                if bucket is None:
                    index[key] = [pos]
                else:
                    bucket.append(pos)
        cost = 16 * len(index) + 4 * sum(len(v) for v in index.values())
        if budget is not None:
            budget.charge(cost, reason="index")
            if not budget.fits(cost):
                return None
            budget.acquire(cost, reason=f"index {self.id}.{name}")
        self._index[name] = index
        self._index_bytes += cost
        return index

    # -- fragment summary ----------------------------------------------

    def summary(self, names=None, budget=None):
        """Element summary over the array columns in ``names``.

        Built lazily and cached *per column set*: a summary over ``[a]`` and
        one over ``[a, b]`` are different facts, and reusing the wrong one can
        wrongly prove a page disjoint.  ``None`` when the page has no array
        columns in that set or the budget refuses the structure.
        """
        budget = budget if budget is not None else self.budget
        if names is None:
            names = [n for n, k in self.kinds.items() if k == dtypes.OBJECT]
        names = frozenset(n for n in names if self.kinds.get(n) == dtypes.OBJECT)
        if not names:
            return None
        cached = self._summary.get(names)
        if cached is not None:
            return cached
        hashes = []
        for name in names:
            for row in self.decode(name, budget):
                for item in _elements(row):
                    if item is not None:
                        hashes.append(values.hash64(item))
        uniq = np.unique(np.asarray(hashes, dtype=np.uint64)) if hashes \
            else np.empty(0, dtype=np.uint64)
        if budget is not None:
            allowance = min(budget.headroom(), max(1, self.n * 8))
        else:
            allowance = max(1, self.n * 8)
        summary = sk.Summary.build(uniq, allowance)
        cost = summary.nbytes()
        if budget is not None:
            budget.charge(cost, reason="summary")
            if not budget.fits(cost):
                return None
            budget.acquire(cost, reason=f"summary {self.id}")
        self._summary[names] = summary
        self._summary_bytes += cost
        return summary

    def may_contain(self, target_values, names=None, budget=None) -> bool:
        """Sound pre-filter: ``False`` proves no row can contain a target."""
        summary = self.summary(names, budget)
        if summary is None:
            return True
        target_hashes = values.hash64_many(
            [v for v in target_values if v is not None])
        return summary.may_hit(target_hashes)

    # -- housekeeping ---------------------------------------------------

    def release_caches(self, budget=None):
        """Drop derived working memory, returning it to the budget."""
        budget = budget if budget is not None else self.budget
        released = self.working_bytes()
        self._decoded.clear()
        self._index.clear()
        self._summary.clear()
        self._decoded_bytes = 0
        self._index_bytes = 0
        self._summary_bytes = 0
        if budget is not None:
            budget.release(released)

    def __repr__(self):  # pragma: no cover - debugging aid
        return (f"<Segment {self.id} n={self.n} cols={list(self.columns)} "
                f"encoded={self.encoded_bytes()}B>")
