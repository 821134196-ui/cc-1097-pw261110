"""A row-at-a-time reference implementation.

This is the oracle: it decodes nothing, compresses nothing and knows nothing
about sketches or plans.  It walks every row of every page and evaluates every
predicate pointwise.  The vectorised engine must return exactly the same rows,
in the same order, for every query -- the test suite asserts that.
"""

from __future__ import annotations

from .predicate import Predicate, evaluate


def row_matches(row: dict, predicates) -> bool:
    return all(evaluate(p, row.get(p.column)) for p in predicates)


def scan_pointwise(table, predicates, decode=None) -> list:
    """Return the global row ids of every row satisfying all ``predicates``.

    ``decode`` optionally overrides how a column is materialised per segment
    (used by tests to read through a different representation).
    """
    matches = []
    for seg_index, segment in enumerate(table.segments):
        base = table.segment_offset(seg_index)
        columns = {}
        for name in {p.column for p in predicates}:
            if name not in segment.columns:
                columns[name] = [None] * segment.n
            elif decode is not None:
                columns[name] = decode(segment, name)
            else:
                columns[name] = segment.columns[name].decode()
        n = segment.n
        for local in range(n):
            row = {name: vals[local] for name, vals in columns.items()}
            if row_matches(row, predicates):
                matches.append(base + local)
    return matches


def evaluate_mask(rows: dict, predicates, n: int) -> list:
    """Boolean mask by explicit pointwise evaluation of a column dict."""
    out = [False] * n
    keys = [p.column for p in predicates]
    for i in range(n):
        row = {k: rows[k][i] for k in keys}
        out[i] = all(evaluate(p, row.get(p.column)) for p in predicates)
    return out


__all__ = ["scan_pointwise", "row_matches", "evaluate_mask", "Predicate"]
