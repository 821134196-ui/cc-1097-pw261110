"""Scan strategies: how one page is turned into a row mask.

Four strategies, all exact:

``scan_membership``
    Decode the driving column and test every row for membership of the rule's
    set, through a hash lookup.  This is the "scan vectors" path: the vector
    of values is read and compared against the rule *as a set*, without any
    per-row Python predicate call.

``probe_membership``
    Instead of reading every row, iterate the (small) rule set and consult the
    page's value index for the rows containing each member.  The work scales
    with ``|rule|`` rather than with the page, so it is the win when the rule
    is selective.

``verify``
    Evaluate the non-dominating predicates over the rows a driver mask left.
    Always exact; only ever applied to candidate rows.

``always_scan``
    Everything else (ordering comparisons, null tests, non-array scalars):
    decode every referenced column and evaluate the predicates directly.

The strategies are deliberately small and composable.  The executor
(:mod:`vecstore.execution`) decides which to use per page, and may switch as
statistics accumulate.
"""

from __future__ import annotations

import numpy as np

from . import values
from .predicate import SetRule, evaluate


# -- masks ---------------------------------------------------------------

def empty_mask(n: int) -> np.ndarray:
    return np.zeros(n, dtype=bool)


def all_mask(n: int) -> np.ndarray:
    return np.ones(n, dtype=bool)


def mask_positions(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(mask)


# -- set-membership scan -------------------------------------------------

def rule_hash_table(rule: SetRule):
    """``{hash64 : value_key}`` for the rule's members, built once."""
    table = {}
    for member in rule.members:
        table[values.hash64(member)] = values.value_key(member)
    return table


def scan_membership(driver_values, rule: SetRule, n: int) -> np.ndarray:
    """Rows whose values make the rule true, via hash lookup.

    For ``mode == "element"`` a row is true if *any* of its elements is a
    member; for ``"all_elements"`` if *every* element is; for ``"scalar"`` if
    the value itself is.
    """
    table = rule_hash_table(rule)
    mask = empty_mask(n)
    if rule.mode == "scalar":
        for i in range(n):
            v = driver_values[i]
            key = values.value_key(v)
            if key is values.NEVER:
                continue
            mask[i] = table.get(values.hash64(v)) == key
    elif rule.mode == "element":
        for i in range(n):
            row = driver_values[i]
            if row is None:
                continue
            elems = row if isinstance(row, (list, tuple, set, frozenset)) else (row,)
            hit = False
            for item in elems:
                key = values.value_key(item)
                if key is not values.NEVER and table.get(values.hash64(item)) == key:
                    hit = True
                    break
            mask[i] = hit
    elif rule.mode == "all_elements":
        for i in range(n):
            row = driver_values[i]
            if row is None:
                continue
            elems = row if isinstance(row, (list, tuple, set, frozenset)) else (row,)
            mask[i] = all(
                (lambda k: k is not values.NEVER and table.get(values.hash64(item)) == k)(
                    values.value_key(item))
                for item in elems
            )
    else:  # pragma: no cover - guarded by predicate.derive_rule
        raise ValueError(f"unknown rule mode {rule.mode!r}")
    return mask


# -- probe scan ----------------------------------------------------------

def probe_membership(index: dict, rule: SetRule, n: int) -> np.ndarray:
    """Rows found by probing the page index with the rule's members.

    Falls back to ``None`` when the index is missing so the caller can choose
    another strategy.
    """
    if index is None:
        return None
    mask = empty_mask(n)
    for member in rule.members:
        positions = index.get(values.value_key(member))
        if positions:
            mask[np.asarray(positions, dtype=np.int64)] = True
    if rule.mode == "all_elements":
        # a row satisfies contained_by only if *every* element is a member;
        # the index union over members can include rows with foreign elements,
        # so this must be confirmed by the verifier.
        return mask
    return mask


# -- verification --------------------------------------------------------

def verify_values(column_values, rows: np.ndarray, predicate) -> np.ndarray:
    """Evaluate ``predicate`` on the selected rows of a materialised column."""
    out = np.zeros(len(rows), dtype=bool)
    for j, pos in enumerate(rows):
        out[j] = evaluate(predicate, column_values[int(pos)])
    return out


def verify_pair(scalar_values, rows: np.ndarray, predicate, column_values=None) -> np.ndarray:
    out = np.zeros(len(rows), dtype=bool)
    for j, pos in enumerate(rows):
        value = column_values[int(pos)] if column_values is not None \
            else scalar_values[int(pos)]
        out[j] = evaluate(predicate, value)
    return out


# -- full scan -----------------------------------------------------------

def full_scan(columns: dict, predicates, n: int) -> np.ndarray:
    """Decode-and-evaluate every predicate over every row."""
    mask = all_mask(n)
    for i in range(n):
        keep = True
        for pred in predicates:
            if not evaluate(pred, columns[pred.column][i]):
                keep = False
                break
        mask[i] = keep
    return mask
