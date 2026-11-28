"""Predicates, and the rule that reduces them to set-membership tests.

A :class:`Predicate` is one comparison: a column, an operator, and a target
operand.  A :class:`SetRule` is a *derived* fact about a column: a Python
``set`` of the values that make the predicate true.  The crucial property for
this project is that a rule must be **exactly equivalent** over the column's
domain -- if it were only a superset (a filter, not a rule) the pre-filter
would change results.

The simplifier is intentionally small and conservative.  It handles the cases
where a rule is provable from the operand alone:

    col in  {a, b}          -> {a, b}
    col =   a               -> {a}
    col ==  {"a","b"}       -> {"a","b"}        (array element in operand)
    col contains-value v    -> values that contain v
    col not-in {a}          -> NOT derivable as a positive set over all values
                               unless the operand enumerates the domain, so
                               this stays a scan

and, when the predicate is an array containment, the *existential* form: a
row satisfies ``contains`` iff at least one of its elements is in the target
set, which is exactly what the segment sketch can pre-filter against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import dtypes, values


OPS = {
    "eq", "ne", "lt", "le", "gt", "ge",
    "in", "not_in",
    "contains", "contained_by", "overlaps", "is_null", "is_not_null",
}


@dataclass(frozen=True)
class ScalarLiteral:
    """A literal value operand: the only operands the set rule can use."""
    value: Any

    def __repr__(self):  # pragma: no cover
        return repr(self.value)


@dataclass(frozen=True)
class Predicate:
    column: str
    op: str
    operand: Any = None

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError(f"unknown operator {self.op!r}")

    def __repr__(self):  # pragma: no cover - debugging aid
        return f"{self.column} {self.op} {self.operand!r}"

    def literal_values(self):
        """The operand's values if it is a literal set/array, else ``None``."""
        return _iter_operand(self.operand)


@dataclass
class SetRule:
    """A derived exact set that determines whether a row satisfies a predicate.

    ``mode`` is:

    * ``"scalar"`` -- the row's scalar value must be a member of ``members``;
    * ``"element"`` -- the row is an array and *some* element must be a member
      of ``members`` (existential containment);
    * ``"all_elements"`` -- the row is an array and *every* element must be a
      member of ``members`` (``contained_by``).
    """

    members: frozenset
    mode: str = "scalar"
    source: str = ""
    #: unit hashes of ``members`` as uint64, computed once
    hashes: Any = field(default=None, compare=False, repr=False)

    def query_hashes(self):
        if self.hashes is None:
            self.hashes = values.hash64_many(self.members)
        return self.hashes


def is_array_column(dtype: str) -> bool:
    return dtype == dtypes.OBJECT


def derive_rule(pred: Predicate, column_dtype: str) -> SetRule | None:
    """Derive an exact set rule for ``pred``, or ``None`` if impossible.

    ``column_dtype`` decides how the operand is interpreted.  Element tests
    (``contains`` / ``overlaps`` / ``contained_by``) exist only for array
    columns; on a scalar column the reference treats the value as a
    one-element array, so they reduce to the scalar ``in`` rule but are left
    to the scan to keep the semantics in one place.  Scalar ``in``/``eq`` on an
    *array* column is not a set-membership test at all (array elements are
    unhashable lists), so no rule is derived.

    Only predicates whose truth depends purely on *which values the row
    contains* can be reduced to a finite set.  Ordering comparisons over an
    unbounded domain have no finite member set and are always left to the
    scan -- except over booleans, where the domain is tiny and enumerable.
    """
    op = pred.op
    operand = pred.operand
    is_array = is_array_column(column_dtype)

    if op in ("is_null", "is_not_null"):
        return None

    array_ops = ("contains", "overlaps", "contained_by")
    if is_array and op not in array_ops:
        return None
    if not is_array and op in array_ops:
        return None

    if op == "eq":
        if values.value_key(operand) is values.NEVER:
            return None
        return SetRule(frozenset([operand]), "scalar", source="eq")

    if op == "in":
        members = _iter_operand(operand)
        if members is None:
            return None
        frozen = frozenset(v for v in members if values.value_key(v) is not values.NEVER)
        return SetRule(frozen, "scalar", source="in")

    # ordering over an enumerable domain
    if op in ("lt", "le", "gt", "ge") and column_dtype == dtypes.BOOL:
        return _boolean_order_rule(op, operand)

    if op == "contains":
        members = _iter_operand(operand)
        if members is None:
            return None
        frozen = frozenset(v for v in members if values.value_key(v) is not values.NEVER)
        return SetRule(frozen, "element", source="contains")

    if op == "overlaps":
        members = _iter_operand(operand)
        if members is None:
            return None
        frozen = frozenset(v for v in members if values.value_key(v) is not values.NEVER)
        return SetRule(frozen, "element", source="overlaps")

    if op == "contained_by":
        members = _iter_operand(operand)
        if members is None:
            return None
        frozen = frozenset(v for v in members if values.value_key(v) is not values.NEVER)
        return SetRule(frozen, "all_elements", source="contained_by")

    return None


def _boolean_order_rule(op: str, operand):
    truth = {"lt": lambda v: v < operand, "le": lambda v: v <= operand,
             "gt": lambda v: v > operand, "ge": lambda v: v >= operand}[op]
    members = frozenset(b for b in (False, True) if truth(b))
    return SetRule(members, "scalar", source=f"bool_{op}")


class _Never:
    def __repr__(self):  # pragma: no cover
        return "<never>"


_NEVER = _Never()


def _freeze_or_none(value):
    if value is None:
        return None       # nulls never match
    key = values.value_key(value)
    if key is values.NEVER:
        return None
    return key


def _thaw(key):
    """Turn a frozen value-key back into the original value."""
    tag, payload = key
    if tag in ("bool", "int", "float", "str", "bytes", "seq"):
        return payload
    return payload


def _iter_operand(operand) -> list | None:
    """Normalise an ``in`` / ``contains`` operand to a list of literal values.

    Only *literal* operands (sets, lists, tuples, numpy arrays, scalars) can
    become a set rule.  A column reference or a subquery is left opaque: the
    store cannot know its values without evaluating it, so the rule is not
    derived and the scan stays exact.
    """
    if isinstance(operand, (ColumnRef, Predicate, Query)):
        return None
    if operand is None:
        return []
    if isinstance(operand, (set, frozenset, list, tuple)):
        return list(operand)
    try:
        import numpy as np
        if isinstance(operand, np.ndarray):
            return operand.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(operand, (bool, int, float, str, bytes)):
        return [operand]
    return None


@dataclass(frozen=True)
class ColumnRef:
    """A bare column reference used as an operand (an opaque, non-literal)."""
    name: str


class Query:
    """Marker base for subquery operands (opaque to the pre-filter)."""
    pass


def evaluate(pred: Predicate, row_value) -> bool:
    """Row-by-row reference semantics (used for validation).

    Non-literal operands (column references, subqueries) are not supported by
    this evaluator; such predicates are rejected before a scan is planned.
    """
    op = pred.op
    operand = pred.operand
    if op == "is_null":
        return row_value is None
    if op == "is_not_null":
        return row_value is not None
    if isinstance(operand, (ColumnRef, Predicate, Query)):
        raise ValueError(f"non-literal operand for {op!r} cannot be evaluated row-wise")
    if row_value is None:
        return False

    if op == "eq":
        return values.values_equal(row_value, operand)
    if op == "ne":
        return not values.values_equal(row_value, operand)
    if op == "lt":
        return _order(row_value, operand) < 0
    if op == "le":
        return _order(row_value, operand) <= 0
    if op == "gt":
        return _order(row_value, operand) > 0
    if op == "ge":
        return _order(row_value, operand) >= 0
    if op == "in":
        return any(values.values_equal(row_value, v) for v in (_iter_operand(operand) or []))
    if op == "not_in":
        return not any(values.values_equal(row_value, v)
                       for v in (_iter_operand(operand) or []))
    if op in ("contains", "overlaps"):
        targets = _iter_operand(operand) or []
        elements = row_value if isinstance(row_value, (list, tuple, set, frozenset)) else [row_value]
        return any(values.values_equal(e, t) for e in elements for t in targets
                   if e is not None)
    if op == "contained_by":
        targets = _iter_operand(operand) or []
        elements = row_value if isinstance(row_value, (list, tuple, set, frozenset)) else [row_value]
        return all(any(values.values_equal(e, t) for t in targets)
                   for e in elements if e is not None)
    raise ValueError(f"unknown operator {op!r}")


def _order(a, b) -> int:
    if type(a) is bool or type(b) is bool:
        a, b = bool(a), bool(b)
    try:
        if a < b:
            return -1
        if a > b:
            return 1
        return 0
    except TypeError:
        return 0


def referenced_columns(predicates) -> set:
    return {p.column for p in predicates}


def has_array_predicate(predicates, schema) -> bool:
    return any(is_array_column(schema.kind(p.column)) for p in predicates
               if p.column in schema)
