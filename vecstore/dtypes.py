"""Logical dtypes and value classification.

The store is deliberately permissive at its public edge: it accepts Python
lists, numpy arrays, ``None``s and mixed bags of scalars, and normalises them
to one of a small set of logical dtypes.  Having a single place that decides
"what kind of value is this?" keeps the encodings, the predicates and the
segment metadata in agreement -- which matters a great deal for the empty /
all-null / mixed-type edges the task calls out.
"""

from __future__ import annotations

import numpy as np

BOOL = "bool"
INT = "int"
FLOAT = "float"
STR = "str"
OBJECT = "object"          # anything else (or genuinely mixed)
EMPTY = "empty"            # no rows, or no non-null rows: dtype undecided

_ALIASES = {
    "bool": BOOL, "boolean": BOOL, "bool_": BOOL,
    "int": INT, "int8": INT, "int16": INT, "int32": INT, "int64": INT,
    "uint8": INT, "uint16": INT, "uint32": INT, "uint64": INT, "integer": INT,
    "float": FLOAT, "float16": FLOAT, "float32": FLOAT, "float64": FLOAT,
    "double": FLOAT, "real": FLOAT,
    "str": STR, "string": STR, "object": OBJECT, "text": STR,
}


def normalize_dtype(name) -> str:
    if name is None:
        return EMPTY
    key = str(name).lower()
    if key == EMPTY:
        return EMPTY
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"unknown dtype {name!r}")


def is_null(value) -> bool:
    return value is None


def classify(value) -> str:
    """The logical dtype of a single non-null value."""
    if isinstance(value, (bool, np.bool_)):
        return BOOL
    if isinstance(value, (int, np.integer)):
        return INT
    if isinstance(value, (float, np.floating)):
        return FLOAT
    if isinstance(value, str):
        return STR
    if isinstance(value, np.ndarray) and value.ndim == 1:
        return OBJECT
    return OBJECT


def infer(values) -> str:
    """Infer the logical dtype of a sequence of logical values.

    Rules, in order:
      * all null / empty           -> EMPTY
      * all non-null values agree  -> that dtype
      * ints + floats              -> FLOAT (lossless widening)
      * anything else mixed        -> OBJECT
    """
    seen = EMPTY
    for value in values:
        if value is None:
            continue
        kind = classify(value)
        if seen == EMPTY:
            seen = kind
        elif seen == kind:
            continue
        elif {seen, kind} == {INT, FLOAT}:
            seen = FLOAT
        else:
            return OBJECT
    return seen


def coerce(values, dtype: str):
    """Return a list of Python values coerced to ``dtype``.

    Raises ``ValueError`` when a non-null value cannot be represented without
    loss (an int column holding a string, say).  Nones always pass through.
    """
    dtype = normalize_dtype(dtype)
    out = []
    for value in values:
        if value is None:
            out.append(None)
            continue
        kind = classify(value)
        if dtype == EMPTY:
            out.append(value)
        elif dtype == OBJECT:
            out.append(value)
        elif dtype == STR:
            if kind == STR:
                out.append(value)
            else:
                out.append(str(value))
        elif dtype == BOOL:
            if kind == BOOL:
                out.append(bool(value))
            elif kind == INT and value in (0, 1):
                out.append(bool(value))
            else:
                raise ValueError(f"cannot coerce {value!r} to bool")
        elif dtype == INT:
            if kind == BOOL:
                out.append(int(value))
            elif kind == INT:
                out.append(int(value))
            elif kind == FLOAT and float(value).is_integer():
                out.append(int(value))
            else:
                raise ValueError(f"cannot coerce {value!r} to int")
        elif dtype == FLOAT:
            if kind in (BOOL, INT, FLOAT):
                out.append(float(value))
            else:
                raise ValueError(f"cannot coerce {value!r} to float")
        else:  # pragma: no cover - normalize_dtype guards this
            raise ValueError(f"unknown dtype {dtype!r}")
    return out


def kind_matches(dtype: str, value) -> bool:
    """Would ``value`` be a legal member of a column of logical ``dtype``?"""
    if dtype in (EMPTY, OBJECT):
        return True
    if value is None:
        return True
    kind = classify(value)
    if dtype == STR:
        return kind == STR
    if dtype == BOOL:
        return kind == BOOL or (kind == INT and value in (0, 1))
    if dtype == INT:
        return kind in (BOOL, INT) or (kind == FLOAT and float(value).is_integer())
    if dtype == FLOAT:
        return kind in (BOOL, INT, FLOAT)
    return True
