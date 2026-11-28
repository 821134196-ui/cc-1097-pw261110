"""Value semantics: equality keys, hashing and encoded sizes.

Arrays are compared *by element value*, never by dictionary code, so two
batches with different dictionaries (or one dictionary and one materialised
batch) still agree.  Equality is type-strict: ``True``, ``1``, ``1.0`` and
``"1"`` are four different elements.  That is the only choice consistent with
the type-tagged hashes used by the sketches, and it makes the reference
implementation and the compressed scan say the same thing by construction.

Nulls never match, not even another null: a null array element is not a value
for containment purposes.  NaNs never match either, mirroring IEEE ``==``.
"""

from __future__ import annotations

import hashlib
import math
import struct

import numpy as np

MASK64 = (1 << 64) - 1

#: sentinel used for values that can never match anything
NEVER = object()


def value_key(value):
    """Hashable identity of one logical value, or :data:`NEVER`."""
    if value is None:
        return NEVER
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f):
            return NEVER
        return ("float", f)
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, (bytes, bytearray)):
        return ("bytes", bytes(value))
    if isinstance(value, (tuple, list)):
        return ("seq", tuple(value_key(v) for v in value))
    return ("obj", repr(value))


def freeze(value):
    """Hashable form of a value; unlike :func:`value_key` it keeps nulls
    and NaNs (two NaNs *are* the same stored value for encoding purposes)."""
    if value is None:
        return ("__null__",)
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return ("float", "nan") if math.isnan(f) else ("float", f)
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, (bytes, bytearray)):
        return ("bytes", bytes(value))
    if isinstance(value, (tuple, list)):
        return ("seq", tuple(freeze(v) for v in value))
    return ("obj", repr(value))


def values_equal(a, b) -> bool:
    ka, kb = value_key(a), value_key(b)
    return ka is not NEVER and kb is not NEVER and ka == kb


def hash64(value) -> int:
    """Deterministic, type-tagged 64-bit hash of one logical value."""
    key = value_key(value)
    if key is NEVER:
        return 0
    tag, payload = key
    if tag == "bool":
        raw = b"\x01" + (b"\x01" if payload else b"\x00")
    elif tag == "int":
        n = int(payload)
        try:
            raw = b"\x02" + n.to_bytes(9, "little", signed=True)
        except OverflowError:  # pragma: no cover - astronomically large ints
            raw = b"\x02" + repr(n).encode()
    elif tag == "float":
        raw = b"\x03" + float(payload).hex().encode()
    elif tag == "str":
        raw = b"\x04" + payload.encode("utf-8")
    elif tag == "bytes":
        raw = b"\x05" + payload
    else:
        raw = b"\x06" + repr(payload).encode()
    digest = hashlib.blake2b(raw, digest_size=8, person=b"vecstore").digest()
    return int.from_bytes(digest, "little")


def hash64_many(values) -> np.ndarray:
    return np.fromiter((hash64(v) for v in values), dtype=np.uint64,
                       count=len(values))


def value_nbytes(value) -> int:
    """Encoded size of one non-null value in a serialized buffer."""
    if value is None:
        return 0
    if isinstance(value, (bool, np.bool_)):
        return 1
    if isinstance(value, (int, np.integer)):
        return 8
    if isinstance(value, (float, np.floating)):
        return 8
    if isinstance(value, str):
        return 1 + len(value.encode("utf-8"))
    if isinstance(value, (bytes, bytearray)):
        return 1 + len(value)
    if isinstance(value, (tuple, list)):
        return sum(value_nbytes(v) for v in value)
    return 1 + len(repr(value).encode())


def serialize_value(value) -> bytes:
    """Type-tagged byte encoding; length is exactly :func:`value_nbytes`."""
    if isinstance(value, (bool, np.bool_)):
        return b"\x01" + (b"\x01" if value else b"\x00")
    if isinstance(value, (int, np.integer)):
        try:
            return b"\x02" + int(value).to_bytes(8, "little", signed=True)
        except OverflowError:  # pragma: no cover
            raw = repr(int(value)).encode()
            return b"\x07" + struct.pack("<I", len(raw)) + raw
    if isinstance(value, (float, np.floating)):
        return b"\x03" + struct.pack("<d", float(value))
    if isinstance(value, str):
        raw = value.encode("utf-8")
        return b"\x04" + struct.pack("<I", len(raw)) + raw
    if isinstance(value, (bytes, bytearray)):
        return b"\x05" + struct.pack("<I", len(bytes(value))) + bytes(value)
    raw = repr(value).encode("utf-8")
    return b"\x06" + struct.pack("<I", len(raw)) + raw
