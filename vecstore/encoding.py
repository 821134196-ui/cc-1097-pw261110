"""Physical encodings for columns.

A logical column is a sequence of values drawn from :mod:`vecstore.dtypes`:
``None``, bool, int, float or str.  Encodings split that into

* a *data buffer* holding only the non-null values, packed by rank, and
* a *validity bitmap* holding one bit per row.

Decoding scatters the buffer back into row order and re-inserts ``None``.

Two properties matter for the rest of the system:

1. ``nbytes()`` is the exact serialized size of the representation.  The
   memory budget charges that number and the compression decision compares
   against it, so there is no hidden Python-object overhead inflating a
   "compressed" column back to full size on paper.
2. ``decode()`` is the ground truth.  Every compressed representation has a
   decode, and the tests check it against a row-by-row reference; the engine
   itself never needs to trust an encoding it cannot decode.

Equality is by *value*, so dictionaries need not agree across segments.
"""

from __future__ import annotations

import struct

import numpy as np

from . import dtypes, values

_BOOL_ITEM = 1
_INT_ITEM = 8
_FLOAT_ITEM = 8


# -- shared helpers ------------------------------------------------------

def _packed_bits_count(n: int) -> int:
    return (n + 7) // 8


def _bits_for(span: int) -> int:
    """Bits needed to represent every integer in ``[0, span]``."""
    if span <= 0:
        return 1
    return int(span).bit_length()


def pack_masks(masks) -> bytes:
    masks = np.asarray(masks, dtype=bool)
    return np.packbits(masks, bitorder="little").tobytes()


def unpack_masks(packed: bytes | None, n: int) -> np.ndarray:
    if not packed:
        return np.ones(n, dtype=bool)
    raw = np.frombuffer(packed, dtype=np.uint8)
    return np.unpackbits(raw, count=n, bitorder="little").astype(bool)


def _pack_width(values_arr: np.ndarray, bits: int) -> bytes:
    """Pack unsigned ints (already narrowed) into a fixed bit width.

    The result is little-endian LSB-first across the flattened bit stream, so
    ``_unpack_width`` round-trips exactly.
    """
    if len(values_arr) == 0:
        return b""
    arr = np.asarray(values_arr, dtype=np.uint64)
    offsets = np.arange(bits, dtype=np.uint64)
    bit_mat = ((arr[:, None] >> offsets[None, :]) & np.uint64(1)).astype(np.uint8)
    return np.packbits(bit_mat.reshape(-1), bitorder="little").tobytes()


def _unpack_width(packed: bytes, bits: int, n: int) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.uint64)
    raw = np.frombuffer(packed, dtype=np.uint8)
    flat = np.unpackbits(raw, count=n * bits, bitorder="little")
    mat = flat.reshape(n, bits).astype(np.uint64)
    weights = (np.uint64(1) << np.arange(bits, dtype=np.uint64))[None, :]
    return np.bitwise_or.reduce(mat * weights, axis=1)


def _fill_object(out: np.ndarray, positions: np.ndarray, data) -> None:
    """Assign values into an object array one slot at a time.

    ``out[positions] = data`` would let numpy interpret a buffer of equal-length
    sequences as a 2-D array; assigning per slot keeps each value atomic, which
    is what an array column needs.
    """
    if isinstance(data, np.ndarray):
        data = data.tolist()
    for slot, value in zip(positions.tolist(), data):
        out[slot] = value


class Encoding:
    """Base class holding the validity bitmap shared by all encodings."""

    #: True for the compressed representations a compression decision could
    #: adopt.  ``Materialized`` is the uncompressed baseline.
    compressible = False
    kind = "materialized"

    n: int
    nulls: bytes | None
    null_count: int
    #: logical dtype of the stored values (``dtypes.*``)
    logical_kind: str = dtypes.OBJECT

    # -- sizes ----------------------------------------------------------

    def data_nbytes(self) -> int:
        raise NotImplementedError

    def nbytes(self) -> int:
        return self.data_nbytes() + len(self.nulls or b"")

    def _data_count(self) -> int:
        return self.n - self.null_count

    # -- decoding -------------------------------------------------------

    def _decode_data(self):
        """Return ``(values, dtype)`` for the non-null rows, in order."""
        raise NotImplementedError

    def decode(self) -> np.ndarray:
        data, buffer_kind = self._decode_data()
        if buffer_kind == "list":
            out = np.empty(self.n, dtype=object)
            if self.null_count:
                valid = ~unpack_masks(self.nulls, self.n)
                _fill_object(out, np.flatnonzero(valid), data)
                out[~valid] = None
            else:
                _fill_object(out, np.arange(self.n), data)
            return out
        if self.null_count:
            valid = ~unpack_masks(self.nulls, self.n)
            out = np.empty(self.n, dtype=object)
            out[valid] = data
            out[~valid] = None
            return out
        return data

    def __repr__(self):  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} n={self.n} nulls={self.null_count}>"


# -- materialized --------------------------------------------------------

class Materialized(Encoding):
    """The uncompressed baseline: one typed value per non-null row."""

    kind = "materialized"
    compressible = False

    def __init__(self, data, kind: str, n: int, nulls, null_count: int):
        self._data = data
        self._kind = kind
        self.logical_kind = kind
        self.n = n
        self.nulls = nulls
        self.null_count = null_count

    def data_nbytes(self) -> int:
        if self._kind in ("str", "object"):
            # charged as the serialized blob, not as pointer slots
            return sum(values.value_nbytes(v) + 4 for v in self._data)
        return np.asarray(self._data).nbytes

    def _decode_data(self):
        if isinstance(self._data, np.ndarray):
            return self._data.copy(), _buffer_kind(self._kind)
        return list(self._data), "list"


# -- constant ------------------------------------------------------------

class Constant(Encoding):
    """Every non-null row holds the same value; only the bitmap is stored."""

    kind = "constant"
    compressible = True

    def __init__(self, value, kind: str, n: int, nulls, null_count: int):
        self.value = value
        self._kind = kind
        self.logical_kind = kind
        self.n = n
        self.nulls = nulls
        self.null_count = null_count

    def data_nbytes(self) -> int:
        return 1 + values.value_nbytes(self.value) if self.value is not None else 0

    def _decode_data(self):
        count = self._data_count()
        return repeat_value(self.value, self._kind, count), _buffer_kind(self._kind)


def repeat_value(value, kind: str, count: int):
    if kind in ("str", "object", "empty"):
        return [value] * count
    if kind == "bool":
        return np.full(count, bool(value), dtype=bool)
    if kind == "int":
        return np.full(count, int(value), dtype=np.int64)
    return np.full(count, float(value), dtype=np.float64)


def _buffer_kind(kind: str) -> str:
    """Map a logical dtype to the kind of the decoded data buffer."""
    return "list" if kind in ("str", "object", "empty") else kind


# -- bit-packed booleans -------------------------------------------------

class PackedBools(Encoding):
    kind = "bitpack_bool"
    compressible = True

    def __init__(self, packed: bytes, n: int, nulls, null_count: int):
        self.packed = packed
        self.logical_kind = dtypes.BOOL
        self.n = n
        self.nulls = nulls
        self.null_count = null_count

    @classmethod
    def build(cls, data, n, nulls, null_count):
        arr = np.asarray(data, dtype=bool)
        return cls(pack_masks(arr) if len(arr) else b"", n, nulls, null_count)

    def data_nbytes(self) -> int:
        return len(self.packed)

    def _decode_data(self):
        count = self._data_count()
        if count == 0:
            return np.empty(0, dtype=bool), "bool"
        raw = np.frombuffer(self.packed, dtype=np.uint8)
        return np.unpackbits(raw, count=count, bitorder="little").astype(bool), "bool"


# -- dictionary ----------------------------------------------------------

class Dictionary(Encoding):
    """Low-cardinality values stored as integer codes.

    Two segments may use *different* dictionaries; comparisons always decode
    to values first, so that never affects correctness.
    """

    kind = "dictionary"
    compressible = True

    def __init__(self, codes: np.ndarray, dictionary: list, value_kind: str,
                 n: int, nulls, null_count: int):
        self.codes = codes
        self.dictionary = list(dictionary)
        self._value_kind = value_kind
        self.logical_kind = value_kind
        self.n = n
        self.nulls = nulls
        self.null_count = null_count
        self._blob = _serialize_dictionary(self.dictionary)

    @staticmethod
    def code_dtype(cardinality: int) -> np.dtype:
        if cardinality <= 0xFF:
            return np.dtype(np.uint8)
        if cardinality <= 0xFFFF:
            return np.dtype(np.uint16)
        return np.dtype(np.uint32)

    @classmethod
    def build(cls, data, value_kind: str, n, nulls, null_count):
        index: dict = {}
        dictionary: list = []
        codes = np.empty(len(data), dtype=np.int64)
        for i, value in enumerate(data):
            key = values.freeze(value)
            code = index.get(key)
            if code is None:
                code = len(dictionary)
                index[key] = code
                dictionary.append(value)
            codes[i] = code
        codes = codes.astype(cls.code_dtype(len(dictionary)))
        return cls(codes, dictionary, value_kind, n, nulls, null_count)

    def data_nbytes(self) -> int:
        return self.codes.nbytes + len(self._blob)

    def _decode_data(self):
        count = self._data_count()
        if self._value_kind in ("object", "empty"):
            out = [None] * count
            for i, code in enumerate(self.codes.tolist()):
                out[i] = self.dictionary[code]
            return out, "list"
        if count == 0:
            return _empty_for(self._value_kind), _buffer_kind(self._value_kind)
        lookup = _decode_lookup(self.dictionary, self._value_kind)
        return lookup[self.codes.astype(np.int64)], _buffer_kind(self._value_kind)


def _decode_lookup(dictionary: list, kind: str):
    if kind == "str":
        lookup = np.empty(len(dictionary), dtype=object)
        lookup[:] = dictionary
        return lookup
    if kind == "bool":
        return np.asarray(dictionary, dtype=bool)
    if kind == "int":
        return np.asarray(dictionary, dtype=np.int64)
    if kind == "float":
        return np.asarray(dictionary, dtype=np.float64)
    lookup = np.empty(len(dictionary), dtype=object)
    lookup[:] = dictionary
    return lookup


def _empty_for(kind: str):
    if kind in ("str", "object", "empty"):
        return []
    if kind == "bool":
        return np.empty(0, dtype=bool)
    if kind == "int":
        return np.empty(0, dtype=np.int64)
    return np.empty(0, dtype=np.float64)


def _serialize_dictionary(dictionary: list) -> bytes:
    out = bytearray(struct.pack("<I", len(dictionary)))
    for value in dictionary:
        raw = values.serialize_value(value)
        out += struct.pack("<I", len(raw))
        out += raw
    return bytes(out)


# -- frame-of-reference --------------------------------------------------

class ForEncoding(Encoding):
    """Subtract a base and bit-pack the offsets into ``bits`` per row.

    Only chosen when the value range is far narrower than the 8-byte type
    width; it is the classic win for bounded integers.
    """

    kind = "for"
    compressible = True

    def __init__(self, base: int, bits: int, packed: bytes, n, nulls,
                 null_count: int):
        self.base = base
        self.bits = bits
        self.packed = packed
        self.logical_kind = dtypes.INT
        self.n = n
        self.nulls = nulls
        self.null_count = null_count

    @classmethod
    def build(cls, data, n, nulls, null_count):
        arr = np.asarray(data, dtype=np.int64)
        if len(arr) == 0:
            return cls(0, 1, b"", n, nulls, null_count)
        base = int(arr.min())
        offs = (arr - base).astype(np.uint64)
        bits = max(1, int(offs.max()).bit_length())
        return cls(base, bits, _pack_width(offs, bits), n, nulls, null_count)

    def data_nbytes(self) -> int:
        return struct.calcsize("<qB") + len(self.packed)

    def _decode_data(self):
        count = self._data_count()
        if count == 0:
            return np.empty(0, dtype=np.int64), "int"
        offs = _unpack_width(self.packed, self.bits, count).astype(np.int64)
        return (offs + self.base).astype(np.int64), "int"

# -- delta ---------------------------------------------------------------

class Delta(Encoding):
    """First value plus bit-packed consecutive differences.

    Chosen for sorted or slowly changing integer columns; the diffs are
    non-negative and usually tiny, so this beats frame-of-reference on order
    keys and timestamps.
    """

    kind = "delta"
    compressible = True

    def __init__(self, base: int, bits: int, packed: bytes, n, nulls,
                 null_count: int):
        self.base = base
        self.bits = bits
        self.packed = packed
        self.logical_kind = dtypes.INT
        self.n = n
        self.nulls = nulls
        self.null_count = null_count

    @classmethod
    def build(cls, data, n, nulls, null_count):
        arr = np.asarray(data, dtype=np.int64)
        if len(arr) == 0:
            return cls(0, 1, b"", n, nulls, null_count)
        diffs = np.diff(arr)
        if len(diffs) and int(diffs.min()) < 0:
            raise ValueError("delta encoding requires non-decreasing data")
        bits = max(1, int(diffs.max()).bit_length()) if len(diffs) else 1
        return cls(int(arr[0]), bits, _pack_width(diffs.astype(np.uint64), bits),
                   n, nulls, null_count)

    def data_nbytes(self) -> int:
        return struct.calcsize("<qB") + len(self.packed)

    def _decode_data(self):
        count = self._data_count()
        if count == 0:
            return np.empty(0, dtype=np.int64), "int"
        diffs = _unpack_width(self.packed, self.bits, count - 1).astype(np.int64)
        out = np.empty(count, dtype=np.int64)
        out[0] = self.base
        if count > 1:
            out[1:] = self.base + np.cumsum(diffs)
        return out, "int"


# -- sparse --------------------------------------------------------------

class Sparse(Encoding):
    """One dominant default value plus a sorted list of exceptions."""

    kind = "sparse"
    compressible = True

    def __init__(self, default, kind: str, positions: np.ndarray,
                 exception_values, n, nulls, null_count: int):
        self.default = default
        self._value_kind = kind
        self.logical_kind = kind
        self.positions = positions
        self.exception_values = exception_values
        self.n = n
        self.nulls = nulls
        self.null_count = null_count

    @classmethod
    def build(cls, data, value_kind: str, n, nulls, null_count):
        counts: dict = {}
        for value in data:
            key = values.freeze(value)
            counts[key] = counts.get(key, 0) + 1
        default = None
        if counts:
            default_key = max(counts, key=counts.get)
            default = next(v for v in data if values.freeze(v) == default_key)
        positions = [i for i, v in enumerate(data)
                     if values.freeze(v) != values.freeze(default)]
        positions = np.asarray(positions, dtype=np.uint32)
        exceptions = [data[i] for i in positions.tolist()]
        return cls(default, value_kind, positions, exceptions, n, nulls, null_count)

    def data_nbytes(self) -> int:
        # the default value itself, then the exception positions/values
        return (values.value_nbytes(self.default) + 4
                + self.positions.nbytes
                + sum(values.value_nbytes(v) + 4 for v in self.exception_values))

    def _decode_data(self):
        count = self._data_count()
        data, kind = _materialize_exceptions(
            self.exception_values, self.positions, self.default,
            self._value_kind, count)
        return data, _buffer_kind(kind)


def _materialize_exceptions(exceptions, positions, default, kind, count):
    if kind in ("str", "object", "empty"):
        out = [default] * count
        for pos, value in zip(positions.tolist(), exceptions):
            out[int(pos)] = value
        return out, kind
    dtype = {"bool": bool, "int": np.int64, "float": np.float64}[kind]
    out = np.full(count, default, dtype=dtype)
    if len(positions):
        out[positions.astype(np.int64)] = np.asarray(exceptions, dtype=dtype)
    return out, kind


# -- construction / policy ----------------------------------------------

#: encodings that may be chosen, in tie-break preference order
_CANDIDATES = ("constant", "bitpack_bool", "delta", "for", "dictionary", "sparse")


def materialized_bytes(data, kind: str) -> int:
    """Serialized size of the uncompressed representation of ``data``."""
    if kind == "str":
        return sum(len(s.encode("utf-8")) + 4 for s in data)
    return len(data) * {"bool": _BOOL_ITEM, "int": _INT_ITEM,
                        "float": _FLOAT_ITEM}[kind]


def candidate_encodings(data, kind: str, n: int, nulls, null_count: int):
    """Yield ``(rank, encoding)`` for each encoding that applies to ``data``.

    ``rank`` orders ties so the more useful representation wins when two cost
    the same (dictionary over sparse, say).
    """
    data = list(data)
    count = len(data)
    if count == 0:
        return

    # every value identical
    if all(values.freeze(v) == values.freeze(data[0]) for v in data):
        yield 0, Constant(data[0], kind, n, nulls, null_count)

    if kind == "bool":
        yield 1, PackedBools.build(data, n, nulls, null_count)

    if kind == "int" and count:
        arr = np.asarray(data, dtype=np.int64)
        # delta only when non-decreasing
        if count > 1 and bool(np.all(np.diff(arr) >= 0)):
            try:
                yield 2, Delta.build(data, n, nulls, null_count)
            except ValueError:
                pass
        yield 3, ForEncoding.build(data, n, nulls, null_count)

    # dictionary for anything reasonably low-cardinality
    if count:
        distinct = len({values.freeze(v) for v in data})
        if distinct * 2 <= count + 1 and distinct <= (1 << 20):
            yield 4, Dictionary.build(data, kind, n, nulls, null_count)
        if distinct < count:
            yield 5, Sparse.build(data, kind, n, nulls, null_count)


def _same_kind(data) -> bool:
    kinds = {dtypes.classify(v) for v in data}
    return len(kinds) <= 1


def build_column(rows, kind: str | None = None):
    """Build the smallest encoding for ``rows`` (including materialized).

    Returns an :class:`Encoding`.  When no compressed encoding is smaller
    than the materialized baseline, the baseline is returned and the caller
    should treat the segment as uncompressed.
    """
    rows = list(rows)
    n = len(rows)
    kind = dtypes.infer(rows) if kind is None else kind
    if kind in (dtypes.EMPTY, dtypes.OBJECT) or kind is None:
        return _build_object(rows, kind)
    masks = np.fromiter((v is None for v in rows), dtype=bool, count=n)
    null_count = int(masks.sum())
    nulls = pack_masks(masks) if int(masks.any()) else b""
    data = [v for v in rows if v is not None]

    best = _make_materialized(data, kind, n, nulls, null_count)
    best_size = best.nbytes()
    for _, enc in candidate_encodings(data, kind, n, nulls, null_count):
        size = enc.nbytes()
        if size < best_size:
            best, best_size = enc, size
    return best


def _build_object(rows, kind) -> Materialized:
    """All-null or heterogeneous column: nothing beats the baseline."""
    n = len(rows)
    masks = np.fromiter((v is None for v in rows), dtype=bool, count=n)
    nulls = pack_masks(masks) if int(masks.any()) else b""
    data = [v for v in rows if v is not None]
    return _make_materialized(data, "object", n, nulls, int(masks.sum()))


def _make_materialized(data, kind: str, n, nulls, null_count) -> Materialized:
    if kind in ("str", "object", "empty"):
        # a Python list, so a decode is always a flat object array even when
        # the values are themselves sequences (an array column)
        payload = list(data)
    elif kind == "bool":
        payload = np.asarray(data, dtype=bool)
    elif kind == "int":
        payload = np.asarray(data, dtype=np.int64)
    elif kind == "float":
        payload = np.asarray(data, dtype=np.float64)
    else:
        payload = list(data)
    return Materialized(payload, kind, n, nulls, null_count)


def materialize(rows) -> Materialized:
    """Force the baseline representation (used to compare against decoding)."""
    rows = list(rows)
    n = len(rows)
    kind = dtypes.infer(rows)
    masks = np.fromiter((v is None for v in rows), dtype=bool, count=n)
    nulls = pack_masks(masks) if int(masks.any()) else b""
    data = [v for v in rows if v is not None]
    if kind == dtypes.EMPTY:
        kind = "empty"
    return _make_materialized(data, kind, n, nulls, int(masks.sum()))
