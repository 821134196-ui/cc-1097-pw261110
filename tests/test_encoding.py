"""Encoding round-trips and size accounting."""

import math
import random

import numpy as np

from vecstore import encoding as enc, values


def roundtrip(rows, kind=None):
    col = enc.build_column(rows, kind)
    out = col.decode()
    assert len(out) == len(rows)
    for i, (want, got) in enumerate(zip(rows, out.tolist())):
        if want is None:
            assert got is None, (i, want, got)
        elif isinstance(want, float) and math.isnan(want):
            assert isinstance(got, float) and math.isnan(got)
        else:
            assert values.values_equal(got, want), (i, want, got)
    return col


def test_empty_column():
    col = roundtrip([], "int")
    assert col.n == 0
    assert col.nbytes() >= 0


def test_all_null_column():
    col = roundtrip([None] * 10, "str")
    assert col.n == 10
    assert col.decode().tolist() == [None] * 10


def test_single_value_constant():
    col = roundtrip([7] * 100, "int")
    assert col.kind == "constant"
    # constant stores one value plus a bitmap, never 100*8 bytes
    assert col.nbytes() < 100 * 8


def test_bool_bitpacked():
    rows = [True, False, True, True, False] * 40
    col = roundtrip(rows, "bool")
    assert col.kind == "bitpack_bool"
    # one bit per value plus the (absent) null bitmap -- nowhere near 1 byte
    assert col.nbytes() <= len(rows) // 8 + 8


def test_dictionary_strings():
    rows = ["red", "green", "blue", "red"] * 50
    col = roundtrip(rows, "str")
    assert col.kind == "dictionary"
    assert col.nbytes() < sum(len(s) + 4 for s in rows)


def test_dictionary_high_cardinality_falls_back():
    rows = [f"value-{i}" for i in range(500)]
    col = roundtrip(rows, "str")
    # a dictionary would not help; the baseline is retained
    assert col.kind == "materialized"


def test_ints_for_and_delta():
    seq = list(range(0, 500, 2))
    col = roundtrip(seq, "int")
    assert col.kind in ("delta", "for")
    assert col.nbytes() < 500 * 8


def test_ints_for_when_not_sorted():
    rows = [5, 3, 9, 1, 7, 2, 8, 0] * 20
    col = roundtrip(rows, "int")
    assert col.kind == "for"
    assert col.nbytes() < len(rows) * 8


def test_sparse_column():
    rows = [0] * 1000
    rows[17] = 5
    rows[500] = 9
    col = roundtrip(rows, "int")
    # either constant-ish (no) or sparse; either way far under baseline
    assert col.nbytes() < 1000 * 8


def test_floats_with_nulls():
    rows = [1.5, None, 2.5, None, 3.5] * 10
    roundtrip(rows, "float")


def test_strings_with_nulls():
    rows = ["a", None, "b", None, "a"] * 10
    roundtrip(rows, "str")


def test_unhashable_objects():
    rows = [{"x": 1}, {"x": 2}, None, {"x": 1}]
    col = enc.build_column(rows, "object")
    out = col.decode().tolist()
    assert out[2] is None


def test_sizes_never_negative_and_match_data():
    rng = random.Random(0)
    for kind, gen in [
        ("int", lambda: rng.randint(-1000, 1000)),
        ("float", lambda: rng.uniform(-1, 1)),
        ("str", lambda: rng.choice(["a", "bb", "ccc", "dddd"])),
        ("bool", lambda: rng.choice([True, False])),
    ]:
        rows = [None if rng.random() < 0.1 else gen() for _ in range(200)]
        col = enc.build_column(rows, kind)
        assert col.nbytes() >= len(col.nulls or b"")
        assert col.nbytes() == col.data_nbytes() + len(col.nulls or b"")


def test_bitpack_width_roundtrip():
    rng = np.random.default_rng(1)
    for bits in (1, 3, 8, 13, 32, 64):
        vals = rng.integers(0, (1 << bits) - 1 if bits < 64 else 2**63,
                            size=137, dtype=np.uint64)
        packed = enc._pack_width(vals, bits)
        back = enc._unpack_width(packed, bits, len(vals))
        assert np.array_equal(back, vals)


def test_masks_roundtrip():
    masks = [True, False, True, True, False, False, True, False, True]
    packed = enc.pack_masks(masks)
    assert enc.unpack_masks(packed, len(masks)).tolist() == masks
