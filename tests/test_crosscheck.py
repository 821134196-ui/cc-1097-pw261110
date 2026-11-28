"""Encoding ↔ materialized cross-check.

Every compressed representation must decode to exactly the values the
materialized baseline produced from the same logical rows.  This is the
'proofread against a row-by-row implementation' requirement applied at the
encoding layer: it does not trust any encode/decode pair to agree, it measures
them against an independent materialisation.
"""

import random

import pytest

from vecstore import encoding as enc


def _materialize_via_reference(rows):
    """The reference decode: the logical rows themselves (already materialised)."""
    return list(rows)


@pytest.mark.parametrize("seed", range(30))
def test_decode_equals_reference_under_all_encodings(seed):
    rng = random.Random(seed)
    families = {
        "int": lambda: rng.randint(-500, 500),
        "float": lambda: round(rng.uniform(-10, 10), 3),
        "str": lambda: rng.choice(["red", "green", "blue", "amber", ""]),
        "bool": lambda: rng.choice([True, False]),
    }
    for kind, gen in families.items():
        rows = [None if rng.random() < 0.15 else gen() for _ in range(rng.randint(0, 300))]
        built = enc.build_column(rows, kind)
        decoded = built.decode().tolist()
        reference = _materialize_via_reference(rows)
        assert _same(decoded, reference), (kind, built.kind)


def _same(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not y:
                return False
        elif isinstance(y, float) and isinstance(x, float) and y != y:
            if x == x:           # both must be NaN
                return False
        elif type(x) is bool or type(y) is bool:
            if x is not y:
                return False
        elif x != y:
            return False
    return True


def test_compressed_size_beats_baseline_when_chosen():
    # when the builder prefers a compressed encoding it must actually be
    # smaller than the materialized baseline for the same data
    rows = ["a", "b", "c"] * 200
    baseline = enc.materialize(rows)
    built = enc.build_column(rows, "str")
    assert built.kind != "materialized"
    assert built.nbytes() < baseline.nbytes()


def test_materialized_used_when_no_gain():
    # incompressible-ish data: random wide ints with no repeats
    rng = random.Random(0)
    rows = [rng.getrandbits(62) * (1 if rng.random() < 0.5 else -1) for _ in range(300)]
    built = enc.build_column(rows, "int")
    assert built.kind in ("materialized", "for")
    if built.kind == "for":
        # if it *did* compress, the size must genuinely be below 8 bytes/row
        assert built.data_nbytes() < len(rows) * 8
