"""Randomised property test: the engine must match the reference always."""

import random

import pytest

from vecstore import Budget, Predicate, Table, run_query
from vecstore.reference import scan_pointwise

VOCAB = ["a", "b", "c", "", "d", "e", "f"]


def random_array(rng):
    r = rng.random()
    if r < 0.08:
        return None
    if r < 0.16:
        return []
    return [rng.choice(VOCAB) for _ in range(rng.randint(0, 4))]


def random_scalar(rng):
    r = rng.random()
    if r < 0.1:
        return None
    if r < 0.5:
        return rng.choice(VOCAB)
    if r < 0.8:
        return rng.randint(0, 20)
    return round(rng.uniform(0, 10), 2)


def random_predicate(rng, columns):
    col = rng.choice(columns)
    if any(isinstance(v, list) or v is None for v in []):
        pass
    op = rng.choice(["in", "contains", "contained_by", "overlaps", "eq", "lt"])
    if op in ("in", "contains", "overlaps", "contained_by"):
        target = rng.sample(VOCAB, rng.randint(0, 3))
        return Predicate(col, op, target)
    if op == "eq":
        return Predicate(col, "eq", rng.choice(VOCAB))
    return Predicate(col, "lt", rng.choice(VOCAB))


@pytest.mark.parametrize("seed", list(range(40)))
def test_random_tables_match_reference(seed):
    rng = random.Random(seed)
    n = rng.randint(0, 200)
    page = rng.randint(1, 32)
    array_col = [random_array(rng) for _ in range(n)]
    scalar_col = [random_scalar(rng) for _ in range(n)]
    budget = Budget(1 << 22)
    t = Table(segment_size=page, budget=budget)
    kinds = {"arr": "object", "sc": "object"}
    t.add_batch({"arr": array_col, "sc": scalar_col}, kinds=kinds)
    # a second batch with a different distribution / dictionary
    m = rng.randint(0, 60)
    t.add_batch({"arr": [random_array(rng) for _ in range(m)],
                 "sc": [random_scalar(rng) for _ in range(m)]}, kinds=kinds)

    for _ in range(6):
        preds = [random_predicate(rng, ["arr", "sc"])]
        if rng.random() < 0.5:
            preds.append(random_predicate(rng, ["arr", "sc"]))
        got, stats = run_query(t, preds, budget=budget)
        ref = scan_pointwise(t, preds)
        assert got == ref, (seed, preds, got[:10], ref[:10])
        assert len(got) == len(set(got))
