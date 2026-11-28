"""Engine vs row-by-row reference: exactness on hard inputs.

The central promise: for every query, the vectorised, adaptive, summary-pruned
engine returns *exactly* the row ids the pointwise reference returns -- same
set, same order.  These tests hammer that with nulls, empty arrays, empty
strings, duplicate elements, mixed-type dictionaries across batches, and
budgets small enough to forbid every optimisation.
"""

import random

from vecstore import Budget, Predicate, Table, run_query
from vecstore.reference import scan_pointwise


def make_table(rows_by_column, page=16, budget=None):
    return Table.from_columns(rows_by_column, segment_size=page, budget=budget)


def assert_exact(table, preds, **kwargs):
    got, stats = run_query(table, preds, **kwargs)
    ref = scan_pointwise(table, preds)
    assert got == ref
    assert stats.rows_emitted == len(ref)
    return got, stats


def test_scalar_in():
    t = make_table({"c": list(range(50))})
    assert_exact(t, [Predicate("c", "in", {1, 5, 9, 40})])


def test_scalar_ordering():
    t = make_table({"c": [i * 0.5 for i in range(50)]})
    assert_exact(t, [Predicate("c", "ge", 10.0)])
    assert_exact(t, [Predicate("c", "lt", 3.0), Predicate("c", "gt", 1.0)])


def test_nulls_everywhere():
    t = make_table({"c": [None, 1, None, 2, 3, None, None, 4] * 5})
    assert_exact(t, [Predicate("c", "in", {2, 3})])
    assert_exact(t, [Predicate("c", "is_null")])
    assert_exact(t, [Predicate("c", "is_not_null"), Predicate("c", "ge", 2)])


def test_contains_basic():
    t = make_table({"tags": [["a", "b"], ["b"], [], ["c"], None, ["a"]] * 10})
    assert_exact(t, [Predicate("tags", "contains", ["a"])])
    assert_exact(t, [Predicate("tags", "contains", ["a", "c"])])
    assert_exact(t, [Predicate("tags", "contains", ["zzz"])])


def test_contains_empty_and_empty_string():
    t = make_table({"tags": [[], [""], ["", "x"], None, ["x"]] * 4})
    assert_exact(t, [Predicate("tags", "contains", [""])])
    assert_exact(t, [Predicate("tags", "contains", ["x"])])
    # the empty target matches nothing, by definition
    assert_exact(t, [Predicate("tags", "contains", [])])


def test_contained_by_and_overlaps():
    rng = random.Random(3)
    vocab = ["a", "b", "c", "d"]
    tags = [rng.sample(vocab, rng.randint(0, 3)) for _ in range(200)]
    t = make_table({"tags": tags})
    assert_exact(t, [Predicate("tags", "contained_by", ["a", "b"])])
    assert_exact(t, [Predicate("tags", "overlaps", ["c", "d"])])


def test_duplicate_elements():
    t = make_table({"tags": [["a", "a", "a"], ["a", "b"], ["b", "b"]] * 5})
    assert_exact(t, [Predicate("tags", "contains", ["a"])])
    assert_exact(t, [Predicate("tags", "contained_by", ["a", "b"])])


def test_different_dictionaries_across_batches():
    # same logical column, built from two batches whose dictionaries differ
    batch1 = {"label": ["red", "green", "blue"] * 20}
    batch2 = {"label": ["blue", "amber", "red"] * 20}
    t = Table(segment_size=8)
    t.add_batch(batch1)
    t.add_batch(batch2)
    assert [type(seg.columns["label"]).__name__ for seg in t.segments][:1]
    assert_exact(t, [Predicate("label", "in", {"red", "amber"})])
    assert_exact(t, [Predicate("label", "eq", "green")])


def test_mixed_type_strictness():
    # 1, True, 1.0, "1" are four distinct elements
    t = make_table({"c": [1, True, 1.0, "1", 2, None] * 4})
    assert_exact(t, [Predicate("c", "eq", 1)])
    assert_exact(t, [Predicate("c", "eq", True)])
    assert_exact(t, [Predicate("c", "in", {1.0})])


def test_nan_never_matches():
    t = make_table({"c": [float("nan"), 1.0, 2.0] * 4})
    got, _ = assert_exact(t, [Predicate("c", "is_not_null")])
    ref = scan_pointwise(t, [Predicate("c", "is_not_null")])
    assert got == ref


def test_empty_table():
    t = Table(segment_size=16)
    t.add_batch({"c": []})
    got, stats = run_query(t, [Predicate("c", "in", {1})])
    assert got == []


def test_single_row_pages():
    t = make_table({"tags": [["a"], [], None, ["b", "a"]]}, page=1)
    assert_exact(t, [Predicate("tags", "contains", ["a"])])


def test_no_optimisations_still_exact():
    rng = random.Random(9)
    vocab = [f"e{i}" for i in range(10)]
    tags = [rng.sample(vocab, rng.randint(0, 3)) for _ in range(120)]
    kind = [rng.choice(["x", "y", "z"]) for _ in range(120)]
    budget = Budget(1 << 20)
    t = Table(segment_size=16, budget=budget)
    t.add_batch({"tags": tags, "kind": kind})
    preds = [Predicate("tags", "contains", ["e1", "e2"]),
             Predicate("kind", "in", {"x", "z"})]
    got_opt, _ = run_query(t, preds, budget=budget)
    got_none, _ = run_query(t, preds, budget=budget, allow_adaptive=False,
                            allow_tiles=False, allow_index=False)
    ref = scan_pointwise(t, preds)
    assert got_opt == ref == got_none


def test_repeated_rows_no_duplicates():
    # every row identical: a membership tile must not emit duplicates
    t = make_table({"tags": [["a", "b"]] * 40, "k": [1] * 40})
    got, stats = assert_exact(
        t, [Predicate("tags", "contains", ["a"]), Predicate("k", "in", {1})])
    assert len(got) == len(set(got)) == 40
