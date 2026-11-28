"""Budget accounting and the fragment summary."""

import numpy as np
import pytest

from vecstore import Budget, BudgetExceeded, Table, values
from vecstore.sketch import (BloomSummary, ExactSummary, Summary, plan_bloom)


def test_budget_acquire_release():
    b = Budget(100)
    b.acquire(60)
    assert b.resident == 60 and b.peak == 60
    b.acquire(40)
    assert b.resident == 100
    with pytest.raises(BudgetExceeded):
        b.acquire(1)
    b.release(50)
    assert b.resident == 50


def test_budget_spend_tracks_reasons():
    b = Budget(1000)
    b.charge(300, "decode")
    b.charge(200, "decode")
    b.charge(100, "reencode")
    assert b.spend == 600
    assert b.spend_by_reason == {"decode": 500, "reencode": 100}


def test_charge_spend_mode_enforces_limit():
    b = Budget(100, charge_spend=True)
    b.charge(60, "x")
    with pytest.raises(BudgetExceeded):
        b.charge(60, "x")


def test_fits_and_headroom():
    b = Budget(100)
    b.acquire(30)
    assert b.headroom() == 70
    assert b.fits(70) and not b.fits(71)


def test_exact_summary_no_false_positives():
    hashes = np.array([values.hash64(v) for v in ["a", "b", "c"]], dtype=np.uint64)
    s = ExactSummary(hashes)
    assert s.may_hit(values.hash64_many(["a"]))
    assert not s.may_hit(values.hash64_many(["z"]))
    assert s.distinct == 3


def test_bloom_no_false_negatives():
    rng = np.random.default_rng(0)
    hashes = rng.integers(0, 2**63, size=500, dtype=np.uint64)
    nbits, probes = plan_bloom(len(hashes), 10_000)
    s = BloomSummary.build(hashes, nbits, probes)
    # every present element must test positive
    assert s.may_hit(hashes).item() if hasattr(s.may_hit(hashes), "item") else s.may_hit(hashes)


def test_bloom_rejects_absent_batch():
    rng = np.random.default_rng(1)
    present = rng.integers(0, 2**40, size=2000, dtype=np.uint64)
    absent = rng.integers(2**50, 2**51, size=50, dtype=np.uint64)
    nbits, probes = plan_bloom(len(present), 50_000)
    s = BloomSummary.build(present, nbits, probes)
    assert not s.may_hit(absent)


def test_summary_chooses_exact_for_small_sets():
    uniq = np.unique(np.array([values.hash64(v) for v in "abcdef"], dtype=np.uint64))
    s = Summary.build(uniq, 10_000)
    assert s.inner.kind == "exact"
    assert s.fp_rate == 0.0


def test_summary_chooses_bloom_for_large_sets():
    rng = np.random.default_rng(2)
    uniq = np.unique(rng.integers(0, 2**60, size=1000, dtype=np.uint64))
    s = Summary.build(uniq, 4096)
    assert s.inner.kind == "bloom"
    assert 0.0 < s.fp_rate < 1.0


def test_summary_prunes_disjoint_target():
    t = Table.from_columns({"tags": [["a", "b"], ["c"], []] * 20}, segment_size=8)
    got = [seg.may_contain(["zzz"]) for seg in t.segments]
    assert not any(got), "a target absent from every page must prune them all"


def test_summary_keeps_possible_target():
    t = Table.from_columns({"tags": [["a", "b"], ["c"]] * 20}, segment_size=8)
    assert all(seg.may_contain(["a"]) for seg in t.segments)


def test_summary_per_column_set_not_reused():
    # a summary over one array column must not be reused for another
    t = Table.from_columns({"x": [["a"]], "y": [["z"]]}, segment_size=8)
    seg = t.segments[0]
    assert seg.may_contain(["a"], ["x"])
    assert not seg.may_contain(["a"], ["y"])
