"""Adaptive path switching and the spend accounting that records it."""

import random

from vecstore import Budget, Predicate, Table, run_query
from vecstore.engine import Engine
from vecstore.reference import scan_pointwise


def _low_selectivity_table(seed=0, n_pages=30, page=64):
    rng = random.Random(seed)
    n = n_pages * page
    vocab = [f"e{i}" for i in range(20)]
    common = vocab[:18]                       # ~90% of rows carry one of these
    payload = []
    for _ in range(n):
        if rng.random() < 0.9:
            payload.append([rng.choice(common)])
        else:
            payload.append([vocab[18]])
    other = [rng.randint(0, 1000) for _ in range(n)]
    budget = Budget(1 << 24)
    table = Table(segment_size=page, budget=budget)
    table.add_batch({"payload": payload, "other": other},
                    kinds={"payload": "object"})
    return table, budget, Predicate("payload", "contains", common)


def test_initial_path_is_vector_tile():
    table, budget, pred = _low_selectivity_table()
    engine = Engine(table, budget=budget, allow_index=False)
    plan = engine.plan([pred], {}, table.segments[0], set(), {})
    assert plan.path == "tile_scan"
    assert plan.driver == "payload"


def test_unselective_rule_is_demoted():
    table, budget, pred = _low_selectivity_table()
    got, stats = run_query(table, [pred, Predicate("other", "lt", 500)],
                           budget=budget, allow_index=False)
    ref = scan_pointwise(table, [pred, Predicate("other", "lt", 500)])
    assert got == ref
    demotions = [c for c in stats.path_changes
                 if c.get("action") == "demote_driver_to_verify"]
    assert demotions, "an unselective rule must eventually be demoted"
    # it flips after MIN_EVIDENCE pages, so only a couple of tiles were built
    assert stats.reencode_attempts <= Engine.MIN_EVIDENCE + 1
    assert stats.reencode_attempts < stats.pages_seen


def test_selective_rule_is_not_demoted():
    rng = random.Random(1)
    n = 40 * 64
    vocab = [f"e{i}" for i in range(400)]
    payload = [[rng.choice(vocab)] for _ in range(n)]
    table = Table.from_columns({"payload": payload},
                               segment_size=64, kinds={"payload": "object"})
    pred = Predicate("payload", "contains", vocab[:3])
    got, stats = run_query(table, [pred], allow_index=False)
    assert got == scan_pointwise(table, [pred])
    assert not [c for c in stats.path_changes
                if c.get("action") == "demote_driver_to_verify"]
    # every page that was not pruned by the summary was driven by a tile
    assert stats.reencode_attempts == stats.pages_scanned


def test_adaptive_disabled_matches_reference():
    table, budget, pred = _low_selectivity_table()
    preds = [pred, Predicate("other", "lt", 600)]
    got, stats = run_query(table, preds, budget=budget, allow_adaptive=False)
    assert got == scan_pointwise(table, preds)
    assert not [c for c in stats.path_changes
                if c.get("action") == "demote_driver_to_verify"]


def test_reencode_spend_is_recorded_under_budget():
    table, budget, pred = _low_selectivity_table()
    before = budget.spend
    run_query(table, [pred], budget=budget, allow_index=False)
    assert budget.spend > before
    assert budget.spend_by_reason.get("reencode_tile", 0) > 0


def test_budget_never_exceeded_by_working_memory():
    table, _, _ = _low_selectivity_table(n_pages=10)
    encoded = sum(s.encoded_bytes() for s in table.segments)
    small = Budget(encoded + 2000)
    # re-attach the table's segments to the smaller budget
    table.budget = small
    small.resident = encoded
    small.peak = encoded
    for seg in table.segments:
        seg.budget = small
    got, stats = run_query(table, [Predicate("payload", "contains", ["e1"])],
                           budget=small, allow_index=False)
    assert small.peak <= small.limit
    assert got == scan_pointwise(table, [Predicate("payload", "contains", ["e1"])])
