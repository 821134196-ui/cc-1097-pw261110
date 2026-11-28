"""Experiment harness: the scenarios the task asks us to demonstrate.

Run as ``python -m experiments.report`` (or import :func:`run_all`).  Each
scenario builds a table, runs the vectorised engine and the row-by-row
reference side by side, and prints:

* the rows returned, and whether engine and reference agree exactly;
* how many pages were skipped by the fragment summary;
* how many pages were read and how many bytes of fragments that accounted
  for, under one fixed memory budget;
* the re-encode expenditure (tiles built, bytes, how many were adopted);
* for the adaptive scenario, the per-page path changes the engine made.

All scenarios share the same budget accounting, so "same memory budget" in
the output means the same :class:`~vecstore.budget.Budget` limit for every
run in the scenario.
"""

from __future__ import annotations

import json
import random

from vecstore import Budget, Predicate, Table, run_query
from vecstore import encoding as _enc
from vecstore.reference import scan_pointwise


def _compression_summary(table):
    """Encoded bytes vs. the materialized baseline, per column kind."""
    chosen = 0
    baseline = 0
    kinds = {}
    for seg in table.segments:
        for name, e in seg.columns.items():
            chosen += e.nbytes()
            baseline += _enc.materialize(e.decode()).nbytes()
            kinds[type(e).__name__] = kinds.get(type(e).__name__, 0) + 1
    return {"chosen": chosen, "baseline": baseline,
            "ratio": (chosen / baseline) if baseline else 0.0,
            "encodings": kinds}


def _array_vocab(rng, size, n, max_len):
    vocab = [f"e{i}" for i in range(size)]
    return [rng.sample(vocab, rng.randint(0, max_len)) for _ in range(n)], vocab


def _degenerate_arrays(rng, n, vocab, max_len=4):
    """Random arrays with the hard edges planted at known positions."""
    arrays = [rng.sample(vocab, rng.randint(0, max_len)) for _ in range(n)]
    if n > 8:
        arrays[3] = []
        arrays[4] = None
        arrays[5] = []
        arrays[6] = ["", vocab[0]]       # empty-string element
        arrays[7] = None
        arrays[8] = [vocab[1], vocab[1], vocab[2]]  # duplicate elements
    return arrays


def scenario_containment(seed=7, n=2048, page=128, budget_bytes=4_000_000):
    """Correctness over degenerate arrays and disjoint target batches."""
    rng = random.Random(seed)
    vocab = [f"e{i}" for i in range(24)]
    arrays = _degenerate_arrays(rng, n, vocab)

    # two batches with *different* dictionaries for the same column
    labels_a = [rng.choice(["red", "green", "blue"]) for _ in range(n // 2)]
    labels_b = [rng.choice(["green", "amber", "red"]) for _ in range(n - n // 2)]

    budget = Budget(budget_bytes)
    table = Table(segment_size=page, budget=budget)
    table.add_batch({"payload": arrays[: n // 2], "label": labels_a})
    table.add_batch({"payload": arrays[n // 2:], "label": labels_b})

    queries = {
        "contains e0": [Predicate("payload", "contains", ["e0"])],
        "contains {e3, e7}": [Predicate("payload", "contains", ["e3", "e7"])],
        "contains absent": [Predicate("payload", "contains", ["zzz", "yyy"])],
        "contains empty string": [Predicate("payload", "contains", [""])],
        "contained_by {e0,e1}": [Predicate("payload", "contained_by", ["e0", "e1"])],
        "overlaps {e2,e3}": [Predicate("payload", "overlaps", ["e2", "e3"])],
        "label in {red,blue}": [Predicate("label", "in", {"red", "blue"})],
    }
    rows = []
    for name, preds in queries.items():
        got, stats = run_query(table, preds, budget=budget)
        ref = scan_pointwise(table, preds)
        rows.append({
            "query": name,
            "ok": got == ref,
            "rows": len(got),
            "reference_rows": len(ref),
            "pages_seen": stats.pages_seen,
            "pages_skipped": stats.pages_skipped,
            "fragments_read": len(stats.fragments_read),
            "fragment_bytes": sum(b for _, b in stats.fragments_read),
            "bytes_read": stats.bytes_read,
            "reencode_attempts": stats.reencode_attempts,
            "reencode_bytes": stats.reencode_bytes,
        })
    return {"scenario": "containment", "budget": budget_bytes, "queries": rows,
            "compression": _compression_summary(table)}


def scenario_adaptive(seed=11, n_pages=40, page=128, budget_bytes=6_000_000):
    """Low-selectivity filter that turns out to hit *most* rows.

    ``contains`` over an array column is cold-started as a selective rule, so
    the engine drives each page by re-encoding it into a membership tile.  After
    the first pages of evidence show the rule hits ~90% of rows, the engine
    demotes it: it stops building tiles and scans flat, cutting re-encode
    spend.  Results are unchanged throughout.
    """
    rng = random.Random(seed)
    n = n_pages * page
    vocab = [f"e{i}" for i in range(20)]
    # most arrays contain an element from the (large) rule set
    common = vocab[:18]
    payload = []
    for _ in range(n):
        if rng.random() < 0.9:
            payload.append([rng.choice(common), rng.choice(vocab)])
        else:
            payload.append(rng.sample(vocab[18:], 1))
    other = [rng.randint(0, 1000) for _ in range(n)]
    budget = Budget(budget_bytes)
    table = Table(segment_size=page, budget=budget)
    table.add_batch({"payload": payload, "other": other})

    preds = [Predicate("payload", "contains", common), Predicate("other", "lt", 500)]
    got, stats = run_query(table, preds, budget=budget, allow_index=False)
    ref = scan_pointwise(table, preds)
    return {
        "scenario": "adaptive",
        "budget": budget_bytes,
        "ok": got == ref,
        "rows": len(got),
        "pages_seen": stats.pages_seen,
        "path_changes": stats.path_changes,
        "reencode_attempts": stats.reencode_attempts,
        "reencode_bytes": stats.reencode_bytes,
        "reencode_adopted": stats.reencode_adopted,
        "verify_bytes": stats.verify_bytes,
    }


def scenario_selective(seed=13, n_pages=40, page=128, budget_bytes=6_000_000):
    """Genuinely selective set rule: the engine should keep driving with it."""
    rng = random.Random(seed)
    n = n_pages * page
    vocab = [f"k{i}" for i in range(200)]
    kind = [rng.choice(vocab) for _ in range(n)]
    rare = set(vocab[:5])               # ~2.5% of rows
    other = [rng.randint(0, 1000) for _ in range(n)]
    budget = Budget(budget_bytes)
    table = Table(segment_size=page, budget=budget)
    table.add_batch({"kind": kind, "other": other})
    preds = [Predicate("kind", "in", rare), Predicate("other", "lt", 900)]
    got, stats = run_query(table, preds, budget=budget)
    ref = scan_pointwise(table, preds)
    return {
        "scenario": "selective",
        "budget": budget_bytes,
        "ok": got == ref,
        "rows": len(got),
        "path_changes": len(stats.path_changes),
        "index_bytes": stats.index_bytes,
        "verify_bytes": stats.verify_bytes,
        "reencode_attempts": stats.reencode_attempts,
    }


def scenario_tight_budget(seed=17, n_pages=16, page=64):
    """Identical query under shrinking budgets: answers stay identical, the
    engine just does more pointwise work when it cannot afford working
    memory.  Each budget is measured against the *same* encoded table so the
    only variable is the working-memory allowance."""
    rng = random.Random(seed)
    n = n_pages * page
    vocab = [f"e{i}" for i in range(30)]
    arrays = _degenerate_arrays(rng, n, vocab)
    label = [rng.choice(["a", "b", "c", "d"]) for _ in range(n)]
    preds = [Predicate("payload", "contains", ["e5", "e9"]),
             Predicate("label", "in", {"a", "b"})]

    # size the encoded table once, then hand out budgets relative to it
    probe = Table.from_columns({"payload": arrays, "label": label},
                               segment_size=page, budget=Budget(1 << 40))
    encoded = sum(s.encoded_bytes() for s in probe.segments)
    ref = scan_pointwise(probe, preds)

    out = []
    for working in (encoded + 2_000_000, encoded + 200_000,
                    encoded + 30_000, encoded):
        budget = Budget(working)
        table = Table(segment_size=page, budget=budget)
        try:
            table.add_batch({"payload": arrays, "label": label})
        except Exception as exc:
            out.append({"working": working, "encoded": encoded, "fits": False,
                        "error": str(exc)})
            continue
        got, stats = run_query(table, preds, budget=budget)
        out.append({
            "working": working,
            "encoded": encoded,
            "fits": True,
            "ok": got == ref,
            "rows": len(got),
            "peak": budget.peak,
            "spend": budget.spend,
            "pages_skipped": stats.pages_skipped,
            "reencode_adopted": stats.reencode_adopted,
            "index_built": stats.index_bytes > 0,
            "summary_built": stats.summary_bytes > 0,
        })
    return {"scenario": "tight_budget", "reference_rows": len(ref),
            "runs": out}


def run_all(verbose=True) -> dict:
    results = {
        "containment": scenario_containment(),
        "adaptive": scenario_adaptive(),
        "selective": scenario_selective(),
        "tight_budget": scenario_tight_budget(),
    }
    if verbose:
        _print(results)
    return results


def _print(results):
    print("=" * 72)
    print("CONTainment: compressed pages + fragment summary pre-filter")
    print("=" * 72)
    c = results["containment"]
    comp = c["compression"]
    print(f"budget = {c['budget']:,} bytes")
    print(f"encoded {comp['chosen']:,} B vs materialized {comp['baseline']:,} B "
          f"(ratio {comp['ratio']:.2f}); encodings={comp['encodings']}")
    print(f"{'query':26} {'ok':3} {'rows':>5} {'pages':>5} {'skip':>4} "
          f"{'fragB':>9} {'readB':>8} {'reenc':>6}")
    for row in c["queries"]:
        print(f"{row['query']:26} {str(row['ok']):3} {row['rows']:5d} "
              f"{row['pages_seen']:5d} {row['pages_skipped']:4d} "
              f"{row['fragment_bytes']:9d} {row['bytes_read']:8d} "
              f"{row['reencode_bytes']:6d}")

    print()
    print("=" * 72)
    print("ADAPTIVE: low-selectivity filter that hits most rows")
    print("=" * 72)
    a = results["adaptive"]
    print(f"budget = {a['budget']:,} bytes, ok={a['ok']}, rows={a['rows']}")
    print(f"re-encode attempts={a['reencode_attempts']} "
          f"bytes={a['reencode_bytes']} adopted={a['reencode_adopted']}")
    print(f"path changes: {len(a['path_changes'])}")
    for change in a["path_changes"][:10]:
        if "from" in change:
            print(f"  segment {change['segment_id']:3d}: path "
                  f"{change['from']} -> {change['to']}  "
                  f"estimates={change['estimate']}")
        else:
            print(f"  segment {change['segment_id']:3d}: {change['action']} "
                  f"(driver={change['driver']}, "
                  f"driver_hit_rate={change.get('driver_hit_rate')})")

    print()
    print("=" * 72)
    print("SELECTIVE: kept driving with the selective rule")
    print("=" * 72)
    s = results["selective"]
    print(f"budget = {s['budget']:,} bytes, ok={s['ok']}, rows={s['rows']}, "
          f"path_changes={s['path_changes']}, verify_bytes={s['verify_bytes']}")

    print()
    print("=" * 72)
    print("TIGHT BUDGET: same answer, less working memory")
    print("=" * 72)
    print(f"encoded table = {results['tight_budget']['runs'][0]['encoded']:,} bytes; "
          f"reference rows = {results['tight_budget']['reference_rows']}")
    for run in results["tight_budget"]["runs"]:
        if not run["fits"]:
            print(f"budget={run['working']:>9,}: table does not fit ({run['error'][:40]})")
        else:
            print(f"budget={run['working']:>9,}: ok={run['ok']} rows={run['rows']} "
                  f"peak={run['peak']:,} spent={run['spend']:,} "
                  f"skip={run['pages_skipped']} tiles={run['reencode_adopted']} "
                  f"index={run['index_built']} summary={run['summary_built']}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--json":
        print(json.dumps(run_all(verbose=False), indent=2, default=str))
    else:
        run_all()
