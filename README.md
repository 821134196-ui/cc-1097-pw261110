# vecstore

A compressed page store where array-containment queries are pre-filtered by a
per-page fragment summary, executed by vectorised set scans, and **always**
verified exactly against the values before a row is returned.  The engine
rewrites its execution path from batch feedback, and every byte of working
memory and re-encoding is metered against one fixed budget.

```
┌──────────────┐   build    ┌─────────────┐   plan    ┌──────────────────┐
│ batches of   │──────────▶ │  segments   │─────────▶ │  ScanPlan        │
│ rows         │  encode    │  (pages)    │  per page │  driver / verify │
└──────────────┘            │  + summary  │           └────────┬─────────┘
                            └─────────────┘                    │
                                   │ summary.may_hit()         ▼
                              ┌────┴─────┐          ┌─────────────────────┐
                              │ prune?   │─yes──────▶ skip page (no decode)
                              └──────────┘          │ tile / probe / scan │
                                                    └──────────┬──────────┘
                                                               ▼
                                                    ┌─────────────────────┐
                                                    │ exact verify (all   │
                                                    │ predicates, values) │
                                                    └─────────────────────┘
```

## What each requirement maps to

| Requirement | Where |
|---|---|
| **Array containment pre-filtered by a fragment summary; other pages scanned as vectors** | `vecstore/sketch.py` (`Summary`, `ExactSummary`, `BloomSummary`), `vecstore/segment.py:summary`, `vecstore/tile.py` |
| **Empty arrays, empty elements, batches with different dictionaries all correct** | `tests/test_exactness.py`, `tests/test_property.py` |
| **A low-selectivity filter becomes "most rows"; show the engine rewriting its path from the first batches, with no returned row lost or duplicated** | `vecstore/engine.py` (`plan`, feedback loop), `experiments/report.py:scenario_adaptive`, `tests/test_adaptive.py` |
| **Proofread against a row-by-row implementation; record fragments read and re-encode spend under the same memory budget** | `vecstore/reference.py`, `tests/test_crosscheck.py`, `tests/test_exactness.py`, `experiments/report.py` |

## The pieces

- **Encodings** (`vecstore/encoding.py`): materialized, constant, bit-packed
  bool, dictionary, frame-of-reference, delta, sparse.  `nbytes()` is the exact
  serialized size — the budget charges that, not Python object overhead.  The
  builder picks the smallest representation and falls back to materialized when
  nothing wins.
- **Fragment summary** (`vecstore/sketch.py`): a *positive membership*
  structure over a page's element hashes — an exact set for small pages, a Bloom
  filter for large ones.  `may_hit == False` **proves** disjointness, so the
  page is skipped without decoding a row.  (A bottom-k MinHash sketch is the
  wrong tool here: it estimates similarity but cannot prove absence.)
- **Tiles** (`vecstore/tile.py`): a page column re-encoded into integer codes
  so a literal set rule becomes one numpy gather.  Array rows reduce their
  element hits with `logical_or.at` (any) or a per-row count (all).  Building a
  tile is the *re-encode spend*; it is charged and, if the budget refuses,
  skipped in favour of the pointwise path.
- **Engine** (`vecstore/engine.py`): per page it chooses to *skip* (summary),
  *probe* (batch index, for selective scalar/element rules), *tile* (vector
  scan), or *flat-scan*.  Cold start assumes a literal set is selective; after
  `MIN_EVIDENCE` pages a rule whose observed selectivity is ≥ 50 % is demoted
  and never drives again for that query.  Every candidate set is re-checked
  exactly against all predicates, so planning only ever affects speed.
- **Reference** (`vecstore/reference.py`): a plain row-at-a-time evaluator.
  It is the oracle; the tests require the engine to match it exactly.

## Correctness model

- Values are compared **type-strictly**: `1`, `1.0`, `True`, `"1"` are four
  distinct elements.
- Nulls never match anything (not even another null); nulls inside arrays are
  ignored for element tests.  `contains` with an empty target matches nothing;
  an empty array is vacuously `contained_by` anything.
- Dictionaries are **per page** and irrelevant to comparison: everything is
  compared by value, never by code.
- A page prior summary over columns `[a]` is never reused for `[a, b]`; the
  cache is keyed by the exact column set.

## Memory budget

One `Budget` limit covers encoded pages, decoded columns, indexes, summaries
and any transient verify buffers.  Working memory that does not fit is simply
not built (slower path, same answer).  Cumulative decode/re-encode work is
tracked separately in `budget.spend` and `stats.reencode_bytes`, so the
"re-encode expenditure" can be reported under the same fixed budget.

## Running

```bash
pip install numpy pytest          # see the venv note below
python -m experiments.report      # the scenario report
python -m experiments.report --json
python -m pytest -q               # 133 tests
```

On a PEP 668 ("externally managed") Python, create a virtualenv first:

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install numpy pytest
```

## Layout

```
vecstore/
  encoding.py   compressed representations + size accounting
  sketch.py     fragment summaries (exact set / Bloom)
  tile.py       page-local re-encode for vector scans
  strategies.py scan strategies (membership / probe / full)
  segment.py    immutable page: encodings, index, summary, working memory
  engine.py     planning, adaptive path switching, exact verification
  reference.py  row-at-a-time oracle
  budget.py     resident + spend accounting
  store.py      batches -> segments, schema/dtype handling
  predicate.py  operators, value identity, set-rule derivation
  values.py     hashing, equality keys, serialized value sizes
experiments/report.py   the four demonstration scenarios
tests/                  133 tests (exactness, fuzz, budget, adaptive, cross-check)
```
