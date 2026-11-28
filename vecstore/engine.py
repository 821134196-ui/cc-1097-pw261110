"""The pointwise-delivery engine: plan, execute, adapt, verify.

For each page the executor builds a :class:`~vecstore.plan.ScanPlan` and then
carries it out with one of the scan strategies.  Between pages it folds the
observed hit rates into running estimates and may rewrite the plan:

* a rule that was expected to be selective but hit most rows is *flipped*:
  it stops being a cheap pre-filter (probing an index for a huge set is worse
  than scanning) and becomes a verify predicate over a small candidate set;
* a rule that stays selective keeps its index probes;
* a rule whose driver mask is nearly all-true stops producing a tile and the
  engine skips straight to the verifier -- the "path update from the first
  batches" the task asks to show.

Every result is verified exactly against the decoded values before a row is
emitted, so a wrong plan changes only speed, never the answer.  Returned rows
are a single set: a row found by any strategy is emitted once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import dtypes
from .budget import Budget
from .plan import ColumnUse, ScanPlan, DRIVER, VERIFY
from .predicate import derive_rule, evaluate
from . import strategies
from . import tile as tilemod


@dataclass
class QueryStats:
    """Everything a run observed, for the report and the tests."""
    pages_seen: int = 0
    pages_scanned: int = 0
    pages_skipped: int = 0
    rows_examined: int = 0
    rows_emitted: int = 0
    segments_read: list = field(default_factory=list)
    fragments_read: list = field(default_factory=list)   # (segment_id, bytes)
    reencode_attempts: int = 0
    reencode_bytes: int = 0
    reencode_adopted: int = 0
    decoded_bytes: int = 0
    index_bytes: int = 0
    summary_bytes: int = 0
    masks_checked: int = 0        # rows that reached the exact verifier
    path_changes: list = field(default_factory=list)
    verify_bytes: int = 0
    bytes_read: int = 0           # encoded bytes of pages actually scanned

    def as_dict(self) -> dict:
        return {
            "pages_seen": self.pages_seen,
            "pages_scanned": self.pages_scanned,
            "pages_skipped": self.pages_skipped,
            "rows_examined": self.rows_examined,
            "rows_emitted": self.rows_emitted,
            "segments_read": list(self.segments_read),
            "fragments_read": list(self.fragments_read),
            "reencode_attempts": self.reencode_attempts,
            "reencode_bytes": self.reencode_bytes,
            "reencode_adopted": self.reencode_adopted,
            "decoded_bytes": self.decoded_bytes,
            "index_bytes": self.index_bytes,
            "summary_bytes": self.summary_bytes,
            "masks_checked": self.masks_checked,
            "path_changes": list(self.path_changes),
            "verify_bytes": self.verify_bytes,
            "bytes_read": self.bytes_read,
        }


class Engine:
    """Runs queries against a :class:`~vecstore.store.Table`."""

    #: an estimate at or above this is "hits most rows": stop driving with it
    UNSELECTIVE = 0.5
    #: an estimate at or below this is "selective enough to probe"
    SELECTIVE = 0.25
    #: cold-start belief: assume a literal set is selective until observed
    COLD_START = 0.1
    #: minimum pages of evidence before a rule may be flipped
    MIN_EVIDENCE = 2

    def __init__(self, table, budget: Budget | None = None,
                 allow_adaptive: bool = True, allow_tiles: bool = True,
                 allow_index: bool = True):
        self.table = table
        self.budget = budget if budget is not None else table.budget
        self.allow_adaptive = allow_adaptive
        self.allow_tiles = allow_tiles
        self.allow_index = allow_index
        self.stats = QueryStats()

    # -- planning -------------------------------------------------------

    def _derive_rules(self, predicates):
        """One rule per predicate that reduces to a literal set."""
        rules = {}
        for pred in predicates:
            kind = self.table.schema.kind(pred.column)
            rule = derive_rule(pred, kind)
            if rule is not None:
                rules[pred.column] = (pred, rule)
        return rules

    def plan(self, predicates, estimates: dict | None = None,
             segment=None, demoted: set | None = None,
             evidence: dict | None = None) -> ScanPlan:
        """Build a page plan.

        ``demoted`` names columns whose set rule is known to be unselective;
        they are never chosen as the driver again for this query, which is how
        a path change persists across pages.  ``evidence`` supplies the page
        count per column: a column is only treated as unselective once at
        least :attr:`MIN_EVIDENCE` pages have observed it, so a single
        unlucky page cannot flip the path.
        """
        estimates = estimates or {}
        evidence = evidence or {}
        demoted = demoted or set()
        n = segment.n if segment is not None else 0
        plan = ScanPlan(segment_id=segment.id if segment is not None else -1,
                        n_rows=n)
        rules = self._derive_rules(predicates)
        driving = None
        for pred in predicates:
            rule = rules.get(pred.column, (None, None))[1]
            use = ColumnUse(name=pred.column, rule=rule)
            estimate = estimates.get(pred.column, self.COLD_START)
            pages_seen = evidence.get(pred.column, (0, 0, 0))[0]
            mature = pages_seen >= self.MIN_EVIDENCE
            unselective = mature and estimate >= self.UNSELECTIVE
            eligible = (rule is not None and pred.column not in demoted
                        and not unselective)
            if eligible and driving is None:
                use.roles.append(DRIVER)
                driving = pred.column
            else:
                use.roles.append(VERIFY)
            plan.columns[pred.column] = use
        plan.driver = driving
        plan.mask_only = driving is not None and len(plan.columns) == 1
        est = 1.0
        for use in plan.columns.values():
            if use.rule is not None:
                est *= max(estimates.get(use.name, self.COLD_START), 1e-9)
        plan.estimated_rows = est * n
        if driving is not None:
            method = ("probe" if (self.allow_index
                                  and estimates.get(driving, self.COLD_START) <= self.SELECTIVE
                                  and plan.columns[driving].rule.mode in ("scalar", "element"))
                      else "tile_scan")
            plan.path = method
        else:
            plan.path = "full_scan"
        return plan

    # -- execution ------------------------------------------------------

    def run(self, predicates, columns=None) -> list:
        """Execute a conjunction of predicates; returns global row ids."""
        predicates = list(predicates)
        columns = columns or list({p.column for p in predicates})
        for name in columns:
            if name not in self.table.schema:
                raise KeyError(f"unknown column {name!r}")
        self.stats = QueryStats()
        estimates: dict = {}
        evidence: dict = {}
        demoted: set = set()
        results: list = []
        last_path = None
        for seg_index, segment in enumerate(self.table.segments):
            plan = self.plan(predicates, estimates, segment, demoted, evidence)
            if last_path is not None and plan.path != last_path:
                self.stats.path_changes.append({
                    "segment_id": segment.id,
                    "from": last_path,
                    "to": plan.path,
                    "estimate": {k: round(v, 4) for k, v in estimates.items()},
                    "action": "replan_from_feedback",
                })
            rows = self._run_segment(seg_index, segment, predicates, plan,
                                     estimates, evidence, demoted)
            last_path = plan.path
            results.extend(rows)
        results.sort()
        self.stats.rows_emitted = len(results)
        return results

    def _run_segment(self, seg_index, segment, predicates, plan,
                     estimates, evidence, demoted) -> list:
        st = self.stats
        st.pages_seen += 1
        n = segment.n
        base = self.table.segment_offset(seg_index)
        st.segments_read.append(segment.id)

        # -- sketch pre-filter ------------------------------------------
        # The summary is a positive membership structure over *element
        # values*; it can only be consulted for the array operators that ask
        # "is some target element present?".  A scalar ``in`` rule has no
        # fragment summary -- the scalar columns contribute no elements --
        # so it stays a scan/probe/verify decision.
        array_cols = [p.column for p in predicates
                      if segment.column_kind(p.column) == dtypes.OBJECT
                      and p.op in ("contains", "overlaps")]
        summary_used = []
        if array_cols:
            target = self._target_values(predicates, array_cols[0])
            used = segment.summary(array_cols, self.budget)
            if used is not None:
                summary_used.append((segment.id, used.nbytes()))
                st.summary_bytes = max(st.summary_bytes,
                                       sum(s.working_bytes() for s in self.table.segments))
            if target is not None and not segment.may_contain(target, array_cols, self.budget):
                plan.path = "skipped"
                plan.skip_reason = "fragment summary: no target element present"
                st.pages_skipped += 1
                return []
        st.fragments_read.extend(summary_used)

        # -- full scan fallback -----------------------------------------
        driver_pred = None
        driver_rule = None
        if plan.driver is not None:
            use = plan.columns[plan.driver]
            driver_pred = next(p for p in predicates if p.column == plan.driver)
            driver_rule = use.rule
        if driver_rule is None:
            mask = self._full_scan_mask(segment, predicates, estimates)
            rows = strategies.mask_positions(mask)
            st.pages_scanned += 1
            st.bytes_read += segment.encoded_bytes()
            st.rows_examined += n
            st.masks_checked += int(mask.sum())
            st.verify_bytes += segment.encoded_bytes()
            return [base + int(r) for r in rows]

        # -- driven scan ------------------------------------------------
        est = estimates.get(driver_pred.column, self.COLD_START)
        method = "probe" if (self.allow_index and est <= self.SELECTIVE
                             and driver_rule.mode in ("scalar", "element")) else "tile"
        mask = None
        if method == "probe":
            index = segment.index_for(driver_pred.column, self.budget) \
                if self.allow_index else None
            if index is not None:
                st.index_bytes = max(st.index_bytes,
                                     sum(s._index_bytes for s in self.table.segments))
                mask = strategies.probe_membership(index, driver_rule, n)
            if mask is None:
                method = "tile"
        if method == "tile":
            mask = self._tile_mask(segment, driver_pred, driver_rule, n)
        if mask is None:
            method = "pointwise"
            mask = strategies.scan_membership(
                segment.decode(driver_pred.column, self.budget), driver_rule, n)

        st.pages_scanned += 1
        st.bytes_read += segment.encoded_bytes()
        st.rows_examined += n
        candidate_rows = strategies.mask_positions(mask)

        # -- exact verification of every candidate ---------------------
        verified = self._verify(segment, predicates, driver_pred, candidate_rows)
        st.masks_checked += len(candidate_rows)

        # -- feedback ---------------------------------------------------
        # The adaptive signal is how selective the *driver* itself is: if the
        # set rule keeps most rows of a page it is useless as a pre-filter, no
        # matter how many of those rows a later predicate rejects.
        driver_hits = int(np.count_nonzero(mask))
        driver_rate = (driver_hits / n) if n else 0.0
        pages, hits, seen = evidence.get(driver_pred.column, (0, 0, 0))
        evidence[driver_pred.column] = (pages + 1, hits + driver_hits, seen + n)
        pages, hits, seen = evidence[driver_pred.column]
        estimates[driver_pred.column] = hits / max(1, seen)
        if (self.allow_adaptive and pages >= self.MIN_EVIDENCE
                and estimates[driver_pred.column] >= self.UNSELECTIVE
                and driver_pred.column not in demoted):
            demoted.add(driver_pred.column)
            st.path_changes.append({
                "segment_id": segment.id,
                "driver": driver_pred.column,
                "method": method,
                "driver_hit_rate": round(driver_rate, 4),
                "estimate": round(estimates[driver_pred.column], 4),
                "action": "demote_driver_to_verify",
            })
        return [base + int(r) for r in verified]

    # -- strategies -----------------------------------------------------

    def _full_scan_mask(self, segment, predicates, estimates):
        needed = {p.column for p in predicates}
        columns = {name: segment.decode(name, self.budget) for name in needed}
        n = segment.n
        return strategies.full_scan(columns, predicates, n)

    def _tile_mask(self, segment, pred, rule, n):
        st = self.stats
        if not self.allow_tiles:
            return None
        rows = segment.decode(pred.column, self.budget)
        st.reencode_attempts += 1
        tile = tilemod.build_tile(rows, segment.column_kind(pred.column))
        cost = tile.nbytes()
        st.reencode_bytes += cost
        if self.budget is not None:
            self.budget.charge(cost, reason="reencode_tile")
            if not self.budget.fits(cost):
                return None
            self.budget.acquire(cost, reason=f"tile {segment.id}.{pred.column}")
        try:
            mask = tilemod.membership_mask(tile, tilemod.rule_key_set(rule), rule.mode)
        finally:
            if self.budget is not None:
                self.budget.release(cost)
        st.reencode_adopted += 1
        return mask

    def _verify(self, segment, predicates, driver_pred, rows):
        """Evaluate every predicate exactly on ``rows``; return matching rows."""
        if len(rows) == 0:
            return rows
        needed = {p.column for p in predicates}
        columns = {name: segment.decode(name, self.budget) for name in needed}
        out = []
        for pos in rows:
            pos = int(pos)
            ok = True
            for pred in predicates:
                if not evaluate(pred, columns[pred.column][pos]):
                    ok = False
                    break
            if ok:
                out.append(pos)
        self.stats.verify_bytes += sum(
            segment.columns[name].n for name in needed)
        return np.asarray(out, dtype=np.int64)

    # -- helpers --------------------------------------------------------

    def _target_values(self, predicates, column):
        for pred in predicates:
            if pred.column == column and pred.op in ("contains", "overlaps"):
                vals = pred.literal_values()
                return vals
        # contained_by: the sketch cannot prune (subset test), skip
        return None



def run_query(table, predicates, budget=None, **kwargs):
    engine = Engine(table, budget=budget, **kwargs)
    return engine.run(predicates), engine.stats
