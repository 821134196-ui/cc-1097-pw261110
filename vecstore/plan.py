"""The per-segment scan plan and its statistics.

``ScanPlan`` is the mutable execution-path state for one segment: which
columns to decode, which set rule to use as the *driver* (the one producing
the row mask), which rules merely verify, and whether the array sketch can
rule the segment out entirely.

The executor rewrites that plan as feedback arrives -- that is the "engine
updates its path from the first batches" the task asks to demonstrate.  The
rewrite is deliberately narrow; see :mod:`vecstore.execution` for the rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .predicate import SetRule


DRIVER = "driver"
VERIFY = "verify"


@dataclass
class ColumnUse:
    """How one column participates in a segment's plan."""

    name: str
    roles: list = field(default_factory=list)   # DRIVER and/or VERIFY
    rule: SetRule | None = None
    cost: int = 1                                # materialisation units


@dataclass
class ScanPlan:
    segment_id: int
    n_rows: int
    columns: dict = field(default_factory=dict)  # name -> ColumnUse
    #: true when the sketch can exclude the whole segment
    prunable: bool = False
    #: the driver column, if any
    driver: str | None = None
    #: derived flags
    mask_only: bool = False
    estimated_rows: float = 0.0
    path: str = "full_scan"
    skip_reason: str | None = None

    def uses(self):
        return list(self.columns.values())

    def verify_columns(self):
        return [name for name, use in self.columns.items() if VERIFY in use.roles]

    def nbytes_read(self) -> int:
        """Encoded bytes of the columns this plan reads.

        Set by the executor once it knows the encodings; the analytic sizing
        here is only a default so plans are comparable before execution.
        """
        return sum(use.cost for use in self.columns.values())

    def __repr__(self):  # pragma: no cover - debugging aid
        return (f"<ScanPlan segment={self.segment_id} path={self.path} "
                f"driver={self.driver} cols={list(self.columns)}>")
