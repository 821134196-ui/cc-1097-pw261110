"""Memory budget accounting.

Everything the store keeps resident is charged against a single limit: the
column data buffers, the segment metadata and the sketches.  Things that are
computed and thrown away -- a decode, a filter result, a re-encode that is
weighed and rejected -- are *not* resident, but they cost work, and the task
specifically wants those recorded.  So a :class:`Budget` has two ledgers:

* ``resident`` -- bytes currently held; must never exceed ``limit``.
* ``spend``    -- cumulative non-resident bytes materialised (decodes and
  re-encodes).  Only used when an experiment asks us to charge it.

A decision that would push ``resident`` over ``limit`` is refused with
:class:`BudgetExceeded`; callers either pick a cheaper plan or decline to
compress.
"""

from __future__ import annotations


class BudgetExceeded(RuntimeError):
    """A residency or spend request would exceed the configured limit."""


class Budget:
    def __init__(self, limit: int, charge_spend: bool = False):
        if limit < 0:
            raise ValueError("budget limit must be >= 0")
        self.limit = int(limit)
        self.charge_spend = bool(charge_spend)
        self.resident = 0
        self.peak = 0
        self.spend = 0
        #: per-reason spend breakdown, for the report
        self.spend_by_reason: dict[str, int] = {}

    # -- residency ------------------------------------------------------

    def fits(self, nbytes: int) -> bool:
        return self.resident + nbytes <= self.limit

    def headroom(self) -> int:
        return self.limit - self.resident

    def acquire(self, nbytes: int, reason: str = "") -> None:
        if nbytes < 0:
            raise ValueError("cannot acquire negative bytes")
        if not self.fits(nbytes):
            raise BudgetExceeded(
                f"resident would become {self.resident + nbytes} > limit "
                f"{self.limit} (request {nbytes} bytes{', ' + reason if reason else ''})"
            )
        self.resident += nbytes
        self.peak = max(self.peak, self.resident)

    def release(self, nbytes: int) -> None:
        if nbytes < 0:
            raise ValueError("cannot release negative bytes")
        self.resident = max(0, self.resident - nbytes)

    def resize(self, old: int, new: int) -> None:
        """Charge/release the delta for an in-place metadata change."""
        if new >= old:
            self.acquire(new - old)
        else:
            self.release(old - new)

    # -- spend ----------------------------------------------------------

    def charge(self, nbytes: int, reason: str) -> None:
        """Record non-resident work (a decode or a re-encode attempt)."""
        if nbytes < 0:
            raise ValueError("cannot charge negative bytes")
        self.spend += nbytes
        self.spend_by_reason[reason] = self.spend_by_reason.get(reason, 0) + nbytes
        if self.charge_spend and self.spend > self.limit:
            raise BudgetExceeded(
                f"cumulative spend {self.spend} > limit {self.limit} ({reason})"
            )

    # -- reporting ------------------------------------------------------

    def snapshot(self) -> dict:
        return {
            "limit": self.limit,
            "resident": self.resident,
            "peak": self.peak,
            "spend": self.spend,
            "spend_by_reason": dict(self.spend_by_reason),
        }

    def __repr__(self):  # pragma: no cover - debugging aid
        return (f"Budget(limit={self.limit}, resident={self.resident}, "
                f"peak={self.peak}, spend={self.spend})")
