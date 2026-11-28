"""Fragment summaries used to rule out pages a target array cannot hit.

The right primitive for "does this page contain any of these values?" is a
*positive-only* membership structure: it must never say "absent" for an
element that is present (no false negatives), and may lie the other way (false
positives) at a bounded rate.  A bottom-k MinHash sketch -- which estimates
set similarity -- is the wrong tool: it only stores the *k smallest* hashes and
therefore cannot prove that some arbitrary element is missing.  Here we use

* an **exact set** for small pages, so their summaries are lossless, and
* a **Bloom filter** for large pages, sized from the distinct count and the
  budget, with ``k`` probes derived from the value's 64-bit hash.

Both expose ``may_hit(hashes)``.  ``False`` is a proof of disjointness and the
page is skipped without decoding a single row; ``True`` means "scan it".
"""

from __future__ import annotations

import math

import numpy as np

MASK64 = (1 << 64) - 1


class ExactSummary:
    """All distinct element hashes, stored inline.  No false positives."""

    kind = "exact"

    def __init__(self, hashes: np.ndarray):
        self._sorted = np.unique(np.asarray(hashes, dtype=np.uint64))
        self.distinct = len(self._sorted)

    def nbytes(self) -> int:
        return self._sorted.nbytes + 8

    def may_hit(self, query_hashes) -> bool:
        q = np.asarray(query_hashes, dtype=np.uint64)
        if len(q) == 0 or self.distinct == 0:
            return False
        pos = np.searchsorted(self._sorted, q)
        pos = np.clip(pos, 0, self.distinct - 1)
        return bool(np.any(self._sorted[pos] == q))


class BloomSummary:
    """A Bloom filter over element hashes.

    ``bits``/``probes`` are chosen by :func:`plan_bloom`.  ``fp_rate`` is the
    analytic false-positive probability for the realised sizing.
    """

    kind = "bloom"

    def __init__(self, bits: np.ndarray, probes: int, distinct: int, nbits: int):
        self._bits = bits              # packed uint8
        self.probes = int(probes)
        self.distinct = int(distinct)
        self.nbits = int(nbits)
        self.fp_rate = _fp_rate(self.nbits, self.distinct, self.probes)

    # -- construction ---------------------------------------------------

    @classmethod
    def build(cls, hashes: np.ndarray, nbits: int, probes: int) -> "BloomSummary":
        distinct = len(hashes)
        nbits = max(8, int(nbits))
        bits = np.zeros((nbits + 7) // 8, dtype=np.uint8)
        idx = _probe_indices(hashes, nbits, probes)
        if idx.size:
            flat = idx.reshape(-1)
            bytes_ = flat >> 3
            masks = (np.uint8(1) << (flat & 7).astype(np.uint8))
            np.bitwise_or.at(bits, bytes_, masks)
        return cls(bits, probes, distinct, nbits)

    # -- queries --------------------------------------------------------

    def nbytes(self) -> int:
        return self._bits.nbytes + 8

    def may_hit(self, query_hashes) -> bool:
        q = np.asarray(query_hashes, dtype=np.uint64)
        if len(q) == 0 or self.distinct == 0:
            return False
        idx = _probe_indices(q, self.nbits, self.probes)
        if idx.size == 0:
            return False
        bytes_ = idx >> 3
        masks = (np.uint8(1) << (idx & 7).astype(np.uint8))
        seen = (self._bits[bytes_] & masks) == masks
        # a value *might* be present iff all of its probes are set
        return bool(np.any(seen.all(axis=1)))


def _probe_indices(hashes, nbits: int, probes: int) -> np.ndarray:
    h = np.asarray(hashes, dtype=np.uint64)
    if len(h) == 0:
        return np.empty((0, probes), dtype=np.int64)
    delta = ((h >> np.uint64(33)) | np.uint64(1))
    steps = np.arange(probes, dtype=np.uint64)[None, :]
    raw = h[:, None] + steps * delta[:, None]
    return (raw % np.uint64(nbits)).astype(np.int64)


def _fp_rate(nbits: int, distinct: int, probes: int) -> float:
    if nbits <= 0 or distinct <= 0:
        return 0.0
    return float((1.0 - math.exp(-probes * distinct / nbits)) ** probes)


def plan_bloom(distinct: int, budget_bytes: int) -> tuple[int, int]:
    """Choose Bloom ``(nbits, probes)`` for ``distinct`` elements within
    ``budget_bytes``.

    The textbook optimum is ``probes = ln2 * m/n``; we cap at 7 (beyond that
    the probe cost dominates) and never allocate fewer than 8 bits per
    element, so a dense page keeps a useful false-positive rate.
    """
    if distinct <= 0:
        return 8, 1
    ceiling_bits = max(8, budget_bytes * 8)
    target = max(8 * distinct, 32)
    nbits = min(ceiling_bits, target)
    probes = max(1, min(7, int(round(math.log(2) * nbits / max(1, distinct)))))
    return int(nbits), probes


class Summary:
    """Facade choosing exact vs Bloom storage for a page's element hashes."""

    #: at or below this many distinct hashes, store them all (lossless)
    EXACT_LIMIT = 64

    def __init__(self, inner, budget_bytes: int):
        self.inner = inner
        self._budget_bytes = int(budget_bytes)

    @classmethod
    def build(cls, unique_sorted, budget_bytes: int) -> "Summary":
        uniq = np.asarray(unique_sorted, dtype=np.uint64)
        if len(uniq) <= cls.EXACT_LIMIT:
            inner = ExactSummary(uniq)
            return cls(inner, inner.nbytes())
        nbits, probes = plan_bloom(len(uniq), budget_bytes)
        inner = BloomSummary.build(uniq, nbits, probes)
        return cls(inner, inner.nbytes())

    def nbytes(self) -> int:
        return self.inner.nbytes() + 8

    def may_hit(self, query_hashes) -> bool:
        return self.inner.may_hit(query_hashes)

    @property
    def fp_rate(self) -> float:
        return getattr(self.inner, "fp_rate", 0.0)

    @property
    def distinct(self) -> int:
        return self.inner.distinct

    def __repr__(self):  # pragma: no cover - debugging aid
        return (f"<Summary {self.inner.kind} distinct={self.distinct} "
                f"bytes={self.nbytes()} fp={self.fp_rate:.2e}>")
