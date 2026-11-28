"""Tables: ordered, immutable segments built from batches of rows.

A :class:`Table` is the thing a query runs against.  Rows arrive in batches;
each batch is cut into fixed-size segments.  Column dtypes are fixed at the
first batch that has data for a column, and later batches are coerced to that
dtype -- so a stream of batches where, say, ``tags`` has a different value
dictionary in each one is still a single well-typed column.

Nothing here knows about queries; see :mod:`vecstore.engine`.
"""

from __future__ import annotations

from . import dtypes
from .budget import Budget
from .segment import Segment


class Schema:
    def __init__(self, kinds: dict):
        self.kinds = dict(kinds)

    @property
    def names(self):
        return list(self.kinds)

    def kind(self, name: str) -> str:
        return self.kinds.get(name, dtypes.EMPTY)

    def __contains__(self, name):
        return name in self.kinds


class Table:
    """A collection of segments over one schema."""

    def __init__(self, schema: Schema | None = None, segment_size: int = 1024,
                 budget: Budget | None = None):
        if segment_size <= 0:
            raise ValueError("segment_size must be positive")
        self.schema = schema or Schema({})
        self.segment_size = segment_size
        self.budget = budget
        self.segments: list[Segment] = []
        self._n_rows = 0
        self._next_segment_id = 0
        self._offset_after: list[int] = []   # global offset before each segment

    # -- building -------------------------------------------------------

    @classmethod
    def from_columns(cls, columns: dict, segment_size: int = 1024,
                     budget: Budget | None = None, kinds: dict | None = None):
        table = cls(Schema(kinds or {}), segment_size=segment_size, budget=budget)
        table.add_batch(columns, kinds=kinds)
        return table

    def add_batch(self, columns: dict, kinds: dict | None = None):
        """Append one batch (name -> list of values); returns new segments."""
        names = list(columns)
        if not names:
            return []
        lengths = {len(columns[n]) for n in names}
        if len(lengths) != 1:
            raise ValueError(f"column lengths differ: {[(n, len(columns[n])) for n in names]}")
        n = lengths.pop()
        self._fix_schema(columns, kinds)
        data = {name: dtypes.coerce(columns[name], self.schema.kind(name))
                for name in names}
        created = []
        for start in range(0, n, self.segment_size):
            stop = min(start + self.segment_size, n)
            chunk = {name: data[name][start:stop] for name in names}
            seg = Segment.build(self._next_segment_id, chunk,
                                kinds={k: self.schema.kind(k) for k in names},
                                budget=self.budget)
            if self.budget is not None:
                seg.attach(self.budget)
            self._offset_after.append(self._n_rows)
            self.segments.append(seg)
            created.append(seg)
            self._next_segment_id += 1
            self._n_rows += seg.n
        return created

    def _fix_schema(self, columns, kinds):
        for name, rows in columns.items():
            declared = (kinds or {}).get(name)
            if declared is not None:
                declared = dtypes.normalize_dtype(declared)
                if self.schema.kind(name) == dtypes.EMPTY:
                    self.schema.kinds[name] = declared
                elif self.schema.kind(name) != declared:
                    raise ValueError(
                        f"column {name!r} is {self.schema.kind(name)} but batch "
                        f"declares {declared}")
                continue
            if self.schema.kind(name) != dtypes.EMPTY:
                continue
            inferred = dtypes.infer(rows)
            if inferred != dtypes.EMPTY:
                self.schema.kinds[name] = inferred
            else:
                self.schema.kinds.setdefault(name, dtypes.EMPTY)

    # -- access ---------------------------------------------------------

    @property
    def n_rows(self) -> int:
        return self._n_rows

    def segment_offset(self, index: int) -> int:
        return self._offset_after[index]

    def row_id(self, segment_index: int, local: int) -> int:
        return self._offset_after[segment_index] + local

    def decode(self, segment: Segment, names=None):
        if self.budget is not None:
            for name in (names or segment.columns):
                segment.decode(name)
            # decoding into a fresh dict costs transient memory; charge it
            transient = sum(segment.columns[name].n
                            for name in (names or segment.columns)) * 8
            self.budget.charge(transient, reason="decode")
        return {name: segment.decode(name) for name in (names or segment.columns)}

    def __repr__(self):  # pragma: no cover - debugging aid
        return (f"<Table rows={self._n_rows} segments={len(self.segments)} "
                f"cols={self.schema.names}>")
