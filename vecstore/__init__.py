"""vecstore: a compressed page store with exact, adaptive vector scans.

Public surface:

* :class:`~vecstore.store.Table` -- build a table from batches of rows.
* :func:`~vecstore.execution.run_query` -- run a conjunction of predicates.
* :class:`~vecstore.predicate.Predicate` -- one comparison.
* :class:`~vecstore.budget.Budget` -- the resident-memory limit.
* :func:`~vecstore.reference.scan_pointwise` -- the row-at-a-time oracle.
"""

from .budget import Budget, BudgetExceeded
from .engine import Engine, QueryStats, run_query
from .predicate import Predicate
from .reference import scan_pointwise
from .store import Table

__all__ = [
    "Budget",
    "BudgetExceeded",
    "Engine",
    "Predicate",
    "QueryStats",
    "Table",
    "run_query",
    "scan_pointwise",
]
