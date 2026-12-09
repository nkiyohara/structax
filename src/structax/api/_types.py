"""Recursive query and result tree annotations shared by API entry points."""

from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias, TypeVar

from ..algebra import OpenHypergraph
from ..answers import Result
from ..planner.structure import (
    Batch,
)
from ..queries import Query

Queries: TypeAlias = (
    OpenHypergraph | Query | tuple["Queries", ...] | list["Queries"] | Mapping[Any, "Queries"]
)
_Tree = TypeVar("_Tree", bound=Queries)
_QueryRoot: TypeAlias = Queries | list[_Tree] | Batch
Results: TypeAlias = Result[Any] | Sequence["Results"] | Mapping[Any, "Results"]
_K = TypeVar("_K")
_Q = TypeVar("_Q", bound=Query)
