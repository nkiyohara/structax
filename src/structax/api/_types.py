"""Recursive query and result tree annotations shared by API entry points."""

from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias, TypeVar

from ..algebra import TensorNetwork
from ..planner.structure import (
    Batch,
)
from ..queries import Query
from ..result import Result

QueryTree: TypeAlias = (
    TensorNetwork | Query | tuple["QueryTree", ...] | list["QueryTree"] | Mapping[Any, "QueryTree"]
)
_Tree = TypeVar("_Tree", bound=QueryTree)
_QueryRoot: TypeAlias = QueryTree | list[_Tree] | Batch
ResultTree: TypeAlias = Result[Any] | Sequence["ResultTree"] | Mapping[Any, "ResultTree"]
_K = TypeVar("_K")
_Q = TypeVar("_Q", bound=Query)
