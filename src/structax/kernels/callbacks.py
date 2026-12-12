"""Signatures for native user code passed across a kernel boundary."""

from typing import Any, Protocol, TypeVar, runtime_checkable

Array = Any
T = TypeVar("T", covariant=True)

# An Any *args/**kwargs pair describes a gradual parameter list. Callers can
# supply fixed-arity functions with exactly the number of extra inputs they bind.


@runtime_checkable
class ActionCallback(Protocol):
    """Apply a linear map to one vector or a block of columns."""

    def __call__(self, vector: Array, /, *inputs: Any, **kwargs: Any) -> Array: ...


@runtime_checkable
class TileCallback(Protocol):
    """Evaluate the matrix entries for two batches of points."""

    def __call__(self, rows: Array, columns: Array, /, *inputs: Any, **kwargs: Any) -> Array: ...


@runtime_checkable
class TreeCallback(Protocol[T]):
    """Evaluate a residual, objective or fixed-point map on a tree."""

    def __call__(self, state: Any, /, *parameters: Any, **kwargs: Any) -> T: ...


@runtime_checkable
class OperatorFactory(Protocol[T]):
    """Build a structured operator from native inputs."""

    def __call__(self, *inputs: Any, **kwargs: Any) -> T: ...
