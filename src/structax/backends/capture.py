"""The only policy a graph compiler needs from a decorated query builder."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ComputeBoundary:
    build_queries: Callable
    bind_factory: Callable
    execute: Callable
