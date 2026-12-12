"""The only policy a graph compiler needs from a decorated query builder."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(eq=False)
class ComputeBoundary:
    build_queries: Callable
    bind_factory: Callable
    execute: Callable
    trace: Any = None

    def __call__(self, receiver, args, kwargs):
        from .torch_capture import compiled_compute

        return compiled_compute(self, receiver, args, kwargs)
