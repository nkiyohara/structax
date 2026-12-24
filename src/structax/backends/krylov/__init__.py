"""Krylov recurrences with backend-supplied control flow and array updates."""

from dataclasses import dataclass, field
from typing import Any

from .functions import Functions
from .solvers import Solvers
from .spectral import Spectral

__all__ = ["Krylov"]


@dataclass(frozen=True)
class Krylov(Solvers, Spectral, Functions):
    xp: Any
    asarray: Any = field(kw_only=True)
    accuracy: Any = field(kw_only=True)
    while_loop: Any
    map: Any
    set_at: Any
    cond: Any
    sequential_map: Any = None
