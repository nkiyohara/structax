"""One status lowering shared by the diagonal and solve checkers.

Each checker names its observation sites. The initial status, pointwise joins
and the scalar reduction are lowered here once. Every static argument is
compared by type and value, so 0.0 or False never stands for a status code.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ...ir import Value
from ...result import Status
from ._kernel import Graph, require
from ._templates import status_reader
from ._tensor import _shape

FAILED = int(Status.UNRESOLVED)


@dataclass(frozen=True, slots=True)
class Site:
    """A check observed by the status. A finite-result test runs only after `prior` succeeds."""

    flag: str
    prior: Value | None = None


def status_lowering(
    graph: Graph,
    columns: tuple[int, ...],
    site: Callable[[Value], Site | None],
    lines: list[str],
) -> Callable[[Value], str]:
    """Bind each status once. A scalar join is accepted only for a scalar output status."""

    def lower(v: Value) -> str:
        require(
            v.dtype == np.dtype("int32")
            and _shape(v) in ((), columns)
            and (not columns or v.per_column == bool(v.shape)),
            "scalar or per-column statuses",
        )
        observed = site(v)
        if observed is not None:
            flag = observed.flag
            if observed.prior is not None:
                flag = f"(if {visit(observed.prior)} = 0 then {flag} else true)"
            return f"if {flag} then 0 else {FAILED}"
        ins = graph.defs.get(v)
        op = None if ins is None else ins.op
        if op == "constant" and not columns:
            value = graph.literal(v, np.dtype("int32"))
            require(type(value) is int and value == Status.OK, "an initially successful status")
            return "0"
        if op == "max" and not columns:
            (source,) = graph.read(v, "max", 1)
            require(not source.shape, "a scalar status reduction")
            return visit(source)
        lhs, rhs = graph.read(v, "maximum", 2)
        require(bool(v.shape) == bool(lhs.shape or rhs.shape), "column-preserving joins")
        return f"max {visit(lhs)} {visit(rhs)}"

    visit = status_reader(lines, lower)
    return visit
