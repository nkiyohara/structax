"""Recover the observations and actual status joins around a pivoted solve."""

from dataclasses import dataclass
from math import isnan

import numpy as np

from ... import checks
from ... import kernels as k
from ...errors import Unsupported
from ...ir import Builder, Output, Program, Value
from ...ir.layout import InputLayout, bind_inputs
from ._kernel import Graph, PivotedSolve, require
from ._tensor import _shape


@dataclass(frozen=True)
class Boundary:
    divisor: Value
    answer: Value
    reapplied: Value
    gates: str


def _success(graph: Graph, condition: Value, columns) -> Value:
    status, zero = graph.read(condition, "eq", 2)
    require(
        _shape(condition) == columns
        and condition.dtype == np.dtype(bool)
        and graph.literal(zero, np.dtype("int32")) == 0,
        "column success compared to OK",
    )
    return status


def _checks(graph: Graph, columns, diagonal_test: Value) -> dict[str, tuple[Value, Value]]:
    """Identify candidate sites by their reduction. The actual operands are checked below."""
    sites = {}
    for ins in graph.body:
        if ins.op != "check":
            continue
        (code,) = ins.outputs
        (test,) = graph.read(code, "check", 1, otherwise=2)
        producer = graph.defs[test]
        if producer.op == "all":
            (pred,) = graph.read(test, "all", 1)
            if pred is diagonal_test:
                name = "base"
            elif graph.defs[pred].op == "isfinite":
                name = "factors"
            else:
                name = "pivots"
        elif producer.op == "where":
            name = "finite"
        else:
            name = "residual"
        local = name in ("finite", "residual")
        require(
            name not in sites
            and code.per_column == local
            and code.dtype == np.dtype("int32")
            and test.dtype == np.dtype(bool)
            and _shape(test) == _shape(code)
            and _shape(code) == (columns if local else ()),
            "one scoped observation per test",
        )
        sites[name] = (test, code)
    require(sites.keys() == {"base", "factors", "pivots", "residual", "finite"}, "all five tests")
    return sites


def _roots(graph: Graph, record: Output, b: Value) -> tuple[Value, Value, Value, Value]:
    v = record.value
    if not isinstance(v, Value):
        raise Unsupported("Expected one matrix solve result")
    condition, guarded, sentinel = graph.read(v, "where", 3)
    finite_subject = graph.unguard(guarded)
    answer = graph.unguard(finite_subject)
    nan = graph.literal(sentinel, b.dtype)
    require(
        _shape(v) == _shape(b) == _shape(answer)
        and v.dtype == b.dtype == answer.dtype
        and v.guards == guarded.guards
        and type(nan) is float
        and isnan(nan),
        "a guarded solution with NaN failure columns",
    )
    return answer, guarded, finite_subject, _success(graph, condition, _shape(b)[1:])


def _metrics(
    graph: Graph,
    program: Program,
    layout: InputLayout,
    x: Value,
    b: Value,
    record: Output,
    residual: Value,
) -> Value:
    """Find the original action by matching all outputs of the scaled norm computation."""
    names = ("backward_error", "residual_norm", "rhs_norm")
    require(tuple(name for name, _ in record.diagnostics) == names, "per-column solve diagnostics")
    ax = Value(b.shape, b.dtype)
    with Builder((*program.inputs, x, ax), default_dtype=b.dtype) as trace:
        a = bind_inputs(layout, program.inputs).operator.operand
        metrics = checks.backward_error_metrics(ax, x, b, a.norm_bounds().lower)
        valid = metrics[0] <= checks.tolerance(int(b.shape[0]), b.dtype)
    pairs = tuple((ref, out) for ref, (_, out) in zip(metrics, record.diagnostics, strict=True))
    return graph.match(trace, (*pairs, (valid, residual)), holes=(ax,))[ax]


def _gates(graph: Graph, sites, guarded: Value, reported: Value, mask: Value, prior: Value) -> str:
    codes = {code: name for name, (_, code) in sites.items()}
    columns = _shape(guarded)[1:]

    names: dict[Value, str] = {}
    lines = []

    def status(v: Value) -> str:
        if v in names:
            return names[v]
        require(
            _shape(v) in ((), columns)
            and v.per_column == bool(v.shape)
            and v.dtype == np.dtype("int32"),
            "a scalar or column status",
        )
        if v not in codes:
            lhs, rhs = graph.read(v, "maximum", 2)
            require(bool(v.shape) == bool(lhs.shape or rhs.shape), "column-preserving joins")
            term = f"max {status(lhs)} {status(rhs)}"
        else:
            name = codes[v]
            flag = f"t.{name}"
            if name == "finite":
                flag = f"(if {status(prior)} = 0 then {flag} else true)"
            term = f"if {flag} then 0 else 2"
        names[v] = result = f"s{len(names)}"
        lines.append(f"  let {result} : ℕ := {term}")
        return result

    require(_shape(mask) == _shape(reported) == columns, "column status and mask")
    guard = status(guarded.guards[0])
    for code in guarded.guards[1:]:
        guard = f"(max {guard} {status(code)})"
    lines.append(f"  ({guard}, {status(reported)}, {status(mask)})")
    return "\n".join(lines)


def boundary(
    graph: Graph, program: Program, layout: InputLayout, lu: PivotedSolve, d: Value, b: Value
) -> Boundary:
    record = program.results[0]
    columns = _shape(b)[1:]
    protected = [i.outputs[0] for i in graph.body if i.op == "where" and i.inputs[1] is d]
    require(len(protected) == 1, "one protected row divisor")
    (divisor,) = protected
    sites = _checks(graph, columns, graph.defs[divisor].inputs[0])
    x, guarded, subject, mask = _roots(graph, record, b)
    reapplied = _metrics(graph, program, layout, x, b, record, sites["residual"][0])
    # Bind the diagonal test to the exact divisor and the two LU tests to the packed result.
    _, base = sites["base"]
    _, factors = sites["factors"]
    _, pivots = sites["pivots"]
    require(
        set(lu.guarded.guards) == {base, factors}
        and set(subject.guards) == {base, factors, pivots, sites["residual"][1]},
        "the base, LU and residual guards",
    )
    with Builder((d, lu.packed, lu.guarded, subject), default_dtype=d.dtype) as trace:
        nonzero = k.logical_and(k.isfinite(d), k.ne(d, 0))
        safe = k.where(nonzero, d, 1)
        factor_ok = k.all(k.isfinite(lu.packed))
        diag = k.abs(k.diagonal(lu.guarded))
        pivot_ok = checks.resolved(diag, k.max(k.abs(k.triu(lu.guarded)), axis=1))
        base_ok = k.all(nonzero)
        finite = k.all(k.isfinite(subject), axis=(0,))
    ok, test, skip = graph.read(sites["finite"][0], "where", 3)
    initial, reduction = graph.read(test, "logical_and", 2)
    require(
        graph.literal(initial, np.dtype(bool)) is True
        and graph.literal(skip, np.dtype(bool)) is True
        and _shape(test) == columns
        and test.dtype == np.dtype(bool),
        "a column-wise finite test on successful columns",
    )
    graph.match(
        trace,
        (
            (safe, divisor),
            (base_ok, sites["base"][0]),
            (factor_ok, sites["factors"][0]),
            (pivot_ok, sites["pivots"][0]),
            (finite, reduction),
        ),
    )
    prior = _success(graph, ok, columns)
    gates = _gates(graph, sites, guarded, record.status, mask, prior)
    return Boundary(divisor, x, reapplied, gates)
