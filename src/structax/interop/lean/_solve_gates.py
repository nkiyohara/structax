"""Bind the solve kernel, original residual, status joins and public masks."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import reduce
from math import isnan
from operator import add

import numpy as np

from ... import checks
from ... import kernels as k
from ...calculus.cancellation import survives_cancellation
from ...calculus.kronecker import aligned_axes
from ...errors import Unsupported
from ...ir import Builder, Output, Program, Value
from ...ir.layout import InputLayout, bind_inputs
from ...operators import Dense, Kronecker, Operator, Sum
from ...operators.helpers import weight_value
from ._kernel import Factors, Graph, _exact, _sizes, require
from ._status import Site, status_lowering
from ._templates import let_body
from ._tensor import _shape


@dataclass(frozen=True)
class Boundary:
    diagonal: Value
    divisor: Value
    answer: Value
    reapplied: Value
    gates: str


def _success(graph: Graph, condition: Value, columns) -> Value:
    status, zero = graph.read(condition, "eq", 2)
    require(
        _shape(condition) == columns
        and condition.dtype == np.dtype(bool)
        and _exact(graph.literal(zero, np.dtype("int32")), 0),
        "status compared to OK",
    )
    return status


def _starts_ok(graph: Graph, v: Value, columns: tuple[int, ...]) -> bool:
    """An initial OK status, for all columns at once or for each one, reports no check."""
    ins = graph.defs.get(v)
    if ins is None:
        return False
    if ins.op == "constant":
        require(_exact(graph.literal(v, np.dtype("int32")), 0), "an OK status")
        return True
    if ins.op == "zeros":
        shape = dict(ins.static).get("shape")
        graph.read(v, "zeros", 0, dtype=np.dtype("int32"), shape=shape)
        require(
            _sizes(shape) == _shape(v) in ((), columns) and v.dtype == np.dtype("int32"),
            "an OK status of its declared shape, with one entry or one for each column",
        )
        return True
    return False


def read_together(found: Collection[Value], joined: Mapping[Value, Value]) -> None:
    """A check joined with a site is read exactly where that site is."""
    require(
        all((check in found) == (site in found) for check, site in joined.items()),
        "joined checks that are read together",
    )


@dataclass(frozen=True)
class ResultGates:
    subject: Value
    guarded: Value
    prior: Value
    final: Value
    reported: Value
    mask: Value

    def site_groups(self, graph: Graph, known: Collection[Value]) -> tuple[list[Value], ...]:
        """Read the prior, guard, reported status and mask with the same scope checks."""
        columns = _shape(self.reported)

        def leaves(v: Value) -> list[Value]:
            if _starts_ok(graph, v, columns):
                return []
            require(
                _shape(v) in ((), columns)
                and v.dtype == np.dtype("int32")
                and v.per_column == (bool(v.shape) or v is self.final),
                "status joins preserving the scalar or per-column status scope",
            )
            if v in known:
                return [v]
            ins = graph.defs.get(v)
            if not columns and ins is not None and ins.op == "max":
                (scalar,) = graph.read(v, "max", 1)
                require(scalar is self.final, "a reduction of the final scalar test")
                return leaves(scalar)
            lhs, rhs = graph.read(v, "maximum", 2)
            require(bool(v.shape) == bool(lhs.shape or rhs.shape), "column-preserving joins")
            return leaves(lhs) + leaves(rhs)

        ports = ((self.prior,), self.guarded.guards, (self.reported,), (self.mask,))
        return tuple([s for v in port for s in leaves(v)] for port in ports)

    def wires(
        self, graph: Graph, sites: dict[str, Value], joined: Mapping[Value, Value] | None = None
    ) -> str:
        """Flatten only pointwise maxima. Lean compares the four sets of sites.

        `joined` maps a check to the site whose code also covers it. Each port must read
        both or neither, so the code of that site is the maximum of the two.
        """
        labels = {v: name for name, v in sites.items()}
        partners = dict(joined or {})
        require(
            len(labels) == len(sites)
            and partners.keys().isdisjoint(labels)
            and set(partners.values()) <= labels.keys(),
            "distinct status observations",
        )

        def port(found: list[Value]) -> str:
            read_together(found, partners)
            return "[" + ", ".join("." + labels[s] for s in found if s in labels) + "]"

        groups = self.site_groups(graph, labels.keys() | partners.keys())
        return "⟨" + ",\n    ".join(map(port, groups)) + "⟩"


def result_gates(graph: Graph, record: Output, shape: tuple[int, ...], dtype) -> ResultGates:
    """Read the actual result. Its finite test must observe exactly the masked subject."""
    v = record.value
    if not isinstance(v, Value):
        raise Unsupported("Expected a single array result")
    condition, guarded, sentinel = graph.read(v, "where", 3)
    subject = graph.unguard(guarded)
    columns = shape[1:]
    nan = graph.literal(sentinel, dtype)
    require(
        _shape(v) == _shape(guarded) == shape
        and v.dtype == guarded.dtype == dtype
        and v.guards == tuple(dict.fromkeys((*condition.guards, *guarded.guards)))
        and guarded.guards[:-1] == subject.guards
        and type(nan) is float
        and isnan(nan),
        "one final guard with a NaN failure mask",
    )
    final = guarded.guards[-1]
    (test,) = graph.read(final, "check", 1, otherwise=2)
    ok, finite, skip = graph.read(test, "where", 3)
    mask = _success(graph, condition, columns)
    prior = _success(graph, ok, columns)
    require(
        final.per_column
        and test.dtype == np.dtype(bool)
        and _shape(test)
        == _shape(final)
        == _shape(mask)
        == _shape(prior)
        == _shape(record.status)
        == columns
        and graph.literal(skip, np.dtype(bool)) is True,
        "the final finite check and status for that output",
    )
    with Builder((subject,), default_dtype=dtype) as trace:
        holds = k.isfinite(subject)
        if columns:
            holds = k.all(holds, axis=(0,))
        expected = k.logical_and(True, holds)
    graph.match(trace, ((expected, finite),))
    return ResultGates(subject, guarded, prior, final, record.status, mask)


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
        valid = metrics[0] <= checks.solve_tolerance(int(b.shape[0]), b.dtype)
    pairs = tuple((ref, out) for ref, (_, out) in zip(metrics, record.diagnostics, strict=True))
    return graph.match(trace, (*pairs, (valid, residual)), holes=(ax,))[ax]


def _signals(graph: Graph, sites: dict[str, Value], output: ResultGates) -> str:
    codes = {code: name for name, code in sites.items()}
    guarded, reported, mask = output.guarded, output.reported, output.mask
    columns = _shape(guarded)[1:]

    def site(v: Value) -> Site | None:
        name = codes.get(v)
        if name is None:
            return None
        flag = "t." + {"finiteSolve": "finite", "upper": "pivots"}.get(name, name)
        return Site(flag, output.prior if name == "finiteSolve" else None)

    lines: list[str] = []
    status = status_lowering(graph, columns, site, lines)
    require(_shape(mask) == _shape(reported) == columns, "column status and mask")
    guard = status(guarded.guards[0])
    for code in guarded.guards[1:]:
        guard = f"(max {guard} {status(code)})"
    return let_body(lines, f"({guard}, {status(reported)}, {status(mask)})")


def divisor_test(graph: Graph, divisor: Value, protected: Value, site: Value) -> None:
    """The site tests each divisor entry, and a failed entry is replaced by one."""
    with Builder((divisor,), default_dtype=divisor.dtype) as trace:
        nonzero = k.logical_and(k.isfinite(divisor), k.ne(divisor, 0))
        safe = k.where(nonzero, divisor, 1)
        resolved = trace.emit("check", k.all(nonzero), otherwise=2)[0]
    graph.match(trace, ((safe, protected), (resolved, site)))


def cancellation_test(
    graph: Graph, a: Sum, total: Value, terms: tuple[Value, ...], status: Value
) -> None:
    """Every sum of two joint eigenvalues keeps digits beyond the rounding of its terms."""
    axes = aligned_axes(a)
    with Builder((total, *terms), default_dtype=total.dtype) as trace:
        sizes = reduce(add, map(k.abs, terms))
        holds = survives_cancellation(total, sizes, axes, every=True)
        expected = trace.emit("check", holds, otherwise=2)[0]
    graph.match(trace, ((expected, status),))


def row_test(graph: Graph, a: Sum, inputs: tuple[Value, ...], status: Value) -> frozenset[Value]:
    """No row of the pencil cancels, from its products with three vectors on each axis.

    This returns the registers of the predicate, whose reshapes are not casts of the plan.
    """
    dtype = a.dtype
    with Builder(inputs, default_dtype=dtype) as trace:
        rates = k.constant(value=(1.0, 2**0.5, 3**0.5), dtype=dtype)

        def columns(x: Operator) -> Value:
            assert isinstance(x, Dense)
            steps = k.arange(n=int(x.shape[0]))[:, None]
            return x.matrix @ k.astype(2 + k.cos(steps * rates), dtype=dtype)

        terms = []
        for weight, term in zip(a.weights, a.terms, strict=True):
            assert isinstance(term, Kronecker)
            left, right = map(columns, term.factors)
            rows = k.reshape(
                left[:, None] * right[None], shape=(left.shape[0] * right.shape[0], -1)
            )
            terms.append(weight_value(weight, dtype) * rows)
        largest = k.max(k.abs(reduce(add, terms)), axis=1)
        sizes = k.max(reduce(add, map(k.abs, terms)), axis=1)
        holds = survives_cancellation(largest, sizes, aligned_axes(a), every=True)
        expected = trace.emit("check", holds, otherwise=2)[0]
    return frozenset(graph.match(trace, ((expected, status),)).values())


def verify_positive(trace: Builder, holds: Value) -> Value:
    return trace.emit("verify", holds, property="positive_definite", otherwise=3)[0]


def _kernel_tests(
    graph: Graph, f: Factors, d: Value, sites: dict[str, Value]
) -> tuple[Value, Value]:
    """Check the protected divisor and the numerical tests on the actual factors."""
    candidates = [
        i.inputs[0]
        for i in graph.body
        if i.op == "getitem"
        and graph.defs.get(i.inputs[0])
        and graph.defs[i.inputs[0]].op == "where"
    ]
    require(len(candidates) == 1, "one protected row divisor")
    divisor = candidates[0]
    require(f.guarded.guards == (sites["base"], sites["factors"]), "shared factor guards")
    pivots = ("upper",) if f.rows is not None else ("lower", "upper")
    required = (*f.guarded.guards, *(sites[name] for name in pivots))
    require(f.solution.guards == required, "all substitution checks")
    diagonal = d
    pairs: list[tuple[Value, Value]] = []
    with Builder((d, f.core, f.packed, f.guarded), default_dtype=d.dtype) as trace:
        nonzero = k.logical_and(k.isfinite(d), k.ne(d, 0))
        safe = k.where(nonzero, d, 1)
        base = trace.emit("check", k.all(nonzero), otherwise=2)[0]
        finite = k.all(k.isfinite(f.packed))
        diag = k.abs(k.diagonal(f.guarded))
        if f.rows is not None:
            factors = trace.emit("check", finite, otherwise=2)[0]
            scale = k.max(k.abs(k.triu(f.guarded)), axis=1)
        else:
            real = k.eq(k.imag(d), 0)
            positive = k.all(k.logical_and(k.logical_and(k.isfinite(d), d > 0), real))
            base = k.maximum(base, verify_positive(trace, positive))
            factors = k.where(k.all(k.isfinite(f.core)), verify_positive(trace, finite), 2)
            require(
                f.intermediate is not None
                and f.intermediate.guards == (*f.guarded.guards, sites["lower"]),
                "guarded forward substitution",
            )
            lower = k.abs(k.tril(f.guarded))
            scale = k.max(lower, axis=0)
            forward = checks.resolved(diag, k.max(lower, axis=1))
            left = trace.emit("check", forward, otherwise=2)[0]
            # The promised diagonal also carries a nonnegative check on reapplication.
            action = [
                i.inputs[0] for i in graph.body if i.op == "getitem" and i.inputs[0] is not divisor
            ]
            require(len(action) == 1 and graph.unguard(action[0]) is d, "the original diagonal")
            diagonal = action[0]
            valid = k.all(k.logical_and(k.logical_and(d >= 0, real), k.isfinite(d)))
            check = trace.emit("check", valid, otherwise=3)[0]
            expected = trace.emit("guard", d, check)[0]
            pairs.extend(((left, sites["lower"]), (expected, diagonal)))
        upper = trace.emit("check", checks.resolved(diag, scale), otherwise=2)[0]
    pairs.extend(
        [
            (safe, divisor),
            (base, sites["base"]),
            (factors, sites["factors"]),
            (upper, sites["upper"]),
        ]
    )
    graph.match(trace, tuple(pairs))
    return diagonal, divisor


def boundary(
    graph: Graph,
    program: Program,
    layout: InputLayout,
    factors: Factors,
    d: Value,
    b: Value,
    record: Output,
    *,
    joint: bool = False,
) -> Boundary:
    output = result_gates(graph, record, _shape(b), b.dtype)
    x = graph.unguard(output.subject)
    names = ["base", "factors"]
    if factors.rows is None:
        names.append("lower")
    names.extend(("upper", "residual", "finiteSolve"))
    require(len(output.guarded.guards) == len(names), "all solve checks")
    sites = dict(zip(names, output.guarded.guards, strict=True))
    residual = sites["residual"]
    require(residual.per_column and _shape(residual) == _shape(b)[1:], "a per-column residual")
    (holds,) = graph.read(residual, "check", 1, otherwise=2)
    reapplied = _metrics(graph, program, layout, x, b, record, holds)
    diagonal, divisor = _kernel_tests(graph, factors, d, sites)
    gates = output.wires(graph, sites) if joint else _signals(graph, sites, output)
    return Boundary(diagonal, divisor, x, reapplied, gates)
