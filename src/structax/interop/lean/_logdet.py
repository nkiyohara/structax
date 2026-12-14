"""Read the scalar arithmetic and domain checks from a shared Woodbury factorization."""

from dataclasses import dataclass, field

import numpy as np

from ... import checks
from ... import kernels as k
from ...errors import Unsupported
from ...ir import Builder, Output, Value
from ._kernel import Factors, Graph, require
from ._registers import real_ratio
from ._solve_gates import result_gates, verify_positive
from ._tensor import _shape


@dataclass
class _Scalars:
    """Translate scalar operators, binding each reduction to its own SSA operand."""

    graph: Graph
    factors: Factors
    d: Value
    sites: dict[str, Value]
    leaves: dict[str, Value] = field(default_factory=dict)

    def _vector(self, guarded: Value) -> str:
        v = self.graph.unguard(guarded)
        if v is self.d:
            require(
                self.factors.rows is not None and guarded.guards == (self.sites["finiteBase"],),
                "the finite base of the LU update",
            )
            return "Base"
        require(
            self.graph.read(v, "diagonal", 1) == (self.factors.guarded,)
            and _shape(v) == _shape(self.factors.core)[:1]
            and v.dtype == self.d.dtype
            and guarded.guards == (*self.factors.guarded.guards, self.sites["finiteDiag"]),
            "the guarded diagonal of the shared factor",
        )
        return "Lower" if self.factors.rows is None else "Upper"

    def _reduction(self, v: Value, op: str) -> str:
        graph, d = self.graph, self.d
        if op == "astype":
            (sign,) = graph.read(v, op, 1, dtype=d.dtype)
            require(
                not sign.shape
                and sign.dtype == np.dtype("int32")
                and graph.read(sign, "permutation_sign", 1) == (self.factors.rows,),
                "the sign of the solve's row permutation",
            )
            return "parity"
        (vector,) = graph.read(v, op, 1)
        require(vector.dtype == d.dtype, "a real reduction")
        if op == "prod":
            x, divisor = graph.read(vector, "div", 2)
            with Builder((x,), default_dtype=d.dtype) as trace:
                absolute = k.abs(x)
                safe = k.where(absolute > 0, absolute, 1)
            graph.match(trace, ((safe, divisor),))
            require(vector.shape == x.shape and self.factors.rows is not None, "a phase vector")
            return "phase" + self._vector(x)
        (arg,) = graph.read(vector, "log", 1)
        require(arg.shape == vector.shape and arg.dtype == d.dtype, "an elementwise logarithm")
        if arg in graph.defs and graph.defs[arg].op == "where":
            with Builder((d,), default_dtype=d.dtype) as trace:
                protected = k.where(d > 0, d, 1)
            graph.match(trace, ((protected, arg),))
            return "logPositive"
        (x,) = graph.read(arg, "abs", 1)
        require(x.shape == arg.shape, "absolute values of a diagonal")
        return "log" + self._vector(x)

    def read(self, v: Value) -> str:
        require(not v.shape and v.dtype == self.d.dtype, "a real scalar")
        ins = self.graph.defs.get(v)
        if ins is None:
            raise Unsupported("Expected a scalar instruction")
        op = ins.op
        if op in ("add", "mul"):
            a, b = self.graph.read(v, op, 2)
            return f"(.{op} {self.read(a)} {self.read(b)})"
        if op == "constant":
            z = self.graph.literal(v, self.d.dtype)
            num, den = real_ratio(z, self.d.dtype)
            require(den == 1, "an integer scalar multiplier")
            return f"(.literal ({num}))"
        if op in ("sum", "prod", "astype"):
            name = self._reduction(v, op)
            require(self.leaves.setdefault(name, v) is v, "one register per reduction")
            return "." + name
        raise Unsupported(f"No checked logdet reduction for {op}")

    def lu(self, subject: Value) -> tuple[str, str]:
        graph, d, sites = self.graph, self.d, self.sites
        magnitude = graph.unguard(subject)
        value = self.read(graph.unguard(magnitude))
        # The sign, including parity, is a separate operand of the positivity test.
        sign = Value((), d.dtype)
        with Builder((d, sign), default_dtype=d.dtype) as trace:
            ok = k.abs(sign - 1) <= checks.structure_tolerance(int(d.shape[0]), d.dtype)
            positive = trace.emit("check", ok, otherwise=3)[0]
            finite = trace.emit("check", k.all(k.isfinite(d)), otherwise=2)[0]
        bound = graph.match(
            trace, ((positive, sites["positive"]), (finite, sites["finiteBase"])), holes=(sign,)
        )
        phase = bound[sign]
        require(
            phase.guards == magnitude.guards == subject.guards[:-1],
            "shared sign and magnitude guards",
        )
        expression = self.read(graph.unguard(phase))
        base = self.leaves.get("phaseBase")
        if base is None:
            raise Unsupported("Missing base phase")
        with Builder((base,), default_dtype=d.dtype) as trace:
            valid = trace.emit("check", k.abs(base) > 0, otherwise=2)[0]
        graph.match(trace, ((valid, sites["domain"]),))
        return value, f"(some {expression})"

    def cholesky(self, subject: Value) -> tuple[str, str]:
        graph, d, sites = self.graph, self.d, self.sites
        total = graph.unguard(subject)
        base, small = graph.read(total, "add", 2)
        require(
            not total.shape
            and total.dtype == d.dtype
            and base.guards == (sites["domain"], sites["finiteBase"])
            and small.guards
            == (*self.factors.guarded.guards, sites["finiteDiag"], sites["logCore"]),
            "the positive base and the checked Cholesky contribution",
        )
        left = self.read(graph.unguard(base))
        right = self.read(graph.unguard(small))
        log = self.leaves.get("logLower")
        if log is None:
            raise Unsupported("Missing Cholesky logarithm")
        with Builder((d, log, small), default_dtype=d.dtype) as trace:
            zero = k.constant(value=0, dtype=d.dtype)
            finite = k.all(k.isfinite(d))
            base_ok = k.logical_or(k.all(d > 0), k.logical_not(finite))
            domain = verify_positive(trace, k.logical_and(base_ok, k.ne(zero, -np.inf)))
            valid = k.logical_and(k.isfinite(zero), finite)
            base_finite = trace.emit("check", valid, otherwise=2)[0]
            core = k.where(log < np.inf, verify_positive(trace, k.isfinite(log)), 2)
            positive = verify_positive(trace, k.isfinite(small))
        graph.match(
            trace,
            (
                (domain, sites["domain"]),
                (base_finite, sites["finiteBase"]),
                (core, sites["logCore"]),
                (positive, sites["positive"]),
            ),
        )
        return f"(.add {left} {right})", "none"


def outputs(graph: Graph, record: Output, f: Factors, d: Value, solve: str) -> str:
    """Both public results must depend on the identical base and factor checks."""
    require(not record.diagnostics, "a scalar logdet with no unbound diagnostics")
    log = result_gates(graph, record, (), d.dtype)
    names = (
        ("finiteBase", "base", "factors", "finiteDiag", "domain", "positive", "finiteLog")
        if f.rows is not None
        else (
            "domain",
            "finiteBase",
            "base",
            "factors",
            "finiteDiag",
            "logCore",
            "positive",
            "finiteLog",
        )
    )
    require(len(names) == len(log.guarded.guards), "all logdet checks")
    sites: dict[str, Value] = dict(zip(names, log.guarded.guards, strict=True))
    require((sites["base"], sites["factors"]) == f.guarded.guards, "the solve's own factorization")
    with Builder((f.guarded,), default_dtype=d.dtype) as trace:
        valid = trace.emit("check", k.all(k.isfinite(k.diagonal(f.guarded))), otherwise=2)[0]
    graph.match(trace, ((valid, sites["finiteDiag"]),))
    terms = _Scalars(graph, f, d, sites)
    magnitude, phase = terms.lu(log.subject) if f.rows is not None else terms.cholesky(log.subject)
    return f"⟨{magnitude}, {phase},\n    {solve},\n    {log.wires(graph, sites)}⟩"
