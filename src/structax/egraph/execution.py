"""Emit the selected network representations into the shared SSA runtime."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

import numpy as np

from .. import checks
from .. import kernels as k
from ..algebra import Axis, Signature, TensorSpace
from ..backends import by_name, canonical_dtype, working_dtype
from ..errors import PlanningError
from ..fields import array_leaves, map_leaves
from ..ir import Builder, Output, Program, Value, run
from ..ir.layout import bind_inputs, input_slots, separate_storage, strong_arrays
from ..kernels.declare import resolve_dtype
from ..limits import Limits
from ..operators import Operator
from ..operators.helpers import promote_dtypes
from ..queries import promoted_working_dtype
from ..result import Diagnostics, Result, Status
from ._linear_map import ExecutableLinearMap, _dense, _inexact, _status, _verify
from ._matrix_execution import (
    _block,
    _complex,
    _det_answer,
    _factor,
    _function,
    _hermitian_status,
    _inverse,
    _leaf,
    _sum,
)
from ._operation_execution import _factored
from ._wire_execution import _network, _permutation, _wire_map
from .extraction import ExtractedPlan, extract
from .graph import (
    DirectSumNode,
    FactorizationNode,
    FunctionNode,
    InverseNode,
    LeafNode,
    NetworkNode,
    OperationNode,
    QueryNode,
    SumNode,
    children,
)
from .saturation import saturate


def _permutation_query(op, kind, offset):
    dims, axes = op.permutation
    n = prod(dims)
    if kind == "eigenvalues":
        # A permutation cycle of length m contributes all m-th roots of unity.
        indices = np.arange(n).reshape(dims).transpose(axes).ravel()
        visited = np.zeros(n, dtype=bool)
        roots = []
        for i in range(n):
            if visited[i]:
                continue
            length = 0
            while not visited[i]:
                visited[i] = True
                i = indices[i]
                length += 1
            roots.extend(np.exp((2j * np.pi / length) * np.arange(length)))
        dtype = np.promote_types(canonical_dtype(op.like), np.complex64)
        value = k.constant(op.like, value=tuple(map(complex, roots)), dtype=dtype)
        return _dense(Signature(outputs=op.sig.outputs), value)
    offset = offset or 0
    rows = k.arange(op.like, n=max(n - abs(offset), 0)) + max(-offset, 0)
    columns = op.action(k.arange(op.like, n=n)[:, None])[:, 0]
    d = k.astype(k.eq(k.gather(columns, rows), rows + offset), dtype=canonical_dtype(op.like))
    if kind == "trace":
        return _dense(Signature(), k.sum(d))
    return _dense(Signature(outputs=TensorSpace((Axis(d.shape[0]),))), d)


def _query(node, parts, strategy, verify_residuals):
    op = parts[0]
    sig = op.sig
    kind = node.kind
    if kind in ("apply", "solve"):
        rhs = parts[1]
        b = rhs.matrix
        out = Signature(
            inputs=rhs.sig.inputs, outputs=sig.outputs if kind == "apply" else sig.inputs
        )
        status, iterations = 0, None
        if strategy in ("cg", "gmres"):
            b = k.astype(b, dtype=working_dtype(canonical_dtype(b), canonical_dtype(op.like)))
            n = sig.inputs.size
            options = dict(atol=0.0, rtol=checks.tolerance(n, b.dtype), max_iterations=n)
            solver = k.conjugate_gradient if strategy == "cg" else k.gmres
            if strategy == "gmres":
                options["restart"] = max(n, 1)

            def action(x):
                return op.action(x[:, None])[:, 0]

            x, converged, iterations = solver(action, b, **options)
            status = _status(converged, Status.NOT_CONVERGED)
            for guard in x.guards:
                status = k.maximum(status, guard)
        else:
            x = op.solve(b) if kind == "solve" else op.action(b)
        v = _dense(out, x)
        v.per_column = True
        v.status, v.iterations = status, iterations
        forward = op.action if kind == "solve" else op.forward
        if verify_residuals and forward is not None:
            bound = op.norm_bound() if kind == "solve" and op.norm_bound else None
            _verify(v, forward(x), b, bound)
            v.equation = (
                op if kind == "solve" else ExecutableLinearMap(op.sig, op.like, forward),
                rhs,
            )
        return v
    if strategy.startswith("permutation "):
        return _permutation_query(op, kind, node.parameter)
    if kind == "offset_diagonal":
        d = k.diagonal(op.matrix, offset=node.parameter)
        return _dense(Signature(outputs=TensorSpace((Axis(d.shape[0]),))), d)
    if kind == "contract":
        return _dense(sig, op.matrix)
    if kind in ("trace", "diagonal", "eigenvalues"):
        d = op.diagonal
        if d is None:
            if kind == "eigenvalues":
                if strategy == "Hermitian eigvals":
                    a = _inexact(op.matrix)
                    v = _dense(Signature(outputs=sig.outputs), k.eigh(a)[0])
                    v.status = _hermitian_status(a)
                    return v
                t, _, status = k.schur(_complex(op.matrix))
                v = _dense(Signature(outputs=sig.outputs), k.diagonal(t))
                v.status = status
                return v
            d = k.diagonal(op.matrix)
        if kind == "trace":
            return _dense(Signature(), k.sum(d))
        return _dense(Signature(outputs=sig.outputs), d)
    if kind in ("logdet", "slogdet"):
        if strategy == "positive diagonal logdet":
            d = op.diagonal
            valid = k.all((k.real(d) > 0) & k.eq(k.imag(d), 0))
            result = _dense(Signature(), k.sum(k.log(k.real(_inexact(d)))))
            result.status = _status(valid | ~k.all(k.isfinite(d)), Status.VIOLATED)
            return result
        if strategy == "Cholesky logdet" or op.determinant is None:
            factor = _factor("cholesky" if kind == "logdet" else "lu", op)
        else:
            factor = op
        phase, log = factor.determinant()
        signed = kind == "slogdet"
        out = Signature(outputs=TensorSpace((Axis(2),))) if signed else Signature()
        v = _det_answer(out, phase, log, signed)
        if not isinstance(factor.status, int):
            v.status = k.maximum(v.status, factor.status)
        return v
    if kind == "sample":
        a = _factor("cholesky", op)
        if len(parts) == 2:
            key = parts[1].tensor if isinstance(parts[1], ExecutableLinearMap) else parts[1]
            if key.dtype != "key" and not key.shape:
                key = k.random_key(key)
        else:
            key = k.random_key(k.zeros((), like=op.like, dtype=np.int32))
        columns = (
            TensorSpace((Axis(node.parameter),)) if node.parameter is not None else TensorSpace()
        )
        z = k.normal(
            key,
            shape=(sig.outputs.size, *columns.shape),
            dtype=working_dtype(canonical_dtype(op.like)),
        )
        v = _dense(Signature(inputs=columns, outputs=sig.outputs), k.matmul(a.cholesky, z))
        v.status = a.status
        return v
    raise ValueError(f"Unknown query {kind!r}")


def _result(v, dtype=None):
    if v.verify_root is not None:
        v.verify_root(v)
    a = v.matrix
    finite = k.all(k.isfinite(a), axis=0 if v.per_column else None)
    if dtype is not None and dtype != canonical_dtype(a):
        a = k.astype(k.real(a) if dtype.kind != "c" else a, dtype=dtype)
        finite = finite & k.all(k.isfinite(a), axis=0 if v.per_column else None)
    status = k.maximum(v.status, _status(finite))
    missing = k.zeros((), dtype="real", like=a) + float("nan")
    invalid = (
        k.zeros((), dtype=canonical_dtype(a), like=a)
        if canonical_dtype(a).kind in "biu"
        else float("nan")
    )
    value = k.where(k.eq(status, 0), a, invalid).reshape(v.sig.outputs.shape + v.sig.inputs.shape)
    shape = v.sig.inputs.shape if v.per_column else ()
    status = status.reshape(shape)
    diagnostics = dict(
        backward_error=missing if v.error is None else v.error.reshape(shape),
        iterations=missing if v.iterations is None else v.iterations.reshape(shape),
        standard_error=missing,
        error_indicator=missing,
        residual_norm=missing,
        rhs_norm=missing,
        condition_estimate=missing,
    )
    return Output(value, status, tuple(diagnostics.items()))


def _storage_dtype(node, inputs, bindings, default, strategy):
    """Scalar field of an unpromoted, directly constructed network expression."""
    if isinstance(node, LeafNode):
        key = node.key
        if node.kind == "diagonal" and isinstance(key, tuple) and key[:1] == ("wire",):
            key = key[2][0]
        if node.kind in ("key", "status", "axis_order"):
            return None
        if node.kind == "scalar":
            return "complex" if isinstance(key, complex) else None
        value = bindings.get(key)
        return (
            value.dtype
            if isinstance(value, Operator)
            else canonical_dtype(value if hasattr(value, "dtype") else np.asarray(value))
            if value is not None
            else None
        )
    if isinstance(node, NetworkNode):
        inputs = [
            *inputs,
            *(canonical_dtype(bindings[w[0]]) for w in node.wire_weights if w is not None),
        ]
        if isinstance(node.coefficient, complex):
            inputs.append("complex")
    elif isinstance(node, SumNode) and any(isinstance(w, complex) for w, _ in node.terms):
        inputs = [*inputs, "complex"]
    dtype = promote_dtypes(*inputs)
    if (
        isinstance(node, (InverseNode, FunctionNode))
        or isinstance(node, QueryNode)
        and node.kind in ("solve", "eigenvalues", "logdet", "slogdet", "sample")
    ):
        dtype = working_dtype(dtype)
    dtype = resolve_dtype(dtype, (), default)
    if isinstance(node, QueryNode):
        if node.kind == "eigenvalues" and strategy != "Hermitian eigvals":
            return np.promote_types(dtype, np.complex64)
        if node.kind == "logdet" or strategy == "Hermitian eigvals":
            return np.empty((), dtype=dtype).real.dtype
    if isinstance(node, OperationNode) and node.op in (
        "real",
        "imag",
        "wire_norm",
        "kronecker_logdet",
        "logdet_lemma",
    ):
        return np.empty((), dtype=dtype).real.dtype
    return dtype


def _storage_keys(plan):
    """The selected policy's external storage, including weights, statuses and keys."""
    for node in plan.chosen.values():
        if isinstance(node, NetworkNode):
            yield from ((w[0], True) for w in node.wire_weights if w is not None)
        elif isinstance(node, LeafNode) and node.kind not in (
            "identity",
            "zero",
            "scalar",
            "axis_order",
            "fourier",
            "fourier_adjoint",
        ):
            key = node.key
            if node.kind == "diagonal" and isinstance(key, tuple) and key[:1] == ("wire",):
                key = key[2][0]
            yield key, node.kind not in ("key", "status")


def _emit_network(plan, bindings, default_dtype, working, verify_residuals):
    keys = dict.fromkeys(key for key, numeric in _storage_keys(plan) if numeric)
    arrays = array_leaves(tuple(bindings[key] for key in keys))
    original = bindings
    dtypes = {}
    if working is not None:
        memo = {}

        def promote(_, x):
            dtype = canonical_dtype(x)
            if getattr(dtype, "kind", None) not in ("f", "c"):
                return x
            if id(x) not in memo:
                wider = promoted_working_dtype(dtype, working)
                memo[id(x)] = k.astype(x, dtype=wider) if wider != dtype else x
            return memo[id(x)]

        bindings = map_leaves(bindings, promote)
    source = next((a for a in arrays if hasattr(a, "dtype") and canonical_dtype(a) != "key"), None)
    dtype = canonical_dtype(source) if source is not None else default_dtype
    if working is not None:
        dtype = promoted_working_dtype(dtype, working)
    like = k.ones((), dtype=dtype, like=source)
    values = {}
    for i, node in plan.chosen.items():
        args = [values[j] for j in children(node)]
        strategy = plan.strategies[i]
        if working is not None and not plan._output_dtypes:
            dtypes[i] = _storage_dtype(
                node, [dtypes[j] for j in children(node)], original, default_dtype, strategy
            )
        match node:
            case LeafNode():
                v = _leaf(node, bindings, like)
            case NetworkNode():
                if strategy == "empty tensor":
                    empty_dtype = _storage_dtype(
                        node,
                        [canonical_dtype(part.like) for part in args],
                        bindings,
                        dtype,
                        strategy,
                    )
                    v = _dense(
                        node.signature,
                        k.zeros(
                            (*node.signature.outputs.shape, *node.signature.inputs.shape),
                            dtype=empty_dtype,
                            like=like,
                        ),
                    )
                elif strategy == "boundary permutation":
                    v = _permutation(node, like)
                elif strategy == "wire action":
                    v = _wire_map(node, args, bindings, like)
                else:
                    v = _network(node, plan.contraction_trees[i], args, bindings, like)
            case InverseNode():
                v = _inverse(args[0], strategy)
            case FunctionNode():
                v = _function(node, args[0])
            case SumNode():
                v = _sum(node, args, strategy, like)
            case DirectSumNode():
                v = _block(node, args, strategy, like)
            case OperationNode() | FactorizationNode():
                v = _factored(node, args, strategy, like)
            case QueryNode():
                v = _query(node, args, strategy, verify_residuals)
        if isinstance(v, ExecutableLinearMap):
            for j, p in enumerate(args):
                if isinstance(p, ExecutableLinearMap) and not isinstance(p.status, int):
                    inherited = p.status
                    if getattr(inherited, "ndim", 0) and not (
                        v.per_column
                        and (
                            j == 1
                            or isinstance(node, OperationNode)
                            and node.op == "with_status"
                            and j == 0
                        )
                    ):
                        inherited = k.max(inherited) if int(prod(inherited.shape)) else 0
                    v.status = k.maximum(v.status, inherited)
        values[i] = v
    # Public plans carry the declared query dtype. Lower-level plans resolve it from bindings.
    boundary = plan._output_dtypes or dtypes
    results = {i: _result(values[i], boundary.get(i)) for i in dict.fromkeys(plan.roots)}
    return tuple(results[i] for i in plan.roots)


def compile_network_program(
    extracted_plan,
    layout,
    *,
    default_dtype,
    working_dtype,
    verify_residuals,
    slots=None,
    finalize=None,
) -> Program:
    """Trace a storage-key layout once. A mixed plan can append rule outputs before pruning."""
    if working_dtype is not None and layout.backend == "jax":
        import jax

        if not jax.config.x64_enabled and np.dtype(working_dtype).name in ("float64", "complex128"):
            raise PlanningError(
                "plan",
                "working_dtype",
                ("requested working precision requires jax_enable_x64",),
                ("enable jax_enable_x64 before planning",),
            )
    slots = input_slots(layout) if slots is None else slots
    inputs = tuple(Value(slot.shape, slot.dtype, repeats=slot.repeats) for slot in slots)
    with Builder(inputs, default_dtype=default_dtype, verify_residuals=verify_residuals) as builder:
        records = _emit_network(
            extracted_plan,
            bind_inputs(layout, inputs),
            default_dtype,
            working_dtype,
            verify_residuals,
        )
        if finalize is not None:
            records = finalize(builder, records)
        return builder.finish(records)


def _bind_program(plan, bindings, verify_residuals):
    layout, arrays = separate_storage({key: bindings[key] for key, _ in _storage_keys(plan)})
    backend = by_name(layout.backend)
    # Retain one shape specialization per backend and residual policy. Key the
    # entire extracted policy so edits to a low-level plan cannot reuse stale IR.
    signature = (
        layout,
        backend.default_dtype,
        plan._working_dtype,
        plan.roots,
        tuple(plan.chosen.items()),
        tuple(plan.strategies.items()),
        tuple(plan.contraction_trees.items()),
        tuple(plan._output_dtypes.items()),
    )
    key = backend.name, verify_residuals
    previous = plan._compiled_layouts.get(key)
    if previous is None or previous[0] != signature:
        program = compile_network_program(
            plan,
            layout,
            default_dtype=backend.default_dtype,
            working_dtype=plan._working_dtype,
            verify_residuals=verify_residuals,
        )
        plan._compiled_layouts[key] = signature, program
    else:
        program = previous[1]
    return program, strong_arrays(arrays, backend, layout), backend


def execute(
    plan: ExtractedPlan, bindings: Mapping | None = None, *, verify_residuals: bool | None = None
) -> tuple[Result, ...]:
    """Run the selected SSA program, specializing on the first binding of its input layout."""
    verify_residuals = plan._verify_residuals if verify_residuals is None else verify_residuals
    program, arrays, backend = _bind_program(
        plan, {} if bindings is None else bindings, verify_residuals
    )
    return tuple(
        Result(r.value, r.status, Diagnostics(**dict(r.diagnostics)))
        for r in run(program, arrays, backend)
    )


def make_runner(graph, roots, limits=Limits(), *, verify_residuals=True):
    """Saturate and extract once. The returned callable accepts storage-key overrides.

    Bindings from add_network are captured at compile time. To differentiate
    or batch an input, pass its replacement array in the callable's mapping.
    """
    from ..rules.network_rewrites import rules

    saturate(graph, rules)
    plan = extract(graph, roots, limits, verify_residuals=verify_residuals)
    storage = dict(graph.storage)

    if all(key in storage for key, _ in _storage_keys(plan)):
        _bind_program(plan, storage, verify_residuals)

    def run(bindings=None):
        return execute(
            plan,
            storage if bindings is None else storage | bindings,
            verify_residuals=verify_residuals,
        )

    return run
