"""Shared call bodies, control flow and equation-based differentiation."""

from math import ceil, log2

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from structax import kernels as k
from structax.backends import by_name, use_backend
from structax.ir import Builder, Value, run


@k.subprogram(algorithm_id="balanced_sum")
def balanced_sum(x, *, scale=1):
    size = int(x.shape[0])
    if size == 1:
        return x[0] * scale
    split = size // 2
    return balanced_sum(x[:split], scale=scale) + balanced_sum(x[split:], scale=scale)


@pytest.mark.parametrize("size", [8, 15, 24, 33, 64, 127, 256])
def test_recursive_ir_and_stablehlo_share_bodies(size):
    backend = by_name("jax")
    x = jnp.arange(size, dtype=jnp.float32)
    slot = Value(x.shape, x.dtype)
    with Builder((slot,)) as builder:
        y = balanced_sum(slot, scale=2)
        program = builder.finish(y)
    count = len(builder.outlines)
    assert ceil(log2(size)) < count <= 2 * ceil(log2(size)) + 1

    def compiled(value):
        return run(program, (value,), backend)[0].value

    for function in (compiled, lambda x: balanced_sum(x, scale=2)):
        lowered = jax.jit(function).lower(x)
        definitions = lowered.as_text().count("func.func private")
        assert count <= definitions <= 2 * count + 1
        np.testing.assert_allclose(lowered.compile()(x), 2 * x.sum())
    # One scale per leaf and an addition plus a status maximum per join.
    assert int(program.work.flops) == size + 2 * (size - 1)


def test_options_and_dtype_separate_call_targets():
    slots = tuple(Value((2,), np.dtype(t)) for t in ("float32", "float64"))
    with Builder(slots) as builder:
        for x in slots:
            for scale in (2, 3, 2):
                balanced_sum(x, scale=scale)
    assert len(builder.outlines) == 8


@pytest.mark.parametrize("name", ["numpy", "jax", "torch"])
def test_native_control_flow(name):
    if name == "torch":
        pytest.importorskip(name)
    with use_backend(name) as backend:
        x = backend.asarray(np.arange(1.0, 6.0))
        zero = x[0] * 0
        total = k.fori_loop(0, 5, lambda i, acc: acc + x[i], zero)
        assert float(total) == 15
        assert float(k.while_loop(lambda v: v < 4, lambda v: v + 1, zero)) == 4
        assert float(k.branch(total > 0, lambda: total, lambda: zero)) == 15
        _, prefixes = k.scan(lambda c, v: (c + v, c + v), zero, x)
        np.testing.assert_allclose(prefixes, [1, 3, 6, 10, 15])
        np.testing.assert_allclose(k.associative_scan(lambda a, b: a + b, x), prefixes)
        assert float(k.set_at(x, 0, zero)[0]) == 0 and float(x[0]) == 1
        solution = k.linear_solve(lambda a: 2 * a, x, lambda f, b: b / 2, symmetric=True)
        np.testing.assert_allclose(solution, x / 2)


def test_custom_linear_solve_differentiates_the_equation():
    def solve(a, rhs):
        return k.linear_solve(
            lambda x: a * x, rhs, lambda f, b: jax.lax.stop_gradient(b / a), symmetric=True
        )

    gradients = jax.jit(jax.grad(solve, argnums=(0, 1)))(jnp.array(2.0), jnp.array(6.0))
    np.testing.assert_allclose(gradients, [-1.5, 0.5])


@pytest.mark.torch
def test_torch_linear_solve_differentiates_the_equation():
    torch = pytest.importorskip("torch")
    a = torch.tensor(2.0, requires_grad=True)
    b = torch.tensor(6.0, requires_grad=True)
    x = k.linear_solve(lambda x: a * x, b, lambda f, rhs: (rhs / a).detach(), symmetric=True)
    np.testing.assert_allclose(torch.autograd.grad(x, (a, b)), [-1.5, 0.5])


def _sweep(x):
    return k.map(lambda row: k.sum(row), x, count=x.shape[0], column_loop=True)


@k.subprogram
def _outlined_sweep(x):
    return _sweep(x)


@k.subprogram
def _again(x):
    return _outlined_sweep(x)


@pytest.mark.parametrize("algorithm", [_sweep, _outlined_sweep, _again])
def test_column_limit_sees_every_call_boundary(algorithm):
    import structax as stx
    from structax.ir.program import column_loops
    from structax.operators import Dense
    from structax.queries import Apply
    from structax.rules import Rules, reduction

    @reduction(Apply)
    def action(a: Dense, vector):
        return algorithm(a.matrix * vector[None, :])

    with use_backend("numpy"):
        query = stx.apply(stx.dense(np.eye(3)), np.arange(3.0))
        rules = Rules((action,))
        plan = stx.plan(query, rules=rules)
        assert column_loops(plan._program) == 1
        np.testing.assert_array_equal(plan.results(query).unwrap(), np.arange(3.0))
        with pytest.raises(stx.PlanningError):
            stx.plan(query, rules=rules, limits=stx.Limits(max_column_loops=0))


def test_outlined_variation_follows_only_moving_operands_and_outputs():
    from structax.ir.trace import variation

    @k.subprogram
    def pair(a, x):
        return k.cholesky(a), 2 * x

    @k.subprogram
    def nested(a, x):
        return pair(a, x)

    a = Value((2, 2), np.dtype("float64"))
    x = Value((2,), a.dtype)
    with Builder((a, x)) as builder:
        chol, vector = nested(a, x)
        program = builder.finish((chol, vector))
    for arg, active, fixed, expected in ((a, chol, vector, {"cholesky"}), (x, vector, chol, set())):
        moving, forbidden = variation(program.body, (arg,))
        assert forbidden == expected
        assert active in moving and fixed not in moving


@pytest.mark.parametrize(
    "implementation",
    [
        "direct",
        "outlined",
        "broadcast",
        "identity_action",
        "returned_basis",
        "passed_basis",
        "other_result",
        "mapped_basis",
        "mapped_rows",
        "mapped_pair",
    ],
)
def test_formation_limit_detects_undeclared_matrix_construction(implementation):
    import structax as stx
    from structax.ir import ask
    from structax.operators import Diagonal
    from structax.queries import Apply, Trace
    from structax.rules import Rules, reduction

    @k.subprogram
    def from_diagonal(d):
        return k.sum(k.diagonal(k.diag(d)))

    @k.subprogram
    def coordinates(d):
        return k.eye(n=d.shape[0], dtype=d.dtype)

    @k.subprogram
    def apply_basis(d, x):
        return d[:, None] * x

    @k.subprogram
    def identity_pair(d):
        return coordinates(d), d

    @reduction(Trace)
    def hidden(a: Diagonal):
        d = a.values
        if implementation == "direct":
            return k.sum(k.diagonal(k.diag(d)))
        if implementation == "outlined":
            return from_diagonal(d)
        basis = k.eye(n=d.shape[0], dtype=d.dtype)
        if implementation == "returned_basis":
            basis = coordinates(d)
        if implementation == "other_result":
            basis, _ = identity_pair(d)
        n = d.shape[0]

        def coordinate(i):
            return k.one_hot(i, n=n, dtype=d.dtype)

        if implementation == "mapped_basis":
            basis = k.map(coordinate, k.arange(n=n), count=n)
        if implementation == "mapped_pair":
            basis, _ = k.map(lambda i: (coordinate(i), i), k.arange(n=n), count=n)
        if implementation == "mapped_rows":
            matrix = k.map(lambda i: coordinate(i) * d, k.arange(n=n), count=n)
        elif implementation == "passed_basis":
            matrix = apply_basis(d, basis)
        elif implementation == "identity_action":
            matrix = ask(stx.apply(a, basis))
        else:
            matrix = basis * d[:, None]
        return k.sum(k.diagonal(matrix))

    @reduction(Apply)
    def apply_diagonal(a: Diagonal, vector):
        return a.values[:, None] * vector

    with use_backend("numpy"):
        query = stx.trace(stx.diag(np.arange(1.0, 5.0)))
        rules = Rules((hidden, apply_diagonal))
        assert stx.compute(query, rules=rules, limits=stx.Limits(max_dense_entries=16)) == 10
        with pytest.raises(stx.PlanningError, match="max_dense_entries"):
            stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=15))


def test_outlined_sibling_basis_does_not_taint_a_supplied_rhs():
    import structax as stx
    from structax.operators import Diagonal
    from structax.queries import Apply
    from structax.rules import Rules, reduction

    @k.subprogram
    def pair(x):
        return k.eye(n=x.shape[0], dtype=x.dtype), x

    @k.subprogram
    def scale(d, rhs):
        return d[:, None] * rhs

    @reduction(Apply)
    def apply_diagonal(a: Diagonal, vector):
        _, rhs = pair(vector)
        return scale(a.values, rhs)

    with use_backend("numpy"):
        d = np.arange(1.0, 5.0)
        rhs = np.arange(16.0).reshape(4, 4)
        y = stx.compute(
            stx.apply(stx.diag(d), rhs),
            rules=Rules((apply_diagonal,)),
            limits=stx.Limits(max_dense_entries=0),
        )
        np.testing.assert_array_equal(y, d[:, None] * rhs)


@pytest.mark.parametrize("basis_first", (False, True))
def test_one_outline_preserves_the_distinct_origins_of_two_calls(basis_first):
    import structax as stx
    from structax.planner.formation import forms_coefficient

    @k.subprogram
    def transposed(x):
        return k.transpose(x)

    d = Value((4,), np.dtype("float64"))
    rhs = Value((4, 4), d.dtype)
    with use_backend("numpy"), Builder((d, rhs)) as builder:
        op = stx.diag(d)
        basis = k.eye(n=4, dtype=d.dtype)
        inputs = (basis, rhs) if basis_first else (rhs, basis)
        x, y = map(transposed, inputs)
        assert len(builder.outlines) == 1
        # Keep both calls live. Only the second result is multiplied by the diagonal.
        program = builder.raw_program((x, d[:, None] * y))
        calls = [ins.outlined for ins in program.body if ins.outlined is not None]
        assert len(calls) == 2 and calls[0] is calls[1]
        assert forms_coefficient(op, program.body, (), 15) is (not basis_first)


def test_map_keeps_coordinate_actions_separate_from_rhs_and_reduced_outputs():
    import structax as stx
    from structax.operators import Diagonal
    from structax.queries import Apply, Trace
    from structax.rules import Rules, reduction

    @k.subprogram
    def project(d, i):
        return d * k.one_hot(i, n=d.shape[0], dtype=d.dtype)

    @reduction(Trace)
    def trace_diagonal(a: Diagonal):
        d = a.values
        n = d.shape[0]
        entries = k.map(lambda i: k.sum(project(d, i)), k.arange(n=n), count=n)
        return k.sum(entries)

    @reduction(Apply)
    def apply_diagonal(a: Diagonal, vector):
        d = a.values
        n = d.shape[0]
        _, rhs = k.map(
            lambda i, row: (k.one_hot(i, n=n, dtype=d.dtype), row),
            (k.arange(n=n), vector),
            count=n,
        )
        return d[:, None] * rhs

    with use_backend("numpy"):
        d = np.array([2.0, -4.0, 7.0])
        rhs = np.arange(9.0).reshape(3, 3)
        op = stx.diag(d)
        trace, action = stx.compute(
            (stx.trace(op), stx.apply(op, rhs)),
            rules=Rules((trace_diagonal, apply_diagonal)),
            limits=stx.Limits(max_dense_entries=0),
        )
        assert trace == d.sum()
        np.testing.assert_array_equal(action, d[:, None] * rhs)
