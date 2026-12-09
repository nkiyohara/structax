"""Nested inverse queries share factors and differentiate the defining operator."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax import kernels
from structax.ir import Region
from structax.ir.trace import variation
from structax.structures.block_bands import BlockBidiagonal, block_banded
from structax.structures.hierarchical import hodlr
from structax.structures.lti_state_space import lti_state_space
from structax.structures.semiseparable import semiseparable, semiseparable_triangular

KINDS = (
    "diagonal",
    "semiseparable_triangular",
    "semiseparable",
    "lti",
    "hodlr",
    "block_banded",
    "block_bidiagonal",
    "toeplitz",
    "banded",
    "low_rank",
    "kronecker",
    "sum",
    "product",
)

N = 6

LIMITS = stx.Limits(max_dense_entries=9)


def operator(kind, t):
    """Small, well-conditioned synthetic operators and independent dense definitions."""
    d = jnp.arange(3.0, 9.0) + t
    u = (jnp.arange(6.0)[:, None] + 1) * (0.02 + t / 100)
    v = jnp.ones((N, 1)) * 0.1
    lower = jnp.tril(u @ v.T, -1)
    if kind == "diagonal":
        return stx.diag(d, stx.positive_definite), jnp.diag(d)
    if kind == "semiseparable_triangular":
        return semiseparable_triangular(d, u, v), jnp.diag(d) + lower
    if kind == "semiseparable":
        return stx.assume(semiseparable(d, u, v), stx.positive_definite), jnp.diag(
            d
        ) + lower + lower.T
    if kind == "lti":
        lam, b, c = jnp.array([0.3]), jnp.array([0.2]), jnp.array([0.4])
        col = 0.08 * 0.3 ** jnp.arange(N) + jnp.eye(N)[0] * (3 + t)
        offsets = jnp.arange(N)[:, None] - jnp.arange(N)
        dense = jnp.where(offsets >= 0, col[jnp.maximum(offsets, 0)], 0)
        return lti_state_space(stx.diag(lam), b, c, length=N, d=3 + t), dense
    if kind == "hodlr":
        blocks = jnp.diag(d[:3]), jnp.diag(d[3:])
        cross = u[:3] @ v[3:].T
        return hodlr(blocks, (((u[:3], v[3:]),),), stx.positive_definite), jnp.block(
            [[blocks[0], cross], [cross.T, blocks[1]]]
        )
    if kind in ("block_banded", "block_bidiagonal"):
        blocks = jnp.stack([jnp.diag(d[i : i + 2]) for i in range(0, N, 2)])
        off = jnp.ones((2, 2, 2)) * (0.03 + t / 100)
        below = jnp.kron(jnp.eye(3, k=-1), off[0])
        if kind == "block_bidiagonal":
            return BlockBidiagonal(blocks, off), jnp.diag(d) + below
        return block_banded((off, blocks, off), (-1, 0, 1), stx.positive_definite), jnp.diag(
            d
        ) + below + below.T
    if kind == "toeplitz":
        col = jnp.concatenate((d[:1], jnp.array([0.1, 0.04, 0.02, 0.01, 0.005])))
        offsets = jnp.abs(jnp.arange(N)[:, None] - jnp.arange(N))
        return stx.toeplitz(col, stx.positive_definite), col[offsets]
    if kind == "banded":
        off = jnp.ones(N - 1) * (0.1 + t / 100)
        return stx.banded((off, d, off), (-1, 0, 1), stx.positive_definite), jnp.diag(d) + jnp.diag(
            off, -1
        ) + jnp.diag(off, 1)
    if kind == "low_rank":
        return stx.diag(d, stx.positive_definite) + stx.low_rank(u), jnp.diag(d) + u @ u.T
    if kind == "kronecker":
        a = jnp.array([[2.0 + t, 0.1], [0.1, 3.0]])
        return stx.kron(
            stx.dense(a, stx.positive_definite), stx.diag(d[:3], stx.positive_definite)
        ), jnp.kron(a, jnp.diag(d[:3]))
    if kind == "sum":
        a, m = operator("semiseparable", t)
        return a + stx.diag(d, stx.positive_definite) + stx.low_rank(u), m + jnp.diag(d) + u @ u.T
    if kind == "product":
        a, m = operator("semiseparable_triangular", t)
        return stx.assume(a @ a.H, stx.positive_definite), m @ m.T
    raise AssertionError(kind)


def operations(body):
    for instruction in body:
        yield instruction.op
        for argument in instruction.inputs:
            if isinstance(argument, Region):
                yield from operations(argument.body)


def no_factor_derivatives(plan):
    reverse = plan.reverse.scalar_program
    assert not variation(reverse.body, reverse.inputs[-len(plan._program.inputs) :])[1]

    def check_regions(body):
        for instruction in body:
            if instruction.op == "directional":
                region = instruction.inputs[0]
                assert not variation(region.body, region.params)[1]
                assert all(kernels.declaration(op).kind is None for op in operations(region.body))
            for argument in instruction.inputs:
                if isinstance(argument, Region):
                    check_regions(argument.body)

    check_regions(plan.forward.program.body)


def compare(function, reference, point, direction):
    value, tangent = jax.jvp(function, (point,), (direction,))
    expected, expected_tangent = jax.jvp(reference, (point,), (direction,))
    for got, want in zip(
        jax.tree.leaves((value, tangent)),
        jax.tree.leaves((expected, expected_tangent)),
        strict=True,
    ):
        np.testing.assert_allclose(got, want, rtol=2e-9, atol=2e-10)
    weights = jax.tree.map(
        lambda y: (jnp.cos(jnp.arange(y.size).reshape(y.shape)) + 0.3).astype(y.dtype), value
    )
    bar = jax.vjp(function, point)[1](weights)[0]
    expected_bar = jax.vjp(reference, point)[1](weights)[0]
    np.testing.assert_allclose(bar, expected_bar, rtol=2e-9, atol=2e-10)
    pairing = sum(jax.tree.leaves(jax.tree.map(lambda w, dy: jnp.vdot(w, dy), weights, tangent)))
    np.testing.assert_allclose(pairing.real, jnp.vdot(bar, direction).real, rtol=2e-9, atol=2e-10)


@pytest.mark.slow
@pytest.mark.parametrize(
    "side,left_kind,kind",
    [
        pytest.param(
            side,
            left,
            kind,
            marks=() if index % 2 == position or kind == "diagonal" else pytest.mark.slow,
        )
        for position, side in enumerate(("left", "right"))
        for index, (left, kind) in enumerate(
            [("semiseparable_triangular", k) for k in KINDS]
            + [("semiseparable", "lti"), ("lti", "semiseparable"), ("hodlr", "block_banded")]
        )
    ],
)
def test_nested_action(left_kind, kind, side):
    rhs = jnp.arange(12.0).reshape(N, 2) / 7

    def query(t):
        a, _ = operator(left_kind, t / 2)
        b, _ = operator(kind, t)
        return (a @ stx.inv(b) if side == "right" else stx.inv(b) @ a) @ rhs

    def reference(t):
        _, a = operator(left_kind, t / 2)
        _, b = operator(kind, t)
        return a @ jnp.linalg.solve(b, rhs) if side == "right" else jnp.linalg.solve(b, a @ rhs)

    t = jnp.array(0.2)
    plan = stx.plan(query(t), limits=LIMITS)
    assert np.all(plan.results(query(t)).ok)
    function = jax.jit(lambda t: plan(query(t)))
    compare(function, reference, t, jnp.array(0.7))
    points = t + jnp.array([-0.1, 0.1])
    np.testing.assert_allclose(
        jax.vmap(function)(points), jax.vmap(reference)(points), rtol=2e-9, atol=2e-10
    )
    no_factor_derivatives(plan)
    for program in (plan.forward.program, plan.reverse.scalar_program):
        assert all(kernels.declaration(op).kind is None for op in operations(program.body))


# Every family still exercises forward and reverse AD in fast CI; the diagonal
# family covers every quantity. The full family-by-quantity product runs nightly.
@pytest.mark.slow
@pytest.mark.parametrize(
    "quantity,kind",
    [
        pytest.param(
            quantity,
            kind,
            marks=() if kind == "diagonal" or index % 6 == position else pytest.mark.slow,
        )
        for position, quantity in enumerate(
            ("quadratic_form", "diagonal", "trace", "logabsdet", "slogdet", "solve")
        )
        for index, kind in enumerate(KINDS)
    ],
)
def test_nested_quantities(kind, quantity):
    rhs = jnp.linspace(0.2, 1.2, N)

    def query(t):
        a, _ = operator("semiseparable_triangular", t / 2)
        b, _ = operator(kind, t)
        c = a @ stx.inv(b)
        return {
            "quadratic_form": lambda: stx.quadratic_form(c, rhs),
            "diagonal": lambda: stx.diagonal(c),
            "trace": lambda: stx.trace(c),
            "logabsdet": lambda: stx.logabsdet(c),
            "slogdet": lambda: stx.slogdet(c),
            "solve": lambda: stx.solve(c, rhs),
        }[quantity]()

    def reference(t):
        _, a = operator("semiseparable_triangular", t / 2)
        _, b = operator(kind, t)
        c = jnp.linalg.solve(b.T, a.T).T
        return {
            "quadratic_form": lambda: rhs @ c @ rhs,
            "diagonal": lambda: jnp.diag(c),
            "trace": lambda: jnp.trace(c),
            "logabsdet": lambda: jnp.linalg.slogdet(c)[1],
            "slogdet": lambda: tuple(jnp.linalg.slogdet(c)),
            "solve": lambda: jnp.linalg.solve(c, rhs),
        }[quantity]()

    t = jnp.array(0.2)
    plan = stx.plan(query(t), limits=LIMITS)
    assert np.all(plan.results(query(t)).ok)
    compare(lambda t: plan(query(t)), reference, t, jnp.array(0.7))
    no_factor_derivatives(plan)


POSITIVE = tuple(
    k for k in KINDS if k not in ("semiseparable_triangular", "lti", "block_bidiagonal")
)


@pytest.mark.slow
@pytest.mark.parametrize(
    "kind,determinant",
    [(k, det) for k in KINDS for det in ("logabsdet", "slogdet")]
    + [(k, "logdet") for k in POSITIVE],
)
@pytest.mark.parametrize("nested", [False, True])
def test_joint_factorization(kind, determinant, nested):
    rhs = jnp.linspace(0.2, 1.2, N)
    t = jnp.array(0.2)
    a, dense_a = operator("semiseparable_triangular", t / 2)
    b, dense_b = operator(kind, t)
    if determinant == "logdet":
        b = stx.assume(b, stx.positive_definite)
    action = a @ stx.inv(b) @ rhs if nested else stx.solve(b, rhs)
    queries = action, getattr(stx, determinant)(b)
    plan = stx.plan(queries, limits=LIMITS)
    with stx.record_plans() as report:
        results = plan.results(queries)
    assert report.duplicate_factorizations == ()
    assert all(np.all(result.ok) for result in results)
    solution = jnp.linalg.solve(dense_b, rhs)
    np.testing.assert_allclose(
        results[0].value, dense_a @ solution if nested else solution, rtol=2e-10
    )
    expected = (
        tuple(jnp.linalg.slogdet(dense_b))
        if determinant == "slogdet"
        else jnp.linalg.slogdet(dense_b)[1]
    )
    for got, want in zip(jax.tree.leaves(results[1].value), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(got, want, rtol=2e-10)
    single = stx.plan(stx.solve(b, rhs), limits=LIMITS)

    def factors(p):
        return [
            op
            for op in operations(p._program.body)
            if kernels.declaration(op).kind == "factorization"
        ]

    assert factors(plan) == factors(single)
    if factors(plan):
        assert "[shared" in plan.explain()


@pytest.mark.slow
@pytest.mark.parametrize("base", ["diagonal", "banded", "semiseparable"])
def test_mixed_sum_inverse_and_joint_derivatives(base):
    rhs = jnp.linspace(0.2, 1.2, N)

    def build(t):
        b, matrix = operator(base, t)
        d = jnp.linspace(0.4, 0.9, N)
        u = jnp.sin(jnp.arange(N)[:, None] + t) / 8
        if base == "semiseparable":
            bands, dense_bands = operator("banded", t / 3)
            b, matrix = b + bands, matrix + dense_bands
        b = stx.assume(
            b + stx.diag(d, stx.positive_definite) + stx.low_rank(u), stx.positive_definite
        )
        return b, matrix + jnp.diag(d) + u @ u.T

    def query(t):
        a, _ = operator("semiseparable_triangular", t / 2)
        b, _ = build(t)
        return a @ stx.inv(b) @ rhs, stx.logdet(b), stx.slogdet(b), stx.logabsdet(b)

    def reference(t):
        _, a = operator("semiseparable_triangular", t / 2)
        _, b = build(t)
        sign, logdet = jnp.linalg.slogdet(b)
        return a @ jnp.linalg.solve(b, rhs), logdet, (sign, logdet), logdet

    t = jnp.array(0.2)
    plan = stx.plan(query(t), limits=LIMITS)
    with stx.record_plans() as report:
        results = plan.results(query(t))
    assert all(np.all(result.ok) for result in results)
    assert report.duplicate_factorizations == ()
    assert "[shared" in plan.explain()
    compare(
        lambda t: tuple(r.value for r in plan.results(query(t))),
        reference,
        t,
        jnp.array(0.7),
    )
    no_factor_derivatives(plan)


@pytest.mark.slow
@pytest.mark.parametrize(
    "quantity",
    ["apply", "solve", "quadratic_form", "diagonal", "trace", "logdet", "slogdet", "logabsdet"],
)
def test_congruent_nested_inverse_plus_diagonal(quantity):
    rhs = jnp.linspace(0.2, 1.2, N)

    def build(t):
        d = jnp.arange(3.0, 6.0) + t
        left = jnp.sin(0.2 * jnp.arange(18.0).reshape(N, 3) ** 2 + t) / 4
        # Use a smaller structured coefficient inside a rectangular congruence.
        b = stx.diag(d, stx.positive_definite) + stx.low_rank(jnp.ones((3, 1)) * t)
        matrix = jnp.diag(d) + t * t * jnp.ones((3, 3))
        a = stx.dense(left)
        result = a @ stx.inv(b) @ a.H + stx.diag(jnp.linspace(2.0, 3.0, N), stx.positive_definite)
        return stx.assume(result, stx.positive_definite), left @ jnp.linalg.solve(
            matrix, left.T
        ) + jnp.diag(jnp.linspace(2.0, 3.0, N))

    def query(t):
        a, _ = build(t)
        return (
            getattr(stx, quantity)(a, rhs)
            if quantity in ("apply", "solve", "quadratic_form")
            else getattr(stx, quantity)(a)
        )

    def reference(t):
        _, a = build(t)
        return {
            "apply": lambda: a @ rhs,
            "solve": lambda: jnp.linalg.solve(a, rhs),
            "quadratic_form": lambda: rhs @ a @ rhs,
            "diagonal": lambda: jnp.diag(a),
            "trace": lambda: jnp.trace(a),
            "logdet": lambda: jnp.linalg.slogdet(a)[1],
            "logabsdet": lambda: jnp.linalg.slogdet(a)[1],
            "slogdet": lambda: tuple(jnp.linalg.slogdet(a)),
        }[quantity]()

    t = jnp.array(0.2)
    plan = stx.plan(query(t), limits=LIMITS)
    compare(lambda t: plan(query(t)), reference, t, jnp.array(0.7))
    no_factor_derivatives(plan)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["diagonal", "semiseparable", "banded", "low_rank", "hodlr"])
def test_nested_congruence_samples(kind):
    key = jax.random.key(73)

    # Sampling differentiates the selected root, the explicit Contract 5 exception.
    def query(t):
        b, _ = operator(kind, t)
        a = stx.diag(jnp.linspace(1.0, 2.0, N))
        return stx.sample(
            stx.assume(a @ stx.inv(b) @ a.H, stx.positive_definite), key, num_samples=3
        )

    t = jnp.array(0.2)
    plan = stx.plan(query(t), limits=LIMITS)

    def function(t):
        return plan(query(t))

    value, tangent = jax.jvp(function, (t,), (jnp.array(1.0),))
    assert np.all(plan.results(query(t)).ok)
    np.testing.assert_array_equal(value, function(t))
    if kind in ("diagonal", "semiseparable", "banded"):
        noise = kernels.normal(key, shape=(N, 3), dtype=t.dtype)

        def reference(t):
            _, matrix = operator(kind, t)
            return jnp.linspace(1.0, 2.0, N)[:, None] * jnp.linalg.solve(
                jnp.linalg.cholesky(matrix).T, noise
            )

        compare(function, reference, t, jnp.array(1.0))
    step = 1e-5
    np.testing.assert_allclose(
        tangent, (function(t + step) - function(t - step)) / (2 * step), rtol=2e-7, atol=2e-8
    )
    bar = jnp.cos(value)
    reverse = jax.vjp(function, t)[1](bar)[0]
    np.testing.assert_allclose(reverse, jnp.sum(bar * tangent), rtol=2e-9, atol=2e-10)


def test_jit_vmap_and_grad_of_a_shared_plan():
    rhs = jnp.arange(12.0).reshape(N, 2) / 7

    def query(t):
        a, _ = operator("semiseparable_triangular", t / 2)
        b, _ = operator("banded", t)
        return a @ stx.inv(b) @ rhs, stx.logdet(b)

    def reference(t):
        _, a = operator("semiseparable_triangular", t / 2)
        _, b = operator("banded", t)
        return jnp.sum(a @ jnp.linalg.solve(b, rhs)) + jnp.linalg.slogdet(b)[1]

    plan = stx.plan(query(jnp.array(0.2)), limits=LIMITS)

    def function(t):
        values = plan.results(query(t))
        return jnp.sum(values[0].value) + values[1].value

    points = jnp.array([0.1, 0.2, 0.4])
    np.testing.assert_allclose(
        jax.jit(jax.vmap(function))(points), jax.vmap(reference)(points), rtol=2e-10
    )
    np.testing.assert_allclose(
        jax.jit(jax.vmap(jax.grad(function)))(points),
        jax.vmap(jax.grad(reference))(points),
        rtol=2e-10,
    )


@pytest.mark.parametrize(
    "kind", ["diagonal", "banded", "semiseparable", "semiseparable_triangular", "hodlr", "low_rank"]
)
def test_torch_nested_queries_and_shared_derivatives(kind):
    torch = pytest.importorskip("torch")
    t = torch.tensor(0.2, dtype=torch.float64)
    rhs = torch.linspace(0.2, 1.2, N, dtype=t.dtype)

    def build(t):
        d = torch.arange(3.0, 9.0, dtype=t.dtype) + t
        u = (torch.arange(N, dtype=t.dtype)[:, None] + 1) * (0.02 + t / 100)
        v = torch.ones((N, 1), dtype=t.dtype) * 0.1
        matrix = torch.diag(d)
        if kind == "diagonal":
            b = stx.diag(d, stx.positive_definite)
        elif kind == "banded":
            off = torch.ones(N - 1, dtype=t.dtype) * (0.1 + t / 100)
            b = stx.banded((off, d, off), (-1, 0, 1), stx.positive_definite)
            matrix = matrix + torch.diag(off, -1) + torch.diag(off, 1)
        elif kind.startswith("semiseparable"):
            lower = torch.tril(u @ v.T, -1)
            if kind == "semiseparable":
                b = stx.assume(semiseparable(d, u, v), stx.positive_definite)
                matrix = matrix + lower + lower.T
            else:
                b = semiseparable_triangular(d, u, v)
                matrix = matrix + lower
        elif kind == "hodlr":
            blocks = torch.diag(d[:3]), torch.diag(d[3:])
            cross = u[:3] @ v[3:].T
            b = hodlr(blocks, (((u[:3], v[3:]),),), stx.positive_definite)
            matrix = torch.cat(
                (torch.cat((blocks[0], cross), dim=1), torch.cat((cross.T, blocks[1]), dim=1))
            )
        else:
            b = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
            matrix = matrix + u @ u.T
        left = torch.diag(d / 2) + torch.tril(u @ v.T, -1)
        return semiseparable_triangular(d / 2, u, v), b, left, matrix

    def query(t):
        a, b, _, _ = build(t)
        c = a @ stx.inv(b)
        return c @ rhs, stx.logabsdet(b), stx.quadratic_form(c, rhs), stx.diagonal(c), stx.trace(c)

    def reference(t):
        _, _, a, b = build(t)
        c = torch.linalg.solve(b.T, a.T).T
        return c @ rhs, torch.linalg.slogdet(b)[1], rhs @ c @ rhs, torch.diag(c), torch.trace(c)

    plan = stx.plan(query(t), limits=LIMITS)

    def function(t):
        return tuple(r.value for r in plan.results(query(t)))

    value, tangent = torch.func.jvp(function, (t,), (torch.ones_like(t),))
    expected, expected_tangent = torch.func.jvp(reference, (t,), (torch.ones_like(t),))
    for actual, wanted in zip((*value, *tangent), (*expected, *expected_tangent), strict=True):
        torch.testing.assert_close(actual, wanted, rtol=2e-9, atol=2e-10)
    point = t.detach().requires_grad_()
    weights = tuple(torch.cos(v) for v in value)
    scalar = sum((w * v).sum() for w, v in zip(weights, function(point), strict=True))
    dense_scalar = sum((w * v).sum() for w, v in zip(weights, reference(point), strict=True))
    adjoint = torch.autograd.grad(scalar, point)[0]
    torch.testing.assert_close(
        adjoint, torch.autograd.grad(dense_scalar, point)[0], rtol=2e-9, atol=2e-10
    )
    torch.testing.assert_close(
        adjoint,
        sum((w * dy).sum() for w, dy in zip(weights, tangent, strict=True)),
        rtol=2e-9,
        atol=2e-10,
    )
    no_factor_derivatives(plan)


@pytest.mark.slow
@pytest.mark.parametrize("offset", [-2, 0, 1, 8])
def test_complex_nested_diagonal_and_quad(offset):
    a = jnp.array([[2.0 + 0.1j, 0.3, -0.2j], [0.2j, 3.0, 0.1], [0.2, -0.1j, 2.5]])
    b = a + jnp.eye(3)
    rhs = jnp.array([0.3 + 0.2j, 1.0, -0.2j])
    da, db = jnp.cos(a), jnp.sin(b)

    def query(t):
        operator = stx.dense(a + t * da) @ stx.inv(stx.dense(b + t * db))
        return stx.diagonal(operator, offset=offset), stx.quadratic_form(operator, rhs)

    def reference(t):
        matrix = jnp.linalg.solve((b + t * db).T, (a + t * da).T).T
        return jnp.diag(matrix, k=offset), rhs.conj() @ matrix @ rhs

    plan = stx.plan(query(jnp.array(0.2)), limits=stx.Limits(max_dense_entries=0))
    compare(
        lambda t: tuple(r.value for r in plan.results(query(t))),
        reference,
        jnp.array(0.2),
        jnp.array(0.7),
    )
    no_factor_derivatives(plan)


@pytest.mark.slow
@pytest.mark.parametrize("quantity", [stx.apply, stx.quadratic_form, lambda a, b: stx.diagonal(a)])
def test_nested_failure_masks_primal_and_derivatives(quantity):
    def query(t):
        off = jnp.ones(2) / 10
        b = stx.banded(
            (off, jnp.array([1.0, -1.0, 2.0]) + t, off), (-1, 0, 1), stx.positive_definite
        )
        a = stx.dense(jnp.array([[2.0, 0.1, 0.0], [0.0, 3.0, 0.2], [0.1, 0.0, 4.0]]))
        return quantity(a @ stx.inv(b), jnp.ones(3))

    t = jnp.array(0.0)
    plan = stx.plan(query(t), limits=stx.Limits(max_dense_entries=0))
    result = plan.results(query(t))
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(result.value).all()

    def function(t):
        return plan(query(t))

    assert np.isnan(jax.jvp(function, (t,), (jnp.array(1.0),))[1]).all()
    assert np.isnan(jax.grad(lambda t: jnp.sum(function(t)))(t))


@pytest.mark.slow
@pytest.mark.parametrize("adjoint", [False, True])
def test_diagonal_plus_bands_preserves_orientation(adjoint):
    d = jnp.array([2.0 + 0.1j, 3.0 - 0.2j, 4.0 + 0.4j])
    bands = jnp.array([0.2 + 0.1j, -0.1j])
    rhs = jnp.array([0.1, 0.2, 0.3])

    def query(t):
        diagonal = stx.diag(d + t)
        band = stx.banded((bands + t / 10,), (1,))
        coefficient = diagonal.H + band.H if adjoint else diagonal + band
        return stx.solve(coefficient, rhs), stx.logabsdet(coefficient)

    def reference(t):
        matrix = jnp.diag(d + t) + jnp.diag(bands + t / 10, 1)
        if adjoint:
            matrix = matrix.conj().T
        return jnp.linalg.solve(matrix, rhs), jnp.linalg.slogdet(matrix)[1]

    t = jnp.array(0.2)
    plan = stx.plan(query(t), limits=stx.Limits(max_dense_entries=0))
    compare(
        lambda t: tuple(r.value for r in plan.results(query(t))),
        reference,
        t,
        jnp.array(0.7),
    )
    no_factor_derivatives(plan)


@pytest.mark.parametrize(
    *representative_cases(
        ("nested", [False, True]),
        (
            "kind,determinant",
            [(k, det) for k in KINDS for det in ("logabsdet", "slogdet")]
            + [(k, "logdet") for k in POSITIVE],
        ),
    )
)
def test_joint_factorization_smoke(kind, determinant, nested):
    test_joint_factorization(kind, determinant, nested)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "side,left_kind,kind",
            [
                pytest.param(
                    side,
                    left,
                    kind,
                    marks=() if index % 2 == position or kind == "diagonal" else pytest.mark.slow,
                )
                for position, side in enumerate(("left", "right"))
                for index, (left, kind) in enumerate(
                    [("semiseparable_triangular", k) for k in KINDS]
                    + [
                        ("semiseparable", "lti"),
                        ("lti", "semiseparable"),
                        ("hodlr", "block_banded"),
                    ]
                )
            ],
        )
    )
)
def test_nested_action_smoke(left_kind, kind, side):
    test_nested_action(left_kind, kind, side)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "quantity,kind",
            [
                pytest.param(
                    quantity,
                    kind,
                    marks=() if kind == "diagonal" or index % 6 == position else pytest.mark.slow,
                )
                for position, quantity in enumerate(
                    ("quadratic_form", "diagonal", "trace", "logabsdet", "slogdet", "solve")
                )
                for index, kind in enumerate(KINDS)
            ],
        )
    )
)
def test_nested_quantities_smoke(kind, quantity):
    test_nested_quantities(kind, quantity)


@pytest.mark.parametrize(*representative_cases(("base", ["diagonal", "banded", "semiseparable"])))
def test_mixed_sum_inverse_and_joint_derivatives_smoke(base):
    test_mixed_sum_inverse_and_joint_derivatives(base)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "quantity",
            [
                "apply",
                "solve",
                "quadratic_form",
                "diagonal",
                "trace",
                "logdet",
                "slogdet",
                "logabsdet",
            ],
        )
    )
)
def test_congruent_nested_inverse_plus_diagonal_smoke(quantity):
    test_congruent_nested_inverse_plus_diagonal(quantity)


@pytest.mark.parametrize(
    *representative_cases(("kind", ["diagonal", "semiseparable", "banded", "low_rank", "hodlr"]))
)
def test_nested_congruence_samples_smoke(kind):
    test_nested_congruence_samples(kind)


@pytest.mark.parametrize(*representative_cases(("offset", [-2, 0, 1, 8])))
def test_complex_nested_diagonal_and_quad_smoke(offset):
    test_complex_nested_diagonal_and_quad(offset)


@pytest.mark.parametrize(
    *representative_cases(
        ("quantity", [stx.apply, stx.quadratic_form, lambda a, b: stx.diagonal(a)])
    )
)
def test_nested_failure_masks_primal_and_derivatives_smoke(quantity):
    test_nested_failure_masks_primal_and_derivatives(quantity)


@pytest.mark.parametrize(*representative_cases(("adjoint", [False, True])))
def test_diagonal_plus_bands_preserves_orientation_smoke(adjoint):
    test_diagonal_plus_bands_preserves_orientation(adjoint)
