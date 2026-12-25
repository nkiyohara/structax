from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax import kernels
from structax.generic.named import logdet_slq
from structax.ir import guard, require, run
from structax.kernels import streams
from structax.methods import Method
from structax.operators import Diagonal
from structax.planner.structure import separate_inputs
from structax.queries import Apply
from structax.rules import Rules, reduction


def test_inverse_quadratic_offers_the_solvers_that_work_without_forming():
    matrix = jnp.array([[2.0, 0.1], [0.1, 4.0]])
    operator = stx.linear(
        lambda b, a: a @ b, matrix.shape, matrix.dtype, stx.positive_definite, inputs=(matrix,)
    )
    query = stx.quadratic_form(stx.inv(operator), jnp.ones(2))
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert set(failed.value.options) == {
        "limits=stx.Limits(max_dense_entries=4)",
        "stx.quadratic_form(inv(K), y, method=stx.methods.CG())",
        "stx.quadratic_form(inv(K), y, method=stx.methods.MINRES())",
        "stx.quadratic_form(inv(K), y, method=stx.methods.GMRES())",
        "stx.quadratic_form(inv(K), y, method=stx.methods.BiCGSTAB())",
        "stx.quadratic_form(inv(K), y, method=stx.methods.Chebyshev())",
        "stx.quadratic_form(inv(K), y, method=stx.methods.FlexibleCG())",
        "stx.quadratic_form(inv(K), y, method=stx.methods.FlexibleGMRES())",
        "stx.quadratic_form(inv(K), y, method=stx.methods.BlockCG())",
        "stx.quadratic_form(inv(K), y, method=stx.methods.BlockGMRES())",
    }


def test_a_quadratic_delegates_its_preconditioner_factory_to_the_solve():
    entries = jnp.array([2.0, 5.0])
    operator = stx.diag(entries, stx.positive_definite)
    visited = []

    def preconditioner(a):
        visited.append(type(a))
        return a

    method = stx.methods.CG(max_iterations=1, preconditioner=preconditioner)
    result = stx.results(stx.quadratic_form(stx.inv(operator), jnp.ones(2), method=method))
    assert visited == [Diagonal]
    assert result.ok
    np.testing.assert_allclose(result.value, 1 / 2 + 1 / 5)


@pytest.mark.parametrize("method", [stx.methods.CG, stx.methods.GMRES])
def test_named_quadratic_keeps_the_solve_status_per_rhs(method):
    operator = stx.diag(jnp.array([2.0, 5.0]), stx.positive_definite)
    rhs = jnp.array([[1.0, 1.0], [0.0, 1.0]])
    query = stx.quadratic_form(
        stx.inv(operator), rhs, method=method(rtol=1e-12, max_iterations=1, preconditioner=None)
    )
    answer = stx.results(query)
    np.testing.assert_array_equal(answer.status, [stx.Status.OK, stx.Status.NOT_CONVERGED])
    np.testing.assert_allclose(answer.value[0], 0.5)
    assert jnp.isnan(answer.value[1])


def test_quadratic_delegates_a_user_product_method_and_its_key_in_both_derivatives():
    class RandomScale(Method):
        pass

    @reduction(Apply, method=RandomScale)
    def scaled_action(a: Diagonal, vector, key):
        sign = kernels.rademacher(key, shape=(), dtype=a.dtype)
        return (1 + 0.5 * sign) * a.matvec(vector)

    rules = stx.api.default_rules.extend(scaled_action)
    key = jax.random.key(7)
    entries = jnp.array([1.5, 2.0])
    rhs = jnp.array([-1.0, 0.75])
    scale = 1 + 0.5 * jax.random.rademacher(key, (), dtype=entries.dtype)

    def value(d, b):
        return stx.compute(
            stx.quadratic_form(stx.diag(d), b, method=RandomScale(), key=key), rules=rules
        )

    directions = (jnp.array([0.2, -0.1]), jnp.array([0.3, 0.7]))
    q, dq = jax.jvp(value, (entries, rhs), directions)
    expected = (scale * rhs**2, 2 * scale * entries * rhs)
    np.testing.assert_allclose(q, scale * jnp.vdot(entries, rhs**2))
    np.testing.assert_allclose(
        dq, sum(jnp.vdot(g, d) for g, d in zip(expected, directions, strict=True))
    )
    for got, want in zip(jax.grad(value, argnums=(0, 1))(entries, rhs), expected, strict=True):
        np.testing.assert_allclose(got, want)


@pytest.mark.slow
@pytest.mark.parametrize("shape", [(3, 5), (5, 3)])
def test_rectangular_hutchinson_diagonal_uses_the_same_probes_in_the_pullback(shape):
    rng = np.random.default_rng(71)
    a = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    weights = rng.normal(size=min(shape)) + 1j * rng.normal(size=min(shape))
    key, method = jax.random.key(17), stx.methods.Hutchinson(9)
    z = kernels.rademacher(
        kernels.fold_in(key, tag=streams.HUTCHINSON),
        shape=(shape[1], method.num_probes),
        dtype=a.dtype,
    )
    n = min(shape)

    def samples(matrix):
        return z[:n].conj() * (matrix @ z)[:n]

    def estimate(matrix):
        return stx.results(stx.diagonal(stx.dense(matrix), method=method, key=key))

    answer = estimate(a)
    expected = samples(a)
    assert answer.ok
    np.testing.assert_allclose(answer.value, expected.mean(axis=1))
    np.testing.assert_allclose(
        answer.diagnostics.standard_error, expected.std(axis=1, ddof=1) / np.sqrt(method.num_probes)
    )
    computed = jax.grad(lambda matrix: jnp.vdot(weights, estimate(matrix).value).real)(a)
    direct = jax.grad(lambda matrix: jnp.vdot(weights, samples(matrix).mean(axis=1)).real)(a)
    np.testing.assert_allclose(computed, direct, atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("query", [stx.trace, stx.diagonal])
def test_inverse_estimate_differentiates_the_same_draws_in_their_original_order(query):
    rng = np.random.default_rng(73)
    a = jnp.asarray(4 * np.eye(4) + rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    weights = 0.6 - 1.2j if query is stx.trace else jnp.asarray([0.5, -0.7j, 1.4, 0.2 + 0.3j])
    key, method = jax.random.key(11), stx.methods.Hutchinson(5)
    z = kernels.rademacher(
        kernels.fold_in(key, tag=streams.HUTCHINSON), shape=(4, method.num_probes), dtype=a.dtype
    )
    rules = stx.api.default_rules.without("apply_sum")

    def estimate(matrix):
        inverse_query = query(stx.inv(stx.dense(matrix)), method=method, key=key)
        value = stx.compute(inverse_query, rules=rules)
        return jnp.vdot(weights, value).real

    def reference(matrix):
        entries = (z.conj() * jnp.linalg.solve(matrix, z)).mean(axis=1)
        return jnp.vdot(weights, entries.sum() if query is stx.trace else entries).real

    np.testing.assert_allclose(estimate(a), reference(a), atol=1e-12)
    np.testing.assert_allclose(jax.jit(jax.grad(estimate))(a), jax.grad(reference)(a), atol=1e-12)


@pytest.mark.parametrize("query", [stx.trace, stx.diagonal])
def test_one_probe_returns_the_draw_and_an_undefined_standard_error(query):
    diagonal = jnp.array([1.0, 3.0, -2.0])
    answer = stx.results(
        query(stx.diag(diagonal), method=stx.methods.Hutchinson(1), key=jax.random.key(2)),
    )
    assert answer.ok
    np.testing.assert_array_equal(answer.value, diagonal.sum() if query is stx.trace else diagonal)
    assert answer.diagnostics.standard_error.shape == answer.value.shape
    assert np.isnan(answer.diagnostics.standard_error).all()


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_hutchinson_standard_error_scales_with_the_matrix(scale):
    key, count = jax.random.key(11), 13
    z = np.asarray(
        kernels.rademacher(
            kernels.fold_in(key, tag=streams.HUTCHINSON), shape=(2, count), dtype=np.float64
        )
    )
    matrix = stx.dense(jnp.array([[0.0, scale], [scale, 0.0]]))
    answer = stx.results(stx.trace(matrix, method=stx.methods.Hutchinson(count), key=key))
    expected = np.std(2 * z[0] * z[1], ddof=1) / np.sqrt(count)
    np.testing.assert_allclose(answer.diagnostics.standard_error / scale, expected)


@pytest.mark.parametrize(
    "factory,args",
    [
        (stx.methods.Hutchinson, (0,)),
        (stx.methods.HutchPP, (2,)),
        (stx.methods.SLQ, (0,)),
        (lambda n: stx.methods.SLQ(2, num_steps=n), (0,)),
    ],
)
def test_estimator_settings_refuse_an_empty_sample_or_iteration(factory, args):
    with pytest.raises(ValueError, match="probe|step"):
        factory(*args)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_integer_operators_get_a_floating_point_estimator_remedy(backend):
    if backend == "jax":
        matrix = jnp.eye(3, dtype=jnp.int32)
        key = jax.random.key(13)
    else:
        torch = pytest.importorskip("torch")
        matrix = torch.eye(3, dtype=torch.int32)
        key = torch.tensor(13)
    with pytest.raises(stx.PlanningError, match="pass a floating-point array"):
        stx.plan(stx.trace(stx.dense(matrix), method=stx.methods.Hutchinson(3), key=key))


@pytest.mark.slow
@pytest.mark.parametrize("method", [stx.methods.CG, stx.methods.GMRES])
@pytest.mark.parametrize("backend", ["jax32", "torch32", "jax64"])
def test_default_iteration_tolerance_uses_the_working_precision(method, backend):
    matrix = [[2.3, 0.7, -0.1], [0.7, 3.1, 0.2], [-0.1, 0.2, 5.7]]
    b = [0.3, -1.2, 2.1]

    def solve(a, rhs):
        query = stx.solve(
            stx.dense(a, stx.positive_definite), rhs, method=method(preconditioner=None)
        )
        plan = stx.plan(query)
        instruction = next(i for i in plan._program.body if i.op in ("gmres", "conjugate_gradient"))
        expected = 1e-8 if backend == "jax64" else 100 * np.finfo(np.float32).eps
        assert dict(instruction.static)["rtol"] == expected
        answer = plan.results(query)
        assert answer.ok
        residual = np.asarray(b) - np.asarray(matrix) @ np.asarray(answer.value)
        assert np.linalg.norm(residual) <= expected * np.linalg.norm(b)

    if backend == "torch32":
        torch = pytest.importorskip("torch")
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            solve(torch.tensor(matrix), torch.tensor(b))
        finally:
            torch.set_default_dtype(previous)
    else:
        with jax.enable_x64(backend == "jax64"):
            solve(jnp.asarray(matrix), jnp.asarray(b))


@pytest.fixture(params=["jax", "torch"])
def integer_system(request):
    if request.param == "jax":
        diagonal = jnp.array([2, 4], dtype=jnp.int16)
        rhs, key = jnp.ones_like(diagonal), jax.random.key(13)
        dtype = jnp.asarray(1.0).dtype
    else:
        torch = pytest.importorskip("torch")
        diagonal = torch.tensor([2, 4], dtype=torch.int16)
        rhs, key = torch.ones_like(diagonal), torch.tensor(13)
        dtype = torch.tensor(1.0).numpy().dtype
    return stx.diag(diagonal, stx.positive_definite), rhs, key, dtype


@pytest.mark.parametrize(
    "method",
    [
        stx.methods.CG(rtol=1e-5, preconditioner=None),
        stx.methods.GMRES(rtol=1e-5, preconditioner=None),
        stx.methods.LSMR(rtol=1e-5),
    ],
    ids=["cg", "gmres", "lsmr"],
)
def test_integer_rhs_uses_the_working_precision_of_the_named_solve(integer_system, method):
    a, rhs, _, dtype = integer_system
    solve = stx.lstsq if isinstance(method, stx.methods.LSMR) else stx.solve
    answer = stx.results(solve(a, rhs, method=method))
    assert answer.ok
    assert np.asarray(answer.value).dtype == dtype
    np.testing.assert_allclose(answer.value, [0.5, 0.25], rtol=1e-5)


def test_lanczos_starts_in_the_working_precision_of_an_integer_matrix(integer_system):
    a, _, key, dtype = integer_system
    answer = stx.results(stx.eigvals(a, k=1, method=stx.methods.Lanczos(rtol=1e-5), key=key))
    assert answer.ok
    assert np.asarray(answer.value).dtype == dtype
    np.testing.assert_allclose(answer.value, [4.0], rtol=1e-5)


def test_slq_uses_floating_probes_for_an_integer_log_determinant(integer_system):
    a, _, key, dtype = integer_system
    answer = stx.results(stx.logdet(a, method=stx.methods.SLQ(num_probes=4, num_steps=2), key=key))
    assert answer.ok
    assert np.asarray(answer.value).dtype == dtype
    np.testing.assert_allclose(answer.value, np.log(8.0), rtol=1e-5)


@pytest.mark.torch
def test_named_queries_keep_the_stored_precision_of_an_integer_inverse():
    torch = pytest.importorskip("torch")
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        a = stx.inv(stx.diag(torch.tensor([2, 4], dtype=torch.int64), stx.positive_definite))
        key = torch.tensor(13)
        answers = stx.results(
            (
                stx.lstsq(a, torch.ones(2, dtype=torch.int16), method=stx.methods.LSMR()),
                stx.eigvals(a, k=1, method=stx.methods.Lanczos(), key=key),
                stx.trace(a, method=stx.methods.Hutchinson(4), key=key),
                stx.logdet(a, method=stx.methods.SLQ(4, num_steps=2), key=key),
            ),
        )
    finally:
        torch.set_default_dtype(default)
    expected_values = ([2.0, 4.0], [0.5], 0.75, -np.log(8.0))
    for answer, expected in zip(answers, expected_values, strict=True):
        assert answer.ok and answer.value.dtype == torch.float64
        np.testing.assert_allclose(answer.value, expected)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_hutchpp_splits_the_draws_and_reports_the_residual_standard_error(backend):
    rng = np.random.default_rng(32)
    matrix = rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7))
    if backend == "jax":
        a, key = jnp.asarray(matrix), jax.random.key(34)
    else:
        torch = pytest.importorskip("torch")
        a, key = torch.tensor(matrix), torch.tensor(34)
    method = stx.methods.HutchPP(11)
    count = method.num_probes // 3
    first, second = kernels.split_key(key, count=2)
    sketch = np.asarray(
        kernels.rademacher(
            kernels.fold_in(first, tag=streams.HUTCH_PP), shape=(7, count), dtype=matrix.dtype
        )
    )
    probes = np.asarray(
        kernels.rademacher(
            kernels.fold_in(second, tag=streams.HUTCH_PP), shape=(7, count), dtype=matrix.dtype
        )
    )
    basis, _ = np.linalg.qr(matrix @ sketch)
    residual = probes - basis @ (basis.conj().T @ probes)
    exact = np.trace(basis.conj().T @ matrix @ basis)
    samples = np.diag(residual.conj().T @ matrix @ residual)

    estimate = stx.results(stx.trace(stx.dense(a), method=method, key=key))
    assert estimate.ok
    np.testing.assert_allclose(estimate.value, exact + samples.mean(), atol=1e-12)
    np.testing.assert_allclose(
        estimate.diagnostics.standard_error, samples.std(ddof=1) / count**0.5
    )


@pytest.mark.parametrize("joint_sample", [False, True])
def test_hutchpp_holds_its_basis_with_a_joint_sample(joint_sample):
    def estimate(matrix):
        a = stx.dense(matrix, stx.positive_definite)
        query = stx.trace(a, method=stx.methods.HutchPP(6), key=jax.random.key(41))
        if joint_sample:
            sample, trace = stx.compute((stx.sample(a, jax.random.key(14)), query))
            return jnp.sum(sample) + trace
        return stx.compute(query)

    assert np.isfinite(jax.grad(estimate)(jnp.eye(4))).all()


def test_slq_rejects_a_nonfinite_start(monkeypatch):
    draw = kernels.rademacher

    def nonfinite(key, *, shape, dtype):
        return draw(key, shape=shape, dtype=dtype) * float("nan")

    monkeypatch.setattr(kernels, "rademacher", nonfinite)
    a = stx.linear(lambda x: x, (3, 3), np.float64, stx.positive_definite)
    answer = stx.results(
        stx.logdet(a, method=stx.methods.SLQ(2, num_steps=3), key=jax.random.key(17))
    )
    assert answer.status == stx.Status.UNRESOLVED
    assert np.isnan(answer.value)


def test_slq_rejects_a_nonpositive_quadrature_node():
    # Keep the failure in the quadrature: stored diagonals verify their PSD promise earlier.
    a = stx.linear(lambda x: jnp.array([-3.0, 2.0]) * x, (2, 2), np.float64, stx.positive_definite)
    answer = stx.results(
        stx.logdet(a, method=stx.methods.SLQ(4, num_steps=2), key=jax.random.key(31))
    )
    assert answer.status == stx.Status.UNRESOLVED
    assert np.isnan(answer.value)


def test_slq_inherits_the_status_of_its_action():
    @reduction(Apply)
    def guarded_action(a: Diagonal, vector):
        return guard(a.matvec(vector), require(kernels.abs(vector[0]) > 2, stx.Status.VIOLATED))

    a = stx.diag(jnp.array([1.0, 2.0]), stx.positive_definite)
    query = stx.logdet(a, method=stx.methods.SLQ(4, num_steps=2), key=jax.random.key(25))
    answer = stx.results(query, rules=Rules((logdet_slq, guarded_action)))
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(answer.value)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_slq_matches_each_probe_of_the_exact_matrix_log_at_full_order(backend):
    matrix = np.array([[3.0, 0.2j, 0.7], [-0.2j, 4.0, 0.3j], [0.7, -0.3j, 2.0]])
    if backend == "jax":
        a, key = jnp.asarray(matrix), jax.random.key(5)
    else:
        torch = pytest.importorskip("torch")
        a, key = torch.tensor(matrix), torch.tensor(5)
    method = stx.methods.SLQ(13, num_steps=3)
    z = np.asarray(
        kernels.rademacher(
            kernels.fold_in(key, tag=streams.SLQ), shape=(3, method.num_probes), dtype=matrix.dtype
        )
    )
    values, basis = np.linalg.eigh(matrix)
    samples = np.log(values) @ np.abs(basis.conj().T @ z) ** 2
    answer = stx.results(stx.logdet(stx.dense(a, stx.positive_definite), method=method, key=key))
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.mean(samples), atol=1e-12)
    np.testing.assert_allclose(answer.diagnostics.standard_error, np.std(samples, ddof=1) / 13**0.5)


@pytest.mark.parametrize("quantity", [stx.logdet, stx.logabsdet, stx.slogdet])
def test_slq_derivative_names_the_identity_for_its_derivative_mode(quantity):
    a = stx.diag(jnp.ones(2), stx.positive_definite)
    key = jax.random.key(0)
    for kind in ("pullback", "tangent"):
        fixed = quantity(a, method=stx.methods.SLQ(2), key=key)
        quadrature = stx.api.default_rules.differential(kind, fixed)
        assert quadrature.proof == "Structax.Derivatives.log_gauss_quadrature"
        assert "Daleckii–Krein" in quadrature.reference
        jacobi = stx.api.default_rules.differential(kind, quantity(a))
        assert jacobi.proof == (
            "Structax.Derivatives.logdet"
            if quantity is stx.logdet
            else "Structax.Derivatives.slogdet"
        )
        for solve in (None, stx.methods.CG()):
            query = quantity(
                a, method=stx.methods.SLQ(2, inner_method=solve, derivative="logdet"), key=key
            )
            assert stx.api.default_rules.differential(kind, query) is jacobi


def test_slq_distinguishes_the_fixed_key_and_jacobi_derivatives():
    key = jax.random.key(1)

    def estimate(t, derivative="quadrature"):
        a = stx.dense(jnp.array([[2.0, t], [t, 2.0]]), stx.positive_definite)
        return stx.compute(
            stx.logdet(a, method=stx.methods.SLQ(1, num_steps=2, derivative=derivative), key=key)
        )

    t, h = 0.1, 1e-5
    fixed_key_derivative = (estimate(t + h) - estimate(t - h)) / (2 * h)
    jacobi = jax.grad(lambda x: estimate(x, "logdet"))(t)
    assert fixed_key_derivative > 0 > jacobi
    np.testing.assert_allclose(jacobi, -2 * t / (4 - t**2))
    forward = jax.jvp(estimate, (t,), (1.0,))[1]
    reverse = jax.grad(estimate)(t)
    np.testing.assert_allclose([forward, reverse], fixed_key_derivative, rtol=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("inverse", [False, True])
def test_truncated_complex_slq_differentiates_the_same_draw_on_a_matrix_free_operator(
    backend, inverse
):
    matrix = np.array([[2, 0.5j, 0.3], [-0.5j, 3, 0.2j], [0.3, -0.2j, 5]])
    direction = np.array([[0.25, 0.3j, 0.2], [-0.3j, -0.4, 0.5j], [0.2, -0.5j, 0.1]])
    if backend == "torch":
        torch = pytest.importorskip("torch")
        matrix, direction = torch.tensor(matrix), torch.tensor(direction)
        key = torch.tensor(3)
    else:
        matrix, direction = jnp.asarray(matrix), jnp.asarray(direction)
        key = jax.random.key(3)

    def product(v, m):
        return m @ v

    def estimate(entries):
        a = stx.linear(product, (3, 3), entries.dtype, stx.positive_definite, inputs=(entries,))
        solver = stx.methods.CG(rtol=1e-13, preconditioner=None) if inverse else None
        method = stx.methods.SLQ(3, num_steps=2, inner_method=solver)
        return stx.compute(
            stx.logdet(stx.inv(a) if inverse else a, method=method, key=key),
            limits=stx.Limits(max_dense_entries=0),
        )

    h = 1e-5
    difference = (estimate(matrix + h * direction) - estimate(matrix - h * direction)) / (2 * h)
    if backend == "torch":
        matrix.requires_grad_()
        gradient = torch.autograd.grad(estimate(matrix), matrix)[0]
        reverse = torch.real((gradient.conj() * direction).sum())
        forward = torch.func.jvp(estimate, (matrix,), (direction,))[1].detach()
        torch.testing.assert_close(gradient, gradient.mH)
    else:
        gradient = jax.jit(jax.grad(estimate))(matrix)
        reverse = jnp.real(jnp.sum(gradient * direction))
        forward = jax.jvp(jax.jit(estimate), (matrix,), (direction,))[1]
        np.testing.assert_allclose(gradient, gradient.conj().T, atol=1e-12)
    np.testing.assert_allclose([float(forward), float(reverse)], float(difference), atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("quantity", [stx.logdet, stx.logabsdet, stx.slogdet])
def test_fixed_key_slq_differentiates_an_inverse_in_the_coefficient(quantity):
    key = jax.random.key(13)
    base = stx.diag(jnp.array([1.5, 3.0, 2.5]), stx.positive_definite)

    def value(entries):
        coefficient = stx.inv(stx.diag(entries, stx.positive_definite)) + base
        query = quantity(coefficient, method=stx.methods.SLQ(4, num_steps=2), key=key)
        result = stx.compute(query, limits=stx.Limits(max_dense_entries=0))
        return result[0] + result[1] if quantity is stx.slogdet else result

    entries = jnp.array([1.1, 2.1, 1.7])
    direction = jnp.array([-0.1, 0.3, 0.7])
    h = 1e-5
    difference = (value(entries + h * direction) - value(entries - h * direction)) / (2 * h)
    reverse = jax.grad(value)(entries) @ direction
    forward = jax.jvp(value, (entries,), (direction,))[1]
    np.testing.assert_allclose([forward, reverse], difference, atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("compose", [stx.block_diag, stx.kron])
def test_fixed_key_slq_differentiates_inverses_inside_direct_sums_and_kronecker_products(compose):
    key = jax.random.key(2)

    def estimate(d):
        first = stx.inv(stx.diag(d, stx.positive_definite))
        second = stx.diag(d + 1, stx.positive_definite)
        query = stx.logdet(compose(first, second), method=stx.methods.SLQ(3, num_steps=2), key=key)
        return stx.compute(query, limits=stx.Limits(max_dense_entries=0))

    d, v = jnp.array([2.0, 3.0]), jnp.array([0.3, -0.1])
    h = 1e-5
    difference = (estimate(d + h * v) - estimate(d - h * v)) / (2 * h)
    np.testing.assert_allclose(jax.jvp(estimate, (d,), (v,))[1], difference, atol=1e-9)
    np.testing.assert_allclose(jax.grad(estimate)(d) @ v, difference, atol=1e-9)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_an_unused_slq_estimate_does_not_require_a_surrogate_gradient(backend):
    def objective(entries, rhs, key):
        a = stx.diag(entries, stx.positive_definite)
        queries = stx.solve(a, rhs), stx.logdet(a, method=stx.methods.SLQ(1, num_steps=2), key=key)
        return stx.compute(queries)[0].sum()

    if backend == "torch":
        torch = pytest.importorskip("torch")
        d = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
        objective(d, torch.ones_like(d), torch.tensor(1)).backward()
        actual = d.grad
    else:
        d = jnp.array([2.0, 3.0])

        def solve_loss(entries):
            return objective(entries, jnp.ones_like(d), jax.random.key(1))

        actual = jax.jit(jax.grad(solve_loss))(d)
        np.testing.assert_allclose(jax.jvp(solve_loss, (d,), (d,))[1], -5 / 6)
    np.testing.assert_allclose(actual, [-0.25, -1 / 9])


def test_slq_uses_the_exact_jacobi_gradient():
    a = jnp.array([[4.0, 0.3, 0.5], [0.3, 2.0, 0.4], [0.5, 0.4, 3.0]])

    def logdet(matrix):
        op = stx.dense(matrix, stx.positive_definite)
        return stx.compute(
            stx.logdet(
                op,
                method=stx.methods.SLQ(1, num_steps=1, derivative="logdet"),
                key=jax.random.key(9),
            )
        )

    np.testing.assert_allclose(jax.grad(logdet)(a), jnp.linalg.inv(a).T, atol=1e-12)


def test_slq_refuses_a_jacobi_gradient_that_would_exceed_the_forming_limit():
    def logdet(matrix):
        a = stx.linear(
            lambda v, m: m @ v, matrix.shape, matrix.dtype, stx.positive_definite, inputs=(matrix,)
        )
        query = stx.logdet(
            a, method=stx.methods.SLQ(3, num_steps=2, derivative="logdet"), key=jax.random.key(4)
        )
        return stx.compute(query, limits=stx.Limits(max_dense_entries=1))

    matrix = jnp.diag(jnp.array([2.0, 3.0, 4.0]))
    assert jnp.isfinite(logdet(matrix))
    with pytest.raises(stx.Unsupported, match="No admissible derivative for LogDet"):
        jax.grad(logdet)(matrix)


@pytest.mark.parametrize("expression", ["product", "weighted sum", "inverse"])
def test_estimator_routes_a_named_solve_only_to_the_inverse(expression):
    key, count = jax.random.key(21), 7
    matrix = jnp.array([[3.0, 0.4], [0.4, 2.0]])
    other = jnp.array([[-0.3, 0.7], [1.1, 2.0]])
    inverse = stx.inv(stx.dense(matrix, stx.positive_definite))
    z = jax.random.rademacher(jax.random.fold_in(key, streams.HUTCHINSON), (2, count), jnp.float64)
    inner = stx.methods.CG(rtol=1e-13, preconditioner=None)
    if expression == "product":
        operator = inverse @ stx.dense(other)
        images = jnp.linalg.solve(matrix, other @ z)
    elif expression == "weighted sum":
        operator = 2.5 * inverse - 0.75 * stx.dense(other)
        images = 2.5 * jnp.linalg.solve(matrix, z) - 0.75 * (other @ z)
    else:
        operator, inner = inverse, None
        images = jnp.linalg.solve(matrix, z)

    query = stx.trace(operator, method=stx.methods.Hutchinson(count, inner_method=inner), key=key)
    plan = stx.plan(query)
    answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, jnp.sum(z * images, axis=0).mean(), rtol=1e-12)
    assert ("conjugate_gradients" in plan.explain()) == (inner is not None)
    if inner is None:
        assert "cholesky" in plan.explain()


@pytest.mark.parametrize(
    "quantity,method",
    [
        (stx.trace, stx.methods.Hutchinson),
        (stx.diagonal, stx.methods.Hutchinson),
        (stx.trace, stx.methods.HutchPP),
        (stx.logdet, stx.methods.SLQ),
    ],
)
def test_estimate_inherits_nonconvergence_of_its_inner_solve(quantity, method):
    matrix = jnp.diag(jnp.array([1.0, 2.0, 4.0, 8.0]))
    inverse = stx.inv(stx.dense(matrix, stx.positive_definite))
    cg = stx.methods.CG(rtol=1e-13, max_iterations=1, preconditioner=None)
    query = quantity(inverse, method=method(6, inner_method=cg), key=jax.random.key(25))
    answer = stx.results(query)
    assert answer.status == stx.Status.NOT_CONVERGED
    assert np.isnan(answer.value).all()


@pytest.mark.slow
@pytest.mark.parametrize(
    "quantity", ["inverse trace", "inverse diagonal", "logdet", "inverse logdet"]
)
def test_nested_estimator_jvp_and_vjp_pair_the_same_complex_probes(quantity):
    rng = np.random.default_rng(41)
    matrix, direction = (
        jnp.asarray(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)
    )
    matrix = matrix @ matrix.conj().T + 2 * jnp.eye(4)
    cg = stx.methods.CG(rtol=1e-13, preconditioner=None)
    key, count = jax.random.key(19), 5
    z = jax.random.rademacher(
        jax.random.fold_in(key, streams.SLQ if quantity.endswith("logdet") else streams.HUTCHINSON),
        (4, count),
        jnp.float64,
    ).astype(matrix.dtype)
    solved = jnp.linalg.solve(matrix, z)

    def value(a):
        op = stx.dense(a, stx.positive_definite)
        if quantity.startswith("inverse"):
            op = stx.inv(op)
        if quantity.endswith("logdet"):
            query = stx.logdet(
                op,
                method=stx.methods.SLQ(count, num_steps=2, inner_method=cg, derivative="logdet"),
                key=key,
            )
        else:
            estimator = stx.trace if quantity == "inverse trace" else stx.diagonal
            query = estimator(op, method=stx.methods.Hutchinson(count, inner_method=cg), key=key)
        return stx.compute(query)

    if quantity == "logdet":
        expected = jnp.vdot(solved, direction @ z).real / count
    elif quantity == "inverse logdet":
        expected = -jnp.vdot(z, direction @ solved).real / count
    else:
        images = -jnp.linalg.solve(matrix, direction @ solved)
        diagonal = (z.conj() * images).mean(axis=1)
        expected = diagonal.sum() if quantity == "inverse trace" else diagonal

    _, tangent = jax.jvp(value, (matrix,), (direction,))
    np.testing.assert_allclose(tangent, expected, rtol=2e-10, atol=2e-11)
    bar = jnp.asarray(rng.normal(size=expected.shape))
    if jnp.iscomplexobj(expected):
        bar = bar + 1j * rng.normal(size=bar.shape)
    gradient = jax.grad(lambda a: jnp.vdot(bar, value(a)).real)(matrix)
    np.testing.assert_allclose(
        jnp.sum(gradient * direction).real, jnp.vdot(bar, tangent).real, rtol=2e-10, atol=2e-11
    )


@pytest.mark.parametrize("position", ["whole", "factor", "term"])
def test_named_solve_on_a_distributed_inverse_reaches_the_estimator(position):
    a = stx.dense(jnp.array([[3.0, 0.4], [0.4, 2.0]]), stx.positive_definite)
    b = stx.dense(jnp.array([[2.5, 0.7], [0.7, 1.8]]), stx.positive_definite)
    inverse = stx.inv(stx.kron(a, b))
    other = stx.dense(jnp.diag(jnp.array([1.0, 1.3, 1.5, 1.8])))
    if position == "factor":
        operator = inverse @ other
    elif position == "term":
        operator = other + 2 * inverse
    else:
        operator = inverse
    cg = stx.methods.CG(rtol=1e-13, max_iterations=1, preconditioner=None)
    query = stx.trace(
        operator, method=stx.methods.Hutchinson(4, inner_method=cg), key=jax.random.key(3)
    )
    plan = stx.plan(query)
    answer = plan.results(query)
    assert answer.status == stx.Status.NOT_CONVERGED
    assert np.isnan(answer.value)
    steps = [
        line
        for line in plan.explain().splitlines()
        if line.strip().startswith("conjugate_gradients  (")
    ]
    assert len(steps) == 1
    if position == "whole":
        assert "(K)" in steps[0]


@pytest.mark.parametrize("kronecker", [False, True])
def test_permutation_after_an_inverse_preserves_the_coefficient_of_cg(kronecker):
    matrix = jnp.array([[3.0, 0.2], [0.2, 2.0]])
    a = stx.dense(matrix, stx.positive_definite)
    if kronecker:
        b = jnp.array([[2.0, 0.4], [0.4, 1.5]])
        a = stx.kron(a, stx.dense(b, stx.positive_definite))
        matrix = jnp.kron(matrix, b)
    indices = jnp.arange(matrix.shape[0] - 1, -1, -1, dtype=jnp.int32)
    key, count = jax.random.key(4), 5
    method = stx.methods.Hutchinson(
        count, inner_method=stx.methods.CG(rtol=1e-13, preconditioner=None)
    )
    z = jax.random.rademacher(
        jax.random.fold_in(key, streams.HUTCHINSON), (matrix.shape[0], count), jnp.float64
    )
    expected = jnp.sum(z * jnp.linalg.solve(matrix, z[indices]), axis=0).mean()
    for permutation in (stx.permutation(indices), stx.dense(jnp.eye(matrix.shape[0])[indices])):
        query = stx.trace(stx.inv(a) @ permutation, method=method, key=key)
        answer = stx.results(query)
        assert answer.ok
        np.testing.assert_allclose(answer.value, expected, rtol=2e-12)


@pytest.mark.parametrize("iterations", [None, 0])
def test_explicit_inverse_solves_its_coefficient_when_a_term_is_an_inverse(iterations):
    a = jnp.array([[3.0, 0.2], [0.2, 2.0]])
    diagonal = jnp.array([2.0, 3.0])
    coefficient = stx.assume(
        stx.dense(a, stx.positive_definite) + stx.inv(stx.diag(diagonal, stx.positive_definite)),
        stx.positive_definite,
    )
    key, count = jax.random.key(3), 5
    method = stx.methods.Hutchinson(
        count, inner_method=stx.methods.CG(max_iterations=iterations, preconditioner=None)
    )
    query = stx.trace(stx.inv(coefficient), method=method, key=key)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
    answer = plan.results(query)
    assert any(i.op == "conjugate_gradient" for i in plan._program.body)
    if iterations == 0:
        assert answer.status == stx.Status.NOT_CONVERGED
        assert np.isnan(answer.value)
    else:
        z = jax.random.rademacher(
            jax.random.fold_in(key, streams.HUTCHINSON), (2, count), jnp.float64
        )
        expected = jnp.sum(z * jnp.linalg.solve(a + jnp.diag(1 / diagonal), z), axis=0).mean()
        assert answer.ok
        np.testing.assert_allclose(answer.value, expected, rtol=2e-12)


@pytest.mark.slow
@pytest.mark.parametrize("joint", [False, True])
def test_slq_derivatives_preserve_the_whole_solve_and_its_status(joint):
    a = jnp.array([[3.0, 0.4], [0.4, 2.0]])
    b = jnp.array([[2.5, 0.7], [0.7, 1.8]])
    cg = stx.methods.CG(rtol=1e-13, max_iterations=1, preconditioner=None)
    estimator = stx.methods.SLQ(4, num_steps=3, inner_method=cg, derivative="logdet")
    key = jax.random.key(3)

    def queries(x):
        coefficient = stx.kron(
            stx.dense(x, stx.positive_definite), stx.dense(b, stx.positive_definite)
        )
        logdet = stx.logdet(coefficient, method=estimator, key=key)
        return (stx.solve(coefficient, jnp.ones(4)), logdet) if joint else (logdet,)

    def value(x):
        return stx.compute(queries(x))[-1]

    primal, tangent = jax.jvp(value, (a,), (jnp.ones_like(a),))
    assert np.isfinite(primal)
    assert np.isnan(tangent)
    assert np.isnan(jax.grad(value)(a)).all()

    workload = queries(a)
    plan = stx.plan(workload)
    _, arrays = separate_inputs(workload)
    records = run(plan._program, arrays, plan.backend)
    roots = records[: len(workload)]
    held = tuple(r.value for r in records[len(workload) :])
    fixed = (*arrays, *held, *(r.value for r in roots))
    directions = tuple(jnp.ones_like(arrays[i]) for i in plan._forward.floating)
    seeds = tuple(jnp.ones_like(r.value) for r in roots)
    masks = tuple(r.status == stx.Status.OK for r in roots)
    varied = tuple(arrays[i] for i in plan._reverse.floating)
    for program, inputs in (
        (plan._forward.program, (*fixed, *directions)),
        (plan._reverse.scalar_program, (*fixed, *seeds, *masks, *varied)),
    ):
        assert run(program, inputs, plan.backend)[-1].status == stx.Status.NOT_CONVERGED


@pytest.mark.parametrize(
    "method",
    [
        stx.methods.CG,
        stx.methods.GMRES,
        stx.methods.LSMR,
        stx.methods.Lanczos,
        stx.methods.LOBPCG,
        stx.methods.TaylorExp,
        stx.methods.LanczosFunction,
        stx.methods.Arnoldi,
        stx.methods.ADI,
        stx.methods.CyclicReduction,
    ],
)
def test_user_named_iterations_check_their_tolerance(method):
    for invalid in (True, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="rtol"):
            method(rtol=invalid)


@pytest.mark.parametrize("method", [stx.methods.ADI, stx.methods.CyclicReduction])
def test_extended_iterations_check_absolute_tolerance(method):
    for invalid in (True, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="atol"):
            method(atol=invalid)


@pytest.mark.parametrize(
    "method,name",
    [
        (stx.methods.TaylorExp, "max_terms"),
        (stx.methods.TaylorExp, "num_substeps"),
        (stx.methods.LanczosFunction, "num_steps"),
        (stx.methods.Arnoldi, "num_steps"),
        (stx.methods.Arnoldi, "num_cycles"),
        (stx.methods.ADI, "max_iterations"),
        (stx.methods.Lanczos, "num_steps"),
    ],
)
def test_extended_iterations_normalize_counts_and_tolerances(method, name):
    for invalid in (True, 0, 1.5):
        with pytest.raises(ValueError, match=name):
            method(**{name: invalid})
    setting = method(**{name: np.int64(2), "rtol": Fraction(1, 1000)})
    assert type(getattr(setting, name)) is int
    assert type(setting.rtol) is float and setting.rtol == 0.001


@pytest.mark.parametrize(
    "estimator", [stx.methods.Hutchinson, stx.methods.HutchPP, stx.methods.SLQ]
)
def test_stochastic_probe_counts_are_integers(estimator):
    with pytest.raises(ValueError, match="probes"):
        estimator(3.5)


def test_non_native_numeric_settings_use_the_same_plan_and_run():
    method = stx.methods.CG(rtol=Fraction(1, 1000), max_iterations=np.int64(2), preconditioner=None)
    assert type(method.rtol) is float and type(method.max_iterations) is int
    matrix = stx.dense(jnp.diag(jnp.array([2.0, 4.0])), stx.positive_definite)
    rhs = jnp.ones(2)
    query = stx.solve(matrix, rhs, method=method)
    native = stx.solve(
        matrix, rhs, method=stx.methods.CG(rtol=0.001, max_iterations=2, preconditioner=None)
    )
    assert stx.plan(query) is stx.plan(native)
    np.testing.assert_allclose(stx.compute(query, errors="raise"), [0.5, 0.25], rtol=1e-6)


@pytest.mark.parametrize("method", [stx.methods.Nystrom, stx.methods.PivotedCholesky])
def test_low_rank_preconditioners_normalize_rank_and_shift(method):
    specification = method(np.int64(2), shift=Fraction(1, 4))
    assert type(specification.rank) is int and type(specification.shift) is float
    assert specification.shift == 0.25


@pytest.mark.parametrize("method", [stx.methods.Hutchinson, stx.methods.HutchPP, stx.methods.SLQ])
def test_estimators_reject_unknown_solve_specifications_on_construction(method):
    with pytest.raises(ValueError, match="inner_method must be"):
        method(4, inner_method="typo")


@pytest.mark.parametrize(
    "method,setting",
    [
        (stx.methods.CG, 1),
        (stx.methods.GMRES, "typo"),
        (stx.methods.LOBPCG, "typo"),
        (stx.methods.Auto, object()),
    ],
)
def test_methods_reject_invalid_preconditioners_on_construction(method, setting):
    with pytest.raises(ValueError, match="preconditioner"):
        method(preconditioner=setting)


def test_eigenpair_selection_is_static():
    with pytest.raises(ValueError, match="which"):
        stx.eigenpairs(stx.diag(np.ones(2)), which=np.array(["largest"]))


@pytest.mark.slow
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("solver", [None, stx.methods.CG(rtol=1e-13, preconditioner=None)])
@pytest.mark.parametrize("derivative", ["quadrature", "logdet"])
def test_slq_solver_and_derivative_modes_are_independent(inverse, solver, derivative):
    matrix = jnp.array([[2.0, 0.3, -0.2], [0.3, 3.0, 0.1], [-0.2, 0.1, 5.0]])
    direction = jnp.array([[0.1, 0.2, 0.0], [0.2, -0.3, 0.4], [0.0, 0.4, 0.2]])
    key, count = jax.random.key(6), 2
    method = stx.methods.SLQ(count, num_steps=2, inner_method=solver, derivative=derivative)

    def query(entries, method=method):
        a = stx.dense(entries, stx.positive_definite)
        return stx.logdet(stx.inv(a) if inverse else a, method=method, key=key)

    def estimate(entries):
        return stx.compute(query(entries), errors="raise")

    # Selecting a derivative never changes the primal estimate.
    default = stx.compute(
        query(matrix, stx.methods.SLQ(count, num_steps=2, inner_method=solver)), errors="raise"
    )
    np.testing.assert_allclose(estimate(matrix), default, atol=1e-12)
    if derivative == "quadrature":
        h = 1e-5
        expected = (estimate(matrix + h * direction) - estimate(matrix - h * direction)) / (2 * h)
    elif solver is None:
        expected = jnp.trace(jnp.linalg.solve(matrix, direction)) * (-1 if inverse else 1)
    else:
        z = jax.random.rademacher(jax.random.fold_in(key, streams.SLQ), (3, count), jnp.float64)
        solved = jnp.linalg.solve(matrix, z)
        expected = jnp.vdot(solved, direction @ z) / count * (-1 if inverse else 1)
    forward = jax.jvp(estimate, (matrix,), (direction,))[1]
    reverse = jnp.vdot(jax.grad(estimate)(matrix), direction)
    np.testing.assert_allclose([forward, reverse], expected, rtol=2e-7, atol=1e-9)
    primal = stx.plan(query(matrix))
    assert ("conjugate_gradients" in primal.explain()) == (inverse and solver is not None)


@pytest.mark.parametrize("derivative", ["exact", "jacobi", None, 1, []])
def test_slq_rejects_unknown_derivative_modes(derivative):
    with pytest.raises(ValueError, match='SLQ derivative must be "quadrature" or "logdet"'):
        stx.methods.SLQ(2, derivative=derivative)


def test_slq_solve_accepts_only_methods_or_none():
    with pytest.raises(ValueError, match="inner_method must be a method or None"):
        stx.methods.SLQ(2, inner_method="exact")


@pytest.mark.parametrize(
    *representative_cases(
        ("derivative", ["quadrature", "logdet"]),
        ("solver", [None, stx.methods.CG(rtol=1e-13, preconditioner=None)]),
        ("inverse", [False, True]),
    )
)
def test_slq_solver_and_derivative_modes_are_independent_smoke(inverse, solver, derivative):
    test_slq_solver_and_derivative_modes_are_independent(inverse, solver, derivative)


@pytest.mark.parametrize(*representative_cases(("shape", [(3, 5), (5, 3)])))
def test_rectangular_hutchinson_diagonal_uses_the_same_probes_in_the_pullback_smoke(shape):
    test_rectangular_hutchinson_diagonal_uses_the_same_probes_in_the_pullback(shape)


@pytest.mark.parametrize(*representative_cases(("query", [stx.trace, stx.diagonal])))
def test_inverse_estimate_differentiates_the_same_draws_in_their_original_order_smoke(
    query,
):
    test_inverse_estimate_differentiates_the_same_draws_in_their_original_order(query)


@pytest.mark.parametrize(
    *representative_cases(
        ("backend", ["jax32", "torch32", "jax64"]), ("method", [stx.methods.CG, stx.methods.GMRES])
    )
)
def test_default_iteration_tolerance_uses_the_working_precision_smoke(method, backend):
    test_default_iteration_tolerance_uses_the_working_precision(method, backend)


@pytest.mark.parametrize(
    *representative_cases(("inverse", [False, True]), ("backend", ["jax", "torch"]))
)
def test_truncated_complex_slq_differentiates_the_same_draw_on_a_matrix_free_operator_smoke(
    backend, inverse
):
    test_truncated_complex_slq_differentiates_the_same_draw_on_a_matrix_free_operator(
        backend, inverse
    )


@pytest.mark.parametrize(
    *representative_cases(("quantity", [stx.logdet, stx.logabsdet, stx.slogdet]))
)
def test_fixed_key_slq_differentiates_an_inverse_in_the_coefficient_smoke(quantity):
    test_fixed_key_slq_differentiates_an_inverse_in_the_coefficient(quantity)


@pytest.mark.parametrize(*representative_cases(("compose", [stx.block_diag, stx.kron])))
def test_fixed_key_slq_differentiates_inverses_inside_direct_sums_and_kronecker_products_smoke(
    compose,
):
    test_fixed_key_slq_differentiates_inverses_inside_direct_sums_and_kronecker_products(compose)


@pytest.mark.parametrize(
    *representative_cases(
        ("quantity", ["inverse trace", "inverse diagonal", "logdet", "inverse logdet"])
    )
)
def test_nested_estimator_jvp_and_vjp_pair_the_same_complex_probes_smoke(quantity):
    test_nested_estimator_jvp_and_vjp_pair_the_same_complex_probes(quantity)


@pytest.mark.parametrize(*representative_cases(("joint", [False, True])))
def test_slq_derivatives_preserve_the_whole_solve_and_its_status_smoke(joint):
    test_slq_derivatives_preserve_the_whole_solve_and_its_status(joint)
