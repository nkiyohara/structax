import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import solve_sylvester

import structax as stx
from structax import kernels
from structax.ir import Region, run
from structax.ir.trace import variation
from structax.kernels import streams
from structax.queries import logabsdet


def _complex(rng, shape):
    return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))


def _compare(structured, dense, primals, directions):
    expected = jax.jvp(dense, primals, directions)
    actual = jax.jvp(structured, primals, directions)
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(got, want, rtol=2e-9, atol=2e-10)


@pytest.mark.parametrize("inverse", [False, True])
def test_apply_and_quad_tangents_of_a_complex_product_with_multiple_rhs(inverse):
    rng = np.random.default_rng(21)
    a, b = (_complex(rng, (3, 3)) + 4 * jnp.eye(3) for _ in range(2))
    rhs = _complex(rng, (3, 2))
    primals = (a, b, rhs)
    directions = tuple(_complex(rng, x.shape) for x in primals)

    def structured(a, b, rhs):
        op = stx.dense(a) @ stx.dense(b)
        if inverse:
            op = stx.inv(op)
        y, q = stx.compute((stx.apply(op, rhs), stx.quadratic_form(op, rhs)))
        return y, q

    def dense(a, b, rhs):
        matrix = a @ b
        y = jnp.linalg.solve(matrix, rhs) if inverse else matrix @ rhs
        return y, jnp.sum(rhs.conj() * y, axis=0)

    _compare(structured, dense, primals, directions)


def test_gauss_newton_cg_quadratic_has_transposed_tangents_for_point_parameters_and_rhs():
    rng = np.random.default_rng(75)
    point = jnp.asarray(rng.normal(size=3) / 5)
    features = jnp.asarray(rng.normal(size=(5, 3)))
    rhs = jnp.asarray(rng.normal(size=(3, 2)))
    primals = (point, features, rhs)
    directions = tuple(jnp.asarray(rng.normal(size=x.shape)) for x in primals)
    method = stx.methods.CG(rtol=1e-12, preconditioner=None)

    def residual(x, weights):
        return jnp.tanh(weights @ x)

    def query(x, weights, vectors):
        j = stx.jacobian(residual, x, weights)
        h = stx.assume(j.H @ j + 0.7 * stx.identity(3), stx.positive_definite)
        return stx.quadratic_form(stx.inv(h), vectors, method=method)

    plan = stx.plan(query(*primals), limits=stx.Limits(max_dense_entries=0))

    def structured(*args):
        return plan(query(*args))

    def dense(x, weights, vectors):
        j = jax.jacfwd(residual)(x, weights)
        h = j.T @ j + 0.7 * jnp.eye(3)
        return jnp.sum(vectors * jnp.linalg.solve(h, vectors), axis=0)

    _, tangent = jax.jvp(structured, primals, directions)
    expected, dense_tangent = jax.jvp(dense, primals, directions)
    value, transpose = jax.vjp(structured, *primals)
    seed = jnp.array([1.25, -0.75])
    bars = transpose(seed)
    np.testing.assert_allclose(value, expected, rtol=1e-10)
    np.testing.assert_allclose(tangent, dense_tangent, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        jnp.vdot(seed, tangent),
        sum(jnp.vdot(bar, delta) for bar, delta in zip(bars, directions, strict=True)),
        rtol=1e-10,
    )
    reverse = plan._reverse.scalar_program
    assert "conjugate_gradient" in set(_operations(reverse.body))
    assert not variation(reverse.body, reverse.inputs[-len(plan._program.inputs) :])[1]


def test_logdet_tangent_of_a_complex_inverse():
    rng = np.random.default_rng(22)
    a, da = _complex(rng, (4, 4)), _complex(rng, (4, 4))
    a = a @ a.conj().T + jnp.eye(4)
    da = da + da.conj().T

    def structured(m):
        return stx.compute(stx.logdet(stx.inv(stx.dense(m, stx.positive_definite))))

    _compare(structured, lambda m: -jnp.linalg.slogdet(m)[1], (a,), (da,))


@pytest.mark.parametrize(
    ("quantity", "complex_"),
    [("trace", False), ("diagonal", False), ("solve", False), ("logdet", False), ("trace", True)],
)
def test_circulant_derivatives_use_the_primal_precision(quantity, complex_):
    column = jnp.array([3.0, 0.25])
    direction = jnp.array([1.0, -2.0])
    if complex_:
        column = column + jnp.array([0.5j, -0.75j])
        direction = direction + jnp.array([2j, 0.5j])
    rhs = jnp.array([1.0, -2.0])
    ask, reference = {
        "trace": (lambda c: stx.trace(stx.inv(c)), lambda m: jnp.trace(jnp.linalg.inv(m))),
        "diagonal": (lambda c: stx.diagonal(stx.inv(c)), lambda m: jnp.diag(jnp.linalg.inv(m))),
        "solve": (lambda c: stx.solve(c, rhs), lambda m: jnp.linalg.solve(m, rhs)),
        "logdet": (stx.logdet, lambda m: jnp.linalg.slogdet(m)[1]),
    }[quantity]
    properties = (stx.positive_definite,) if quantity == "logdet" else ()

    def structured(c):
        return stx.compute(
            ask(stx.circulant(c, *properties)), limits=stx.Limits(max_dense_entries=0)
        )

    def dense(c):
        return reference(jnp.stack((c, c[::-1])))

    value, change = jax.jvp(structured, (column,), (direction,))
    expected, expected_change = jax.jvp(dense, (column,), (direction,))
    assert change.dtype == value.dtype == expected.dtype
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    np.testing.assert_allclose(change, expected_change, rtol=1e-12)
    bar = (1 + jnp.arange(value.size)).reshape(value.shape) * (1 + 2j if complex_ else 1.0)
    (cotangent,) = jax.vjp(structured, column)[1](bar)
    (expected_cotangent,) = jax.vjp(dense, column)[1](bar)
    assert cotangent.dtype == column.dtype
    np.testing.assert_allclose(cotangent, expected_cotangent, rtol=1e-12)


@pytest.mark.parametrize("mapped_direct_sum", [False, True])
def test_hermitian_eigenvalue_derivatives_follow_the_sorted_values(mapped_direct_sum):
    entries = jnp.array([3.0, 1.0])
    direction, bar = jnp.array([7.0, 5.0]), jnp.array([11.0, 13.0])

    def spectrum(x):
        if mapped_direct_sum:
            a = stx.block_diag(stx.diag(x[:1], stx.hermitian), stx.diag(x[1:], stx.hermitian))
        else:
            a = stx.diag(x, stx.hermitian)
        return stx.compute(stx.eigvals(a))

    value, change = jax.jvp(spectrum, (entries,), (direction,))
    (adjoint,) = jax.vjp(spectrum, entries)[1](bar)
    np.testing.assert_allclose(value, [1, 3])
    np.testing.assert_allclose(change, [5, 7])
    np.testing.assert_allclose(adjoint, [13, 11])
    np.testing.assert_allclose(jnp.vdot(change, bar), jnp.vdot(direction, adjoint))


@pytest.mark.parametrize("which", ["smallest", "largest"])
@pytest.mark.parametrize("hermitian", [False, True])
def test_exact_partial_eigenvalue_derivatives_follow_primal_order(hermitian, which):
    entries = jnp.array([3.0, -7.0, 1.0, 8.0])
    direction = jnp.array([0.2, -0.3, 0.5, -0.7])
    scales = jnp.array([2.0, 5.0])
    if hermitian:
        order = np.argsort(np.kron(entries, scales))
        order = order[::-1] if which == "largest" else order
    else:
        entries = entries + 1j * jnp.array([2.0, 0.5, -1.0, 4.0])
        direction = direction + 0.3j
        spectrum = np.kron(entries, scales)
        magnitude = np.abs(spectrum)
        order = np.argsort(-magnitude if which == "largest" else magnitude)
    selected = order[:2]
    bar = jnp.array([0.3, -0.7], dtype=entries.dtype)
    if not hermitian:
        bar = bar + 1j * jnp.array([0.25, 0.1])

    def query(x):
        properties = (stx.hermitian,) if hermitian else ()
        a = stx.kron(stx.diag(x, *properties), stx.diag(scales, *properties))
        return stx.compute(stx.eigvals(a, k=2, which=which))

    def reference(x):
        return jnp.kron(x, scales)[selected]

    _compare(query, reference, (entries,), (direction,))
    (actual,) = jax.vjp(query, entries)[1](bar)
    (expected,) = jax.vjp(reference, entries)[1](bar)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "entries,k,which,resolved",
    [
        ([5.0, 2.0, -2.0], None, "largest", False),
        ([5.0, 2.0, -2.0], 2, "largest", False),
        ([5.0, 2.0, -2.0], 1, "largest", True),
        ([5.0, 2.0, -2.0], 1, "smallest", False),
        ([5.0, 2.0, 2.0], 1, "largest", False),
    ],
)
def test_eigenvalue_derivatives_check_full_separation_and_selected_magnitude_order(
    entries, k, which, resolved
):
    entries = jnp.array(entries, dtype=complex)

    def spectrum(x):
        return stx.compute(
            stx.eigvals(stx.diag(x), k=k, which=which), limits=stx.Limits(max_dense_entries=9)
        )

    primal, change = jax.jvp(spectrum, (entries,), (jnp.ones_like(entries),))
    (gradient,) = jax.vjp(spectrum, entries)[1](jnp.ones_like(primal))
    assert np.isfinite(primal).all()
    if resolved:
        np.testing.assert_array_equal(change, [1.0])
        np.testing.assert_array_equal(gradient, [1.0, 0.0, 0.0])
    else:
        assert np.isnan(change).all()
        assert np.isnan(gradient).all()


@pytest.mark.parametrize("adjoint_first", [False, True])
def test_gram_spectrum_explains_the_missing_eigenvectors_in_both_modes(adjoint_first):
    entries = jnp.array([[1.0], [2.0]])
    x = stx.dense(entries.T if adjoint_first else entries)
    gram = x.H @ x if adjoint_first else x @ x.H
    plan = stx.plan(stx.eigvals(gram), limits=stx.Limits(max_dense_entries=2))
    for program in (lambda: plan._forward.program, lambda: plan._reverse.scalar_program):
        with pytest.raises(stx.Unsupported, match="Gram spectrum needs its eigenvectors"):
            program()


@pytest.mark.parametrize("inverse", [False, True])
def test_logdet_closure_derivatives_against_jacobi(inverse):
    entries = jnp.array([2.0, 3.0])
    direction = jnp.array([0.3, -1.2])

    def logdet(x):
        if inverse:
            a = stx.inv(stx.diag(x, stx.positive_definite))
        else:
            a = stx.kron(
                stx.diag(x, stx.positive_definite),
                stx.diag(jnp.array([5.0, 7.0]), stx.positive_definite),
            )
        return stx.compute(stx.logdet(a))

    _, change = jax.jvp(logdet, (entries,), (direction,))
    (adjoint,) = jax.vjp(logdet, entries)[1](jnp.array(1.0))
    expected = (-1 if inverse else 2) / entries
    np.testing.assert_allclose(adjoint, expected)
    np.testing.assert_allclose(change, jnp.vdot(direction, expected))


def test_logdet_derivative_of_a_kronecker_product_promised_positive_as_a_whole():
    def value(x):
        product = stx.kron(
            stx.diag(-x, stx.invertible), stx.diag(jnp.array([-5.0, -7.0]), stx.invertible)
        )
        return stx.compute(stx.logdet(stx.assume(product, stx.positive_definite)))

    entries = jnp.array([2.0, 3.0])
    direction = jnp.array([0.3, -1.2])
    tangent = jax.jvp(value, (entries,), (direction,))[1]
    np.testing.assert_allclose(tangent, jnp.vdot(2 / entries, direction))
    np.testing.assert_allclose(jax.grad(value)(entries), 2 / entries)


@pytest.mark.parametrize("estimate", [False, True])
def test_trace_and_diagonal_jvps_of_the_same_complex_inverse(estimate):
    rng = np.random.default_rng(33)
    a, da = _complex(rng, (3, 3)) + 4 * jnp.eye(3), _complex(rng, (3, 3))
    key = jax.random.key(73)
    method = stx.methods.Hutchinson(5) if estimate else None
    z = kernels.rademacher(
        kernels.fold_in(key, tag=streams.HUTCHINSON), shape=(3, 5), dtype=a.dtype
    )

    def structured(m):
        inverse = stx.inv(stx.dense(m))
        queries = tuple(q(inverse, method=method, key=key) for q in (stx.trace, stx.diagonal))
        return stx.compute(queries)

    def dense(m):
        diagonal = (
            (z.conj() * jnp.linalg.solve(m, z)).mean(axis=1)
            if estimate
            else jnp.diag(jnp.linalg.inv(m))
        )
        return diagonal.sum(), diagonal

    _compare(structured, dense, (a,), (da,))


@pytest.mark.parametrize("complex_matrix", [False, True])
def test_log_magnitude_and_phase_jvps(complex_matrix):
    rng = np.random.default_rng(34)
    a, da = _complex(rng, (4, 4)) + 3 * jnp.eye(4), _complex(rng, (4, 4))
    if not complex_matrix:
        a, da = a.real, da.real

    def structured(m):
        op = stx.dense(m)
        magnitude, determinant = stx.compute((logabsdet(op), stx.slogdet(op)))
        return magnitude, determinant

    def dense(m):
        phase, magnitude = jnp.linalg.slogdet(m)
        return magnitude, (phase, magnitude)

    _compare(structured, dense, (a,), (da,))


def test_sample_jvp_of_a_dense_root_reuses_the_key_for_multiple_draws():
    rng = np.random.default_rng(35)
    a, da = _complex(rng, (3, 3)), _complex(rng, (3, 3))
    a = a @ a.conj().T + jnp.eye(3)
    da = da + da.conj().T
    key = jax.random.key(4)
    z = kernels.normal(key, shape=(3, 4), dtype=a.dtype)

    def samples(m):
        query = stx.sample(stx.dense(m, stx.positive_definite), key, num_samples=4)
        return stx.compute(query)

    _compare(samples, lambda m: jnp.linalg.cholesky(m) @ z, (a,), (da,))


@pytest.mark.parametrize("rtol", [None, 0.3])
@pytest.mark.parametrize("shape", [(5, 3), (3, 5)])
def test_lstsq_tangent_includes_rotations_and_rectangular_null_spaces(shape, rtol):
    rng = np.random.default_rng(44)
    m, n = shape
    rank = min(shape)
    left = jnp.linalg.qr(_complex(rng, (m, rank)))[0]
    right = jnp.linalg.qr(_complex(rng, (n, rank)))[0]
    matrix = (left * jnp.array([3.5, 1.8, 0.4])) @ right.conj().T
    rhs = _complex(rng, (m, 2))
    directions = (_complex(rng, matrix.shape), _complex(rng, rhs.shape))

    def structured(a, b):
        return stx.compute(stx.lstsq(stx.dense(a), b, rtol=rtol))

    def dense(a, b):
        u, s, vh = jnp.linalg.svd(a, full_matrices=False)
        reciprocal = 1 / s if rtol is None else jnp.where(s > rtol * s.max(), 1 / s, 0)
        return vh.conj().T @ (reciprocal[:, None] * (u.conj().T @ b))

    _compare(structured, dense, (matrix, rhs), directions)


def test_truncated_lstsq_tangent_at_the_cutoff():
    def solve(values, rtol):
        return stx.compute(stx.lstsq(stx.diag(values), jnp.ones(2), rtol=rtol))

    values, delta = (jnp.array([2.0, 1.0]),), (jnp.ones(2),)
    _, unresolved = jax.jvp(lambda s: solve(s, 0.5), values, delta)
    _, constant = jax.jvp(lambda s: solve(s, 1.0), values, delta)
    assert jnp.isnan(unresolved).all()
    np.testing.assert_array_equal(constant, jnp.zeros(2))


@pytest.mark.parametrize("rank,matrix_free", [(None, False), (1, False), (None, True)])
def test_lstsq_derivatives_require_full_rank_or_an_explicit_rank_promise(rank, matrix_free):
    entries = jnp.array([2.0, 0.0])
    rhs = jnp.array([3.0, 4.0])

    def fit(x, b):
        if matrix_free:
            a = stx.linear(lambda v, d: d * v, (2, 2), x.dtype, inputs=(x,))
            method = stx.methods.LSMR(rtol=1e-12, max_iterations=10)
            return stx.compute(
                stx.lstsq(a, b, method=method), limits=stx.Limits(max_dense_entries=0)
            )
        return stx.compute(stx.lstsq(stx.diag(x), b, rank=rank))

    primal, change = jax.jvp(fit, (entries, rhs), (jnp.array([0.5, 0.0]), jnp.ones(2)))
    entries_bar, rhs_bar = jax.vjp(fit, entries, rhs)[1](jnp.ones(2))
    np.testing.assert_array_equal(primal, [1.5, 0.0])
    if rank is None:
        assert np.isnan(change).all()
        assert np.isnan(entries_bar).all()
        assert np.isnan(rhs_bar).all()
    else:
        np.testing.assert_array_equal(change, [0.125, 0.0])
        np.testing.assert_array_equal(entries_bar, [-0.75, 0.0])
        np.testing.assert_array_equal(rhs_bar, [0.5, 0.0])


@pytest.mark.parametrize("k", [None, 2])
def test_complex_singular_value_tangents_follow_decreasing_value_order(k):
    rng = np.random.default_rng(45)
    a, da = _complex(rng, (6, 4)), _complex(rng, (6, 4))
    _compare(
        lambda m: stx.compute(stx.svdvals(stx.dense(m), k=k)),
        lambda m: jnp.linalg.svd(m, compute_uv=False)[:k],
        (a,),
        (da,),
    )


def test_complex_eigenvalue_tangent_with_a_rotating_unitary_basis():
    rng = np.random.default_rng(47)
    basis, _ = jnp.linalg.qr(_complex(rng, (3, 3)))
    rotation = _complex(rng, basis.shape)
    dbasis = basis @ (rotation - rotation.conj().T)
    values = jnp.array([2 + 0.5j, -1 - 0.3j, 1.3 - 0.8j])
    reference = jnp.linalg.eigvals(basis @ jnp.diag(values) @ basis.conj().T)
    reference = np.asarray(reference)
    order = np.lexsort((-reference.imag, -reference.real, -np.abs(reference)))

    def structured(x, v):
        operator = stx.orthonormal(x)
        return stx.compute(stx.eigvals(operator @ stx.diag(v) @ operator.H))

    def dense(x, v):
        return jnp.linalg.eigvals(x @ jnp.diag(v) @ x.conj().T)[order]

    _compare(structured, dense, (basis, values), (dbasis, _complex(rng, (3,))))


@pytest.mark.parametrize("query", [stx.eigvals, stx.svdvals])
def test_repeated_spectral_values_give_an_unresolved_tangent(query):
    values, delta = jnp.array([3.0, 3.0, 1.0]), jnp.array([0.1, -0.4, 1.7])

    def ask(values):
        return query(stx.diag(values, stx.hermitian))

    primal, tangent = jax.jvp(lambda v: stx.compute(ask(v)), (values,), (delta,))
    assert np.isfinite(primal).all()
    assert np.isnan(tangent).all()
    plan = stx.plan(ask(values))
    answer, *held = run(plan._program, (values,), plan.backend)
    inputs = (values, *(r.value for r in held), answer.value, delta)
    (record,) = run(plan._forward.program, inputs, plan.backend)
    assert record.status == stx.Status.UNRESOLVED


def _operations(body):
    for instruction in body:
        yield instruction.op
        for operand in instruction.inputs:
            if isinstance(operand, Region):
                yield from _operations(operand.body)


@pytest.mark.parametrize(
    "query,method",
    [
        (stx.eigvals, stx.methods.Lanczos),
        (stx.eigvals, stx.methods.LOBPCG),
        (stx.svdvals, stx.methods.Lanczos),
    ],
)
def test_partial_spectral_tangent_uses_the_held_vectors(query, method):
    rng = np.random.default_rng(49)
    a = jnp.diag(jnp.linspace(2.0, 10.0, 9))
    da = jnp.asarray(rng.normal(size=a.shape))
    da = da + da.T

    def action(v, matrix):
        return matrix @ v

    def ask(m):
        a = stx.linear(action, m.shape, m.dtype, stx.hermitian, inputs=(m,))
        return query(a, k=2, method=method(rtol=1e-12), key=jax.random.key(15))

    def dense(m):
        if query is stx.eigvals:
            return jnp.linalg.eigvalsh(m)[::-1][:2]
        return jnp.linalg.svd(m, compute_uv=False)[:2]

    _compare(lambda m: stx.compute(ask(m)), dense, (a,), (da,))
    operations = _operations(stx.plan(ask(a))._forward.program.body)
    assert all(kernels.declaration(op).kind != "iteration" for op in operations)


def test_square_root_tangent_for_a_nonsymmetric_direction_and_multiple_rhs():
    rng = np.random.default_rng(52)
    basis, _ = jnp.linalg.qr(_complex(rng, (4, 4)))
    spectrum = jnp.array([1.0, 1.0, 2.5, 5.0])
    a = (basis * spectrum) @ basis.conj().T
    root = (basis * jnp.sqrt(spectrum)) @ basis.conj().T
    b, db = _complex(rng, (4, 2)), _complex(rng, (4, 2))
    da = _complex(rng, a.shape)

    def apply(m, rhs):
        return stx.compute(stx.apply(stx.linalg.sqrtm(stx.dense(m, stx.positive_definite)), rhs))

    _, tangent = jax.jvp(apply, (a, b), (da, db))
    expected = solve_sylvester(root, root, da) @ b + root @ db
    np.testing.assert_allclose(tangent, expected, rtol=2e-10, atol=2e-11)


def test_exponential_tangent_against_dense_expm():
    rng = np.random.default_rng(54)
    a, da = _complex(rng, (3, 3)), _complex(rng, (3, 3))
    a = (a + a.conj().T) / 4
    rhs, drhs = _complex(rng, (3,)), _complex(rng, (3,))

    def apply(m, b):
        return stx.compute(stx.apply(stx.expm(stx.dense(m, stx.hermitian)), b))

    _compare(apply, lambda m, b: jax.scipy.linalg.expm(m) @ b, (a, rhs), (da, drhs))


@pytest.mark.parametrize(
    "query",
    [
        pytest.param(stx.apply, id="apply"),
        pytest.param(stx.solve, id="solve"),
        pytest.param(stx.quadratic_form, id="quad"),
        pytest.param(lambda a, b: stx.quadratic_form(stx.inv(a), b), id="inverse-quad"),
        pytest.param(lambda a, b: stx.diagonal(a), id="diagonal"),
        pytest.param(lambda a, b: stx.trace(a), id="trace"),
        pytest.param(lambda a, b: stx.logdet(a), id="logdet"),
        pytest.param(lambda a, b: logabsdet(a), id="logabsdet"),
        pytest.param(lambda a, b: stx.slogdet(a), id="slogdet"),
        pytest.param(lambda a, b: stx.sample(a, jax.random.key(19), num_samples=2), id="sample"),
        pytest.param(stx.lstsq, id="lstsq"),
        pytest.param(lambda a, b: stx.lstsq(a, b, rtol=0.3), id="truncated-lstsq"),
        pytest.param(lambda a, b: stx.svdvals(a), id="svdvals"),
        pytest.param(lambda a, b: stx.eigvals(a), id="eigvals"),
        pytest.param(lambda a, b: stx.apply(stx.linalg.sqrtm(a), b), id="function"),
    ],
)
def test_complex_jvp_and_vjp_are_dual_for_every_query(query):
    rng = np.random.default_rng(57)
    basis, _ = jnp.linalg.qr(_complex(rng, (3, 3)))
    a = (basis * jnp.array([0.4, 1.6, 4.0])) @ basis.conj().T
    b = _complex(rng, (3, 2))
    directions = (_complex(rng, a.shape), _complex(rng, b.shape))

    def value(matrix, rhs):
        return stx.compute(query(stx.dense(matrix, stx.positive_definite), rhs))

    primal, tangent = jax.jvp(value, (a, b), directions)

    def seed(x):
        draw = _complex(rng, x.shape)
        return draw if jnp.iscomplexobj(x) else draw.real

    bars = jax.tree.map(seed, primal)
    _, transpose = jax.vjp(value, a, b)
    input_bars = jax.tree.map(jnp.conj, transpose(jax.tree.map(jnp.conj, bars)))

    def pairing(bars, changes):
        return sum(jax.tree.leaves(jax.tree.map(jnp.vdot, bars, changes))).real

    np.testing.assert_allclose(
        pairing(bars, tangent), pairing(input_bars, directions), rtol=2e-9, atol=2e-10
    )


@pytest.mark.parametrize("compose", [stx.block_diag, stx.kron])
def test_rectangular_factors_with_nested_inverses_act_on_multiple_tangent_columns(compose):
    left = jnp.arange(1.0, 7.0).reshape(3, 2)
    right = jnp.array([[1.0, -1.0, 2.0], [-2.0, 3.0, 1.0]])
    d = jnp.array([2.0, 3.0])
    dv = jnp.array([0.6, -0.3])
    n = 5 if compose is stx.block_diag else 6
    rhs = jnp.arange(3 * n, dtype=d.dtype).reshape(n, 3) / n
    seed = jnp.sin(rhs)

    def action(d):
        inverse = stx.inv(stx.diag(d, stx.positive_definite))
        a = compose(stx.dense(left) @ inverse, inverse @ stx.dense(right))
        return stx.compute(a @ rhs, limits=stx.Limits(max_dense_entries=0))

    def reference(d):
        x, y = left / d, right / d[:, None]
        if compose is stx.kron:
            return jnp.kron(x, y) @ rhs
        return jnp.concatenate((x @ rhs[:2], y @ rhs[2:]))

    np.testing.assert_allclose(jax.jvp(action, (d,), (dv,))[1], jax.jvp(reference, (d,), (dv,))[1])
    np.testing.assert_allclose(jax.vjp(action, d)[1](seed), jax.vjp(reference, d)[1](seed))


def test_matrix_exponential_uses_its_schur_action_in_both_directions():
    a = 2 * jnp.eye(2) + 0.1 * jnp.sin(jnp.arange(4.0).reshape(2, 2))
    direction = jnp.cos(a)
    seed = jnp.array([[0.7, -0.2], [0.6, 1.1]])

    def form(a):
        return stx.to_dense(stx.expm(stx.dense(a)))

    _compare(form, jax.scipy.linalg.expm, (a,), (direction,))
    plan = stx.plan(stx.linalg.dense_entries(stx.expm(stx.dense(a))))
    for derivative in (plan._forward.program, plan._reverse.scalar_program):
        assert "schur" not in _operations(derivative.body)
    _, back = jax.vjp(form, a)
    _, expected = jax.vjp(jax.scipy.linalg.expm, a)
    np.testing.assert_allclose(back(seed), expected(seed), rtol=2e-10)


def test_horizontal_block_applies_the_variations_of_its_inverse_and_dense_blocks():
    rng = np.random.default_rng(85)
    d = jnp.array([2.0, 3.0])
    a = _complex(rng, (2, 3))
    b = _complex(rng, (5, 2))
    primals = d, a, b
    directions = jnp.array([0.1, -0.7]), _complex(rng, a.shape), _complex(rng, b.shape)

    def action(d, a, b):
        op = stx.block(((stx.inv(stx.diag(d)), stx.dense(a)),))
        return stx.compute(op @ b, limits=stx.Limits(max_dense_entries=0))

    def dense(d, a, b):
        return b[:2] / d[:, None] + a @ b[2:]

    _compare(action, dense, primals, directions)
    bar = _complex(rng, (2, 2))
    for got, want in zip(jax.vjp(action, *primals)[1](bar), jax.vjp(dense, *primals)[1](bar)):
        np.testing.assert_allclose(got, want, rtol=2e-10)


@pytest.mark.parametrize("keep", [False, True])
def test_matrix_uses_the_residuals_of_the_action_on_its_own_basis_columns(keep):
    from structax.calculus.derivatives import dense_entries_pullback
    from structax.calculus.tangents import dense_entries_tangent
    from structax.generic.closure import dense_entries_from_dense
    from structax.generic.factorizations import materialize_dense
    from structax.ir import hold
    from structax.operators import Diagonal
    from structax.queries import Apply
    from structax.rules.core import Pullback

    @stx.rules.reduction(Apply)
    def product(a: Diagonal, vector):
        if keep:
            hold("vector", vector)
        return a.matvec(vector)

    @stx.rules.tangent(Apply, producers=(product,))
    def push(q, value, d, *, held):
        with pytest.raises(TypeError):
            held["other"] = value
        b = held["vector"] if keep else q.vector
        assert bool(held) == keep
        return d(lambda varied: varied.operator.matvec(b) + q.operator.matvec(varied.vector))

    @stx.rules.derivative(Apply, producers=(product,))
    def pull(q, value, bar, *, held):
        with pytest.raises(TypeError):
            held["other"] = value
        b = held["vector"] if keep else q.vector
        assert bool(held) == keep
        return Pullback(
            {"vector": q.operator.H.matvec(bar)}, lambda a: kernels.sum(bar * a.matvec(b))
        )

    rules = stx.rules.Rules(
        (
            dense_entries_from_dense,
            materialize_dense,
            product,
            push,
            pull,
            dense_entries_tangent,
            dense_entries_pullback,
        )
    )
    d = jnp.array([3.0, 5.0])
    rhs = jnp.array([[3.0, -2.0], [1.0, 4.0]])

    def requests(d):
        a = stx.diag(d)
        matrix, action = stx.compute(
            (stx.linalg.dense_entries(a), a @ rhs),
            rules=rules,
            limits=stx.Limits(max_dense_entries=4),
        )
        return matrix, action

    def reference(d):
        return jnp.diag(d), d[:, None] * rhs

    _compare(requests, reference, (d,), (d / 3,))
    for got, want in zip(
        jax.vjp(requests, d)[1]((rhs, -rhs)), jax.vjp(reference, d)[1]((rhs, -rhs))
    ):
        np.testing.assert_allclose(got, want)
