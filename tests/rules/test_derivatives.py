import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm as scipy_expm

import structax as stx
from structax.functions.matrix_functions import expm, logm, sqrtm
from structax.queries import lstsq, svdvals


def _difference(f, step=1e-5):
    return (f(step) - f(-step)) / (2 * step)


def test_weak_jax_weight_keeps_the_plan_dtype_and_forward_reverse_pairing():
    operator = stx.diag(jnp.array([1.0, 2.0], dtype=jnp.float32))
    rhs = jnp.ones(2, dtype=jnp.float32)

    def query(weight):
        return (weight * operator) @ rhs

    weak = jnp.array(2.0)
    strong = jnp.array(2.0, dtype=jnp.float64)
    assert weak.weak_type and not strong.weak_type
    planned = stx.plan(query(strong))
    assert stx.plan(query(weak)) is planned

    def value(weight):
        return planned(query(weight))

    direction = jnp.array(0.25, dtype=jnp.float64)
    seed = jnp.array([2.0, -3.0], dtype=jnp.float64)
    for weight in (strong, weak):
        primal, tangent = jax.jvp(value, (weight,), (direction,))
        _, pullback = jax.vjp(value, weight)
        (bar,) = pullback(seed)
        assert primal.dtype == tangent.dtype == np.float64
        np.testing.assert_array_equal(primal, [2.0, 4.0])
        np.testing.assert_array_equal(tangent, [0.25, 0.5])
        np.testing.assert_allclose(jnp.vdot(seed, tangent), bar * direction)
        assert jax.grad(lambda w: stx.compute(query(w)).sum())(weight) == 3


def test_logdet_pullback_accepts_a_python_scalar_cotangent():
    def value(d):
        return stx.compute(stx.logdet(stx.diag(d, stx.positive_definite)))

    _, back = jax.vjp(value, jnp.array([2.0, 3.0]))
    (gradient,) = back(0.75)
    np.testing.assert_allclose(gradient, [0.375, 0.25])


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("operation", [stx.apply, stx.solve])
def test_operator_valued_rhs_differentiates_both_operands(inverse, operation):
    a = jnp.array([[2.0, 0.7], [0.5, 3.0]])
    b = jnp.array([[3.0, 0.3], [-0.1, 2.0]])
    directions = jnp.ones_like(a), jnp.arange(4.0).reshape(b.shape)

    def query(a, b):
        rhs = stx.dense(b)
        return operation(stx.dense(a), stx.inv(rhs) if inverse else rhs)

    plan = stx.plan(query(a, b))
    if operation is stx.solve:
        assert (plan.results(query(a, b)).diagnostics.backward_error < 1e-12).all()

    def value(a, b):
        return plan(query(a, b))

    def reference(a, b):
        rhs = jnp.linalg.inv(b) if inverse else b
        return jnp.linalg.solve(a, rhs) if operation is stx.solve else a @ rhs

    actual = jax.jvp(value, (a, b), directions)
    expected = jax.jvp(reference, (a, b), directions)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    actual = jax.vjp(value, a, b)[1](a)
    expected = jax.vjp(reference, a, b)[1](a)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_joint_direct_solve_preserves_the_gmres_action_in_both_derivatives():
    matrix = jnp.array([[3.0, 0.7], [-0.3, 2.0]])
    a = stx.dense(matrix)
    method = stx.methods.GMRES(preconditioner=None, rtol=1e-12)
    rhs = jnp.array([1.0, 2.0])

    def queries(b):
        return stx.solve(a, b), stx.solve(a, b, method=method)

    plan = stx.plan(queries(rhs))
    assert plan._forms
    for program in (plan._forward.program, plan._reverse.scalar_program):
        (action,) = (step.inputs[0] for step in program.body if step.op == "gmres")
        assert sum(ins.op == "matmul" for ins in action.body) == 1

    def iterative(b):
        return plan(queries(b))[1]

    vector = jnp.array([0.3, -0.5])
    _, tangent = jax.jvp(iterative, (rhs,), (vector,))
    np.testing.assert_allclose(tangent, np.linalg.solve(matrix, vector), rtol=1e-11)
    gradient = jax.grad(lambda b: jnp.vdot(vector, iterative(b)))(rhs)
    np.testing.assert_allclose(gradient, np.linalg.solve(matrix.T, vector), rtol=1e-11)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("shape", [(3, 2), (2, 3)])
def test_rectangular_diagonal_pullback(backend, storage, shape):
    array = jnp.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    bar = np.array([1 + 2j, 3 - 4j])
    expected = np.zeros(shape, dtype=bar.dtype)
    np.fill_diagonal(expected, bar)
    if storage == "sparse":
        rows = np.array([0, 1, 1, shape[0] - 1])
        cols = np.array([0, 1, 1, shape[1] - 1])
        expected = expected[rows, cols]
        indices = array(rows), array(cols)

        def operator(values):
            return stx.sparse(values, *indices, shape)
    else:
        operator = stx.dense

    point = array((1 + 0.5j) * np.arange(expected.size).reshape(expected.shape))

    def value(x):
        return stx.compute(stx.diagonal(operator(x)), limits=stx.Limits(max_dense_entries=0))

    if backend == "jax":
        (actual,) = jax.vjp(value, point)[1](array(bar))
    else:
        torch = pytest.importorskip("torch")
        point.requires_grad_()
        (actual,) = torch.autograd.grad(value(point), point, grad_outputs=array(bar))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shape", [(5, 3), (3, 5)])
def test_least_squares_complex_matrix_and_multiple_right_hand_sides(shape):
    rng = np.random.default_rng(120)

    def samples(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    m, n = shape
    a, da = samples(shape), samples(shape)
    b, db, bar = samples((m, 2)), samples((m, 2)), samples((n, 2))
    rank = stx.properties.full_column_rank if m > n else stx.properties.full_row_rank

    def objective(t):
        result = stx.compute(lstsq(stx.dense(a + t * da, rank), b + t * db))
        return jnp.vdot(bar, result).real

    def reference(t):
        return np.vdot(bar, np.linalg.lstsq(a + t * da, b + t * db, rcond=None)[0]).real

    np.testing.assert_allclose(jax.grad(objective)(0.0), _difference(reference), rtol=2e-7)


def test_least_squares_uses_adjoint_iterations_for_a_linear_map():
    rng = np.random.default_rng(128)
    a = rng.normal(size=(9, 4))
    da = rng.normal(size=a.shape)
    b, bar = rng.normal(size=9), rng.normal(size=4)

    def objective(t):
        op = stx.linear(lambda v, m: m @ v, a.shape, a.dtype, inputs=(a + t * da,))
        query = lstsq(op, b, method=stx.methods.LSMR(rtol=1e-12, max_iterations=30))
        return jnp.dot(bar, stx.compute(query))

    def reference(t):
        return bar @ np.linalg.lstsq(a + t * da, b, rcond=None)[0]

    np.testing.assert_allclose(jax.grad(objective)(0.0), _difference(reference), rtol=1e-7)


def test_truncated_least_squares_differentiates_rotating_singular_subspaces():
    a = np.array([[3, 0, 0], [0, 1.1, 0], [0, 0, 0.7], [0, 0, 0]], dtype=complex)
    rng = np.random.default_rng(84)
    da = rng.normal(size=a.shape) + 1j * rng.normal(size=a.shape)
    b = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    bar = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))

    def objective(t):
        x = stx.compute(lstsq(stx.dense(a + t * da), b, rtol=0.3))
        return jnp.vdot(bar, x).real

    def reference(t):
        return np.vdot(bar, np.linalg.pinv(a + t * da, rcond=0.3) @ b).real

    np.testing.assert_allclose(jax.grad(objective)(0.0), _difference(reference), rtol=2e-7)


@pytest.mark.parametrize("rtol,constant", [(0.5, False), (1.0, True)])
def test_least_squares_at_the_cutoff(rtol, constant):
    def objective(t):
        a = stx.diag(jnp.array([2.0, 1.0 + t]))
        return jnp.sum(stx.compute(lstsq(a, jnp.ones(2), rtol=rtol)))

    gradient = jax.grad(objective)(0.0)
    if constant:
        assert gradient == 0
    else:
        assert jnp.isnan(gradient)


def test_eigenvalue_pullback_uses_the_complex_pairing():
    values = np.array([1 + 2j, 3 - 1j, -0.5 + 1j])
    direction = np.array([3j, 1.5 - 2j, 2 + 1j])
    bar = np.array([2 + 1.5j, -1j, 3 - 1j])

    def objective(t):
        result = stx.compute(stx.eigvals(stx.diag(values + t * direction)))
        return jnp.vdot(bar, result).real

    def reference(t):
        spectrum = np.linalg.eigvals(np.diag(values + t * direction))
        order = np.lexsort((-spectrum.imag, -spectrum.real, -np.abs(spectrum)))
        return np.vdot(bar, spectrum[order]).real

    np.testing.assert_allclose(jax.grad(objective)(0.0), _difference(reference), rtol=1e-8)


def test_singular_value_pullback_tracks_phase_and_descending_order():
    values = np.array([-2j, 0.3 + 0.4j, -3])
    direction = np.array([-1 + 2j, -3j, 2 + 1j])
    weights = np.array([1.2, -2.5, 0.3])

    def objective(t):
        result = stx.compute(svdvals(stx.diag(values + t * direction)))
        return jnp.dot(weights, result)

    def reference(t):
        return np.dot(weights, np.linalg.svd(np.diag(values + t * direction), compute_uv=False))

    np.testing.assert_allclose(jax.grad(objective)(0.0), _difference(reference), rtol=1e-8)


@pytest.mark.parametrize(
    "values,k",
    [([2.0, 1.0, 4.0], 1), ([2.0, 2.0, 4.0, 0.0, 0.0], 1), ([2.0, 2.0, 4.0, 0.0, 0.0], 2)],
)
def test_direct_top_singular_value_pullback_ignores_unseeded_values(values, k):
    def largest(d):
        return stx.compute(svdvals(stx.diag(d), k=k))[0]

    expected = np.zeros(len(values))
    expected[2] = 1
    np.testing.assert_array_equal(jax.grad(largest)(jnp.asarray(values)), expected)


def test_direct_top_singular_value_at_a_tie_with_the_first_omitted_value():
    def largest(d):
        return stx.compute(svdvals(stx.diag(d), k=1))[0]

    assert jnp.all(jnp.isnan(jax.grad(largest)(jnp.array([4.0, 1.0, 4.0]))))


def test_singular_value_pullback_of_a_kronecker_product():
    a = np.array([[3.0, 1.5], [-0.5, 0.7]])
    da = np.array([[0.2, -0.4], [0.8, 1.2]])
    b = np.array([[2.7, -0.1], [0.2, 1.4]])
    weights = np.array([0.5, -0.3, 2.0, 1.1])

    def objective(t):
        values = stx.compute(svdvals(stx.kron(stx.dense(a + t * da), stx.dense(b))))
        return jnp.dot(weights, values)

    def reference(t):
        return weights @ np.linalg.svd(np.kron(a + t * da, b), compute_uv=False)

    np.testing.assert_allclose(jax.grad(objective)(0.0), _difference(reference), rtol=1e-8)


def test_structural_zero_singular_values_have_zero_cotangent():
    a = jnp.array([[1.0], [2.0]])
    b = stx.dense(jnp.array([[3.0, 0.5]]))

    def objective(t):
        product = stx.kron(stx.dense(a * t), b)
        return stx.compute(svdvals(product))[-1]

    assert objective(1.0) == 0
    assert jax.grad(objective)(1.0) == 0


def test_matrix_function_pullback_at_a_repeated_eigenvalue():
    v = jnp.array([0.3, -1.0, 2.0])
    bar = jnp.array([-0.6, 0.7, 1.0])
    a = jnp.eye(3) * 4
    da = jnp.array([[1.0, 2.0, 0.4], [2.0, -0.5, 1.0], [0.4, 1.0, -2.0]])

    def objective(t):
        y = stx.compute(stx.apply(sqrtm(stx.dense(a + t * da, stx.positive_definite)), v))
        return jnp.vdot(bar, y).real

    np.testing.assert_allclose(jax.grad(objective)(0.0), bar @ da @ v / 4)


def test_matrix_function_complex_divided_differences_for_a_rotating_eigenbasis():
    values = np.array([0.25 + 1j, -0.6 - 0.3j])
    b = np.array([0.3 - 0.4j, -0.5 + 0.7j])
    bar = np.array([1.2j, -3 + 1j])

    def rotation(t, xp):
        c, s = xp.cos(t), xp.sin(t)
        return xp.stack((xp.stack((c, 1j * s)), xp.stack((1j * s, c))))

    def objective(t):
        q = stx.orthonormal(rotation(t, jnp))
        a = stx.assume(q @ stx.diag(values) @ q.H, stx.properties.normal)
        return jnp.vdot(bar, stx.compute(stx.apply(expm(a), b))).real

    def reference(t):
        q = rotation(t, np)
        return np.vdot(bar, scipy_expm(q @ np.diag(values) @ q.conj().T) @ b).real

    np.testing.assert_allclose(jax.grad(objective)(0.0), _difference(reference), rtol=1e-8)


def test_matrix_function_derivative_inherits_its_violated_domain():
    def objective(t):
        values = jnp.array([-1 + 0j, 2 + 0j]) + t * jnp.array([1 + 0j, -0.2 + 0j])
        a = logm(stx.diag(values, stx.hermitian))
        return jnp.real(jnp.sum(stx.compute(stx.apply(a, jnp.ones(2)))))

    assert jnp.isnan(objective(0.0))
    assert jnp.isnan(jax.grad(objective)(0.0))


@pytest.mark.parametrize("bad_first", [False, True])
def test_an_invalid_root_does_not_contaminate_an_independent_gradient(bad_first):
    def values(t, scale):
        spectrum = jnp.array([-1 + 0j, 2 + 0j]) + t
        bad = stx.apply(logm(stx.diag(spectrum, stx.hermitian)), jnp.ones(2))
        good = stx.apply(stx.diag(scale * jnp.array([2.0, -1.0])), jnp.ones(2))
        answers = stx.compute((bad, good) if bad_first else (good, bad))
        result, other = answers if bad_first else answers[::-1]
        return result.real.sum(), other.sum()

    _, pull = jax.vjp(values, 0.0, 1.0)
    inactive, independent = pull((0.0, 1.0))
    np.testing.assert_allclose((inactive, independent), (0.0, 1.0))
    active, independent = pull((1.0, 1.0))
    assert jnp.isnan(active)
    np.testing.assert_allclose(independent, 1.0)


@pytest.mark.parametrize("query", [stx.eigvals, svdvals])
def test_derivative_of_individual_clustered_values_is_unresolved(query):
    def objective(t):
        values = jnp.array([2.0 + t, 2.0 - t, 4.0])
        result = stx.compute(query(stx.diag(values, stx.hermitian)))
        return jnp.dot(result, jnp.array([1.0, -2.0, 0.5]))

    assert jnp.isnan(jax.grad(objective)(0.0))


@pytest.mark.parametrize(
    "query,method",
    [
        (stx.eigvals, stx.methods.Lanczos),
        (stx.eigvals, stx.methods.LOBPCG),
        (svdvals, stx.methods.Lanczos),
    ],
)
def test_partial_spectrum_pullback_uses_the_saved_ritz_vectors(query, method):
    n = 12
    values = jnp.arange(1.0, n + 1)
    slopes = jnp.linspace(2.0, -1.0, n)
    weights = jnp.array([0.3, -0.7])
    key = jax.random.key(2)

    def problem(t):
        a = stx.linear(
            lambda x, d: d * x, (n, n), jnp.float64, stx.hermitian, inputs=(values + t * slopes,)
        )
        width = "num_steps" if method is stx.methods.Lanczos else "max_iterations"
        return query(a, k=2, method=method(rtol=1e-9, **{width: 5 * n}), key=key)

    def objective(t):
        return jnp.dot(weights, stx.compute(problem(t)))

    step = _difference(lambda t: objective(float(t)))
    np.testing.assert_allclose(jax.grad(objective)(0.0), step, rtol=1e-6)
    program = stx.plan(problem(0.0))._reverse.scalar_program
    assert all(ins.op not in ("lanczos", "lobpcg") for ins in program.body)


def test_joint_sample_and_logdet_only_differentiate_the_sample_factor():
    from structax import kernels
    from structax.ir.trace import project
    from structax.queries import LogDet
    from structax.rules import pullback
    from structax.rules.core import Pullback

    key = jax.random.key(17)
    matrix = jnp.array([[3.0, 0.25], [0.25, 2.0]])
    direction = jnp.array([[0.5, -0.125], [-0.125, 0.25]])
    weights = jnp.array([-0.3, 0.7])

    def queries(t):
        a = stx.dense(matrix + t * direction, stx.positive_definite)
        return stx.sample(a, key), stx.logdet(a)

    def objective(t):
        sample, logdet = stx.compute(queries(t))
        return weights @ sample + logdet

    def reference(t):
        a = matrix + t * direction
        z = jax.random.normal(key, (2,), dtype=a.dtype)
        return weights @ (jnp.linalg.cholesky(a) @ z) + jnp.linalg.slogdet(a)[1]

    np.testing.assert_allclose(jax.jit(jax.grad(objective))(0.0), jax.grad(reference)(0.0))
    plan = stx.plan(queries(0.0))
    scalar = plan._reverse.scalar_program
    sample, logdet = [project(scalar, (result,)) for result in scalar.results]
    assert any(ins.op == "cholesky" for ins in sample.body)
    assert all(kernels.declaration(ins.op).kind != "factorization" for ins in logdet.body)

    @pullback(LogDet)
    def varies_a_factor(query, value, bar):
        return Pullback({}, lambda a: bar * kernels.sum(kernels.cholesky(a.matrix)))

    rules = stx.api.default_rules.without("logdet_pullback").extend(varies_a_factor)
    with pytest.raises(stx.Unsupported, match="cholesky in varies_a_factor"):
        _ = stx.plan(queries(0.0), rules=rules)._reverse.scalar_program

    @stx.rules.tangent(LogDet)
    def varies_a_factor_in_forward(query, value, d):
        return d(lambda q: kernels.sum(kernels.cholesky(q.operator.matrix)))

    rules = stx.api.default_rules.without("logdet_tangent").extend(varies_a_factor_in_forward)
    with pytest.raises(stx.Unsupported, match="cholesky in varies_a_factor_in_forward"):
        _ = stx.plan(queries(0.0), rules=rules)._forward.program
    np.testing.assert_allclose(jax.jvp(objective, (0.0,), (1.0,))[1], jax.grad(reference)(0.0))


@pytest.mark.parametrize("permuted", [True, False], ids=["shared-permutation", "shared-sqrt"])
def test_joint_samples_differentiate_the_root_chosen_by_both(permuted):
    from structax import kernels
    from structax.families.diagonal import roots as factorizations
    from structax.ir import ask
    from structax.operators import Diagonal, Product
    from structax.queries import Sample
    from structax.rules import factorization, reduction
    from structax.rules import forms as factored_forms

    @factorization(factored_forms.sqrt_factor, when=stx.positive_definite)
    def permuted_root(a: Diagonal):
        permutation = stx.permutation(kernels.flip(kernels.arange(n=a.shape[0])))
        (plain,) = factored_forms.sqrt_factor.parts(factorizations.sqrt_factor_diagonal.body(a))
        factor = plain @ permutation
        return factor @ factor.H

    @reduction(Sample, forms=lambda a: (factored_forms.FormRequest(a, factored_forms.sqrt_factor),))
    def draw(a: Diagonal, forms, key, num_samples):
        (factor,) = factored_forms.sqrt_factor.parts(forms[0])
        if num_samples is not None and not isinstance(factor, Product):
            raise stx.Unsupported("this joint test requires the permuted root for a batch")
        shape = a.shape[:1] if num_samples is None else (a.shape[0], num_samples)
        z = kernels.normal(key, shape=shape, dtype=a.dtype)
        return ask(stx.apply(factor, z))

    rules = stx.api.default_rules.without("sample_from_sqrt_factor").extend(permuted_root, draw)
    # With both reductions present, sharing the unpermuted square root
    # costs less. Exercise that policy and the pinned shared form separately.
    if permuted:
        rules = rules.without("sample_diagonal_congruence")
    keys = jax.random.split(jax.random.key(9))
    d = jnp.array([1.0, 2.0, 4.0])

    def queries(d):
        a = stx.diag(d, stx.positive_definite)
        return stx.sample(a, keys[0]), stx.sample(a, keys[1], num_samples=2)

    def samples(d):
        return stx.compute(queries(d), rules=rules)

    pair = queries(d)
    plan = stx.plan(pair, rules=rules)
    selected = {rule.name for rule in plan.rules_used}
    if permuted:
        assert {"permuted_root", "draw"} <= selected
    else:
        assert "sample_diagonal_congruence" in selected
        assert "permuted_root" not in selected

    z = jax.random.normal(keys[0], (3,), dtype=d.dtype)
    batch = jax.random.normal(keys[1], (3, 2), dtype=d.dtype)
    np.testing.assert_allclose(stx.compute(pair[0], rules=rules), jnp.sqrt(d) * z)
    if permuted:
        z, batch = z[::-1], batch[::-1]
    one, many = samples(d)
    np.testing.assert_allclose(one, jnp.sqrt(d) * z)
    np.testing.assert_allclose(many, jnp.sqrt(d)[:, None] * batch)
    scale = 1 / (2 * jnp.sqrt(d))
    np.testing.assert_allclose(jax.grad(lambda t: samples(t)[0].sum())(d), z * scale)
    np.testing.assert_allclose(jax.grad(lambda t: samples(t)[1].sum())(d), batch.sum(1) * scale)
    direction = jnp.array([0.5, -0.2, 0.1])
    _, (first, rest) = jax.jvp(samples, (d,), (direction,))
    np.testing.assert_allclose(first, direction * z * scale)
    np.testing.assert_allclose(rest, (direction * scale)[:, None] * batch)


def test_sample_refuses_an_iteration_inside_its_selected_root():
    from structax import kernels
    from structax.operators import Diagonal
    from structax.rules import factorization
    from structax.rules import forms as factored_forms

    @factorization(factored_forms.sqrt_factor, when=stx.positive_definite)
    def iterative_root(a: Diagonal):
        entries = kernels.conjugate_gradient(
            lambda v: v, a.values, precondition=None, rtol=1e-12, atol=0.0, max_iterations=1
        ).value
        factor = stx.diag(kernels.sqrt(entries))
        return factor @ factor.H

    rules = stx.api.default_rules.without(
        "sqrt_factor_diagonal", "sample_diagonal_congruence"
    ).extend(iterative_root)
    d = stx.diag(jnp.array([1.0, 2.0, 3.0]), stx.positive_definite)
    plan = stx.plan(stx.sample(d, jax.random.key(3)), rules=rules)
    assert "iterative_root" in plan.explain()
    with pytest.raises(stx.Unsupported, match="conjugate_gradient in sample_pullback"):
        _ = plan._reverse.scalar_program
    with pytest.raises(stx.Unsupported, match="conjugate_gradient in sample_tangent"):
        _ = plan._forward.program


def test_forward_masks_only_the_failed_rhs_column():
    from structax import kernels
    from structax.calculus import tangents
    from structax.operators import Dense
    from structax.queries import Apply
    from structax.rules import Rules, guard, reduction, require

    @reduction(Apply)
    def checked_apply(a: Dense, vector):
        return guard(a.matvec(vector), require(kernels.all(vector >= 0, axis=0), per_column=True))

    rules = Rules((checked_apply, tangents.apply_tangent))
    a = stx.dense(jnp.array([[2.0, 0.5], [0.1, 3.0]]))

    def apply(rhs):
        return stx.compute(stx.apply(a, rhs), rules=rules)

    rhs = jnp.array([[1.0, -1.0, 3.0], [1.0, 3.0, 2.0]])
    delta = jnp.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0]])
    value, tangent = jax.jvp(apply, (rhs,), (delta,))
    assert np.isnan(value[:, 1]).all() and np.isnan(tangent[:, 1]).all()
    np.testing.assert_allclose(tangent[:, ::2], a.matrix @ delta[:, ::2])


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_nested_function_without_eigenbasis_has_derivative_program(mode):
    a = stx.dense(jnp.array([[2.0, 0.2], [0.2, 3.0]]))
    b = stx.dense(jnp.array([[1.0, 0.5], [-0.2, 1.5]]))
    plan = stx.plan(stx.apply(a @ stx.expm(b), jnp.ones(2)))
    program = plan._forward.program if mode == "forward" else plan._reverse.scalar_program
    assert program.results
