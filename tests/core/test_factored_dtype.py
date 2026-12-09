"""Retained factors, weak scalar weights, and public precision boundaries.

Keep every original sweep case in the nightly suite; the smoke tests below cover
the factor/status, weak-weight, conditioning and precision audits in default CI.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.distributions import Gaussian, StudentT
from structax.operators.helpers import weight_dtype
from structax.operators.positive_scalars import checked_positive


@pytest.fixture(params=("numpy", "jax", "torch"))
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")

        def array(value):
            return torch.as_tensor(np.asarray(value).copy())
    else:
        array = np.asarray if name == "numpy" else jnp.asarray
    with jax.enable_x64(), stx.use_backend(name):
        yield name, array


def host(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def assert_answer(answer, expected=None, dtype="float32", atol=2e-5):
    assert np.all(host(answer.ok)), host(answer.status)
    assert host(answer.value).dtype == np.dtype(dtype)
    if expected is not None:
        np.testing.assert_allclose(host(answer.value), expected, rtol=atol, atol=atol)


FAMILIES = (
    "dense",
    "diagonal",
    "lowrank",
    "lowrank_diagonal",
    "banded",
    "block_banded",
    "toeplitz",
    "circulant",
    "kronecker",
    "hodlr",
    "hss",
    "semiseparable",
    "static_sparse",
)


def covariance(family, array, dtype="float32"):
    def a(x):
        return array(np.asarray(x, dtype=dtype))

    d = np.full(4, 2.0)
    u = np.arange(8).reshape(4, 2) / 20
    if family in ("lowrank", "lowrank_diagonal"):
        base = (
            stx.identity(4)
            if family == "lowrank"
            else stx.diag(a(np.ones(4)), stx.positive_definite)
        )
        return stx.positive(a(1.2)) * stx.low_rank(a(u)) + stx.positive(
            0.2
        ) * base, 1.2 * u @ u.T + 0.2 * np.eye(4)
    matrix = np.diag(d) + np.diag(np.full(3, 0.1), 1) + np.diag(np.full(3, 0.1), -1)
    if family == "dense":
        op = stx.dense(a(matrix), stx.positive_definite)
    elif family == "diagonal":
        matrix = np.diag(d)
        op = stx.diag(a(d), stx.positive_definite)
    elif family == "banded":
        op = stx.banded((a(d), a([0.1] * 3), a([0.1] * 3)), (0, 1, -1), stx.positive_definite)
    elif family == "block_banded":
        op = stx.block_banded(
            (
                a(matrix[:2, :2][None].repeat(2, 0)),
                a([[[0, 0], [0.1, 0]]]),
                a([[[0, 0.1], [0, 0]]]),
            ),
            (0, 1, -1),
            stx.positive_definite,
        )
    elif family == "toeplitz":
        op = stx.toeplitz(a([2, 0.1, 0, 0]), stx.positive_definite)
    elif family == "circulant":
        matrix[0, 3] = matrix[3, 0] = 0.1
        op = stx.circulant(a([2, 0.1, 0, 0.1]), stx.positive_definite)
    elif family == "kronecker":
        small = np.array([[2, 0.1], [0.1, 2]])
        matrix = np.kron(small, small)
        op = stx.kron(
            stx.dense(a(small), stx.positive_definite), stx.dense(a(small), stx.positive_definite)
        )
    elif family in ("hodlr", "hss"):
        basis = a([[0.1], [0.1]])
        matrix[:2, 2:] = matrix[2:, :2] = 0.01
        leaves = (a(matrix[:2, :2]), a(matrix[2:, 2:]))
        if family == "hodlr":
            op = stx.hodlr(leaves, (((basis, basis),),), stx.positive_definite)
        else:
            op = stx.assume(
                stx.hss(leaves, (basis, basis), b_generators=((a([[1]]),),)), stx.positive_definite
            )
    elif family == "semiseparable":
        matrix = np.eye(4) * 1.99 + np.ones((4, 4)) * 0.01
        op = stx.semiseparable(
            a(d), a(np.full((4, 1), 0.1)), a(np.full((4, 1), 0.1)), None, stx.positive_definite
        )
    else:
        rows, cols = np.nonzero(matrix)
        op = stx.static_sparse(
            a(matrix[rows, cols]),
            tuple(map(int, rows)),
            tuple(map(int, cols)),
            (4, 4),
            stx.positive_definite,
        )
    return op, matrix


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("wide", (False, True))
@pytest.mark.slow
def test_factored_operator_families(backend, family, wide):
    _, array = backend
    op, matrix = covariance(family, array)
    limits = stx.Limits(working_dtype="float64" if wide else None)
    factored = stx.factor(op, limits=limits)
    assert factored.dtype == np.dtype("float32")
    b = array(np.arange(4, dtype=np.float32) / 4)
    for check in (False, True):
        for query, reference in (
            (stx.apply(factored, b), matrix @ host(b)),
            (stx.solve(factored, b), np.linalg.solve(matrix, host(b))),
            (stx.diagonal(stx.inv(factored)), np.diag(np.linalg.inv(matrix))),
            (stx.logdet(factored), np.linalg.slogdet(matrix)[1]),
        ):
            assert_answer(
                stx.compute(query, limits=limits, check=check, return_result=True), reference
            )
    for status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED):
        failed = replace(factored, status=array(np.int32(status)))
        for query in (stx.apply(failed, b), stx.solve(failed, b)):
            answer = stx.compute(query, limits=limits, check=False, return_result=True)
            assert np.all(host(answer.status) == int(status))
            assert np.all(np.isnan(host(answer.value)))


@pytest.mark.parametrize("wide", (False, True))
@pytest.mark.parametrize("status", (stx.Status.OK, stx.Status.VIOLATED, stx.Status.UNRESOLVED))
@pytest.mark.slow
def test_factored_embedded_status(backend, wide, status):
    _, array = backend
    op, matrix = covariance("dense", array)
    limits = stx.Limits(working_dtype="float64" if wide else None)
    factored = replace(
        stx.factor(op, limits=limits), status=array(np.int32(status)), cached_factorizations=()
    )
    root = factored.factorization.factors[0]
    unit = stx.identity(4, dtype=np.float32)
    cases = (
        (stx.inv(factored), np.linalg.inv(matrix)),
        (unit @ stx.inv(factored), np.linalg.inv(matrix)),
        (factored + unit, matrix + np.eye(4)),
        (stx.kron(factored, stx.identity(2)), np.kron(matrix, np.eye(2))),
        (
            stx.block(((factored, unit), (unit, factored))),
            np.block([[matrix, np.eye(4)], [np.eye(4), matrix]]),
        ),
        (factored @ root, matrix @ host(root.matrix)),
        (stx.inv(factored) @ root, np.linalg.solve(matrix, host(root.matrix))),
    )
    for expression, reference in cases:
        for check in (False, True):
            b = array(np.ones(expression.shape[1], dtype=np.float32))
            answer = stx.compute(
                stx.apply(expression, b), limits=limits, check=check, return_result=True
            )
            if status == stx.Status.OK:
                expected_dtype = expression.dtype
                assert_answer(answer, reference @ host(b), dtype=expected_dtype)
            else:
                assert np.all(host(answer.status) == int(status))
                assert np.all(np.isnan(host(answer.value)))


@pytest.mark.parametrize("family", ("dense", "lowrank", "qr", "banded", "toeplitz"))
@pytest.mark.parametrize("rows", (2, 5))
@pytest.mark.parametrize("wide", (False, True))
@pytest.mark.slow
def test_condition_retained_root(backend, family, rows, wide):
    _, array = backend
    op, matrix = covariance("lowrank" if family == "qr" else family, array)
    limits = stx.Limits(form=64, working_dtype="float64" if wide else None)
    rng = np.random.default_rng(12)
    design = rng.normal(size=(rows, 4)).astype(np.float32) / 3
    y = rng.normal(size=(rows, 2)).astype(np.float32)
    weights = np.linspace(0.8, 1.2, rows).astype(np.float32)
    H = design @ np.linalg.inv(matrix)
    posterior = np.linalg.inv(np.linalg.inv(matrix) + H.T @ np.diag(weights) @ H)
    expected = posterior @ H.T @ (weights[:, None] * y)
    for check in (False, True):
        raw = Gaussian.from_covariance(op, limits=limits, check=check)
        serve = (lambda a: stx.root(a, method=stx.QRCholesky()),) if family == "qr" else None
        prior = raw.factor(serve=serve)
        assert prior.operator.dtype == np.dtype("float32")
        if wide and family != "lowrank":
            assert prior.operator.factorization.dtype == np.dtype("float64")
        assert_answer(prior.mean(return_result=True), np.zeros(4))
        assert_answer(prior.sample(0, return_result=True))
        observation = stx.dense(array(design)) @ stx.inv(prior.operator)
        post = prior.condition(
            observation,
            array(y),
            noise_precision=stx.diag(array(weights), stx.positive_semidefinite),
        )
        assert post.operator.dtype == np.dtype("float32")
        assert_answer(post.mean(return_result=True), expected)
        assert_answer(post.variance(return_result=True), np.diag(posterior))
        assert_answer(post.sample(1, return_result=True))
        assert_answer(post.log_prob(array(np.zeros((4, 2), dtype=np.float32)), return_result=True))
        assert_answer(
            stx.compute(stx.matrix(post._covariance), limits=limits, return_result=True), posterior
        )
        unfactored = raw.condition(
            stx.dense(array(H.astype(np.float32))),
            array(y),
            noise_precision=stx.diag(array(weights), stx.positive_semidefinite),
        )
        assert_answer(unfactored.mean(return_result=True), expected)


@pytest.mark.parametrize("x64", (False, True))
@pytest.mark.parametrize("dtype", ("float32", "complex64"))
@pytest.mark.parametrize(
    "weight_kind", ("raw", "positive", "integer", "array", "array_integer", "wide")
)
@pytest.mark.slow
def test_weight_dtype_matrix(backend, x64, dtype, weight_kind):
    name, array = backend
    if name == "jax" and not x64 and weight_kind == "wide":
        pytest.skip("explicit float64 requires JAX x64")
    with jax.enable_x64(x64):
        u = np.arange(8).reshape(4, 2).astype(dtype) / 20
        if dtype == "complex64":
            u = u * np.complex64(1 + 0.2j)
        scale = stx.positive(array(np.float32(1.2)))
        weight = 0.2
        if weight_kind in ("positive", "wide"):
            weight = stx.positive(weight)
        elif weight_kind == "integer":
            weight = stx.positive(1)
        elif weight_kind == "array":
            weight = stx.positive(array(np.float32(weight)))
        elif weight_kind == "array_integer":
            weight = stx.positive(array(np.int32(1)))
        unit = stx.identity(4, dtype=np.float64 if weight_kind == "wide" else None)
        op = scale * stx.low_rank(array(u)) + weight * unit
        expected_dtype = (
            np.dtype("complex128" if dtype == "complex64" else "float64")
            if weight_kind == "wide"
            else np.dtype(dtype)
        )
        assert op.dtype == expected_dtype
        matrix = 1.2 * u.astype(
            np.complex128 if dtype == "complex64" else np.float64
        ) @ u.conj().T + (1 if weight_kind in ("integer", "array_integer") else 0.2) * np.eye(4)
        b = array(np.ones(4, dtype=dtype))
        for query, reference, result_dtype in (
            (stx.apply(op, b), matrix @ host(b), expected_dtype),
            (stx.solve(op, b), np.linalg.solve(matrix, host(b)), expected_dtype),
            (stx.diagonal(stx.inv(op)), np.diag(np.linalg.inv(matrix)), expected_dtype),
            (
                stx.logdet(op),
                np.linalg.slogdet(matrix)[1],
                np.empty((), dtype=expected_dtype).real.dtype,
            ),
        ):
            assert_answer(stx.compute(query, return_result=True), reference, dtype=result_dtype)
        prior = Gaussian.from_covariance(op, check=False).factor()
        assert_answer(prior.sample(0, return_result=True), dtype=expected_dtype)


@pytest.mark.slow
def test_positive_literal_arithmetic(backend):
    _, array = backend
    p = stx.positive(0.2)
    assert weight_dtype(p) == "real"
    for value in (p * p, p / p, 2 / p, p**0.5, p + p):
        assert weight_dtype(value) == "real"
    for value in (p * array(np.float32(2)), array(np.float32(2)) / p, p / array(np.float32(2))):
        assert host(checked_positive(value)).dtype == np.dtype("float32")
    for integer in (0, -1):
        invalid = stx.positive(array(np.int32(integer)))
        assert np.isnan(host(checked_positive(invalid**0)))
        op = invalid * stx.identity(4)
        result = stx.compute(
            stx.apply(op, array(np.ones(4, dtype=np.float32))), check=False, return_result=True
        )
        assert np.all(host(result.status) == int(stx.Status.VIOLATED))
        assert np.all(np.isnan(host(result.value)))
    op = p * stx.identity(4)
    assert_answer(
        stx.compute(stx.apply(op, array(np.ones(4, dtype=np.float32))), return_result=True),
        np.full(4, 0.2),
    )


@pytest.mark.parametrize("family", ("dense", "lowrank", "banded", "toeplitz"))
@pytest.mark.slow
def test_distribution_boundaries(backend, family):
    _, array = backend
    op, matrix = covariance(family, array)
    limits = stx.Limits(form=64, working_dtype="float64")
    x = array(np.arange(4, dtype=np.float32) / 5)
    raw = Gaussian.from_covariance(op, limits=limits)
    factored = raw.factor()
    for model in (raw, factored):
        assert_answer(model.mean(return_result=True), np.zeros(4))
        assert_answer(model.variance(return_result=True), np.diag(matrix))
        assert_answer(model.sample(0, return_result=True))
        assert_answer(model.log_prob(x, return_result=True))
        assert_answer(model.kl_divergence(raw, return_result=True), 0)
        assert_answer(model.whiten(x, return_result=True))
        assert_answer(model.unwhiten(model.whiten(x), return_result=True), host(x))
        for transformed in (
            model.marginal([2, 0]),
            model.pushforward(stx.dense(array(np.eye(4, dtype=np.float32)[:2]))),
        ):
            assert_answer(transformed.mean(return_result=True))
            assert_answer(transformed.variance(return_result=True))
            assert_answer(transformed.sample(1, return_result=True))
    student = StudentT.from_scale(5, op, limits=limits)
    for model in (student, student.factor()):
        assert_answer(model.mean(return_result=True), np.zeros(4))
        assert_answer(model.sample(0, return_result=True))
        assert_answer(model.log_prob(x, return_result=True))
        conditional = model.condition_on([0], x[:1])
        assert_answer(conditional.mean(return_result=True))
        assert_answer(conditional.sample(1, return_result=True))


@pytest.mark.parametrize("status", (stx.Status.VIOLATED, stx.Status.UNRESOLVED))
@pytest.mark.slow
def test_failed_prior_distribution_status(backend, status):
    _, array = backend
    op, _ = covariance("dense", array)
    limits = stx.Limits(working_dtype="float64", form=64)
    raw = Gaussian.from_covariance(op, limits=limits, check=False).factor()
    prior = Gaussian.from_covariance(
        replace(raw.operator, status=array(np.int32(status))), limits=limits, check=False
    )
    x = array(np.ones(4, dtype=np.float32))
    post = prior.condition(stx.identity(4), x, noise=1.0)
    for model in (prior, post, prior.pushforward(stx.identity(4)), prior.marginal([0, 2])):
        for answer in (
            model.mean(return_result=True),
            model.variance(return_result=True),
            model.sample(0, return_result=True),
        ):
            assert np.all(host(answer.status) == int(status))
            assert np.all(np.isnan(host(answer.value)))


@pytest.mark.parametrize("family", ("dense", "lowrank"))
@pytest.mark.parametrize("wide", (False, True))
@pytest.mark.parametrize("rows", (2, 5))
@pytest.mark.slow
def test_condition_jit_grad(family, wide, rows):
    with jax.enable_x64(), stx.use_backend("jax"):
        rng = np.random.default_rng(42)
        u = jnp.asarray(rng.normal(size=(4, 2)) / 5, dtype=jnp.float32)
        h = jnp.asarray(rng.normal(size=(rows, 4)) / 3, dtype=jnp.float32)
        y = jnp.asarray(rng.normal(size=rows), dtype=jnp.float32)
        limits = stx.Limits(form=64, working_dtype="float64" if wide else None)

        def objective(scale):
            op = stx.positive(scale) * stx.low_rank(u) + stx.positive(0.4) * stx.identity(4)
            if family == "dense":
                op = stx.dense(
                    scale * (u @ u.T) + 0.4 * jnp.eye(4, dtype=jnp.float32), stx.positive_definite
                )
            prior = Gaussian.from_covariance(op, limits=limits).factor()
            observation = stx.dense(h) @ stx.inv(prior.operator)
            return jnp.sum(prior.condition(observation, y, noise=1.0).mean())

        def reference(scale):
            k = scale * (u @ u.T) + 0.4 * jnp.eye(4, dtype=jnp.float32)
            design = jnp.linalg.solve(k, h.T).T
            precision = jnp.linalg.inv(k) + design.T @ design
            return jnp.sum(jnp.linalg.solve(precision, design.T @ y))

        scale = jnp.float32(1.2)
        value, gradient = jax.jit(jax.value_and_grad(objective))(scale)
        expected, derivative = jax.value_and_grad(reference)(scale)
        assert value.dtype == gradient.dtype == jnp.float32
        np.testing.assert_allclose(value, expected, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(gradient, derivative, rtol=2e-4, atol=2e-5)


@pytest.mark.slow
def test_saved_root_retains_conditioning_accuracy(backend):
    _, array = backend
    rng = np.random.default_rng(9)
    q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    matrix = ((q * np.geomspace(1, 1e-5, 5)) @ q.T).astype(np.float32)
    y = rng.normal(size=5).astype(np.float32)
    limits = stx.Limits(form=100, working_dtype="float64")
    prior = Gaussian.from_covariance(
        stx.dense(array(matrix), stx.positive_definite), limits=limits
    ).factor()
    root = host(prior.operator.factorization.factors[0].matrix)
    assert root.dtype == np.float64
    np.testing.assert_allclose(root @ root.T, matrix.astype(np.float64), rtol=1e-14, atol=1e-14)
    post = prior.condition(stx.identity(5), array(y), noise=0.01)
    expected = np.linalg.solve(
        np.linalg.inv(matrix.astype(np.float64)) + 100 * np.eye(5), 100 * y.astype(np.float64)
    )
    assert_answer(post.mean(return_result=True), expected, atol=1e-7)


@pytest.mark.slow
def test_curvature_with_retained_factors(backend):
    from structax.curvature import gauss_newton, kfac

    _, array = backend
    small = np.array([[2, 0.2], [0.2, 1]], dtype=np.float32)
    limits = stx.Limits(form=64, working_dtype="float64")
    part = stx.factor(stx.dense(array(small), stx.positive_definite), limits=limits)
    for op, matrix in (
        (kfac(part, part, damping=0.1), np.kron(small, small) + 0.1 * np.eye(4)),
        (gauss_newton(part, damping=0.1), small.T @ small + 0.1 * np.eye(2)),
    ):
        b = array(np.ones(op.shape[0], dtype=np.float32))
        assert_answer(
            stx.compute(stx.solve(op, b), limits=limits, return_result=True),
            np.linalg.solve(matrix, host(b)),
        )


@pytest.mark.parametrize(
    "kind", ("diagonal", "hadamard", "kron", "block", "selection", "permutation", "fourier", "sine")
)
@pytest.mark.parametrize("dtype", ("float32", "complex64"))
@pytest.mark.slow
def test_weak_weight_compositions(backend, kind, dtype):
    _, array = backend
    diagonal = np.array([2, 3], dtype=dtype)
    base = stx.diag(array(diagonal), stx.positive_definite)
    scaled = stx.positive(0.2) * base
    matrix = np.diag(0.2 * diagonal)
    if kind == "hadamard":
        op = stx.hadamard(scaled, base)
        matrix *= np.diag(diagonal)
    elif kind == "kron":
        op = stx.kron(scaled, stx.identity(2))
        matrix = np.kron(matrix, np.eye(2))
    elif kind == "block":
        op = stx.block(((scaled, stx.identity(2)), (stx.identity(2), scaled)))
        matrix = np.block([[matrix, np.eye(2)], [np.eye(2), matrix]])
    elif kind in ("selection", "permutation"):
        indices = array(np.array([1, 0], dtype=np.int32))
        transform = stx.select(indices, 2) if kind == "selection" else stx.permutation(indices)
        op = transform @ scaled @ transform.H
        matrix = matrix[::-1, ::-1]
    elif kind in ("fourier", "sine"):
        transform = stx.fourier(2) if kind == "fourier" else stx.sine(2)
        op = transform @ scaled @ transform.H
        transform_dense = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        matrix = transform_dense @ matrix @ transform_dense.T
    else:
        op = scaled
    expected_dtype = "complex64" if dtype == "complex64" or kind == "fourier" else "float32"
    b = array(np.ones(op.shape[0], dtype=dtype))
    for query, expected in (
        (stx.apply(op, b), matrix @ host(b)),
        (stx.diagonal(op), np.diag(matrix)),
        (stx.diagonal(stx.inv(op)), np.diag(np.linalg.inv(matrix))),
        (stx.solve(op, b), np.linalg.solve(matrix, host(b))),
    ):
        assert_answer(
            stx.compute(query, limits=stx.Limits(form=64), return_result=True),
            expected,
            dtype=expected_dtype,
        )


@pytest.mark.parametrize("complex_weight", (False, True))
@pytest.mark.slow
def test_literal_scaled_determinant_and_norm(backend, complex_weight):
    _, array = backend
    diagonal = np.array([2, 3], dtype=np.complex64 if complex_weight else np.float32)
    weight = 0.2 + 0.1j if complex_weight else stx.positive(0.2)
    op = weight * stx.diag(array(diagonal), stx.positive_definite)
    w = 0.2 + 0.1j if complex_weight else 0.2
    sign, magnitude = stx.compute(stx.slogdet(op))
    expected_sign, expected_magnitude = np.linalg.slogdet(w * np.diag(diagonal))
    assert host(sign).dtype == diagonal.dtype
    assert host(magnitude).dtype == np.dtype("float32")
    np.testing.assert_allclose(host(sign), expected_sign, atol=1e-6)
    np.testing.assert_allclose(host(magnitude), expected_magnitude, atol=1e-6)
    assert_answer(
        stx.compute(stx.norm(op), return_result=True), np.linalg.norm(w * diagonal), atol=1e-6
    )


@pytest.mark.slow
def test_implicit_root_with_retained_jacobian():
    from structax.implicit import find_root

    with jax.enable_x64(), stx.use_backend("jax"):
        matrix = jnp.array([[2, 0.1], [0.1, 1]], dtype=jnp.float32)
        limits = stx.Limits(working_dtype="float64")
        factored = stx.factor(stx.dense(matrix, stx.positive_definite), limits=limits)
        rhs = jnp.array([1, 2], dtype=jnp.float32)

        def solve(b):
            return find_root(
                lambda x, b: matrix @ x - b,
                jnp.zeros_like(b),
                b,
                jacobian=lambda x, b: factored,
                limits=limits,
                atol=1e-6,
            )

        actual = jax.jit(solve)(rhs)
        np.testing.assert_allclose(actual, np.linalg.solve(host(matrix), host(rhs)), atol=1e-6)
        assert actual.dtype == jnp.float32
        gradient = jax.grad(lambda b: jnp.sum(solve(b)))(rhs)
        np.testing.assert_allclose(gradient, np.linalg.solve(host(matrix).T, np.ones(2)), atol=1e-6)


@pytest.mark.parametrize("family", ("dense", "lowrank_diagonal"))
def test_factored_operator_families_smoke(backend, family):
    test_factored_operator_families(backend, family, wide=True)


@pytest.mark.parametrize("status", (stx.Status.VIOLATED, stx.Status.UNRESOLVED))
def test_factored_embedded_status_smoke(backend, status):
    test_factored_embedded_status(backend, wide=True, status=status)


def test_condition_retained_root_smoke(backend):
    test_condition_retained_root(backend, family="qr", rows=5, wide=True)


@pytest.mark.parametrize(
    "dtype,weight_kind", [("float32", "positive"), ("complex64", "integer"), ("float32", "wide")]
)
def test_weight_dtype_matrix_smoke(backend, dtype, weight_kind):
    test_weight_dtype_matrix(backend, x64=True, dtype=dtype, weight_kind=weight_kind)


def test_positive_literal_arithmetic_smoke(backend):
    test_positive_literal_arithmetic(backend)


def test_distribution_boundaries_smoke(backend):
    test_distribution_boundaries(backend, family="dense")


def test_failed_prior_distribution_status_smoke(backend):
    test_failed_prior_distribution_status(backend, status=stx.Status.UNRESOLVED)


def test_condition_jit_grad_smoke():
    test_condition_jit_grad(family="lowrank", wide=True, rows=2)


def test_saved_root_retains_conditioning_accuracy_smoke(backend):
    test_saved_root_retains_conditioning_accuracy(backend)


def test_curvature_with_retained_factors_smoke(backend):
    test_curvature_with_retained_factors(backend)


@pytest.mark.parametrize("kind", ("diagonal", "fourier", "sine"))
def test_weak_weight_compositions_smoke(backend, kind):
    test_weak_weight_compositions(backend, kind=kind, dtype="float32")


@pytest.mark.parametrize("complex_weight", (False, True))
def test_literal_scaled_determinant_and_norm_smoke(backend, complex_weight):
    test_literal_scaled_determinant_and_norm(backend, complex_weight)


def test_implicit_root_with_retained_jacobian_smoke():
    test_implicit_root_with_retained_jacobian()
