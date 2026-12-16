"""Spectral projectors against independent dense eigendecompositions and differences."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.result import Status

NO_FORMATION = stx.Limits(max_dense_entries=0)
# The selected space of INTERVAL contains a triple and a double eigenvalue.
SPECTRUM = np.array([-1.0, 0.0, 1.0, 1.0, 1.0, 3.0, 3.0, 5.0, 7.0])
INTERVAL = (0.5, 4.0)
REFUSED = (
    ("lower endpoint", SPECTRUM, dict(interval=(1.0, 4.0)), Status.UNRESOLVED),
    ("upper endpoint", SPECTRUM, dict(interval=(0.5, 3.0)), Status.UNRESOLVED),
    ("split eigenvalue", SPECTRUM, dict(rank=3), Status.UNRESOLVED),
    ("closing gap", SPECTRUM + 1e-15 * np.arange(9), dict(rank=3), Status.UNRESOLVED),
    ("not a number", SPECTRUM * np.nan, dict(rank=2), Status.UNRESOLVED),
    ("not Hermitian", None, dict(rank=2), Status.VIOLATED),
)


def _normal(rng, shape, complex_input):
    value = rng.standard_normal(shape)
    return value + 1j * rng.standard_normal(shape) if complex_input else value


def _problem(complex_input, spectrum=SPECTRUM, seed=0):
    rng = np.random.default_rng(seed)
    n = len(spectrum)
    basis, _ = np.linalg.qr(_normal(rng, (n, n), complex_input))
    matrix = (basis * spectrum) @ basis.conj().T
    matrix = (matrix + matrix.conj().T) / 2
    direction = _normal(rng, (n, n), complex_input)
    return (
        matrix,
        direction + direction.conj().T,
        _normal(rng, (n, 2), complex_input),
        _normal(rng, (n, n), complex_input),
        rng,
    )


def _dense(matrix, select=lambda w: (w > INTERVAL[0]) & (w < INTERVAL[1])):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * select(values)) @ vectors.conj().T


def _hermitian(matrix):
    return stx.dense(matrix, stx.hermitian)


def _projector(matrix):
    return stx.spectral_projector(_hermitian(matrix), interval=INTERVAL)


def _difference(function, step=1e-4):
    """A fourth-order central difference, independent of the derivative rules."""
    near = function(step) - function(-step)
    far = function(2 * step) - function(-2 * step)
    return (8 * near - far) / (12 * step)


def _check_derivatives(function, reference, matrix, direction, *, atol):
    """Compare both modes with the difference quotient along one direction."""
    expected = np.asarray(_difference(lambda t: reference(matrix + t * direction)))
    value, change = jax.jvp(function, (jnp.asarray(matrix),), (jnp.asarray(direction),))
    np.testing.assert_allclose(value, reference(matrix), atol=atol)
    np.testing.assert_allclose(change, expected, atol=atol)
    value, pullback = jax.vjp(function, jnp.asarray(matrix))
    weight = np.arange(1.0, 1 + expected.size).reshape(expected.shape)
    if jnp.iscomplexobj(value):
        weight = weight * (1 - 0.5j)
    (gradient,) = pullback(jnp.asarray(weight, dtype=value.dtype))
    np.testing.assert_allclose(
        np.sum(np.asarray(gradient) * direction).real,
        np.sum(weight * expected).real,
        atol=20 * atol,
    )


@pytest.mark.parametrize("complex_input", [False, True])
def test_interval_queries_match_the_dense_projector(backend, complex_input):
    matrix, _, x, b, _ = _problem(complex_input)
    p, other = _projector(backend.array(matrix)), stx.dense(backend.array(b))
    expected = _dense(matrix)
    x_ = backend.array(x)
    answers = stx.compute(
        (p @ x_, stx.trace(p), (p @ other @ p) @ x_, stx.diagonal(p), stx.trace(p @ other)),
        limits=NO_FORMATION,
    )
    references = (
        expected @ x,
        5,
        expected @ b @ expected @ x,
        np.diag(expected),
        np.trace(expected @ b),
    )
    for answer, reference in zip(answers, references, strict=True):
        np.testing.assert_allclose(np.asarray(answer), reference, atol=2e-13)


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize(
    "options, select",
    [
        (dict(rank=4), lambda w: w > 2),
        (dict(rank=2, which="smallest"), lambda w: w < 0.5),
        (dict(rank=0), lambda w: w < -np.inf),
        (dict(rank=9), lambda w: w > -np.inf),
        (dict(interval=(-np.inf, 2.0)), lambda w: w < 2),
        (dict(interval=(2, np.inf)), lambda w: w > 2),
        (dict(interval=(3.5, 4.5)), lambda w: w > np.inf),
    ],
)
def test_selection_conventions(complex_input, options, select):
    matrix, _, x, _, _ = _problem(complex_input)
    p = stx.spectral_projector(_hermitian(matrix), **options)
    expected = _dense(matrix, select)
    np.testing.assert_allclose(stx.to_dense(p), expected, atol=1e-13)
    np.testing.assert_allclose(stx.compute(p @ x), expected @ x, atol=1e-13)
    size = np.trace(expected).real
    np.testing.assert_allclose(stx.compute(stx.norm(p)), np.sqrt(size), atol=1e-13)
    np.testing.assert_allclose(stx.compute(stx.norm(p, 2)), min(1, round(size)), atol=1e-13)


@pytest.mark.parametrize("complex_input", [False, True])
def test_projector_laws(complex_input):
    matrix, _, x, _, _ = _problem(complex_input)
    p = _projector(matrix)
    image, twice, adjoint = stx.compute((p @ x, (p @ p) @ x, p.H @ x))
    np.testing.assert_allclose(twice, image, atol=1e-13)
    np.testing.assert_allclose(adjoint, image, atol=1e-13)
    entries = stx.to_dense(p)
    np.testing.assert_allclose(entries @ entries, entries, atol=1e-13)
    np.testing.assert_allclose(entries, entries.conj().T, atol=1e-13)
    complement = stx.identity(9) - p
    np.testing.assert_allclose(stx.compute((p @ complement) @ x), 0 * x, atol=1e-13)
    np.testing.assert_allclose(stx.compute(p.T @ x), entries.T @ x, atol=1e-13)


def test_projector_is_invariant_under_rotations_of_a_repeated_eigenspace():
    rng = np.random.default_rng(3)
    spectrum = np.array([2.0, 2.0, 2.0, 5.0, 8.0])
    basis, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    rotation, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    rotated = basis.copy()
    rotated[:, :3] = basis[:, :3] @ rotation
    answers = []
    for vectors in (basis, rotated):
        # The stored eigenbasis itself supplies the spectrum, in a different gauge.
        q = stx.orthonormal(vectors)
        a = stx.assume(q @ stx.diag(spectrum) @ q.H, stx.hermitian)
        answers.append(stx.to_dense(stx.spectral_projector(a, interval=(1.0, 3.0))))
    np.testing.assert_allclose(*answers, atol=1e-14)
    np.testing.assert_allclose(answers[0], basis[:, :3] @ basis[:, :3].T, atol=1e-14)


def _primitive_count(function, name, *arguments):
    return str(jax.make_jaxpr(function)(*arguments)).count(f" {name}[")


def test_queries_and_gradients_share_one_eigendecomposition():
    matrix, _, x, b, _ = _problem(False)

    def answers(matrix):
        p = _projector(matrix)
        image, size, compressed, energy = stx.compute(
            (p @ x, stx.trace(p), (p @ stx.dense(b) @ p) @ x, stx.trace(p @ stx.dense(b))),
            limits=NO_FORMATION,
        )
        return jnp.sum(image) + size + jnp.sum(compressed) + energy

    assert _primitive_count(answers, "eigh", matrix) == 1
    assert _primitive_count(jax.grad(answers), "eigh", matrix) == 1


READOUTS = {
    "apply": lambda x, b: (lambda p: p @ x, lambda p: p @ x),
    "compression": lambda x, b: (lambda p: (p @ stx.dense(b) @ p) @ x, lambda p: p @ b @ p @ x),
    "trace": lambda x, b: (stx.trace, np.trace),
    "norm": lambda x, b: (stx.norm, np.linalg.norm),
    "diagonal": lambda x, b: (stx.diagonal, np.diag),
    "expectation": lambda x, b: (
        lambda p: stx.trace(p @ stx.dense(b)),
        lambda p: np.trace(p @ b),
    ),
    "quadratic form": lambda x, b: (
        lambda p: stx.quadratic_form(p, x),
        lambda p: np.sum(x.conj() * (p @ x), axis=0).real,
    ),
    "dense entries": lambda x, b: (stx.dense_entries, lambda p: p),
}


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("readout", READOUTS)
def test_derivatives_at_repeated_eigenvalues(readout, complex_input):
    matrix, direction, x, b, _ = _problem(complex_input)
    query, reference = READOUTS[readout](x, b)

    def function(matrix):
        value = stx.compute(query(_projector(matrix)))
        return value.real if readout == "quadratic form" else value

    _check_derivatives(function, lambda a: reference(_dense(a)), matrix, direction, atol=2e-7)


def test_derivative_in_the_right_hand_side():
    matrix, _, x, _, rng = _problem(True)
    change = _normal(rng, x.shape, True)
    _, tangent = jax.jvp(lambda x: stx.compute(_projector(matrix) @ x), (x,), (change,))
    np.testing.assert_allclose(tangent, _dense(matrix) @ change, atol=1e-13)


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize(
    "options, select",
    [
        (dict(interval=(0.5, np.inf)), lambda w: w > 0.5),
        (dict(interval=(-1.0, 0.5)), lambda w: w < 0.5),
        (dict(rank=1), lambda w: w > 2),
        (dict(rank=6, which="smallest"), lambda w: w < 0.5),
    ],
)
def test_low_rank_operand_uses_only_its_range(complex_input, options, select):
    rng = np.random.default_rng(1)
    basis, _ = np.linalg.qr(_normal(rng, (9, 3), complex_input))
    factor = basis * np.array([2.0, 1.0, 1.0])
    direction = _normal(rng, factor.shape, complex_input)
    x, b = _normal(rng, (9, 2), complex_input), rng.standard_normal((9, 9))
    for readout in ("apply", "trace", "diagonal", "expectation"):
        query, reference = READOUTS[readout](x, b)

        def function(u, query=query):
            p = stx.spectral_projector(stx.low_rank(u), **options)
            return stx.compute(query(p), limits=NO_FORMATION)

        def dense(u, reference=reference):
            return reference(_dense(u @ u.conj().T, select))

        _check_derivatives(function, dense, factor, direction, atol=2e-7)


def test_composition_with_a_low_rank_operator():
    matrix, _, x, _, rng = _problem(True)
    u = _normal(rng, (9, 2), True)
    p, update = _projector(matrix), stx.low_rank(u)
    expected, change = _dense(matrix), u @ u.conj().T
    answers = stx.compute(
        ((p @ update @ p) @ x, stx.trace(p @ update), (p + update) @ x), limits=NO_FORMATION
    )
    np.testing.assert_allclose(answers[0], expected @ change @ expected @ x, atol=1e-12)
    np.testing.assert_allclose(answers[1], np.trace(expected @ change), atol=1e-12)
    np.testing.assert_allclose(answers[2], (expected + change) @ x, atol=1e-12)


def test_structured_eigenbasis_is_never_assembled():
    rng = np.random.default_rng(2)
    left, right = np.array([[1.0, 0.1], [0.1, 2.0]]), np.diag([1.0, 5.0, 9.0]) + 0.2
    direction, x = np.array([[1.0, 0.3], [0.3, -2.0]]), rng.standard_normal(6)

    def function(left):
        a = stx.kron(_hermitian(left), _hermitian(right))
        return stx.compute(stx.spectral_projector(a, interval=(3.0, 10.0)) @ x, limits=NO_FORMATION)

    def reference(left):
        return _dense(np.kron(left, right), lambda w: (w > 3) & (w < 10)) @ x

    _check_derivatives(function, reference, left, direction, atol=2e-7)


@pytest.mark.parametrize("working_dtype", [None, "float64"])
def test_single_precision_keeps_its_dtype(working_dtype):
    matrix, _, x, _, _ = _problem(False)
    value = stx.compute(
        _projector(matrix.astype(np.float32)) @ x.astype(np.float32),
        limits=stx.Limits(working_dtype=working_dtype),
    )
    assert value.dtype == np.float32
    np.testing.assert_allclose(value, _dense(matrix) @ x, atol=2e-5)


@pytest.mark.parametrize(
    "spectrum, options, status", [case[1:] for case in REFUSED], ids=[case[0] for case in REFUSED]
)
@pytest.mark.parametrize("readout", ["apply", "trace", "norm", "diagonal", "expectation"])
def test_ambiguous_or_invalid_selections_refuse_values_and_derivatives(
    spectrum, options, status, readout
):
    matrix, direction, x, b, _ = _problem(False, SPECTRUM if spectrum is None else spectrum)
    if spectrum is None:
        matrix[0, 3] += 1
    query, _ = READOUTS[readout](x, b)

    def function(matrix):
        return stx.results(query(stx.spectral_projector(_hermitian(matrix), **options))).value

    result = stx.results(query(stx.spectral_projector(_hermitian(matrix), **options)))
    assert np.all(np.asarray(result.status) == status)
    value, tangent = jax.jvp(function, (jnp.asarray(matrix),), (jnp.asarray(direction),))
    gradient = jax.grad(lambda a: jnp.sum(function(a)))(jnp.asarray(matrix))
    for array in (value, tangent, gradient):
        assert np.all(np.isnan(array))


def test_false_symmetry_of_a_composite_is_refuted():
    matrix, _, x, _, _ = _problem(False)
    matrix[0, 3] += 1
    a = stx.assume(stx.dense(matrix) @ stx.dense(np.eye(9)), stx.hermitian)
    assert np.all(stx.results(stx.spectral_projector(a, rank=2) @ x).status == Status.VIOLATED)
    thin = stx.dense(np.eye(9)[:, :2]) @ stx.dense(np.ones((2, 9)))
    result = stx.results(stx.spectral_projector(stx.assume(thin, stx.hermitian), rank=1) @ x)
    assert np.all(result.status == Status.VIOLATED)


def test_undeclared_symmetry_is_an_error_at_planning():
    with pytest.raises(stx.Unsupported, match=r"stx.assume\(A, stx.hermitian\)"):
        stx.compute(stx.spectral_projector(stx.dense(np.eye(3)), rank=1) @ np.ones(3))


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(), "exactly one"),
        (dict(interval=(0, 1), rank=1), "exactly one"),
        (dict(interval=(1, 1)), "lower < upper"),
        (dict(interval=(0, np.nan)), "lower < upper"),
        (dict(interval=3), "pair"),
        (dict(interval=(0, 1), which="smallest"), "applies to rank"),
        (dict(rank=4), "between 0 and 3"),
        (dict(rank=True), "integer"),
        (dict(rank=1, which="middle"), "largest"),
        (dict(rank=1, start=np.eye(3)), "apply to a method"),
        (dict(interval=(0, 1), method=stx.LOBPCG()), "needs rank"),
        (dict(rank=1, method=stx.CG()), "LOBPCG"),
        (dict(rank=1, method=stx.LOBPCG(), start=np.eye(3)), "separation="),
        (dict(rank=1, method=stx.LOBPCG(), start=np.eye(3)[:, :1], separation=1.0), "2 to 3"),
        (dict(rank=3, method=stx.LOBPCG(), start=np.eye(3), separation=1.0), "between 1 and 2"),
        (dict(rank=1, method=stx.LOBPCG(), start=np.eye(3), separation=np.inf), "finite"),
    ],
)
def test_constructor_rejects_incomplete_selections(options, message):
    with pytest.raises(ValueError, match=message):
        stx.spectral_projector(_hermitian(np.eye(3)), **options)


def test_constructor_rejects_wrong_types_and_shapes():
    with pytest.raises(TypeError, match="spectral_projector expects a Structax operator"):
        stx.spectral_projector(np.eye(3), rank=1)
    with pytest.raises(TypeError, match="real numbers"):
        stx.spectral_projector(_hermitian(np.eye(3)), interval=(0, 1j))
    with pytest.raises(ValueError, match="square"):
        stx.spectral_projector(stx.dense(np.ones((3, 2))), rank=1)


# Matrix-free realizations. The five selected eigenvalues include a triple one.
LARGE = np.concatenate((np.linspace(0.0, 3.0, 25), [5.0, 5.0, 5.0, 6.0, 7.0]))
METHODS = {
    "lobpcg": stx.LOBPCG(rtol=1e-9),
    "arnoldi": stx.Arnoldi(rtol=1e-9, subspace_dim=21, num_restarts=8),
}


def _iterative(matrix, start, *, method=METHODS["lobpcg"], separation=4.0, **options):
    return stx.spectral_projector(
        _hermitian(matrix),
        method=method,
        start=start,
        separation=separation,
        **{"rank": 5, **options},
    )


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("which, sign", [("largest", 1), ("smallest", -1)])
@pytest.mark.parametrize("method", METHODS)
def test_iterative_projector_matches_the_dense_projector(method, which, sign, complex_input):
    matrix, _, x, b, rng = _problem(complex_input, LARGE)
    start = _normal(rng, (30, 7), complex_input)
    p = _iterative(sign * matrix, start, method=METHODS[method], separation=sign * 4.0, which=which)
    expected = _dense(matrix, lambda w: w > 4)
    queries = (p @ x, (p @ stx.dense(b) @ p) @ x, stx.trace(p), stx.diagonal(p), p.T @ x)
    answers = stx.results(queries, limits=NO_FORMATION)
    references = (expected @ x, expected @ b @ expected @ x, 5, np.diag(expected), expected.T @ x)
    for answer, reference in zip(answers, references, strict=True):
        assert np.all(np.asarray(answer.status) == Status.OK)
        np.testing.assert_allclose(answer.value, reference, atol=2e-8)
    evidence = answers[0].diagnostics
    assert 0 < evidence.error_indicator <= 1e-9
    np.testing.assert_allclose(evidence.residual_norm, evidence.error_indicator, rtol=1e-3)


def test_iterative_projector_needs_only_actions():
    matrix, _, x, _, rng = _problem(False, LARGE)
    a = stx.assume(stx.linear(lambda v: matrix @ v, (30, 30), matrix.dtype), stx.hermitian)
    p = stx.spectral_projector(
        a, rank=5, method=stx.LOBPCG(), start=rng.standard_normal((30, 7)), separation=4.0
    )
    expected = _dense(matrix, lambda w: w > 4) @ x
    np.testing.assert_allclose(stx.compute(p @ x), expected, atol=1e-7)


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("readout", READOUTS)
def test_iterative_derivatives_solve_the_projected_sylvester_equation(readout, complex_input):
    matrix, direction, x, b, rng = _problem(complex_input, LARGE)
    start = _normal(rng, (30, 7), complex_input)
    query, reference = READOUTS[readout](x, b)
    _check_derivatives(
        lambda a: stx.compute(query(_iterative(a, start))),
        lambda a: reference(_dense(a, lambda w: w > 4)),
        matrix,
        direction,
        atol=1e-6,
    )


def test_iterative_gradients_reuse_the_retained_basis():
    matrix, _, x, _, rng = _problem(False, LARGE)
    start = rng.standard_normal((30, 7))

    def function(matrix):
        p = _iterative(matrix, start)
        image, energy = stx.compute((p @ x, stx.trace(p @ stx.dense(matrix))))
        return jnp.sum(image) + energy

    iterations = _primitive_count(function, "qr", matrix)
    assert iterations
    assert _primitive_count(jax.grad(function), "qr", matrix) == iterations


@pytest.mark.parametrize(
    "options, status",
    [
        (dict(separation=2.5), Status.VIOLATED),
        (dict(separation=5.5), Status.UNRESOLVED),
        (dict(method=stx.LOBPCG(max_iterations=1)), Status.NOT_CONVERGED),
        (dict(method=stx.Arnoldi(subspace_dim=14)), Status.NOT_CONVERGED),
        (dict(start=np.full((30, 7), np.nan)), Status.NOT_CONVERGED),
    ],
    ids=["refuted premise", "too few selected", "lobpcg budget", "arnoldi budget", "start"],
)
def test_iterative_projector_refuses_missing_evidence(options, status):
    matrix, direction, x, _, rng = _problem(False, LARGE)
    options = {"start": rng.standard_normal((30, 7)), **options}

    def function(matrix):
        return stx.results(_iterative(matrix, **options) @ x).value

    assert np.all(stx.results(_iterative(matrix, **options) @ x).status == status)
    value, tangent = jax.jvp(function, (jnp.asarray(matrix),), (jnp.asarray(direction),))
    gradient = jax.grad(lambda a: jnp.sum(function(a)))(jnp.asarray(matrix))
    for array in (value, tangent, gradient):
        assert np.all(np.isnan(array))


@pytest.mark.parametrize("inside", [True, False])
def test_iterative_projector_refutes_a_false_symmetry(inside):
    matrix, _, x, _, rng = _problem(False, LARGE)
    _, vectors = np.linalg.eigh(matrix)
    # A skew part confined to the unselected space leaves the Ritz compression symmetric.
    left, right = (vectors[:, -1], vectors[:, -2]) if inside else (vectors[:, 0], vectors[:, 1])
    matrix = matrix + np.outer(left, right) - np.outer(right, left)
    result = stx.results(_iterative(matrix, rng.standard_normal((30, 7))) @ x)
    assert np.all(result.status == Status.VIOLATED)


def test_iterative_projector_names_its_unsupported_derivatives():
    matrix, _, x, _, rng = _problem(False, LARGE)
    start = rng.standard_normal((30, 7))

    def function(matrix):
        return jnp.sum(stx.compute((_iterative(matrix, start) + stx.identity(30)) @ x))

    with pytest.raises(stx.Unsupported, match="exact projector"):
        jax.grad(function)(matrix)
