"""Spectral projectors against independent dense eigendecompositions and differences."""

from fractions import Fraction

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
    return stx.linalg.spectral_projector(_hermitian(matrix), interval=INTERVAL)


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
    p = stx.linalg.spectral_projector(_hermitian(matrix), **options)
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
        answers.append(stx.to_dense(stx.linalg.spectral_projector(a, interval=(1.0, 3.0))))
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
    "dense entries": lambda x, b: (stx.linalg.dense_entries, lambda p: p),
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
            p = stx.linalg.spectral_projector(stx.low_rank(u), **options)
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
        return stx.compute(
            stx.linalg.spectral_projector(a, interval=(3.0, 10.0)) @ x, limits=NO_FORMATION
        )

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
        return stx.results(
            query(stx.linalg.spectral_projector(_hermitian(matrix), **options))
        ).value

    result = stx.results(query(stx.linalg.spectral_projector(_hermitian(matrix), **options)))
    assert np.all(np.asarray(result.status) == status)
    value, tangent = jax.jvp(function, (jnp.asarray(matrix),), (jnp.asarray(direction),))
    gradient = jax.grad(lambda a: jnp.sum(function(a)))(jnp.asarray(matrix))
    for array in (value, tangent, gradient):
        assert np.all(np.isnan(array))


def test_false_symmetry_of_a_composite_is_refuted():
    matrix, _, x, _, _ = _problem(False)
    matrix[0, 3] += 1
    a = stx.assume(stx.dense(matrix) @ stx.dense(np.eye(9)), stx.hermitian)
    assert np.all(
        stx.results(stx.linalg.spectral_projector(a, rank=2) @ x).status == Status.VIOLATED
    )
    thin = stx.dense(np.eye(9)[:, :2]) @ stx.dense(np.ones((2, 9)))
    result = stx.results(stx.linalg.spectral_projector(stx.assume(thin, stx.hermitian), rank=1) @ x)
    assert np.all(result.status == Status.VIOLATED)


def test_undeclared_symmetry_is_an_error_at_planning():
    with pytest.raises(stx.Unsupported, match=r"stx.assume\(A, stx.hermitian\)"):
        stx.compute(stx.linalg.spectral_projector(stx.dense(np.eye(3)), rank=1) @ np.ones(3))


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
        (dict(interval=(0, 1), method=stx.methods.LOBPCG()), "needs rank"),
        (dict(rank=1, method=stx.methods.CG()), "LOBPCG"),
        (dict(rank=1, method=stx.methods.LOBPCG(), start=np.eye(3)), "separation="),
        (
            dict(rank=1, method=stx.methods.LOBPCG(), start=np.eye(3)[:, :1], separation=1.0),
            "2 to 3",
        ),
        (
            dict(rank=3, method=stx.methods.LOBPCG(), start=np.eye(3), separation=1.0),
            "between 1 and 2",
        ),
        (dict(rank=1, method=stx.methods.LOBPCG(), start=np.eye(3), separation=np.inf), "finite"),
    ],
)
def test_constructor_rejects_incomplete_selections(options, message):
    with pytest.raises(ValueError, match=message):
        stx.linalg.spectral_projector(_hermitian(np.eye(3)), **options)


def test_constructor_rejects_wrong_types_and_shapes():
    with pytest.raises(TypeError, match="spectral_projector expects a Structax operator"):
        stx.linalg.spectral_projector(np.eye(3), rank=1)
    with pytest.raises(TypeError, match="real numbers"):
        stx.linalg.spectral_projector(_hermitian(np.eye(3)), interval=(0, 1j))
    with pytest.raises(ValueError, match="square"):
        stx.linalg.spectral_projector(stx.dense(np.ones((3, 2))), rank=1)


# Matrix-free realizations. The five selected eigenvalues include a triple one.
LARGE = np.concatenate((np.linspace(0.0, 3.0, 25), [5.0, 5.0, 5.0, 6.0, 7.0]))
METHODS = {
    "lobpcg": stx.methods.LOBPCG(rtol=1e-9),
    "arnoldi": stx.methods.Arnoldi(rtol=1e-9, num_steps=21, num_cycles=8),
}


def _iterative(matrix, start, *, method=METHODS["lobpcg"], separation=4.0, **options):
    return stx.linalg.spectral_projector(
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
    p = stx.linalg.spectral_projector(
        a, rank=5, method=stx.methods.LOBPCG(), start=rng.standard_normal((30, 7)), separation=4.0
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
        (dict(method=stx.methods.LOBPCG(max_iterations=1)), Status.NOT_CONVERGED),
        (dict(method=stx.methods.Arnoldi(num_steps=14)), Status.NOT_CONVERGED),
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


# One large entry must not hide a defect that changes the selected eigenspaces.
PRECISIONS = {"single": (np.float32, 2.0**27), "double": (np.float64, 2.0**56)}


def _outcome(operand, matrix, vector, *, verify=True, direction=None, **options):
    """The status, value, tangent and gradient of P x, where `operand(matrix)` gives A."""

    def result(matrix):
        p = stx.linalg.spectral_projector(operand(matrix), **options)
        return stx.results(
            p @ vector, verify_residuals=verify, limits=stx.Limits(max_dense_entries=4096)
        )

    matrix = jnp.asarray(matrix)
    direction = jnp.ones_like(matrix) if direction is None else jnp.asarray(direction)
    value, tangent = jax.jvp(lambda m: result(m).value, (matrix,), (direction,))
    gradient = jax.grad(lambda m: jnp.sum(result(m).value).real)(matrix)
    return np.asarray(result(matrix).status), value, tangent, gradient


def _check_refused(outcome, status):
    assert np.all(outcome[0] == status), outcome
    for array in outcome[1:]:
        assert np.all(np.isnan(array))


def _masked_skew(defect, dtype, large):
    """A graded matrix with one entry that breaks the symmetry of its small part."""
    matrix = np.diag([1.0, 10.0, large]).astype(np.complex64 if dtype == np.float32 else complex)
    position, value = {
        "real entry": ((0, 1), 1.0),
        "imaginary entry": ((0, 1), 1j),
        "small entry": ((0, 1), 0.4),
        "imaginary diagonal": ((0, 0), 0.5j),
    }[defect]
    matrix[position] += value
    return matrix.real.astype(dtype) if np.isreal(value) else matrix


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize(
    "defect", ["real entry", "imaginary entry", "small entry", "imaginary diagonal"]
)
@pytest.mark.parametrize("form", ["dense", "sum", "low rank"])
def test_a_large_eigenvalue_does_not_hide_a_skew_part(form, defect, precision, verify):
    dtype, large = PRECISIONS[precision]
    matrix = _masked_skew(defect, dtype, large / 256)

    def operand(matrix):
        if form == "dense":
            return _hermitian(matrix)
        if form == "sum":
            # The stored terms carry no promise of their own.
            diagonal = jnp.diagonal(matrix)
            rest = matrix - jnp.diag(diagonal)
            return stx.assume(stx.dense(rest) + stx.diag(diagonal), stx.hermitian)
        columns = jnp.eye(5, 3, dtype=matrix.dtype)
        return stx.assume(stx.dense(columns @ matrix) @ stx.dense(columns.T), stx.hermitian)

    vector = np.ones(5 if form == "low rank" else 3, dtype=matrix.dtype)
    options = dict(interval=(0.5, 5.0)) if form == "low rank" else dict(rank=1, which="smallest")
    outcome = _outcome(operand, matrix, vector, verify=verify, **options)
    _check_refused(outcome, Status.VIOLATED)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("precision", PRECISIONS)
def test_an_imaginary_part_of_a_small_diagonal_entry_is_refuted(precision, verify):
    dtype, large = PRECISIONS[precision]
    values = np.array([1 + 0.5j, 10, large / 256]).astype(np.result_type(dtype, np.complex64))
    outcome = _outcome(
        lambda values: stx.diag(values, stx.hermitian),
        values,
        np.ones(3, dtype=values.dtype),
        verify=verify,
        rank=1,
        which="smallest",
    )
    _check_refused(outcome, Status.VIOLATED)


SMALLEST = dict(rank=1, which="smallest", separation=5.0)
ITERATIONS = {"lobpcg": stx.methods.LOBPCG(), "arnoldi": stx.methods.Arnoldi(num_steps=4)}


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("entry", [0.25, 0.25j])
@pytest.mark.parametrize("method", ITERATIONS)
def test_iterative_projector_finds_a_skew_part_below_a_large_eigenvalue(
    method, entry, precision, verify
):
    dtype, large = PRECISIONS[precision]
    matrix = np.diag([1, 10, 13, 14, 15, large / 1024])
    matrix = matrix.astype(dtype if np.isreal(entry) else np.result_type(dtype, np.complex64))
    matrix[0, 1] = entry
    start = np.eye(6, dtype=matrix.dtype)[:, [0, 2]]
    vector = np.ones(6, dtype=matrix.dtype)
    options = dict(SMALLEST, method=ITERATIONS[method], start=start)
    outcome = _outcome(_hermitian, matrix, vector, verify=verify, **options)
    _check_refused(outcome, Status.VIOLATED)


def _asserted(form):
    """An operator whose symmetry is asserted for the whole and stored in no part."""

    def operand(matrix):
        if form == "sum":
            unit = stx.diag(jnp.ones(len(matrix), dtype=matrix.dtype))
            return stx.assume(stx.dense(matrix) + unit, stx.hermitian)
        adjoint = None if form == "forward action" else lambda y, m: m.conj().T @ y
        linear = stx.linear(
            lambda x, m: m @ x, matrix.shape, matrix.dtype, adjoint=adjoint, inputs=(matrix,)
        )
        return stx.assume(linear, stx.hermitian)

    return operand


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("entry", [10.0, 10j])
@pytest.mark.parametrize("method", ITERATIONS)
@pytest.mark.parametrize("form", ["sum", "action", "forward action"])
def test_iterative_projector_finds_a_skew_part_outside_its_subspace(
    form, method, entry, precision, verify
):
    dtype, _ = PRECISIONS[precision]
    matrix = np.zeros((4, 4), dtype=dtype if np.isreal(entry) else np.result_type(dtype, "F"))
    matrix[0, 0], matrix[0, 2] = 2 if form == "sum" else 3, entry
    start = np.eye(4, dtype=matrix.dtype)[:, :2]
    outcome = _outcome(
        _asserted(form),
        matrix,
        np.eye(4, dtype=matrix.dtype)[0],
        verify=verify,
        rank=1,
        separation=2.0,
        method=stx.methods.LOBPCG() if method == "lobpcg" else stx.methods.Arnoldi(),
        start=start,
    )
    _check_refused(outcome, Status.VIOLATED)


def test_iterative_projector_finds_a_skew_part_between_unselected_directions():
    matrix = np.diag([5.0, 1.0, 0.5, 1.0])
    matrix[1, 2] = 0.25
    a = stx.assume(stx.dense(matrix) + stx.diag(np.ones(4)), stx.hermitian)
    p = stx.linalg.spectral_projector(
        a, rank=1, method=stx.methods.LOBPCG(), start=np.eye(4)[:, [0, 3]], separation=4.0
    )
    assert np.all(stx.results(p @ np.ones(4)).status == Status.VIOLATED)


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("form", ["dense", "sum", "action", "forward action"])
def test_a_hermitian_operator_of_wide_range_is_accepted(form, precision, complex_input):
    """The entrywise checks allow the rounding of a valid operator at a converged start."""
    dtype, _ = PRECISIONS[precision]
    spectrum = np.array([1.0, 2.0, 2.0, 50.0, 60.0, 80.0, 2e3, 4e3])
    matrix, _, x, _, _ = _problem(complex_input, spectrum)
    target = np.complex64 if dtype == np.float32 and complex_input else matrix.dtype
    matrix, x = matrix.astype(target if complex_input else dtype), x[:, 0]
    x = x.astype(matrix.dtype)
    _, start = np.linalg.eigh(matrix)
    operand = _hermitian if form == "dense" else _asserted(form)
    shift = 1.0 if form == "sum" else 0.0
    expected = _dense(matrix.astype(complex), lambda w: w < 10) @ x
    iterative = dict(
        method=stx.methods.LOBPCG(rtol=1e-3 if dtype == np.float32 else 1e-8),
        start=start[:, :5],
        separation=20.0 + shift,
    )
    for options in ({}, iterative) if form in ("dense", "sum") else (iterative,):
        p = stx.linalg.spectral_projector(operand(matrix), rank=3, which="smallest", **options)
        result = stx.results(p @ x)
        assert np.all(result.status == Status.OK), result
        np.testing.assert_allclose(result.value, expected, atol=5e3 * np.finfo(dtype).eps)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("options", [dict(interval=(0.5, 1.5)), dict(interval=(1.0, 1.5))])
def test_cancelled_axis_eigenvalues_are_unresolved(options, complex_input, precision, verify):
    dtype, large = PRECISIONS[precision]
    swap = np.array([[0, -1j], [1j, 0]]) if complex_input else np.eye(2)[::-1]
    swap = swap.astype(np.result_type(dtype, np.complex64) if complex_input else dtype)
    unit = np.eye(2, dtype=swap.dtype)

    def operand(matrix):
        total = stx.kron_sum(_hermitian(matrix), _hermitian(-large * unit))
        return stx.assume(total + 2 * stx.identity(4, dtype=swap.dtype), stx.hermitian)

    vector = np.array([1, 0, -1, 0], dtype=swap.dtype)
    outcome = _outcome(
        operand, large * unit + swap, vector, direction=swap, verify=verify, **options
    )
    _check_refused(outcome, Status.UNRESOLVED)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_cancelled_terms_are_unresolved_for_every_realization(precision):
    """The gap is compared with the summed terms, also for a low-rank or iterative one."""
    dtype, large = PRECISIONS[precision]
    unit = np.eye(4, dtype=dtype)
    core = stx.dense(large * unit + unit[[1, 0, 3, 2]]) - stx.dense(large * unit)
    cancelled = stx.assume(core, stx.hermitian)
    # Rounding in the first entry of either term decides which eigenvalue is largest.
    one = np.diag(np.array([large, 0, 0, 0], dtype=dtype))
    rest = np.diag(np.array([0, 3, 1, 1], dtype=dtype))
    uncertain = stx.assume(stx.dense(one + rest) - stx.dense(one), stx.hermitian)
    thin = stx.dense(unit[:, :2]) @ stx.diag(np.full(2, large, dtype=dtype))
    thin = thin @ stx.dense(unit[:, :2].T) - stx.diag(np.full(4, large, dtype=dtype))
    iterative = dict(method=stx.methods.LOBPCG(), start=unit[:, 1:] + unit[:, :3], separation=0.0)
    for a, options in (
        (uncertain, dict(rank=1)),
        (cancelled, dict(rank=2)),
        (stx.assume(thin + stx.identity(4, dtype=dtype), stx.hermitian), dict(interval=(0.5, 2))),
        (cancelled, dict(iterative, rank=2)),
    ):
        p = stx.linalg.spectral_projector(a, **options)
        result = stx.results(p @ unit[1], limits=stx.Limits(max_dense_entries=4096))
        assert np.all(result.status != Status.OK), (options, result)
        assert np.all(np.isnan(result.value))


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("dtype, large", [(np.float32, 2e38), (np.float64, 1e308)])
@pytest.mark.parametrize("form", ["dense", "kronecker"])
def test_derivatives_where_the_gap_is_not_representable(form, dtype, large, complex_input, verify):
    """λ₂ - λ₁ = 2 S overflows, and dP = S / (2 S) does not."""
    swap = np.array([[0, -1j], [1j, 0]]) if complex_input else np.eye(2)[::-1]
    swap = swap.astype(np.result_type(dtype, np.complex64) if complex_input else dtype)
    matrix = np.diag([-large, large]).astype(swap.dtype)
    size = 4 if form == "kronecker" else 2
    first, second = np.eye(size, dtype=swap.dtype)[[0, size // 2]]
    target = second * swap[1, 0]

    def function(matrix):
        a = _hermitian(matrix)
        a = stx.kron(a, stx.identity(2, dtype=swap.dtype)) if form == "kronecker" else a
        p = stx.linalg.spectral_projector(a, rank=size // 2)
        return stx.compute(p @ first, verify_residuals=verify)

    value, tangent = jax.jvp(function, (jnp.asarray(matrix),), (jnp.asarray(large * swap),))
    np.testing.assert_allclose(value, 0 * first, atol=0)
    np.testing.assert_allclose(tangent, target / 2, rtol=1e-6)
    _, pullback = jax.vjp(function, jnp.asarray(matrix))
    (gradient,) = pullback(jnp.asarray(large * second))
    # ⟨S e₁, dP e₀⟩ = S dA₁₀ / (2 S) for a Hermitian direction.
    paired = np.sum(np.asarray(gradient) * swap)
    np.testing.assert_allclose(paired, swap[1, 0] / 2, rtol=1e-6)
    assert np.all(np.isfinite(gradient))


@pytest.mark.parametrize("dtype, large", [(np.float32, 1e18), (np.float64, 1e153)])
def test_iterative_derivatives_at_a_large_scale(dtype, large):
    matrix = np.diag(np.array([-1, -0.5, 1], dtype=dtype)) * dtype(large)
    direction = dtype(large) * (np.eye(3, dtype=dtype)[::-1])
    start = np.array([[1, 0.1], [0.2, 1], [1, 1]], dtype=dtype)

    def function(matrix):
        p = stx.linalg.spectral_projector(
            _hermitian(matrix), rank=1, method=stx.methods.LOBPCG(), start=start, separation=0.0
        )
        return stx.compute(p @ np.eye(3, dtype=dtype)[0])

    value, tangent = jax.jvp(function, (jnp.asarray(matrix),), (jnp.asarray(direction),))
    tolerance = 1e-4 if dtype == np.float32 else 1e-6
    np.testing.assert_allclose(value, np.zeros(3), atol=tolerance)
    np.testing.assert_allclose(tangent, [0, 0, 0.5], atol=tolerance)


WIDE = [(np.float32, 2.0**120), (np.float64, 2.0**1016)]


def _wide_problem(form, dtype, large, complex_input, verify, jit):
    """A = diag(0, X / 4096, X, X), whose quotient -4096 / X meets a vector of order X.

    The direction S couples the first two axes. The projector selects the first one.
    """
    dtype = np.result_type(dtype, np.complex64) if complex_input else np.dtype(dtype)
    phase = dtype.type(1j if complex_input else 1)
    matrix = np.diag([0, large / 4096, large, large]).astype(dtype)
    swap = np.zeros((4, 4), dtype=dtype)
    swap[1, 0], swap[0, 1] = phase, np.conj(phase)
    copies = 2 if form == "kronecker" else 1
    options = dict(rank=copies, which="smallest")
    if form in ITERATIONS:
        method = stx.methods.LOBPCG() if form == "lobpcg" else stx.methods.Arnoldi()
        start = np.eye(4, dtype=dtype)[:, :2]
        options.update(method=method, start=start, separation=large / 8192)

    def projector(matrix):
        a = _hermitian(matrix)
        a = stx.kron(a, stx.identity(2, dtype=dtype)) if form == "kronecker" else a
        return stx.linalg.spectral_projector(a, **options)

    def function(matrix, vector):
        return stx.compute(projector(matrix) @ vector, verify_residuals=verify)

    first, second = np.eye(4 * copies, dtype=dtype)[[0, copies]]
    wrap = jax.jit if jit else lambda f: f
    return projector, function, wrap, matrix, swap, first, second, phase


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("dtype, large", WIDE)
@pytest.mark.parametrize("form", ["dense", "kronecker", *ITERATIONS])
def test_action_derivatives_combine_the_scales_of_gap_direction_and_vector(
    form, dtype, large, complex_input, verify, jit
):
    """dP x = -(4096 / X) S x, although S / X or x / X alone is not representable."""
    _, function, wrap, matrix, swap, first, second, phase = _wide_problem(
        form, dtype, large, complex_input, verify, jit
    )
    for size in (large, large / 4096):
        ratio, x = size / large, jnp.asarray(size * first)

        @wrap
        def forward(direction, x=x):
            point = jnp.asarray(matrix)
            return jax.jvp(lambda m: function(m, x), (point,), (direction,))[1]

        @wrap
        def backward(weight, x=x):
            return jax.vjp(lambda m: function(m, x), jnp.asarray(matrix))[1](weight)[0]

        tangent = forward(jnp.asarray(swap / 4096))
        np.testing.assert_allclose(tangent, -ratio * phase * second, rtol=1e-5, atol=0)
        gradient = np.asarray(backward(jnp.asarray(np.conj(phase) * second)))
        assert np.all(np.isfinite(gradient))
        np.testing.assert_allclose(np.sum(gradient * swap), -4096 * ratio, rtol=1e-5)


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("dtype, large", WIDE)
@pytest.mark.parametrize("form", ["dense", *ITERATIONS])
def test_trace_derivatives_combine_the_scales_of_gap_direction_and_factor(
    form, dtype, large, complex_input
):
    """d tr(P B) = -(4096 / X) tr(S B) on the first two axes, with B = X S."""
    projector, _, _, matrix, swap, _, _, _ = _wide_problem(
        form, dtype, large, complex_input, True, False
    )

    def function(matrix):
        return stx.compute(stx.trace(projector(matrix) @ stx.dense(large * swap))).real

    point = jnp.asarray(matrix)
    _, tangent = jax.jvp(function, (point,), (jnp.asarray(swap / 4096),))
    np.testing.assert_allclose(tangent, -2, rtol=1e-5)
    gradient = np.asarray(jax.grad(function)(point))
    assert np.all(np.isfinite(gradient))
    np.testing.assert_allclose(np.sum(gradient * swap), -2 * 4096, rtol=1e-5)


@pytest.mark.parametrize("dtype, large", WIDE)
def test_low_rank_derivatives_combine_the_scales_of_factor_and_vector(dtype, large):
    """The complement of the range meets the same products of scales."""
    values = np.array([large / 4096, large], dtype=dtype)
    factor = np.eye(3, dtype=dtype)[:, 1:]
    first, second = np.eye(3, dtype=dtype)[:2]
    direction = np.outer(first, [1, 0]).astype(dtype)

    def function(factor):
        product = stx.dense(factor) @ stx.diag(values) @ stx.dense(factor.T)
        p = stx.linalg.spectral_projector(
            stx.assume(product, stx.hermitian), interval=(large / 8192, large / 2)
        )
        return stx.compute(p @ (large * first))

    point = jnp.asarray(factor)
    # A direction δ in the factor moves the selected eigenvector to e₁ + δ e₀.
    _, tangent = jax.jvp(function, (point,), (jnp.asarray(direction / large),))
    np.testing.assert_allclose(tangent, second, rtol=1e-5)
    (gradient,) = jax.vjp(function, point)[1](jnp.asarray(second / large))
    np.testing.assert_allclose(np.sum(gradient * direction), 1, rtol=1e-5)


def test_a_zero_vector_or_direction_has_zero_derivatives_at_every_scale():
    for form in ("dense", "kronecker", *ITERATIONS):
        _, function, _, matrix, swap, first, second, _ = _wide_problem(
            form, *WIDE[1], False, True, False
        )
        point = jnp.asarray(matrix)
        for x, direction in ((0 * first, swap), (first, 0 * swap)):
            _, tangent = jax.jvp(
                lambda m, x=x: function(m, jnp.asarray(x)), (point,), (jnp.asarray(direction),)
            )
            np.testing.assert_array_equal(tangent, 0 * first)
        for x, weight in ((0 * first, second), (first, 0 * second)):
            _, pullback = jax.vjp(lambda m, x=x: function(m, jnp.asarray(x)), point)
            np.testing.assert_array_equal(pullback(jnp.asarray(weight))[0], 0 * matrix)


@pytest.mark.parametrize("form", ["dense", *ITERATIONS])
def test_derivatives_of_an_empty_block_are_empty(form):
    _, function, _, matrix, swap, *_ = _wide_problem(form, np.float64, 4096.0, False, True, False)
    empty, point = jnp.zeros((4, 0)), jnp.asarray(matrix)
    value, tangent = jax.jvp(lambda m: function(m, empty), (point,), (jnp.asarray(swap),))
    assert value.shape == tangent.shape == (4, 0)
    (gradient,) = jax.vjp(lambda m: function(m, empty), point)[1](empty)
    np.testing.assert_array_equal(gradient, 0 * matrix)


def _probe_blind_matrix(dtype):
    """A skew part orthogonal to the fixed vector that tests a map without an adjoint."""
    probe = np.cos(np.arange(4.0) ** 2)
    probe = probe + np.sign(probe)
    matrix = np.zeros((4, 4), dtype=dtype)
    matrix[0] = [3.0, 0.0, probe[3], -probe[2]]
    return matrix


def _premises(query, **options):
    """The status of an answer, and whether its symmetry is verified or relied on."""
    plan = stx.plan(query, **options)
    reported = (plan.verified, plan.relied_on)
    return (
        np.max(stx.results(query, **options).status),
        *(stx.hermitian in {promise for _, promise in pairs} for pairs in reported),
    )


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("readout", ["apply", "trace", "product"])
@pytest.mark.parametrize("method", [None, *ITERATIONS])
def test_a_forward_only_map_never_verifies_its_symmetry(method, readout, dtype, verify):
    """One fixed vector can miss a skew part, so an answer relies on the declaration."""
    matrix = _probe_blind_matrix(dtype)
    options = {}
    if method:
        method = stx.methods.LOBPCG() if method == "lobpcg" else stx.methods.Arnoldi()
        start = np.eye(4, dtype=dtype)[:, :2]
        options = dict(method=method, start=start, separation=2)
    for stored in (matrix, np.diag(np.diagonal(matrix))):
        a = stx.linear(lambda v, stored=stored: stored @ v, shape=(4, 4), dtype=dtype)
        p = stx.linalg.spectral_projector(stx.assume(a, stx.hermitian), rank=1, **options)
        query = {
            "apply": lambda p=p: p @ np.ones(4, dtype=dtype),
            "trace": lambda p=p: stx.trace(p),
            "product": lambda p=p: stx.trace(p @ stx.dense(matrix)),
        }[readout]()
        limits = stx.Limits(max_dense_entries=4096)
        status, verified, relied = _premises(query, verify_residuals=verify, limits=limits)
        assert not verified
        assert relied
        assert status == Status.OK or stored is matrix


@pytest.mark.parametrize("method", ITERATIONS)
def test_products_on_a_subspace_rely_on_the_declared_symmetry(method):
    """Only a comparison of all stored entries verifies the symmetry for an iteration."""
    matrix = np.diag([3.0, 1.0, 0.0, 0.5])
    linear = stx.linear(
        lambda v: matrix @ v, shape=(4, 4), dtype=np.float64, adjoint=lambda v: matrix @ v
    )
    method = stx.methods.LOBPCG() if method == "lobpcg" else stx.methods.Arnoldi()
    for a, stored in ((linear, False), (stx.dense(matrix), True)):
        p = stx.linalg.spectral_projector(
            stx.assume(a, stx.hermitian),
            rank=1,
            separation=2,
            start=np.eye(4)[:, :2],
            method=method,
        )
        assert _premises(p @ np.ones(4)) == (Status.OK, stored, not stored)


def test_a_low_rank_projector_needs_the_adjoint_of_each_factor():
    basis, matrix = np.eye(8)[:, :4], np.diag([3.0, 1.0, 0.0, 0.5])

    def query(**adjoint):
        middle = stx.linear(lambda v: matrix @ v, shape=(4, 4), dtype=np.float64, **adjoint)
        product = stx.dense(basis) @ middle @ stx.dense(basis.T)
        return stx.linalg.spectral_projector(stx.assume(product, stx.hermitian), rank=1) @ np.ones(
            8
        )

    with pytest.raises(stx.Unsupported, match="Supply adjoint"):
        stx.compute(query())
    assert _premises(query(adjoint=lambda v: matrix @ v)) == (Status.OK, True, False)


MIXED_FORMS = ["dense", "kronecker", *ITERATIONS]


def _mixed_problem(form, dtype, complex_input, verify):
    """A = diag(0, 1, 2, 2) with its smallest eigenvalue selected, so dP e₀ = -D₁₀ e₁."""
    dtype = np.result_type(dtype, np.complex64) if complex_input else np.dtype(dtype)
    phase = dtype.type(1j if complex_input else 1)
    matrix = np.diag([0, 1, 2, 2]).astype(dtype)
    swap = np.zeros((4, 4), dtype=dtype)
    swap[1, 0], swap[0, 1] = phase, np.conj(phase)
    options = dict(rank=1, which="smallest")
    if form in ITERATIONS:
        method = stx.methods.LOBPCG() if form == "lobpcg" else stx.methods.Arnoldi()
        options.update(method=method, start=np.eye(4, dtype=dtype)[:, :2], separation=0.5)

    def function(matrix, vectors):
        a = _hermitian(matrix)
        a = stx.kron(a, stx.identity(1, dtype=dtype)) if form == "kronecker" else a
        p = stx.linalg.spectral_projector(a, **options)
        return stx.compute(p @ vectors, verify_residuals=verify)

    return function, jnp.asarray(matrix), swap, np.eye(4, dtype=dtype), phase


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("dtype, large", WIDE)
@pytest.mark.parametrize("form", MIXED_FORMS)
def test_a_large_component_keeps_the_derivative_from_a_small_one(
    form, dtype, large, complex_input, verify, jit
):
    """x = 2⁻²⁰ e₀ + X e₂ and D = 2²⁰ S give dP x = -S e₀ without a term in X."""
    function, point, swap, unit, phase = _mixed_problem(form, dtype, complex_input, verify)
    wrap = jax.jit if jit else lambda f: f
    x = jnp.asarray(unit[0] * 2.0**-20 + unit[2] * large, dtype=unit.dtype)
    direction = jnp.asarray(swap * 2**20)
    tangent = wrap(lambda d: jax.jvp(lambda m: function(m, x), (point,), (d,))[1])(direction)
    np.testing.assert_allclose(tangent, -phase * unit[1], rtol=1e-5)
    pullback = wrap(lambda w: jax.vjp(lambda m: function(m, x), point)[1](w)[0])
    gradient = np.asarray(pullback(jnp.asarray(np.conj(phase) * unit[1])))
    assert np.all(np.isfinite(gradient))
    np.testing.assert_allclose(np.sum(gradient * swap) * 2.0**20, -1, rtol=1e-5)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("dtype, large", WIDE)
@pytest.mark.parametrize("form", MIXED_FORMS)
def test_columns_of_a_block_do_not_share_a_scale(form, dtype, large, complex_input, verify, jit):
    """The columns e₀ and X e₂ have the derivatives -D e₀ and 0, as they have alone."""
    function, point, swap, unit, phase = _mixed_problem(form, dtype, complex_input, verify)
    wrap = jax.jit if jit else lambda f: f
    x = jnp.asarray(np.stack((unit[0], unit[2] * large), axis=1), dtype=unit.dtype)
    direction = jnp.asarray(swap * 2**30)
    tangent = wrap(lambda d: jax.jvp(lambda m: function(m, x), (point,), (d,))[1])(direction)
    expected = np.stack((-phase * 2**30 * unit[1], 0 * unit[1]), axis=1)
    np.testing.assert_allclose(tangent, expected, rtol=1e-5)
    pullback = wrap(lambda w: jax.vjp(lambda m: function(m, x), point)[1](w)[0])
    for other in (0, 2.0**30):
        weight = np.stack((np.conj(phase) * unit[1], other * unit[3]), axis=1)
        gradient = np.asarray(pullback(jnp.asarray(weight, dtype=unit.dtype)))
        assert np.all(np.isfinite(gradient))
        np.testing.assert_allclose(np.sum(gradient * swap), -1, rtol=1e-5)


@pytest.mark.parametrize("dtype, large", WIDE)
@pytest.mark.parametrize("form", ["dense", *ITERATIONS])
def test_scalar_readouts_keep_the_derivative_from_a_small_term(form, dtype, large):
    """xᴴ dP x and tr(dP x yᴴ) pair a small component of x with an entry of order one."""
    _, point, swap, unit, _ = _mixed_problem(form, dtype, False, True)
    small, big = unit[0] * 2.0**-20 + unit[1], unit[3] * np.sqrt(large)
    # An iteration bounds the error of each column in norm, so it gets separate columns.
    block = np.stack((small + big, 0 * big) if form == "dense" else (small, big), axis=1)
    x, outer = jnp.asarray(block), jnp.asarray(np.outer(small + big, unit[1]))
    direction = jnp.asarray(swap * 2**20)
    options = {}
    if form in ITERATIONS:
        method = stx.methods.LOBPCG() if form == "lobpcg" else stx.methods.Arnoldi()
        options = dict(method=method, start=unit[:, :2], separation=0.5)

    def projector(matrix):
        return stx.linalg.spectral_projector(
            _hermitian(matrix), rank=1, which="smallest", **options
        )

    def forms(matrix):
        return jnp.sum(stx.compute(stx.quadratic_form(projector(matrix), x)))

    def trace(matrix):
        return stx.compute(stx.trace(projector(matrix) @ stx.dense(outer)))

    for readout, expected in ((forms, -2), (trace, -1)):
        _, tangent = jax.jvp(readout, (point,), (direction,))
        np.testing.assert_allclose(tangent, expected, rtol=1e-5)
        gradient = np.asarray(jax.grad(readout)(point))
        np.testing.assert_allclose(np.sum(gradient * np.asarray(direction)), expected, rtol=1e-5)


def _exact_derivatives(values, direction, x, weight):
    """(dP x, the symmetric gradient of Σ w dP x) in rational arithmetic, for a diagonal A."""

    def rational(array):
        return np.vectorize(lambda entry: Fraction(float(entry)), otypes=[object])(array)

    values, direction, x, weight = map(rational, (values, direction, x, weight))
    n, quotients = len(values), np.full((len(values),) * 2, Fraction(0), dtype=object)
    for i in range(n // 2, n):
        for j in range(n // 2):
            quotients[i, j] = quotients[j, i] = 1 / (values[i] - values[j])
    return (quotients * direction) @ x, quotients * (weight @ x.T + x @ weight.T)


@pytest.mark.parametrize("columns", [3, 2**18 + 1])
@pytest.mark.parametrize("dtype, limit", [(np.float32, 110), (np.float64, 1000)])
def test_every_term_of_a_derivative_keeps_its_own_scale(dtype, limit, columns):
    """Exact rational sums check random scales in each entry of D, x and the cotangent.

    The wide block has too many terms to scale them one by one.
    """
    rng = np.random.default_rng(3)
    values = np.array([0.0, 1.0, 4.0, 5.0], dtype=dtype)

    def random(shape, highest):
        entries = np.ldexp(rng.uniform(1, 2, shape), rng.integers(-limit, highest, shape))
        return (entries * (rng.random(shape) < 0.6)).astype(dtype)

    def check(found, exact):
        resolved = np.abs(exact) > Fraction(float(np.finfo(dtype).tiny)) * 64
        assert np.all(np.isfinite(found))
        ratios = np.asarray(found)[resolved].astype(object)
        for entry, reference in zip(ratios, exact[resolved], strict=True):
            assert abs(Fraction(float(entry)) / reference - 1) < 1e-5
        return np.sum(resolved)

    compared = 0
    for trial in range(8):
        # One factor of each product is at most one, so that every answer is representable.
        highest = (limit, 0) if trial % 2 else (0, limit)
        direction = np.triu(random((4, 4), highest[0]), 1)
        direction = direction + direction.T
        x, weight = random((4, 3), highest[1]), random((4, 3), highest[0])
        padding = ((0, 0), (0, columns - 3))
        block = jnp.asarray(np.pad(x, padding))

        @jax.jit
        def function(matrix, block=block):
            p = stx.linalg.spectral_projector(_hermitian(matrix), rank=2)
            return stx.compute(p @ block)

        point = jnp.asarray(np.diag(values))
        _, tangent = jax.jvp(function, (point,), (jnp.asarray(direction),))
        _, pullback = jax.vjp(function, point)
        (gradient,) = pullback(jnp.asarray(np.pad(weight, padding)))
        change, pairing = _exact_derivatives(values, direction, x, weight)
        compared += check(np.asarray(tangent)[:, :3], change)
        compared += check(np.asarray(gradient + gradient.T), pairing)
    assert compared > 50


# The exponents of the least normal number and of one near overflow.
EXTREME = [(np.float32, -126, 120), (np.float64, -1022, 1016)]


def _component_pairing(gradient, direction):
    """Re Σ G D by components, so that a large one does not remove a small one."""
    gradient = np.asarray(gradient)
    assert np.all(np.isfinite(gradient))
    return np.sum(gradient.real * direction.real) - np.sum(gradient.imag * direction.imag)


def _derivative_maps(function, point, jit):
    """The tangent at (dA, X) and the gradient at (cotangent, X)."""
    wrap = jax.jit if jit else lambda f: f
    return (
        wrap(lambda d, x: jax.jvp(lambda m: function(m, x), (point,), (d,))[1]),
        wrap(lambda w, x: jax.vjp(lambda m: function(m, x), point)[1](w)[0]),
    )


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("dtype, tiny, large", EXTREME)
@pytest.mark.parametrize("form", MIXED_FORMS)
@pytest.mark.parametrize("case", ["small direction", "least normal entry", "large gradient"])
def test_derivatives_use_the_whole_range_of_each_factor(
    case, form, dtype, tiny, large, complex_input, jit
):
    """dP x = -D₁₀ x₀ e₁ wherever it is representable, and so is the gradient."""
    function, point, swap, unit, phase = _mixed_problem(form, dtype, complex_input, True)
    forward, reverse = _derivative_maps(function, point, jit)
    two = dtype(2)
    if case == "small direction":
        tangent = forward(jnp.asarray(swap * two ** (tiny + 1)), jnp.asarray(unit[0] * two**large))
        np.testing.assert_allclose(tangent, -phase * unit[1] / 32, rtol=1e-5)
    elif case == "least normal entry":
        x = jnp.asarray(unit[0] * two**tiny + unit[2] * two**-tiny)
        tangent = forward(jnp.asarray(swap * two**large), x)
        np.testing.assert_allclose(tangent, -phase * unit[1] / 64, rtol=1e-5)
        gradient = reverse(jnp.asarray(np.conj(phase) * unit[1] * two**large), x)
        np.testing.assert_allclose(_component_pairing(gradient, swap), -1 / 64, rtol=1e-5)
    else:
        # The gradient -128 X is one factor of two from overflow.
        weight = jnp.asarray(np.conj(phase) * unit[1] * 128)
        gradient = reverse(weight, jnp.asarray(unit[0] * two**large))
        paired = _component_pairing(gradient / 128, swap)
        np.testing.assert_allclose(paired, -(two**large), rtol=1e-5)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("dtype, large", WIDE)
@pytest.mark.parametrize("form", MIXED_FORMS)
@pytest.mark.parametrize("case", ["vector", "direction", "cotangent"])
def test_real_and_imaginary_parts_do_not_share_a_scale(case, form, dtype, large, jit):
    """The entry z = 2⁻²⁰ + i X of one factor has a derivative with the same two scales."""
    function, point, swap, unit, _ = _mixed_problem(form, dtype, True, True)
    forward, reverse = _derivative_maps(function, point, jit)
    small = 2.0**-20
    mixed, e1 = np.asarray(complex(small, large), dtype=unit.dtype), unit[1].real

    def check_tangent(direction, x, real, imag):
        tangent = np.asarray(forward(jnp.asarray(direction), jnp.asarray(x)))
        np.testing.assert_allclose(tangent.real, real * e1, rtol=1e-5)
        np.testing.assert_allclose(tangent.imag, imag * e1, rtol=1e-5)

    def check_gradient(weight, x, direction, expected):
        weight = jnp.asarray(weight * unit[1], dtype=unit.dtype)
        gradient = reverse(weight, jnp.asarray(x))
        np.testing.assert_allclose(_component_pairing(gradient, direction), expected, rtol=1e-5)

    if case == "vector":
        # dP x = -i z e₁, and the two cotangents read its imaginary and its real part.
        check_tangent(swap, mixed * unit[0], large, -small)
        check_gradient(-1j, mixed * unit[0], swap, -small)
        check_gradient(1, mixed * unit[0], swap, large)
    elif case == "direction":
        direction = np.zeros((4, 4), dtype=unit.dtype)
        direction[1, 0], direction[0, 1] = mixed, np.conj(mixed)
        check_tangent(direction, unit[0], -small, -large)
    else:
        check_gradient(mixed, unit[0], swap, large)
        check_gradient(mixed, unit[0], np.abs(swap).astype(unit.dtype), -small)


# The terms of a product are formed at once for the first width, and in parts for the second.
WIDE_COLUMNS = [2**12, 2**18 + 1]


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize(
    "dtype, gap, large, small", [(np.float32, 12, 120, -100), (np.float64, 40, 995, -900)]
)
@pytest.mark.parametrize("columns", WIDE_COLUMNS)
@pytest.mark.parametrize("case", ["tangent", "gradient", "overflow"])
def test_columns_of_a_wide_block_do_not_share_a_range(
    case, columns, dtype, gap, large, small, complex_input, jit
):
    """dA₀₁ / (λ₀ - λ₁) overflows, and only the first column of X reads it.

    With A = diag(0, 2⁻ᵍ, 1, 1), dA₀₁ = L and dA₀₂ = 1, the first row of dP [s e₁, e₂] is
    [-2ᵍ L s, -1].
    """
    dtype = np.result_type(dtype, np.complex64) if complex_input else np.dtype(dtype)
    two = np.finfo(dtype).dtype.type(2)
    phase = dtype.type(1j if complex_input else 1)
    point = jnp.asarray(np.diag([0, two**-gap, 1, 1]).astype(dtype))

    def function(matrix, vectors):
        p = stx.linalg.spectral_projector(_hermitian(matrix), rank=1, which="smallest")
        return stx.compute(p @ vectors)

    def coupling(first, second):
        value = np.zeros((4, 4), dtype=dtype)
        value[0, 1:3] = first * phase, second * phase
        return value + value.conj().T

    def block(entries):
        value = np.zeros((4, columns), dtype=dtype)
        for index, entry in entries.items():
            value[index] = entry
        return jnp.asarray(value)

    forward, reverse = _derivative_maps(function, point, jit)
    direction, answer = jnp.asarray(coupling(two**large, 1)), -(two ** (gap + large + small))
    x = block({(1, 0): two**small, (2, 1): 1})
    expected = np.zeros((4, columns), dtype=dtype)
    expected[0, :2] = answer * phase, -phase
    if case == "tangent":
        np.testing.assert_allclose(forward(direction, x), expected, rtol=1e-5)
    elif case == "gradient":
        weight = block({(0, 0): two**large * np.conj(phase), (0, 1): np.conj(phase)})
        gradient = reverse(weight, x)
        for entries, pairing in (((1, 0), answer), ((0, 1), -1)):
            paired = _component_pairing(gradient, coupling(*entries))
            np.testing.assert_allclose(paired, pairing, rtol=1e-5)
    else:
        # Column by column, a derivative that overflows leaves the others alone.
        tangent = np.asarray(forward(direction, block({(1, 0): 1, (2, 1): 1})))
        assert not np.isfinite(tangent[0, 0])
        np.testing.assert_allclose(tangent[:, 1:], expected[:, 1:], rtol=1e-5)


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("form", MIXED_FORMS)
def test_a_wide_block_has_the_derivatives_of_its_columns(form, complex_input):
    """Ordinary numbers use one matrix product, also for a batch of directions."""
    function, point, _, unit, _ = _mixed_problem(form, np.float64, complex_input, True)
    rng, dtype, copies = np.random.default_rng(7), unit.dtype, 2**11
    direction = _normal(rng, (2, 4, 4), complex_input).astype(dtype)
    direction = jnp.asarray(direction + direction.conj().transpose(0, 2, 1))
    x, weight = (_normal(rng, (4, 3), complex_input).astype(dtype) for _ in range(2))
    forward, reverse = _derivative_maps(function, point, False)
    narrow = jax.vmap(forward, (0, None))(direction, jnp.asarray(x))
    # A column of the block is a multiple of a column that is differentiated alone.
    scale = np.repeat(np.linspace(1, 2, copies), 3)
    wide = jax.vmap(forward, (0, None))(direction, jnp.asarray(np.tile(x, copies) * scale))
    np.testing.assert_allclose(wide, np.tile(narrow, copies) * scale, rtol=1e-9, atol=1e-9)
    gradient = reverse(
        jnp.asarray(np.tile(weight, copies) / scale), jnp.asarray(np.tile(x, copies) * scale)
    )
    expected = copies * np.asarray(reverse(jnp.asarray(weight), jnp.asarray(x)))
    np.testing.assert_allclose(gradient, expected, rtol=1e-9, atol=1e-6)


def _coupled(like, first, second):
    """A Hermitian direction with D₀₂ = first and D₀₁ = second."""
    value = np.zeros((4, 4), dtype=like.dtype)
    value[0, 2], value[0, 1] = first, second
    return value + value.conj().T


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("dtype, tiny, large", EXTREME)
@pytest.mark.parametrize("form", MIXED_FORMS)
def test_an_oblique_eigenbasis_keeps_the_least_normal_numbers(
    form, dtype, tiny, large, swapped, complex_input, jit
):
    """An entry times 1/√2 leaves the normal range before the other factor returns it.

    With A = [[½, -½], [-½, ½]] ⊕ 2 I and the eigenvalue zero selected, D₂₀ = s and x = t e₀
    give dP x = -s t e₂ / 4.
    """
    dtype = np.result_type(dtype, np.complex64) if complex_input else np.dtype(dtype)
    two, phase = np.finfo(dtype).dtype.type(2), dtype.type(1j if complex_input else 1)
    matrix = np.diag([0.5, 0.5, 2, 2]).astype(dtype)
    matrix[0, 1] = matrix[1, 0] = -0.5
    options = dict(rank=1, which="smallest")
    if form in ITERATIONS:
        start = np.zeros((4, 2), dtype=dtype)
        start[:2] = np.array([[1, 1], [1, -1]]) / np.sqrt(two)
        method = stx.methods.LOBPCG() if form == "lobpcg" else stx.methods.Arnoldi()
        options.update(method=method, start=start, separation=0.5)

    def function(matrix, vectors):
        a = _hermitian(matrix)
        a = stx.kron(a, stx.identity(1, dtype=dtype)) if form == "kronecker" else a
        return stx.compute(stx.linalg.spectral_projector(a, **options) @ vectors)

    forward, reverse = _derivative_maps(function, jnp.asarray(matrix), jit)
    unit, swap = np.eye(4, dtype=dtype), _coupled(matrix, np.conj(phase), 0)
    first, second = (two**large, two**tiny) if swapped else (two**tiny, two**large)
    x = jnp.asarray(unit[0] * second)
    tangent = forward(jnp.asarray(swap * first), x)
    np.testing.assert_allclose(tangent, -phase * unit[2] / 256, rtol=1e-5)
    gradient = reverse(jnp.asarray(np.conj(phase) * unit[2] * first), x)
    np.testing.assert_allclose(_component_pairing(gradient, swap), -1 / 256, rtol=1e-5)


def _check_scaled_operator(form, dtype, powers, rank, complex_input, jit, verify):
    """Both blocks of dP for A = S ([[½, -½], [-½, ½]] ⊕ 2 I) and D₂₀ = s phase.

    One selected eigenvalue gives dP x = -s t e₂ / 4S for x = t e₀, and two give three times
    as much.
    """
    size, first, second = powers
    dtype = np.result_type(dtype, np.complex64) if complex_input else np.dtype(dtype)
    two, phase = np.finfo(dtype).dtype.type(2), dtype.type(1j if complex_input else 1)
    matrix = np.diag([0.5, 0.5, 2, 2]).astype(dtype)
    matrix[0, 1] = matrix[1, 0] = -0.5
    options = dict(rank=rank, which="smallest")
    if form.split()[-1] in ITERATIONS:
        start = np.zeros((4, 2), dtype=dtype)
        start[:2] = np.array([[1, 1], [1, -1]]) / np.sqrt(two)
        method = stx.methods.LOBPCG() if form.endswith("lobpcg") else stx.methods.Arnoldi()
        options.update(method=method, start=start, separation=float(two ** (size - 1)))

    def function(matrix, vectors):
        a = _hermitian(matrix)
        a = stx.kron(a, stx.identity(1, dtype=dtype)) if "kronecker" in form else a
        p = stx.linalg.spectral_projector(a, **options)
        return stx.compute(p @ vectors, verify_residuals=verify)

    forward, reverse = _derivative_maps(function, jnp.asarray(matrix * two**size), jit)
    unit, swap = np.eye(4, dtype=dtype), _coupled(matrix, np.conj(phase), 0)
    answer = -(2 * rank - 1) * two ** (first + second - size - 2)
    for row, column, turn in ((2, 0, phase), (0, 2, np.conj(phase))):
        x = jnp.asarray(unit[column] * two**second)
        tangent = np.asarray(forward(jnp.asarray(swap * two**first), x))
        np.testing.assert_allclose(tangent[row] / answer, turn, rtol=1e-5)
        gradient = reverse(jnp.asarray(np.conj(turn) * unit[row] * two**first), x)
        np.testing.assert_allclose(_component_pairing(gradient, swap) / answer, 1, rtol=1e-5)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize(
    "dtype, powers",
    [
        (np.float32, (70, -126, 120)),
        (np.float32, (-70, 60, -126)),
        (np.float64, (530, -1022, 1016)),
        (np.float64, (-530, 500, -1022)),
    ],
)
def test_the_size_of_a_dense_operator_does_not_hide_its_variation(
    dtype, powers, complex_input, jit, verify
):
    """A large A has no part in the product of dA with the eigenbasis."""
    _check_scaled_operator("dense", dtype, powers, 1, complex_input, jit, verify)


@pytest.mark.parametrize(
    "dtype, powers", [(np.float32, (70, -126, 120)), (np.float64, (530, -1022, 1016))]
)
@pytest.mark.parametrize(
    "form, rank", [("kronecker", 2), ("kronecker lobpcg", 1), ("kronecker arnoldi", 1)]
)
def test_the_size_of_a_composite_operator_does_not_hide_its_variation(form, rank, dtype, powers):
    """The other factors of a composite A multiply the basis together with dA."""
    _check_scaled_operator(form, dtype, powers, rank, False, False, True)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize(
    "dtype, powers", [(np.float32, (120, -126, 126)), (np.float64, (1016, -1022, 1022))]
)
def test_a_kronecker_operator_near_overflow_keeps_its_least_normal_variation(
    dtype, powers, rank, jit, verify
):
    """A leaves no room for a larger basis, so the scale belongs to dA."""
    _check_scaled_operator("kronecker", dtype, powers, rank, False, jit, verify)


@pytest.mark.parametrize(
    "dtype, powers", [(np.float32, (122, -126, 126)), (np.float64, (1018, -1022, 1022))]
)
@pytest.mark.parametrize("form", ["kronecker lobpcg", "kronecker arnoldi"])
def test_an_iteration_near_overflow_keeps_the_least_normal_variation(form, dtype, powers):
    _check_scaled_operator(form, dtype, powers, 1, False, True, False)


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize(
    "dtype, powers", [(np.float32, (125, -126, 126)), (np.float64, (1021, -1022, 1022))]
)
@pytest.mark.parametrize("form", ["dense", "kronecker"])
def test_terms_below_the_normal_range_add_to_a_normal_derivative(
    form, dtype, powers, complex_input
):
    """With the least normal number t, two eigenvectors contribute -t / 2 and -t."""
    _check_scaled_operator(form, dtype, powers, 2, complex_input, True, True)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize(
    "dtype, gap, large, small", [(np.float32, 12, 120, -100), (np.float64, 40, 995, -900)]
)
@pytest.mark.parametrize("form", ITERATIONS)
def test_an_iteration_resolves_a_small_entry_beside_a_large_one(
    form, dtype, gap, large, small, complex_input, jit
):
    """One right-hand side has the entries L and 1, and an iteration bounds its error in norm.

    With A = diag(0, 2⁻ᵍ, 1, 1), dA₀₁ = L and dA₀₂ = 1, the first row of dP [s e₁, e₂, 0] is
    [-2ᵍ L s, -1, 0].
    """
    dtype = np.result_type(dtype, np.complex64) if complex_input else np.dtype(dtype)
    two, phase = np.finfo(dtype).dtype.type(2), dtype.type(1j if complex_input else 1)
    unit = np.eye(4, dtype=dtype)
    method = stx.methods.LOBPCG() if form == "lobpcg" else stx.methods.Arnoldi()
    options = dict(method=method, start=unit[:, :2], separation=float(two ** -(gap + 1)))

    def function(matrix, vectors):
        p = stx.linalg.spectral_projector(_hermitian(matrix), rank=1, which="smallest", **options)
        return stx.compute(p @ vectors)

    point = jnp.asarray(np.diag([0, two**-gap, 1, 1]).astype(dtype))
    forward, reverse = _derivative_maps(function, point, jit)
    answer = -(two ** (gap + large + small))
    x = jnp.asarray(np.stack((unit[1] * two**small, unit[2], 0 * unit[0]), axis=1))
    tangent = np.asarray(forward(jnp.asarray(_coupled(unit, phase, two**large * phase)), x))
    np.testing.assert_allclose(tangent[0], np.array([answer, -1, 0]) * phase, rtol=1e-5)
    weight = np.zeros((4, 3), dtype=dtype)
    weight[0, :2] = two**large * np.conj(phase), np.conj(phase)
    gradient = reverse(jnp.asarray(weight), x)
    for entries, expected in (((0, phase), answer), ((phase, 0), -1)):
        paired = _component_pairing(gradient, _coupled(unit, *entries))
        np.testing.assert_allclose(paired, expected, rtol=1e-5)


@pytest.mark.torch
@pytest.mark.parametrize("columns", [3, 1024, 1025, 4097])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("form", ["dense", "kronecker"])
def test_torch_backward_of_a_complex_block_does_not_depend_on_its_width(form, dtype, columns):
    """dP e₀ = -D₁₀ e₁, with the cotangent i e₁ of one column."""
    torch = pytest.importorskip("torch")
    matrix = torch.tensor(np.diag([0, 1, 2, 2]).astype(dtype), requires_grad=True)
    a = _hermitian(matrix)
    a = stx.kron(a, stx.identity(1, dtype=dtype)) if form == "kronecker" else a
    vectors, weight = (torch.zeros((4, columns), dtype=matrix.dtype) for _ in range(2))
    vectors[0, 0], weight[1, 0] = 1, 1j
    y = stx.compute(stx.linalg.spectral_projector(a, rank=1, which="smallest") @ vectors)
    y.backward(weight)
    gradient = matrix.grad.numpy()
    # PyTorch pairs a gradient G with dA as Re Σ conj(G) dA. Only D₁₀ + conj(D₀₁) is read.
    np.testing.assert_allclose(gradient[1, 0] + np.conj(gradient[0, 1]), -1j, rtol=1e-5)
    gradient[1, 0] = gradient[0, 1] = 0
    np.testing.assert_allclose(gradient, 0, atol=1e-6)


@pytest.mark.torch
@pytest.mark.parametrize("columns", [1, 2**12])
def test_torch_compiles_the_derivatives_of_extreme_factors(columns):
    """dP x = -s t e₁ for D₁₀ = s = 2⁻⁹⁰⁰ and x = t e₀ with t = 2⁹⁰⁰, in both modes."""
    torch = pytest.importorskip("torch")
    matrix = torch.diag(torch.tensor([0.0, 1.0, 2.0, 2.0], dtype=torch.float64))
    swap, vectors = torch.zeros_like(matrix), torch.zeros((4, columns), dtype=matrix.dtype)
    swap[0, 1] = swap[1, 0] = 2.0**-900
    vectors[0, 0] = 2.0**900

    def function(matrix):
        p = stx.linalg.spectral_projector(_hermitian(matrix), rank=1, which="smallest")
        return stx.compute(p @ vectors)

    def forward(matrix, direction):
        return torch.func.jvp(function, (matrix,), (direction,))[1]

    def reverse(matrix, weight):
        return torch.func.vjp(function, matrix)[1](weight)[0]

    tangent = torch.compile(forward, backend="eager")(matrix, swap)
    expected = torch.zeros_like(tangent)
    expected[1, 0] = -1
    torch.testing.assert_close(tangent, expected)
    gradient = torch.compile(reverse, backend="eager")(matrix, 2.0**-900 * expected)
    torch.testing.assert_close(gradient[0, 1] + gradient[1, 0], torch.ones((), dtype=matrix.dtype))


@pytest.mark.torch
@pytest.mark.parametrize("power", [0, -600])
def test_torch_compiles_the_derivatives_of_a_wide_block(power):
    """dP x = -s e₁ for D₁₀ = s and x = e₀ in both modes, in a block of 4096 columns."""
    torch = pytest.importorskip("torch")
    matrix = torch.diag(torch.tensor([0.0, 1.0, 2.0, 2.0], dtype=torch.float64))
    swap, vectors = torch.zeros_like(matrix), torch.zeros((4, 2**12), dtype=matrix.dtype)
    swap[0, 1] = swap[1, 0] = 2.0**power
    vectors[0, 0] = 1

    def function(matrix):
        p = stx.linalg.spectral_projector(_hermitian(matrix), rank=1, which="smallest")
        return stx.compute(p @ vectors)

    def forward(matrix, change):
        return torch.func.jvp(function, (matrix,), (change,))[1]

    def reverse(matrix, weight):
        return torch.func.vjp(function, matrix)[1](weight)[0]

    tangent = torch.compile(forward, backend="eager")(matrix, swap)
    expected = torch.zeros_like(tangent)
    expected[1, 0] = -1
    torch.testing.assert_close(tangent / 2.0**power, expected)
    gradient = torch.compile(reverse, backend="eager")(matrix, 2.0**power * expected)
    paired = (gradient[0, 1] + gradient[1, 0]) / 2.0**power
    torch.testing.assert_close(paired, torch.ones((), dtype=matrix.dtype))
