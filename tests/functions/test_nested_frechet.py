"""Nested Fréchet actions checked against independent dense block evaluations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla
from support.cases import representative_cases

import structax as stx
from structax import kernels

_CUBIC = stx.linalg.matrix_function(
    "cubic_polynomial",
    lambda x: x * x * x + x,
    derivative=lambda x: 3 * x * x + 1,
    taylor=lambda x, k: (
        x * x * x + x
        if k == 0
        else 3 * x * x + 1
        if k == 1
        else 3 * x
        if k == 2
        else kernels.ones(x.shape, dtype=x.dtype)
        if k == 3
        else kernels.zeros(x.shape, dtype=x.dtype)
    ),
)

FUNCTIONS = [
    ("exp", stx.expm, sla.expm),
    ("log", stx.linalg.logm, sla.logm),
    ("sqrt", stx.linalg.sqrtm, sla.sqrtm),
    (
        "power",
        lambda a: stx.linalg.fractional_matrix_power(a, 1.5),
        lambda a: sla.fractional_matrix_power(a, 1.5),
    ),
    ("sin", stx.linalg.sinm, sla.sinm),
    ("cos", stx.linalg.cosm, sla.cosm),
    ("sinh", stx.linalg.sinhm, sla.sinhm),
    ("cosh", stx.linalg.coshm, sla.coshm),
    ("tanh", stx.linalg.tanhm, sla.tanhm),
    ("scalar", _CUBIC, lambda a: a @ a @ a + a),
]


def _data(complex_input, normal=False):
    a = np.diag([0.8, 0.8, 1.1])
    if not normal:
        a[0, 1], a[0, 2], a[1, 2] = 0.4, -0.2, 0.3
    e = np.array([[0.2, -0.1, 0.3], [0.1, -0.3, 0.2], [-0.2, 0.1, 0.4]])
    b = np.array([[0.3, 0.6], [0.7, -0.2], [-0.1, 0.5]])
    c = np.array([[1.0, 0.2, -0.1], [0.3, 1.2, 0.1], [0.0, 0.2, 0.9]])
    if complex_input:
        a = a.astype(complex)
        if not normal:
            a[0, 1] += 0.25j
        e = e + 0.2j * e.T
        b = b + 0.1j * b
        c = c + 0.1j * c.T
    return a, e, b, c


def _reference(a, e, function):
    n = len(a)
    block = np.block([[a, e], [np.zeros_like(a), a]])
    return np.asarray(function(a)), np.asarray(function(block))[:n, n:]


@pytest.mark.slow
@pytest.mark.parametrize("name,function,reference", FUNCTIONS, ids=[x[0] for x in FUNCTIONS])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("normal", [False, True], ids=["defective", "normal"])
def test_nested_block_frechet_jax(name, function, reference, complex_input, normal):
    a, e, b, c = _data(complex_input, normal)
    fa, la = _reference(a, e, reference)
    a, e, b, c = map(jnp.asarray, (a, e, b, c))

    def evaluate(x, rhs):
        op = stx.dense(c) @ function(stx.dense(x)) + 0.2 * stx.identity(3)
        return stx.compute(op @ rhs)

    primal, tangent = jax.jit(lambda x, rhs: jax.jvp(evaluate, (x, rhs), (e, b / 7)))(a, b)
    expected = c @ la @ b + (c @ fa + 0.2 * np.eye(3)) @ (b / 7)
    np.testing.assert_allclose(primal, (c @ fa + 0.2 * np.eye(3)) @ b, rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(tangent, expected, rtol=3e-12, atol=3e-13)
    bar = b[::-1]
    ga, gb = jax.jit(jax.grad(lambda x, rhs: jnp.real(jnp.vdot(bar, evaluate(x, rhs))), (0, 1)))(
        a, b
    )
    pairing = jnp.real(jnp.sum(ga * e) + jnp.sum(gb * (b / 7)))
    np.testing.assert_allclose(pairing, jnp.real(jnp.vdot(bar, expected)), rtol=4e-12, atol=4e-13)
    # Five-point differences independently check that the block oracle is a derivative.
    h = 0.001
    samples = [reference(np.asarray(a + k * h * e)) for k in (-2, -1, 1, 2)]
    finite_difference = (samples[0] - 8 * samples[1] + 8 * samples[2] - samples[3]) / (12 * h)
    np.testing.assert_allclose(finite_difference, la, rtol=2e-9, atol=2e-10)


@pytest.mark.slow
@pytest.mark.parametrize("normal", [False, True])
@pytest.mark.parametrize("kind", ["apply", "trace", "diagonal", "quad", "matrix", "solve"])
def test_nested_function_chain_quantities(normal, kind):
    a, e, b, c = _data(True, normal)
    b = b[:, 0]
    inner, di = _reference(a, e, sla.expm)
    value, change = _reference(inner, di, sla.expm)
    op, dop = c @ value + 2 * np.eye(3), c @ change
    a, e, b, c = map(jnp.asarray, (a, e, b, c))

    def evaluate(x):
        f = stx.expm(stx.expm(stx.dense(x, *((stx.properties.normal,) if normal else ()))))
        operator = stx.dense(c) @ f + 2 * stx.identity(3)
        query = {
            "apply": lambda: operator @ b,
            "trace": lambda: stx.trace(operator),
            "diagonal": lambda: stx.diagonal(operator, 1),
            "quad": lambda: stx.quadratic_form(operator, b),
            "matrix": lambda: stx.linalg.dense_entries(operator),
            "solve": lambda: stx.solve(operator, b),
        }[kind]()
        return stx.compute(query)

    expected = {
        "apply": lambda: dop @ b,
        "trace": lambda: np.trace(dop),
        "diagonal": lambda: np.diag(dop, 1),
        "quad": lambda: np.vdot(b, dop @ b),
        "matrix": lambda: dop,
        "solve": lambda: -np.linalg.solve(op, dop @ np.linalg.solve(op, b)),
    }[kind]()
    direction = jax.jit(lambda x: jax.jvp(evaluate, (x,), (e,))[1])(a)
    np.testing.assert_allclose(direction, expected, rtol=3e-12, atol=5e-12)
    gradient = jax.jit(jax.grad(lambda x: jnp.real(jnp.sum(evaluate(x)))))(a)
    np.testing.assert_allclose(
        jnp.real(jnp.sum(gradient * e)), np.real(np.sum(expected)), rtol=4e-12, atol=5e-12
    )


@pytest.mark.torch
@pytest.mark.slow
@pytest.mark.parametrize("name,function,reference", FUNCTIONS, ids=[x[0] for x in FUNCTIONS])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("normal", [False, True], ids=["defective", "normal"])
def test_nested_block_frechet_torch(name, function, reference, complex_input, normal):
    torch = pytest.importorskip("torch")
    a, e, b, c = _data(complex_input, normal)
    fa, la = _reference(a, e, reference)
    expected = np.real(np.vdot(b[::-1], c @ la @ b))
    with stx.use_backend("torch"):
        x = torch.tensor(a, requires_grad=True)
        rhs, left, bar = map(torch.tensor, (b, c, b[::-1].copy()))
        result = stx.compute((stx.dense(left) @ function(stx.dense(x))) @ rhs)
        (gradient,) = torch.autograd.grad(torch.real(torch.sum(torch.conj(bar) * result)), x)
        actual = torch.real(torch.sum(torch.conj(gradient) * torch.tensor(e)))
    np.testing.assert_allclose(result.detach(), c @ fa @ b, rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(actual.detach(), expected, rtol=4e-12, atol=4e-13)


def test_scalar_callback_requires_enough_taylor_data_for_defective_derivative():
    function = stx.linalg.matrix_function("only_first_order", kernels.exp, derivative=kernels.exp)
    a, e, b, _ = map(jnp.asarray, _data(False))

    def evaluate(x):
        return stx.compute((function(stx.dense(x)) + stx.identity(3)) @ b)

    assert np.isnan(jax.jvp(evaluate, (a,), (e,))[1]).all()


@pytest.mark.parametrize(
    "function,reference",
    [(stx.expm, sla.expm), (stx.linalg.logm, sla.logm), (_CUBIC, lambda a: a @ a @ a + a)],
)
def test_complex_frobenius_adjoint(function, reference):
    a, _, _, g = _data(True)
    expected = _reference(a.conj().T, g, reference)[1]
    a, g = map(jnp.asarray, (a, g))

    def loss(x):
        value = stx.compute(stx.linalg.dense_entries(function(stx.dense(x)) + stx.identity(3)))
        return jnp.real(jnp.vdot(g, value))

    gradient = jax.jit(jax.grad(loss))(a)
    np.testing.assert_allclose(jnp.conj(gradient), expected, rtol=3e-12, atol=5e-13)


def test_frechet_factorizations_use_fixed_bounded_inputs():
    from structax.ir import Region
    from structax.ir.trace import variation

    a, _, b, c = map(jnp.asarray, _data(False))
    query = (stx.dense(c) @ stx.expm(stx.dense(a))) @ b[:, 0]
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=9))

    def check_body(body):
        for instruction in body:
            if kernels.declaration(instruction.op).kind == "factorization":
                assert all(np.prod(value.shape) <= 9 for value in instruction.inputs)
            for argument in instruction.inputs:
                if isinstance(argument, Region):
                    check_body(argument.body)

    forward, reverse = plan._forward.program, plan._reverse.scalar_program
    check_body(forward.body)
    check_body(reverse.body)
    assert not variation(forward.body, forward.inputs[-len(plan._forward.floating) :])[1]
    assert not variation(reverse.body, reverse.inputs[-len(plan._program.inputs) :])[1]


def test_nested_function_domain_failure_masks_derivatives():
    def evaluate(x):
        return stx.results((stx.linalg.logm(stx.dense(x)) + stx.identity(2)) @ jnp.ones(2))

    a = jnp.diag(jnp.array([-1.0, 2.0]))
    assert jax.jit(evaluate)(a).status == stx.Status.VIOLATED
    assert np.isnan(jax.jvp(lambda x: evaluate(x).value, (a,), (jnp.ones_like(a),))[1]).all()
    assert np.isnan(jax.grad(lambda x: jnp.sum(evaluate(x).value))(a)).all()


@pytest.mark.parametrize(
    *representative_cases(
        ("name,function,reference", FUNCTIONS),
        ("complex_input", [False, True]),
        ("normal", [False, True, True, False]),
        count=None,
    )
)
def test_nested_frechet_jax_smoke(name, function, reference, complex_input, normal):
    test_nested_block_frechet_jax(name, function, reference, complex_input, normal)


@pytest.mark.torch
@pytest.mark.parametrize(
    *representative_cases(
        ("name,function,reference", FUNCTIONS),
        ("complex_input", [True, False]),
        ("normal", [False, True, True, False]),
        count=None,
    )
)
def test_nested_frechet_torch_smoke(name, function, reference, complex_input, normal):
    test_nested_block_frechet_torch(name, function, reference, complex_input, normal)


@pytest.mark.parametrize(
    *representative_cases(
        ("kind", ["apply", "trace", "diagonal", "quad", "matrix", "solve"]),
        ("normal", [False, True]),
        count=None,
    )
)
def test_nested_chain_smoke(normal, kind):
    test_nested_function_chain_quantities(normal, kind)


@pytest.mark.parametrize("kind", ["conjugate_pair", "similar_jordan"])
def test_schur_spectrum_frechet(kind):
    if kind == "conjugate_pair":
        a = np.array([[0.7, -0.4, 0.0], [0.4, 0.7, 0.2], [0.0, 0.0, 1.0]])
    else:
        basis = np.array([[1.0, 0.2, 0.1], [-0.3, 1.0, 0.4], [0.2, -0.1, 1.0]])
        jordan = np.diag([0.8] * 3) + np.diag([0.4, 0.3], 1)
        a = basis @ jordan @ np.linalg.inv(basis)
    e = np.array([[0.1, 0.2, -0.1], [-0.2, 0.3, 0.1], [0.2, 0.1, -0.3]])
    b, bar = np.array([0.3, -0.6, 0.8]), np.array([0.2, 0.7, -0.1])
    expected = sla.expm_frechet(a, e, compute_expm=False) @ b
    adjoint = sla.expm_frechet(a.T, np.outer(bar, b), compute_expm=False)
    a, e, b, bar = map(jnp.asarray, (a, e, b, bar))

    def evaluate(x):
        return stx.compute((stx.expm(stx.dense(x)) + stx.identity(3)) @ b)

    actual = jax.jit(lambda x: jax.jvp(evaluate, (x,), (e,))[1])(a)
    gradient = jax.jit(jax.grad(lambda x: jnp.vdot(bar, evaluate(x))))(a)
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-13)
    np.testing.assert_allclose(gradient, adjoint, rtol=3e-12, atol=3e-13)


@pytest.mark.parametrize("normal", [False, True])
def test_saved_expression_rebinds_both_primal_and_factors(normal):
    """One compiled variation must use the current curve and saved factor values."""
    a, e, b, c = _data(False, normal)
    rhs = b[:, 0]
    direction = jnp.asarray(e)

    def evaluate(x):
        operand = stx.dense(x, *((stx.properties.normal,) if normal else ()))
        operator = stx.dense(jnp.asarray(c)) @ stx.expm(stx.inv(operand))
        return stx.compute(operator @ jnp.asarray(rhs))

    derivative = jax.jit(lambda x: jax.jvp(evaluate, (x,), (direction,))[1])
    for shift in (0.0, 0.3):
        point = a + shift * np.eye(3)
        inverse = np.linalg.inv(point)
        expected = c @ sla.expm_frechet(inverse, -inverse @ e @ inverse, compute_expm=False) @ rhs
        np.testing.assert_allclose(derivative(jnp.asarray(point)), expected, rtol=3e-12, atol=3e-13)
