"""Composed constant-rank Moore–Penrose differentials and their failure statuses."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx


def _data(complex_input, deficient):
    rng = np.random.default_rng(29)
    rank = 2 if deficient else 3

    def sample(shape):
        x = rng.normal(size=shape)
        return x + 0.3j * rng.normal(size=shape) if complex_input else x

    left, right = sample((4, rank)), sample((rank, 3))
    dl, dr = sample(left.shape) / 5, sample(right.shape) / 5
    return left, right, dl, dr


def _differential(a, e):
    p = np.linalg.pinv(a)
    dp = -p @ e @ p + p @ p.conj().T @ e.conj().T @ (np.eye(a.shape[0]) - a @ p)
    dp += (np.eye(a.shape[1]) - p @ a) @ e.conj().T @ p.conj().T @ p
    return p, dp


@pytest.mark.slow
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("deficient", [False, True])
@pytest.mark.parametrize(
    "kind", ["product", "projector", "solve", "trace", "diagonal", "quad", "matrix"]
)
def test_nested_constant_rank_jax(complex_input, deficient, kind):
    left, right, dl, dr = _data(complex_input, deficient)
    a, e = left @ right, dl @ right + left @ dr
    p, dp = _differential(a, e)
    q = np.eye(3) - p @ a
    dq = -dp @ a - p @ e
    c = np.array([[1.0, 0.2, 0.0], [0.1, 1.2, -0.1], [0.0, 0.2, 1.1]])
    b = np.array([0.3, -0.6, 0.8])
    op, dop = (
        (c @ q + 2 * np.eye(3), c @ dq)
        if kind == "projector"
        else (p @ p.conj().T + np.eye(3), dp @ p.conj().T + p @ dp.conj().T)
    )
    expected = {
        "product": lambda: dop @ b,
        "projector": lambda: dop @ b,
        "solve": lambda: -np.linalg.solve(op, dop @ np.linalg.solve(op, b)),
        "trace": lambda: np.trace(dop),
        "diagonal": lambda: np.diag(dop, 1),
        "quad": lambda: np.vdot(b, dop @ b),
        "matrix": lambda: dop,
    }[kind]()
    left, right, dl, dr, b, c = map(jnp.asarray, (left, right, dl, dr, b, c))

    def evaluate(left_factor, right_factor):
        matrix = stx.dense(left_factor @ right_factor)
        options = {"rank": 2} if deficient else {}
        if kind == "projector":
            operator = stx.dense(c) @ stx.linalg.null_space(matrix, **options) + 2 * stx.identity(3)
        else:
            inverse = stx.pinv(matrix, **options)
            operator = inverse @ inverse.H + stx.identity(3)
        query = {
            "product": lambda: operator @ b,
            "projector": lambda: operator @ b,
            "solve": lambda: stx.solve(operator, b),
            "trace": lambda: stx.trace(operator),
            "diagonal": lambda: stx.diagonal(operator, 1),
            "quad": lambda: stx.quadratic_form(operator, b),
            "matrix": lambda: stx.linalg.dense_entries(operator),
        }[kind]()
        return stx.compute(query)

    actual = jax.jit(
        lambda left_factor, right_factor: jax.jvp(evaluate, (left_factor, right_factor), (dl, dr))[
            1
        ]
    )(left, right)
    np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=8e-13)
    gl, gr = jax.jit(
        jax.grad(
            lambda left_factor, right_factor: jnp.real(
                jnp.sum(evaluate(left_factor, right_factor))
            ),
            (0, 1),
        )
    )(left, right)
    np.testing.assert_allclose(
        jnp.real(jnp.sum(gl * dl) + jnp.sum(gr * dr)),
        np.real(np.sum(expected)),
        rtol=3e-11,
        atol=8e-13,
    )
    h = 0.001
    samples = [
        np.linalg.pinv(np.asarray((left + k * h * dl) @ (right + k * h * dr)))
        for k in (-2, -1, 1, 2)
    ]
    finite_difference = (samples[0] - 8 * samples[1] + 8 * samples[2] - samples[3]) / (12 * h)
    np.testing.assert_allclose(finite_difference, dp, rtol=3e-9, atol=3e-10)


@pytest.mark.torch
@pytest.mark.parametrize("constructor", [stx.pinv, stx.linalg.null_space])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("deficient", [False, True])
def test_nested_constant_rank_torch(constructor, complex_input, deficient):
    torch = pytest.importorskip("torch")
    left_factor, right_factor, dl, dr = _data(complex_input, deficient)
    a, e = left_factor @ right_factor, dl @ right_factor + left_factor @ dr
    p, dp = _differential(a, e)
    if constructor is stx.pinv:
        value, change = p, dp
    else:
        value, change = np.eye(3) - p @ a, -dp @ a - p @ e
    b = np.arange(value.shape[1] * 2, dtype=float).reshape(value.shape[1], 2) / 7
    c = np.array([[1.0, 0.2, 0.0], [0.1, 1.2, -0.1], [0.0, 0.2, 1.1]])
    expected = np.real(np.sum(c @ change @ b))
    with stx.use_backend("torch"):
        x = torch.tensor(a, requires_grad=True)
        left, rhs = torch.tensor(c), torch.tensor(b)
        operator = stx.dense(left) @ constructor(stx.dense(x), **({"rank": 2} if deficient else {}))
        result = stx.compute(operator @ rhs)
        (gradient,) = torch.autograd.grad(torch.real(torch.sum(result)), x)
        actual = torch.real(torch.sum(torch.conj(gradient) * torch.tensor(e)))
    np.testing.assert_allclose(result.detach(), c @ value @ b, rtol=3e-12, atol=8e-13)
    np.testing.assert_allclose(actual.detach(), expected, rtol=3e-11, atol=8e-13)


@pytest.mark.parametrize("constructor", [stx.pinv, stx.linalg.null_space])
def test_nested_rank_jump_masks_both_directions(constructor):
    def evaluate(x):
        operator = constructor(stx.diag(x), rank=1) + stx.identity(2)
        return stx.results(operator @ jnp.ones(2))

    good = jnp.array([2.0, 0.0])
    bad = jnp.array([2.0, 0.1])
    assert jax.jit(evaluate)(good).ok
    assert jax.jit(evaluate)(bad).status == stx.Status.VIOLATED
    assert np.isnan(
        jax.jit(lambda x: jax.jvp(lambda z: evaluate(z).value, (x,), (jnp.ones(2),))[1])(bad)
    ).all()
    assert np.isnan(jax.jit(jax.grad(lambda x: jnp.sum(evaluate(x).value)))(bad)).all()


@pytest.mark.parametrize("constructor", [stx.pinv, stx.linalg.null_space])
def test_nested_unpromised_rank_deficiency_has_no_derivative(constructor):
    def evaluate(x):
        return stx.compute((constructor(stx.diag(x)) + stx.identity(2)) @ jnp.ones(2))

    x = jnp.array([2.0, 0.0])
    assert np.isfinite(evaluate(x)).all()
    assert np.isnan(jax.jvp(evaluate, (x,), (jnp.ones(2),))[1]).all()
    assert np.isnan(jax.grad(lambda z: jnp.sum(evaluate(z)))(x)).all()


@pytest.mark.parametrize(
    "kind", ["function_pinv", "pinv_function", "null_pinv", "pinv_null", "lstsq_function"]
)
def test_mixed_nested_spectral_operators(kind):
    import scipy.linalg as sla

    left, right, dl, dr = _data(True, True)
    left, dl = left[:3] / 3, dl[:3] / 3
    right, dr = right / 3, dr / 3
    a, e = left @ right, dl @ right + left @ dr
    p, dp = _differential(a, e)
    b = np.array([0.3, -0.5, 0.8])
    if kind == "function_pinv":
        expected = sla.expm_frechet(p, dp, compute_expm=False) @ b
    elif kind in ("pinv_function", "lstsq_function"):
        value, change = sla.expm_frechet(a, e)
        expected = -np.linalg.solve(value, change @ np.linalg.solve(value, b))
    elif kind == "null_pinv":
        inverse, derivative = _differential(p, dp)
        expected = (-derivative @ p - inverse @ dp) @ b
    else:
        q, dq = np.eye(3) - p @ a, -dp @ a - p @ e
        expected = _differential(q, dq)[1] @ b
    left, right, dl, dr, b = map(jnp.asarray, (left, right, dl, dr, b))

    def evaluate(x, y):
        operator = stx.dense(x @ y)
        if kind == "function_pinv":
            query = stx.expm(stx.pinv(operator, rank=2)) @ b
        elif kind == "pinv_function":
            query = stx.pinv(stx.expm(operator)) @ b
        elif kind == "null_pinv":
            query = stx.linalg.null_space(stx.pinv(operator, rank=2), rank=2) @ b
        elif kind == "pinv_null":
            query = stx.pinv(stx.linalg.null_space(operator, rank=2), rank=1) @ b
        else:
            query = stx.lstsq(stx.expm(operator), b)
        # Matrix functions have no independent residual action for LeastSquares.
        # Its explicit unchecked mode retains the factor and derivative guards.
        return stx.compute(query, verify_residuals=kind != "lstsq_function")

    actual = jax.jit(lambda x, y: jax.jvp(evaluate, (x, y), (dl, dr))[1])(left, right)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=2e-11)
    gl, gr = jax.jit(jax.grad(lambda x, y: jnp.real(jnp.sum(evaluate(x, y))), (0, 1)))(left, right)
    np.testing.assert_allclose(
        jnp.real(jnp.sum(gl * dl) + jnp.sum(gr * dr)),
        np.real(np.sum(expected)),
        rtol=1e-10,
        atol=2e-11,
    )


@pytest.mark.parametrize(
    *representative_cases(
        ("kind", ["product", "projector", "solve", "trace", "diagonal", "quad", "matrix"]),
        ("complex_input", [False, True]),
        ("deficient", [False, False, True, True]),
        count=None,
    )
)
def test_nested_constant_rank_smoke(complex_input, deficient, kind):
    test_nested_constant_rank_jax(complex_input, deficient, kind)


@pytest.mark.parametrize("constructor", [stx.pinv, stx.linalg.null_space])
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_nested_cutoff_derivative_is_explicitly_refused(constructor, mode):
    """Refuse only an unbound variation without the saved singular bases."""
    from structax.calculus.derivatives import operator_variation

    operator = constructor(stx.dense(jnp.diag(jnp.array([2.0, 0.1]))), rtol=0.2)
    plan = stx.plan((operator + stx.identity(2)) @ jnp.ones(2))
    with pytest.raises(stx.Unsupported, match="truncated|cutoff"):
        operator_variation(operator, operator, jnp.ones(2))
    program = plan._forward.program if mode == "forward" else plan._reverse.scalar_program
    assert program.results
