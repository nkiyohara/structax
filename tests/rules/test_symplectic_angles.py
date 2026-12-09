"""Symplectic reductions and principal angles across the numerical backends."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

import structax as stx
from structax.operators import same

jax.config.update("jax_enable_x64", True)
LIMITS = stx.Limits(form=0, column_loops=0)


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")
        array = torch.as_tensor
    else:
        array = np.asarray if name == "numpy" else jnp.asarray
    with stx.use_backend(name):
        yield name, array


def _form(m):
    eye, zero = np.eye(m), np.zeros((m, m))
    return np.block([[zero, eye], [-eye, zero]])


def _symplectic_matrix():
    generator = np.array(
        [[0.3, 0.5, -0.7, 0.4], [0.5, 0.1, 0.2, 0.8], [-0.7, 0.2, 0.6, 0.1], [0.4, 0.8, 0.1, 0.2]]
    )
    return expm(_form(2) @ generator)


def _infer(a):
    return stx.rules.infer(a, stx.default_rules)


@pytest.mark.parametrize("m", [0, 3])
def test_symplectic_form(backend, m):
    _, array = backend
    j = stx.symplectic_form(m, dtype="float64")
    assert {stx.skew_hermitian, stx.symplectic, stx.unitary, stx.invertible} <= _infer(j)
    assert same(j.H, j.T) and same(stx.inv(j), j.T)
    assert stx.symplectic in _infer(j.T)
    assert stx.symplectic in _infer(-j)
    assert stx.symplectic in _infer(stx.identity(2 * m))
    assert stx.symplectic not in _infer(stx.identity(2 * m + 1))
    rhs = np.arange(4 * m, dtype=float).reshape(2 * m, 2)
    for query, expected in (
        (j @ array(rhs), _form(m) @ rhs),
        (j.T @ array(rhs), _form(m).T @ rhs),
        (stx.solve(j, array(rhs)), _form(m).T @ rhs),
        (j @ j @ array(rhs), -rhs),
    ):
        answer = stx.compute(query, limits=LIMITS, return_result=True)
        assert np.asarray(answer.ok).all()
        np.testing.assert_array_equal(answer.value, expected)


def test_symplectic_closures_and_checked_reductions(backend):
    _, array = backend
    entries = _symplectic_matrix()
    a = stx.dense(array(entries), stx.symplectic)
    assert stx.invertible in _infer(a)
    for expr in (a.T, a.H, stx.inv(a), a.T @ a, stx.inv(a.T @ a)):
        assert stx.symplectic in _infer(expr)

    rhs = np.arange(8, dtype=float).reshape(4, 2)
    for query in (stx.solve(a, array(rhs)), stx.inv(a) @ array(rhs)):
        plan = stx.plan(query, limits=LIMITS)
        assert "solve_symplectic" in {r.name for r in plan.rules_used}
        assert not plan._forms
        assert not {"lu", "cholesky", "qr", "svd"} & {ins.op for ins in plan._program.body}
        assert "verified" in plan.explain() and "symplectic" in plan.explain()
        answer = plan(query, return_result=True)
        assert np.asarray(answer.ok).all()
        np.testing.assert_allclose(answer.value, np.linalg.solve(entries, rhs), atol=1e-13)

    for expr in (a, a.T, stx.inv(a), a @ a, stx.symplectic_form(2)):
        log, signed = stx.compute(
            (stx.logabsdet(expr), stx.slogdet(expr)), limits=LIMITS, return_result=True
        )
        assert log.ok and signed.ok
        assert log.value == 0
        np.testing.assert_array_equal(signed.value, (1, 0))


def test_symplectic_dense_violation(backend):
    _, array = backend
    # Orthogonal with determinant one, but it reverses J on two coordinate pairs.
    entries = np.diag([-1.0, -1.0, 1.0, 1.0])
    op = stx.dense(array(entries), stx.symplectic)
    rhs = array(np.zeros(4))
    for query in (stx.solve(op, rhs), stx.logabsdet(op), stx.slogdet(op)):
        assert stx.compute(query, limits=LIMITS, return_result=True).status == stx.Status.VIOLATED


def test_symplectic_rejects_odd_rectangular_and_complex_promises():
    for shape in ((3, 3), (2, 4), (4, 2)):
        with pytest.raises(ValueError, match="even square"):
            stx.dense(np.zeros(shape), stx.symplectic)
    with pytest.raises(ValueError, match="real operator"):
        stx.assume(stx.dense(np.eye(2, dtype=complex)), stx.symplectic)


def test_hamiltonian_exponential(backend):
    _, array = backend
    h = np.array([[0.4, 0.8], [0.8, -0.2]])
    a = stx.exp(stx.symplectic_form(1) @ stx.dense(array(h), stx.hermitian))
    for op in (a, a.T, a.H, stx.inv(a)):
        assert stx.symplectic in _infer(op)
        result = stx.compute(stx.slogdet(op), limits=LIMITS, return_result=True)
        assert result.ok
        np.testing.assert_array_equal(result.value, (1, 0))
    rhs = np.arange(2, dtype=float)
    result = stx.compute(a @ array(rhs), return_result=True)
    assert result.ok
    np.testing.assert_allclose(result.value, expm(_form(1) @ h) @ rhs, atol=1e-13)
    assert stx.symplectic in _infer(stx.exp(stx.symplectic_form(1)))
    invalid = stx.exp(stx.symplectic_form(1) @ stx.dense(array(np.triu(h)), stx.hermitian))
    assert (
        stx.compute(stx.slogdet(invalid), limits=LIMITS, return_result=True).status
        == stx.Status.VIOLATED
    )


@pytest.mark.parametrize("complex_frames", [False, True])
def test_principal_angles_tiny_and_unequal_frames(backend, complex_frames):
    _, array = backend
    angles = np.array([1e-8, 0.31, 0.98, 1.47])
    # The additional column lies in the larger frame and contributes no angle.
    u = np.eye(9)[:, :5]
    v = u[:, :4] * np.cos(angles) + np.eye(9)[:, 5:] * np.sin(angles)
    if complex_frames:
        phase = np.exp(1j * np.arange(9))[:, None]
        u, v = u * phase, v * phase * np.exp(1j * np.arange(4))
    for first, second in ((u, v), (v, u)):
        result = stx.compute(
            stx.principal_angles(stx.orthonormal(array(first)), array(second)), return_result=True
        )
        assert result.ok
        np.testing.assert_allclose(result.value, angles, atol=1e-15, rtol=0)


def test_principal_angles_endpoints_and_invalid_frames(backend):
    _, array = backend
    u = np.eye(4)[:, :2]
    v = np.eye(4)[:, [0, 2]]
    result = stx.compute(stx.principal_angles(array(u), array(v)), return_result=True)
    assert result.ok
    np.testing.assert_allclose(result.value, [0, np.pi / 2], atol=1e-15, rtol=0)
    empty = stx.compute(stx.principal_angles(array(u), array(v[:, :0])), return_result=True)
    assert empty.ok and empty.value.shape == (0,)
    for first, second in (
        (2 * u, v),
        (u, v / 10),
        (2 * u, v[:, :0]),
        (np.ones_like(u) * 1e200, v),
        (np.ones((4, 5)), v),
    ):
        invalid = stx.compute(
            stx.principal_angles(array(first), stx.dense(array(second))), return_result=True
        )
        assert invalid.status == stx.Status.VIOLATED
    with pytest.raises(ValueError, match="same number of rows"):
        stx.principal_angles(array(u), array(v[:3]))


def _derivatives(name, array, f, inputs, direction, cotangent):
    step = 1e-5
    plus = tuple(x + step * d for x, d in zip(inputs, direction, strict=True))
    minus = tuple(x - step * d for x, d in zip(inputs, direction, strict=True))
    difference = (f(*plus) - f(*minus)) / (2 * step)
    if name == "numpy":
        return difference
    if name == "jax":
        jvp, vjp = jax.jvp, jax.vjp
    else:
        torch = pytest.importorskip("torch")
        jvp, vjp = torch.func.jvp, torch.func.vjp
    inputs, direction = tuple(map(array, inputs)), tuple(map(array, direction))
    _, tangent = jvp(f, inputs, direction)
    _, pullback = vjp(f, *inputs)
    cotangents = pullback(array(cotangent))
    np.testing.assert_allclose(tangent, difference, atol=2e-9, rtol=2e-8)
    np.testing.assert_allclose(
        sum(
            np.sum(np.asarray(g) * np.asarray(d))
            for g, d in zip(cotangents, direction, strict=True)
        ),
        np.sum(cotangent * np.asarray(difference)),
        atol=2e-9,
        rtol=2e-8,
    )
    return tangent


def test_symplectic_solve_derivatives(backend):
    name, array = backend
    entries = _symplectic_matrix()
    direction = _form(2) @ entries
    rhs, drhs = np.arange(4, dtype=float), np.arange(4, dtype=float)[::-1].copy()

    def action(offset, vector):
        offset = array(offset)
        if name == "torch":
            sine, cosine = offset.sin(), offset.cos()
        else:
            xp = np if name == "numpy" else jnp
            sine, cosine = xp.sin(offset), xp.cos(offset)
        op = stx.dense(cosine * array(entries) + sine * array(direction), stx.symplectic)
        return stx.compute(stx.solve(op, array(vector)), limits=LIMITS)

    changed = _derivatives(
        name, array, action, (np.array(0.0), rhs), (np.array(1.0), drhs), rhs + 1
    )
    expected = np.linalg.solve(entries, drhs - direction @ np.linalg.solve(entries, rhs))
    np.testing.assert_allclose(changed, expected, atol=2e-9, rtol=2e-8)


@pytest.mark.parametrize("complex_frames", [False, True])
def test_principal_angles_derivatives(backend, complex_frames):
    name, array = backend
    first, second = np.eye(6)[:, :3], np.eye(6)[:, 3:]
    if complex_frames:
        first = first * np.exp(1j * np.arange(6))[:, None]
        second = second * np.exp(1j * np.arange(6))[:, None]

    def frames(t):
        if name == "torch":
            c, s = t.cos(), t.sin()
        else:
            xp = np if name == "numpy" else jnp
            c, s = xp.cos(t), xp.sin(t)
        return array(first) * c + array(second) * s

    def f(x, y):
        return stx.compute(stx.principal_angles(frames(array(x)), frames(array(y))))

    x, y = np.array([0.11, 0.32, -0.07]), np.array([0.25, 1.34, 0.39])
    dx, dy = np.array([0.7, -0.2, 0.9]), np.array([-0.3, 0.6, 0.1])
    change = _derivatives(name, array, f, (x, y), (dx, dy), np.array([0.3, -0.8, 0.7]))
    np.testing.assert_allclose(change, (dy - dx)[[0, 2, 1]], atol=2e-9, rtol=2e-8)


def test_full_space_angles_and_nonfinite_frames(backend):
    _, array = backend
    wavelet = stx.wavelet(8)
    answer = stx.compute(
        stx.principal_angles(u=wavelet, v=stx.identity(8)), limits=LIMITS, return_result=True
    )
    np.testing.assert_array_equal(answer.unwrap(), np.zeros(8))
    for entry, status in [(np.nan, stx.Status.UNRESOLVED), (2.0, stx.Status.VIOLATED)]:
        frame = np.eye(8, 2)
        frame[0, 0] = entry
        assert (
            stx.compute(
                stx.principal_angles(wavelet, stx.orthonormal(array(frame))),
                limits=LIMITS,
                return_result=True,
            ).status
            == status
        )
        ordinary = stx.principal_angles(array(frame), array(np.eye(8, 2)))
        assert stx.compute(ordinary, return_result=True).status == status
    structured = stx.diag(array(np.ones(8)))
    with pytest.raises(stx.PlanningError):
        stx.plan(stx.principal_angles(structured, structured), limits=LIMITS)
