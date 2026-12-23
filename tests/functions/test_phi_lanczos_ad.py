"""Matrix-free Fréchet rules against dense block oracles and finite differences."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla
from support.arrays import assert_close

import structax as stx
from structax.ir import Region
from structax.ir.trace import variation

LIMITS = stx.Limits(max_dense_entries=0)
TAYLOR = stx.methods.TaylorExp(max_terms=36, num_substeps=2, rtol=2e-15)


def _phi_matrices(a, order):
    n = len(a)
    augmented = np.zeros((n * (order + 1),) * 2, dtype=a.dtype)
    augmented[:n, :n] = a
    for k in range(order):
        augmented[k * n : (k + 1) * n, (k + 1) * n : (k + 2) * n] = np.eye(n)
    value = sla.expm(augmented)
    return tuple(value[:n, k * n : (k + 1) * n] for k in range(order + 1))


def _phi_reference(a, sides):
    return sum(f @ b for f, b in zip(_phi_matrices(a, len(sides) - 1), sides, strict=True))


def _phi_data(order, complex_):
    rng = np.random.default_rng(73)
    a = rng.normal(size=(3, 3)) / 3
    e = rng.normal(size=(3, 3)) / 4
    sides = rng.normal(size=(order + 1, 3, 2))
    dsides = sides[::-1].copy() / 9
    if complex_:
        a = a + 0.2j * a.T
        e = e + 0.15j * e.T
        sides = sides + 0.1j * sides[:, ::-1]
        dsides = dsides - 0.2j * dsides
    n = len(a)
    blocks = _phi_matrices(np.block([[a, e], [np.zeros_like(a), a]]), order)
    functions = _phi_matrices(a, order)
    derivative = sum(
        block[:n, n:] @ b + f @ db
        for block, f, b, db in zip(blocks, functions, sides, dsides, strict=True)
    )
    return a, sides, e, dsides, derivative


def _phi(a, sides):
    return stx.compute(stx.linalg.phi_action(stx.dense(a), *sides, method=TAYLOR), limits=LIMITS)


@pytest.mark.parametrize("order", range(4))
@pytest.mark.parametrize("complex_", [False, True])
def test_phi_jax_dense_frechet_and_finite_difference(order, complex_):
    a, sides, e, dsides, expected = _phi_data(order, complex_)
    h = 2e-4
    values = [_phi_reference(a + k * h * e, sides + k * h * dsides) for k in (-2, -1, 1, 2)]
    assert_close(
        (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * h),
        expected,
        rtol=3e-11,
        atol=3e-11,
    )
    a, sides, e, dsides = map(jnp.asarray, (a, sides, e, dsides))
    primal, tangent = jax.jit(lambda x, b: jax.jvp(_phi, (x, b), (e, dsides)))(a, sides)
    assert_close(primal, _phi_reference(np.asarray(a), np.asarray(sides)), rtol=8e-13, atol=8e-13)
    assert_close(tangent, expected, rtol=8e-13, atol=8e-13)
    bar = jnp.asarray(np.arange(6).reshape(3, 2) / 5 + 0.1)
    ga, gb = jax.jit(jax.grad(lambda x, b: jnp.real(jnp.vdot(bar, _phi(x, b))), (0, 1)))(a, sides)
    assert_close(
        jnp.real(jnp.sum(ga * e) + jnp.sum(gb * dsides)),
        jnp.real(jnp.vdot(bar, expected)),
        rtol=8e-13,
        atol=8e-13,
    )
    # Reuse one compiled derivative at a different point; no stale held values.
    if order == 2:
        batched = jax.jit(jax.vmap(lambda x, b: jax.jvp(_phi, (x, b), (e, dsides))[1]))
        result = batched(jnp.stack((a, a * 0.7)), jnp.stack((sides, sides * 0.8)))
        assert_close(result[0], expected, rtol=8e-13, atol=8e-13)
        eps = 1e-5
        assert_close(
            result[1],
            (
                _phi_reference(
                    np.asarray(a * 0.7 + eps * e), np.asarray(sides * 0.8 + eps * dsides)
                )
                - _phi_reference(
                    np.asarray(a * 0.7 - eps * e), np.asarray(sides * 0.8 - eps * dsides)
                )
            )
            / (2 * eps),
            rtol=4e-10,
            atol=4e-10,
        )


@pytest.mark.torch
@pytest.mark.parametrize("order", range(4))
@pytest.mark.parametrize("complex_", [False, True])
def test_phi_torch_autograd(order, complex_):
    torch = pytest.importorskip("torch")
    a, sides, e, dsides, expected = _phi_data(order, complex_)
    with stx.use_backend("torch"):
        x, b = (torch.tensor(v, requires_grad=True) for v in (a, sides))
        value = _phi(x, b)
        ga, gb = torch.autograd.grad(torch.real(value.sum()), (x, b))
        actual = torch.real(
            (ga.conj() * torch.tensor(e)).sum() + (gb.conj() * torch.tensor(dsides)).sum()
        )
        assert_close(value, _phi_reference(a, sides), rtol=8e-13, atol=8e-13)
        assert_close(actual, np.real(expected.sum()), rtol=8e-13, atol=8e-13)
        with torch.autograd.forward_ad.dual_level():
            dx = torch.autograd.forward_ad.make_dual(x, torch.tensor(e))
            db = torch.autograd.forward_ad.make_dual(b, torch.tensor(dsides))
            change = torch.autograd.forward_ad.unpack_dual(_phi(dx, db)).tangent
            assert_close(change, expected, rtol=8e-13, atol=8e-13)


FUNCTIONS = [
    ("exp", stx.expm, sla.expm),
    ("sqrt", stx.linalg.sqrtm, sla.sqrtm),
    ("inv_sqrtm", stx.linalg.inv_sqrtm, lambda a: np.linalg.inv(sla.sqrtm(a))),
    ("log", stx.linalg.logm, sla.logm),
    ("cos", stx.linalg.cosm, sla.cosm),
    ("sin", stx.linalg.sinm, sla.sinm),
]


def _hermitian_data(complex_):
    rng = np.random.default_rng(613)
    x, e = [rng.normal(size=(4, 4)) / 4 for _ in range(2)]
    b = rng.normal(size=(4, 2))
    if complex_:
        x = x + 0.3j * rng.normal(size=x.shape)
        e = e + 0.2j * rng.normal(size=e.shape)
        b = b + 0.2j * rng.normal(size=b.shape)
    a = x @ x.conj().T + np.eye(4)
    e = e + e.conj().T
    return a, b, e, b / 9


def _lanczos(function, a, b, steps=4):
    query = stx.apply(
        function(stx.dense(a, stx.positive_definite)),
        b,
        method=stx.methods.LanczosFunction(num_steps=steps, rtol=2e-14),
    )
    return stx.compute(query, limits=LIMITS)


@pytest.mark.parametrize("name,function,reference", FUNCTIONS, ids=[x[0] for x in FUNCTIONS])
@pytest.mark.parametrize("complex_", [False, True])
def test_lanczos_jax_analytic_derivative(name, function, reference, complex_):
    a, b, e, db = _hermitian_data(complex_)
    block = reference(np.block([[a, e], [np.zeros_like(a), a]]))
    expected = block[:4, 4:] @ b + reference(a) @ db

    def f(x, rhs):
        return _lanczos(function, x, rhs)

    x, rhs, dx, drhs = map(jnp.asarray, (a, b, e, db))
    value, tangent = jax.jit(lambda x, rhs: jax.jvp(f, (x, rhs), (dx, drhs)))(x, rhs)
    assert_close(value, reference(a) @ b, rtol=3e-13, atol=3e-13)
    assert_close(tangent, expected, rtol=3e-12, atol=3e-12)
    ga, gb = jax.jit(jax.grad(lambda x, rhs: jnp.real(jnp.sum(f(x, rhs))), (0, 1)))(x, rhs)
    assert_close(
        jnp.real(jnp.sum(ga * dx) + jnp.sum(gb * drhs)),
        np.real(expected.sum()),
        rtol=3e-12,
        atol=3e-12,
    )
    h = 2e-4
    values = [reference(a + k * h * e) @ (b + k * h * db) for k in (-2, -1, 1, 2)]
    assert_close(
        (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * h),
        expected,
        rtol=2e-10,
        atol=2e-10,
    )
    if name == "exp":
        assert_close(
            jax.jit(jax.vmap(f))(jnp.stack((x, x)), jnp.stack((rhs, rhs))),
            np.stack((reference(a) @ b,) * 2),
            rtol=8e-13,
            atol=8e-13,
        )


@pytest.mark.torch
@pytest.mark.parametrize("name,function,reference", FUNCTIONS, ids=[x[0] for x in FUNCTIONS])
@pytest.mark.parametrize("complex_", [False, True])
def test_lanczos_torch_analytic_derivative(name, function, reference, complex_):
    torch = pytest.importorskip("torch")
    a, b, e, db = _hermitian_data(complex_)
    block = reference(np.block([[a, e], [np.zeros_like(a), a]]))
    expected = block[:4, 4:] @ b + reference(a) @ db
    with stx.use_backend("torch"):
        x, rhs = (torch.tensor(v, requires_grad=True) for v in (a, b))
        value = _lanczos(function, x, rhs)
        ga, gb = torch.autograd.grad(torch.real(value.sum()), (x, rhs))
        actual = torch.real(
            (ga.conj() * torch.tensor(e)).sum() + (gb.conj() * torch.tensor(db)).sum()
        )
        assert_close(value, reference(a) @ b, rtol=5e-13, atol=5e-13)
        assert_close(actual, np.real(expected.sum()), rtol=4e-12, atol=4e-12)
        with torch.autograd.forward_ad.dual_level():
            dx = torch.autograd.forward_ad.make_dual(x, torch.tensor(e))
            drhs = torch.autograd.forward_ad.make_dual(rhs, torch.tensor(db))
            change = torch.autograd.forward_ad.unpack_dual(_lanczos(function, dx, drhs)).tangent
            assert_close(change, expected, rtol=4e-12, atol=4e-12)


def test_lanczos_held_subspace_contract_at_breakdown():
    a = jnp.diag(jnp.array([1.0, 2.0, 3.0]))
    b = jnp.array([1.0, 0, 0])
    inside = jnp.diag(jnp.array([0.3, 0.0, 0.0]))
    outside = jnp.array([[0.0, 0.2, 0.0], [0.2, 0, 0], [0, 0, 0]])

    def f(x):
        return _lanczos(stx.expm, x, b, steps=3)

    assert_close(
        jax.jvp(f, (a,), (inside,))[1], np.exp(1) * np.array([0.3, 0, 0]), rtol=8e-13, atol=8e-13
    )
    assert_close(jax.jvp(f, (a,), (outside,))[1], np.zeros(3), rtol=8e-13, atol=8e-13)
    assert (
        np.linalg.norm(sla.expm_frechet(np.asarray(a), np.asarray(outside), compute_expm=False) @ b)
        > 0.1
    )


def test_sparse_graph_heat_action_derivative_and_no_varied_factorization():
    n = 6
    incidence = np.eye(n)[:, :-1] - np.eye(n, k=-1)[:, :-1]
    laplacian = incidence @ incidence.T
    rows, cols = np.nonzero(laplacian)
    entries = jnp.asarray(laplacian[rows, cols])
    b = jnp.array([0.4, -0.2, 0.7, 0.3, -0.6, 0.8])

    def query(t):
        op = stx.assume(stx.sparse(entries, rows, cols, (n, n)), stx.hermitian)
        return stx.apply(stx.expm(-t * op), b, method=stx.methods.LanczosFunction(num_steps=n))

    def f(t):
        return stx.compute(query(t), limits=LIMITS)

    value, derivative = jax.jit(lambda t: jax.jvp(f, (t,), (jnp.array(1.0),)))(jnp.array(0.4))
    assert_close(value, sla.expm(-0.4 * laplacian) @ b, rtol=8e-13, atol=8e-13)
    assert_close(derivative, -laplacian @ sla.expm(-0.4 * laplacian) @ b, rtol=8e-13, atol=8e-13)
    assert_close(
        jax.jit(jax.grad(lambda t: jnp.sum(f(t) ** 2)))(jnp.array(0.4)),
        2 * np.vdot(value, derivative),
        rtol=8e-13,
        atol=8e-13,
    )
    plan = stx.plan(query(jnp.array(0.4)), limits=LIMITS)
    forward, reverse = plan._forward.program, plan._reverse.scalar_program
    assert not variation(forward.body, forward.inputs[-len(plan._forward.floating) :])[1]
    assert not variation(reverse.body, reverse.inputs[-len(plan._program.inputs) :])[1]


def test_phi_matrix_free_nested_operator_and_empty_inputs():
    n = 7
    diagonal = jnp.arange(1.0, n + 1) / 10
    left = jnp.arange(n * 2.0).reshape(n, 2) / 30
    b = jnp.arange(n * 1.0) / 4

    def query(w):
        a = stx.diag(w) - stx.dense(left) @ stx.dense(left).H
        return stx.linalg.phi_action(a, b, b / 3, method=TAYLOR)

    plan = stx.plan(query(diagonal), limits=LIMITS)
    result = jax.jit(
        lambda w: jax.jvp(lambda z: stx.compute(query(z), limits=LIMITS), (w,), (w / 5,))[1]
    )(diagonal)
    matrix = np.diag(diagonal) - left @ left.T
    block = np.block([[matrix, np.diag(diagonal / 5)], [np.zeros((n, n)), matrix]])
    matrices = _phi_matrices(block, 1)
    assert_close(
        result, (matrices[0][:n, n:] + matrices[1][:n, n:] / 3) @ b, rtol=8e-13, atol=8e-13
    )

    def check(body):
        for ins in body:
            assert all(v.shape != (2 * n, 2 * n) for v in ins.outputs)
            for arg in ins.inputs:
                if isinstance(arg, Region):
                    check(arg.body)

    for program in (plan._program, plan._forward.program, plan._reverse.scalar_program):
        check(program.body)
    for n, count in ((0, 1), (3, 0)):
        a, rhs = jnp.eye(n), jnp.zeros((n, count))
        assert_close(jax.jvp(_phi, (a, rhs[None]), (a, rhs[None]))[1], rhs, rtol=8e-13, atol=8e-13)


@pytest.mark.parametrize("complex_", [False, True])
def test_lanczos_truncated_held_projection_finite_difference(complex_):
    a, b, e, db = _hermitian_data(complex_)
    b, db = b[:, 0], db[:, 0]
    # Build the two-dimensional Krylov space independently with NumPy.
    first = b / np.linalg.norm(b)
    second = a @ first - first * np.vdot(first, a @ first)
    second -= first * np.vdot(first, second)
    basis = np.column_stack((first, second / np.linalg.norm(second)))
    core = basis.conj().T @ a @ basis
    change = basis.conj().T @ e @ basis
    expected = basis @ (
        sla.expm_frechet(core, change, compute_expm=False) @ (basis.conj().T @ b)
        + sla.expm(core) @ (basis.conj().T @ db)
    )

    def f(x, rhs):
        query = stx.apply(
            stx.expm(stx.dense(x, stx.hermitian)),
            rhs,
            method=stx.methods.LanczosFunction(num_steps=2, rtol=1.0),
        )
        return stx.compute(query, limits=LIMITS)

    x, rhs, dx, drhs = map(jnp.asarray, (a, b, e, db))
    value, tangent = jax.jit(lambda x, rhs: jax.jvp(f, (x, rhs), (dx, drhs)))(x, rhs)
    assert_close(value, basis @ sla.expm(core) @ basis.conj().T @ b, rtol=8e-13, atol=8e-13)
    assert_close(tangent, expected, rtol=8e-13, atol=8e-13)
    h = 1e-4
    values = [
        basis @ sla.expm(core + k * h * change) @ basis.conj().T @ (b + k * h * db)
        for k in (-2, -1, 1, 2)
    ]
    assert_close(
        (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * h),
        expected,
        rtol=3e-10,
        atol=3e-10,
    )
    ga, gb = jax.grad(lambda x, rhs: jnp.real(jnp.sum(f(x, rhs))), (0, 1))(x, rhs)
    assert_close(
        jnp.real(jnp.sum(ga * dx) + jnp.sum(gb * drhs)),
        np.real(expected.sum()),
        rtol=8e-13,
        atol=8e-13,
    )


def test_phi_zero_rhs_still_has_nonzero_rhs_derivative():
    a = jnp.array([[0.2, 0.3], [0.0, -0.1]])
    sides = jnp.zeros((4, 2, 1))
    direction = jnp.arange(8.0).reshape(4, 2, 1) / 3
    value, change = jax.jvp(lambda b: _phi(a, b), (sides,), (direction,))
    assert_close(value, np.zeros((2, 1)), rtol=8e-13, atol=8e-13)
    assert_close(
        change, _phi_reference(np.asarray(a), np.asarray(direction)), rtol=8e-13, atol=8e-13
    )
    gradient = jax.grad(lambda b: jnp.sum(_phi(a, b)))(sides)
    assert_close(jnp.sum(gradient * direction), jnp.sum(change), rtol=8e-13, atol=8e-13)


@pytest.mark.parametrize(
    "function,reference",
    [(stx.linalg.sqrtm, sla.sqrtm), (stx.linalg.inv_sqrtm, lambda x: np.linalg.inv(sla.sqrtm(x)))],
)
def test_sparse_shifted_laplacian_root_derivatives(function, reference):
    n = 5
    incidence = np.eye(n)[:, :-1] - np.eye(n, k=-1)[:, :-1]
    a = incidence @ incidence.T + np.eye(n)
    e = incidence @ np.diag([0.1, -0.2, 0.3, -0.1]) @ incidence.T
    rows, cols = np.nonzero(a)
    values, direction = jnp.asarray(a[rows, cols]), jnp.asarray(e[rows, cols])
    b = jnp.array([0.3, 0.8, -0.6, 0.7, -0.1])

    def f(entries):
        op = stx.assume(stx.sparse(entries, rows, cols, (n, n)), stx.positive_definite)
        return stx.compute(
            stx.apply(function(op), b, method=stx.methods.LanczosFunction(num_steps=n)),
            limits=LIMITS,
        )

    block = reference(np.block([[a, e], [np.zeros_like(a), a]]))
    expected = block[:n, n:] @ b
    actual = jax.jit(lambda x: jax.jvp(f, (x,), (direction,))[1])(values)
    assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    gradient = jax.jit(jax.grad(lambda x: jnp.sum(f(x))))(values)
    assert_close(jnp.sum(gradient * direction), np.sum(expected), rtol=2e-12, atol=2e-12)
