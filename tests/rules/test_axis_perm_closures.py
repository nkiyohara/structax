"""Axis permutations, retained sandwiches, and selection slicing without column loops."""

from dataclasses import replace
from itertools import permutations, product
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.algebra.topology import permutation_sign
from structax.operators import Factored, same
from structax.rules.core import infer

jax.config.update("jax_enable_x64", True)
LIMITS = stx.Limits(form=0, column_loops=0)


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)

        def convert(x):
            return torch.as_tensor(np.array(x, copy=True))
    else:
        convert = np.asarray if name == "numpy" else jnp.asarray
    with stx.use_backend(name):
        yield name, convert
    if name == "torch":
        torch.set_default_dtype(previous)


def array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def checked(query, expected, *, limits=LIMITS):
    plan = stx.plan(query, limits=limits)
    answer = plan(query, return_result=True)
    assert np.all(array(answer.ok)), plan.explain()
    np.testing.assert_allclose(array(answer.value), expected, atol=2e-11, rtol=2e-11)
    return plan


def permutation_matrix(shape, axes):
    n = prod(shape)
    picks = np.arange(n).reshape(shape).transpose(axes).reshape(n)
    return np.eye(n)[picks]


@pytest.mark.parametrize(
    "shape,axes",
    [
        ((4, 4), (1, 0)),
        ((2, 3), (1, 0)),
        ((2, 3, 4), (2, 0, 1)),
        ((2, 1, 3, 2), (3, 1, 0, 2)),
        ((0, 3), (1, 0)),
        ((), ()),
    ],
)
def test_axis_permutation_actions_and_determinants(backend, shape, axes):
    _, xp = backend
    op = stx.axis_permutation(shape, axes)
    n = prod(shape)
    expected = permutation_matrix(shape, axes)
    assert isinstance(op, stx.TensorNetwork) and not op.nodes
    assert {stx.unitary, stx.invertible} <= infer(op, stx.rules.default_rules)
    inverse_axes = tuple(axes.index(i) for i in range(len(axes)))
    assert same(op.H, stx.axis_permutation(tuple(shape[i] for i in axes), inverse_axes))
    assert same(op.H.H, op) and same(stx.inv(op), op.H)
    assert (op.H @ op).output_ports == (op.H @ op).input_ports
    assert op.norm_bound() == 1
    for oriented, matrix in ((op, expected), (op.H, expected.T), (op.T, expected.T)):
        for rhs in (np.arange(n, dtype=float) + 0.5j, np.arange(n * 2.0).reshape(n, 2)):
            plan = checked(oriented @ xp(rhs), matrix @ rhs)
            assert plan._extracted.peak_formation == 0
            checked(stx.solve(oriented, xp(rhs)), matrix.T @ rhs)
        signed = stx.compute(stx.slogdet(oriented), limits=LIMITS, return_result=True)
        assert signed.ok
        np.testing.assert_array_equal([array(x) for x in signed.value], np.linalg.slogdet(matrix))
        checked(stx.logabsdet(oriented), 0)
    checked((op.H @ op) @ xp(np.arange(n, dtype=float)), np.arange(n, dtype=float))


def test_axis_sign_all_small_axis_orders():
    for rank in range(1, 5):
        for shape in product((1, 2, 3), repeat=rank):
            for axes in permutations(range(rank)):
                picks = np.arange(prod(shape)).reshape(shape).transpose(axes).ravel()
                inversions = np.sum(
                    picks[:, None] > picks[None, :],
                    where=np.triu(np.ones((len(picks), len(picks)), dtype=bool), 1),
                )
                op = stx.axis_permutation(shape, axes)
                assert permutation_sign(op.inputs.shape, op.as_axis_permutation()) == (-1) ** int(
                    inversions
                )


@pytest.mark.parametrize(
    "shape,axes", [((2, -1), (0, 1)), ((2, 3), (0, 0)), ((2, 3), (0,)), ((2,), (1,))]
)
def test_axis_permutation_rejects_invalid_static_metadata(shape, axes):
    with pytest.raises((TypeError, ValueError)):
        stx.axis_permutation(shape, axes)
    assert same(stx.axis_permutation((2, 3), (-1, -2)), stx.axis_permutation((2, 3), (1, 0)))


def test_axis_permutation_jax_transformations():
    op = stx.axis_permutation((2, 3, 2), (2, 0, 1))
    matrix = permutation_matrix((2, 3, 2), (2, 0, 1))
    with stx.use_backend("jax"):

        def action(x):
            return stx.compute(op @ x, limits=LIMITS)

        x = jnp.arange(12.0)
        np.testing.assert_allclose(jax.jit(action)(x), matrix @ x)
        np.testing.assert_allclose(jax.jit(jax.grad(lambda v: jnp.sum(action(v) ** 2)))(x), 2 * x)
        _, tangent = jax.jvp(action, (x,), (jnp.ones_like(x),))
        np.testing.assert_array_equal(tangent, np.ones(12))
        np.testing.assert_allclose(
            jax.jit(jax.vmap(action))(jnp.stack((x, x + 1))),
            np.stack((matrix @ x, matrix @ (x + 1))),
        )


def test_axis_permutation_torch_autograd():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        x = torch.arange(24, dtype=torch.float64, requires_grad=True)
        p = stx.axis_permutation((2, 3, 4), (2, 0, 1))
        y = stx.compute(p @ x, limits=LIMITS)
        np.testing.assert_array_equal(array(y), permutation_matrix((2, 3, 4), (2, 0, 1)) @ array(x))
        (gradient,) = torch.autograd.grad(y.square().sum(), x)
        np.testing.assert_array_equal(array(gradient), 2 * array(x))


@pytest.mark.parametrize("spectral", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_factored_sandwich_status_and_no_column_loops(backend, spectral, failed):
    _, xp = backend
    rng = np.random.default_rng(921)
    a, b = rng.normal(size=(5, 3)), rng.normal(size=(4, 2))
    cross = stx.kron(stx.dense(xp(a)), stx.dense(xp(b)))
    left = stx.diag(xp([2.0, 3.0, 4.0]), stx.positive_definite)
    right = stx.diag(xp([1.5, 2.5]), stx.positive_definite)
    c = stx.kron(left, right)
    values = np.kron([2.0, 3.0, 4.0], [1.5, 2.5])
    if failed:
        values[0] = -1
    if spectral:
        u = stx.kron(stx.sine(3), stx.sine(2))
        c = u @ stx.diag(xp(values), stx.positive_definite) @ u.H
        basis = array(u.matvec(xp(np.eye(6))))
        reference = basis @ np.diag(values) @ basis.T
    else:
        if failed:
            c = stx.kron(stx.diag(xp([-2.0, 3.0, 4.0]), stx.positive_definite), right)
        reference = np.diag(np.kron([-2.0 if failed else 2.0, 3.0, 4.0], [1.5, 2.5]))
    f = stx.factor(c, serve=(stx.solve, stx.logdet))
    assert bool(array(f.ok)) is not failed
    kss = stx.diag(xp(np.linspace(30, 40, 20)))
    query = stx.diagonal(kss - cross @ stx.inv(f) @ cross.H)
    plan = stx.plan(query, limits=LIMITS)
    answer = plan(query, return_result=True)
    if failed:
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(array(answer.value)).all()
    else:
        expected = np.linspace(30, 40, 20) - np.diag(
            np.kron(a, b) @ np.linalg.inv(reference) @ np.kron(a, b).T
        )
        np.testing.assert_allclose(array(answer.value), expected, atol=2e-11, rtol=2e-11)
        assert answer.ok
        # A previously failed factor remains failed even if its held numeric arrays are valid.
        bad = replace(f, status=xp(np.int32(stx.Status.VIOLATED)))
        result = plan(stx.diagonal(kss - cross @ stx.inv(bad) @ cross.H), return_result=True)
        assert result.status == stx.Status.VIOLATED and np.isnan(array(result.value)).all()


def test_arrayless_factored_sandwich_retains_failure(backend):
    _, xp = backend
    f = Factored(stx.identity(3), stx.identity(3), xp(np.int32(stx.Status.VIOLATED)))
    a = stx.dense(xp(np.arange(6.0).reshape(2, 3)))
    result = stx.compute(stx.diagonal(a @ stx.inv(f) @ a.H), limits=LIMITS, return_result=True)
    assert result.status == stx.Status.VIOLATED and np.isnan(array(result.value)).all()


def selected_source(kind, xp):
    rng = np.random.default_rng(924)
    a = rng.normal(size=(12, 12)) + 0.2j * rng.normal(size=(12, 12))
    if kind == "dense":
        return stx.dense(xp(a)).H, a.conj().T
    if kind == "diagonal":
        return stx.diag(xp(a.diagonal())).H, np.diag(a.diagonal().conj())
    if kind == "lowrank":
        u, v = a[:, :2], a[:, 2:4]
        return stx.low_rank(xp(u), xp(v)), u @ v.conj().T
    x, y = a[:3, :3], a[:4, :4]
    return stx.kron(stx.dense(xp(x)), stx.dense(xp(y))), np.kron(x, y)


@pytest.mark.parametrize("kind", ["dense", "diagonal", "lowrank", "kronecker"])
@pytest.mark.parametrize("sides", ["left", "right", "both", "principal"])
def test_selection_slices_apply_entries_and_matrix(backend, kind, sides):
    _, xp = backend
    a, matrix = selected_source(kind, xp)
    rows, cols = np.array([7, 1, 10]), np.array([5, 0, 8, 2])
    r, c = stx.select(xp(rows), 12, distinct=True), stx.select(xp(cols), 12, distinct=True)
    if sides == "principal":
        c, cols = r, rows
    op, ref = a, matrix
    if sides != "right":
        op, ref = r @ op, ref[rows]
    if sides != "left":
        op, ref = op @ c.H, ref[:, cols]
    rhs = np.arange(op.shape[1] * 2.0).reshape(op.shape[1], 2)
    checked(op @ xp(rhs), ref @ rhs)
    ii, jj = np.array([0, 1, 0]), np.array([1, 0, 1])
    checked(stx.entries(op, xp(ii), xp(jj)), ref[ii, jj])
    checked(stx.matrix(op), ref, limits=stx.Limits(form=ref.size, column_loops=0))
    if ref.shape[0] == ref.shape[1]:
        checked(stx.diagonal(op), np.diag(ref))


@pytest.mark.parametrize("kind", ["dense", "diagonal", "lowrank", "kronecker"])
@pytest.mark.parametrize("indices,distinct", [([1, 1], True), ([-1, 1], False), ([1, 12], False)])
@pytest.mark.parametrize("side", ["left", "right", "principal"])
def test_selection_invalid_status_is_preserved(backend, kind, indices, distinct, side):
    _, xp = backend
    a, _ = selected_source(kind, xp)
    r = stx.select(xp(indices), 12, distinct=distinct)
    op = r @ a if side == "left" else a @ r.H if side == "right" else r @ a @ r.H
    for query in (op @ xp(np.ones(op.shape[1])), stx.entries(op, xp([0]), xp([0]))):
        result = stx.compute(query, limits=LIMITS, return_result=True)
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(array(result.value)).all()


def test_dense_selection_cost_scales_with_selected_dimensions():
    with stx.use_backend("numpy"):
        n, k = 128, 3
        a = stx.dense(np.ones((n, n)))
        r = stx.select(np.arange(k), n)
        full = stx.plan(a @ np.ones(n), limits=LIMITS)
        for op in (r @ a, a @ r.H, r @ a @ r.H):
            p = stx.plan(op @ np.ones(op.shape[1]), limits=LIMITS)
            assert int(p._program.work.flops) < int(full._program.work.flops) / 8
            products = [ins for ins in p._program.body if ins.op == "matmul"]
            assert len(products) == 1
            assert prod(products[0].inputs[0].shape) <= n * k


def test_selection_jax_and_torch_gradients():
    indices = np.array([3, 1])
    matrix = np.arange(20.0).reshape(5, 4)
    with stx.use_backend("jax"):
        r = stx.select(jnp.asarray(indices), 5)

        def loss(a):
            return stx.compute((r @ stx.dense(a)) @ jnp.ones(4), limits=LIMITS).sum()

        expected = np.zeros_like(matrix)
        expected[indices] = 1
        np.testing.assert_array_equal(jax.jit(jax.grad(loss))(jnp.asarray(matrix)), expected)
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        r = stx.select(torch.tensor(indices), 5)
        a = torch.tensor(matrix, requires_grad=True)
        value = stx.compute((r @ stx.dense(a)) @ torch.ones(4, dtype=a.dtype), limits=LIMITS)
        (gradient,) = torch.autograd.grad(value.sum(), a)
        np.testing.assert_array_equal(array(gradient), expected)


def test_kronecker_selection_cost_uses_only_selected_rows_and_columns():
    with stx.use_backend("numpy"):
        n, k = 64, 3
        a = stx.kron(stx.dense(np.ones((n, n))), stx.dense(np.ones((n, n))))
        r = stx.select(np.arange(k), n * n)
        full = stx.plan(a @ np.ones(n * n), limits=LIMITS)
        for op in (r @ a, a @ r.H):
            p = stx.plan(op @ np.ones(op.shape[1]), limits=LIMITS)
            assert "apply_sliced_kronecker" in p.explain()
            assert int(p._program.work.flops) < int(full._program.work.flops) / 4


@pytest.mark.parametrize("kind", ["dense", "diagonal", "lowrank", "kronecker"])
def test_empty_selection_entries_remain_guarded(backend, kind):
    _, xp = backend
    source, _ = selected_source(kind, xp)
    r = stx.select(xp(np.array([], dtype=int)), 12)
    checked((r @ source) @ xp(np.ones(12)), np.empty(0))
    query = stx.entries(r @ source, xp([0]), xp([0]))
    answer = stx.compute(query, limits=LIMITS, return_result=True)
    assert answer.status == stx.Status.VIOLATED and np.isnan(array(answer.value)).all()


def test_complex_factored_spectral_sandwich(backend):
    _, xp = backend
    rng = np.random.default_rng(932)
    a = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
    b = rng.normal(size=(3, 2)) - 1j * rng.normal(size=(3, 2))
    cross = stx.kron(stx.dense(xp(a)), stx.dense(xp(b)))
    u = stx.kron(stx.fourier(3), stx.fourier(2))
    values = np.arange(1.0, 7.0)
    c = u @ stx.diag(xp(values), stx.positive_definite) @ u.H
    f = stx.factor(c, serve=(stx.solve, stx.logdet))
    basis = array(u.matvec(xp(np.eye(6))))
    matrix = basis @ np.diag(values) @ basis.conj().T
    x = np.kron(a, b)
    expected = np.diag(x @ np.linalg.solve(matrix, x.conj().T))
    checked(stx.diagonal(cross @ stx.inv(f) @ cross.H), expected)


def test_axis_wiring_composes_with_structured_maps(backend):
    _, convert = backend
    p = stx.axis_permutation((2, 3), (1, 0))
    perm = permutation_matrix((2, 3), (1, 0))
    f = stx.fourier(3)
    fft = np.fft.fft(np.eye(3), axis=0, norm="ortho")
    d = np.diag([1.0, 3.0])
    k = stx.kron(stx.dense(convert(d)), f)
    rhs = np.arange(6.0) + 1j
    for op, ref in ((p @ k, perm @ np.kron(d, fft)), (k @ p, np.kron(d, fft) @ perm)):
        checked(op @ convert(rhs), ref @ rhs)
