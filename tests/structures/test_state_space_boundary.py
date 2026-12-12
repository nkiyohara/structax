"""Streaming boundaries, independent recurrences, and their complete AD paths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close

import structax as stx
from structax.ir import Region

LIMITS = stx.Limits(max_dense_entries=0)
KINDS = (
    "diagonal",
    "dense",
    "dplr",
    "householder",
    "wy",
    "mimo_diagonal",
    "mimo_dense",
    "lti_diagonal",
    "lti_dense",
    "lti_dplr",
    "lti_mimo",
)


def _data(kind, *, columns=2, complex_=False):
    rng = np.random.default_rng(910)
    n, r, p, q = 5, 3, 2, 2
    mimo = "mimo" in kind
    dense = kind in ("dense", "mimo_dense", "lti_dense")
    a = rng.normal(size=(n, r, r) if dense else (n, r)) / 5
    b = rng.normal(size=(n, r, p) if mimo else (n, r)) / 3
    c = rng.normal(size=(n, q, r) if mimo else (n, r)) / 3
    d = rng.normal(size=(n, q, p) if mimo else (n,)) / 4
    u = rng.normal(size=(n * (p if mimo else 1), columns))
    h = rng.normal(size=(r, columns))
    left, right = [rng.normal(size=(n, r, 2)) / 5 for _ in range(2)]
    arrays = (a, b, c, d, u, h, left, right)
    if complex_:
        arrays = tuple(x + 0.1j * rng.normal(size=x.shape) for x in arrays)
    return arrays


def _build(kind, data, lo, hi):
    a, b, c, d, _, _, left, right = data
    if kind.startswith("lti"):
        if kind == "lti_dense":
            transition = stx.dense(a[0])
        else:
            transition = stx.diag(a[0])
            if kind == "lti_dplr":
                transition -= stx.dense(left[0]) @ stx.dense(right[0]).H
        return stx.state_space.lti_state_space(transition, b[0], c[0], length=hi - lo, d=d[0])
    a, b, c, d, left, right = (x[lo:hi] for x in (a, b, c, d, left, right))
    if kind == "dplr":
        a = stx.state_space.diagonal_low_rank_transitions(a, left, right)
    elif kind == "householder":
        a = stx.state_space.householder_transitions(left, right[:, 0, :], a)
    elif kind == "wy":
        a = stx.state_space.compact_wy_transitions(left, right[:, :2, :], a)
    return stx.state_space.causal_state_space(a, b, c, d)


def _response(kind, data, split=False):
    u, h = data[4:6]
    n = data[0].shape[0]
    p = data[1].shape[-1] if "mimo" in kind else 1
    if split:
        first = stx.state_space.state_response(
            _build(kind, data, 0, 2), u[: 2 * p], initial_state=h
        )
        y1, mid = stx.compute(first, limits=LIMITS)
        second = stx.state_space.state_response(
            _build(kind, data, 2, n), u[2 * p :], initial_state=mid
        )
        y2, end = stx.compute(second, limits=LIMITS)
        return stx.kernels.concatenate((y1, y2, end))
    query = stx.state_space.state_response(_build(kind, data, 0, n), u, initial_state=h)
    y, end = stx.compute(query, limits=LIMITS)
    return stx.kernels.concatenate((y, end))


def _reference(kind, data):
    a, b, c, d, u, h, left, right = data
    n = len(a)
    h = h.copy()
    mimo = "mimo" in kind
    p = b.shape[-1] if mimo else 1
    u = u.reshape(n, p, -1)
    rows = []
    for t in range(n):
        j = 0 if kind.startswith("lti") else t
        at = a[j] if a.ndim == 3 else np.diag(a[j])
        if kind in ("dplr", "lti_dplr"):
            at -= left[j] @ right[j].conj().T
        if kind == "wy":
            at = at @ (np.eye(len(h)) - left[j] @ right[j, :2] @ left[j].conj().T)
        if kind == "householder":
            for k in range(2):
                y = left[j, :, k]
                at = at @ (np.eye(len(h)) - right[j, 0, k] * np.outer(y, y.conj()))
        if mimo:
            h = at @ h + b[j] @ u[t]
            rows.append(c[j] @ h + d[j] @ u[t])
        else:
            h = at @ h + b[j, :, None] * u[t]
            rows.append(c[j, None, :] @ h + d[j] * u[t])
    return np.concatenate((*rows, h))


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("kind", KINDS)
def test_streaming_primal_and_reference(backend, kind):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        convert = torch.tensor
    else:
        convert = np.asarray if backend == "numpy" else jnp.asarray
    data = _data(kind, complex_=True)
    with stx.use_backend(backend):
        arrays = tuple(map(convert, data))
        full = _response(kind, arrays)
        assert_close(full, _reference(kind, data), rtol=8e-15, atol=8e-15)
        assert_close(_response(kind, arrays, True), full, rtol=8e-15, atol=8e-15)
        zero = (*arrays[:5], arrays[5] * 0, *arrays[6:])
        y = _response(kind, zero)[: data[4].shape[0]]
        assert_close(
            y,
            stx.compute(stx.apply(_build(kind, arrays, 0, 5), arrays[4]), limits=LIMITS),
            rtol=8e-15,
            atol=8e-15,
        )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("complex_", [False, True])
def test_streaming_jax_jit_jvp_grad_vmap(kind, complex_):
    data = tuple(map(jnp.asarray, _data(kind, complex_=complex_)))
    directions = tuple(x / 7 + 0.03 for x in data)

    def full(x):
        return _response(kind, x)

    def chunk(x):
        return _response(kind, x, True)

    value, change = jax.jit(lambda x: jax.jvp(full, (x,), (directions,)))(data)
    chunk_value, chunk_change = jax.jit(lambda x: jax.jvp(chunk, (x,), (directions,)))(data)
    assert_close(chunk_value, value, rtol=8e-15, atol=8e-15)
    assert_close(chunk_change, change, rtol=8e-15, atol=8e-15)

    def loss(x, split):
        return jnp.sum(jnp.abs(_response(kind, x, split)) ** 2)

    gradients = jax.jit(jax.grad(lambda x: loss(x, False)))(data)
    chunk_gradients = jax.jit(jax.grad(lambda x: loss(x, True)))(data)
    for left, right in zip(gradients, chunk_gradients, strict=True):
        assert_close(left, right, rtol=2e-14, atol=2e-14)
    h = 1e-5
    plus = tuple(np.asarray(x + h * dx) for x, dx in zip(data, directions, strict=True))
    minus = tuple(np.asarray(x - h * dx) for x, dx in zip(data, directions, strict=True))
    assert_close(
        change, (_reference(kind, plus) - _reference(kind, minus)) / (2 * h), rtol=2e-10, atol=2e-10
    )
    batch = tuple(jnp.stack((x, x * 0.9)) for x in data)
    assert_close(
        jax.jit(jax.vmap(full))(batch), jax.jit(jax.vmap(chunk))(batch), rtol=2e-14, atol=2e-14
    )


@pytest.mark.torch
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("complex_", [False, True])
def test_streaming_torch_grad_and_jvp(kind, complex_):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        data = tuple(torch.tensor(x, requires_grad=True) for x in _data(kind, complex_=complex_))
        directions = tuple(x.detach() / 7 + 0.03 for x in data)
        full = _response(kind, data)
        chunk = _response(kind, data, True)
        grad = torch.autograd.grad((full.abs() ** 2).sum(), data, allow_unused=True)
        chunk_grad = torch.autograd.grad((chunk.abs() ** 2).sum(), data, allow_unused=True)
        for x, y in zip(grad, chunk_grad, strict=True):
            if x is None:
                assert y is None
            else:
                assert_close(x, y, rtol=2e-14, atol=2e-14)
        # Forward AD through the public planned boundary, not finite differences.
        with torch.autograd.forward_ad.dual_level():
            dual = tuple(
                torch.autograd.forward_ad.make_dual(x, dx)
                for x, dx in zip(data, directions, strict=True)
            )
            first = torch.autograd.forward_ad.unpack_dual(_response(kind, dual)).tangent
            second = torch.autograd.forward_ad.unpack_dual(_response(kind, dual, True)).tangent
            assert_close(first, second, rtol=2e-14, atol=2e-14)


def _instructions(body):
    for ins in body:
        yield ins
        for arg in ins.inputs:
            if isinstance(arg, Region):
                yield from _instructions(arg.body)


def test_joint_response_has_one_scan_and_is_inspectable():
    data = tuple(map(jnp.asarray, _data("dplr")))
    query = stx.state_space.state_response(
        _build("dplr", data, 0, 5), data[4], initial_state=data[5]
    )
    plan = stx.plan(query, limits=LIMITS)
    assert sum(ins.op == "_semiseparable_scan" for ins in _instructions(plan._program.body)) == 1
    assert stx.explain(query, limits=LIMITS)
    assert stx.cost(query, limits=LIMITS)
    assert plan._forward.program
    assert plan._reverse.scalar_program


@pytest.mark.parametrize("kind", ["diagonal", "mimo_diagonal", "lti_diagonal"])
@pytest.mark.parametrize("columns", [0, 1, 2])
def test_empty_and_singleton(kind, columns):
    data = tuple(map(jnp.asarray, _data(kind, columns=columns)))
    p = data[1].shape[-1] if "mimo" in kind else 1
    for n in (0, 1):
        op = _build(kind, data, 0, n)
        u, h = data[4][: n * p], data[5]
        if columns == 1:
            u, h = u[:, 0], h[:, 0]
        query = stx.state_space.state_response(op, u, initial_state=h)
        y, terminal = stx.compute(query, limits=LIMITS)
        assert y.shape == u.shape
        if not n:
            assert_close(terminal, h, rtol=8e-15, atol=8e-15)
        assert stx.plan(query, limits=LIMITS)._forward.program
        assert stx.plan(query, limits=LIMITS)._reverse.scalar_program


def test_boundary_requires_complete_transitions():
    a = jnp.full((2, 2), 0.5)
    b = jnp.ones((3, 2))
    op = stx.state_space.causal_state_space(a, b, b)
    with pytest.raises(ValueError, match="all T transitions"):
        stx.state_space.state_response(op, jnp.zeros(3), initial_state=jnp.ones(2))
    with pytest.raises(ValueError, match="initial_state"):
        stx.state_space.state_response(op, jnp.ones(3), initial_state=jnp.ones(3))
    with pytest.raises(ValueError, match="orientation"):
        stx.state_space.state_response(op.H, jnp.ones(3))
    with pytest.raises(TypeError, match="recurrence"):
        stx.state_space.state_response(stx.identity(3), jnp.ones(3))


@pytest.mark.parametrize("kind", KINDS)
def test_numpy_streaming_differential_reference(kind):
    """NumPy has no native AD; compare its differences with the JAX planned JVP."""
    data = _data(kind)
    directions = tuple(x / 7 + 0.03 for x in data)
    h = 2e-4
    with stx.use_backend("numpy"):
        samples = []
        for k in (-2, -1, 1, 2):
            point = tuple(x + k * h * dx for x, dx in zip(data, directions, strict=True))
            full, chunk = _response(kind, point), _response(kind, point, True)
            assert_close(full, chunk, rtol=8e-15, atol=8e-15)
            samples.append(full)
    difference = (samples[0] - 8 * samples[1] + 8 * samples[2] - samples[3]) / (12 * h)
    data, directions = tuple(map(jnp.asarray, data)), tuple(map(jnp.asarray, directions))
    derivative = jax.jvp(lambda x: _response(kind, x), (data,), (directions,))[1]
    assert_close(difference, derivative, rtol=3e-11, atol=3e-11)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_rectangular_mimo_vector_boundary(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        convert = torch.tensor
    else:
        convert = np.asarray if backend == "numpy" else jnp.asarray
    a, b, c, d, u, h, left, right = _data("mimo_dense", columns=1)
    c = np.concatenate((c, c[:, :1]), axis=1)
    d = np.concatenate((d, d[:, :1]), axis=1)
    oracle = (a, b, c, d, u, h, left, right)
    data = (a, b, c, d, u[:, 0], h[:, 0], left, right)
    with stx.use_backend(backend):
        arrays = tuple(map(convert, data))
        assert_close(
            _response("mimo_dense", arrays),
            _reference("mimo_dense", oracle)[:, 0],
            rtol=8e-15,
            atol=8e-15,
        )
        assert_close(
            _response("mimo_dense", arrays, True),
            _response("mimo_dense", arrays),
            rtol=8e-15,
            atol=8e-15,
        )
        if backend == "jax":
            direction = tuple(x / 7 for x in arrays)
            full = jax.jvp(lambda x: _response("mimo_dense", x), (arrays,), (direction,))[1]
            chunk = jax.jvp(lambda x: _response("mimo_dense", x, True), (arrays,), (direction,))[1]
            assert_close(full, chunk, rtol=8e-15, atol=8e-15)
            for split in (False, True):
                derivative = jax.grad(lambda x: jnp.sum(_response("mimo_dense", x, split)))(arrays)
                assert_close(
                    sum(jnp.sum(x * dx) for x, dx in zip(derivative, direction, strict=True)),
                    jnp.sum(full),
                    rtol=8e-15,
                    atol=8e-15,
                )


def test_zero_default_boundary_and_block_final_transition():
    b = jnp.ones((3, 2, 1))
    c = jnp.ones((3, 1, 2))
    # T-1 transitions suffice for ordinary application with zero initial state.
    op = stx.state_space.block_causal_state_space(jnp.full((2, 2), 0.5), b, c)
    with pytest.raises(ValueError, match="all T transitions"):
        stx.state_space.state_response(op, jnp.ones(3))
    assert_close(
        stx.compute(stx.apply(op, jnp.array([1.0, 2.0, 3.0])), limits=LIMITS, errors="raise"),
        [2, 5, 8.5],
        rtol=8e-15,
        atol=8e-15,
    )
    scalar = stx.state_space.causal_state_space(None, b[:, :, 0], c[:, 0, :])
    y, h = stx.compute(stx.state_space.state_response(scalar, jnp.ones(3)), limits=LIMITS)
    assert_close(y, [2, 4, 6], rtol=8e-15, atol=8e-15)
    assert_close(h, [3, 3], rtol=8e-15, atol=8e-15)


@pytest.mark.parametrize("stationary", [False, True])
def test_explicit_channel_preserves_state_timing(stationary):
    with stx.use_backend("numpy"):
        a, b, c, d, u, h, *_ = _data("dense")
        if stationary:
            transition = stx.dense(a[0])
            scalar = stx.state_space.lti_state_space(transition, b[0], c[0], length=len(b), d=d[0])
            block = stx.state_space.lti_state_space(
                transition, b[0, :, None], c[0, None, :], length=len(b), d=d[0]
            )
        else:
            scalar = stx.state_space.causal_state_space(a, b, c, d)
            block = stx.state_space.causal_state_space(
                a, b[:, :, None], c[:, None, :], d[:, None, None]
            )

        def response(op):
            return stx.compute(
                stx.state_space.state_response(op, u, initial_state=h),
                limits=LIMITS,
                errors="raise",
            )

        for x, y in zip(response(scalar), response(block), strict=True):
            assert_close(x, y, rtol=8e-15, atol=8e-15)


def test_stationary_actions_preserve_implicit_operators():
    calls = []

    def action(x, matrix):
        calls.append(x.shape)
        return matrix @ x

    with stx.use_backend("numpy"):
        a = np.diag([0.3, -0.25, 0.8])
        d = np.array([[2.0, 0.5], [0.5, 1.0]])

        def make(m):
            return stx.linear(action, m.shape, m.dtype, inputs=(m,), adjoint=action)

        transition, direct = make(a), make(d)
        b, c = np.eye(3, 2), np.eye(2, 3)
        op = stx.state_space.lti_state_space(transition, b, c, length=4, d=direct)
        assert op.transitions is transition and op.d is direct and not calls
        x = np.arange(8.0)
        h = np.ones(3)
        rows = []
        for u in x.reshape(4, 2):
            h = a @ h + b @ u
            rows.append(c @ h + d @ u)
        query = stx.state_space.state_response(op, x, initial_state=np.ones(3))
        y, terminal = stx.compute(
            query, limits=stx.Limits(max_dense_entries=0, max_column_loops=0), errors="raise"
        )
        assert_close(y, np.concatenate(rows), rtol=8e-15, atol=8e-15)
        assert_close(terminal, h, rtol=8e-15, atol=8e-15)


def test_stationary_diagonal_feedthrough_solve():
    with stx.use_backend("numpy"):
        a = stx.state_space.lti_state_space(
            stx.diag(np.array([0.3, -0.25])),
            np.eye(2),
            np.eye(2),
            length=2,
            d=stx.diag(np.array([2.0, 1.0])),
        )
        diag = np.diag([3.0, 2.0])
        matrix = np.block([[diag, np.zeros((2, 2))], [np.diag([0.3, -0.25]), diag]])
        rhs = np.arange(4.0)
        result = stx.results(
            stx.solve(a, rhs), limits=stx.Limits(max_dense_entries=0, max_column_loops=0)
        )
        assert_close(result.unwrap(), np.linalg.solve(matrix, rhs), rtol=8e-15, atol=8e-15)
