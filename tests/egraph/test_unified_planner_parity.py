"""Public planning contracts for tensor contractions and structured queries."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx


def _assert_tensor_value(actual, expected, like):
    assert isinstance(actual, type(like))
    actual, expected = to_host_array(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=3e-6)


@pytest.mark.parametrize(
    ("equation", "shapes", "outputs", "inputs"),
    [
        pytest.param(",ij,ji->", ((), (2, 3), (3, 2)), (), (), id="scalar"),
        pytest.param("bii,i->b", ((2, 3, 3), (3,)), (2,), (), id="vector"),
        pytest.param("ij,jk->ik", ((2, 3), (3, 4)), (2,), (4,), id="matrix"),
        pytest.param("ij,k->ijk", ((2, 3), (4,)), (2, 3, 4), (), id="rank-three-state"),
        pytest.param("bij,jk->bi|k", ((2, 3, 4), (4, 5)), (2, 3), (5,), id="rank-three-cut"),
    ],
)
def test_tensor_einsum_public_values(backend, equation, shapes, outputs, inputs):
    operands = tuple(
        np.arange(np.prod(shape, dtype=int), dtype=np.float32).reshape(shape) / 8 - k - 0.5
        for k, shape in enumerate(shapes)
    )
    arrays = tuple(map(backend.array, operands))
    network = stx.einsum(equation, *arrays)
    assert isinstance(network, stx.tensor_ops.TensorNetwork)
    assert network.outputs.shape == outputs
    assert network.inputs.shape == inputs
    expected = np.einsum(equation.replace("|", ""), *operands)
    _assert_tensor_value(stx.compute(network), expected, arrays[0])
    assert stx.results(network).ok


def test_weighted_wire_repeats_coordinates_and_sums_once(backend):
    weights = np.array([2 + 1j, -3j, -4 + 2j], dtype=np.complex64)
    weight = backend.array(weights)
    wire = stx.tensor_ops.TensorNetwork.from_wire(
        stx.tensor_ops.Axis(3), outputs=2, inputs=1, weight=weight
    )
    expected = np.zeros((3, 3, 3), dtype=weights.dtype)
    i = np.arange(weights.size)
    expected[i, i, i] = weights
    _assert_tensor_value(stx.compute(wire), expected, weight)
    _assert_tensor_value(
        stx.compute(stx.tensor_ops.sum(wire, axis=(0, 2))), expected.sum(axis=(0, 2)), weight
    )
    _assert_tensor_value(stx.compute(stx.tensor_ops.sum(wire)), weights.sum(), weight)


@pytest.mark.parametrize("shape", [(0, 2), (2, 0)])
def test_empty_tensor_network_values_and_contractions(backend, shape):
    x = np.empty(shape, dtype=np.float32)
    a = backend.array(x)
    for equation, operands, reference in (
        ("ij->ij", (a,), (x,)),
        ("ij->ji", (a,), (x,)),
        ("ij,kj->ik", (a, a), (x, x)),
        ("ij,il->jl", (a, a), (x, x)),
    ):
        _assert_tensor_value(
            stx.compute(stx.einsum(equation, *operands)), np.einsum(equation, *reference), a
        )


_TENSOR_NUMPY_BUILDERS = {
    "tensordot": lambda api, x: api.tensordot(x, x + 1, axes=([0], [0])),
    "inner": lambda api, x: api.inner(x, x + 1),
    "outer": lambda api, x: api.outer(x[0], x[1]),
    "zeros": lambda api, x: api.zeros((2, 3), dtype=np.int32),
    "zeros_like": lambda api, x: api.zeros_like(x),
    "ones": lambda api, x: api.ones((3,), dtype=np.float32),
    "ones_like": lambda api, x: api.ones_like(x),
    "broadcast_to": lambda api, x: api.broadcast_to(x[:1], (2, 2, 3)),
    "repeat": lambda api, x: api.repeat(x, 2, axis=-1),
    "tile": lambda api, x: api.tile(x, (2, 1)),
    "moveaxis": lambda api, x: api.moveaxis(x, (0, 1), (1, 0)),
    "swapaxes": lambda api, x: api.swapaxes(x, -1, 0),
    "squeeze": lambda api, x: api.squeeze(x[:, None, :], axis=1),
    "expand_dims": lambda api, x: api.expand_dims(x, (1, -1)),
    "reshape": lambda api, x: api.reshape(x, (6,)),
    "flip": lambda api, x: api.flip(x, (0, 1)),
    "roll": lambda api, x: api.roll(x, (1, -1), axis=(0, 1)),
    "pad": lambda api, x: api.pad(x, ((1, 0), (0, 2))),
    "concatenate": lambda api, x: api.concatenate((x, x + 1), axis=1),
    "stack": lambda api, x: api.stack((x, x + 1), axis=-1),
    "diff": lambda api, x: api.diff(x, 2, axis=1),
    "cumsum": lambda api, x: api.cumsum(x, axis=0),
    "sum": lambda api, x: api.sum(x, axis=1),
    "mean": lambda api, x: api.mean(x, axis=0),
    "multiply": lambda api, x: api.multiply(x, x[0]),
}


@pytest.mark.parametrize("name", _TENSOR_NUMPY_BUILDERS)
def test_numpy_style_tensor_builder_matches_numpy(backend, name):
    build = _TENSOR_NUMPY_BUILDERS[name]
    x = np.array([[1, -2, 3], [4, 7, -6]], dtype=np.float32)
    a = backend.array(x)
    network = build(stx.tensor_ops, a)
    assert isinstance(network, stx.tensor_ops.TensorNetwork)
    _assert_tensor_value(stx.compute(network), build(np, x), a)


@pytest.mark.parametrize(
    ("build", "reference"),
    [
        pytest.param(lambda n: stx.structures.reversal(n), np.flip, id="reversal"),
        pytest.param(
            lambda n: stx.structures.cyclic_shift(n, -2),
            lambda x: np.roll(x, -2),
            id="cyclic-shift",
        ),
        pytest.param(
            lambda n: stx.structures.zero_padding(n, (1, 2)),
            lambda x: np.pad(x, (1, 2)),
            id="zero-padding",
        ),
        pytest.param(
            lambda n: stx.structures.finite_difference(n, 2, dtype=np.float32),
            lambda x: np.diff(x, n=2),
            id="finite-difference",
        ),
        pytest.param(
            lambda n: stx.structures.prefix_sum(n, dtype=np.float32), np.cumsum, id="prefix-sum"
        ),
    ],
)
def test_size_builder_action_matches_numpy(backend, build, reference):
    x = np.array([1, -3, 2, 8, -5], dtype=np.float32)
    a = backend.array(x)
    _assert_tensor_value(stx.compute(stx.apply(build(x.size), a)), reference(x), a)


@stx.compute
def _tensor_quadratic_rows(x, weights):
    diagonal = stx.tensor_ops.TensorNetwork.from_wire(
        stx.tensor_ops.Axis(weights.shape[0]), weight=weights
    )
    return stx.einsum("ij,jk,ik->i", x, diagonal, x)


def test_tensor_network_jax_jit_vmap_grad_and_jvp():
    x = np.array([[1.0, -2.0, 3.0], [4.0, 0.5, -1.0]], dtype=np.float32)
    weights = np.array([0.25, 2.0, -0.5], dtype=np.float32)
    dx = np.array([[1.0, 3.0, -2.0], [-1.0, 2.0, 0.5]], dtype=np.float32)
    dw = np.array([1.0, -0.25, 0.5], dtype=np.float32)
    xs, ws = np.stack((x, x + 1)), np.stack((weights, weights - 1))
    with stx.use_backend("jax"):
        a, w = jnp.asarray(x), jnp.asarray(weights)
        run = jax.jit(_tensor_quadratic_rows)
        _assert_tensor_value(run(a, w), (x**2 * weights).sum(1), a)
        _assert_tensor_value(
            jax.jit(jax.vmap(_tensor_quadratic_rows))(jnp.asarray(xs), jnp.asarray(ws)),
            (xs**2 * ws[:, None, :]).sum(2),
            a,
        )

        def loss(a, w):
            return _tensor_quadratic_rows(a, w).sum()

        grad_x, grad_w = jax.jit(jax.grad(loss, argnums=(0, 1)))(a, w)
        _assert_tensor_value(grad_x, 2 * x * weights, a)
        _assert_tensor_value(grad_w, (x**2).sum(0), a)
        primal, tangent = jax.jvp(run, (a, w), (jnp.asarray(dx), jnp.asarray(dw)))
        _assert_tensor_value(primal, (x**2 * weights).sum(1), a)
        _assert_tensor_value(tangent, (2 * x * dx * weights + x**2 * dw).sum(1), a)


@pytest.mark.torch
def test_tensor_network_torch_fullgraph_and_autograd():
    torch = pytest.importorskip("torch")
    x = np.array([[1.0, -2.0, 3.0], [4.0, 0.5, -1.0]], dtype=np.float32)
    weights = np.array([0.25, 2.0, -0.5], dtype=np.float32)
    with stx.use_backend("torch"):
        compiled = torch.compile(
            _tensor_quadratic_rows, backend="aot_eager", fullgraph=True, isolate_recompiles=True
        )
        for run, data, coefficients in (
            (_tensor_quadratic_rows, x, weights),
            (compiled, x, weights),
            (compiled, x + 1, weights - 1),
        ):
            a = torch.tensor(data, requires_grad=True)
            w = torch.tensor(coefficients, requires_grad=True)
            actual = run(a, w)
            grad_x, grad_w = torch.autograd.grad(actual.sum(), (a, w))
            _assert_tensor_value(actual, (data**2 * coefficients).sum(1), a)
            _assert_tensor_value(grad_x, 2 * data * coefficients, a)
            _assert_tensor_value(grad_w, (data**2).sum(0), a)


_NO_FORM = stx.Limits(max_dense_entries=0, max_column_loops=0)


@pytest.fixture
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def _value_flops(cost):
    return cost.factor.flops + sum(work.flops for work in cost.queries.values())


def test_disconnected_einsum_solves_and_computes_kronecker_logdet(numpy_backend):
    a = np.array([[3.0, 0.7], [0.7, 2.0]])
    b = np.array([[2.0, 0.2, 0.1], [0.2, 3.0, 0.3], [0.1, 0.3, 1.0]])
    y = np.arange(1.0, 7.0).reshape(2, 3)
    tensor = stx.einsum(
        "ij,kl->ikjl", stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite)
    )
    k = stx.tensor_ops.as_operator(tensor, out_axes=(0, 1), in_axes=(2, 3))
    queries = stx.solve(k, y), stx.logdet(k)
    limits = stx.Limits(max_dense_entries=b.size, max_column_loops=0)

    assert "kron" in stx.explain(queries, limits=limits, brief=True).lower()
    solution, logdet = stx.compute(queries, limits=limits, errors="raise")
    reference = np.kron(a, b)
    np.testing.assert_allclose(solution, np.linalg.solve(reference, y.ravel()).reshape(y.shape))
    np.testing.assert_allclose(logdet, np.linalg.slogdet(reference)[1])


def test_positive_rank_two_network_shares_woodbury_work_between_solve_and_logdet(numpy_backend):
    rng = np.random.default_rng(11)
    u = 0.2 * (rng.normal(size=(12, 2)) + 1j * rng.normal(size=(12, 2)))
    diagonal = np.linspace(1.0, 2.0, len(u))
    y = rng.normal(size=len(u))
    update = stx.einsum("ir,jr->i|j", u, u.conj())
    operator = stx.assume(stx.diag(diagonal, stx.positive_definite) + update, stx.positive_definite)
    queries = stx.solve(operator, y), stx.logdet(operator)
    limits = stx.Limits(max_dense_entries=4, max_column_loops=0)

    plan = stx.plan(queries, limits=limits)
    assert "woodbury" in plan.explain(brief=True).lower()
    joint = plan.cost()
    separate = [stx.cost(query, limits=limits) for query in queries]
    assert joint.factor.flops > 0
    assert _value_flops(joint) < sum(map(_value_flops, separate))

    solution, logdet = stx.compute(queries, limits=limits, errors="raise")
    reference = np.diag(diagonal) + u @ u.conj().T
    np.testing.assert_allclose(solution, np.linalg.solve(reference, y))
    np.testing.assert_allclose(logdet, np.linalg.slogdet(reference)[1])


def test_isometric_congruence_uses_the_small_core_for_singular_values(numpy_backend):
    rng = np.random.default_rng(12)
    q, _ = np.linalg.qr(rng.normal(size=(13, 2)) + 1j * rng.normal(size=(13, 2)))
    m = np.array([[3.0, 0.4j], [0.7, -2.0]])
    basis = stx.einsum("ia->i|a", stx.orthonormal(q))
    operator = basis @ stx.einsum("ab->a|b", m) @ basis.H
    queries = stx.svdvals(operator), stx.trace(operator)

    plan = stx.plan(queries, limits=_NO_FORM)
    assert _value_flops(plan.cost()) < q.shape[0] ** 2
    singular_values, trace = stx.compute(queries, limits=_NO_FORM, errors="raise")
    np.testing.assert_allclose(singular_values[:2], np.linalg.svd(m, compute_uv=False))
    np.testing.assert_allclose(singular_values[2:], np.zeros(q.shape[0] - 2), atol=1e-12)
    np.testing.assert_allclose(trace, np.trace(q @ m @ q.conj().T))


def test_einsum_wrapped_circulant_keeps_fourier_solve_and_logdet(numpy_backend):
    column = np.array([4.0, -0.8, 0.4, 0.0, 0.0, 0.0, 0.4, -0.8])
    matrix = column[(np.arange(column.size)[:, None] - np.arange(column.size)) % column.size]
    operator = stx.einsum("ij->ij", stx.circulant(column, stx.positive_definite))
    y = np.linspace(-1.0, 2.0, column.size)
    queries = operator @ y, stx.solve(operator, y), stx.logdet(operator)

    assert stx.plan(queries, limits=_NO_FORM).exact
    applied, solution, logdet = stx.compute(queries, limits=_NO_FORM, errors="raise")
    np.testing.assert_allclose(applied, matrix @ y)
    np.testing.assert_allclose(solution, np.linalg.solve(matrix, y))
    np.testing.assert_allclose(logdet, np.linalg.slogdet(matrix)[1])


def _wrapped_toeplitz(n):
    column = 0.35 ** np.arange(n)
    indices = np.arange(n)
    matrix = column[np.abs(indices[:, None] - indices)]
    return stx.einsum("ij->ij", stx.toeplitz(column, stx.positive_definite)), matrix


def test_einsum_wrapped_toeplitz_keeps_matrix_free_action_and_solve(numpy_backend):
    n = 64
    operator, matrix = _wrapped_toeplitz(n)
    y = np.linspace(1.0, 2.0, n)
    apply = operator @ y

    assert _value_flops(stx.cost(apply, limits=_NO_FORM)) < n**2
    applied, solution = stx.compute(
        (apply, stx.solve(operator, y)), limits=_NO_FORM, errors="raise"
    )
    np.testing.assert_allclose(applied, matrix @ y)
    np.testing.assert_allclose(solution, np.linalg.solve(matrix, y), rtol=2e-7)


@pytest.mark.parametrize(
    "limits",
    [
        pytest.param(stx.Limits(max_dense_entries=12**2), id="dense-allowed"),
        pytest.param(_NO_FORM, id="matrix-free"),
    ],
)
def test_einsum_wrapped_toeplitz_keeps_exact_logdet(numpy_backend, limits):
    operator, matrix = _wrapped_toeplitz(12)
    logdet = stx.compute(stx.logdet(operator), limits=limits, errors="raise")
    np.testing.assert_allclose(logdet, np.linalg.slogdet(matrix)[1])


def _check_factored_actions(operator, matrix):
    x = np.linspace(-1.0, 1.0, matrix.shape[1])
    y = np.linspace(1.0, -2.0, matrix.shape[0])
    queries = operator @ x, operator.H @ y
    applied, adjoint = stx.compute(queries, limits=_NO_FORM, errors="raise")
    np.testing.assert_allclose(applied, matrix @ x, atol=1e-12)
    np.testing.assert_allclose(adjoint, matrix.conj().T @ y, atol=1e-12)


def test_rowwise_kron_contracts_both_sides_without_forming_rows(numpy_backend):
    rng = np.random.default_rng(13)
    a = rng.normal(size=(9, 2)) + 1j * rng.normal(size=(9, 2))
    b = rng.normal(size=(9, 3))
    matrix = np.stack([np.kron(left, right) for left, right in zip(a, b, strict=True)])
    _check_factored_actions(stx.tensor_ops.rowwise_kron(a, b), matrix)


def test_cp_unfold_contracts_weighted_factors_in_requested_mode_order(numpy_backend):
    rng = np.random.default_rng(14)
    a, b, c = (rng.normal(size=(n, 2)) for n in (3, 4, 5))
    weights = np.array([1.5, -0.6j])
    operator = stx.tensor_ops.cp_unfold((a, b, c), weights, row_modes=(2, 0))
    tensor = np.einsum("ir,jr,kr,r->ijk", a, b, c, weights)
    _check_factored_actions(operator, tensor.transpose(2, 0, 1).reshape(15, 4))


def test_tucker_unfold_contracts_the_core_in_requested_mode_order(numpy_backend):
    rng = np.random.default_rng(15)
    a, b, c = (rng.normal(size=shape) for shape in ((3, 2), (5, 3), (4, 2)))
    core = rng.normal(size=(2, 3, 2)) + 1j * rng.normal(size=(2, 3, 2))
    operator = stx.tensor_ops.tucker_unfold(core, (a, b, c), row_modes=(2, 0))
    tensor = np.einsum("pqr,ip,jq,kr->ijk", core, a, b, c)
    _check_factored_actions(operator, tensor.transpose(2, 0, 1).reshape(12, 5))


def test_axis_permutation_applies_and_solves_without_arithmetic(numpy_backend):
    shape, axes = (2, 3, 4), (2, 0, 1)
    operator = stx.tensor_ops.axis_permutation(shape, axes)
    x = np.arange(24.0)
    y = x.reshape(shape).transpose(axes).ravel()
    queries = operator @ x, stx.solve(operator, y)

    cost = stx.cost(queries, limits=_NO_FORM)
    assert cost.factor.flops == 0
    assert all(work.flops == 0 for work in cost.queries.values())
    applied, solved = stx.compute(queries, limits=_NO_FORM, errors="raise")
    np.testing.assert_array_equal(applied, y)
    np.testing.assert_array_equal(solved, x)


def test_partial_trace_contracts_a_subsystem_of_an_einsum_operator(numpy_backend):
    a = np.array([[1.0, 2.0], [3.0, -1.0]])
    b = np.array([[2.0, 5.0, 0.0], [4.0, -1.0, 1.0], [0.0, 8.0, 3.0]])
    k = stx.einsum("ia,jb->ij|ab", a, b)
    reduced = stx.tensor_ops.partial_trace(k, shape=(2, 3), axes=1)
    x = np.array([-1.0, 2.0])
    query = reduced @ x

    reference = np.trace(np.kron(a, b).reshape(2, 3, 2, 3), axis1=1, axis2=3)
    np.testing.assert_allclose(stx.compute(query, limits=_NO_FORM, errors="raise"), reference @ x)


def test_multiply_keeps_low_rank_hadamard_action_and_diagonal(numpy_backend):
    rng = np.random.default_rng(16)
    a, b, c, d = (rng.normal(size=(12, 2)) for _ in range(4))
    left = stx.dense(a) @ stx.dense(b).H
    right = stx.dense(c) @ stx.dense(d).H
    operator = stx.tensor_ops.multiply(left, right)
    x = rng.normal(size=12)
    queries = operator @ x, stx.diagonal(operator)

    applied, diagonal = stx.compute(queries, limits=_NO_FORM, errors="raise")
    matrix = (a @ b.T) * (c @ d.T)
    np.testing.assert_allclose(applied, matrix @ x)
    np.testing.assert_allclose(diagonal, matrix.diagonal())


def test_joint_network_solve_and_logdet_share_one_cholesky():
    matrix = np.array([[5.0, 1.0, -0.5], [1.0, 3.0, 0.25], [-0.5, 0.25, 2.0]])
    rhs = np.array([2.0, -1.0, 3.0])
    with stx.use_backend("numpy"):
        network = stx.assume(stx.einsum("ij->ij", matrix), stx.positive_definite)
        queries = stx.solve(network, rhs), stx.logdet(network)
        with stx.api.record_plans() as recording:
            solution, logdet = stx.compute(queries)
        (joint,) = recording.plans
        cost = stx.cost(queries)
        separate = [stx.cost(q) for q in queries]

    np.testing.assert_allclose(solution, np.linalg.solve(matrix, rhs))
    np.testing.assert_allclose(logdet, np.linalg.slogdet(matrix)[1])
    assert joint.diagram().to_mermaid().count('["cholesky') == 1
    assert cost == joint.cost()
    assert cost.factor.flops > 0
    assert _value_flops(cost) < sum(map(_value_flops, separate))


@pytest.mark.parametrize(
    ("diagonal", "status"),
    [([3.0, 2.0], stx.Status.OK), ([-3.0, -2.0], stx.Status.VIOLATED)],
    ids=["positive-definite", "violated-promise"],
)
def test_retained_network_factor_preserves_values_and_local_status(diagonal, status):
    matrix = np.diag(diagonal)
    rhs = np.array([2.0, -3.0])
    with stx.use_backend("numpy"):
        network = stx.assume(stx.einsum("ij->ij", matrix), stx.positive_definite)
        factor = stx.factor(network, for_queries=(stx.solve, stx.logdet))
        matrix[:] = np.eye(2)
        solution, logdet, sibling = stx.results(
            (stx.solve(factor, rhs), stx.logdet(factor), stx.einsum("i,i->", rhs, rhs))
        )

    assert factor.status == solution.status == logdet.status == status
    assert sibling.status == stx.Status.OK
    np.testing.assert_allclose(sibling.value, rhs @ rhs)
    if status == stx.Status.OK:
        np.testing.assert_allclose(solution.value, rhs / diagonal)
        np.testing.assert_allclose(logdet.value, np.log(diagonal).sum())
    else:
        assert np.isnan(solution.value).all()
        assert np.isnan(logdet.value)


@pytest.fixture
def mixed_jax_precision():
    with jax.enable_x64(), stx.use_backend("jax"):
        yield


def _assert_mixed_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11, equal_nan=False)


@stx.compute
def _eigenpairs(a):
    return stx.eigenpairs(stx.dense(a, stx.hermitian))


@stx.compute
def _mixed_eigenpairs(a, b):
    return _eigenpairs.build_queries(a), stx.einsum("ii->", b)


@pytest.mark.usefixtures("mixed_jax_precision")
@pytest.mark.parametrize("middle", [2.0, 3.0], ids=["repeated", "separated"])
def test_mixed_eigenpairs_preserve_values_and_derivatives(middle):
    spectrum = np.array([2.0, middle, 5.0])
    a, b = jnp.diag(jnp.asarray(spectrum)), jnp.array([[3.0, 5.0], [1.0, 4.0]])
    da = jnp.array([[1.0, 2.0, 3.0], [2.0, -2.0, 4.0], [3.0, 4.0, 0.5]])
    db = jnp.array([[1.5, 2.0], [3.0, -0.5]])
    (values, vectors), trace = _mixed_eigenpairs(a, b)
    _assert_mixed_close(values, spectrum)
    _assert_mixed_close(vectors.T @ vectors, np.eye(3))
    _assert_mixed_close(a @ vectors, vectors * values)
    solo_values, solo_vectors = _eigenpairs(a)
    _assert_mixed_close(values, solo_values)
    _assert_mixed_close(
        vectors[:, :2] @ vectors[:, :2].T, solo_vectors[:, :2] @ solo_vectors[:, :2].T
    )
    _assert_mixed_close(trace, np.trace(b))

    _, ((dvalues, dvectors), dtrace) = jax.jvp(_mixed_eigenpairs, (a, b), (da, db))
    _, pullback = jax.vjp(_mixed_eigenpairs, a, b)
    weights = jnp.array([2.0, -1.0, 4.0])
    columns = jnp.array([[0.0, 2.0, 5.0], [-3.0, 0.0, 7.0], [1.0, -4.0, 0.0]])
    grad_a, grad_b = pullback(((weights, columns), jnp.asarray(3.0)))
    _, (solo_dvalues, solo_dvectors) = jax.jvp(_eigenpairs, (a,), (da,))
    _, solo_pullback = jax.vjp(_eigenpairs, a)
    (solo_grad_a,) = solo_pullback((weights, columns))
    for actual, standalone in (
        (dvalues, solo_dvalues),
        (dvectors, solo_dvectors),
        (grad_a, solo_grad_a),
    ):
        np.testing.assert_allclose(actual, standalone, equal_nan=True)
    _assert_mixed_close(dtrace, np.trace(db))
    _assert_mixed_close(grad_b, 3.0 * np.eye(2))

    if middle == spectrum[0]:
        assert np.isnan(dvalues).all()
        assert np.isnan(dvectors).all()
        assert np.isnan(grad_a).all()
        inactive, _ = pullback(
            ((jnp.zeros_like(weights), jnp.zeros_like(columns)), jnp.asarray(3.0))
        )
        _assert_mixed_close(inactive, np.zeros((3, 3)))
    else:
        projected = np.asarray(vectors.T @ da @ vectors)
        gaps = spectrum[None, :] - spectrum[:, None]
        np.fill_diagonal(gaps, 1.0)
        rotation = projected / gaps
        np.fill_diagonal(rotation, 0.0)
        dual = np.asarray(vectors.T @ columns) / gaps
        np.fill_diagonal(dual, 0.0)
        _assert_mixed_close(dvalues, np.diag(projected))
        _assert_mixed_close(dvectors, vectors @ rotation)
        _assert_mixed_close(grad_a, vectors @ (np.diag(weights) + (dual + dual.T) / 2) @ vectors.T)


@stx.compute
def _solve(k, y):
    return stx.solve(stx.dense(k, stx.positive_definite), y)


@stx.compute
def _solve_with_product(k, y, a, b):
    return _solve.build_queries(k, y), stx.einsum("ij,jk->ik", a, b)


@pytest.fixture
def mixed_solve_inputs(mixed_jax_precision):
    return (
        jnp.array([[4.0, 1.0], [1.0, 3.0]]),
        jnp.array([2.0, -1.0]),
        jnp.array([[1.0, 0.0, 2.0], [-1.0, 2.0, 3.0]]),
        jnp.array([[2.0, -1.0], [1.0, 2.0], [0.5, 3.0]]),
    )


def test_mixed_solve_and_einsum_match_independent_values_and_linearizations(mixed_solve_inputs):
    k, y, a, b = mixed_solve_inputs
    x, product = jax.jit(_solve_with_product)(k, y, a, b)
    solve, contract = _solve_with_product.build_queries(k, y, a, b)
    _assert_mixed_close(x, np.linalg.solve(k, y))
    _assert_mixed_close(x, stx.compute(solve))
    _assert_mixed_close(product, a @ b)
    _assert_mixed_close(product, stx.compute(contract))

    dk, dy = jnp.array([[0.5, 1.0], [1.0, -0.25]]), jnp.array([2.0, 0.5])
    da, db = jnp.arange(6.0).reshape(a.shape), jnp.arange(6.0).reshape(b.shape) - 2
    _, (dx, dproduct) = jax.jvp(_solve_with_product, (k, y, a, b), (dk, dy, da, db))
    _, solo_dx = jax.jvp(_solve, (k, y), (dk, dy))
    _assert_mixed_close(dx, solo_dx)
    _assert_mixed_close(dx, np.linalg.solve(k, dy - dk @ x))
    _assert_mixed_close(dproduct, da @ b + a @ db)

    _, pullback = jax.vjp(_solve_with_product, k, y, a, b)
    zx, zp = jnp.array([1.0, 3.0]), jnp.array([[1.0, -2.0], [3.0, 4.0]])
    grad_k, grad_y, grad_a, grad_b = pullback((zx, zp))
    _, solo_pullback = jax.vjp(_solve, k, y)
    solo_k, solo_y = solo_pullback(zx)
    _assert_mixed_close(grad_k, solo_k)
    _assert_mixed_close(grad_y, solo_y)
    adjoint = np.linalg.solve(k.T, zx)
    _assert_mixed_close(grad_k, -np.outer(adjoint, x))
    _assert_mixed_close(grad_y, adjoint)
    _assert_mixed_close(grad_a, zp @ b.T)
    _assert_mixed_close(grad_b, a.T @ zp)


def test_mixed_batch_keeps_failures_local_to_each_query_and_item(mixed_solve_inputs):
    k, y, a, b = mixed_solve_inputs
    matrices = jnp.stack((k, k.at[0, 0].set(-4.0), 2 * k))
    operands = jnp.stack((b, 2 * b, b.at[0, 0].set(jnp.nan)))
    batch = stx.batch(
        _solve_with_product.build_queries, matrices, y, a, operands, ndims=(1, 0, 0, 1)
    )
    x, product = stx.compute(batch)
    solve_status, product_status = (answer.status for answer in stx.results(batch))
    np.testing.assert_array_equal(solve_status, [stx.Status.OK, stx.Status.VIOLATED, stx.Status.OK])
    np.testing.assert_array_equal(
        product_status, [stx.Status.OK, stx.Status.OK, stx.Status.UNRESOLVED]
    )
    _assert_mixed_close(x[0], np.linalg.solve(k, y))
    _assert_mixed_close(x[2], np.linalg.solve(2 * k, y))
    _assert_mixed_close(product[:2], np.asarray(a) @ np.asarray(operands[:2]))
    assert np.isnan(x[1]).all() and np.isnan(product[2]).all()


@pytest.mark.parametrize("tune", [False, True], ids=["static", "tuned"])
def test_mixed_plan_round_trip_runs_on_new_values(mixed_solve_inputs, tmp_path, tune):
    k, y, a, b = mixed_solve_inputs
    plan = stx.plan(
        _solve_with_product.build_queries(k, y, a, b),
        tune=stx.api.Tuning(repeats=1, candidates=2) if tune else None,
    )
    if tune:
        assert plan.tuning.selected == min(plan.tuning.candidates, key=lambda c: c.seconds).index
    path = tmp_path / "mixed-plan.json"
    stx.serialization.save_plan(plan, path)
    restored = stx.serialization.load_plan(path)
    assert restored.tuning == plan.tuning
    assert stx.serialization.plan_summary(restored) == stx.serialization.plan_summary(plan)
    x, product = restored(_solve_with_product.build_queries(2 * k, -y, 3 * a, b))
    _assert_mixed_close(x, np.linalg.solve(2 * k, -y))
    _assert_mixed_close(product, (3 * a) @ b)


def test_record_plans_reports_one_mixed_execution(mixed_solve_inputs):
    queries = _solve_with_product.build_queries(*mixed_solve_inputs)
    plan = stx.plan(queries)
    with stx.api.record_plans() as report:
        stx.compute(queries)
    (call,) = report.calls
    assert report.plans == (plan,)
    assert call.cost == plan.cost()
    assert stx.positive_definite in {prop for _, prop in call.verified}
    assert not report.duplicate_factorizations


def test_record_plans_reports_a_duplicate_factor_across_mixed_and_standalone_calls(
    mixed_solve_inputs,
):
    k, y, a, b = mixed_solve_inputs
    with stx.api.record_plans() as report:
        _solve_with_product(k, y, a, b)
        _solve(k, 2 * y)
    assert [item.locations for item in report.duplicate_factorizations] == [
        tuple(call.location for call in report.calls)
    ]


@pytest.mark.parametrize("checks", ["summary", "full"])
@pytest.mark.parametrize("derivative", [None, "forward", "reverse"])
def test_mixed_diagrams_draw_both_queries_and_derivative_paths(
    mixed_solve_inputs, checks, derivative
):
    solution, product = _solve_with_product.build_queries(*mixed_solve_inputs)
    plan = stx.plan({"solution": solution, "product": product})
    mermaid = plan.diagram(show_checks=checks == "full", derivative=derivative, format="mermaid")
    dot = plan.diagram(show_checks=checks == "full", derivative=derivative, format="dot")
    assert mermaid.source.startswith("flowchart LR") and " --> " in mermaid.source
    assert dot.source.startswith("digraph program") and " -> " in dot.source
    assert mermaid.source == dot.to_mermaid() and dot.source == mermaid.to_dot()
    for source in (mermaid.source, dot.source):
        assert "matmul" in source or "einsum" in source
        assert "solution" in source and "product" in source
        if checks == "summary":
            assert "! finite" in source
            if derivative is None:
                assert "! positive_definite" in source
        else:
            assert "guard" in source and "! finite" not in source
            if derivative is None:
                assert "verify" in source
        if derivative == "forward":
            assert "tangent solution" in source and "tangent product" in source
        elif derivative == "reverse":
            assert "seed for solution" in source and "seed for product" in source


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_bare_einsum_derivative_explain_and_cost_match_plan_and_singleton(mixed_solve_inputs, mode):
    _, _, a, b = mixed_solve_inputs
    contraction = stx.einsum("ij,jk->ik", a, b)
    plan = stx.plan(contraction)
    singleton = stx.plan((contraction,))
    assert type(plan) is type(singleton) is stx.api.Plan
    cost = stx.cost(contraction, derivative=mode)
    explanation = stx.explain(contraction, derivative=mode)
    assert explanation == plan.explain(derivative=mode)
    assert mode in explanation.lower()
    assert mode in stx.explain((contraction,), derivative=mode).lower()
    assert cost == plan.cost(derivative=mode)
    assert _value_flops(cost) == _value_flops(stx.cost((contraction,), derivative=mode))


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_bare_einsum_derivative_cost_counts_work_beyond_the_primal(mixed_solve_inputs, mode):
    _, _, a, b = mixed_solve_inputs
    query = stx.einsum("ij,jk->ik", a, b)
    primal, derivative = stx.cost(query), stx.cost(query, derivative=mode)

    assert _value_flops(derivative) > _value_flops(primal)
    assert "backend-dependent" not in stx.explain(query, derivative=mode).lower()


@pytest.fixture
def mixed_lean_proofs(mixed_jax_precision):
    from structax.interop import lean

    library = Path(__file__).resolve().parents[2] / "lean"
    d, u = jnp.arange(1.0, 7.0), jnp.arange(12.0).reshape(6, 2) / 12
    operator = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    solve = stx.solve(operator, jnp.ones(6))
    contraction = stx.einsum("ij,j->i", u, jnp.array([1.0, 2.0]))
    plans = stx.plan((solve, contraction)), stx.plan(solve)
    assert all(type(plan) is stx.api.Plan for plan in plans)
    return tuple(lean.prove(plan, lean_root=library) for plan in plans)


def test_mixed_lean_export_retains_solve_theorem_references(mixed_lean_proofs):
    mixed, standalone = mixed_lean_proofs
    theorem = "Structax.Updates.woodbury"
    assert theorem in mixed.theorems and theorem in standalone.theorems
    assert theorem in {v.step.rule.proof for v in standalone.validations}
    assert mixed.source.startswith("import Structax\n")
    assert f"#check @{theorem}\n" in mixed.source


def test_mixed_lean_export_instantiates_the_standalone_woodbury_equality(mixed_lean_proofs):
    mixed, _ = mixed_lean_proofs
    assert "Structax.Updates.woodbury" in {v.step.rule.proof for v in mixed.validations}
