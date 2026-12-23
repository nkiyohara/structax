"""Tensor-network reductions compiled and executed through the ordinary query planner."""

from math import prod

import numpy as np
import pytest

import structax as stx
from structax.algebra import Axis, TensorNetwork
from structax.errors import PlanningError
from structax.families.tensor_network.tensor_network import rules as tensor_network_rules
from structax.operators import Factored, guard_operator
from structax.queries import TensorEntries


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def plan(query, **limits):
    return stx.plan(query, limits=stx.Limits(**limits))


def assert_value(result, expected):
    assert np.all(result.ok)
    assert result.value.shape == np.shape(expected)
    np.testing.assert_allclose(result.value, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(), (3,), (2, 3), (2, 3, 4), (0, 2), (2, 0), (2, 0, 3)])
def test_contract_preserves_axes_and_dtype(shape):
    data = np.arange(prod(shape), dtype=np.float32).reshape(shape)
    query = TensorEntries(operator=TensorNetwork.from_array(data))
    compiled = plan(query, max_dense_entries=0)
    assert_value(compiled.results(query), data)
    assert compiled(query).dtype == data.dtype
    assert set(compiled.rules_used).intersection(tensor_network_rules)
    if 0 in shape:
        (empty,) = [i for i in compiled._program.body if i.op == "zeros"]
        assert int(empty.work.flops) == int(empty.work.stored_entries) == 0
        assert all(int(work.flops) == 0 for work in compiled.cost().queries.values())


def test_repeated_boundary_ports_embed_a_weighted_copy():
    w = np.array([2j, 3 + 1j, -2])
    net = TensorNetwork.from_wire(Axis(3), outputs=2, inputs=1, weight=w).H
    reference = np.zeros((3, 3, 3), dtype=w.dtype)
    i = np.arange(3)
    reference[i, i, i] = w.conj()
    queries = TensorEntries(operator=net), stx.linalg.dense_entries(net)
    tensor, matrix = plan(queries, max_dense_entries=27).results(queries)
    assert_value(tensor, reference)
    assert_value(matrix, reference.reshape(net.shape))
    np.testing.assert_array_equal(
        stx.compute(queries[0], limits=stx.Limits(max_dense_entries=27)), reference
    )


def test_weighted_chain_uses_cheapest_order_and_budgets_formation():
    rng = np.random.default_rng(811)
    a, b, c = (rng.normal(size=shape) for shape in ((30, 2), (2, 40), (40, 3)))
    net = stx.einsum("ij,jk,kl->il", a, b, c)
    query = TensorEntries(operator=net)
    compiled = plan(query, max_dense_entries=90)
    assert_value(compiled.results(query), a @ b @ c)
    binary = [i for i in compiled._program.body if i.op == "einsum" and len(i.inputs) == 2]
    assert [prod(i.outputs[0].shape) for i in binary] == [6, 90]
    assert sum(int(i.work.flops) for i in binary) == 2 * 40 * 3 + 30 * 2 * 3
    with pytest.raises(PlanningError):
        plan(query, max_dense_entries=89)

    vector = np.arange(3.0)
    action = stx.apply(net, vector)
    compiled = plan(action, max_dense_entries=0)
    assert_value(compiled.results(action), a @ (b @ (c @ vector)))
    assert all(
        len(i.outputs[0].shape) < 2 or i.outputs[0].shape != net.shape
        for i in compiled._program.body
    )


def test_scalar_contraction_rejects_oversized_intermediate():
    rng = np.random.default_rng(621)
    matrices = tuple(rng.normal(size=(4, 4)) for _ in range(3))
    query = TensorEntries(operator=stx.einsum("ij,jk,ki->", *matrices))
    with pytest.raises(PlanningError):
        plan(query, max_dense_entries=15)
    assert_value(plan(query, max_dense_entries=16).results(query), np.einsum("ij,jk,ki", *matrices))


@pytest.mark.parametrize("kind", ["diagonal", "low_rank", "inverse"])
def test_structured_generator_delegation(kind):
    d = np.arange(1.0, 8.0)
    u = np.column_stack((d, d[::-1]))
    v = np.column_stack((d**2, -d))
    if kind == "diagonal":
        leaf, reference = stx.diag(d), np.diag(d)
    elif kind == "low_rank":
        leaf, reference = stx.low_rank(u, v), u @ v.T
    else:
        leaf, reference = stx.inv(stx.diag(d)), np.diag(1 / d)
    net = TensorNetwork.from_array(leaf)
    x = np.column_stack((d, -d))
    query = stx.apply(net, x)
    compiled = plan(query, max_dense_entries=0)
    assert_value(compiled.results(query), reference @ x)
    query = TensorEntries(operator=net)
    assert_value(plan(query, max_dense_entries=49).results(query), reference)


@pytest.mark.parametrize("kind", ["guarded", "factored"])
@pytest.mark.parametrize("empty", [False, True])
def test_rebound_stored_status_reaches_output(kind, empty):
    def make(code):
        diag = stx.diag(np.array([2.0, 3.0]))
        status = np.array(code, dtype=np.int32)
        leaf = guard_operator(diag, status) if kind == "guarded" else Factored(diag, diag, status)
        net = TensorNetwork.from_array(leaf)
        if empty:
            net = net.tensor_product(TensorNetwork.from_array(np.empty(0)))
        return TensorEntries(operator=net)

    query = make(stx.Status.OK)
    compiled = plan(query, max_dense_entries=4)
    assert np.all(compiled.results(query).ok)
    result = compiled.results(make(stx.Status.VIOLATED))
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(result.value).all()


def test_nonfinite_contraction_has_a_failure_status():
    query = TensorEntries(operator=stx.einsum("i,i->", np.array([np.inf]), np.ones(1)))
    result = plan(query).results(query)
    assert not result.ok
    assert np.isnan(result.value)


def test_observables_on_complex_network_under_formation_cap():
    rng = np.random.default_rng(52)
    u, v = (rng.normal(size=(11, 2)) + 1j * rng.normal(size=(11, 2)) for _ in range(2))
    net = stx.einsum("ir,jr->ij", u, v)
    matrix = u @ v.T
    x = v[:, 0].copy()
    queries = (
        stx.trace(net),
        stx.diagonal(net),
        stx.diagonal(net, -2),
        stx.diagonal(net, 3),
        stx.diagonal(net, 20),
        stx.norm(net, ord="fro"),
        stx.quadratic_form(net, x),
    )
    expected = (
        matrix.trace(),
        matrix.diagonal(),
        matrix.diagonal(-2),
        matrix.diagonal(3),
        matrix.diagonal(20),
        np.linalg.norm(matrix, ord="fro"),
        x.conj() @ matrix @ x,
    )
    compiled = plan(queries, max_dense_entries=22)
    assert all(out.shape != matrix.shape for i in compiled._program.body for out in i.outputs)
    for result, value in zip(compiled.results(queries), expected, strict=True):
        assert_value(result, value)


def test_high_rank_boundary_exceeds_the_einsum_alphabet():
    left = np.array([1.0, -2.0]).reshape((2,) + (1,) * 26)
    right = np.array([3.0, 4.0]).reshape((1,) * 26 + (2,))
    query = TensorEntries(
        operator=TensorNetwork.from_array(left).tensor_product(TensorNetwork.from_array(right))
    )
    expected = np.outer(left.ravel(), right.ravel()).reshape(left.shape + right.shape)
    assert_value(plan(query, max_dense_entries=4).results(query), expected)


@pytest.mark.parametrize("columns", [(), (1,), (3,)])
def test_permutation_typed_rhs_and_quadratic_form(columns):
    net = stx.tensor_ops.axis_permutation((2, 3), (1, 0))
    x = np.arange(6 * prod(columns), dtype=np.float64).reshape((2, 3, *columns))
    queries = stx.apply(net, x), stx.quadratic_form(net, x)
    action, quadratic = plan(queries, max_dense_entries=0).results(queries)
    image = x.swapaxes(0, 1)
    assert action.status.shape == quadratic.status.shape == columns
    assert_value(action, image)
    assert_value(quadratic, (x.reshape((6, *columns)) * image.reshape((6, *columns))).sum(axis=0))


def test_flat_diagonal_with_different_tensor_boundaries():
    net = stx.tensor_ops.axis_permutation((2, 3), (1, 0))
    matrix = np.eye(6).reshape(2, 3, 6).transpose(1, 0, 2).reshape(6, 6)
    queries = (stx.trace(net), *(stx.diagonal(net, k) for k in (-2, 0, 1)))
    results = plan(queries, max_column_loops=0, max_dense_entries=1).results(queries)
    for result, expected in zip(
        results, (matrix.trace(), *(matrix.diagonal(k) for k in (-2, 0, 1))), strict=True
    ):
        assert_value(result, expected)


@pytest.mark.parametrize("kind", ["cp", "tucker", "rowwise"])
def test_low_rank_unfoldings_apply_to_multiple_columns(kind):
    rng = np.random.default_rng(94)
    u, v, w = (rng.normal(size=(m, 2)) for m in (7, 3, 4))
    if kind == "cp":
        weights = np.array([0.75, -0.5])
        net = stx.tensor_ops.cp_unfold((u, v, w), weights)
        matrix = np.einsum("ir,jr,kr,r->ijk", u, v, w, weights).reshape(net.shape)
    elif kind == "tucker":
        core = rng.normal(size=(2, 2, 2))
        net = stx.tensor_ops.tucker_unfold(core, (u, v, w), row_modes=0)
        matrix = np.einsum("abc,ia,jb,kc->ijk", core, u, v, w).reshape(net.shape)
    else:
        net = stx.tensor_ops.rowwise_kron(u, u[:, ::-1])
        matrix = np.stack([np.kron(row, row[::-1]) for row in u])
    x = rng.normal(size=(net.inputs.size, 3))
    query = stx.apply(net, x)
    compiled = plan(query, max_dense_entries=16)
    assert_value(compiled.results(query), matrix @ x)
    assert all(out.shape != net.shape for i in compiled._program.body for out in i.outputs)


def test_gram_and_diagonal_covariance_sample_in_latent_coordinates():
    root = np.random.default_rng(21).normal(size=(8, 2))
    basis = stx.tensor_ops.as_operator(root, out_axes=(0,), in_axes=(1,))
    scales = np.arange(1.0, 9.0)
    key = np.array(65)
    for covariance, factor in (
        (basis @ basis.H, root),
        (TensorNetwork.from_diagonal(scales**2), np.diag(scales)),
    ):
        query = stx.sample(covariance, key, num_samples=3)
        noise = np.random.default_rng(65).standard_normal((factor.shape[1], 3))
        compiled = plan(query, max_dense_entries=0)
        assert_value(compiled.results(query), factor @ noise)
        assert all(
            out.shape != covariance.shape for i in compiled._program.body for out in i.outputs
        )


def test_norm_of_composed_structured_leaves_under_formation_limit():
    a = stx.diag(np.arange(1.0, 8.0))
    b = stx.diag(np.arange(2.0, 9.0))
    net = TensorNetwork.from_array(a) @ TensorNetwork.from_array(stx.inv(b))
    query = stx.norm(net)
    assert_value(
        plan(query, max_dense_entries=1).results(query), np.linalg.norm(a.values / b.values)
    )


@pytest.mark.parametrize("query", [lambda a: TensorEntries(operator=a), stx.linalg.dense_entries])
def test_implicit_formation_allowance_includes_requested_output(query):
    data = np.arange(6.0).reshape(3, 2)
    result = query(stx.einsum("ir,jr->ij", data, data))
    assert_value(plan(result).results(result), data @ data.T)
    with pytest.raises(PlanningError, match="limit"):
        plan(result, max_dense_entries=8)


def test_structured_rhs_rebinds_all_of_its_generator_slots():
    net = stx.tensor_ops.axis_permutation((2, 3), (1, 0))

    def query(left, right):
        state = TensorNetwork.from_array(left).tensor_product(TensorNetwork.from_array(right))
        return stx.apply(net, state)

    u, v = np.array([2.0, 3.0]), np.array([1.0, 4.0, 5.0])
    compiled = plan(query(u, v), max_dense_entries=6)
    for left, right in ((u, v), (-u, v + 1)):
        result = compiled.results(query(left, right))
        assert result.status.shape == ()
        assert_value(result, np.outer(right, left))


def test_solve_checks_residual_against_contracted_rhs():
    matrix = np.array([[2.0, 1.0], [1.0, 3.0]])
    rhs = np.array([1.0, 2.0])
    query = stx.solve(stx.dense(matrix), TensorNetwork.from_array(rhs))
    result = plan(query).results(query)
    assert_value(result, np.linalg.solve(matrix, rhs))
    assert result.diagnostics.backward_error < 1e-12
