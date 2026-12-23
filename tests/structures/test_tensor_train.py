from functools import partial
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array
from support.cases import representative_cases

import structax as stx
from structax.families.tensor_train import TensorTrain
from structax.ir import Builder, Value
from structax.ir.program import column_loops
from structax.operators import Product, Sum
from structax.structures import (
    tensor_train,
    tensor_train_add,
    tensor_train_matmul,
    tensor_train_round,
)

RULES = stx.api.default_rules

DTYPES = (np.float32, np.float64, np.complex64, np.complex128)

ORIENTATIONS = (
    (lambda a: a, lambda matrix: matrix),
    (lambda a: a.T, lambda matrix: matrix.T),
    (lambda a: a.H, lambda matrix: matrix.conj().T),
    (lambda a: a.conj(), lambda matrix: matrix.conj()),
)


def random_array(rng, shape, dtype):
    entries = rng.normal(size=shape)
    if np.issubdtype(dtype, np.complexfloating):
        entries = entries + 1j * rng.normal(size=shape)
    return entries.astype(dtype)


def dense_reference(cores, xp=np):
    d = len(cores)
    entries = cores[0][0]
    for core in cores[1:]:
        entries = xp.tensordot(entries, core, axes=1)
    rows = prod(core.shape[1] for core in cores)
    columns = prod(core.shape[2] for core in cores)
    axes = (*range(0, 2 * d, 2), *range(1, 2 * d, 2))
    return entries[..., 0].transpose(axes).reshape(rows, columns)


def assert_same_dtype_and_values(actual, expected):
    assert actual.dtype == expected.dtype
    tol = 4e-5 if np.asarray(expected).real.dtype == np.float32 else 1e-12
    assert_close(actual, expected, rtol=tol, atol=tol)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shapes",
    [
        ((1, 3, 2, 1),),
        ((1, 2, 5, 2), (2, 4, 2, 1)),
        ((1, 2, 2, 3), (3, 3, 3, 2), (2, 2, 2, 1)),
        ((1, 2, 3, 2), (2, 1, 2, 3), (3, 2, 2, 2), (2, 3, 1, 1)),
    ],
    ids=("one", "two", "three", "four"),
)
def test_apply_in_every_orientation(shapes, dtype):
    rng = np.random.default_rng(111)
    cores = tuple(random_array(rng, shape, dtype) for shape in shapes)
    operator = tensor_train(cores)
    dense = dense_reference(cores)
    for orient, orient_dense in ORIENTATIONS:
        a, matrix = orient(operator), orient_dense(dense)
        assert a.shape == matrix.shape
        assert a.cores is operator.cores
        assert a.dtype == dtype
        rhs = random_array(rng, (a.shape[1], 3), dtype)
        queries = stx.apply(a, rhs[:, 0]), stx.apply(a, rhs)
        plan = stx.plan(queries, rules=RULES, limits=stx.Limits(max_dense_entries=0))
        assert not plan._forms
        for query, result in zip(queries, plan.results(queries), strict=True):
            expected = matrix @ query.vector
            assert result.ok
            assert_same_dtype_and_values(result.value, expected)
            assert_same_dtype_and_values(a.matvec(query.vector), expected)
        bound = np.asarray(a.norm_bound())
        np.testing.assert_allclose(bound, prod(np.linalg.norm(core) for core in cores), rtol=5e-7)
        assert np.linalg.norm(matrix, 2) <= bound * (1 + 5e-7)


def test_apply_chooses_the_cheaper_sweep():
    cores = (np.ones((1, 2, 6, 2)), np.ones((2, 7, 2, 1)))
    operator = tensor_train(cores)
    for a in (operator, operator.T):
        query = stx.apply(a, np.ones(a.shape[1]))
        plan = stx.plan(query, rules=RULES, limits=stx.Limits(max_dense_entries=0))
        (work,) = plan.cost().queries.values()
        assert work.flops == 2 * 2 * 6 * 2 + 2 * 2 * 7 * 2


def test_rank_one_matches_kronecker_product():
    rng = np.random.default_rng(39)
    matrices = [rng.normal(size=shape) for shape in ((2, 3), (4, 2), (2, 3), (2, 2))]
    a = tensor_train([matrix[None, :, :, None] for matrix in matrices])
    b = stx.kron(*(stx.dense(matrix) for matrix in matrices))
    rhs = rng.normal(size=(a.shape[1], 2))
    answers = stx.results(
        (stx.apply(a, rhs), stx.apply(b, rhs)),
        rules=RULES,
        limits=stx.Limits(max_dense_entries=0),
    )
    assert all(answer.ok for answer in answers)
    assert_same_dtype_and_values(answers[0].value, answers[1].value)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
def test_trace_and_diagonal_in_every_orientation(dtype):
    rng = np.random.default_rng(17)
    shapes = ((1, 2, 2, 3), (3, 3, 3, 2), (2, 4, 4, 1))
    cores = tuple(random_array(rng, shape, dtype) for shape in shapes)
    operator = tensor_train(cores)
    dense = dense_reference(cores)
    for orient, orient_dense in ORIENTATIONS:
        a, matrix = orient(operator), orient_dense(dense)
        cases = (
            (stx.trace(a), np.trace(matrix), "trace_tensor_train"),
            (stx.diagonal(a), np.diag(matrix), "diagonal_tensor_train"),
        )
        for query, expected, rule in cases:
            plan = stx.plan(query, rules=RULES, limits=stx.Limits(max_dense_entries=0))
            assert not plan._forms and plan.exact
            assert rule in {r.name for r in plan.rules_used}
            answer = plan.results(query)
            assert answer.ok
            assert_same_dtype_and_values(answer.value, expected)


@pytest.mark.parametrize("modes", [(2, 2), (2, 3)])
@pytest.mark.parametrize("offset", [-1, 0, 2, 9])
def test_diagonal_fallback(modes, offset):
    m, n = modes
    rng = np.random.default_rng(65)
    cores = (rng.normal(size=(1, m, n, 2)), rng.normal(size=(2, n, m, 1)))
    a = tensor_train(cores)
    query = stx.diagonal(a, offset)
    plan = stx.plan(query, rules=RULES, limits=stx.Limits(max_dense_entries=0))
    answer = plan.results(query)
    assert answer.ok
    assert_same_dtype_and_values(answer.value, np.diag(dense_reference(cores), k=offset))
    chosen = {r.name for r in plan.rules_used}
    assert ("diagonal_tensor_train" in chosen) == (m == n and offset == 0)


def test_empty_physical_modes_and_rhs():
    a = tensor_train([np.empty((1, 0, 2, 1))])
    b = tensor_train([np.empty((1, 0, 0, 1))])
    queries = (
        stx.apply(a, np.ones(2)),
        stx.apply(a.H, np.empty((0, 3))),
        stx.apply(a.H, np.empty((0, 0))),
        stx.apply(a, np.empty((2, 0))),
        stx.trace(b),
        stx.diagonal(b),
    )
    expected = (np.empty(0), np.zeros((2, 3)), np.empty((2, 0)), np.empty((0, 0)), 0, np.empty(0))
    for answer, value in zip(stx.results(queries, rules=RULES), expected, strict=True):
        assert answer.ok
        np.testing.assert_array_equal(answer.value, value)
    assert a.norm_bound() == 0


def test_large_train_stays_matrix_free():
    matrix = np.array([[2, 1, 0, 0], [1, 2, 0, 0], [0, 0, 2, 1], [0, 0, 1, 2]], np.float64)
    identity = np.eye(4)[None, :, :, None]
    a = tensor_train_add(
        tensor_train((matrix[None, :, :, None],) + (identity,) * 5),
        tensor_train((0.25 * identity,) + (identity,) * 5),
    )
    a = stx.assume(a, stx.positive_definite)
    matrix = matrix + 0.25 * np.eye(4)
    assert a.shape == (4096, 4096)
    assert tuple(core.shape[3] for core in a.cores) == (2, 2, 2, 2, 2, 1)
    rhs = np.random.default_rng(98).normal(size=(4096, 2))
    expected = (matrix @ rhs.reshape(4, -1)).reshape(rhs.shape)
    solution = np.linalg.solve(matrix, rhs.reshape(4, -1)).reshape(rhs.shape)
    cases = (
        (stx.apply(a, rhs), expected, "apply_leaf"),
        (stx.trace(a), np.trace(matrix) * 4**5, "trace_tensor_train"),
        (stx.diagonal(a), np.repeat(np.diag(matrix), 4**5), "diagonal_tensor_train"),
        (
            stx.solve(
                a, rhs, method=stx.methods.CG(rtol=1e-13, max_iterations=5, preconditioner=None)
            ),
            solution,
            "conjugate_gradients",
        ),
        (
            stx.solve(
                a,
                rhs,
                method=stx.methods.GMRES(
                    rtol=1e-13, max_iterations=5, restart=4, preconditioner=None
                ),
            ),
            solution,
            "generalized_minimal_residual",
        ),
    )
    for query, value, rule in cases:
        plan = stx.plan(query, rules=RULES, limits=stx.Limits(max_dense_entries=1000))
        assert not plan._forms
        assert plan._program.work.stored_entries < prod(a.shape)
        assert rule in {r.name for r in plan.rules_used}
        answer = plan.results(query)
        assert answer.ok
        assert_same_dtype_and_values(answer.value, value)


def test_direct_solve_checks_the_original_train():
    matrix = np.array([[3.0, 0.25], [0.25, 4.0]])
    a = tensor_train((np.eye(2)[None, :, :, None], matrix[None, :, :, None]))
    rhs = np.arange(1.0, 5.0)
    answer = stx.results(stx.solve(a, rhs), rules=RULES, limits=stx.Limits(max_dense_entries=16))
    assert answer.ok
    assert answer.diagnostics.backward_error < 1e-14
    assert_same_dtype_and_values(answer.value, np.linalg.solve(np.kron(np.eye(2), matrix), rhs))


@pytest.mark.parametrize("d", [1, 2, 4])
def test_exact_sum_and_product_and_rank_growth(d):
    rng = np.random.default_rng(81)

    def make(rows, cols, bonds):
        cores = tuple(
            random_array(rng, (bonds[i], m, n, bonds[i + 1]), np.complex128)
            for i, (m, n) in enumerate(zip(rows, cols, strict=True))
        )
        return tensor_train(cores), dense_reference(cores)

    a, dense_a = make((2,) * d, (3,) * d, (1,) + (2,) * (d - 1) + (1,))
    b, dense_b = make((3,) * d, (2,) * d, (1,) + (3,) * (d - 1) + (1,))
    total, product = tensor_train_add(a.conj(), b.H), tensor_train_matmul(a, b.conj())
    for operator, dense, rank in (
        (total, dense_a.conj() + dense_b.conj().T, 5),
        (product, dense_a @ dense_b.conj(), 6),
    ):
        assert operator.shape == dense.shape
        assert tuple(core.shape[3] for core in operator.cores) == (rank,) * (d - 1) + (1,)
        rhs = random_array(rng, (operator.shape[1], 2), np.complex128)
        query = stx.apply(operator, rhs)
        answer = stx.results(query, rules=RULES, limits=stx.Limits(max_dense_entries=0))
        assert answer.ok
        assert_same_dtype_and_values(answer.value, dense @ rhs)


def test_sum_and_product_are_recordable_as_building_blocks():
    a = Value((1, 2, 3, 1), np.dtype(np.float64))
    b = Value((1, 3, 2, 1), np.dtype(np.float64))
    with Builder((a, b)) as builder:
        x, y = TensorTrain((a,)), TensorTrain((b,))
        program = builder.finish(
            (*tensor_train_add(x, y.T).cores, *tensor_train_matmul(x, y).cores)
        )
    assert [result.value.shape for result in program.results] == [(1, 2, 3, 1), (1, 2, 2, 1)]
    assert sum(instruction.work.flops for instruction in program.body) == 6 + 2 * 3 * 2


def test_declarative_sum_and_product_compute_without_dense_formation():
    rng = np.random.default_rng(420)
    a_cores = tuple(
        random_array(rng, shape, np.complex128)
        for shape in ((1, 2, 3, 2), (2, 3, 2, 3), (3, 2, 2, 1))
    )
    b_cores = tuple(
        random_array(rng, shape, np.float64) for shape in ((1, 2, 3, 3), (3, 3, 2, 2), (2, 2, 2, 1))
    )
    a, b = tensor_train(a_cores), tensor_train(b_cores)
    weight = np.array(-0.7 + 0.35j)
    total = a + weight * b
    product = total.H @ b
    combined = product + a.H @ a
    assert isinstance(total, Sum)
    assert isinstance(product, Product)
    assert isinstance(combined, Sum)

    a_dense, b_dense = dense_reference(a_cores), dense_reference(b_cores)
    expected = (a_dense + weight * b_dense).conj().T @ b_dense + a_dense.conj().T @ a_dense
    rhs = random_array(rng, (combined.shape[1], 2), np.complex128)
    queries = combined @ rhs, stx.trace(combined), stx.norm(combined)
    limits = stx.Limits(max_dense_entries=0)
    actual = stx.compute(queries, limits=limits, errors="raise")
    for value, reference in zip(
        actual, (expected @ rhs, np.trace(expected), np.linalg.norm(expected)), strict=True
    ):
        assert_same_dtype_and_values(value, reference)
    norm = queries[-1]
    streamed = stx.plan(norm, limits=limits)
    closure = stx.plan(norm, limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
    assert column_loops(streamed._program) == 1
    assert column_loops(closure._program) == 0
    assert streamed._program.work.flops < closure._program.work.flops
    assert {r.name for r in closure.rules_used} == {
        "through_tensor_train_closure",
        "combine_tensor_train_terms",
        "multiply_tensor_train_terms",
        "norm_tensor_train",
    }
    for plan in (streamed, closure):
        assert_same_dtype_and_values(plan(norm), np.linalg.norm(expected))


def test_declarative_apply_falls_back_for_incompatible_modes():
    rng = np.random.default_rng(930)
    a_cores = (
        rng.normal(size=(1, 2, 3, 2)),
        rng.normal(size=(2, 3, 2, 1)),
    )
    b_cores = (rng.normal(size=(1, 6, 6, 1)),)
    a, b = tensor_train(a_cores), tensor_train(b_cores)
    a_dense, b_dense = dense_reference(a_cores), dense_reference(b_cores)
    rhs = rng.normal(size=6)
    limits = stx.Limits(max_dense_entries=0)
    for expression, matrix in ((a + b, a_dense + b_dense), (a @ b, a_dense @ b_dense)):
        query = expression @ rhs
        plan = stx.plan(query, limits=limits)
        assert "through_tensor_train_closure" not in {r.name for r in plan.rules_used}
        assert_same_dtype_and_values(plan(query), matrix @ rhs)


def test_frobenius_norm_scales_wide_bonds_and_empty_modes():
    first = np.arange(5.0).reshape(1, 1, 1, 5)
    second = np.arange(20.0).reshape(5, 2, 2, 1)
    train = tensor_train((first * 1e200, second * 1e-200))
    empty = tensor_train((first[:, :, :0, :], second))
    actual = stx.compute(
        (stx.norm(train.H), stx.norm(empty)),
        limits=stx.Limits(max_dense_entries=0),
        errors="raise",
    )
    assert_same_dtype_and_values(actual[0], np.linalg.norm(dense_reference((first, second))))
    assert_same_dtype_and_values(actual[1], np.float64(0))


def test_frobenius_norm_differentiates_through_a_rank_deficient_bond():
    first = jnp.array([1.0, 0.0, 0.0, 0.0]).reshape(1, 2, 1, 2)
    second = jnp.eye(2).reshape(2, 2, 1, 1)
    limits = stx.Limits(max_dense_entries=0)

    def observed(t):
        a = tensor_train((first, t * second))
        line = a.H @ a
        return stx.compute(stx.norm(line), limits=limits, errors="raise")

    point, tangent = jnp.array(2.0), jnp.array(1.0)
    value, variation = jax.jvp(observed, (point,), (tangent,))
    for actual in (value, variation, jax.grad(observed)(point)):
        assert_same_dtype_and_values(actual, np.float64(4))


def test_integral_and_mixed_core_dtypes():
    integer = np.array([[1, -3], [0, 2]], dtype=np.int16)
    real = np.array([[1.5, 0], [0.5, 2.5]], dtype=np.float32)
    for second, dtype in ((integer, np.int16), (real, np.float32)):
        cores = (integer[None, :, :, None], second[None, :, :, None])
        a = tensor_train(cores)
        assert a.dtype == dtype
        matrix = dense_reference(cores)
        vector = np.arange(4, dtype=dtype)
        queries = stx.apply(a, vector), stx.diagonal(a), stx.trace(a)
        expected = (matrix @ vector, np.diag(matrix), np.trace(matrix, dtype=dtype))
        for answer, value in zip(stx.results(queries, rules=RULES), expected, strict=True):
            assert answer.ok
            assert_same_dtype_and_values(answer.value, value)


def test_jax_grad_jvp_and_transpose_consistency():
    rng = np.random.default_rng(567)
    dtype = np.complex128
    shapes = ((1, 2, 2, 2), (2, 2, 2, 1))
    cores = tuple(jnp.asarray(random_array(rng, shape, dtype)) for shape in shapes)
    delta = tuple(jnp.asarray(random_array(rng, shape, dtype)) for shape in shapes)
    rhs = jnp.asarray(random_array(rng, (4, 2), dtype))
    delta_rhs = jnp.asarray(random_array(rng, rhs.shape, dtype))

    def observed(cores, rhs):
        a = tensor_train(cores)
        queries = stx.apply(a.H, rhs), stx.diagonal(a.conj()), stx.trace(a.T)
        return stx.compute(queries, rules=RULES, limits=stx.Limits(max_dense_entries=0))

    def expected(cores, rhs):
        matrix = dense_reference(cores, jnp)
        return matrix.conj().T @ rhs, jnp.diag(matrix.conj()), jnp.trace(matrix)

    points, directions = (cores, rhs), (delta, delta_rhs)
    outputs, tangent = jax.jvp(observed, points, directions)
    reference, reference_tangent = jax.jvp(expected, points, directions)
    for actual, exact in zip((*outputs, *tangent), (*reference, *reference_tangent), strict=True):
        assert_same_dtype_and_values(actual, exact)
    seed = tuple(jnp.asarray(random_array(rng, item.shape, dtype)) for item in outputs)

    def paired(function):
        return lambda *args: sum(
            jnp.vdot(w, v).real for w, v in zip(seed, function(*args), strict=True)
        )

    gradient = jax.grad(paired(observed), argnums=(0, 1))(*points)
    reference_gradient = jax.grad(paired(expected), argnums=(0, 1))(*points)
    for actual, exact in zip(
        jax.tree.leaves(gradient), jax.tree.leaves(reference_gradient), strict=True
    ):
        assert_same_dtype_and_values(actual, exact)
    # JAX's complex gradient uses a bilinear transpose.
    adjoint = sum(
        jnp.sum(g * v).real
        for g, v in zip(jax.tree.leaves(gradient), jax.tree.leaves(directions), strict=True)
    )
    forward = sum(jnp.vdot(w, v).real for w, v in zip(seed, tangent, strict=True))
    assert_same_dtype_and_values(adjoint, forward)


def test_jax_jit_and_vmap_use_the_cores_as_pytree_leaves():
    rng = np.random.default_rng(12)
    cores = tuple(jnp.asarray(rng.normal(size=shape)) for shape in ((1, 2, 3, 2), (2, 4, 2, 1)))
    a = tensor_train(cores)
    rhs = jnp.asarray(rng.normal(size=(5, a.shape[1])))

    @jax.jit
    def action(operator, rhs):
        return jax.vmap(lambda b: stx.compute(stx.apply(operator, b), rules=RULES))(rhs)

    assert_same_dtype_and_values(action(a, rhs), rhs @ dense_reference(cores).T)


@pytest.mark.torch
def test_torch_execution_and_autograd():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(63)
    shapes = ((1, 2, 2, 3), (3, 3, 3, 1))
    cores = tuple(
        torch.tensor(random_array(rng, shape, np.complex128), requires_grad=True)
        for shape in shapes
    )
    rhs = torch.tensor(random_array(rng, (6, 2), np.complex128), requires_grad=True)
    a = tensor_train(cores)
    dense = torch.einsum("aijb,bklc->ikjl", *cores).reshape(6, 6)
    queries = stx.apply(a.H, rhs), stx.trace(a), stx.diagonal(a.conj())
    answers = stx.results(queries, rules=RULES, limits=stx.Limits(max_dense_entries=0))
    expected = dense.mH @ rhs, torch.trace(dense), dense.conj().diagonal()
    for answer, value in zip(answers, expected, strict=True):
        assert answer.ok
        torch.testing.assert_close(answer.value, value)

    def loss(parts):
        return sum((value.real.square() + value.imag.square()).sum() for value in parts)

    grads = torch.autograd.grad(loss(tuple(answer.value for answer in answers)), (*cores, rhs))
    reference = torch.autograd.grad(loss(expected), (*cores, rhs))
    for grad, expected_grad in zip(grads, reference, strict=True):
        torch.testing.assert_close(grad, expected_grad)


@pytest.mark.parametrize(
    ("shapes", "message"),
    [
        ((), "at least one core"),
        (((1, 2, 1),), "rank 4"),
        (((2, 2, 2, 1),), "first.*rank 1"),
        (((1, 2, 2, 2),), "last.*rank 1"),
        (((1, 2, 2, 3), (2, 2, 2, 1)), "before core 1 has ranks 3 and 2"),
        (((1, 2, 2, 0), (0, 2, 2, 1)), "positive bond ranks"),
    ],
)
def test_core_shape_validation(shapes, message):
    with pytest.raises(ValueError, match=message):
        tensor_train([np.zeros(shape) for shape in shapes])


@pytest.mark.parametrize("dtype", [bool, object, str])
def test_requires_arithmetic_dtype(dtype):
    with pytest.raises(TypeError, match="arithmetic"):
        tensor_train((np.zeros((1, 2, 2, 1), dtype=dtype),))


def test_sum_and_product_require_aligned_modes():
    a = tensor_train((np.zeros((1, 2, 3, 1)), np.zeros((1, 3, 2, 1))))
    b = tensor_train((np.zeros((1, 3, 2, 1)), np.zeros((1, 2, 3, 1))))
    with pytest.raises(ValueError, match="matching row and column sizes"):
        tensor_train_add(a, b)
    with pytest.raises(ValueError, match="matching contracted sizes"):
        tensor_train_matmul(a, a)


def test_norm_bound_keeps_finite_core_scales():
    core = np.array([1e200, 2e200, -3e200, 0]).reshape(1, 2, 2, 1)
    a = tensor_train((core, core * 0 + 1e-200))
    assert_same_dtype_and_values(a.norm_bound(), np.float64(2 * np.sqrt(14)))


def test_tensor_train_composes_with_ergonomics_and_randomized_methods():
    rng = np.random.default_rng(77)
    cores = (
        jnp.asarray(random_array(rng, (1, 4, 4, 2), np.float64)),
        jnp.asarray(random_array(rng, (2, 4, 4, 1), np.float64)),
    )
    a = stx.structures.tensor_train(cores)
    dense = dense_reference(tuple(map(np.asarray, cores)))

    # Structure-preserving cast, identity_like, indexing, and left vector matmul (#41)
    cast = a.astype(np.float32)
    assert isinstance(cast, TensorTrain) and cast.dtype == np.float32
    assert (
        stx.structures.identity_like(a).shape == (16, 16)
        and stx.structures.identity_like(a).dtype == np.float64
    )

    rows, cols = [0, 3, 7, 15], [1, 4, 9]
    x = jnp.asarray(rng.standard_normal(3))
    sub = stx.results(a[rows, cols] @ x, limits=stx.Limits(max_dense_entries=0))
    assert sub.ok
    np.testing.assert_allclose(sub.value, dense[np.ix_(rows, cols)] @ np.asarray(x), atol=1e-12)

    v = jnp.asarray(rng.standard_normal(16))
    left = stx.results(v @ a, limits=stx.Limits(max_dense_entries=0))
    assert left.ok
    np.testing.assert_allclose(left.value, np.asarray(v) @ dense, atol=1e-12)

    # Randomized SVD and Nystrom-preconditioned CG (#21) without forming the 16x16 matrix
    key = jax.random.key(3)
    s = stx.results(
        stx.svdvals(a, k=3, method=stx.methods.RandomizedSVD(oversampling=4), key=key),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert s.ok
    expected_s = np.linalg.svd(dense, compute_uv=False)[:3]
    np.testing.assert_allclose(s.value, expected_s, rtol=1e-2)

    spd = stx.assume(a.H @ a + stx.structures.identity_like(a), stx.positive_definite)
    sol = stx.results(
        stx.solve(
            spd,
            v,
            method=stx.methods.CG(
                rtol=1e-10, preconditioner=stx.preconditioning.Nystrom(6, key=key)
            ),
        ),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert sol.ok
    np.testing.assert_allclose(
        sol.value, np.linalg.solve(dense.T @ dense + np.eye(16), np.asarray(v)), rtol=1e-8
    )


def test_tensor_train_apply_and_trace():
    left = np.array([[2.0, 1.0], [0.0, 3.0]])
    right = np.array([[4.0, -1.0], [2.0, 5.0]])
    operator = tensor_train((left[None, :, :, None], right[None, :, :, None]))
    assert type(operator).__module__ == "structax.families.tensor_train.tensor_trains"
    matrix = np.kron(left, right)
    rhs = np.arange(4, dtype=np.float64)
    answers = stx.results(
        (operator @ rhs, stx.trace(operator)), limits=stx.Limits(max_dense_entries=0)
    )
    assert all(answer.ok for answer in answers)
    np.testing.assert_allclose(answers[0].value, matrix @ rhs)
    np.testing.assert_allclose(answers[1].value, np.trace(matrix))


@pytest.mark.parametrize(
    *representative_cases(
        (
            "shapes",
            [
                ((1, 3, 2, 1),),
                ((1, 2, 5, 2), (2, 4, 2, 1)),
                ((1, 2, 2, 3), (3, 3, 3, 2), (2, 2, 2, 1)),
                ((1, 2, 3, 2), (2, 1, 2, 3), (3, 2, 2, 2), (2, 3, 1, 1)),
            ],
        ),
        ("dtype", DTYPES),
    )
)
def test_apply_in_every_orientation_smoke(shapes, dtype):
    test_apply_in_every_orientation(shapes, dtype)


@pytest.mark.parametrize(*representative_cases(("dtype", DTYPES)))
def test_trace_and_diagonal_in_every_orientation_smoke(dtype):
    test_trace_and_diagonal_in_every_orientation(dtype)


def test_tensor_train_vector_uses_the_existing_tensor_train_operator():
    first = jnp.arange(6.0).reshape(1, 3, 2)
    last = jnp.arange(4.0).reshape(2, 2, 1)
    column = stx.structures.tensor_train_vector((first, last))
    assert isinstance(column, TensorTrain)
    assert column.shape == (6, 1)
    np.testing.assert_allclose(
        stx.compute(column @ jnp.ones(1), errors="raise"),
        (first[0] @ last[..., 0]).reshape(-1),
    )


def _rounding_cores(rng, dtype=np.float64, ranks=(3, 3)):
    shapes = ((1, 2, 2, ranks[0]), (ranks[0], 3, 3, ranks[1]), (ranks[1], 2, 2, 1))
    return tuple(random_array(rng, shape, dtype) for shape in shapes)


def _host_cores(train):
    return tuple(to_host_array(core) for core in train.cores)


def _bond_ranks(train):
    return tuple(core.shape[3] for core in train.cores[:-1])


@pytest.mark.parametrize(
    "dtype, scales, total",
    [
        (np.float64, (1e200, 1.0, 1.0), 1e200),
        (np.float64, (1e-200, 1.0, 1.0), 1e-200),
        (np.float64, (1.0, 1.0, 1e200), 1e200),
        (np.float64, (1e200, 1e200, 1e-200), 1e200),
        (np.float64, (1e-200, 1e-200, 1e200), 1e-200),
        (np.float64, (1e100, 1e100, 1e100), 1e300),
        (np.complex128, (1e-150, 1e-150, 1.0), 1e-300),
        (np.float32, (1e30, 1.0, 1.0), 1e30),
        (np.float32, (1e-15, 1e-15, 1.0), 1e-30),
    ],
)
def test_round_keeps_and_drops_the_same_ranks_at_every_scale(backend, dtype, scales, total):
    cores = _rounding_cores(np.random.default_rng(73), dtype)
    scaled = tuple(
        backend.array((core * dtype(scale)).astype(dtype))
        for core, scale in zip(cores, scales, strict=True)
    )
    a = tensor_train(scaled)
    # The squared norm 1e400 is not a number, and 1e-400 is zero: either once
    # made every tail fit the budget and left a single rank.
    kept = tensor_train_round(a, rtol=1e-6)
    assert _bond_ranks(kept) == (3, 3)
    # The doubled train has ranks (6, 6), of which half are redundant.
    halved = tensor_train_round(tensor_train_add(a, a), rtol=1e-6)
    assert _bond_ranks(halved) == (3, 3)
    reference = dense_reference(cores)
    tolerance = 2e-4 if np.dtype(dtype).name in ("float32", "complex64") else 1e-11
    for rounded, factor in ((kept, 1), (halved, 2)):
        *front, last = _host_cores(rounded)
        assert all(np.isfinite(core).all() for core in (*front, last))
        # Left-orthonormal cores leave the scale of the train in the last one.
        actual = dense_reference((*front, last / (factor * dtype(total))))
        assert actual.dtype == np.dtype(dtype)
        np.testing.assert_allclose(actual, reference, rtol=tolerance, atol=tolerance)


def test_round_budget_holds_at_an_extreme_scale(backend):
    cores = _rounding_cores(np.random.default_rng(89), ranks=(4, 4))
    exact = dense_reference(cores)
    a = tensor_train(
        tuple(backend.array(core * scale) for core, scale in zip(cores, (1e-200, 1, 1)))
    )
    rounded = tensor_train_round(a, rtol=0.3)
    *front, last = _host_cores(rounded)
    error = np.linalg.norm(dense_reference((*front, last * 1e200)) - exact)
    assert 0 < error <= 0.3 * np.linalg.norm(exact)
    assert max(_bond_ranks(rounded)) < 4


def test_round_merges_sums_and_products_of_trains(backend):
    rng = np.random.default_rng(97)
    a_cores = _rounding_cores(rng, np.complex128, ranks=(2, 2))
    b_cores = _rounding_cores(rng, np.float64, ranks=(3, 2))
    a = tensor_train(tuple(map(backend.array, a_cores)))
    twin = tensor_train(tuple(map(backend.array, a_cores)))
    b = tensor_train(tuple(map(backend.array, b_cores)))
    a_dense, b_dense = dense_reference(a_cores), dense_reference(b_cores)
    weight = -0.7 + 0.35j
    cases = (
        # The merged ranks (5, 4) and (6, 4) exceed the four entries of an end mode.
        (a + weight * b, a_dense + weight * b_dense, (4, 4)),
        (a.H @ b, a_dense.conj().T @ b_dense, (4, 4)),
        ((a + b).H @ a - 0.5 * b.T, (a_dense + b_dense).conj().T @ a_dense - 0.5 * b_dense.T, None),
        # Two copies of one train span the bond spaces of one.
        (a + 2 * twin, 3 * a_dense, (2, 2)),
    )
    for expression, expected, ranks in cases:
        assert isinstance(expression, (Sum, Product))
        rounded = tensor_train_round(expression, rtol=1e-12)
        assert isinstance(rounded, TensorTrain)
        assert not rounded.properties
        assert rounded.shape == expected.shape
        if ranks is not None:
            assert _bond_ranks(rounded) == ranks
        np.testing.assert_allclose(dense_reference(_host_cores(rounded)), expected, atol=1e-10)
    fixed = tensor_train_round(a @ b, max_rank=1)
    assert _bond_ranks(fixed) == (1, 1)


def test_round_rejects_operands_that_are_not_aligned_trains():
    rng = np.random.default_rng(101)
    a = tensor_train(_rounding_cores(rng))
    other = tensor_train((rng.normal(size=(1, 3, 3, 2)), rng.normal(size=(2, 4, 4, 1))))
    assert a.shape == other.shape
    for operand in (a + other, a @ other, a + stx.dense(np.eye(12)), stx.dense(np.eye(12)), 3.0):
        with pytest.raises(TypeError, match="tensor_train_round expects a TensorTrain"):
            tensor_train_round(operand, rtol=1e-8)


@pytest.mark.torch
def test_round_chooses_torch_ranks_without_host_copies(monkeypatch):
    torch = pytest.importorskip("torch")

    def refuse(*args, **kwargs):
        raise AssertionError("rounding copied a tensor to the host")

    cores = tuple(
        torch.tensor(core, requires_grad=True)
        for core in _rounding_cores(np.random.default_rng(103))
    )
    probe = torch.ones(12, dtype=torch.float64)
    a = tensor_train(cores)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "numpy", refuse)
        patch.setattr(torch.Tensor, "cpu", refuse)
        rounded = tensor_train_round(tensor_train_add(a, a), rtol=1e-10)
    assert _bond_ranks(rounded) == (3, 3)
    # Rounding to the true ranks is the identity map on the represented matrix.
    actual = torch.autograd.grad(rounded.matvec(probe).sum(), cores)
    expected = torch.autograd.grad(2 * a.matvec(probe).sum(), cores)
    for gradient, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(to_host_array(gradient), to_host_array(reference), atol=1e-10)


def test_round_under_jit_takes_a_fixed_rank_at_any_scale():
    first, second = map(jnp.asarray, _rounding_cores(np.random.default_rng(107))[::2])
    first, second = first[..., :2], second[:2]
    probe = jnp.ones(4)

    def action(t, **options):
        a = tensor_train((1e200 * first * t, 1e-200 * second))
        return jnp.sum(tensor_train_round(a, **options).matvec(probe))

    def reference(t):
        return jnp.sum(tensor_train((first * t, second)).matvec(probe))

    t = jnp.asarray(0.7)
    np.testing.assert_allclose(jax.jit(partial(action, max_rank=2))(t), reference(t), rtol=1e-12)
    np.testing.assert_allclose(
        jax.jit(jax.grad(partial(action, max_rank=2)))(t), jax.grad(reference)(t), rtol=1e-12
    )
    with pytest.raises(TypeError, match="pass max_rank when the cores are traced"):
        jax.jit(partial(action, rtol=1e-8))(t)
