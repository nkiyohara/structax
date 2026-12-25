"""Independent references for subsystem traces and tensor unfoldings."""

from functools import reduce
from math import prod

import jax
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx
from structax.families.tensor_train import TensorTrain
from structax.fields import array_leaves
from structax.operators import BlockDiagonal, Sum
from structax.rules import infer

MATRIX_FREE = stx.Limits(max_dense_entries=0, max_column_loops=0)
TENSOR_RULES = stx.api.default_rules


def random(rng, shape, *, complex=True):
    value = rng.normal(size=shape)
    return value + 1j * rng.normal(size=shape) if complex else value


def action(a, x, *, rules=stx.api.default_rules):
    return stx.compute(stx.apply(a, x), limits=MATRIX_FREE, rules=rules, errors="raise")


def trace_reference(a, shape, axes):
    dimensions = list(shape)
    tensor = a.reshape(*shape, *shape)
    for i in sorted(axes, reverse=True):
        tensor = np.trace(tensor, axis1=i, axis2=i + len(dimensions))
        dimensions.pop(i)
    size = prod(dimensions)
    return tensor.reshape(size, size)


def train_reference(cores):
    result = reduce(lambda left, right: np.tensordot(left, right, axes=1), cores)[0, ..., 0]
    return unfold_reference(result, tuple(range(0, result.ndim, 2)))


def unfold_reference(tensor, rows):
    moved = np.moveaxis(tensor, rows, tuple(range(len(rows))))
    return moved.reshape(prod(moved.shape[: len(rows)]), prod(moved.shape[len(rows) :]))


def cp_reference(factors, weights, rows):
    tensor = sum(
        (w * reduce(np.multiply.outer, (f[:, r] for f in factors)) for r, w in enumerate(weights)),
        np.zeros(tuple(f.shape[0] for f in factors)),
    )
    return unfold_reference(tensor, rows)


def tucker_reference(core, factors, rows):
    tensor = core
    for i, factor in enumerate(factors):
        tensor = np.moveaxis(np.tensordot(factor, tensor, axes=(1, i)), 0, i)
    return unfold_reference(tensor, rows)


@pytest.mark.parametrize("axes", [(3, 0), (1, 2), (0, 1, 2, 3), ()])
def test_partial_trace_kronecker_and_train(backend, axes):
    rng = np.random.default_rng(9)
    shape = (2, 3, 2, 2)
    ranks = (1, 2, 3, 2, 1)
    cores = tuple(random(rng, (ranks[i], n, n, ranks[i + 1])) for i, n in enumerate(shape))
    matrices = tuple(random(rng, (n, n)) for n in shape)
    train = stx.structures.tensor_train(backend.array(cores)).H
    kron = stx.kron(*(stx.dense(backend.array(m)) for m in matrices))
    wanted = (train_reference(cores).conj().T, reduce(np.kron, matrices))
    for original, full in zip((train, kron), wanted, strict=True):
        reduced = stx.tensor_ops.partial_trace(original, shape=shape, axes=axes)
        if not axes:
            assert reduced is original
        if isinstance(original, TensorTrain) and 0 < len(axes) < len(shape):
            assert isinstance(reduced, stx.tensor_ops.TensorNetwork)
            stored, _, traced = reduced._traced_generator
            assert isinstance(stored, TensorTrain) and traced == tuple(sorted(axes))
        assert all(v.shape != full.shape for v in array_leaves(reduced))
        expected = trace_reference(full, shape, axes)
        x = random(rng, (expected.shape[1], 2))
        assert_close(action(reduced, backend.array(x)), expected @ x, rtol=2e-11, atol=2e-11)


def test_partial_trace_sum_blocks_and_properties(backend):
    rng = np.random.default_rng(17)
    shape = (3, 2, 2)
    blocks = tuple(random(rng, (d, d)) for d in (4, 8))
    blocks = tuple(b @ b.conj().T + np.eye(b.shape[0]) for b in blocks)
    full = np.zeros((12, 12), dtype=complex)
    full[:4, :4], full[4:, 4:] = blocks
    mapped_direct_sum = stx.block_diag(
        *(stx.dense(backend.array(b), stx.positive_definite) for b in blocks)
    )

    retained = stx.tensor_ops.partial_trace(mapped_direct_sum, shape=shape, axes=-1)
    assert isinstance(retained, BlockDiagonal)
    dropped = stx.tensor_ops.partial_trace(mapped_direct_sum, shape=shape, axes=(0, 2))
    assert isinstance(dropped, Sum)
    for reduced, axes in ((retained, (2,)), (dropped, (0, 2))):
        assert {
            stx.hermitian,
            stx.positive_semidefinite,
            stx.positive_definite,
        } <= reduced.properties
        expected = trace_reference(full, shape, axes)
        x = random(rng, (expected.shape[1],))
        assert_close(action(reduced, backend.array(x)), expected @ x, rtol=2e-11, atol=2e-11)

    a = stx.dense(backend.array(2 * full))
    combo = mapped_direct_sum * (2 + 3j) + a.T
    expected = trace_reference((2 + 3j) * full + 2 * full.T, shape, (1,))
    reduced = stx.tensor_ops.partial_trace(combo, shape=shape, axes=1)
    x = random(rng, (6,))
    assert_close(action(reduced, backend.array(x)), expected @ x, rtol=2e-11, atol=2e-11)
    assert stx.hermitian not in infer(reduced, stx.api.default_rules)


def test_unaligned_direct_sum_uses_subsystem_coordinates(backend):
    rng = np.random.default_rng(21)
    dimensions = (2, 4)
    blocks = tuple(random(rng, (n, n)) for n in dimensions)
    a = stx.block_diag(*(stx.dense(backend.array(b)) for b in blocks))
    full = np.zeros((6, 6), dtype=complex)
    full[:2, :2], full[2:, 2:] = blocks
    reduced = stx.tensor_ops.partial_trace(a, shape=(2, 3), axes=1)
    x = random(rng, (2,))
    assert_close(
        action(reduced, backend.array(x)),
        trace_reference(full, (2, 3), (1,)) @ x,
        rtol=2e-11,
        atol=2e-11,
    )


@pytest.mark.parametrize("complex", [False, True])
@pytest.mark.parametrize("rows", [(4, 1, 2), (), (4, 1, 2, 0, 3)])
def test_cp_and_tucker_unfoldings(backend, rows, complex):
    rng = np.random.default_rng(60)
    sizes = (3, 4, 2, 2, 3)
    ranks = (2, 3, 2, 2, 1)
    cp_factors = tuple(random(rng, (n, 3), complex=complex) for n in sizes)
    tucker_factors = tuple(
        random(rng, (n, r), complex=complex) for n, r in zip(sizes, ranks, strict=True)
    )
    weights = random(rng, (3,), complex=complex)
    core = random(rng, ranks, complex=complex)
    cp = stx.tensor_ops.cp_unfold(backend.array(cp_factors), backend.array(weights), row_modes=rows)
    tucker = stx.tensor_ops.tucker_unfold(
        backend.array(core), backend.array(tucker_factors), row_modes=rows
    )
    references = (
        cp_reference(cp_factors, weights, rows),
        tucker_reference(core, tucker_factors, rows),
    )
    for operator, matrix in zip((cp, tucker), references, strict=True):
        assert operator.shape == matrix.shape
        for a, m in (
            (operator, matrix),
            (operator.T, matrix.T),
            (operator.H, matrix.conj().T),
            (operator.conj(), matrix.conj()),
        ):
            x = random(rng, (m.shape[1], 2), complex=complex)
            assert_close(action(a, backend.array(x)), m @ x, rtol=2e-11, atol=2e-11)


def test_factored_spectrum_norm_and_normal_equations(backend):
    rng = np.random.default_rng(44)
    rows = (2, 0)
    ranks = (2, 2, 2)
    factors = tuple(np.linalg.qr(random(rng, (n, 2)))[0] for n in (3, 3, 4))
    core = random(rng, ranks)
    cp = stx.tensor_ops.cp_unfold(backend.array(factors), row_modes=rows)
    tucker = stx.tensor_ops.tucker_unfold(
        backend.array(core),
        tuple(stx.orthonormal(f) for f in backend.array(factors)),
        row_modes=rows,
    )

    c = cp_reference(factors, np.ones(2), rows)
    t = tucker_reference(core, factors, rows)
    x = random(rng, (c.shape[1],))
    native_x = backend.array(x)
    queries = (
        stx.norm(cp),
        stx.trace(cp.H @ cp),
        stx.quadratic_form(cp.H @ cp, native_x),
        stx.norm(tucker),
        stx.svdvals(tucker),
        stx.svdvals(tucker, k=1),
        stx.apply(tucker.H @ tucker, native_x),
    )
    sv = np.linalg.svd(t, compute_uv=False)
    expected = (
        np.linalg.norm(c),
        np.linalg.norm(c) ** 2,
        np.linalg.norm(c @ x) ** 2,
        np.linalg.norm(t),
        sv,
        sv[:1],
        t.conj().T @ (t @ x),
    )
    plan = stx.plan(queries, rules=TENSOR_RULES, limits=MATRIX_FREE)
    assert "tucker_singular_values" in plan.explain()
    for result, reference in zip(plan.results(queries), expected, strict=True):
        assert_close(result.unwrap(), reference, rtol=2e-11, atol=2e-11)
    assert_close(
        action(cp.H @ cp, native_x, rules=TENSOR_RULES),
        c.conj().T @ (c @ x),
        rtol=2e-11,
        atol=2e-11,
    )


def test_isometric_tucker_reductions_keep_the_promoted_dtype(backend):
    real = backend.array(np.eye(3, 2, dtype=np.float32))
    complex_basis = backend.array(np.eye(3, 2, dtype=np.complex128))
    factors = (
        stx.dense(real, stx.properties.isometric),
        stx.orthonormal(complex_basis),
        stx.orthonormal(complex_basis),
    )
    core = backend.array(np.arange(8, dtype=np.float32).reshape(2, 2, 2))
    a = stx.tensor_ops.tucker_unfold(core, factors, row_modes=(1, 2))
    x = backend.array(np.ones(3, dtype=np.float32))
    queries = (stx.norm(a), stx.apply(a.H @ a, x))
    n, applied = (
        result.unwrap() for result in stx.results(queries, rules=TENSOR_RULES, limits=MATRIX_FREE)
    )
    matrix = tucker_reference(
        to_host_array(core), tuple(to_host_array(f.matrix) for f in factors), (1, 2)
    )
    assert to_host_array(n).dtype == np.float64
    assert to_host_array(applied).dtype == np.complex128
    assert_close(n, np.linalg.norm(matrix), rtol=2e-11, atol=2e-11)
    assert_close(applied, matrix.conj().T @ (matrix @ to_host_array(x)), rtol=2e-11, atol=2e-11)


def derivatives(backend, function, points, deltas, seed):
    points, deltas, seed = backend.array((points, deltas, seed))
    if backend.name == "jax":
        _, tangent = jax.jvp(function, points, deltas)
        primal, pull = jax.vjp(function, *points)
        bars = tuple(g.conj() for g in pull(seed.conj()))
        return primal, tangent, bars
    import torch

    with torch.autograd.forward_ad.dual_level():
        duals = tuple(
            torch.autograd.forward_ad.make_dual(a, d) for a, d in zip(points, deltas, strict=True)
        )
        tangent = torch.autograd.forward_ad.unpack_dual(function(*duals)).tangent
    points = tuple(x.requires_grad_() for x in points)
    primal = function(*points)
    bars = torch.autograd.grad(primal, points, grad_outputs=seed)
    return primal, tangent, tuple(g.resolve_conj() for g in bars)


def check_derivatives(backend, function, reference, points, rng, *, output_complex=True, rtol=2e-8):
    expected = reference(*points)
    deltas = tuple(random(rng, x.shape, complex=np.iscomplexobj(x)) for x in points)
    seed = random(rng, expected.shape, complex=output_complex)
    h = 1e-5
    plus = tuple(x + h * dx for x, dx in zip(points, deltas, strict=True))
    minus = tuple(x - h * dx for x, dx in zip(points, deltas, strict=True))
    finite = (reference(*plus) - reference(*minus)) / (2 * h)
    if backend.name == "numpy":
        assert_close(function(*backend.array(points)), expected, rtol=2e-11, atol=2e-11)
        assert_close((function(*plus) - function(*minus)) / (2 * h), finite, rtol=rtol, atol=1e-7)
        return None
    primal, tangent, bars = derivatives(backend, function, points, deltas, seed)
    assert_close(primal, expected, rtol=2e-11, atol=2e-11)
    assert_close(tangent, finite, rtol=rtol, atol=1e-7)
    projected = sum(
        np.vdot(to_host_array(bar), d).real for bar, d in zip(bars, deltas, strict=True)
    )
    assert_close(projected, np.vdot(seed, finite).real, rtol=rtol, atol=1e-7)
    return to_host_array(bars[0]), seed


def test_dense_partial_trace_derivatives_and_identity_insertion(backend):
    rng = np.random.default_rng(812)
    shape = (2, 3, 2, 2)
    axes, kept = (2, 0), (1, 3)
    a = random(rng, (24, 24))

    def observed(a):
        return stx.to_dense(stx.tensor_ops.partial_trace(stx.dense(a), shape=shape, axes=axes))

    def reference(a):
        return trace_reference(a, shape, axes)

    pullback = check_derivatives(backend, observed, reference, (a,), rng)
    if pullback is not None:
        bar, seed = pullback
        order = kept + axes
        n = prod(shape)
        to_grouped = np.arange(n).reshape(shape).transpose(order).ravel()
        inverse = np.argsort(to_grouped)
        expected = np.kron(seed, np.eye(4))[np.ix_(inverse, inverse)]
        assert_close(bar, expected, rtol=2e-11, atol=2e-11)


@pytest.mark.parametrize("family", ["kron", "train", "cp", "tucker"])
@pytest.mark.parametrize("complex", [False, True])
def test_parameter_and_rhs_derivatives(backend, family, complex):
    rng = np.random.default_rng(5)

    def draw(shape):
        return random(rng, shape, complex=complex)

    shape, rows = (2, 3, 2, 2), (3, 1)
    if family == "kron":
        parameters = tuple(draw((n, n)) for n in shape)

        def build(p):
            return stx.tensor_ops.partial_trace(
                stx.kron(*(stx.dense(a) for a in p)), shape=shape, axes=(1, 3)
            )

        def reference(p):
            return trace_reference(reduce(np.kron, p), shape, (1, 3))
    elif family == "train":
        ranks = (1, 2, 2, 3, 1)
        parameters = tuple(draw((ranks[i], n, n, ranks[i + 1])) for i, n in enumerate(shape))

        def build(p):
            return stx.tensor_ops.partial_trace(
                stx.structures.tensor_train(p), shape=shape, axes=(1, 3)
            )

        def reference(p):
            return trace_reference(train_reference(p), shape, (1, 3))
    elif family == "cp":
        parameters = (*[draw((n, 3)) for n in shape], draw((3,)))

        def build(p):
            return stx.tensor_ops.cp_unfold(p[:-1], p[-1], row_modes=rows)

        def reference(p):
            return cp_reference(p[:-1], p[-1], rows)
    else:
        parameters = (draw((2,) * 4), *(draw((n, 2)) for n in shape))

        def build(p):
            return stx.tensor_ops.tucker_unfold(p[0], p[1:], row_modes=rows)

        def reference(p):
            return tucker_reference(p[0], p[1:], rows)

    def observed(*args):
        return action(build(args[:-1]).H, args[-1])

    def expected(*args):
        return reference(args[:-1]).conj().T @ args[-1]

    rhs = draw((reference(parameters).shape[0], 2))
    check_derivatives(backend, observed, expected, (*parameters, rhs), rng, output_complex=complex)


def test_cp_norm_derivatives_without_column_maps(backend):
    rng = np.random.default_rng(61)
    factors = tuple(random(rng, (dim, 2)) for dim in (3, 4, 2))
    weights = random(rng, (2,))

    def observed(w, *factors):
        a = stx.tensor_ops.cp_unfold(factors, w, row_modes=(2, 0))
        return stx.compute(stx.norm(a), rules=TENSOR_RULES, limits=MATRIX_FREE, errors="raise")

    def expected(w, *factors):
        return np.linalg.norm(cp_reference(factors, w, (2, 0)))

    check_derivatives(backend, observed, expected, (weights, *factors), rng, output_complex=False)


def test_tucker_singular_value_derivatives(backend):
    rng = np.random.default_rng(11)
    core = random(rng, (2, 2, 2))
    factors = tuple(np.linalg.qr(random(rng, (n, 2)))[0] for n in (3, 4, 3))

    def observed(g):
        a = stx.tensor_ops.tucker_unfold(
            g, tuple(stx.orthonormal(f) for f in backend.array(factors)), row_modes=1
        )
        return stx.compute(
            stx.svdvals(a, k=2),
            limits=stx.Limits(max_dense_entries=0),
            rules=TENSOR_RULES,
            errors="raise",
        )

    def expected(g):
        return np.linalg.svd(tucker_reference(g, factors, (1,)), compute_uv=False)[:2]

    check_derivatives(backend, observed, expected, (core,), rng, output_complex=False)


def test_shape_validation_and_empty_modes():
    a = stx.identity(4)
    for axes in ((0, -2), 2, -3):
        with pytest.raises(ValueError, match="distinct modes"):
            stx.tensor_ops.partial_trace(a, shape=(2, 2), axes=axes)
    with pytest.raises(ValueError, match="requires an operator of shape"):
        stx.tensor_ops.partial_trace(a, shape=(2, 3), axes=0)
    with pytest.raises(ValueError, match="column count"):
        stx.tensor_ops.cp_unfold([np.ones((2, 2)), np.ones((3, 4))], row_modes=0)
    with pytest.raises(ValueError, match="one entry"):
        stx.tensor_ops.cp_unfold([np.ones((2, 2))], np.ones(3), row_modes=0)
    with pytest.raises(ValueError, match="core mode sizes"):
        stx.tensor_ops.tucker_unfold(
            np.ones((2, 2)), [np.ones((3, 2)), np.ones((2, 4))], row_modes=1
        )
    with stx.use_backend("numpy"):
        left = stx.dense(np.eye(2, dtype=np.float32))
        right = stx.identity(3, dtype=np.float64)
        reduced = stx.tensor_ops.partial_trace(stx.kron(left, right), shape=(2, 3), axes=1)
        assert reduced.dtype == np.float64
        assert_close(
            action(reduced, np.ones(2, dtype=np.float32)), np.full(2, 3.0), rtol=2e-11, atol=2e-11
        )
        a = stx.tensor_ops.partial_trace(stx.identity(0), shape=(0, 2), axes=0)
        assert stx.positive_definite not in a.properties
        assert_close(action(a, np.ones(2)), np.zeros(2), rtol=2e-11, atol=2e-11)
        a = stx.tensor_ops.cp_unfold([np.empty((2, 0)), np.empty((3, 0))], row_modes=0)
        assert_close(action(a, np.ones(3)), np.zeros(2), rtol=2e-11, atol=2e-11)


def test_cp_cancellation_norm_and_normal_trace(backend):
    factor = backend.array(np.array([[1.0, 1.0], [1.0, 1.0 + 1e-8]]))
    weights = backend.array(np.array([1.0, -1.0]))
    cp = stx.tensor_ops.cp_unfold([factor], weights, row_modes=0)
    reference = np.linalg.norm(to_host_array(factor) @ to_host_array(weights))
    for query, expected in ((stx.norm(cp), reference), (stx.trace(cp.H @ cp), reference**2)):
        assert_close(
            stx.compute(query, limits=MATRIX_FREE, errors="raise"),
            expected,
            rtol=2e-11,
            atol=0,
        )
    # The same column embedded into a two-mode CP has a cancelling signed Gram sum.
    cp = stx.tensor_ops.cp_unfold([factor, backend.array(np.ones((1, 2)))], weights, row_modes=0)
    for query in (stx.norm(cp), stx.trace(cp.H @ cp)):
        assert stx.results(query, limits=MATRIX_FREE).status_name == "UNRESOLVED"


def test_tensor_builders_inside_batch(backend):
    batch = np.arange(48.0).reshape(3, 4, 4)

    def trace_query(a):
        return stx.trace(stx.tensor_ops.partial_trace(a=stx.dense(a), shape=(2, 2), axes=0))

    assert_close(
        stx.compute(
            stx.batch(trace_query, backend.array(batch)), limits=MATRIX_FREE, errors="raise"
        ),
        batch.trace(axis1=1, axis2=2),
        rtol=2e-11,
        atol=2e-11,
    )

    x = backend.array(np.array([2.0, -1.0]))

    def apply_partial(a):
        return stx.apply(stx.tensor_ops.partial_trace(stx.dense(a), shape=(2, 2), axes=0), x)

    assert_close(
        stx.compute(
            stx.batch(apply_partial, backend.array(batch)), limits=MATRIX_FREE, errors="raise"
        ),
        np.stack([trace_reference(a, (2, 2), (0,)) @ to_host_array(x) for a in batch]),
        rtol=2e-11,
        atol=2e-11,
    )

    cores = np.arange(24.0).reshape(3, 2, 2, 2)
    factors = tuple(stx.identity(2) for _ in range(3))

    def apply_core(core):
        return stx.apply(stx.tensor_ops.tucker_unfold(core, factors, row_modes=(2, 0)), x)

    assert_close(
        stx.compute(
            stx.batch(apply_core, backend.array(cores)), limits=MATRIX_FREE, errors="raise"
        ),
        np.stack([unfold_reference(core, (2, 0)) @ to_host_array(x) for core in cores]),
        rtol=2e-11,
        atol=2e-11,
    )

    def apply_cp(f):
        return stx.apply(stx.tensor_ops.cp_unfold((f, f, f), row_modes=(0, 1)), x)

    def core_norm(core):
        return stx.norm(stx.tensor_ops.tucker_unfold(core, factors, row_modes=(2, 0)))

    assert_close(
        stx.compute(stx.batch(core_norm, backend.array(cores)), limits=MATRIX_FREE, errors="raise"),
        np.linalg.norm(cores.reshape(3, -1), axis=1),
        rtol=2e-11,
        atol=2e-11,
    )

    factors = cores[:, 0]
    assert_close(
        stx.compute(
            stx.batch(apply_cp, backend.array(factors)), limits=MATRIX_FREE, errors="raise"
        ),
        np.stack([cp_reference((f, f, f), np.ones(2), (0, 1)) @ to_host_array(x) for f in factors]),
        rtol=2e-11,
        atol=2e-11,
    )


def test_unfolding_checkpoints(backend, tmp_path):
    rng = np.random.default_rng(13)
    factors = backend.array(tuple(random(rng, (size, 2)) for size in (2, 3, 4)))
    core = backend.array(random(rng, (2, 2, 2)))
    weights = backend.array(random(rng, (2,)))
    for op in (
        stx.tensor_ops.cp_unfold(factors, weights, row_modes=(2, 0)),
        stx.tensor_ops.tucker_unfold(core, factors, row_modes=(2, 0)),
    ):
        path = tmp_path / "operator.npz"
        stx.serialization.save_operator(op.H, path)
        restored = stx.serialization.load_operator(path, backend=backend.name)
        x = backend.array(random(rng, (op.shape[0],)))
        assert_close(action(restored, x), to_host_array(action(op.H, x)), rtol=2e-11, atol=2e-11)


def test_cp_gram_both_cuts_stay_in_rank_coordinates():
    rng = np.random.default_rng(122)
    factors = tuple(random(rng, (n, 3)) for n in (5, 7, 11, 13))
    weights = random(rng, 3)
    with stx.use_backend("numpy"):
        op = stx.tensor_ops.cp_unfold(factors, weights, row_modes=1)
        assert isinstance(op, stx.tensor_ops.TensorNetwork)
        assert len(set.intersection(*(set(f.ports) for f in op.nodes))) == 1
        assert stx.tensor_ops.cp_unfold(factors).shape == (5, 7 * 11 * 13)
        matrix = cp_reference(factors, weights, (1,))
        for a, m in ((op, matrix), (op.H, matrix.conj().T)):
            rhs = random(rng, (m.shape[1],))
            query = (a.H @ a) @ rhs
            plan = stx.plan(query, limits=MATRIX_FREE)
            assert_close(
                plan(query, errors="raise"),
                m.conj().T @ (m @ rhs),
                rtol=2e-11,
                atol=2e-11,
            )


def test_integer_cp_norm_uses_working_precision():
    with stx.use_backend("numpy"):
        f = np.full((2, 2), 120, dtype=np.int8)
        result = stx.results(stx.norm(stx.tensor_ops.cp_unfold((f, f))), limits=MATRIX_FREE)
        assert result.unwrap() == 57_600


@pytest.mark.parametrize("fill", [0, 1])
def test_like_dtype_override(fill):
    with stx.use_backend("numpy"):
        matrix = np.ones((2, 3), dtype=np.float32)
        make = stx.tensor_ops.ones_like if fill else stx.tensor_ops.zeros_like
        result = stx.compute(make(matrix, dtype=np.complex128))
        assert result.dtype == np.dtype(np.complex128)
        np.testing.assert_array_equal(result, np.full((2, 3), fill))
