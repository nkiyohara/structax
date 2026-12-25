"""Parallel PyTorch recurrences, resource bounds, transforms and graph capture."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.backends import by_name
from structax.families.lti_state_space import lti_state_space
from structax.families.semiseparable import semiseparable
from structax.planner.structure import separate_inputs

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from structax.backends.torch import (  # noqa: E402
    _inverse_permutation,
    _permutation_sign,
    _pivots_to_permutation,
)
from structax.backends.torch_loops import (  # noqa: E402
    affine_scan,
    associative_scan,
    conjugate_gradient,
    scan,
)


@pytest.fixture(autouse=True)
def reset_compiler():
    yield
    torch._dynamo.reset()


def _compose(left, right):
    a, b = left
    c, d = right
    return c * a, c * b + d


@pytest.mark.parametrize("n", [0, 1, 2, 3, 17, 64, 129])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_associative_scan_tree_order_depth_and_jax(n, reverse, dtype):
    generator = torch.Generator().manual_seed(71)
    a = 0.8 + 0.02 * torch.randn((n, 2, 3), dtype=dtype, generator=generator)
    b = torch.randn((n, 2, 3), dtype=dtype, generator=generator)
    calls = []

    def combine(left, right):
        calls.append(left[0].shape[0])
        return _compose(left, right)

    actual = associative_scan(combine, (a, b), reverse=reverse)
    assert len(calls) == ((n - 1).bit_length() if n else 0)
    assert calls == [n - 2**i for i in range(len(calls))]
    if n:
        expected = jax.lax.associative_scan(
            _compose, (jnp.asarray(a.numpy()), jnp.asarray(b.numpy())), reverse=reverse
        )
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, rtol=2e-14, atol=2e-14)
    else:
        assert all(x.shape == (0, 2, 3) for x in actual)
    nested = {"sum": b, "nested": (a,)}
    result = associative_scan(
        lambda x, y: {"sum": x["sum"] + y["sum"], "nested": (x["nested"][0] + y["nested"][0],)},
        nested,
    )
    torch.testing.assert_close(result["sum"], b.cumsum(0))


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_associative_scan_compilation_and_both_derivatives(dtype):
    a = torch.full((19, 2), 0.8, dtype=dtype, requires_grad=True)
    b = torch.linspace(0.1, 1, 38, dtype=torch.float64).reshape(19, 2).to(dtype)
    b.requires_grad_()

    def parallel(a, b):
        return associative_scan(_compose, (a, b))[1]

    def sequential(a, b):
        return scan(
            lambda carry, row: (row[0] * carry + row[1], row[0] * carry + row[1]),
            torch.zeros_like(b[0]),
            (a, b),
        )[1]

    compiled = torch.compile(parallel, backend="aot_eager", fullgraph=True)
    actual, reference = compiled(a, b), sequential(a, b)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual.abs().square().sum(), (a, b)),
        torch.autograd.grad(reference.abs().square().sum(), (a, b)),
    )
    directions = (torch.ones_like(a), torch.ones_like(b))
    torch.testing.assert_close(
        torch.func.jvp(parallel, (a, b), directions),
        torch.func.jvp(sequential, (a, b), directions),
    )
    batch = torch.stack((b, 2 * b))
    torch.testing.assert_close(
        torch.func.vmap(lambda x: parallel(a, x))(batch),
        torch.stack((parallel(a, b), parallel(a, 2 * b))),
    )
    assert by_name("torch").kernels["_semiseparable_associative_scan"].func is affine_scan


def _sequential(step, state, *arrays):
    final, outputs = scan(lambda carry, rows: step(carry, *rows), state, arrays)
    return final, outputs, state.new_zeros((arrays[0].shape[0],), dtype=torch.int32)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_affine_scan_accepts_parallel_and_preserves_ad(dense, dtype):
    n = 65
    source = torch.linspace(0.1, 1, n * 4, dtype=torch.float64).reshape(n, 2, 2).to(dtype)
    transfer = (
        torch.eye(2, dtype=dtype).expand(n, 2, 2) * 0.8
        if dense
        else torch.full((n, 2), 0.8, dtype=dtype)
    )
    state = torch.ones((2, 2), dtype=dtype)

    def step(carry, b, a):
        return (a @ carry if dense else a[:, None] * carry) + b, carry

    def rejected(*args):
        raise AssertionError("Safe affine prefixes must use the parallel implementation")

    def parallel(source, transfer):
        return affine_scan(
            rejected, step, state, source, transfer, block_sources=True, dense_transfers=dense
        )[:2]

    def sequential(source, transfer):
        return _sequential(step, state, source, transfer)[:2]

    torch.testing.assert_close(parallel(source, transfer), sequential(source, transfer))
    directions = (torch.ones_like(source), torch.ones_like(transfer))
    torch.testing.assert_close(
        torch.func.jvp(parallel, (source, transfer), directions),
        torch.func.jvp(sequential, (source, transfer), directions),
    )
    source, transfer = source.requires_grad_(), transfer.requires_grad_()
    for function in (parallel, sequential):
        outputs = function(source, transfer)
        gradient = torch.autograd.grad(
            sum(x.abs().square().sum() for x in outputs), (source, transfer)
        )
        if function is parallel:
            expected = gradient
        else:
            torch.testing.assert_close(gradient, expected)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_affine_range_fallback_does_not_poison_derivatives(scale):
    source = torch.zeros((65, 1, 1), dtype=torch.float64)
    source[-1] = 1
    source.requires_grad_()
    transfer = torch.ones((65, 1), dtype=torch.float64)
    transfer[:2] = scale
    state = torch.zeros((1, 1), dtype=torch.float64)
    calls = []

    def step(carry, b, a):
        return a[:, None] * carry + b, carry

    def fallback(*args):
        calls.append(True)
        return _sequential(*args)

    result = affine_scan(fallback, step, state, source, transfer, block_sources=True)
    assert calls == [True]
    torch.testing.assert_close(result, _sequential(step, state, source, transfer))
    gradient = torch.autograd.grad(result[0].sum(), source)[0]
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("preconditioned", [False, True])
@pytest.mark.parametrize("warm", [False, True])
def test_cg_columns_match_vector_jax_and_numpy(dtype, preconditioned, warm):
    from structax.backends.jax_loops import conjugate_gradient as jax_cg

    d = torch.arange(1, 7, dtype=torch.float64).to(dtype)
    rhs = torch.arange(1, 25, dtype=torch.float64).reshape(6, 4).to(dtype)
    if dtype.is_complex:
        rhs = rhs + 0.3j * rhs.flip((0,))
    rhs[:, 0] = 0
    guess = rhs / d[:, None] if warm else None
    if guess is not None:
        guess[:, 2:] = 0

    def action(x):
        return (d * x, x.new_zeros((), dtype=torch.int32))

    pre = (lambda x: (x / d, x.new_zeros((), dtype=torch.int32))) if preconditioned else None
    options = dict(rtol=1e-12, atol=0, max_iterations=12)
    actual = conjugate_gradient(action, rhs, pre, x0=guess, **options)
    torch.testing.assert_close(actual[0], rhs / d[:, None])
    assert actual[1].all() and not actual[3].any()
    for i in range(4):
        reference = conjugate_gradient(
            action, rhs[:, i], pre, x0=None if guess is None else guess[:, i], **options
        )
        for value, expected in zip(actual, reference, strict=True):
            torch.testing.assert_close(value[:, i] if value.ndim == 2 else value[i], expected)
    jd, jb = jnp.asarray(d.numpy()), jnp.asarray(rhs.numpy())
    expected = jax_cg(
        lambda x: (jd * x, jnp.int32(0)),
        jb,
        (lambda x: (x / jd, jnp.int32(0))) if preconditioned else None,
        x0=None if guess is None else jnp.asarray(guess.numpy()),
        **options,
    )
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        actual[0], np.linalg.solve(np.diag(d.numpy()), rhs.numpy()), rtol=1e-12, atol=1e-12
    )


def test_cg_independent_status_breakdown_nonfinite_and_iterations():
    d = torch.tensor([1.0, -1.0, 2.0, 3.0], dtype=torch.float64)
    b = torch.eye(4, dtype=d.dtype)
    b[:, 3] = float("nan")

    def action(x):
        status = (x[2].abs() > 0).to(torch.int32) * 2
        return d * x, status

    eager = conjugate_gradient(action, b, rtol=1e-12, atol=0, max_iterations=8)
    assert eager[1].tolist() == [True, False, False, False]
    assert eager[2].tolist() == [1, 1, 1, 0]
    assert eager[3].tolist() == [0, 0, 2, 0]
    compiled = torch.compile(
        lambda x: conjugate_gradient(action, x, rtol=1e-12, atol=0, max_iterations=8),
        backend="eager",
        fullgraph=True,
    )(b)
    torch.testing.assert_close(compiled, eager, equal_nan=True)


@pytest.mark.parametrize("columns", [1, 8, 64])
def test_cg_action_calls_do_not_grow_with_rhs_count(columns):
    calls = []
    rhs = torch.ones((7, columns), dtype=torch.float64)

    def action(x):
        calls.append(x.shape)
        return 2 * x, x.new_zeros((), dtype=torch.int32)

    result = conjugate_gradient(action, rhs, rtol=1e-12, atol=0, max_iterations=4)
    assert calls == [(7,), (7,)]
    torch.testing.assert_close(result[0], rhs / 2)


def test_cg_empty_rhs_zero_iterations_and_forward_reverse_ad():
    def action(x):
        return (
            torch.arange(1, 5, dtype=x.real.dtype) * x,
            x.new_zeros((), dtype=torch.int32),
        )

    for shape in [(0,), (0, 2), (4, 0)]:
        b = torch.empty(shape, dtype=torch.float64)
        value, converged, count, status = conjugate_gradient(
            action if shape[0] else lambda x: (x, x.new_zeros((), dtype=torch.int32)),
            b,
            rtol=1e-12,
            atol=0,
            max_iterations=3,
        )
        assert value.shape == b.shape and converged.all() and not count.any() and not status.any()
    b = torch.arange(1, 13, dtype=torch.float64).reshape(4, 3).requires_grad_()
    options = dict(rtol=1e-12, atol=0, max_iterations=8)

    def function(b):
        return conjugate_gradient(action, b, **options)[0]

    expected = b / torch.arange(1, 5, dtype=b.dtype)[:, None]
    result = function(b)
    torch.testing.assert_close(
        torch.autograd.grad(result.square().sum(), b)[0],
        2 * expected / torch.arange(1, 5, dtype=b.dtype)[:, None],
    )
    torch.testing.assert_close(
        torch.func.jvp(function, (b,), (torch.ones_like(b),))[1],
        torch.ones_like(b) / torch.arange(1, 5, dtype=b.dtype)[:, None],
    )
    result = conjugate_gradient(action, b.detach(), **(options | {"max_iterations": 0}))
    assert not result[1].any() and not result[2].any()


@pytest.mark.parametrize("n", [0, 1, 2, 7, 32])
def test_batched_lu_permutations_sign_and_compile(n):
    matrices = torch.randn(
        (3, n, n), dtype=torch.float64, generator=torch.Generator().manual_seed(12)
    )
    _, pivots = torch.linalg.lu_factor(matrices)
    pivots = pivots - 1
    actual = _pivots_to_permutation(pivots)
    expected = np.broadcast_to(np.arange(n), (3, n)).copy()
    for row, steps in zip(expected, pivots.numpy(), strict=True):
        for i, j in enumerate(steps):
            row[i], row[j] = row[j], row[i]
    np.testing.assert_array_equal(actual, expected)
    torch.testing.assert_close(
        _inverse_permutation(actual).gather(-1, actual.long()),
        torch.arange(n, dtype=actual.dtype).expand_as(actual),
    )
    reference = torch.tensor(
        [round(np.linalg.det(np.eye(n)[p])) for p in expected], dtype=torch.int32
    )
    torch.testing.assert_close(_permutation_sign(actual), reference)
    compiled = torch.compile(
        lambda p: (_pivots_to_permutation(p), _permutation_sign(_pivots_to_permutation(p))),
        backend="eager",
        fullgraph=True,
    )
    torch.testing.assert_close(compiled(pivots), (actual, reference))
    torch.testing.assert_close(torch.func.vmap(_permutation_sign)(actual), reference)


@pytest.mark.parametrize(
    "kind", ["dense", "diagonal", "banded", "woodbury", "cg", "kronecker", "semiseparable", "lti"]
)
def test_compiled_plans_match_eager_and_jax(kind):
    def query(array):
        d = array(np.array([4.0, 5.0, 6.0]))
        b = array(np.arange(1.0, 7.0).reshape(3, 2))
        if kind == "dense":
            op = stx.dense(array(np.array([[4.0, 0.1, 0.2], [0.1, 5.0, 0.3], [0.2, 0.3, 6.0]])))
        elif kind == "diagonal":
            op = stx.diag(d)
        elif kind == "banded":
            off = array(np.array([0.2, 0.3]))
            op = stx.banded((off, d, off), (-1, 0, 1), stx.positive_definite)
        elif kind == "woodbury":
            op = stx.diag(d, stx.positive_definite) + stx.low_rank(
                array(np.array([[0.1], [0.2], [0.3]]))
            )
        elif kind == "cg":
            op = stx.dense(array(np.diag([4.0, 5.0, 6.0])), stx.positive_definite)
            return stx.solve(
                op, b, method=stx.methods.CG(rtol=1e-12, max_iterations=6, preconditioner=None)
            )
        elif kind == "kronecker":
            op = stx.kron(stx.diag(d), stx.dense(array(np.array([[2.0, 0.1], [0.1, 3.0]]))))
            b = array(np.arange(1.0, 13.0).reshape(6, 2))
        elif kind == "semiseparable":
            n = 65
            op = semiseparable(
                array(np.full(n, 4.0)),
                array(np.full((n, 1), 0.2)),
                array(np.full((n, 1), 0.3)),
                transitions=array(np.full((n - 1, 1), 0.8)),
            )
            return op @ array(np.linspace(0.1, 1.0, n))
        else:
            op = lti_state_space(
                stx.diag(array(np.array([0.8, 0.7]))),
                array(np.array([0.2, 0.3])),
                array(np.array([0.4, 0.5])),
                length=65,
            )
            return op @ array(np.linspace(0.1, 1.0, 65))
        return stx.solve(op, b)

    q = query(torch.as_tensor)
    limits = (
        stx.Limits(max_dense_entries=1)
        if kind == "woodbury"
        else stx.Limits(max_dense_entries=0)
        if kind in ("semiseparable", "lti")
        else stx.Limits()
    )
    rules = (
        stx.api.default_rules.without("query_lti_toeplitz")
        if kind == "lti"
        else stx.api.default_rules
    )
    plan = stx.plan(q, limits=limits, rules=rules)
    if kind in ("semiseparable", "lti"):
        assert any(ins.op == "_semiseparable_associative_scan" for ins in plan._program.body)
    _, arrays = separate_inputs(q)
    expected, _ = plan._call(*arrays)
    actual, _ = torch.compile(plan._call, backend="eager", fullgraph=True, isolate_recompiles=True)(
        *arrays
    )
    torch.testing.assert_close(actual, expected)
    jax_result = stx.compute(query(jnp.asarray), limits=limits, rules=rules)
    ((value, status, _),) = actual
    assert (status == stx.Status.OK).all()
    np.testing.assert_allclose(value, jax_result, rtol=2e-12, atol=2e-12)


def test_map_vectorizes_complex_ops_and_warns_on_required_fallback():
    mapped = by_name("torch").kernels["map"]
    x = torch.ones((17, 3), dtype=torch.complex128) * (1 + 2j)
    calls = []

    def body(row):
        calls.append(row.shape)
        return row.conj() * row

    torch.testing.assert_close(mapped(body, x, count=17), x.abs().square().to(x.dtype))
    assert calls == [(3,)]

    def function(x):
        return mapped(lambda row: row.conj() * row, x, count=17)

    torch.testing.assert_close(
        torch.compile(function, backend="eager", fullgraph=True)(x), function(x)
    )
    with pytest.warns(RuntimeWarning, match="executing sequentially"):
        result = mapped(lambda row: row if row.sum() > 0 else -row, x.real, count=17)
    torch.testing.assert_close(result, x.real)


def test_lapack_boundaries_preserve_native_diagonal_path_and_ad():
    from structax.backends import torch_lapack

    def forbidden(*args, **kwargs):
        raise AssertionError("SciPy must not run in native or transformed paths")

    def fallback(bands, *, width):
        return bands.sqrt()

    dispatch = torch_lapack.with_lapack(forbidden, fallback)
    bands = torch.full((1, 4), 4.0, dtype=torch.float64)
    torch.testing.assert_close(dispatch(bands, width=0), bands.sqrt())
    bands.requires_grad_()
    torch.testing.assert_close(dispatch(bands, width=1), bands.sqrt())
    torch.testing.assert_close(
        torch.func.jvp(lambda x: dispatch(x, width=1), (bands,), (torch.ones_like(bands),))[1],
        torch.full_like(bands, 0.25),
    )
    compiled = torch.compile(lambda x: dispatch(x, width=1), backend="aot_eager", fullgraph=True)
    result = compiled(bands)
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), bands)[0], torch.full_like(bands, 0.25)
    )
    for name in ("schur", "hessenberg"):
        kernel = by_name("torch").kernels[name]
        with pytest.raises(stx.Unsupported, match="eager CPU"):
            torch.func.jvp(
                kernel, (torch.eye(2, dtype=bands.dtype),), (torch.ones((2, 2), dtype=bands.dtype),)
            )


def test_lu_pivot_forest_exhaustive_and_nested_vmap():
    n = 6
    pivots = torch.tensor(list(itertools.product(*(range(i, n) for i in range(n)))))
    expected = torch.arange(n).expand_as(pivots).clone()
    for i in range(n):
        pivot = pivots[:, i : i + 1]
        first = expected[:, i : i + 1].clone()
        expected[:, i : i + 1] = expected.gather(1, pivot)
        expected.scatter_(1, pivot, first)
    nested = pivots.reshape(2, -1, n)
    torch.testing.assert_close(
        torch.func.vmap(torch.func.vmap(_pivots_to_permutation))(nested),
        expected.reshape_as(nested),
    )


def test_inductor_scan_and_multi_rhs_cg():
    def prefixes(x):
        return associative_scan(torch.add, x)

    inputs = torch.linspace(-1, 1, 129 * 3, dtype=torch.float64).reshape(129, 3)
    result = torch.compile(prefixes, fullgraph=True)(inputs)
    torch.testing.assert_close(result, inputs.cumsum(0))

    def solve(b):
        def action(x):
            return torch.arange(1, 5, dtype=x.dtype, device=x.device) * x, x.new_zeros(
                (), dtype=torch.int32
            )

        return conjugate_gradient(action, b, rtol=1e-12, atol=0, max_iterations=8)

    rhs = torch.arange(1, 17, dtype=torch.float64).reshape(4, 4)
    result = torch.compile(solve, fullgraph=True)(rhs)
    torch.testing.assert_close(result, solve(rhs))
    assert result[1].all()


def test_compiled_multi_rhs_cg_plan_gradient():
    matrix = torch.diag(torch.arange(2, 6, dtype=torch.float64)).requires_grad_()
    rhs = torch.arange(1, 13, dtype=matrix.dtype).reshape(4, 3).requires_grad_()
    query = stx.solve(
        stx.dense(matrix, stx.positive_definite),
        rhs,
        method=stx.methods.CG(rtol=1e-12, max_iterations=8, preconditioner=None),
    )
    plan = stx.plan(query)
    _, arrays = separate_inputs(query)
    (((result, status, _),), _) = torch.compile(
        plan._call, backend="aot_eager", fullgraph=True, isolate_recompiles=True
    )(*arrays)
    assert (status == stx.Status.OK).all()
    expected = torch.linalg.solve(matrix, rhs)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(
        torch.autograd.grad(result.square().sum(), (matrix, rhs)),
        torch.autograd.grad(expected.square().sum(), (matrix, rhs)),
    )


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_cg_column_scaling_and_preconditioner_failures(scale):
    b = (
        torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 1.0], [3.0, 0.0, 0.0]], dtype=torch.float64)
        * scale
    )
    d = torch.tensor([2.0, 3.0, 4.0], dtype=b.dtype)

    def action(x):
        return d * x, x.new_zeros((), dtype=torch.int32)

    def precondition(x):
        return x / d * scale, (x[0] == 0).to(torch.int32) * 3

    result = conjugate_gradient(action, b, precondition, rtol=1e-12, atol=0, max_iterations=5)
    torch.testing.assert_close(result[0][:, 0] / scale, b[:, 0] / scale / d)
    assert result[1].tolist() == [True, True, False]
    assert result[2].tolist() == [1, 0, 0]
    assert result[3].tolist() == [0, 0, 3]


def test_long_contractive_affine_scan_keeps_parallel_path():
    n = 2049
    source = torch.ones((n, 1, 1), dtype=torch.float64)
    transfer = torch.full((n, 1), 0.5, dtype=source.dtype)
    state = torch.zeros((1, 1), dtype=source.dtype)

    def step(carry, b, a):
        return a[:, None] * carry + b, carry

    def rejected(*args):
        raise AssertionError("Harmless prefix-product underflow must not serialize the scan")

    actual = affine_scan(rejected, step, state, source, transfer, block_sources=True)
    torch.testing.assert_close(actual, _sequential(step, state, source, transfer))
