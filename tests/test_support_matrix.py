"""CPU support matrix with independent double-precision dense references."""

import pickle
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax.planner.structure import split

DTYPES = ("float32", "float64", "complex64", "complex128")
TRANSFORM_CASES = ("dense_lu", "banded_lu", "sparse_gmres")


@pytest.fixture(params=("jax", "torch"))
def backend(request):
    return request.getfixturevalue(request.param + "_cpu")


@pytest.fixture
def jax_cpu():
    device = jax.devices("cpu")[0]
    with jax.enable_x64(), jax.default_device(device):
        yield SimpleNamespace(
            name="jax",
            device=device,
            array=jnp.asarray,
            host=np.asarray,
            key=jax.random.key,
            normal=lambda key, shape, dtype: jax.random.normal(key, shape, dtype),
        )


@pytest.fixture
def torch_cpu():
    torch = pytest.importorskip("torch")
    device = torch.device("cpu")

    def array(value, dtype):
        return torch.tensor(value, dtype=getattr(torch, dtype), device=device)

    def normal(key, shape, dtype):
        generator = torch.Generator(device=device).manual_seed(key.item())
        return torch.randn(shape, dtype=getattr(torch, dtype), generator=generator, device=device)

    yield SimpleNamespace(
        name="torch",
        device=device,
        array=array,
        host=lambda x: x.detach().numpy(),
        key=lambda seed: array(seed, "int64"),
        normal=normal,
        torch=torch,
    )


@pytest.fixture(params=DTYPES)
def dtype(request):
    return request.param


@pytest.fixture
def torch_compile(torch_cpu):
    # Each test captures a different program or dtype on the same Python code object.
    torch = torch_cpu.torch
    torch._dynamo.reset()
    yield torch.compile
    torch._dynamo.reset()


def _entries(dtype, real, imag=0):
    data = np.asarray(real)
    if np.dtype(dtype).kind == "c":
        data = data + 1j * np.asarray(imag)
    return data.astype(dtype)


def _wide(data):
    return data.astype(np.complex128 if np.iscomplexobj(data) else np.float64)


def _rhs(dtype, n):
    return _entries(dtype, np.linspace(-1, 2, n), np.linspace(0.5, -1, n))


def _band_data(dtype):
    diagonal = _entries(dtype, [4, 5, 6, 7])
    lower = _entries(dtype, [0.5, -0.25, 0.75], [0.25, 0.5, -0.125])
    upper = _entries(dtype, [-0.25, 0.75, 0.125], [0.5, -0.25, 0.25])
    return diagonal, lower, upper


def _band_matrix(diagonal, lower, upper):
    return np.diag(diagonal) + np.diag(lower, -1) + np.diag(upper, 1)


def _block_matrix(a, b):
    matrix = np.zeros((len(a) + len(b), len(a) + len(b)), dtype=a.dtype)
    matrix[: len(a), : len(a)] = a
    matrix[len(a) :, len(a) :] = b
    return matrix


def _problem(backend, dtype, case, *, scale=None, rhs=None):
    d, lower, upper = _band_data(dtype)
    spd = sx.positive_definite

    def array(value):
        value = backend.array(value, dtype)
        return value if scale is None else scale * value

    matrix = _band_matrix(d, lower, upper)
    hermitian = _band_matrix(d, lower, lower.conj())
    method = None
    if case == "dense_cholesky":
        # Include a second off-diagonal so this is a stored dense problem.
        hermitian[2, 0] = _entries(dtype, 0.25, 0.125)
        hermitian[0, 2] = hermitian[2, 0].conj()
        operator, reference = sx.dense(array(hermitian), spd), hermitian
    elif case == "dense_lu":
        operator, reference = sx.dense(array(matrix)), matrix
    elif case == "diagonal":
        operator, reference = sx.diag(array(d)), np.diag(d)
    elif case == "triangular":
        operator, reference = sx.triangular(array(matrix)), np.tril(matrix)
    elif case == "banded_cholesky":
        operator, reference = (
            sx.banded((array(lower), array(d), array(lower.conj())), (-1, 0, 1), spd),
            hermitian,
        )
    elif case == "banded_lu":
        operator, reference = sx.banded((array(lower), array(d), array(upper)), (-1, 0, 1)), matrix
    elif case == "toeplitz":
        column = _entries(dtype, [4, 0.25, -0.5, 0.125], [0, 0.5, 0.125, -0.25])
        offsets = np.arange(len(column))[:, None] - np.arange(len(column))
        reference = np.where(offsets < 0, column[-offsets].conj(), column[offsets])
        operator = sx.toeplitz(array(column), spd)
    elif case in ("circulant", "kronecker_sum"):
        column = _entries(dtype, [3, -0.25, -0.25], [0, -0.5, 0.5])
        offsets = (np.arange(len(column))[:, None] - np.arange(len(column))) % len(column)
        operator, reference = sx.circulant(array(column), spd), column[offsets]
        if case == "kronecker_sum":
            operator = sx.kron(sx.dense(array(hermitian), spd), sx.identity(len(column))) + sx.kron(
                sx.identity(len(d)), operator
            )
            reference = np.kron(hermitian, np.eye(len(column))) + np.kron(np.eye(len(d)), reference)
    elif case == "woodbury":
        u = _entries(dtype, [[0.5], [1], [-0.5], [0.25]], [[1], [0], [0.25], [-0.5]])
        operator = sx.diag(array(d), spd) + sx.low_rank(array(u))
        reference = np.diag(_wide(d)) + _wide(u) @ _wide(u).conj().T
    elif case == "block_diagonal":
        operator = sx.block_diag(sx.diag(array(d)), sx.triangular(array(matrix)))
        reference = _block_matrix(np.diag(d), np.tril(matrix))
    elif case == "stack":
        blocks = np.stack((matrix, matrix.T * 2))
        operator = sx.stack(sx.dense, array(blocks))
        reference = _block_matrix(*blocks)
    else:
        is_cg = case == "sparse_cg"
        reference = hermitian if is_cg else matrix
        rows, cols = np.nonzero(reference)
        props = (spd,) if is_cg else ()
        operator = sx.sparse(
            array(reference[rows, cols]),
            backend.array(rows, "int32"),
            backend.array(cols, "int32"),
            reference.shape,
            *props,
        )
        options = dict(rtol=16 * float(np.finfo(dtype).eps), max_iterations=12, preconditioner=None)
        method = sx.CG(**options) if is_cg else sx.GMRES(restart=len(d), **options)
    vector = _rhs(dtype, len(reference))
    rhs = backend.array(vector, dtype) if rhs is None else rhs
    return sx.solve(operator, rhs, method=method), _wide(reference), _wide(vector)


def _close(actual, expected, dtype, *, eps_multiple=64):
    tolerance = eps_multiple * np.finfo(dtype).eps
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def _value(result, backend, dtype):
    assert bool(result.ok), result
    assert result.value.device == backend.device
    data = backend.host(result.value)
    assert data.dtype == np.dtype(dtype)
    assert np.isfinite(data).all()
    return data


@pytest.mark.parametrize(
    ("case", "rule", "form"),
    [
        ("dense_cholesky", "cholesky", 0),
        ("dense_lu", "lu", 0),
        ("diagonal", "solve_diagonal", 0),
        ("triangular", "solve_triangular", 0),
        ("banded_cholesky", "banded_cholesky", 0),
        ("banded_lu", "banded_lu", 0),
        ("toeplitz", "solve_toeplitz", 0),
        ("circulant", "diagonalize_circulant", 0),
        ("kronecker_sum", "diagonalize_circulant", 16),
        ("woodbury", "woodbury", 1),
        ("block_diagonal", "apply_block_diagonal", 0),
        ("stack", "blockwise", 0),
        ("sparse_cg", "conjugate_gradients", 0),
        ("sparse_gmres", "generalized_minimal_residual", 0),
    ],
)
def test_solve_matrix(backend, dtype, case, rule, form):
    query, matrix, rhs = _problem(backend, dtype, case)
    plan = sx.plan(query, limits=sx.Limits(form=form))
    assert rule in {selected.name for selected in plan.rules_used}
    result = plan(query)
    solution = _value(result, backend, dtype)
    _close(solution, np.linalg.solve(matrix, rhs), dtype)
    residual = np.linalg.norm(rhs - matrix @ solution)
    if query.method is None:
        rounding = 8 * len(rhs) * np.finfo(dtype).eps
        denominator = np.linalg.norm(matrix, 2) * np.linalg.norm(solution) + np.linalg.norm(rhs)
        assert residual / denominator <= rounding
        assert 0 <= result.diagnostics.backward_error <= rounding
    else:
        assert residual <= query.method.rtol * np.linalg.norm(rhs)
        assert 0 < result.diagnostics.iterations <= query.method.max_iterations


def test_queries(backend, dtype):
    d, lower, upper = _band_data(dtype)
    hermitian = _band_matrix(d, lower, lower.conj())
    general = _band_matrix(d, lower, upper)
    # Make the general determinant have a nontrivial phase, including for real inputs.
    general[0, 0] = _entries(dtype, -4, 0.75)
    rect = general[:, :3].copy()
    rhs = _rhs(dtype, len(d))
    spd = sx.dense(backend.array(hermitian, dtype), sx.positive_definite)
    general_op = sx.dense(backend.array(general, dtype))
    rect_op = sx.dense(backend.array(rect, dtype))
    b = backend.array(rhs, dtype)
    queries = dict(
        logdet=sx.logdet(spd),
        slogdet=sx.slogdet(general_op),
        inverse_diagonal=sx.diagonal(sx.inv(spd)),
        trace=sx.trace(spd),
        quad=sx.quad(sx.inv(spd), b),
        least_squares=sx.lstsq(rect_op, b),
        eigenvalues=sx.eigvals(spd),
        singular_values=sx.svdvals(rect_op),
    )
    results = sx.compute(queries)
    a, general, rect, rhs = map(_wide, (hermitian, general, rect, rhs))
    real_dtype = np.empty((), dtype).real.dtype
    expected = dict(
        logdet=(np.linalg.slogdet(a)[1], real_dtype),
        inverse_diagonal=(np.linalg.inv(a).diagonal(), dtype),
        trace=(np.trace(a), dtype),
        quad=(np.vdot(rhs, np.linalg.solve(a, rhs)), dtype),
        least_squares=(np.linalg.lstsq(rect, rhs, rcond=None)[0], dtype),
        eigenvalues=(np.linalg.eigvalsh(a), real_dtype),
        singular_values=(np.linalg.svd(rect, compute_uv=False), real_dtype),
    )
    for name, (answer, output_dtype) in expected.items():
        _close(_value(results[name], backend, output_dtype), answer, dtype)
    determinant = results["slogdet"]
    assert bool(determinant.ok)
    for part, answer, output_dtype in zip(
        determinant.value, np.linalg.slogdet(general), (dtype, real_dtype), strict=True
    ):
        assert part.device == backend.device
        assert backend.host(part).dtype == np.dtype(output_dtype)
        _close(backend.host(part), answer, dtype)


def test_sample_matches_the_chosen_root(backend, dtype):
    d, lower, _ = _band_data(dtype)
    matrix = _band_matrix(d, lower, lower.conj())
    operator = sx.dense(backend.array(matrix, dtype), sx.positive_definite)
    key = backend.key(123)
    query = sx.sample(operator, key, count=3)
    plan = sx.plan(query)
    assert "cholesky" in plan.explain()
    draws = _value(plan(query), backend, dtype)
    noise = backend.host(backend.normal(key, draws.shape, dtype))
    _close(draws, np.linalg.cholesky(_wide(matrix)) @ _wide(noise), dtype)
    np.testing.assert_array_equal(draws, _value(plan(query), backend, dtype))
    rekeyed = sx.sample(operator, backend.key(124), count=3)
    assert not np.array_equal(draws, _value(plan(rekeyed), backend, dtype))


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("singular", sx.Status.UNRESOLVED),
        ("non_spd", sx.Status.VIOLATED),
        ("violated_hermitian", sx.Status.VIOLATED),
        ("unresolved_pivot", sx.Status.UNRESOLVED),
        ("iteration_limit", sx.Status.NOT_CONVERGED),
    ],
)
def test_failed_solves_mask_every_rhs(backend, dtype, case, expected):
    d, lower, upper = _band_data(dtype)
    method = None
    if case == "singular":
        matrix = _band_matrix(d, lower, upper)
        matrix[-1] = 0
        operator = sx.dense(backend.array(matrix, dtype))
    elif case == "non_spd":
        d[-1] *= -1
        operator = sx.dense(backend.array(np.diag(d), dtype), sx.positive_definite)
    elif case == "violated_hermitian":
        column = _entries(dtype, [4, 0.5, -0.25, 0.125], [0, 0, 0, 0.25])
        operator = sx.circulant(backend.array(column, dtype), sx.positive_definite)
    elif case == "unresolved_pivot":
        d[-1] = np.finfo(dtype).eps / 16
        matrix = _band_matrix(d, lower, upper)
        operator = sx.triangular(backend.array(matrix, dtype))
    else:
        operator = sx.dense(backend.array(_band_matrix(d, lower, upper), dtype))
        method = sx.GMRES(max_iterations=0, preconditioner=None)
    rhs = _rhs(dtype, len(d))
    query = sx.solve(operator, backend.array(np.column_stack((rhs, 2 * rhs)), dtype), method=method)
    plan = sx.plan(query)
    if case == "violated_hermitian":
        assert sx.hermitian in {prop for _, prop in plan.verified}
    result = plan(query)
    np.testing.assert_array_equal(backend.host(result.status), [expected, expected])
    value = backend.host(result.value)
    assert value.dtype == np.dtype(dtype)
    assert np.isnan(value).all()


def _transform_problem(backend, dtype, case):
    query, matrix, rhs = _problem(backend, dtype, case)
    plan = sx.plan(query, limits=sx.Limits(form=0))

    def request(scale, vector):
        queries, _, _ = _problem(backend, dtype, case, scale=scale, rhs=vector)
        return queries

    scale = backend.array(1, dtype)
    weight = _wide(_rhs(dtype, len(rhs))[::-1])
    solution = np.linalg.solve(matrix, rhs)
    rhs_bar = np.linalg.solve(matrix.conj().T, weight)
    scale_bar = -np.vdot(solution, weight)
    return request, plan, (scale, query.vector), weight, (scale_bar, rhs_bar)


@pytest.mark.parametrize("case", TRANSFORM_CASES)
def test_jax_transforms(jax_cpu, dtype, case):
    request, plan, inputs, weight, expected_bars = _transform_problem(jax_cpu, dtype, case)
    scale, rhs = inputs

    def run(a, b):
        return plan(request(a, b))

    eager = run(*inputs)
    eager_value = _value(eager, jax_cpu, dtype)
    compiled = jax.jit(run)(*inputs)
    _close(_value(compiled, jax_cpu, dtype), eager_value, dtype)

    batch = jnp.stack((scale, 2 * scale)), jnp.stack((rhs, -rhs))
    loop = [run(a, b) for a, b in zip(*batch, strict=True)]
    expected = np.stack([_value(result, jax_cpu, dtype) for result in loop])
    mapped = jax.vmap(run)
    for operation in (mapped, jax.jit(mapped)):
        _close(_value(operation(*batch), jax_cpu, dtype), expected, dtype)

    def loss(a, b):
        return jnp.vdot(jnp.asarray(weight, dtype=dtype), run(a, b).value).real

    grad = jax.grad(loss, argnums=(0, 1))
    bars = grad(*inputs)
    for actual, exact in zip(bars, expected_bars, strict=True):
        _close(actual.conj(), exact, dtype)
    for staged, unstaged in zip(jax.jit(grad)(*inputs), bars, strict=True):
        _close(staged, unstaged, dtype)

    scale_direction = 0.25j if np.dtype(dtype).kind == "c" else 0.25
    direction = jnp.asarray(scale_direction, dtype=dtype), jnp.flip(rhs)
    loss_value, tangent = jax.jvp(loss, inputs, direction)
    _close(loss_value, np.vdot(weight, eager_value).real, dtype)
    # JAX reports complex cotangents in the bilinear convention.
    transpose = sum(jnp.sum(bar * delta).real for bar, delta in zip(bars, direction, strict=True))
    dense_tangent = sum(
        np.vdot(bar, delta).real for bar, delta in zip(expected_bars, direction, strict=True)
    )
    _close(tangent, dense_tangent, dtype)
    _close(tangent, transpose, dtype)


@pytest.mark.parametrize("case", TRANSFORM_CASES)
def test_torch_autograd_and_fullgraph(torch_cpu, torch_compile, dtype, case):
    request, plan, inputs, weight, expected_bars = _transform_problem(torch_cpu, dtype, case)
    torch = torch_cpu.torch
    query = request(*inputs)
    _, arrays = split(query)
    eager = plan(query)
    eager_value = _value(eager, torch_cpu, dtype)
    compiled = torch_compile(plan.call, backend="eager", fullgraph=True)
    ((value, status, _),), _ = compiled(*arrays)
    assert status == sx.Status.OK
    assert value.dtype == eager.value.dtype and value.device == eager.value.device
    _close(torch_cpu.host(value), eager_value, dtype)

    differentiable = tuple(x.requires_grad_() for x in inputs)
    result = plan(request(*differentiable))
    weight = torch_cpu.array(weight, dtype)
    loss = torch.vdot(weight, result.value).real
    bars = torch.autograd.grad(loss, differentiable)
    for actual, exact in zip(bars, expected_bars, strict=True):
        _close(torch_cpu.host(actual), exact, dtype)


@pytest.mark.parametrize("transform", ["vmap", "double_backward"])
def test_torch_refuses_unsupported_whole_plan_transforms(torch_cpu, transform):
    torch = torch_cpu.torch
    request, plan, inputs, _, _ = _transform_problem(torch_cpu, "float64", "dense_lu")

    def value(a, b):
        return plan(request(a, b)).value

    if transform == "vmap":
        with pytest.raises(sx.Unsupported, match="batched transforms of a plan.*torch"):
            torch.func.vmap(value)(*(torch.stack((x, 2 * x)) for x in inputs))
    else:
        differentiable = tuple(x.requires_grad_() for x in inputs)
        bars = torch.autograd.grad(value(*differentiable).sum(), differentiable, create_graph=True)
        with pytest.raises(sx.Unsupported, match="second derivatives of a Structax plan"):
            torch.autograd.grad(sum(bar.sum() for bar in bars), differentiable)


def test_pickle_and_plan_reuse(backend, dtype):
    d, lower, upper = _band_data(dtype)
    matrix = _band_matrix(d, lower, upper)
    rhs = _rhs(dtype, len(d))

    def query(a, b):
        return sx.solve(sx.dense(backend.array(a, dtype)), backend.array(b, dtype))

    first = query(matrix, rhs)
    second = query(2 * matrix, -rhs)
    singular = query(np.zeros_like(matrix), rhs)
    limits = sx.Limits(form=0)
    assert pickle.loads(pickle.dumps(limits)) == limits
    for status in sx.Status:
        assert pickle.loads(pickle.dumps(status)) is status
    plan = sx.plan(first, limits=limits)
    assert sx.plan(second, limits=limits) is sx.plan(singular, limits=limits) is plan
    assert first.vector is not second.vector
    _close(_value(plan(first), backend, dtype), np.linalg.solve(_wide(matrix), _wide(rhs)), dtype)
    second_result = plan(second)
    solution = _value(second_result, backend, dtype)
    _close(solution, np.linalg.solve(2 * _wide(matrix), -_wide(rhs)), dtype)
    failure = plan(singular)
    assert failure.status == sx.Status.UNRESOLVED
    assert np.isnan(backend.host(failure.value)).all()

    for result in (second_result, failure):
        restored = pickle.loads(pickle.dumps(result))
        assert isinstance(restored, sx.Result)
        for original, copy in (
            (result.value, restored.value),
            (result.status, restored.status),
            (result.diagnostics.backward_error, restored.diagnostics.backward_error),
        ):
            assert copy.device == backend.device
            assert copy.dtype == original.dtype
            np.testing.assert_array_equal(backend.host(copy), backend.host(original))
    with pytest.raises(pickle.PicklingError):
        pickle.dumps(plan)


def _exported_solve(dtype):
    from jax import export

    def query(d, b):
        return sx.solve(sx.diag(d), b)

    d = jnp.array([2, 4], dtype=dtype)
    b = jnp.asarray(_rhs(dtype, 2))
    inputs = d, b
    plan = sx.plan(query(*inputs))

    def run(d, b):
        return plan(query(d, b))

    def arrays(d, b):
        result = run(d, b)
        return result.value, result.status, result.diagnostics.backward_error

    return export, inputs, run, arrays


def test_jax_export_in_process(jax_cpu, dtype):
    export, inputs, run, _ = _exported_solve(dtype)
    compiled = export.export(jax.jit(run))(*inputs)
    changed = inputs[0] * 2, -inputs[1]
    _close(_value(compiled.call(*changed), jax_cpu, dtype), run(*changed).value, dtype)


def test_jax_export_bytes(jax_cpu, dtype):
    pytest.importorskip("flatbuffers")
    export, inputs, run, arrays = _exported_solve(dtype)
    with pytest.raises(ValueError, match=r"unregistered type.*structax\."):
        export.export(jax.jit(run))(*inputs).serialize()

    compiled = export.export(jax.jit(arrays))(*inputs)
    restored = export.deserialize(compiled.serialize())
    for d, b in (inputs, (inputs[0].at[0].set(0), inputs[1])):
        for actual, expected in zip(restored.call(d, b), compiled.call(d, b), strict=True):
            np.testing.assert_array_equal(actual, expected)
    value, status, _ = restored.call(*inputs)
    assert status == sx.Status.OK
    _close(value, inputs[1] / inputs[0], dtype)
    value, status, _ = restored.call(inputs[0].at[0].set(0), inputs[1])
    assert status == sx.Status.UNRESOLVED
    assert np.isnan(value).all()


def test_float16_diagonal_solve(backend):
    d = backend.array([3, 5, 7], "float16")
    b = backend.array([1, -2, 1], "float16")
    result = sx.compute(sx.solve(sx.diag(d), b))
    solution = _value(result, backend, "float16")
    expected = _wide(backend.host(b)) / _wide(backend.host(d))
    _close(solution, expected, "float16", eps_multiple=1)
    assert 0 <= result.diagnostics.backward_error <= np.finfo("float16").eps


@pytest.mark.parametrize("spd", [False, True], ids=["lu", "cholesky"])
def test_float16_dense_factorization_refused(backend, spd):
    a = backend.array([[4, 1], [1, 3]], "float16")
    b = backend.array([1, -2], "float16")
    operator = sx.dense(a, sx.positive_definite) if spd else sx.dense(a)
    query = sx.solve(operator, b)
    if backend.name == "jax":
        with pytest.raises(
            (TypeError, NotImplementedError), match=r"(does not accept|Unsupported) dtype float16"
        ):
            sx.compute(query)
    else:
        with pytest.raises(NotImplementedError, match="not implemented for 'Half'"):
            sx.compute(query)


def test_bfloat16_arithmetic_refused(backend):
    d = backend.array([3, 5], "bfloat16")
    b = backend.array([1, -2], "float32")
    with pytest.raises(TypeError, match="bfloat16 arithmetic.*Cast to float32"):
        sx.diag(d)
    with pytest.raises(TypeError, match="bfloat16 arithmetic.*Cast to float32"):
        sx.solve(sx.diag(b), d)
