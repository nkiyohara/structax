import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import all_axis_cases as representative_cases
from support.support_matrix import (
    DTYPES,
    TRANSFORM_CASES,
    _band_data,
    _band_matrix,
    _entries,
    _exported_solve,
    _problem,
    _rhs,
    _transform_problem,
    _value,
    _wide,
    assert_within_roundoff,
)
from support.support_matrix import cpu_backend as cpu_backend
from support.support_matrix import dtype as dtype
from support.support_matrix import jax_cpu as jax_cpu
from support.support_matrix import torch_compile as torch_compile
from support.support_matrix import torch_cpu as torch_cpu

import structax as stx
from structax.planner.structure import separate_inputs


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
def test_solve_matrix(cpu_backend, dtype, case, rule, form):
    query, matrix, rhs = _problem(cpu_backend, dtype, case)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=form))
    assert rule in {selected.name for selected in plan.rules_used}
    result = plan.results(query)
    solution = _value(result, cpu_backend, dtype)
    assert_within_roundoff(solution, np.linalg.solve(matrix, rhs), dtype)
    residual = np.linalg.norm(rhs - matrix @ solution)
    if query.method is None:
        rounding = 8 * len(rhs) * np.finfo(dtype).eps
        denominator = np.linalg.norm(matrix, 2) * np.linalg.norm(solution) + np.linalg.norm(rhs)
        assert residual / denominator <= rounding
        assert 0 <= result.diagnostics.backward_error <= rounding
    else:
        assert residual <= query.method.rtol * np.linalg.norm(rhs)
        assert 0 < result.diagnostics.iterations <= query.method.max_iterations


def test_queries(cpu_backend, dtype):
    d, lower, upper = _band_data(dtype)
    hermitian = _band_matrix(d, lower, lower.conj())
    general = _band_matrix(d, lower, upper)
    # Make the general determinant have a nontrivial phase, including for real inputs.
    general[0, 0] = _entries(dtype, -4, 0.75)
    rect = general[:, :3].copy()
    rhs = _rhs(dtype, len(d))
    spd = stx.dense(cpu_backend.array(hermitian, dtype), stx.positive_definite)
    general_op = stx.dense(cpu_backend.array(general, dtype))
    rect_op = stx.dense(cpu_backend.array(rect, dtype))
    b = cpu_backend.array(rhs, dtype)
    queries = dict(
        logdet=stx.logdet(spd),
        slogdet=stx.slogdet(general_op),
        inverse_diagonal=stx.diagonal(stx.inv(spd)),
        trace=stx.trace(spd),
        quad=stx.quadratic_form(stx.inv(spd), b),
        least_squares=stx.lstsq(rect_op, b),
        eigenvalues=stx.eigvals(spd),
        singular_values=stx.svdvals(rect_op),
    )
    results = stx.results(queries)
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
        assert_within_roundoff(_value(results[name], cpu_backend, output_dtype), answer, dtype)
    determinant = results["slogdet"]
    assert bool(determinant.ok)
    for part, answer, output_dtype in zip(
        determinant.value, np.linalg.slogdet(general), (dtype, real_dtype), strict=True
    ):
        assert part.device == cpu_backend.device
        assert cpu_backend.host(part).dtype == np.dtype(output_dtype)
        assert_within_roundoff(cpu_backend.host(part), answer, dtype)


def test_sample_matches_the_chosen_root(cpu_backend, dtype):
    d, lower, _ = _band_data(dtype)
    matrix = _band_matrix(d, lower, lower.conj())
    operator = stx.dense(cpu_backend.array(matrix, dtype), stx.positive_definite)
    key = cpu_backend.key(123)
    query = stx.sample(operator, key, num_samples=3)
    plan = stx.plan(query)
    assert "cholesky" in plan.explain()
    draws = _value(plan.results(query), cpu_backend, dtype)
    noise = cpu_backend.host(cpu_backend.normal(key, draws.shape, dtype))
    assert_within_roundoff(draws, np.linalg.cholesky(_wide(matrix)) @ _wide(noise), dtype)
    np.testing.assert_array_equal(draws, _value(plan.results(query), cpu_backend, dtype))
    rekeyed = stx.sample(operator, cpu_backend.key(124), num_samples=3)
    assert not np.array_equal(draws, _value(plan.results(rekeyed), cpu_backend, dtype))


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("singular", stx.Status.UNRESOLVED),
        ("non_spd", stx.Status.VIOLATED),
        ("violated_hermitian", stx.Status.VIOLATED),
        ("unresolved_pivot", stx.Status.UNRESOLVED),
        ("iteration_limit", stx.Status.NOT_CONVERGED),
    ],
)
def test_failed_solves_mask_every_rhs(cpu_backend, dtype, case, expected):
    d, lower, upper = _band_data(dtype)
    method = None
    if case == "singular":
        matrix = _band_matrix(d, lower, upper)
        matrix[-1] = 0
        operator = stx.dense(cpu_backend.array(matrix, dtype))
    elif case == "non_spd":
        d[-1] *= -1
        operator = stx.dense(cpu_backend.array(np.diag(d), dtype), stx.positive_definite)
    elif case == "violated_hermitian":
        column = _entries(dtype, [4, 0.5, -0.25, 0.125], [0, 0, 0, 0.25])
        operator = stx.circulant(cpu_backend.array(column, dtype), stx.positive_definite)
    elif case == "unresolved_pivot":
        d[-1] = np.finfo(dtype).eps / 16
        matrix = _band_matrix(d, lower, upper)
        operator = stx.triangular(cpu_backend.array(matrix, dtype))
    else:
        operator = stx.dense(cpu_backend.array(_band_matrix(d, lower, upper), dtype))
        method = stx.methods.GMRES(max_iterations=0, preconditioner=None)
    rhs = _rhs(dtype, len(d))
    query = stx.solve(
        operator, cpu_backend.array(np.column_stack((rhs, 2 * rhs)), dtype), method=method
    )
    plan = stx.plan(query)
    if case == "violated_hermitian":
        assert stx.hermitian in {prop for _, prop in plan.verified}
    result = plan.results(query)
    np.testing.assert_array_equal(cpu_backend.host(result.status), [expected, expected])
    value = cpu_backend.host(result.value)
    assert value.dtype == np.dtype(dtype)
    assert np.isnan(value).all()


@pytest.mark.slow
@pytest.mark.parametrize("case", TRANSFORM_CASES)
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(dtype, marks=pytest.mark.slow) if dtype in ("float32", "complex64") else dtype
        for dtype in DTYPES
    ],
)
def test_jax_transforms(jax_cpu, dtype, case):
    request, plan, inputs, weight, expected_bars = _transform_problem(jax_cpu, dtype, case)
    scale, rhs = inputs

    def run(a, b):
        return plan.results(request(a, b))

    eager = run(*inputs)
    eager_value = _value(eager, jax_cpu, dtype)
    compiled = jax.jit(run)(*inputs)
    assert_within_roundoff(_value(compiled, jax_cpu, dtype), eager_value, dtype)

    batch = jnp.stack((scale, 2 * scale)), jnp.stack((rhs, -rhs))
    loop = [run(a, b) for a, b in zip(*batch, strict=True)]
    expected = np.stack([_value(result, jax_cpu, dtype) for result in loop])
    mapped = jax.vmap(run)
    for operation in (mapped, jax.jit(mapped)):
        assert_within_roundoff(_value(operation(*batch), jax_cpu, dtype), expected, dtype)

    def loss(a, b):
        return jnp.vdot(jnp.asarray(weight, dtype=dtype), run(a, b).value).real

    grad = jax.grad(loss, argnums=(0, 1))
    bars = grad(*inputs)
    for actual, exact in zip(bars, expected_bars, strict=True):
        assert_within_roundoff(actual.conj(), exact, dtype)
    for staged, unstaged in zip(jax.jit(grad)(*inputs), bars, strict=True):
        assert_within_roundoff(staged, unstaged, dtype)

    scale_direction = 0.25j if np.dtype(dtype).kind == "c" else 0.25
    direction = jnp.asarray(scale_direction, dtype=dtype), jnp.flip(rhs)
    loss_value, tangent = jax.jvp(loss, inputs, direction)
    assert_within_roundoff(loss_value, np.vdot(weight, eager_value).real, dtype)
    # JAX reports complex cotangents in the bilinear convention.
    transpose = sum(jnp.sum(bar * delta).real for bar, delta in zip(bars, direction, strict=True))
    dense_tangent = sum(
        np.vdot(bar, delta).real for bar, delta in zip(expected_bars, direction, strict=True)
    )
    assert_within_roundoff(tangent, dense_tangent, dtype)
    assert_within_roundoff(tangent, transpose, dtype)


@pytest.mark.torch
@pytest.mark.parametrize("case", TRANSFORM_CASES)
def test_torch_autograd_and_fullgraph(torch_cpu, torch_compile, dtype, case):
    request, plan, inputs, weight, expected_bars = _transform_problem(torch_cpu, dtype, case)
    torch = torch_cpu.torch
    query = request(*inputs)
    _, arrays = separate_inputs(query)
    eager = plan.results(query)
    eager_value = _value(eager, torch_cpu, dtype)
    compiled = torch_compile(plan._call, backend="eager", fullgraph=True)
    ((value, status, _),), _ = compiled(*arrays)
    assert status == stx.Status.OK
    assert value.dtype == eager.value.dtype and value.device == eager.value.device
    assert_within_roundoff(torch_cpu.host(value), eager_value, dtype)

    differentiable = tuple(x.requires_grad_() for x in inputs)
    result = plan(request(*differentiable))
    weight = torch_cpu.array(weight, dtype)
    loss = torch.vdot(weight, result).real
    bars = torch.autograd.grad(loss, differentiable)
    for actual, exact in zip(bars, expected_bars, strict=True):
        assert_within_roundoff(torch_cpu.host(actual), exact, dtype)


@pytest.mark.torch
@pytest.mark.parametrize("transform", ["vmap", "double_backward"])
def test_torch_whole_plan_transforms(torch_cpu, transform):
    torch = torch_cpu.torch
    request, plan, inputs, _, _ = _transform_problem(torch_cpu, "float64", "dense_lu")

    def value(a, b):
        return plan(request(a, b))

    if transform == "vmap":
        batched = tuple(torch.stack((x, 2 * x)) for x in inputs)
        actual = torch.func.vmap(value)(*batched)
        torch.testing.assert_close(
            actual, torch.stack([value(*row) for row in zip(*batched, strict=True)])
        )
    else:
        differentiable = tuple(x.requires_grad_() for x in inputs)
        bars = torch.autograd.grad(value(*differentiable).sum(), differentiable, create_graph=True)
        with pytest.raises(stx.Unsupported, match="second derivatives of a Structax plan"):
            torch.autograd.grad(sum(bar.sum() for bar in bars), differentiable)


def test_pickle_and_plan_reuse(cpu_backend, dtype):
    d, lower, upper = _band_data(dtype)
    matrix = _band_matrix(d, lower, upper)
    rhs = _rhs(dtype, len(d))

    def query(a, b):
        return stx.solve(stx.dense(cpu_backend.array(a, dtype)), cpu_backend.array(b, dtype))

    first = query(matrix, rhs)
    second = query(2 * matrix, -rhs)
    singular = query(np.zeros_like(matrix), rhs)
    limits = stx.Limits(max_dense_entries=0)
    assert pickle.loads(pickle.dumps(limits)) == limits
    for status in stx.Status:
        assert pickle.loads(pickle.dumps(status)) is status
    plan = stx.plan(first, limits=limits)
    assert stx.plan(second, limits=limits) is stx.plan(singular, limits=limits) is plan
    assert first.vector is not second.vector
    assert_within_roundoff(
        _value(plan.results(first), cpu_backend, dtype),
        np.linalg.solve(_wide(matrix), _wide(rhs)),
        dtype,
    )
    second_result = plan.results(second)
    solution = _value(second_result, cpu_backend, dtype)
    assert_within_roundoff(solution, np.linalg.solve(2 * _wide(matrix), -_wide(rhs)), dtype)
    failure = plan.results(singular)
    assert failure.status == stx.Status.UNRESOLVED
    assert np.isnan(cpu_backend.host(failure.value)).all()

    for result in (second_result, failure):
        restored = pickle.loads(pickle.dumps(result))
        assert isinstance(restored, stx.Result)
        for original, copy in (
            (result.value, restored.value),
            (result.status, restored.status),
            (result.diagnostics.backward_error, restored.diagnostics.backward_error),
        ):
            assert copy.device == cpu_backend.device
            assert copy.dtype == original.dtype
            np.testing.assert_array_equal(cpu_backend.host(copy), cpu_backend.host(original))
    with pytest.raises(pickle.PicklingError):
        pickle.dumps(plan)


def test_jax_export_in_process(jax_cpu, dtype):
    export, inputs, run, _ = _exported_solve(dtype)
    compiled = export.export(jax.jit(run))(*inputs)
    changed = inputs[0] * 2, -inputs[1]
    assert_within_roundoff(
        _value(compiled.call(*changed), jax_cpu, dtype), run(*changed).value, dtype
    )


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
    assert status == stx.Status.OK
    assert_within_roundoff(value, inputs[1] / inputs[0], dtype)
    value, status, _ = restored.call(inputs[0].at[0].set(0), inputs[1])
    assert status == stx.Status.UNRESOLVED
    assert np.isnan(value).all()


def test_float16_diagonal_solve(cpu_backend):
    d = cpu_backend.array([3, 5, 7], "float16")
    b = cpu_backend.array([1, -2, 1], "float16")
    result = stx.results(stx.solve(stx.diag(d), b))
    solution = _value(result, cpu_backend, "float16")
    expected = _wide(cpu_backend.host(b)) / _wide(cpu_backend.host(d))
    assert_within_roundoff(solution, expected, "float16", eps_multiple=1)
    assert 0 <= result.diagnostics.backward_error <= np.finfo("float16").eps


@pytest.mark.parametrize("spd", [False, True], ids=["lu", "cholesky"])
def test_float16_dense_factorization_refused(cpu_backend, spd):
    a = cpu_backend.array([[4, 1], [1, 3]], "float16")
    b = cpu_backend.array([1, -2], "float16")
    operator = stx.dense(a, stx.positive_definite) if spd else stx.dense(a)
    query = stx.solve(operator, b)
    if cpu_backend.name == "jax":
        with pytest.raises(
            (TypeError, NotImplementedError), match=r"(does not accept|Unsupported) dtype float16"
        ):
            stx.compute(query)
    else:
        with pytest.raises(stx.PlanningError, match="float32 or higher"):
            stx.plan(query)


def test_bfloat16_arithmetic_refused(cpu_backend):
    d = cpu_backend.array([3, 5], "bfloat16")
    b = cpu_backend.array([1, -2], "float32")
    with pytest.raises(TypeError, match="bfloat16 arithmetic.*Cast to float32"):
        stx.diag(d)
    with pytest.raises(TypeError, match="bfloat16 arithmetic.*Cast to float32"):
        stx.solve(stx.diag(b), d)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "dtype",
            [
                pytest.param(dtype, marks=pytest.mark.slow)
                if dtype in ("float32", "complex64")
                else dtype
                for dtype in DTYPES
            ],
        ),
        ("case", TRANSFORM_CASES),
    )
)
def test_jax_transforms_smoke(jax_cpu, dtype, case):
    test_jax_transforms(jax_cpu, dtype, case)
