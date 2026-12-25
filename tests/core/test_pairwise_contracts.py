"""Execution boundaries for composed structured queries, transforms, and saved plans."""

import logging
import os
import subprocess
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from textwrap import dedent

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, assert_ok_value, to_host_array

import structax as stx
from structax.distributions import Gaussian
from structax.interop import lean
from structax.operators import Guarded, guard_operator


@pytest.mark.torch
def test_torch_fullgraph_many_compute_functions_and_bound_methods(caplog):
    torch = pytest.importorskip("torch")
    shapes = (3, 5)

    def build(offset):
        @torch.compile(backend="eager", fullgraph=True, isolate_recompiles=True)
        @stx.compute
        def product(diagonal, rhs):
            return stx.diag(diagonal + offset) @ rhs

        return product

    class Plain:
        def __init__(self, diagonal):
            self.diagonal = diagonal

        @stx.compute
        def apply(self, rhs):
            return stx.diag(self.diagonal) @ rhs

    class Model(torch.nn.Module):
        def __init__(self, diagonal):
            super().__init__()
            self.diagonal = torch.nn.Parameter(diagonal)

        @stx.compute
        def forward(self, rhs):
            return stx.diag(self.diagonal) @ rhs

    with caplog.at_level(logging.WARNING), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        functions = [build(offset) for offset in range(12)]
        diagonal = torch.arange(1.0, shapes[0] + 1)
        rhs = diagonal - 2
        for offset, fn in enumerate(functions):
            torch.testing.assert_close(fn(diagonal, rhs), (diagonal + offset) * rhs)

        diagonal = torch.arange(1.0, shapes[1] + 1)
        rhs = diagonal - 2
        torch.testing.assert_close(functions[0](diagonal, rhs), diagonal * rhs)

        diagonal = torch.ones(shapes[0])
        plain, model = Plain(diagonal), Model(diagonal.clone())
        for owner, fn in ((plain, plain.apply), (model, model)):
            compiled = torch.compile(fn, backend="eager", fullgraph=True, isolate_recompiles=True)
            for step, n in enumerate((*shapes, shapes[0])):
                diagonal = torch.arange(1.0 + step, n + 1 + step)
                if owner is model:
                    diagonal = torch.nn.Parameter(diagonal)
                owner.diagonal = diagonal
                rhs = torch.linspace(-1, 2, n)
                torch.testing.assert_close(compiled(rhs), diagonal * rhs)

    package = Path(stx.__file__).resolve().parent
    assert not [
        str(warning.message)
        for warning in caught
        if Path(warning.filename).resolve().is_relative_to(package)
        or str(package) in str(warning.message)
    ]
    assert not [
        record.getMessage()
        for record in caplog.records
        if record.name.partition(".")[0] == "structax"
        or Path(record.pathname).resolve().is_relative_to(package)
        or str(package) in record.getMessage()
    ]


def test_jax_plan_preserves_device_placement():
    source = dedent("""
        import jax
        import numpy as np
        import structax as stx

        devices = jax.devices("cpu")
        assert len(devices) == 2
        for device in devices:
            d = jax.device_put(np.array([2., 4.], np.float32), device)
            y = jax.device_put(np.array([8., 2.], np.float32), device)
            q = stx.inv(stx.diag(d)) @ y
            result = stx.results(q)
            assert result.value.device == result.status.device == device
            np.testing.assert_array_equal(result.unwrap(), [4., 0.5])
    """)
    env = dict(
        os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=2"
    )
    subprocess.run([sys.executable, "-c", source], check=True, env=env)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_materialized_rule_operand_preserves_status_and_derivatives(backend):
    xp = jnp if backend == "jax" else pytest.importorskip("torch")
    a = xp.asarray([[2.0, 0.0], [0.0, 3.0]])

    def loss(x):
        op = stx.assume(stx.einsum("ij->ij", x), stx.hermitian)
        q = stx.eigenpairs(op)
        return stx.compute(q)[0].sum()

    if backend == "torch":
        a.requires_grad_(True)
        (gradient,) = xp.autograd.grad(loss(a), (a,))
        np.testing.assert_allclose(gradient.detach(), np.eye(2))
    else:
        np.testing.assert_allclose(jax.grad(loss)(a), np.eye(2))
        _, tangent = jax.jvp(loss, (a,), (a,))
        np.testing.assert_allclose(tangent, 5.0)
    assert np.isnan(float(loss(xp.asarray([[float("nan"), 0.0], [0.0, 1.0]]))))


def test_guarded_mixed_query_autodiff_masks_only_its_answer(autodiff_backend):
    backend = autodiff_backend
    d = np.array([2.0, 5.0])
    rhs = np.array([4.0, -3.0])
    direction = np.array([1.0, 2.0])
    point, b, tangent = map(backend.array, (d, rhs, direction))

    def objective(entries, code):
        a = stx.diag(entries, stx.positive_definite)
        checked = guard_operator(a, code)
        x, logdet, eigvals, trace = stx.compute(
            (stx.solve(checked, b), stx.logdet(checked), stx.eigvals(checked), stx.trace(a)),
            limits=stx.Limits(max_dense_entries=0),
        )
        return x.sum() + logdet + eigvals[-1], trace

    if backend.name == "jax":
        jacrev, jvp = jax.jacrev, jax.jvp
    else:
        import torch

        jacrev, jvp = torch.func.jacrev, torch.func.jvp

    def derivatives(entries, status):
        def value(values):
            return objective(values, status)

        return jacrev(value)(entries), jvp(value, (entries,), (tangent,))[1]

    evaluate = jax.jit(derivatives) if backend.name == "jax" else derivatives
    gradient = -rhs / d**2 + 1 / d + np.array([0.0, 1.0])
    for code in (stx.Status.OK, stx.Status.UNRESOLVED, stx.Status.VIOLATED):
        jacobian, directional = evaluate(point, backend.array(np.int32(code)))
        assert_close(jacobian[1], np.ones_like(d), rtol=1e-12, atol=1e-12)
        assert_close(directional[1], direction.sum(), rtol=1e-12, atol=1e-12)
        if code == stx.Status.OK:
            assert_close(jacobian[0], gradient, rtol=1e-12, atol=1e-12)
            assert_close(directional[0], gradient @ direction, rtol=1e-12, atol=1e-12)
        else:
            assert np.isnan(to_host_array(jacobian[0])).all()
            assert np.isnan(to_host_array(directional[0]))


def test_jit_inverse_action_reuses_trace_across_scales():
    @jax.jit
    @stx.compute
    def solve(d, y):
        return stx.inv(stx.diag(d)) @ y

    d = jnp.array([1e-4, 1.0, 1e10], dtype=jnp.float32)
    y = jnp.array([3, -2, 4], dtype=d.dtype)
    with stx.api.record_plans() as first:
        computed = solve(d, y)
    assert len(first.calls) == 1
    with stx.api.record_plans() as warm:
        changed = solve(d[::-1], -y)
    assert not warm.calls
    for diag, rhs, actual in ((d, y, computed), (d[::-1], -y, changed)):
        eager = stx.compute(stx.inv(stx.diag(diag)) @ rhs, errors="raise")
        np.testing.assert_array_equal(actual, eager, strict=True)
        np.testing.assert_allclose(actual, rhs / diag, rtol=2e-7, atol=0)


def test_mixed_plan_linearizes_shared_inputs_analytically(autodiff_backend, monkeypatch):
    a = np.array([[4.0, 1.0], [1.0, 3.0]])
    y = np.array([2.0, -1.0])
    da = np.array([[0.5, 2.0], [2.0, -1.0]])
    dy = np.array([-1.0, 2.0])
    solution = np.linalg.solve(a, y)
    adjoint = np.linalg.solve(a.T, np.ones_like(y))
    expected_tangent = (np.linalg.solve(a, dy - da @ solution), 2 * y @ dy)
    expected_gradient = (-np.outer(adjoint, solution), adjoint + 2 * y)
    point = tuple(map(autodiff_backend.array, (a, y)))
    direction = tuple(map(autodiff_backend.array, (da, dy)))

    def queries(a, y):
        return stx.solve(stx.dense(a, stx.positive_definite), y), stx.einsum("i,i->", y, y)

    if autodiff_backend.name == "torch":
        import torch

        stop_gradient = torch.detach
    else:
        stop_gradient = jax.lax.stop_gradient

    primal = stx.api.Plan._primal

    def fixed_primal(self, *arrays):
        # Differentiating the primal computation alone would yield no gradient for either root.
        return jax.tree.map(stop_gradient, primal(self, *arrays))

    plan = stx.plan(queries(*point), limits=stx.Limits(max_dense_entries=0))
    with monkeypatch.context() as patch:
        patch.setattr(stx.api.Plan, "_primal", fixed_primal)
        plan = replace(plan)  # Bind the detached primal in a fresh execution wrapper.
    assert "cholesky" in {rule.name for rule in plan.rules_used}

    def evaluate(*arrays):
        return plan(queries(*arrays))

    def loss(*arrays):
        x, energy = evaluate(*arrays)
        return x.sum() + energy

    if autodiff_backend.name == "torch":
        value, tangent = torch.func.jvp(evaluate, point, direction)
        active = tuple(array.requires_grad_() for array in point)
        gradient = torch.autograd.grad(loss(*active), active)
    else:
        value, tangent = jax.jvp(jax.jit(evaluate), point, direction)
        gradient = jax.jit(jax.grad(loss, argnums=(0, 1)))(*point)

    assert_close(value, (solution, y @ y), rtol=1e-12, atol=1e-12)
    assert_close(tangent, expected_tangent, rtol=1e-12, atol=1e-12)
    assert_close(gradient, expected_gradient, rtol=1e-12, atol=1e-12)


@pytest.mark.torch
@pytest.mark.parametrize("compiler", ["eager", pytest.param("inductor", marks=pytest.mark.slow)])
@pytest.mark.parametrize("network", [False, True], ids=["rule", "network"])
def test_torch_fullgraph_rebinds_operands(network, compiler):
    torch = pytest.importorskip("torch")

    @torch.compile(fullgraph=True, isolate_recompiles=True, backend=compiler)
    @stx.compute
    def product(a, y):
        y = y + bias
        if network:
            return stx.einsum("i,i->i", a, y)
        return stx.diag(a) @ y

    a = torch.tensor([2.0, -1.0], requires_grad=True)
    y = torch.tensor([3.0, 4.0])
    for step, rhs in enumerate((y, y + 1)):
        bias = torch.tensor([1.0, float(step)], requires_grad=True)
        value = product(a, rhs)
        torch.testing.assert_close(value, a * (rhs + bias))
        da, dbias = torch.autograd.grad(value.sum(), (a, bias))
        torch.testing.assert_close(da, rhs + bias)
        torch.testing.assert_close(dbias, a)


def test_compiled_plan_binds_a_shared_operator_before_jax_tracing():
    def queries(d, y):
        k = stx.diag(d, stx.positive_definite)
        return stx.solve(k, y), stx.logdet(k)

    d, y = jnp.array([2.0, 4.0]), jnp.array([6.0, 8.0])
    compiled = stx.plan(queries(d, y)).compile()
    for q, expected in (
        (queries(d, y), y / d),
        (
            stx.batch(queries, jnp.stack((d, 2 * d)), y, ndims=(1, 0)),
            jnp.stack((y / d, y / (2 * d))),
        ),
    ):
        x, ld = compiled(q, errors="raise")
        np.testing.assert_allclose(x, expected)
        np.testing.assert_allclose(ld, stx.compute(q)[1])


def test_jitted_compiled_shared_solve_rebinds_cg_closure_without_leaks():
    @jax.jit
    def evaluate(d, rhs):
        coefficient = stx.diag(d, stx.positive_definite)
        # One CG step suffices only when the preconditioner tracks the current diagonal.
        method = stx.methods.CG(preconditioner=lambda _: coefficient, max_iterations=1, rtol=1e-12)
        queries = stx.solve(coefficient, rhs, method=method), stx.logdet(coefficient)
        return stx.plan(queries).compile()(queries)

    with jax.checking_leaks():
        for diagonal in ([2.0, 5.0], [7.0, 3.0], [4.0, 3.0, 8.0]):
            d = jnp.asarray(diagonal)
            rhs = jnp.arange(1.0, len(d) + 1)
            solution, logdet = evaluate(d, rhs)
            np.testing.assert_allclose(solution, rhs / d, rtol=1e-12)
            np.testing.assert_allclose(logdet, np.log(diagonal).sum(), rtol=1e-12)


def test_vmap_handoff_preserves_network_axes_and_gradients():
    # A mapped builder returns operators; another map consumes their logical axes.
    def build(u):
        return stx.tensor_ops.rowwise_kron(u, u + 1)

    @stx.compute
    def contract(op, y):
        return stx.apply(op, y)

    u = jnp.arange(12.0).reshape(3, 2, 2)
    y = jnp.arange(4.0)

    def apply(factors):
        return jax.vmap(contract, in_axes=(0, None))(jax.vmap(build)(factors), y)

    def reference(factors):
        return jnp.einsum("bri,brj,ij->br", factors, factors + 1, y.reshape(2, 2))

    np.testing.assert_array_equal(apply(u), reference(u))
    np.testing.assert_array_equal(
        jax.grad(lambda x: apply(x).sum())(u), jax.grad(lambda x: reference(x).sum())(u)
    )


def test_filter_jit_exponential_complex_action():
    eqx = pytest.importorskip("equinox")

    @eqx.filter_jit
    @stx.compute
    def action(d, y):
        return stx.expm(stx.diag(d)) @ y

    d = jnp.array([0.5j, -1 - 1j], dtype=jnp.complex128)
    y = jnp.array([2.0, 1j])
    np.testing.assert_allclose(action(d, y), np.exp(d) * y, rtol=1e-14)


def test_kronecker_determinants_share_saved_checks(tmp_path):
    def terms(d):
        k = stx.kron(stx.diag(d, stx.positive_definite), stx.diag(d, stx.positive_definite))
        return stx.logdet(k), stx.slogdet(k)

    with stx.use_backend("numpy"):
        d = np.array([2, 5], dtype=np.complex64)
        plan = stx.plan(terms(d))
        path = tmp_path / "determinants.json"
        stx.serialization.save_plan(plan, path)
        loaded = stx.serialization.load_plan(path)
        for fmt, prefix in (("mermaid", "flowchart"), ("dot", "digraph")):
            folded = loaded.diagram(format=fmt, show_checks=False).source
            shown = loaded.diagram(format=fmt, show_checks=True).source
            assert prefix in folded and prefix in shown
            assert "! positive_definite" in folded and "verify" in shown
        for values in (d, 2 * d):
            ld, (phase, magnitude) = loaded(terms(values), errors="raise")
            sign, logabs = np.linalg.slogdet(np.kron(np.diag(values), np.diag(values)))
            np.testing.assert_allclose([ld, magnitude], logabs, rtol=2e-7)
            np.testing.assert_equal(phase, sign)


def test_batched_block_inverse_diagonal():
    diagonals = np.array([[3.0, 2.0], [7.0, 4.0]])
    blocks = diagonals[..., None, None]
    lower = np.array([[[0.5j]]])

    def inverse_diagonal(d, off):
        k = stx.structures.block_tridiagonal(d, off, stx.positive_definite, upper=None)
        return stx.diagonal(stx.inv(k))

    with stx.use_backend("numpy"):
        res = stx.results(stx.batch(inverse_diagonal, blocks, lower, ndims=(1, 0)))
    np.testing.assert_array_equal(res.status, np.zeros(2))
    dense = np.stack([np.diag(d) + [[0, -0.5j], [0.5j, 0]] for d in diagonals])
    np.testing.assert_allclose(stx.values(res), np.linalg.inv(dense).diagonal(axis1=1, axis2=2))


def test_toeplitz_spectrum_and_semiseparable_solve():
    # These two storage schemes describe the same Hermitian matrix.
    with stx.use_backend("numpy"):
        c = np.array([3, 0.25, 0.25], np.float64)
        u = np.full((3, 1), 0.5)
        t = stx.toeplitz(c, stx.positive_definite)
        s = stx.structures.semiseparable(
            np.full(3, c[0]), u, u, stx.positive_definite, transitions=None
        )
        rhs = np.array([1.0, -2.0, 4.0])
        spectrum, solution = stx.results(
            (stx.eigvals(t), stx.inv(s) @ rhs), limits=stx.Limits(max_dense_entries=9)
        )
        matrix = np.eye(3) * 2.75 + 0.25
        np.testing.assert_allclose(np.sort(spectrum.unwrap()), np.linalg.eigvalsh(matrix))
        np.testing.assert_allclose(solution.unwrap(), np.linalg.solve(matrix, rhs))


@pytest.mark.parametrize("length", [0, 3])
def test_lti_feedthrough_shape(length):
    with stx.use_backend("numpy"):
        state = np.array([0.5], dtype=np.complex128)
        unit = np.ones_like(state)
        system = stx.structures.lti_state_space(stx.diag(state), unit, unit, length=length, d=2j)
        y = np.arange(length * 2).reshape(length, 2).astype(state.dtype)
        actual = stx.compute(system @ y, errors="raise")
        steps = np.arange(length)
        lag = steps[:, None] - steps
        impulse = np.where(lag >= 0, 0.5**lag, 0) + 2j * np.eye(length)
        np.testing.assert_allclose(actual, impulse @ y, rtol=5e-15, atol=5e-15, strict=True)


@pytest.mark.parametrize("valid", [True, False], ids=["positive", "violated"])
def test_retained_status_survives_query_projection(valid):
    with stx.use_backend("numpy"):
        matrix = np.diag([4.0, 2.0 if valid else -2.0])
        factor = stx.factor(stx.dense(matrix, stx.positive_definite))
        status = stx.Status.OK if valid else stx.Status.VIOLATED
        assert factor.status == status
        rhs = np.array([1.0, -2.0])
        for query, expected in (
            (stx.inv(factor) @ rhs, np.linalg.solve(matrix, rhs)),
            (stx.diagonal(stx.inv(factor)), np.diag(np.linalg.inv(matrix))),
        ):
            res = stx.results(query)
            assert res.status == status
            if valid:
                np.testing.assert_allclose(stx.values(res, errors="raise"), expected)
                np.testing.assert_allclose(stx.compute(query, errors="raise"), expected)
            else:
                assert np.isnan(stx.values(res)).all()
                assert np.isnan(stx.compute(query, errors="nan")).all()
                with pytest.raises(stx.NumericalError, match="VIOLATED"):
                    stx.compute(query, errors="raise")


@pytest.mark.parametrize("padded", [False, True], ids=["rectangular", "square"])
def test_low_rank_gaussian_conditioning(padded):
    with stx.use_backend("numpy"):
        d = np.array([2.0, 3.0, 4.0])
        u = np.array([[1.0], [-0.5], [0.5]])
        prior = stx.distributions.Gaussian.from_covariance(
            stx.diag(d, stx.positive_definite) + stx.low_rank(u)
        )
        h = np.array([[1, 0, 0.5], [0, 1, 0]])
        y = np.array([2.0, -1.0])
        cov = np.diag(d) + u @ u.T
        gain = np.linalg.solve(h @ cov @ h.T + np.eye(2), h @ cov).T
        design = np.pad(h, ((0, 1), (0, 0))) if padded else h
        post = prior.condition(stx.dense(design), np.pad(y, (0, int(padded))), noise=1.0)
        np.testing.assert_allclose(post.mean(), gain @ y)
        np.testing.assert_allclose(post.variance(), np.diag(cov - gain @ h @ cov))


def test_unfoldings_have_the_same_weighted_modes():
    with stx.use_backend("numpy"):
        left = np.array([[1, 2j], [3, -1j]], np.complex64)
        right = np.array([[2, 0], [1j, 3], [4, 2]], np.complex64)
        w = np.array([3, -2j], np.complex64)
        y = np.array([1, 2j, 3], np.complex64)
        cp = stx.tensor_ops.cp_unfold((left, right), w)
        tucker = stx.tensor_ops.tucker_unfold(np.diag(w), (left, right), row_modes=0)
        res = stx.results((stx.apply(cp, y), stx.apply(tucker, y)))
        expected = ((left * w) @ right.T) @ y
        for value in stx.values(res, errors="raise"):
            np.testing.assert_array_equal(value, expected, strict=True)


def test_boolean_network_permutation():
    with stx.use_backend("numpy"):
        a = np.array([[True, False, True], [False, True, True]])
        mask = np.array([True, True, False])
        permuted = stx.einsum("ij->ji", a)
        np.testing.assert_array_equal(stx.compute(permuted), a.T, strict=True)
        numeric = a.astype(np.float64)
        transposed = stx.compute(
            stx.apply(stx.tensor_ops.axis_permutation(a.shape, (1, 0)), numeric)
        )
        actual = stx.compute(
            stx.tensor_ops.multiply(transposed, mask[:, None].astype(numeric.dtype))
        )
        np.testing.assert_array_equal(actual, numeric.T * mask[:, None], strict=True)


def test_mixed_plan_reports_nonfinite_values_per_batch_member(backend):
    def queries(d, weights):
        return stx.trace(stx.diag(d)), stx.einsum("i,i->", d, weights)

    entries = backend.array([[1.0, 2.0], [1.0, np.inf], [1.0, -np.inf], [1.0, np.nan]])
    weights = backend.array([2.0, -3.0])
    results = stx.results(stx.batch(queries, entries, weights, ndims=(1, 0)))
    for result, expected in zip(results, (3.0, -4.0), strict=True):
        np.testing.assert_array_equal(result.status == stx.Status.OK, [True, False, False, False])
        np.testing.assert_equal(np.asarray(result.value), [expected, np.nan, np.nan, np.nan])


@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
def test_batch_broadcasts_a_constant_rule_alongside_a_network(backend):
    xp = {"jax": jnp, "numpy": np}.get(backend) or pytest.importorskip("torch")

    def queries(x):
        return stx.einsum("i->", x), stx.trace(stx.identity(2))

    with stx.use_backend(backend):
        arrays = xp.arange(6.0).reshape(2, 3)
        sums, traces = stx.compute(stx.batch(queries, arrays, ndims=(1,)))
    np.testing.assert_array_equal(sums, [3.0, 12.0])
    np.testing.assert_array_equal(traces, [2.0, 2.0])


def test_public_query_roots_are_validated_before_planning():
    a = np.eye(2)
    op = stx.dense(a)
    for q in (op, [op], (op, stx.einsum("ii->", a))):
        with pytest.raises(TypeError, match="Expected a query"):
            stx.compute(q)
    with pytest.raises(TypeError, match="stx.to_dense"):
        np.asarray(op)
    with pytest.raises(TypeError, match="stx.dense"):
        stx.factor(a)


def test_guarded_query_bundle_rebinds_status_without_refactoring(backend):
    d = np.array([2.0, 5.0, 7.0])
    a = stx.diag(backend.array(d), stx.positive_definite)
    rhs = np.arange(6.0).reshape(3, 2)
    b, key = backend.array(rhs), backend.key(4)
    limits = stx.Limits(max_dense_entries=0)

    def queries(operator):
        return {
            "solve": stx.solve(operator, b),
            "logdet": stx.logdet(operator),
            "eigvals": stx.eigvals(operator),
            "sample": stx.sample(operator, key),
        }

    def guarded(code):
        return guard_operator(a, backend.array(np.int32(code)))

    good = guarded(stx.Status.OK)
    assert isinstance(good, Guarded)
    assert good.operator is a
    plan = stx.plan(queries(good), limits=limits)
    answers = plan.results(queries(good))
    expected = {
        "solve": rhs / d[:, None],
        "logdet": np.log(d).sum(),
        "eigvals": d,
        "sample": stx.compute(stx.sample(a, key), limits=limits),
    }
    for name, value in expected.items():
        assert_ok_value(answers[name], value, rtol=1e-12, atol=1e-12)
    for code in (stx.Status.UNRESOLVED, stx.Status.VIOLATED):
        for answer in plan.results(queries(guarded(code))).values():
            assert np.all(to_host_array(answer.status) == code)
            assert np.isnan(to_host_array(answer.value)).all()


def test_tensor_train_arithmetic_lowers_to_exact_forms(backend):
    left = (np.array([[1.0, 2.0], [0.0, 3.0]]), np.array([[4.0, 0.0], [2.0, 1.0]]))
    right = (np.array([[2.0, 1.0], [1.0, 2.0]]), np.array([[0.0, 3.0], [2.0, 1.0]]))

    def train(matrices):
        return stx.structures.tensor_train(
            tuple(backend.array(m[None, :, :, None]) for m in matrices)
        )

    a, b = train(left), train(right)
    a_dense, b_dense = np.kron(*left), np.kron(*right)
    queries = stx.diagonal(a + b), stx.diagonal(a @ b)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
    assert {"combine_tensor_train_terms", "multiply_tensor_train_terms"} <= {
        rule.name for rule in plan.rules_used
    }
    for answer, expected in zip(
        plan.results(queries), (a_dense + b_dense, a_dense @ b_dense), strict=True
    ):
        assert_ok_value(answer, np.diag(expected), rtol=1e-12, atol=1e-12)


def test_guarded_selected_inverse_uses_sparse_factors(backend):
    matrix = 3 * np.eye(4) - np.eye(4, k=1) - np.eye(4, k=-1)
    i, j = np.nonzero(matrix)
    a = stx.sparsity.static_sparse(
        backend.array(matrix[i, j]), tuple(i), tuple(j), matrix.shape, stx.positive_definite
    )
    rows, cols = (3, 0, 2), (2, 0, 1)

    def query(code):
        checked = guard_operator(a, backend.array(np.int32(code)))
        return stx.linalg.entries(stx.inv(checked), rows, cols)

    good = query(stx.Status.OK)
    plan = stx.plan(good, limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
    assert "read_selected_inverse_entries" in {rule.name for rule in plan.rules_used}
    assert_ok_value(plan.results(good), np.linalg.inv(matrix)[rows, cols], rtol=1e-12, atol=1e-12)
    bad = plan.results(query(stx.Status.VIOLATED))
    assert np.all(to_host_array(bad.status) == stx.Status.VIOLATED)
    assert np.isnan(to_host_array(bad.value)).all()


def test_unified_lean_certificates_distinguish_exact_and_numerical_roots():
    root = Path(__file__).resolve().parents[2] / "lean"
    with stx.use_backend("numpy"):
        matrix = np.array([[2.0, 1.0], [3.0, 4.0]])
        vector = np.array([3.0, 4.0])
        diagonal = stx.diag(np.array([2.0, 5.0]))
        queries = {
            "structured": stx.apply(diagonal, vector),
            "tensor": stx.einsum("ij,j->i", matrix, vector),
        }
        exact = lean.prove(stx.plan(queries), lean_root=root, derivative="forward")
        queries["estimated"] = stx.trace(
            stx.dense(matrix), method=stx.methods.Hutchinson(2), key=np.int64(7)
        )
        mixed = lean.prove(stx.plan(queries), lean_root=root)

    assert exact.full_plan
    assert tuple(c.path for c in exact.certificates) == ("structured", "tensor")
    for certificate in exact.certificates:
        assert f"theorem {certificate.declaration}" in exact.source
        assert certificate.derivative_declaration
        assert f"theorem {certificate.derivative_declaration}" in exact.source
        assert all(step.rule.proof in exact.theorems for step in certificate.steps)
    assert not mixed.full_plan
    assert tuple(c.path for c in mixed.certificates) == ("structured", "tensor")
    (gap,) = mixed.gaps
    (numerical,) = mixed.numerical_specs
    assert gap.path == "estimated"
    assert numerical.methods == (stx.methods.Hutchinson,)
    assert numerical.rule.name in gap.reason
    assert gap.declaration is None
    assert f"value certificate gap: {numerical.rule.name}" in mixed.source
    assert numerical.supporting_theorem == "Structax.Estimators.trace_hutchinson"
    assert f"#check @{numerical.supporting_theorem}" not in mixed.source


@pytest.mark.parametrize("event_axis", [0, -1], ids=["columns", "rows"])
def test_gaussian_square_batches_use_the_configured_event_axis(event_axis):
    covariance = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, -0.5], [0.5, -0.5, 2.0]])
    mean = np.array([0.5, -1.0, 2.0])
    square = np.array([[1.0, np.nan, 4.0], [3.0, 0.0, -1.0], [2.0, 5.0, 0.5]])

    with stx.use_backend("numpy"):
        law = Gaussian.from_covariance(
            stx.dense(covariance, stx.positive_definite), mean=mean, event_axis=event_axis
        )
        result = law.log_prob.results(square)
    columns = square if event_axis == 0 else square.T
    white = np.linalg.solve(np.linalg.cholesky(covariance), columns - mean[:, None])
    density = -0.5 * (
        np.sum(white**2, axis=0) + np.linalg.slogdet(covariance)[1] + len(mean) * np.log(2 * np.pi)
    )
    # The off-diagonal NaN invalidates a different observation for each layout.
    np.testing.assert_array_equal(result.status == stx.Status.OK, np.isfinite(density))
    np.testing.assert_allclose(result.value, density)


def _unified_operator(family, scale):
    a = scale * np.array([[2.0, 0.5], [-1.0, 3.0]])
    b = np.array([[1.0, -2.0], [0.5, 1.5]])
    d = scale * np.array([2.0, 3.0, 4.0, 5.0])
    u = scale * np.array([[1.0], [-0.5], [2.0], [0.25]])
    v = np.array([[-1.0], [2.0], [0.5], [-0.25]])
    if family == "TensorNetwork":
        return stx.einsum("ij,jk->i|k", a, b), a @ b
    if family == "diag":
        return stx.diag(d), np.diag(d)
    if family == "low_rank":
        return stx.low_rank(u, v), u @ v.T
    if family == "kron":
        return stx.kron(stx.dense(a), stx.dense(b)), np.kron(a, b)
    if family == "toeplitz":
        i = np.arange(d.size)
        return stx.toeplitz(d, stx.hermitian), d[np.abs(i[:, None] - i)]
    if family == "block_tridiagonal":
        op = stx.structures.block_tridiagonal(
            np.stack((a + a.T, b + b.T)), b[None], stx.hermitian, upper=None
        )
        return op, np.block([[a + a.T, b.T], [b, b + b.T]])
    if family == "semiseparable":
        lower = np.tril(u @ v.T, -1)
        return stx.structures.semiseparable(d, u, v), np.diag(d) + lower + lower.T
    if family == "lti_state_space":
        state = np.array([0.3 * scale])
        op = stx.structures.lti_state_space(
            stx.diag(state), np.ones(1), np.ones(1), length=4, d=0.5
        )
        i = np.arange(4)
        lag = i[:, None] - i
        return op, np.where(lag >= 0, state[0] ** lag, 0.0) + 0.5 * np.eye(4)
    assert family == "TensorTrain"
    return stx.structures.tensor_train((a[None, :, :, None], b[None, :, :, None])), np.kron(a, b)


@pytest.mark.parametrize(
    "family",
    [
        "TensorNetwork",
        "diag",
        "low_rank",
        "kron",
        "toeplitz",
        "block_tridiagonal",
        "semiseparable",
        "lti_state_space",
        "TensorTrain",
    ],
)
def test_named_operators_use_public_plan_services(family, tmp_path):
    def case(scale):
        operator, matrix = _unified_operator(family, scale)
        x = scale * np.linspace(-1.0, 1.0, matrix.shape[1])
        y = scale * np.linspace(2.0, -1.0, matrix.shape[0])
        queries = {
            "action": operator @ x,
            "adjoint": operator.H @ y,
            "norm2": stx.einsum("i,i->", x, x),
        }
        expected = {"action": matrix @ x, "adjoint": matrix.conj().T @ y, "norm2": x @ x}
        return queries, expected

    with stx.use_backend("numpy"):
        initial, _ = case(1.0)
        rebound, expected = case(-0.75)
        limits = stx.Limits(max_dense_entries=0, max_column_loops=0)
        plan = stx.plan(initial, limits=limits)
        assert type(plan) is stx.api.Plan
        assert plan.exact and plan.methods == () and plan.rules_used
        assert stx.plan(rebound, limits=limits) is plan
        assert tuple(plan.cost().queries) == tuple(initial)

        checkpoint = tmp_path / "plan.json"
        stx.serialization.save_plan(plan, checkpoint)
        restored = stx.serialization.load_plan(checkpoint)
        assert type(restored) is stx.api.Plan
        assert restored.cost() == plan.cost()
        assert restored.explain() == plan.explain()
        for mode in ("forward", "reverse"):
            diagram = plan.diagram(derivative=mode)
            assert restored.diagram(derivative=mode) == diagram
            assert all(label in diagram.source for label in initial)

        together = restored(rebound, errors="raise")
        for label, reference in expected.items():
            standalone = stx.plan(rebound[label], limits=limits)
            assert type(standalone) is type(plan)
            alone = standalone(rebound[label], errors="raise")
            np.testing.assert_allclose(alone, reference, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(together[label], reference, rtol=1e-12, atol=1e-12)


def test_compound_network_solve_requires_opt_in_when_formation_is_refused():
    u = np.array([[1.0, 0.2], [-0.3, 0.5], [0.1, 0.7], [0.0, -0.3]])
    d = np.arange(2.0, 6.0)
    rhs = np.array([1.0, -2.0, 3.0, 0.5])
    factors = np.stack((u, u[::-1]))
    dense = np.diag(d) + u @ u.T + u[::-1] @ u[::-1].T
    expected = np.linalg.solve(dense, rhs)

    with stx.use_backend("numpy"):
        update = stx.einsum("bir,bjr->i|j", factors, factors)
        operator = stx.assume(stx.diag(d, stx.positive_definite) + update, stx.positive_definite)
        limits = stx.Limits(max_dense_entries=0)
        with pytest.raises(stx.PlanningError) as failure:
            stx.plan(stx.solve(operator, rhs), limits=limits)
        assert failure.value.details()["required_limits"]["max_dense_entries"] > 0

        query = stx.solve(operator, rhs, method=stx.methods.Auto())
        auto = stx.plan(query, limits=limits)
        assert not auto.exact and auto.methods == (stx.methods.CG,)
        result = auto.results(query)
        assert result.diagnostics.iterations > 0
        np.testing.assert_allclose(result.unwrap(), expected, rtol=1e-10)
