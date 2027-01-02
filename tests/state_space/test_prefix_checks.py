"""Status, isolation and derivatives of the two streaming Gaussian updates."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.distributions import Gaussian
from structax.state_space import LinearGaussianStateSpace, parallel


def test_message_verdict_has_one_reduction_and_covers_every_field():
    matrix, vector = jnp.ones((7, 2, 2)), jnp.ones((7, 2))
    fields = (matrix, vector, matrix, vector, matrix)
    inputs = tuple(x.at[i, -1].set(jnp.inf) for i, x in enumerate(fields))
    codes = jnp.array([0, 0, 0, 0, 0, 1, 0], dtype=jnp.int32)
    graph = jax.make_jaxpr(parallel._checked_elements)(inputs, codes)
    assert sum(e.primitive.name == "reduce_and" for e in graph.jaxpr.eqns) == 1
    checked = jax.jit(parallel._checked_elements)(inputs, codes)
    *safe, status = parallel._masked(checked)
    np.testing.assert_array_equal(status, [2, 2, 2, 2, 2, 1, 0])
    for x in safe:
        np.testing.assert_array_equal(x[:-1], 0)
        np.testing.assert_array_equal(x[-1], 1)


def test_merge_masks_both_messages_before_the_paired_solve(monkeypatch):
    # The two A fields go straight into the solve, outside the coupling check.
    # A mask applied only on output would hide their poisoned inputs.
    original = parallel.batch
    operands = []

    def record(build, matrix, first, second):
        operands.append((matrix, first, second))
        return original(build, matrix, first, second)

    def message(values, codes):
        a = np.array(values)[:, None, None]
        m = np.ones_like(a)
        return a, m[:, 0], m, m[:, 0], m, np.array(codes, dtype=np.int32)

    monkeypatch.setattr(parallel, "batch", record)
    with stx.use_backend("numpy"):
        merged = parallel._combine(
            message([np.nan, 2.0, 3.0], [2, 0, 0]),
            message([4.0, np.inf, 6.0], [0, 3, 0]),
            limits=stx.Limits(max_dense_entries=0),
            rules=stx.api.default_rules,
            verify_residuals=True,
        )
        *safe, status = parallel._masked(merged)

    ((matrix, first, second),) = operands
    np.testing.assert_array_equal(matrix[:, 0, 0], [1, 1, 2])
    np.testing.assert_array_equal(first[:, 0, 0], [4, 0, 6])
    np.testing.assert_array_equal(second[:, 0, 0], [0, 2, 3])
    np.testing.assert_array_equal(status, [2, 3, 0])
    for field in safe:
        np.testing.assert_array_equal(field[:2], 0)
    np.testing.assert_array_equal(safe[0][:, 0, 0], [0, 0, 9])


@pytest.mark.parametrize("verify", [False, True])
def test_singular_merge_and_failed_message_are_isolated(backend, verify):
    a = backend.array
    matrix = a(np.ones((3, 1, 1)))
    vector = a(np.ones((3, 1)))
    code = a(np.zeros(3, dtype=np.int32))
    # The second incoming covariance is poisoned. Its recorded verdict must
    # reach the output without allowing it into the next transfer solve.
    c = a(np.array([1.0, np.nan, 1.0])[:, None, None])
    j = a(np.array([-1.0, 1.0, 0.0])[:, None, None])
    left = parallel._checked_elements((matrix, vector, c, vector, matrix), code)
    right = matrix, vector, matrix, vector, j, code
    result = parallel._combine(
        left,
        right,
        limits=stx.Limits(max_dense_entries=0),
        rules=stx.api.default_rules,
        verify_residuals=verify,
    )
    *safe, status = parallel._masked(result)
    np.testing.assert_array_equal(to_host_array(status), [2, 2, 0])
    for x, expected in zip(safe, [1, 3, 2, 2, 1], strict=True):
        np.testing.assert_array_equal(to_host_array(x).reshape(-1), [0, 0, expected])


def test_jit_mapped_failed_priors():
    unit = jnp.eye(2)

    def status(p):
        model = LinearGaussianStateSpace(
            unit, unit, unit, unit, initial_covariance=p, verify_residuals=False
        )
        return model.filter.results(jnp.ones((3, 2)), parallel=True).status

    priors = jnp.stack((unit, unit.at[0, 0].set(0), -unit, unit.at[0, 0].set(jnp.nan)))
    np.testing.assert_array_equal(jax.jit(jax.vmap(status))(priors), [0, 3, 3, 2])


def readouts(unit, online, rows):
    if online:
        prior = Gaussian.from_covariance(stx.dense(unit)).online()

        def update(x):
            trial = prior.condition(stx.dense(unit), x, noise=1.0)
            return trial.mean()[0], stx.recover(trial, prior).mean()[0]

        return update
    model = LinearGaussianStateSpace(unit, unit, unit, unit, verify_residuals=False)
    fallback = model.filter.results(rows * 0, parallel=True)

    def run(x):
        trial = model.filter.results(rows * x, parallel=True)
        return trial.value.means[-1, 0], stx.recover(trial, fallback).value.means[-1, 0]

    return run


@pytest.mark.parametrize("online", [True, False])
def test_jit_mapped_readout_derivatives(online):
    read = readouts(jnp.ones((1, 1)), online, jnp.ones((2, 1)))

    def derivatives(x):
        values, jvp = jax.jvp(read, (x,), (jnp.ones_like(x),))
        vjp = jax.jacrev(read)(x)
        return values, jvp, vjp

    slope = 0.5 if online else 0.8
    values, jvp, vjp = jax.jit(jax.vmap(derivatives))(jnp.array([[2.0], [jnp.nan]]))
    for pair, expected in ((values, 2 * slope), (jvp, slope), (vjp, slope)):
        raw, recovered = pair
        np.testing.assert_allclose(raw[0], expected, rtol=1e-13)
        np.testing.assert_allclose(recovered[0], expected, rtol=1e-13)
        assert np.isnan(raw[1]).all()
        np.testing.assert_array_equal(recovered[1], 0)


@pytest.mark.torch
@pytest.mark.parametrize("online", [True, False])
def test_torch_fullgraph_readout_derivatives(online):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        read = readouts(
            torch.ones((1, 1), dtype=torch.float64), online, torch.ones((2, 1), dtype=torch.float64)
        )

        def tangent(x):
            return torch.func.jvp(read, (x,), (torch.ones_like(x),))[1]

        def compile_fn(fn):
            return torch.compile(fn, backend="eager", fullgraph=True, isolate_recompiles=True)

        slope = 0.5 if online else 0.8
        for evaluate, jvp in ((read, tangent), (compile_fn(read), compile_fn(tangent))):
            for good in (True, False):
                x = torch.tensor(
                    [2.0 if good else float("nan")], dtype=torch.float64, requires_grad=True
                )
                values = evaluate(x)
                grads = tuple(torch.autograd.grad(v, x, retain_graph=True)[0] for v in values)
                for pair, expected in (
                    (values, 2 * slope),
                    (jvp(x.detach()), slope),
                    (grads, slope),
                ):
                    raw, recovered = pair
                    if good:
                        assert raw.item() == pytest.approx(expected, rel=1e-13)
                        assert recovered.item() == pytest.approx(expected, rel=1e-13)
                    else:
                        assert torch.isnan(raw).all()
                        assert recovered.item() == 0.0
