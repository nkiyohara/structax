"""Range checks at the pivot division of a general band LU."""

from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

from structax.api import batch, compute, factor, results
from structax.backends import use_backend
from structax.families.banded import banded
from structax.limits import Limits
from structax.operators import inv
from structax.queries import diagonal, logabsdet, slogdet, solve
from structax.result import Status, recover

LIMITS = Limits(max_dense_entries=0, max_column_loops=0)


def _matrix(lower, main, upper):
    return banded((lower, main, upper), (-1, 0, 1))


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.float64, np.complex128])
@pytest.mark.parametrize("case", ["direct", "subnormal", "swap", "elimination"])
def test_lost_multiplier_invalidates_the_factor(backend, dtype, case):
    # All inputs and all pivots are normal. In the last case the first update
    # creates -b in column one, even though no input ratio is out of range.
    s = 2.0**40
    b = 2.0 ** (np.finfo(dtype).minexp + (39 if case == "subnormal" else 6))
    if np.issubdtype(dtype, np.complexfloating):
        b *= 1j
    if case == "elimination":
        small = 2.0**-60
        bands = ([small], [s / 2, 0], [s, s, s], [b * s / small, 0])
    elif case == "swap":
        bands = ([s], [b, 0], [s])
    else:
        bands = ([b], [s, s], [0])
    a = banded(
        tuple(backend.array(np.array(x, dtype)) for x in bands), tuple(range(2 - len(bands), 2))
    )
    stored = factor(a, limits=LIMITS)
    assert int(stored.status) == Status.UNRESOLVED
    assert np.isnan(to_host_array(stored.factorization.factors)).all()


def test_every_dependent_query_inherits_the_failure(backend):
    s = 2.0**40
    bands = ([2.0**-120], [s, s], [0])
    a = _matrix(*(backend.array(np.array(x, np.float32)) for x in bands))
    stored = factor(a, limits=LIMITS)
    # The first solution should have a nonzero second entry of -2^-80.
    rhs = backend.array(np.array([[2.0**120, 0], [0, s]], np.float32))
    queries = solve(stored, rhs), diagonal(inv(a)), slogdet(a), logabsdet(a)
    for answer in results(queries, limits=LIMITS):
        assert np.all(to_host_array(answer.status) == Status.UNRESOLVED)
        parts = answer.value if isinstance(answer.value, tuple) else (answer.value,)
        for part in parts:
            assert np.isnan(to_host_array(part)).all()


@pytest.mark.parametrize("read", ["solve", "logabsdet"])
def test_active_derivatives_of_a_rejected_factor(read):
    def loss(lower):
        d = jnp.full(2, 2.0**40, dtype=lower.dtype)
        a = _matrix(lower, d, jnp.zeros_like(lower))
        query = solve(a, d) if read == "solve" else logabsdet(a)
        return compute(query, limits=Limits(max_dense_entries=0), verify_residuals=False).sum()

    b = jnp.array([2.0**-120], dtype=jnp.float32)
    value, tangent = jax.jvp(loss, (b,), (jnp.ones_like(b),))
    assert jnp.isnan(value) and jnp.isnan(tangent) and jnp.isnan(jax.grad(loss)(b)).all()


def _inverse(lower, main, upper):
    return diagonal(inv(_matrix(lower, main, upper)))


def _lanes(xp):
    scales = xp.asarray([2.0**40, 2.0**40, 1, 2.0**20, 2.0**-120, 2], dtype=xp.float32)
    lower = xp.asarray([0, 2.0**-120, 2.0**-120, 2.0**-100, 2.0**-120, 2.0**-125], dtype=xp.float32)
    # The derivative of the first diagonal entry with respect to the upper
    # entry is b/s³. Choose seeds that keep the expected derivatives normal.
    seeds = xp.asarray([1, 2.0**120, 1, 2.0**40, 2.0**-120, 4], dtype=xp.float32)
    return lower[:, None], xp.stack((scales, scales), 1), xp.zeros_like(lower[:, None]), seeds


STATUS = [0, Status.UNRESOLVED, 0, 0, 0, 0]
VALUES = [2.0**-40, np.nan, 1, 2.0**-20, 2.0**120, 0.5]
DERIVATIVES = [0, np.nan, 2.0**-120, 2.0**-120, 2.0**120, 2.0**-126]


@pytest.mark.parametrize("compiled", [False, True])
def test_multiplier_boundary_and_recovery_under_vmap(compiled):
    def lane(b, d, u, seed):
        def result(x):
            return results(_inverse(b, d, x), limits=LIMITS)

        def loss(x):
            return result(x).value[0]

        old = results(_inverse(jnp.zeros_like(b), d, u), limits=LIMITS)

        def saved(x):
            return recover(result(x), old).value[0] * seed

        value, tangent = jax.jvp(loss, (u,), (seed[None],))
        grad = jax.grad(lambda x: loss(x) * seed)(u)
        return result(u).status, value, tangent, grad[0], jax.grad(saved)(u)[0]

    run = jax.vmap(lane)
    status, value, tangent, grad, recovered = (jax.jit(run) if compiled else run)(*_lanes(jnp))
    np.testing.assert_array_equal(status, STATUS)
    np.testing.assert_array_equal(value, VALUES)
    np.testing.assert_array_equal(tangent, DERIVATIVES)
    np.testing.assert_array_equal(grad, DERIVATIVES)
    np.testing.assert_array_equal(recovered, [0, 0, *DERIVATIVES[2:]])


@pytest.mark.torch
def test_torch_batch_recovery_and_active_gradient():
    torch = pytest.importorskip("torch")
    with use_backend("torch"):
        lower, main, upper, seeds = _lanes(torch)
        upper.requires_grad_()
        trial = results(batch(_inverse, lower, main, upper), limits=LIMITS)
        fallback = batch(_inverse, torch.zeros_like(lower), main, upper.detach())
        old = results(fallback, limits=LIMITS)
        saved = recover(trial, old)
        (grad,) = torch.autograd.grad(trial.value[:, 0], upper, seeds, retain_graph=True)
        (recovered,) = torch.autograd.grad(saved.value[:, 0], upper, seeds)
    np.testing.assert_array_equal(trial.status, STATUS)
    np.testing.assert_array_equal(to_host_array(trial.value[:, 0]), VALUES)
    np.testing.assert_array_equal(grad[:, 0], DERIVATIVES)
    np.testing.assert_array_equal(recovered[:, 0], [0, 0, *DERIVATIVES[2:]])


def _small_inverse(main):
    zero = main[:1] * 0
    return compute(_inverse(zero, main, zero), limits=LIMITS)


def test_jax_subnormal_direction_at_the_arithmetic_boundary():
    # Scaling word one by 2^23 gives the smallest normal or zero, depending
    # on the device. Observe that operation separately from the sweep.
    main = jnp.full(2, 2.0**-60, dtype=jnp.float32)
    word = jnp.ones(2, dtype=jnp.int32).view(jnp.float32)
    direction = jax.jit(lambda x: x * (2.0**23))(word)
    bits = np.asarray(direction.view(jnp.int32))
    assert np.all(bits == 0) or np.all(bits == 1 << 23)

    @jax.jit
    def tangent(d):
        return jax.jvp(_small_inverse, (main,), (d,))[1]

    np.testing.assert_array_equal(tangent(direction), np.where(bits == 0, 0, -(2.0**-6)))
    np.testing.assert_array_equal(tangent(jnp.full_like(main, 2.0**-126)), [-(2.0**-6)] * 2)


@pytest.mark.torch
def test_torch_intact_and_flushed_subnormal_directions():
    torch = pytest.importorskip("torch")

    def tangent(flush):
        if not torch.set_flush_denormal(flush):
            pytest.skip("This CPU cannot switch denormal handling")
        with use_backend("torch"):
            main = torch.full((2,), 2.0**-60, dtype=torch.float32)
            word = torch.ones(2, dtype=torch.int32).view(torch.float32)
            # A bitwise view alone does no arithmetic. Pass through one
            # floating-point operation before the sweep can extract an exponent.
            direction = word + torch.zeros_like(word)
            assert (direction.view(torch.int32) == int(not flush)).all()
            return torch.func.jvp(_small_inverse, (main,), (direction,))[1]

    # The mode belongs to the calling thread. Leave the test runner's mode intact.
    with ThreadPoolExecutor(max_workers=1) as worker:
        np.testing.assert_array_equal(worker.submit(tangent, False).result(), [-(2.0**-29)] * 2)
        np.testing.assert_array_equal(worker.submit(tangent, True).result(), [0, 0])
