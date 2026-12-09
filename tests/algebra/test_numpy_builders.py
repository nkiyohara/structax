"""Public NumPy builders, including their structured identities and JAX transforms."""

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.egraph import EGraph, execute, extract, saturate
from structax.egraph.lower import lower_operator, lower_query
from structax.fields import array_leaves
from structax.operators import Banded
from structax.structures.semiseparable import SemiseparableTriangular


# Each case builds a public query and an independent NumPy reference on a 2-by-3 array.
def numpy_builder_cases():
    common = {
        "tensordot": lambda api, x: api.tensordot(x, x, axes=([0], [0])),
        "inner": lambda api, x: api.inner(x, x),
        "outer": lambda api, x: api.outer(x, x[0]),
        "zeros": lambda api, x: api.zeros((2, 3), dtype=np.int32),
        "zeros_like": lambda api, x: api.zeros_like(x),
        "ones": lambda api, x: api.ones((3,), dtype=np.float32),
        "ones_like": lambda api, x: api.ones_like(x),
        "broadcast_to": lambda api, x: api.broadcast_to(x[:1], (2, 2, 3)),
        "repeat": lambda api, x: api.repeat(x, 2, axis=-1),
        "repeat-flattened": lambda api, x: api.repeat(x, 2),
        "tile": lambda api, x: api.tile(x, (2, 1)),
        "moveaxis": lambda api, x: api.moveaxis(x, (0, 1), (1, 0)),
        "swapaxes": lambda api, x: api.swapaxes(x, -1, 0),
        "squeeze": lambda api, x: api.squeeze(x[:, None, :], axis=1),
        "expand_dims": lambda api, x: api.expand_dims(x, (1, -1)),
        "reshape": lambda api, x: api.reshape(x, (6,)),
        "flip": lambda api, x: api.flip(x, (0, 1)),
        "roll": lambda api, x: api.roll(x, 2),
        "roll-axes": lambda api, x: api.roll(x, (1, -1), (0, 1)),
        "pad": lambda api, x: api.pad(x, ((1, 0), (0, 2))),
        "concatenate": lambda api, x: api.concatenate((x, x + 1), axis=1),
        "stack": lambda api, x: api.stack((x, x + 1), axis=-1),
        "diff": lambda api, x: api.diff(x, 2, axis=1),
        "cumsum": lambda api, x: api.cumsum(x, axis=0),
        "sum": lambda api, x: api.sum(x, axis=1),
        "mean": lambda api, x: api.mean(x, axis=0),
        "multiply": lambda api, x: api.multiply(x, x[0]),
    }
    return {
        **{name: (partial(fn, stx), partial(fn, np)) for name, fn in common.items()},
        "reversal": (
            lambda x: stx.apply(stx.reversal(3), x[0]),
            lambda x: np.flip(x[0]),
        ),
        "cyclic_shift": (
            lambda x: stx.apply(stx.cyclic_shift(3, 1), x[0]),
            lambda x: np.roll(x[0], 1),
        ),
        "zero_padding": (
            lambda x: stx.apply(stx.zero_padding(3, (1, 2)), x[0]),
            lambda x: np.pad(x[0], (1, 2)),
        ),
        "finite_difference": (
            lambda x: stx.apply(stx.finite_difference(3, dtype=x.dtype), x[0]),
            lambda x: np.diff(x[0]),
        ),
        "prefix_sum": (
            lambda x: stx.apply(stx.prefix_sum(3, dtype=x.dtype), x[0]),
            lambda x: np.cumsum(x[0]),
        ),
        "axis_permutation": (
            lambda x: stx.apply(stx.axis_permutation((2, 3), (1, 0)), x),
            lambda x: x.T,
        ),
        "rowwise_kron": (
            lambda x: stx.dense_entries(stx.rowwise_kron(x, x + 1)),
            lambda x: np.stack([np.kron(row, row + 1) for row in x]),
        ),
        "cp_unfold": (
            lambda x: stx.dense_entries(stx.cp_unfold((x, x), x[0])),
            lambda x: np.einsum("ir,jr,r->ij", x, x, x[0]),
        ),
        "tucker_unfold": (
            lambda x: stx.dense_entries(stx.tucker_unfold(x[:, :2], (x.T, x[:, :2]), row_modes=1)),
            lambda x: np.einsum("ab,ia,jb->ji", x[:, :2], x.T, x[:, :2]),
        ),
        "partial_trace": (
            lambda x: stx.dense_entries(
                stx.partial_trace(stx.diag(x.reshape(-1)), 1, shape=(2, 3))
            ),
            lambda x: np.trace(np.diag(x.ravel()).reshape(2, 3, 2, 3), axis1=1, axis2=3),
        ),
    }


BUILDERS = numpy_builder_cases()
CONSTANT_BUILDERS = {"ones", "ones_like", "zeros", "zeros_like"}


@pytest.mark.parametrize("name", BUILDERS, ids=list(BUILDERS))
def test_builder_matches_numpy_coordinates_and_dtype(backend, name):
    build, reference = BUILDERS[name]
    run = stx.compute(build)
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    if backend.name == "jax":
        batch = np.stack((x, x + 1))
        actual = jax.jit(jax.vmap(run))(backend.array(batch))
        expected = np.stack([reference(item) for item in batch])
        assert isinstance(actual, jax.Array)
    else:
        operand = backend.array(x)
        actual = run(operand)
        expected = reference(x)
        assert isinstance(actual, type(operand))
    actual = to_host_array(actual)
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", sorted(BUILDERS.keys() - CONSTANT_BUILDERS), ids=str)
@pytest.mark.parametrize("backend", ["jax", "torch"], indirect=True)
def test_builder_pullback_matches_numpy_finite_differences(backend, name):
    build, reference = BUILDERS[name]
    x = np.linspace(-1.0, 1.0, 6).reshape(2, 3)
    expected = reference(x)
    weights = np.linspace(0.25, 1.25, expected.size).reshape(expected.shape)
    cotangent = backend.array(weights)
    run = stx.compute(build)

    def loss(a):
        return (run(a) * cotangent).sum()

    operand = backend.array(x)
    if backend.name == "jax":
        eqx = pytest.importorskip("equinox")
        derivative = eqx.filter_jit(jax.grad(loss))(operand)
    else:
        import torch

        operand.requires_grad_()
        (derivative,) = torch.autograd.grad(loss(operand), operand)

    step = 1e-4
    directions = np.eye(x.size).reshape(-1, *x.shape)
    gradient = [
        np.sum((reference(x + step * d) - reference(x - step * d)) * weights) / (2 * step)
        for d in directions
    ]
    np.testing.assert_allclose(to_host_array(derivative), np.reshape(gradient, x.shape), atol=1e-7)


@pytest.mark.parametrize("name", ["cumsum", "reversal", "multiply"], ids=str)
def test_compiled_torch_builder_rebinds_inputs(name):
    torch = pytest.importorskip("torch")
    build, reference = BUILDERS[name]
    with stx.use_backend("torch"):
        run = stx.compute(build)
        base = np.arange(6, dtype=np.float32).reshape(2, 3)
        compiled = run.plan(torch.from_numpy(base)).compile(backend="eager", fullgraph=True)
        for x in (base, base + 1):
            operand = torch.from_numpy(x)
            expected = torch.from_numpy(reference(x).copy())
            torch.testing.assert_close(compiled(run.build_queries(operand)), expected)
            torch.testing.assert_close(run(operand), expected)


def test_boundaries_and_uniform_counts():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    with stx.use_backend("numpy"):
        g = stx.as_operator(x, out_axes=(0, 1), in_axes=(2,))
        grouped = g.reshape((6, 4))
        assert grouped.shape == g.shape and grouped.outputs.shape == (6,)
        assert array_leaves(grouped)[0] is x
        np.testing.assert_array_equal(stx.compute(stx.repeat(x, [2, 2, 2], 1)), np.repeat(x, 2, 1))
        assert stx.zeros_like(stx.identity(3, dtype=np.complex64)).dtype == np.complex64
        assert stx.finite_difference(2, order=2, dtype=np.float32).dtype == np.dtype(np.float32)
        data = np.arange(4, dtype=np.int8)
        for dtype in (None, np.float32):
            result = stx.compute(stx.cumsum(data, dtype=dtype))
            np.testing.assert_array_equal(result, np.cumsum(data, dtype=dtype), strict=True)
        np.testing.assert_array_equal(stx.compute(grouped.reshape(x.shape)), x)
        with pytest.raises(ValueError, match="factor boundaries"):
            stx.reshape(x[0].T, (2, 6))
        with pytest.raises((TypeError, ValueError), match="uniform"):
            stx.repeat(x, [1, 3, 2], axis=1)
        with pytest.raises(ValueError, match="matching"):
            stx.tensordot(x, x[:1], axes=((0,), (0,)))
        with pytest.raises(ValueError, match="size-one"):
            stx.squeeze(x, 1)


def test_shift_padding_and_fourier():
    with stx.use_backend("numpy"):
        n = 7
        unit = np.eye(n)
        flip = stx.reversal(n)
        eg = EGraph()
        root = lower_operator(eg, flip @ flip)
        saturate(eg, stx.default_rules.network_rewrites)
        assert eg[root].facts.identity
        np.testing.assert_array_equal((flip @ flip).matvec(unit), unit)
        np.testing.assert_array_equal(flip.T.matvec(unit), flip.matvec(unit))
        pad = stx.zero_padding(n, (2, 3))
        picks = stx.selection(slice(2, 2 + n), n + 5)
        root = lower_operator(eg, picks @ pad)
        saturate(eg, stx.default_rules.network_rewrites)
        assert eg[root].facts.identity
        # A reused plan must still check the interval against rebound coordinates.
        invalid = replace(picks, indices=picks.indices + 1)
        query = lower_query(eg, stx.apply(invalid @ pad, unit[:, 0]))
        saturate(eg, stx.default_rules.network_rewrites)
        plan = extract(eg, (query,))
        (result,) = execute(plan, eg.storage)
        assert not result.ok
        np.testing.assert_array_equal((picks @ pad).matvec(unit), unit)
        roll = stx.cyclic_shift(n, -2)
        np.testing.assert_array_equal((roll.H @ roll).matvec(unit), unit)
        fourier = stx.dft(n)
        spectrum = (fourier @ roll @ fourier.H).matvec(unit)
        np.testing.assert_allclose(
            spectrum, np.diag(np.exp(4j * np.pi * np.arange(n) / n)), atol=1e-13
        )
        circ = stx.circulant(np.arange(n, dtype=float))
        np.testing.assert_allclose(
            (roll @ circ).matvec(unit), (circ @ roll).matvec(unit), atol=1e-12
        )


def test_difference_and_prefix_inverse():
    with stx.use_backend("numpy"):
        x = np.linspace(-1.0, 2.0, 257)
        cumulative = stx.prefix_sum(len(x), dtype=x.dtype)
        assert isinstance(cumulative, SemiseparableTriangular)
        inverse = stx.inv(cumulative)
        assert isinstance(inverse, Banded) and inverse.offsets == (0, -1)
        np.testing.assert_array_equal(inverse.bands[0], 1)
        np.testing.assert_array_equal(inverse.bands[1], -1)
        for expr in (cumulative @ inverse, inverse @ cumulative):
            eg = EGraph()
            root = lower_operator(eg, expr)
            saturate(eg, stx.default_rules.network_rewrites)
            assert eg[root].facts.identity
            query = lower_query(eg, stx.apply(expr, x))
            saturate(eg, stx.default_rules.network_rewrites)
            plan = extract(eg, (query,), stx.Limits(max_dense_entries=1))
            assert plan.peak_formation <= 1 and plan.total_work.flops < 16 * len(x)
            (result,) = execute(plan, eg.storage)
            np.testing.assert_array_equal(result.value, x)
        limits = stx.Limits(max_dense_entries=1)
        for query, expected in (
            (stx.apply(cumulative, x), np.cumsum(x)),
            (stx.solve(cumulative, x), np.diff(x, prepend=0)),
            (stx.apply(stx.finite_difference(len(x), 3), x), np.diff(x, n=3)),
        ):
            np.testing.assert_allclose(stx.compute(query, limits=limits), expected, atol=1e-12)


def test_builder_gradient():
    def loss(x):
        return stx.compute(stx.sum(stx.repeat(stx.cumsum(x), 2)))

    x = jnp.arange(4.0, dtype=jnp.float32)
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(x), [8, 6, 4, 2])


@pytest.mark.parametrize("backend", ("numpy", "torch"))
def test_boolean_identity_constants_and_difference(backend):
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    with stx.use_backend(backend):
        x = xp.asarray([True, True, False, True])
        for query, expected in (
            (stx.einsum("i->i", x), x),
            (stx.zeros_like(x), xp.zeros_like(x)),
            (stx.ones_like(x), xp.ones_like(x)),
            (0 * stx.einsum("i->i", x), xp.zeros_like(x)),
        ):
            value = stx.compute(query)
            assert value.dtype == x.dtype
            np.testing.assert_array_equal(value, expected)
        with pytest.raises(TypeError, match="Boolean"):
            stx.diff(x)


def test_typed_identity_zero_and_isometry_cancellation():
    from structax.algebra import Axis, Signature, TensorNetwork, TensorSpace

    with stx.use_backend("numpy"):
        for dtype in (np.complex64, np.float32, np.int32):
            eye = stx.einsum("ij->ij", stx.identity(2, dtype=dtype))
            np.testing.assert_array_equal(stx.compute(eye), np.eye(2, dtype=dtype), strict=True)
        dtype = np.complex64
        signature = Signature(inputs=TensorSpace((Axis(2),)), outputs=TensorSpace((Axis(3),)))
        q = TensorNetwork.from_array(
            np.eye(3, 2, dtype=dtype), signature, properties=(stx.isometry,)
        )
        cancelled = q.H @ q
        zero = 0 * stx.einsum("i->i", np.empty(0, dtype=np.float32))
        for graphs in ((cancelled, zero), (zero, cancelled)):
            results = stx.compute(graphs)
            assert [v.dtype for v in results] == [g.dtype for g in graphs]
        np.testing.assert_array_equal(stx.compute(cancelled), np.eye(2, dtype=dtype), strict=True)
        np.testing.assert_array_equal(stx.compute(zero), np.empty(0, np.float32), strict=True)


def test_axis_buffers_on_second_jax_cpu_device():
    import os
    import subprocess
    import sys
    from textwrap import dedent

    script = dedent("""
        import jax
        import numpy as np
        import structax as stx
        from structax.fields import array_leaves

        device = jax.devices("cpu")[1]
        x = jax.device_put(np.array([1., 3., 7.], np.float32), device)
        matrix = jax.device_put(np.eye(2, dtype=np.complex64), device)
        q = stx.einsum("ij->ij", stx.orthonormal(matrix))
        for graph, expected in (
            (q.H @ q, np.eye(2)), (stx.flip(x), [7, 3, 1]), (stx.roll(x, 1), [7, 1, 3]),
            (stx.diff(x), [2, 4]), (stx.pad(x, (1, 1)), [0, 1, 3, 7, 0]),
            (stx.cumsum(x), [1, 4, 11]), (0 * stx.einsum("i->i", x), [0, 0, 0]),
        ):
            assert all(a.device == device for a in array_leaves(graph))
            result = stx.results(graph)
            assert result.ok and result.value.device == device
            np.testing.assert_allclose(result.value, expected)
    """)
    env = dict(
        os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=2"
    )
    subprocess.run([sys.executable, "-c", script], check=True, env=env)


@pytest.mark.parametrize("shape", [(2, 0), (0, 3), (2, 0, 3)])
def test_empty_multi_axis_builders_use_default_limits(shape):
    with stx.use_backend("numpy"):
        for name in ("zeros", "ones", "zeros_like", "ones_like"):
            arg = np.empty(shape, dtype=np.float32) if name.endswith("_like") else shape
            q = getattr(stx, name)(arg)
            np.testing.assert_array_equal(stx.compute(q), getattr(np, name)(arg))
        a = np.ones((2, 3), dtype=np.int32)
        np.testing.assert_array_equal(
            stx.compute(stx.tile(a, (0, 2))), np.tile(a, (0, 2)), strict=True
        )


def test_default_prefix_sum_and_boolean_coordinates_match_numpy():
    with stx.use_backend("numpy"):
        x = np.array([[1, 0, 1], [0, 1, 0]])
        np.testing.assert_array_equal(stx.compute(stx.cumsum(x)), np.cumsum(x))
        mask = x.astype(bool)
        for name, args in (("flip", (0,)), ("roll", (2,)), ("pad", (1,))):
            np.testing.assert_array_equal(
                stx.compute(getattr(stx, name)(mask, *args)),
                getattr(np, name)(mask, *args),
                strict=True,
            )
