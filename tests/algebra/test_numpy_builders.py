"""Public NumPy builders, including their structured identities and JAX transforms."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.algebra import evaluate_dense
from structax.egraph import EGraph, execute, extract, saturate
from structax.egraph.lower import lower_operator, lower_query
from structax.fields import array_leaves
from structax.operators import Banded
from structax.structures.semiseparable import SemiseparableTriangular


def examples(api, x):
    return (
        api.tensordot(x, x, axes=([0], [0])),
        api.inner(x, x),
        api.outer(x, x[0]),
        api.zeros((2, 3), dtype=np.int32),
        api.zeros_like(x),
        api.ones((3,), dtype=np.float32),
        api.ones_like(x),
        api.broadcast_to(x[:1], (2, 2, 3)),
        api.repeat(x, 2, axis=-1),
        api.repeat(x, 2),
        api.tile(x, (2, 1)),
        api.moveaxis(x, (0, 1), (1, 0)),
        api.swapaxes(x, -1, 0),
        api.squeeze(x[:, None, :], axis=1),
        api.expand_dims(x, (1, -1)),
        api.reshape(x, (6,)),
        api.flip(x, (0, 1)),
        api.roll(x, 2),
        api.roll(x, (1, -1), (0, 1)),
        api.pad(x, ((1, 0), (0, 2))),
        api.concatenate((x, x + 1), axis=1),
        api.stack((x, x + 1), axis=-1),
        api.diff(x, 2, axis=1),
        api.cumsum(x, axis=0),
    )


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_numpy_builders(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    expected = examples(np, x)
    with stx.use_backend(backend):
        if backend == "jax":

            def run(a):
                return tuple(map(evaluate_dense, examples(stx, a)))

            actual = jax.jit(jax.vmap(run))(jnp.stack([x, x + 1]))
            for output, first, second in zip(actual, expected, examples(np, x + 1), strict=True):
                np.testing.assert_allclose(output, np.stack((first, second)), atol=1e-5)
                assert output.dtype == first.dtype
        else:
            native = torch.from_numpy(x) if backend == "torch" else x
            graphs = examples(stx, native)
            for g, reference in zip(graphs, expected, strict=True):
                assert isinstance(g, stx.TensorNetwork)
                actual = np.asarray(stx.compute(g) if backend == "numpy" else evaluate_dense(g))
                np.testing.assert_allclose(actual, reference, atol=1e-5)
                assert actual.dtype == reference.dtype


def test_boundaries_and_uniform_counts():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    with stx.use_backend("numpy"):
        g = stx.as_operator(x, out_axes=(0, 1), in_axes=(2,))
        grouped = g.reshape((6, 4))
        assert grouped.shape == g.shape and grouped.outputs.shape == (6,)
        assert array_leaves(grouped)[0] is x
        np.testing.assert_array_equal(stx.compute(stx.repeat(x, [2, 2, 2], 1)), np.repeat(x, 2, 1))
        assert stx.zeros_like(stx.identity(3, dtype=np.complex64)).dtype == np.complex64
        assert stx.diff(2, order=2, dtype=np.float32).dtype == np.dtype(np.float32)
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
        flip = stx.flip(n)
        eg = EGraph()
        root = lower_operator(eg, flip @ flip)
        saturate(eg, stx.default_rules.network_rewrites)
        assert eg[root].facts.identity
        np.testing.assert_array_equal((flip @ flip).matvec(unit), unit)
        np.testing.assert_array_equal(flip.T.matvec(unit), flip.matvec(unit))
        pad = stx.pad(n, (2, 3))
        picks = stx.select(slice(2, 2 + n), n + 5)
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
        roll = stx.roll(n, -2)
        np.testing.assert_array_equal((roll.H @ roll).matvec(unit), unit)
        fourier = stx.fourier(n)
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
        cumulative = stx.cumsum(len(x), dtype=x.dtype)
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
            plan = extract(eg, (query,), stx.Limits(form=1))
            assert plan.peak_formation <= 1 and plan.total_work.flops < 16 * len(x)
            (result,) = execute(plan, eg.storage)
            np.testing.assert_array_equal(result.value, x)
        limits = stx.Limits(form=1)
        for query, expected in (
            (stx.apply(cumulative, x), np.cumsum(x)),
            (stx.solve(cumulative, x), np.diff(x, prepend=0)),
            (stx.apply(stx.diff(len(x), 3), x), np.diff(x, n=3)),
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
            result = stx.compute(graph, return_result=True)
            assert result.ok and result.value.device == device
            np.testing.assert_allclose(result.value, expected)
    """)
    env = dict(
        os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=2"
    )
    subprocess.run([sys.executable, "-c", script], check=True, env=env)
