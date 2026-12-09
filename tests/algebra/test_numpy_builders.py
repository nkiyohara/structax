"""Public NumPy builders, including their structured identities and JAX transforms."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.algebra import evaluate_dense
from structax.egraph import EGraph, execute, extract, saturate
from structax.egraph.lower import operator_node, query_node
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
                assert isinstance(g, stx.OpenHypergraph)
                actual = np.asarray(
                    stx.compute(g).value if backend == "numpy" else evaluate_dense(g)
                )
                np.testing.assert_allclose(actual, reference, atol=1e-5)
                assert actual.dtype == reference.dtype


def test_boundaries_and_uniform_counts():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    with stx.use_backend("numpy"):
        g = stx.as_operator(x, out_axes=(0, 1), in_axes=(2,))
        grouped = g.reshape((6, 4))
        assert grouped.shape == g.shape and grouped.cod.shape == (6,)
        assert array_leaves(grouped)[0] is x
        np.testing.assert_array_equal(
            stx.compute(stx.repeat(x, [2, 2, 2], 1)).value, np.repeat(x, 2, 1)
        )
        assert stx.zeros_like(stx.identity(3, dtype=np.complex64)).dtype == np.complex64
        assert stx.diff(2, order=2, dtype=np.float32).dtype == np.dtype(np.float32)
        data = np.arange(4, dtype=np.int8)
        for dtype in (None, np.float32):
            result = stx.compute(stx.cumsum(data, dtype=dtype)).value
            np.testing.assert_array_equal(result, np.cumsum(data, dtype=dtype), strict=True)
        np.testing.assert_array_equal(stx.compute(grouped.reshape(x.shape)).value, x)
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
        root = operator_node(eg, flip @ flip)
        saturate(eg)
        assert eg[root].facts.identity
        np.testing.assert_array_equal((flip @ flip).matvec(unit), unit)
        np.testing.assert_array_equal(flip.T.matvec(unit), flip.matvec(unit))
        pad = stx.pad(n, (2, 3))
        picks = stx.select(slice(2, 2 + n), n + 5)
        root = operator_node(eg, picks @ pad)
        saturate(eg)
        assert eg[root].facts.identity
        # A reused plan must still check the interval against rebound coordinates.
        invalid = replace(picks, indices=picks.indices + 1)
        query = query_node(eg, stx.apply(invalid @ pad, unit[:, 0]))
        saturate(eg)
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
            root = operator_node(eg, expr)
            saturate(eg)
            assert eg[root].facts.identity
            query = query_node(eg, stx.apply(expr, x))
            saturate(eg)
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
            np.testing.assert_allclose(
                stx.compute(query, limits=limits).value, expected, atol=1e-12
            )


def test_builder_gradient():
    def loss(x):
        return stx.compute(stx.sum(stx.repeat(stx.cumsum(x), 2))).value

    x = jnp.arange(4.0, dtype=jnp.float32)
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(x), [8, 6, 4, 2])
