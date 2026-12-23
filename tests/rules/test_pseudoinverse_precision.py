"""Rank-preserving finite differences computed independently at 80 digits."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.high_precision import difference, matrix

import structax as stx


@pytest.mark.slow
@pytest.mark.parametrize("deficient", [False, True])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("projector", [False, True])
def test_constant_rank_high_precision_finite_difference(
    deficient, complex_input, projector, record_property
):
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng(31)
    rank = 2 if deficient else 3

    def sample(shape):
        real = rng.normal(size=shape)
        return real + 0.3j * rng.normal(size=shape) if complex_input else real

    left, right = sample((4, rank)), sample((rank, 3))
    dl, dr = sample(left.shape) / 10, sample(right.shape) / 10
    b = np.arange(3 if projector else 4, dtype=float) / 7 + 0.2
    c = np.array([[1.0, 0.2, 0.0], [0.1, 1.2, 0.0], [0.0, 0.3, 0.8]])
    with mp.workdps(80):
        ml, mr, mdl, mdr, mb, mc = (matrix(mp, x) for x in (left, right, dl, dr, b[:, None], c))

        def reference(t):
            lmat, rmat = ml + t * mdl, mr + t * mdr
            inverse = rmat.H * (rmat * rmat.H) ** -1 * (lmat.H * lmat) ** -1 * lmat.H
            value = mp.eye(3) - inverse * lmat * rmat if projector else inverse
            return mc * value * mb

        expected = difference(mp, reference)[:, 0]
    with jax.enable_x64():
        left, right, dl, dr, b, c = map(jnp.asarray, (left, right, dl, dr, b, c))

        def evaluate(x, y):
            constructor = stx.linalg.null_space if projector else stx.pinv
            options = {"rank": rank} if deficient else {}
            operator = stx.dense(c) @ constructor(stx.dense(x @ y), **options)
            return stx.compute(operator @ b)

        actual = np.asarray(
            jax.jit(lambda x, y: jax.jvp(evaluate, (x, y), (dl, dr))[1])(left, right)
        )
    error = np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1.0)
    record_property("scaled_error", float(error))
    np.testing.assert_allclose(actual, expected, rtol=5e-14, atol=8e-15)


def test_constant_rank_high_precision_smoke(record_property):
    test_constant_rank_high_precision_finite_difference(True, True, True, record_property)
