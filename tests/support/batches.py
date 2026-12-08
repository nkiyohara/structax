"""Synthetic independent problems and NumPy references for leading-axis tests."""

import numpy as np

import structax as stx

FAMILIES = ("dense", "diagonal", "banded", "woodbury", "kronecker")


def problem(family, shape=(2, 3), columns=None):
    rng = np.random.default_rng(915)
    n = 6 if family == "woodbury" else 4
    d = rng.uniform(2, 4, (*shape, n))
    if family == "dense":
        raw = rng.normal(size=(*shape, n, n)) / 4
        matrix = raw @ raw.swapaxes(-1, -2) + 2 * np.eye(n)
        parameters = (matrix,)

        def operator(a):
            return stx.dense(a, stx.positive_definite)

    elif family == "diagonal":
        parameters = (d,)
        matrix = d[..., :, None] * np.eye(n)

        def operator(d):
            return stx.diag(d, stx.positive_definite)

    elif family == "banded":
        off = rng.normal(size=(*shape, n - 1)) / 10
        parameters = (d, off)
        matrix = d[..., :, None] * np.eye(n)
        rows = np.arange(n - 1)
        matrix[..., rows + 1, rows] = off
        matrix[..., rows, rows + 1] = off

        def operator(d, off):
            return stx.banded((off, d, off), (-1, 0, 1), stx.positive_definite)

    elif family == "woodbury":
        u = rng.normal(size=(*shape, n, 2)) / 5
        parameters = (d, u)
        matrix = d[..., :, None] * np.eye(n) + u @ u.swapaxes(-1, -2)

        def operator(d, u):
            return stx.diag(d, stx.positive_definite) + stx.low_rank(u)

    else:
        raw = rng.normal(size=(*shape, 2, 2)) / 4
        a = raw @ raw.swapaxes(-1, -2) + 2 * np.eye(2)
        raw = rng.normal(size=(*shape, 2, 2)) / 4
        b = raw @ raw.swapaxes(-1, -2) + 2 * np.eye(2)
        parameters = (a, b)
        matrix = np.einsum("...ij,...kl->...ikjl", a, b).reshape(*shape, 4, 4)

        def operator(a, b):
            return stx.kron(
                stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite)
            )

    rhs = rng.normal(size=(*shape, n, *((columns,) if columns is not None else ())))

    def queries(*args):
        k = operator(*args[:-1])
        return stx.solve(k, args[-1]), stx.logdet(k), stx.diagonal(stx.inv(k))

    return parameters + (rhs,), operator, queries, matrix


def to_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def close(actual, expected, *, rtol=2e-10, atol=2e-11):
    np.testing.assert_allclose(to_numpy(actual), to_numpy(expected), rtol=rtol, atol=atol)
