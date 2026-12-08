from functools import cache
from types import SimpleNamespace

import numpy as np

import structax as sx

rng = np.random.default_rng(0)

m, n = 6, 5


def spd(size):
    x = rng.standard_normal((size, size))
    return x @ x.T + size * np.eye(size)


def general(rows, cols=None):
    return rng.standard_normal((rows, cols or rows))


a, b, c, d, e = spd(m), spd(n), spd(m), spd(n), general(m)

u = general(m * n, 2)


@cache
def operators():
    """The operators of the tests, built on first use. Each case is built only when
    its own test runs, so one kind of operator never blocks the others."""
    A, B = sx.dense(a, sx.positive_definite), sx.dense(b, sx.positive_definite)
    C, D = sx.dense(c, sx.positive_semidefinite), sx.dense(d, sx.positive_semidefinite)
    E = sx.dense(e, sx.invertible)
    cases = {
        "dense": lambda: (A, a),
        "product": lambda: (A @ E, a @ e),
        "inverse": lambda: (sx.inv(A), np.linalg.inv(a)),
        "kron": lambda: (sx.kron(A, B), np.kron(a, b)),
        "two Kronecker terms": lambda: (sx.kron(A, B) + sx.kron(C, D), k),
        "weighted terms": lambda: (
            sx.kron(A, B) + 0.5 * sx.kron(C, D),
            np.kron(a, b) + 0.5 * np.kron(c, d),
        ),
        "three axes": lambda: (
            sx.kron(A, B, A) + sx.kron(C, D, C),
            np.kron(np.kron(a, b), a) + np.kron(np.kron(c, d), c),
        ),
        "common factor": lambda: (
            sx.kron(A, B) + sx.kron(A, D) + sx.kron(C, D),
            np.kron(a, b + d) + np.kron(c, d),
        ),
        "low-rank update": lambda: (kronecker_sum() + sx.low_rank(u), k + u @ u.T),
        "low-rank downdate": lambda: (
            kronecker_sum() - 0.01 * sx.low_rank(u),
            k - 0.01 * u @ u.T,
        ),
        "block elimination": lambda: (sx.block([[A, E], [E.H, A]]), np.block([[a, e], [e.T, a]])),
        "congruence": lambda: (E.H @ A @ E, e.T @ a @ e),
    }
    return SimpleNamespace(A=A, B=B, C=C, D=D, E=E, cases=cases)


k = np.kron(a, b) + np.kron(c, d)


def kronecker_sum():
    """`A ⊗ B + C ⊗ D`, whose dense matrix is `k`."""
    o = operators()
    return sx.kron(o.A, o.B) + sx.kron(o.C, o.D)


CASES = [
    "dense",
    "product",
    "inverse",
    "kron",
    "two Kronecker terms",
    "weighted terms",
    "three axes",
    "common factor",
    "low-rank update",
    "low-rank downdate",
    "block elimination",
    "congruence",
]
