from functools import cache
from types import SimpleNamespace

import numpy as np
from support.matrices import random_spd

import structax as stx

rng = np.random.default_rng(0)

m, n = 6, 5


def general(rows, cols=None):
    return rng.standard_normal((rows, cols or rows))


a, b, c, d, e = (
    random_spd(m, seed=rng),
    random_spd(n, seed=rng),
    random_spd(m, seed=rng),
    random_spd(n, seed=rng),
    general(m),
)

u = general(m * n, 2)


@cache
def operators():
    """The operators of the tests, built on first use. Each case is built only when
    its own test runs, so one kind of operator never blocks the others."""
    A, B = stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite)
    C, D = stx.dense(c, stx.positive_semidefinite), stx.dense(d, stx.positive_semidefinite)
    E = stx.dense(e, stx.invertible)
    cases = {
        "dense": lambda: (A, a),
        "product": lambda: (A @ E, a @ e),
        "inverse": lambda: (stx.inv(A), np.linalg.inv(a)),
        "kron": lambda: (stx.kron(A, B), np.kron(a, b)),
        "two Kronecker terms": lambda: (stx.kron(A, B) + stx.kron(C, D), k),
        "weighted terms": lambda: (
            stx.kron(A, B) + 0.5 * stx.kron(C, D),
            np.kron(a, b) + 0.5 * np.kron(c, d),
        ),
        "three axes": lambda: (
            stx.kron(A, B, A) + stx.kron(C, D, C),
            np.kron(np.kron(a, b), a) + np.kron(np.kron(c, d), c),
        ),
        "common factor": lambda: (
            stx.kron(A, B) + stx.kron(A, D) + stx.kron(C, D),
            np.kron(a, b + d) + np.kron(c, d),
        ),
        "low-rank update": lambda: (kronecker_sum() + stx.low_rank(u), k + u @ u.T),
        "low-rank downdate": lambda: (
            kronecker_sum() - 0.01 * stx.low_rank(u),
            k - 0.01 * u @ u.T,
        ),
        "block elimination": lambda: (stx.block([[A, E], [E.H, A]]), np.block([[a, e], [e.T, a]])),
        "congruence": lambda: (E.H @ A @ E, e.T @ a @ e),
    }
    return SimpleNamespace(A=A, B=B, C=C, D=D, E=E, cases=cases)


k = np.kron(a, b) + np.kron(c, d)


def kronecker_sum():
    """`A ⊗ B + C ⊗ D`, whose dense matrix is `k`."""
    o = operators()
    return stx.kron(o.A, o.B) + stx.kron(o.C, o.D)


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
