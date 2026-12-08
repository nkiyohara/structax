import numpy as np

import structax as sx


def problem(n, k):
    rng = np.random.default_rng(892)
    diagonal = rng.uniform(1, 2, n)
    factors = rng.normal(size=(n, k)) / np.sqrt(n)
    return diagonal, factors, rng.normal(size=n)


def operator(diagonal, factors):
    base = sx.diag(diagonal, sx.positive_definite)
    return sum((sx.low_rank(factors[:, i : i + 1]) for i in range(factors.shape[1])), base)
