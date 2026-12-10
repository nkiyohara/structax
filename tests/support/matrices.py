"""Seeded dense reference matrices."""

import numpy as np


def random_spd(n, *, seed, dtype=np.float64):
    rng = np.random.default_rng(seed)
    entries = rng.standard_normal((n, n))
    if np.issubdtype(dtype, np.complexfloating):
        entries = entries + 1j * rng.standard_normal((n, n))
    return (entries @ entries.conj().T + n * np.eye(n)).astype(dtype)
