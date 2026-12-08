from itertools import product
from math import prod

import numpy as np


def dense_grid(h, grid, periodic):
    r, c = h.shape[-2:]
    out = np.empty((prod(grid) * r, prod(grid) * c), dtype=h.dtype)
    coords = list(product(*(range(n) for n in grid)))
    for i, ci in enumerate(coords):
        for j, cj in enumerate(coords):
            lag = tuple(
                (a - b) % n if periodic else a - b + n - 1
                for a, b, n in zip(ci, cj, grid, strict=True)
            )
            out[i * r : (i + 1) * r, j * c : (j + 1) * c] = h[lag]
    return out


def dense_toeplitz(c, r=None):
    r = c.conj() if r is None else r
    n = len(c)
    return np.array([[c[i - j] if i >= j else r[j - i] for j in range(n)] for i in range(n)])
