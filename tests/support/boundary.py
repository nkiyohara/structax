"""Literal NumPy boundary extension, independent of spectral diagonalization."""

import numpy as np


def convolution_matrix(kernel, shape, boundary):
    matrix = np.zeros((np.prod(shape), np.prod(shape)), dtype=kernel.dtype)
    for row in np.ndindex(shape):
        for tap in np.ndindex(kernel.shape):
            column, sign = [], 1
            for i, j, k, n in zip(row, tap, kernel.shape, shape, strict=True):
                index = i - (j - k // 2)
                if boundary == "reflect":
                    index %= 2 * n
                    index = index if index < n else 2 * n - 1 - index
                else:
                    index = (index + 1) % (2 * (n + 1))
                    if index in (0, n + 1):
                        sign = 0
                        index = 1
                    elif index > n + 1:
                        sign *= -1
                        index = 2 * (n + 1) - index
                    index -= 1
                column.append(index)
            matrix[
                np.ravel_multi_index(row, shape), np.ravel_multi_index(tuple(column), shape)
            ] += sign * kernel[tap]
    return matrix
