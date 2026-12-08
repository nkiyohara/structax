"""Independent high-precision matrix references for derivative checks."""

import numpy as np


def matrix(mp, values):
    return mp.matrix([[mp.mpc(complex(v)) for v in row] for row in np.asarray(values)])


def difference(mp, function):
    """Central differences with rounding far below double precision."""
    step = mp.mpf("1e-25")
    result = (function(step) - function(-step)) / (2 * step)
    return np.array(result.tolist(), dtype=complex)


def matrix_function(mp, name, a):
    if name == "exp":
        return mp.expm(a)
    if name == "log":
        return mp.logm(a)
    if name == "sqrt":
        return mp.sqrtm(a)
    if name == "power":
        return mp.expm(mp.mpf("1.5") * mp.logm(a))
    if name == "scalar":
        return a * a * a + a
    if name in ("sin", "cos"):
        positive, negative = mp.expm(1j * a), mp.expm(-1j * a)
        return (positive - negative) / (2j) if name == "sin" else (positive + negative) / 2
    positive, negative = mp.expm(a), mp.expm(-a)
    if name == "sinh":
        return (positive - negative) / 2
    if name == "cosh":
        return (positive + negative) / 2
    return (positive - negative) * (positive + negative) ** -1
