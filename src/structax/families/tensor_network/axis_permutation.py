"""Determinants and spectral actions from the cycles of an axis permutation."""

from collections import defaultdict
from fractions import Fraction

import numpy as np

from ... import kernels as k
from ...algebra import TensorNetwork
from ...algebra.topology import permutation_sign
from ...calculus.network_facts import axis_permutation
from ...ir import guard, verify_promise
from ...operators import AppliedFunction, Array
from ...properties import hermitian
from ...queries import (
    Apply,
    Eigenvalues,
    SLogDet,
    action_dtype,
    complex_dtype,
    real_dtype,
    working_precision,
)
from ...rules.core import properties_of, reduction
from ...rules.forwarding import as_original


@reduction(SLogDet, where=axis_permutation, proof="Structax.AxisPerm.determinant")
def slogdet_permutation_wires(a: TensorNetwork) -> tuple[Array, Array]:
    """Count the parity of the flattened coordinate permutation without forming it."""
    sign = permutation_sign(a.inputs.shape, a.as_axis_permutation())
    phase = k.constant(value=sign, dtype=working_precision(a))
    magnitude = k.constant(value=0, dtype=real_dtype(a))
    return guard(phase, *a.stored_statuses), guard(magnitude, *a.stored_statuses)


def _axis_cycles(a):
    """Group the cycles of the flattened permutation by their length."""
    n = int(a.shape[0])
    picks = np.arange(n).reshape(a.inputs.shape).transpose(a.as_axis_permutation()).ravel()
    visited = bytearray(n)
    groups = defaultdict(list)
    for start in range(n):
        if visited[start]:
            continue
        cycle = []
        j = start
        while not visited[j]:
            visited[j] = 1
            cycle.append(j)
            j = int(picks[j])
        groups[len(cycle)].append(tuple(cycle))
    return groups


def _cycle_roots(length):
    roots = np.exp((2j * np.pi / length) * np.arange(length))
    roots[0] = 1
    if length % 2 == 0:
        roots[length // 2] = -1
    if length % 4 == 0:
        roots[length // 4], roots[3 * length // 4] = 1j, -1j
    return roots


@reduction(
    Eigenvalues,
    where=lambda query: (
        isinstance(query.operator, TensorNetwork) and axis_permutation(query.operator)
    ),
    proof="Structax.Spectral.eigvals_from_eigen",
)
def eigvals_permutation_wires(query: Eigenvalues) -> Array:
    """Each permutation cycle contributes the full set of roots of unity of its length."""
    a, count = query.operator, query.k
    groups = _axis_cycles(a)
    if hermitian in properties_of(a):
        negatives = len(groups.get(2, ()))
        values = (-1,) * negatives + (1,) * (int(a.shape[0]) - negatives)
        if count is not None and query.which == "largest":
            values = values[::-1]
        result = k.constant(value=values[:count], dtype=real_dtype(a))
        involution = k.constant(value=all(n <= 2 for n in groups), dtype=np.dtype(bool))
        valid = verify_promise(hermitian, a, involution)
        return guard(result, valid, *a.stored_statuses)
    # All roots have modulus one. Compare their exact fractional angles for the ties.
    roots = [
        (Fraction(min(i, n - i), n), i > n // 2, complex(value), len(cycles))
        for n, cycles in groups.items()
        for i, value in enumerate(_cycle_roots(n))
    ]
    roots.sort(key=lambda root: root[:2])
    values = tuple(value for _, _, value, multiplicity in roots for _ in range(multiplicity))
    result = k.constant(value=values[:count], dtype=complex_dtype(a))
    return guard(result, *a.stored_statuses)


def _permutation_exponential(a):
    return (
        a.function.name == "expm"
        and isinstance(a.operand, TensorNetwork)
        and axis_permutation(a.operand)
    )


@reduction(
    Apply,
    where=_permutation_exponential,
    batchable=True,
    proof="Structax.Functions.of_eigen",
)
def exponential_permutation_wires(a: AppliedFunction, vector: Array) -> Array:
    """Apply the exponential in the Fourier coordinates of each permutation cycle."""
    groups = _axis_cycles(a.operand)
    dtype = action_dtype(a, vector)
    if not groups:
        return guard(as_original(vector, dtype), *a.operand.stored_statuses)
    order = tuple(i for cycles in groups.values() for cycle in cycles for i in cycle)
    indices = k.constant(vector, value=order, dtype="index")
    packed = k.gather(k.astype(vector, dtype=working_precision(a, vector)), indices)
    segments = []
    start = 0
    for length, cycles in groups.items():
        stop = start + length * len(cycles)
        segment = packed[start:stop].reshape((len(cycles), length, *vector.shape[1:]))
        coordinates = k.fft(segment, axis=1)
        roots = tuple(map(complex, _cycle_roots(length)))
        roots = k.constant(coordinates, value=roots, dtype=coordinates.dtype)
        broadcast_shape = (1, length, *(1 for _ in vector.shape[1:]))
        factors = k.exp(roots).reshape(broadcast_shape)
        image = k.fft(coordinates * factors, axis=1, inverse=True)
        segments.append(image.reshape((stop - start, *vector.shape[1:])))
        start = stop
    value = k.gather(k.concatenate(tuple(segments)), k.inverse_permutation(indices))
    return guard(as_original(value, dtype), *a.operand.stored_statuses)


rules = (slogdet_permutation_wires, eigvals_permutation_wires, exponential_permutation_wires)
