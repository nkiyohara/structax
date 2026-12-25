"""Opt-in examples of query, operator and method extensions.

These narrow contracts are for evaluating the extension API. They do not
expand the default mathematical library.
"""

from dataclasses import dataclass
from math import isfinite

from .. import kernels as k
from ..backends import register_kinds
from ..checks import relation_tolerance
from ..fields import static
from ..ir import ask, guard, require
from ..methods import Lanczos
from ..operators import Operator
from ..properties import hermitian, implied
from ..queries import Query, working_precision
from ..rules.codecs import Codecs
from ..rules.core import reduction
from ..rules.library import Provider
from .matrix_functions import matrix_function
from .matrix_functions.scalar import SCALAR_DESCRIPTOR
from .spectral import krylov_projection


@dataclass(frozen=True)
class IntervalIndicator:
    """Store the endpoints as data, including in plan cache keys."""

    lo: float
    hi: float

    def __call__(self, nodes):
        x = k.real(nodes)
        return k.where((x >= self.lo) & (x < self.hi), k.ones(x.shape, dtype=x.dtype), 0)


def spectral_projector(operator, *, interval):
    """Lazy Hermitian spectral projector for [lo, hi). Include all multiplicities."""
    lo, hi = interval
    if not isfinite(lo) or not isfinite(hi) or lo >= hi:
        raise ValueError("Expected an increasing finite interval")
    if hermitian not in implied(operator.properties):
        raise ValueError("spectral_projector requires a Hermitian promise")

    return matrix_function("interval_indicator", IntervalIndicator(float(lo), float(hi)))(operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class ExpAction(Query):
    """Unweighted exp(t A) b at a single static time."""

    vector: object
    steps: int = static()
    time: float = static()

    def output_spec(self, properties):
        return self.vector.shape, working_precision(self.operator, self.vector)


def exp_action(operator, vector, *, times, steps):
    """One result per time. Compatible queries ask for the same Lanczos projection."""
    krylov_projection(operator, vector, method=Lanczos(num_steps=steps))
    times = tuple(float(t) for t in times)
    if not times or not all(map(isfinite, times)):
        raise ValueError("Expected finite, nonempty times")
    return tuple(
        ExpAction(operator=operator, vector=vector, steps=int(steps), time=t) for t in times
    )


@reduction(ExpAction, when=hermitian, guarantee="numerical")
def projected_exponential(a: Operator, vector, steps, time):
    """Use an invariant Krylov space, refusing an unresolved final residual."""
    dtype = working_precision(a, vector)
    if time == 0:
        return k.astype(vector, dtype=dtype)
    basis, h, tail, _ = ask(krylov_projection(a, vector, method=Lanczos(num_steps=steps)))
    nodes, vectors = k.eigh((h + h.conj().T) * 0.5)
    coords = basis.conj().T @ k.astype(vector, dtype=dtype)
    coeffs = vectors.conj().T @ coords
    scaled = k.exp(nodes * time) * coeffs
    result = basis @ (vectors @ scaled)
    invariant = k.max(k.abs(tail)) <= relation_tolerance(int(a.shape[0]), h.dtype) * k.maximum(
        1, k.max(k.abs(h))
    )
    return guard(result, require(invariant), require(k.all(k.isfinite(result))))


register_kinds(ExpAction)
PROVIDER = Provider(
    "examples.extensions",
    3,
    (projected_exponential,),
    codecs=Codecs(plan_types=(ExpAction, IntervalIndicator, SCALAR_DESCRIPTOR)),
    requires=(("structax.functions", 1),),
)
