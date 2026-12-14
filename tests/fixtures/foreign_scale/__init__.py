"""A small third-party operator, its costed kernel and two competing identities."""

from dataclasses import dataclass

from structax import Operator, Rules, kernels
from structax.backends import canonical_dtype, register_kinds
from structax.generic import closure
from structax.operators import Array, Diagonal
from structax.queries import Apply
from structax.rules import reduction


@dataclass(frozen=True, repr=False, eq=False)
class Gain(Operator):
    weights: Array

    @property
    def shape(self):
        (n,) = self.weights.shape
        return n, n

    @property
    def dtype(self):
        return canonical_dtype(self.weights)


register_kinds(Gain)


@kernels.composite_kernel(
    kernel_id="foreign_scale.gain",
    requires=("mul",),
    modes=("eager", "compiled", "batched", "differentiated"),
    result=lambda weights, x: (x.shape, x.dtype),
    flops=lambda weights, x: x.shape[0],
)
def foreign_gain(weights, x):
    return weights * x


@reduction(Apply)
def gain_once(a: Gain, vector):
    return foreign_gain(a.weights, vector)


@reduction(Apply)
def gain_twice(a: Gain, vector):
    half = foreign_gain(a.weights * 0.5, vector)
    return half + half


@kernels.composite_kernel(
    kernel_id="foreign_scale.double",
    requires=("mul",),
    result=lambda x: (x.shape, x.dtype),
    flops=lambda x: x.shape[0],
    modes=("eager", "compiled", "batched", "differentiated"),
)
def double(x):
    return x * 2


KERNELS = kernels.Kernels(foreign_gain, double)


@reduction(Apply)
def apply_double(a: Diagonal, vector):
    return double(vector) * (a.values * 0.5)


def registry(*routes):
    rules = Rules((closure.apply_leaf, closure.apply_sum, closure.apply_product, *routes))
    return rules.with_kernels(kernels.Kernels.compose(kernels.CORE, KERNELS))
