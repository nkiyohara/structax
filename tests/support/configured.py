"""A kernel-backed rule for testing portable library identity across processes."""

from structax import kernels as k
from structax.api.defaults import providers
from structax.operators import Diagonal
from structax.queries import Apply
from structax.rules import reduction, variation
from structax.rules.library import Library, Provider

COMBINED = ("compiled", "batched", "differentiated")


def configured(scale, *, portable=True, joint=True, dependency_version=1):
    def helper(x):
        return x * scale

    @k.composite_kernel(
        kernel_id="demo.gain",
        version=dependency_version,
        config=(("scale", scale),),
        portable=portable,
        requires=("mul",),
        modes=("eager", *COMBINED),
        combinations=(COMBINED,) if joint else (),
        result=lambda x: (x.shape, x.dtype),
        flops=lambda x: x.shape[0],
    )
    def gain(x):
        return helper(x)

    @k.composite_kernel(
        kernel_id="demo.outer_gain",
        version=1,
        requires=("gain",),
        modes=("eager", *COMBINED),
        combinations=(COMBINED,),
        result=lambda x: (x.shape, x.dtype),
        flops=lambda x: x.shape[0],
    )
    def outer_gain(x):
        return gain(x)

    @reduction(Apply)
    def weighted(a: Diagonal, vector):
        return outer_gain(a.values) * vector

    @variation(Apply, producers=(weighted,))
    def change(query, value, delta):
        return (
            outer_gain(delta.operator.values) * query.vector
            + outer_gain(query.operator.values) * delta.vector
        )

    return Library.compose(
        Provider(
            "demo.configured",
            1,
            (weighted, change),
            k.Kernels(gain, outer_gain),
            providers["diagonal"].codecs,
        )
    )
