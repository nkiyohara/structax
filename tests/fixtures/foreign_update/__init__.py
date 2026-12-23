"""Independent low rank operator used by the installed-package exercise."""

from dataclasses import dataclass

import structax as stx
from structax import kernels as k
from structax.backends import canonical_dtype
from structax.operators import NormBounds, Operator
from structax.rules import equivalence
from structax.serialization import Codecs, codec


@k.composite_kernel(
    kernel_id="foreign_update.image",
    result=lambda u, x: (x.shape, x.dtype),
    flops=lambda u, x: 2 * u.shape[0] * u.shape[1] * (x.shape[1] if len(x.shape) == 2 else 1),
    requires=("matmul", "transpose", "conj"),
    modes=("eager", "compiled", "differentiated"),
)
def gram_action(u, x):
    return u @ (u.conj().T @ x)


@dataclass(frozen=True, eq=False, repr=False)
class Update(Operator):
    basis: object

    @property
    def shape(self):
        return (self.basis.shape[0],) * 2

    @property
    def dtype(self):
        return canonical_dtype(self.basis)

    def oriented(self, by):
        if by in ("plain", "adjoint") or self.dtype.kind != "c":
            return self
        return Update(self.basis.conj())

    def matvec(self, x):
        return gram_action(self.basis, x)

    def norm_bounds(self):
        return NormBounds(upper=k.sum(k.sum_squares(self.basis)))


@equivalence(statement="The update has the stored Gram representation.", proof=None)
def expose_update(a: Update):
    yield stx.low_rank(a.basis)


KERNELS = k.Kernels(gram_action)
CODECS = Codecs(codec(Update, id="foreign_update.Update", version=1))
RULES = (expose_update,)


def registry():
    rules = stx.api.default_rules.extend(*RULES)
    return rules.with_kernels(k.Kernels.compose(rules.kernels, KERNELS))


def library():
    return stx.rules.Library.compose(
        stx.api.default_library, stx.rules.Provider("foreign.update", 1, RULES, KERNELS, CODECS)
    )
