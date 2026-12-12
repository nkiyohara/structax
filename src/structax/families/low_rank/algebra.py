"""Low rank identities and query reductions."""

from typing import Any

from ... import kernels
from ...algebra import TensorNetwork
from ...ir import ask
from ...operators import (
    Dense,
    Product,
)
from ...queries import (
    Apply,
    apply,
)
from ...rules.core import reduction

Array = Any


@reduction(
    Apply,
    batchable=True,
    where=lambda a: (
        bool(a._entrywise_operands)
        and (
            _stored_lowrank(a._entrywise_operands[0]) and _stored_lowrank(a._entrywise_operands[1])
        )
    ),
    proof="Structax.Closure.hadamard_lowrank",
)
def hadamard_lowrank(a: TensorNetwork, vector: Array) -> Array:
    """Row-wise tensor products of the two bases give rank r times s generators."""

    def factors(part):
        left, right = part.factors
        return left.in_orientation(left.matrix), right.T.in_orientation(right.matrix)

    u, v = factors(a._entrywise_operands[0])
    p, q = factors(a._entrywise_operands[1])
    left = kernels.reshape(
        u[:, :, None] * p[:, None, :], shape=(a.shape[0], u.shape[1] * p.shape[1])
    )
    right = kernels.reshape(
        v[:, :, None] * q[:, None, :], shape=(a.shape[1], v.shape[1] * q.shape[1])
    )
    return ask(apply(Dense(left) @ Dense(right).T, vector), per_column=True)


def _stored_lowrank(a):
    return (
        isinstance(a, Product)
        and len(a.factors) == 2
        and all(isinstance(p, Dense) for p in a.factors)
        and int(a.factors[0].shape[1]) < min(map(int, a.shape))
    )


RULES = (hadamard_lowrank,)
