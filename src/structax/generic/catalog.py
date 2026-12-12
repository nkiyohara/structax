"""Common query rules, in deterministic tie-breaking order."""

from ..algebra import Axis, Signature, TensorNetwork, TensorSpace
from ..algebra.network import TensorSlice
from ..algebra.nodes import CHECKPOINT_RECORDS
from ..operators import (
    AppliedFunction,
    Dense,
    Factored,
    FixedExpression,
    FunctionVariation,
    Guarded,
    Identity,
    ImagPart,
    Inverse,
    MatrixFunction,
    NullSpace,
    Product,
    Pseudoinverse,
    RealPart,
    SingularValueFunction,
    Sum,
    Zero,
)
from ..operators.base import Oriented
from ..operators.expressions import ActionVariation
from ..properties import Property
from ..rules.codecs import Codecs
from ..rules.core import Rules
from . import (
    cancellation,
    closure,
    condition,
    derivatives,
    factorizations,
    facts,
    identities,
    kron_block,
    kronecker_exponential,
    least_squares,
    lowrank,
    lowrank_complement,
    named,
    norms,
    periodic_circulant,
    polar_wy,
    protocols,
    randnla,
    sampling,
    schur,
    shifted_spectral,
    soundness,
    spectral,
    structured,
    tangents,
    unitary_algebra,
)

RULES = (
    identities.rules
    + factorizations.roots
    + factorizations.materializations
    + factorizations.joint
    + closure.rules
    + structured.rules
    + schur.rules
    + spectral.rules
    + named.rules
    + facts.rules
    + derivatives.rules
    + tangents.rules
    + unitary_algebra.rules
    + polar_wy.rules
    + sampling.rules
    + least_squares.rules
    + shifted_spectral.rules
    + norms.rules
    + soundness.rules
    + cancellation.rules
    + condition.rules
    + randnla.rules
    + protocols.rules
)

core_rules = Rules(
    RULES
    + kron_block.rules
    + kronecker_exponential.rules
    + lowrank.rules
    + lowrank_complement.rules
    + periodic_circulant.rules
)
KERNELS = shifted_spectral.KERNELS


CODECS = Codecs(
    builtin=(
        Property,
        Dense,
        Identity,
        Zero,
        Oriented,
        Guarded,
        MatrixFunction,
        SingularValueFunction,
        ImagPart,
        RealPart,
        Factored,
        NullSpace,
        Pseudoinverse,
        Inverse,
        FunctionVariation,
        ActionVariation,
        FixedExpression,
        AppliedFunction,
        Product,
        Sum,
        Axis,
        Signature,
        TensorSpace,
        TensorNetwork,
        TensorSlice,
        *CHECKPOINT_RECORDS,
    )
)
