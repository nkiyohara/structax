"""Common query rules, in deterministic tie-breaking order."""

from ..algebra import Axis, Signature, TensorNetwork, TensorSpace
from ..algebra.network import TensorSlice
from ..algebra.nodes import CHECKPOINT_RECORDS
from ..calculus import derivatives, facts, soundness, tangents
from ..operators import (
    AppliedFunction,
    CheckedZero,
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
    ProjectorVariation,
    Pseudoinverse,
    RealPart,
    RitzProjector,
    SingularValueFunction,
    SpectralProjector,
    Sum,
    Zero,
)
from ..operators.base import Oriented
from ..operators.expressions import ActionVariation
from ..operators.restricted import RestrictedInverse, RestrictedShift
from ..properties import Property
from ..rules.codecs import Codecs
from ..rules.core import Rules
from . import (
    cancellation,
    closure,
    condition,
    constrained,
    factorizations,
    identities,
    least_squares,
    named,
    norms,
    protocols,
    randnla,
    sampling,
    scalar,
    schur,
    shifted_spectral,
    spectral,
    structured,
    unitary_algebra,
)

RULES = (
    identities.rules
    + factorizations.roots
    + factorizations.materializations
    + factorizations.joint
    + closure.rules
    + scalar.rules
    + structured.rules
    + schur.rules
    + spectral.rules
    + named.rules
    + facts.rules
    + derivatives.rules
    + tangents.rules
    + unitary_algebra.rules
    + sampling.rules
    + least_squares.rules
    + shifted_spectral.rules
    + norms.rules
    + soundness.rules
    + cancellation.rules
    + condition.rules
    + randnla.rules
    + protocols.rules
    + constrained.rules
)

core_rules = Rules(RULES)
KERNELS = shifted_spectral.KERNELS


CODECS = Codecs(
    builtin=(
        Property,
        Dense,
        Identity,
        Zero,
        CheckedZero,
        Oriented,
        Guarded,
        MatrixFunction,
        SingularValueFunction,
        ImagPart,
        RealPart,
        Factored,
        NullSpace,
        Pseudoinverse,
        RestrictedInverse,
        RestrictedShift,
        Inverse,
        FunctionVariation,
        ProjectorVariation,
        RitzProjector,
        SpectralProjector,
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
