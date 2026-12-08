"""Rules: what Structax knows, as data.

    rewrites                equal expressions the planner may choose between
    cancellation            inverse-factor and root-factor cancellations
    factorizations          operators rewritten as products of easy parts
    closure                 how each query passes through each way of building an operator
    condition               matrix-free condition number and reciprocal condition rules
    randnla                 randomized low-rank builders and shared probe/Krylov fusion
    structured              circulant, Toeplitz and banded matrices, transforms, and stacks
    schur                   Schur and Hessenberg reductions and Sylvester solves
    kron_block              block diagonalization and one-axis low-rank Kronecker updates
    spectral                least squares, singular values and functions of matrices
    least_squares           rectangular direct sums and coupled block least squares
    sampling                sampling through a precision solve
    shifted_spectral        cosine bases, determinant polynomials and shifted solves
    unitary_algebra         cancellation and algebra in a shared unitary basis
    kronecker_exponential   Kronecker-sum exponentials and their derivatives
    periodic_circulant      periodic restrictions and Fourier block decompositions
    lowrank_complement      low-rank inverse complements and their derivatives
    polar_wy                polar factors and compact rank-one update products
    schur_values            scalar Schur-block algebra and spectral ordering
    named                   iterations, used only when named
    facts                   properties that follow from structure
    derivatives             the cotangent of each kind of query
    tangents                the tangent of each kind of query

`default_rules` holds all of them. To add your own, write a rule with the decorators
here and pass `rules=sx.rules.default_rules.extend(my_rule)`. The API assembles this
collection from `core_rules` and the structure modules; the package entry point binds
it and the IR helpers here. A rule body computes with
`structax.kernels` and uses `ask`, `check`, `verify` and `guard` from `structax.ir`.
"""

from . import (
    banded_spectral,
    cancellation,
    closure,
    condition,
    derivatives,
    factor_updates,
    factorizations,
    facts,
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
    rewrites,
    sampling,
    schur,
    selection,
    shapes,
    shifted_spectral,
    soundness,
    spectral,
    structured,
    tangents,
    unitary_algebra,
)
from .core import (
    Pullback,
    Rule,
    Rules,
    derivative,
    fact,
    factorization,
    fusion,
    infer,
    properties_of,
    reduction,
    rewrite,
    tangent,
)

core_rules = Rules(
    rewrites.rules
    + factorizations.rules
    + closure.rules
    + structured.rules
    + schur.rules
    + spectral.rules
    + named.rules
    + facts.rules
    + derivatives.rules
    + tangents.rules
    + kron_block.rules
    + unitary_algebra.rules
    + kronecker_exponential.rules
    + periodic_circulant.rules
    + lowrank_complement.rules
    + polar_wy.rules
    + sampling.rules
    + least_squares.rules
    + shifted_spectral.rules
    + selection.rules
    + lowrank.rules
    + norms.rules
    + soundness.rules
    + cancellation.rules
    + condition.rules
    + randnla.rules
    + protocols.rules
    + banded_spectral.rules
    + factor_updates.rules
)

__all__ = [
    "Pullback",
    "Rule",
    "Rules",
    "ask",
    "check",
    "core_rules",
    "default_rules",
    "derivative",
    "fact",
    "factorization",
    "fusion",
    "guard",
    "infer",
    "measure",
    "norm_witness",
    "properties_of",
    "reduction",
    "rewrite",
    "shapes",
    "tangent",
    "verify",
]
