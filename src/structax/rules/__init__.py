"""Rules: what Structax knows, as data.

    identities              equal expressions the planner may choose between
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
    shifted_spectral        cosine diagonalization, determinant polynomials and shifted solves
    unitary_algebra         cancellation and algebra in a shared unitary basis
    kronecker_exponential   Kronecker-sum exponentials and their derivatives
    periodic_circulant      periodic restrictions and DFT block decompositions
    lowrank_complement      low-rank inverse complements and their derivatives
    polar_wy                polar factors and compact rank-one update products
    schur_values            scalar Schur-block algebra and spectral ordering
    named                   iterations, used only when named
    facts                   properties that follow from structure
    derivatives             the cotangent of each kind of query
    tangents                the tangent of each kind of query
    banded_spectral         tridiagonal spectra and structured inertia
    factor_updates          Cholesky and QR updates of retained factors
    lowrank                 low-rank reductions and thin-factor identities
    norms                   Frobenius and spectral norm reductions
    selection               selected rows, columns and inverse entries
    soundness               checked propagation of structural promises
    protocols               operator capability reductions
    axis_permutation        axis reorderings
    tensor_network          numerical queries on tensor networks
    tensor_network_rewrites structure exposed by tensor wiring
    tensor_network_ad       derivatives of tensor queries
    tensor_rhs              structured right-hand sides
    _network_facts          properties inferred from tensor wiring
    symplectic              symplectic structure and identities
    differentials           derivatives delegated to child queries

Query records live in `structax.queries`, concrete leaves in `structax.operators`,
and graph probing in `structax.functions.probing`. The core, forms and forwarding
modules supply declaration and matching helpers to the rule collections above.

`default_rules` holds all of them. To add your own, write a rule with the decorators
here and pass `rules=stx.default_rules.extend(my_rule)`. The API assembles this
collection from `core_rules` and the structure modules. This module resolves it lazily
and imports the IR helpers directly. A rule body computes with
`structax.kernels` and uses `ask`, `require`, `verify_promise`, `guard`, `measure` and
`norm_witness` from `structax.ir`.
"""

from ..ir import ask, guard, measure, norm_witness, require, verify_promise
from . import (
    banded_spectral,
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
from . import factor_updates as factor_updates
from . import forms as forms
from . import selection as selection
from . import symplectic as symplectic
from .core import (
    Pullback,
    Rule,
    derivative,
    equivalence,
    fact,
    factorization,
    fusion,
    infer,
    properties_of,
    reduction,
    rewrite,
    tangent,
)
from .core import Rules as Rules

core_rules = Rules(
    identities.rules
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
    + symplectic.rules
    + cancellation.rules
    + condition.rules
    + randnla.rules
    + protocols.rules
    + banded_spectral.rules
    + factor_updates.rules
)

__all__ = [
    "Rule",
    "Pullback",
    "core_rules",
    "fact",
    "factorization",
    "reduction",
    "rewrite",
    "equivalence",
    "fusion",
    "derivative",
    "tangent",
    "infer",
    "properties_of",
    "ask",
    "require",
    "verify_promise",
    "guard",
    "measure",
    "norm_witness",
]
