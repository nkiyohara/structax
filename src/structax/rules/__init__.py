"""Rules: what Structax knows, as data, and the decorators to add your own.

Each rule states one fact of numerical linear algebra and cites a Lean 4 theorem. The
planner combines them; `stx.explain` prints the rules a plan chose, and the rules
catalog lists every built-in one. Each decorator declares one kind of rule:

    rewrite         another expression for the same map
    equivalence     an equality between tensor-network representations
    factorization   an equal operator of a named form, such as A = L Lᴴ
    reduction       a query answered from smaller queries
    fusion          several queries answered by one computation
    fact            a property that follows from structure
    derivative      the cotangent of a query (reverse mode)
    tangent         the tangent of a query (forward mode)

A rule body computes with `structax.kernels` and reports through `ask`, `require`,
`verify_promise`, `guard`, `measure` and `norm_witness`. Plan with your rule by
passing `rules=stx.default_rules.extend(my_rule)`.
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
"""The rules for dense, diagonal, low-rank, Kronecker, block and other core operators.
`stx.default_rules` extends them with the structured families (tensor networks,
semiseparable, block-banded, hierarchical, sparse, Toeplitz and others) and the
preconditioners. Plan with `core_rules` only to restrict a plan to core algorithms."""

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
