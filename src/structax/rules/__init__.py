"""Rules: what Structax knows, as data.

    rewrites        equal expressions the planner may choose between
    factorizations  operators rewritten as products of easy parts
    closure         how each query passes through each way of building an operator
    structured      circulant, Toeplitz and banded matrices, transforms, and stacks
    schur           Schur and Hessenberg reductions and Sylvester solves
    kron_block      block diagonalization and one-axis low-rank Kronecker updates
    spectral        least squares, singular values and functions of matrices
    named           iterations, used only when named
    facts           properties that follow from structure
    derivatives     the cotangent of each kind of query
    tangents        the tangent of each kind of query

`default_rules` holds all of them. To add your own, write a rule with the decorators
here and pass `rules=sx.rules.default_rules.extend(my_rule)`. The API assembles this
collection from `core_rules` and the structure modules; the package entry point binds
it and the IR helpers here. A rule body computes with
`structax.kernels` and uses `ask`, `check`, `verify` and `guard` from `structax.ir`.
"""

from . import (
    algebra_extra,
    closure,
    cosine_shifted,
    derivatives,
    factorizations,
    facts,
    kron_block,
    lowrank,
    lsq_sampling,
    named,
    norms,
    polar_wy,
    rewrites,
    schur,
    selection,
    shapes,
    soundness,
    spectral,
    structured,
    tangents,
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
    + algebra_extra.rules
    + polar_wy.rules
    + lsq_sampling.rules
    + cosine_shifted.rules
    + selection.rules
    + lowrank.rules
    + norms.rules
    + soundness.rules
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
