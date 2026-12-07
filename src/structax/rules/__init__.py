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
here and pass `rules=sx.rules.default_rules.extend(my_rule)`. A rule body computes with
`structax.kernels` and uses `ask`, `check`, `verify` and `guard` from `structax.ir`.
"""

from .. import matrix_functions, semiseparable, tiled
from ..block_banded import rules as block_banded_rules
from ..displacement import rules as displacement_rules
from ..hierarchical import rules as hierarchical_rules
from ..ir import ask, check, guard, measure, norm_witness, verify
from ..lti_ssm import rules as lti_ssm_rules
from ..preconditioning import rules as preconditioning_rules
from ..sparse_direct import rules as sparse_direct_rules
from ..spectral_decompositions import rules as spectral_decomposition_rules
from ..tensor_train import rules as tensor_train_rules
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

default_rules = Rules(
    rewrites.rules
    + factorizations.rules
    + semiseparable.rules
    + closure.rules
    + structured.rules
    + block_banded_rules
    + schur.rules
    + tensor_train_rules
    + lti_ssm_rules
    + hierarchical_rules
    + sparse_direct_rules
    + spectral.rules
    + spectral_decomposition_rules
    + named.rules
    + facts.rules
    + derivatives.rules
    + tangents.rules
    + matrix_functions.rules
    + preconditioning_rules
    + tiled.rules
    + displacement_rules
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
