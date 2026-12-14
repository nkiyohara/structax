"""Rules: what Structax knows, as data, and the decorators to add your own.

Each rule states one fact of numerical linear algebra and cites a Lean 4 theorem. The
planner combines them; `stx.explain` prints the rules a plan chose, and the rules
catalog lists every built-in one. Each decorator declares one kind of rule:

    rewrite         another expression for the same map
    equivalence     an equality between tensor-network representations
    factorization   an equal operator of a named form, such as A = L Lᴴ
    recognition     existing parts of a named form without numerical work
    preconditioner  a scoped candidate for an iterative method
    variation       one real-linear rule for both differentiation directions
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
from . import forms as forms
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
    variation,
)
from .core import Rules as Rules
from .core import derivative as pullback
from .core import preconditioner as preconditioner
from .core import recognition as recognition
from .forms import FactoredForm as FactoredForm
from .forms import Factorization as Factorization


def __getattr__(name):
    if name == "core_rules":
        from ..generic.catalog import core_rules

        globals()[name] = core_rules
        return core_rules
    raise AttributeError(name)


__all__ = [
    "Rule",
    "Pullback",
    "pullback",
    "recognition",
    "preconditioner",
    "Factorization",
    "FactoredForm",
    "core_rules",
    "fact",
    "factorization",
    "reduction",
    "rewrite",
    "equivalence",
    "fusion",
    "derivative",
    "tangent",
    "variation",
    "infer",
    "properties_of",
    "ask",
    "require",
    "verify_promise",
    "guard",
    "measure",
    "norm_witness",
]
