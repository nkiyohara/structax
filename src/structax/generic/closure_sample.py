"""Sampling through covariance roots, congruences and sums."""

from functools import reduce
from math import sqrt
from operator import add
from typing import Any

from .. import kernels
from ..backends import canonical_dtype
from ..calculus.closure_parts import Array
from ..calculus.factorizations import diagonal_root
from ..calculus.factorizations import diagonal_values as _diagonal_values
from ..calculus.weights import positive_weights
from ..errors import Unsupported
from ..ir import ask
from ..operators import (
    Operator,
    Product,
    Sum,
)
from ..operators.helpers import weight_value
from ..queries import (
    Sample,
    apply,
    sample,
    working_precision,
)
from ..rules import forms as factored_forms
from ..rules.core import reduction
from ..rules.forwarding import as_original


@reduction(
    Sample,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.sqrt_factor),),
    proof="Structax.SamplingLsq.sample_from_root",
)
def sample_from_sqrt_factor(a: Operator, forms: Any, key: Array, num_samples: int | None) -> Array:
    """S z is a draw from N(0, A) when A = S Sᴴ and z is standard normal."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    (root,) = factored_forms.sqrt_factor.parts(forms[0])
    shape = (root.shape[1],) if num_samples is None else (root.shape[1], num_samples)
    dtype = working_precision(a)
    draws = kernels.normal(key, shape=shape, dtype=dtype)
    return as_original(ask(apply(root, draws)), dtype)


@reduction(
    Sample,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.congruence),),
    proof="Structax.Separable.root_congruence",
)
def sample_diagonal_congruence(
    a: Operator, forms: Any, key: Array, num_samples: int | None
) -> Array:
    """X √D z samples X D Xᴴ when D is positive diagonal and z is standard normal."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    basis, middle = factored_forms.congruence.parts(forms[0])
    root = basis @ diagonal_root(_diagonal_values(middle), a)
    shape = (root.shape[1],) if num_samples is None else (root.shape[1], num_samples)
    dtype = working_precision(a)
    draw_dtype = working_precision(a, root)
    draws = kernels.normal(key, shape=shape, dtype=draw_dtype)
    value = ask(apply(root, draws))
    # A circular complex draw has half its covariance in each real component.
    if canonical_dtype(draw_dtype).kind == "c" and canonical_dtype(dtype).kind != "c":
        value = sqrt(2) * kernels.real(value)
    return as_original(value, dtype)


def _subsample(middle, key, count, dtype):
    """A draw from N(0, M) in the working precision of the parent. For a complex parent
    and a real M, it is (y₁ + i y₂)/√2 from two keys split from `key`, so the draw is circular."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    field = getattr(dtype, "kind", dtype)
    child = working_precision(middle)
    if field in ("c", "complex") and getattr(child, "kind", child) in ("f", "real"):
        real_key, imag_key = kernels.split_key(key, count=2)
        real = ask(sample(middle, real_key, num_samples=count))
        imag = ask(sample(middle, imag_key, num_samples=count))
        return as_original(real + 1j * imag, dtype) / sqrt(2)
    return as_original(ask(sample(middle, key, num_samples=count)), dtype)


@reduction(
    Sample,
    where=lambda a: factored_forms.congruent_product(a) is not None,
    proof="Structax.Closure.sample_congruent",
)
def sample_congruent(a: Product, key: Array, num_samples: int | None) -> Array:
    """X y is a draw from N(0, X M Xᴴ) when y is a draw from N(0, M). X may be
    rectangular, as for a low-rank U Uᴴ, so nothing of side n × n is formed."""
    basis, middle = factored_forms.congruent_product(a)
    return ask(apply(basis, _subsample(middle, key, num_samples, working_precision(a))))


@reduction(Sample, where=positive_weights, proof="Structax.Closure.sample_sum")
def sample_sum(a: Sum, key: Array, num_samples: int | None) -> Array:
    """Σᵢ √wᵢ yᵢ is a draw from N(0, Σᵢ wᵢ Aᵢ) when the yᵢ are independent draws from
    N(0, Aᵢ) and the weights are positive. Each term draws from its own key, split from
    `key` in the order of the terms."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    dtype = working_precision(a)
    keys = kernels.split_key(key, count=len(a.terms))
    return reduce(
        add,
        (
            kernels.sqrt(kernels.real(weight_value(weight, dtype)))
            * _subsample(term, subkey, num_samples, dtype)
            for weight, term, subkey in zip(a.weights, a.terms, keys, strict=True)
        ),
    )


rules = (
    sample_from_sqrt_factor,
    sample_diagonal_congruence,
    sample_congruent,
    sample_sum,
)
