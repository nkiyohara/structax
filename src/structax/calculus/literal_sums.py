"""Exact scalar algebra used for congruence of literal sums."""

from dataclasses import replace

from ..fields import literal_one, literal_zero
from ..operators import Product, Sum, operators_in, same
from ..operators.helpers import exact_weight, literal_weight, multiply_weight
from ..operators.syntax import canonical_sum
from ..properties import assume
from ..rules.core import equivalence


def finite_weights(weights):
    if any(map(literal_zero, weights)):
        return None  # Explicit signed zeros retain their evaluation semantics.
    try:
        return tuple(map(exact_weight, weights))
    except (OverflowError, ValueError):
        return None


def checks_inverse_domain(operator):
    return any(part.requires_domain_check for part in operators_in(operator))


def without_zero_terms(op):
    """Expose the remaining weighted terms without evaluating or combining scalar slots."""
    weights, terms = op.weighted_terms
    if not any(part.zero_map for part in terms):
        return None
    kept = [
        (w, part)
        for w, part in zip(weights, terms, strict=True)
        if not part.zero_map
        or part.properties
        or type(w) not in (int, float, complex)
        or finite_weights((w,)) is None
    ]
    if not kept or len(kept) == len(terms):
        return None
    if len(kept) == 1 and literal_one(kept[0][0]):
        result = kept[0][1]
    else:
        result = Sum(*zip(*kept, strict=True))
    return result if result.dtype == op.dtype else None


def coalesced_sum(op, weights):
    """Construct a simplified sum only if every resulting coefficient is representable."""
    combined = []

    def add(part, kinds, weight):
        if (
            type(part) is Sum
            and not part.properties
            and all(type(w) in (int, float, complex) for w in part.weights)
        ):
            inner = finite_weights(part.weights)
            if inner is not None:
                scaled = tuple(
                    (nested, kinds | {type(literal)}, multiply_weight(weight, exact))
                    for nested, literal, exact in zip(part.terms, part.weights, inner, strict=True)
                )
                if all(
                    literal_weight(w, nested_kinds) is not None for _, nested_kinds, w in scaled
                ):
                    for nested, nested_kinds, inner_weight in scaled:
                        add(nested, nested_kinds, inner_weight)
                    return
                if len(part.terms) == 1 and type(part.terms[0]) is Product:
                    # Retain both literal weights while exposing the product to
                    # thin-update rules. The first factor carries the inner scale.
                    factor = part.terms[0]
                    left, *right = factor.factors
                    scaled_left = Sum(part.weights, (left,))
                    part = replace(factor, factors=(scaled_left, *right))
        real, imag = weight
        for i, (previous, previous_types, (r, j)) in enumerate(combined):
            if same(previous, part):
                combined[i] = previous, previous_types | kinds, (r + real, j + imag)
                break
        else:
            combined.append((part, kinds, weight))

    for part, literal, weight in zip(op.terms, op.weights, weights, strict=True):
        add(part, {type(literal)}, weight)
    if len(combined) == len(op.terms) and all(
        term is group[0] and weight == group[2]
        for term, weight, group in zip(op.terms, weights, combined, strict=True)
    ):
        return op
    parts, coefficients = [], []
    for part, types, weight in combined:
        if not any(weight):
            if checks_inverse_domain(part):
                return op
            continue
        coefficient = literal_weight(weight, types)
        if coefficient is None:
            return op
        parts.append(part)
        coefficients.append(coefficient)
    try:
        return canonical_sum(tuple(coefficients), tuple(parts), shape=op.shape, dtype=op.dtype)
    except OverflowError:
        return op


@equivalence(
    statement="Distribute finite scalar weights and collect like terms in a weighted sum.",
    proof="add_smul",
    where=lambda a: not any(part.stored_statuses for part in operators_in(a)),
)
def collect_literal_sum(a: Sum):
    if all(type(w) in (int, float, complex) for w in a.weights):
        weights = finite_weights(a.weights)
        if weights is not None and (result := coalesced_sum(a, weights)) is not a:
            yield assume(result, *a.properties) if a.properties else result
