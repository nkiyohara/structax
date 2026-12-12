"""Rank candidate preconditioners and test the exact inverse in the caller's budget."""

from collections.abc import Callable
from dataclasses import dataclass

from ..errors import Unsupported
from ..limits import Limits
from ..operators import (
    Operator,
)
from ..preconditioning.policy import (
    AUTOMATIC,
    inverse_work,
    jacobi,
    leading_terms,
    prefixes,
    price_work,
)
from ..preconditioning.policy import chan as chan
from ..preconditioning.policy import estimated_work as estimated_work
from ..preconditioning.policy import nystrom as nystrom
from ..preconditioning.policy import pivoted_cholesky as pivoted_cholesky
from ..preconditioning.policy import strang as strang
from ..properties import Property

Factory = Callable[[Operator], Operator | None]
"""A function from a coefficient to an approximation of it, or `None` when it does not
apply to that coefficient."""


@dataclass(frozen=True)
class PreconditionerChoice:
    name: str | None
    skipped: tuple[str, ...] = ()
    requires: Property | None = None
    reference: str | None = None

    @property
    def factory(self):
        return f"{self.name}, {self.reference}" if self.reference else self.name


def choose(
    a: Operator,
    accept: Callable[[Factory, Operator], bool],
    *,
    source_properties=frozenset(),
    limits: Limits | None = None,
    iterations: int | None = None,
    providers=(),
) -> tuple[Factory, Operator] | None:
    """The least estimated-work admissible factory, or None.

    The iteration budget prices setup plus at least one solve for each candidate.
    `accept` remains responsible for proving requirements and compiling an
    exact inverse within the limits. Equal structural terms stay together.
    """
    if a.shape[0] != a.shape[1]:
        return None
    n = int(a.shape[0])
    count = 10 * n if iterations is None else iterations
    if isinstance(count, bool) or not isinstance(count, int) or count < 0 or (n and count == 0):
        raise ValueError("iterations must be a positive integer")
    # Empty systems have a zero default budget but still need a setup price.
    count = max(count, 1)
    limits = limits or Limits()
    trials = []
    for rule in providers:
        if not rule.matches(a, budget=limits.search_budget):
            continue
        required = (rule.when,) if isinstance(rule.when, Property) else rule.when
        if not set(required) <= source_properties:
            continue
        try:
            candidate = rule.invoke(a)
        except Unsupported:
            continue
        if candidate is not None:
            price = price_work(inverse_work(candidate), a, count, limits)
            trials.append((price, rule.body, candidate))
    for factory in AUTOMATIC:
        if factory is leading_terms:
            if a.weighted_terms is None:
                continue
            for candidate in prefixes(a):
                estimate = price_work(inverse_work(candidate), a, count, limits)
                trials.append((estimate, factory, candidate))
        else:
            estimate = estimated_work(a, factory, count, limits)[0]
            trials.append((estimate, factory, None))
    # Rank structured preconditioners ahead of scalar diagonal fallback, then by
    # estimated work. Stable ties retain the canonical structural grouping.
    trials.sort(key=lambda trial: (1 if trial[1] is jacobi else 0, trial[0], trial[1].__name__))
    for _, factory, candidate in trials:
        if candidate is None:
            candidate = factory(a, source_properties=source_properties)
        if candidate is not None and accept(factory, candidate):
            return factory, candidate
    return None
