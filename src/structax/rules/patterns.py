"""Static matching on operator structure, ordered factors and symbolic scalar slots."""

from dataclasses import dataclass
from numbers import Number
from types import MappingProxyType

from ..errors import RuleDefinitionError, SearchBudgetExceeded
from ..limits import Limits
from ..operators import Operator, Product, Sum
from ..operators import same as identical
from ..properties import Property, implied


@dataclass(frozen=True)
class Predicate:
    op: str
    args: tuple

    def __post_init__(self):
        if self.op not in ("same", "and", "or", "not", "has", "square"):
            raise RuleDefinitionError("Expected a static predicate")

    def __and__(self, other):
        return Predicate("and", (self, other))

    def __or__(self, other):
        return Predicate("or", (self, other))

    def __invert__(self):
        return Predicate("not", (self,))

    def evaluate(self, env, facts):
        a, *rest = self.args
        if self.op == "not":
            return not a.evaluate(env, facts)
        if self.op == "and":
            return a.evaluate(env, facts) and rest[0].evaluate(env, facts)
        if self.op == "or":
            return a.evaluate(env, facts) or rest[0].evaluate(env, facts)
        value = a.read(env)
        if self.op == "square":
            return value.shape[0] == value.shape[1]
        if self.op == "has":
            return rest[0] in facts(value)
        return identical(value, rest[0].read(env))


def same(a, b):
    return Predicate("same", (a, b))


class Pattern:
    def __matmul__(self, other):
        left = self.items if isinstance(self, Chain) else (self,)
        right = other.items if isinstance(other, Chain) else (other,)
        return Chain(left + right)

    def match(self, subject, *, where=None, facts=None, budget=None):
        """Produce immutable named evidence. Matching never reads array contents."""
        if where is not None and not isinstance(where, Predicate):
            raise RuleDefinitionError("Pattern guards must use static predicates")
        remaining = Limits().search_budget if budget is None else budget
        facts = facts or (lambda a: implied(a.properties))

        def charge():
            nonlocal remaining
            remaining -= 1
            if remaining < 0:
                raise SearchBudgetExceeded(
                    "plan", "structural pattern", ("match budget exhausted",), ()
                )

        for env in _match(self, subject, {}, facts, charge):
            if where is None or where.evaluate(env, facts):
                yield MappingProxyType(env)


@dataclass(frozen=True)
class Binder(Pattern):
    name: str

    def read(self, env):
        return env[self.name]


@dataclass(frozen=True, init=False)
class Var(Binder):
    properties: tuple
    kind: type
    excluding: tuple

    def __init__(self, name, *properties, kind=Operator, excluding=()):
        super().__init__(name)
        object.__setattr__(self, "properties", properties)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(
            self, "excluding", excluding if isinstance(excluding, tuple) else (excluding,)
        )

    @property
    def H(self):
        return Oriented(self, "H")

    @property
    def T(self):
        return Oriented(self, "T")

    def has(self, property):
        return Predicate("has", (self, property))

    @property
    def square(self):
        return Predicate("square", (self,))


@dataclass(frozen=True)
class Oriented(Pattern):
    base: Var
    axis: str

    def read(self, env):
        return getattr(self.base.read(env), self.axis)


class Scalar(Binder):
    """A literal scalar or an uninspected rank-zero array."""


class Param(Binder):
    """A static parameter, never an array."""


class Factors(Binder):
    """A contiguous, possibly empty gap in a product."""


@dataclass(frozen=True)
class Chain(Pattern):
    items: tuple


@dataclass(frozen=True)
class Terms(Binder):
    every: object = None
    some: object = None
    weights: object = None


@dataclass(frozen=True)
class SumOf(Pattern):
    terms: Terms


def sum_of(terms):
    if not isinstance(terms, Terms):
        raise RuleDefinitionError("sum_of requires a Terms binder")
    return SumOf(terms)


@dataclass(frozen=True)
class Choice(Binder):
    relation: object


def _match(p, x, env, facts, charge):
    charge()
    if isinstance(p, Chain):
        if not isinstance(x, Product):
            return

        def visit(parts, values, bindings):
            if not parts:
                if not values:
                    yield bindings
                return
            head, *tail = parts
            lengths = range(len(values) + 1) if isinstance(head, Factors) else (1,)
            for n in lengths:
                if n <= len(values):
                    target = values[:n] if isinstance(head, Factors) else values[0]
                    for result in _match(head, target, bindings, facts, charge):
                        yield from visit(tail, values[n:], result)

        yield from visit(p.items, x.factors, env)
        return
    if isinstance(p, Oriented):
        if isinstance(x, Operator):
            yield from _match(p.base, getattr(x, p.axis), env, facts, charge)
        return
    if isinstance(p, SumOf):
        if not isinstance(x, Sum):
            return
        spec = p.terms

        def accepts(pattern, term):
            if isinstance(pattern, Property):
                charge()
                return pattern in facts(term)
            return next(_match(pattern, term, env, facts, charge), None) is not None

        if spec.every is not None and not all(accepts(spec.every, t) for t in x.terms):
            return
        if spec.some is not None and not any(accepts(spec.some, t) for t in x.terms):
            return
        if spec.weights is not None:
            if not all(accepts(spec.weights, w) for w in x.weights):
                return
            if isinstance(spec.weights, Binder):
                env = {**env, spec.weights.name: x.weights}
        p, x = spec, x.terms
    if isinstance(p, Choice):
        for witness in p.relation(x):
            charge()
            yield {**env, p.name: witness}
        return
    if isinstance(p, Var):
        if (
            not isinstance(x, p.kind)
            or isinstance(x, p.excluding)
            or not set(p.properties) <= facts(x)
        ):
            return
    elif isinstance(p, Scalar):
        if not isinstance(x, Number) and getattr(x, "shape", None) != ():
            return
    elif isinstance(p, Param):
        if not isinstance(x, (str, Number, type(None), type)):
            return
    elif not isinstance(p, Binder):
        raise RuleDefinitionError("Expected a structural binder")
    if p.name in env:
        prior = env[p.name]
        if isinstance(x, Operator):
            if not identical(x, prior):
                return
        elif prior is not x and not (
            isinstance(x, Number) and isinstance(prior, Number) and prior == x
        ):
            return
    yield {**env, p.name: x}
