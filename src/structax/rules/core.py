"""Rule declarations for the planner.

A rule is a small, general piece of numerical knowledge, written as a function whose
docstring is its statement. The first parameter is the operator the rule is about, and
its annotation says which kinds of operator the rule applies to.

- `equivalence`: a storage-preserving equality between operator representations,
  registered by `equivalence` and shared across goals by the operator e-graph.
- `rewrite`: other expressions for the same map. Applying a
  rewrite is a choice the planner may take, such as pulling out a common factor.
  Simplifications that always apply belong to the normal form.
- `factorization`: an equal operator of a named form, computed from the values.
- `reduction`: the answer to a query, from smaller queries.
- `fact`: a property that follows from the properties of the parts.
- `pullback`: the cotangent of a query, for reverse mode.
- `tangent`: the tangent of a query, for forward mode.

Rules match by looking at the operator: its kind, its parts, its shape. Operators are in
normal form, so there are no wrappers to look through. `when=` lists the properties the
operator must have, and `where=` is a further test on structure.

The bodies of factorizations, reductions, derivatives and tangents are run once, on symbolic
values, to build the program (see `structax.ir`). They compute with kernels, ask for
smaller queries with `ask`, and report conditions with `require` and `verify_promise`.

Nothing here is registered globally. Decorators return `Rule`s, and a `Rules` value
collects them.
"""

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import KW_ONLY, dataclass, field, fields, replace
from functools import cache, cached_property
from graphlib import TopologicalSorter
from inspect import signature
from types import MappingProxyType
from typing import Any, Literal, get_args, get_origin, get_type_hints

from ..errors import Declined, RuleDefinitionError, RuleError, Unsupported
from ..ir.layout import Operand
from ..ir.program import Value
from ..ir.trace import current
from ..kernels import CORE, Kernels
from ..methods import Auto, Method
from ..operators import Guarded, Operator
from ..planner.internal_queries import JointQuery
from ..properties import Property, implied
from ..queries import Query
from .codecs import Codecs
from .library import Provider
from .patterns import Pattern, Predicate

RuleKind = Literal[
    "equivalence",
    "recognition",
    "preconditioner",
    "rewrite",
    "factorization",
    "reduction",
    "fact",
    "pullback",
    "tangent",
    "variation",
]
# What a derivative or tangent rule differentiates, as a plain string so that it
# round-trips unchanged. "exact" is the derivative of the returned map;
# "approximation" the fixed-key derivative of a returned random estimate;
# "target" the derivative of the mathematical quantity it estimates; and
# "surrogate" that target only up to an inner tolerance or a sampled inner term.
DerivativeKind = Literal["exact", "approximation", "target", "surrogate"]
DERIVATIVE_KINDS: tuple[str, ...] = ("exact", "approximation", "target", "surrogate")
DIFFERENTIALS = ("pullback", "tangent", "variation")
Properties = Property | tuple[Property, ...]
QueryTypes = type[Query] | tuple[type[Query], ...]
Choices = Callable[[Operator], Iterable[tuple[tuple[str, Operator], Any]]]


def properties_of(a: Operator) -> frozenset[Property]:
    """The properties of an operator, as the plan's rules infer them. For use in
    `where` tests, in `forms` functions and in rule bodies. Not for use in facts, which
    declare what they need with `when` and `some`."""
    return current().properties(a)


def infer(a: "Operator", rules: "Rules", *, provenance=None, memo=None) -> frozenset[Property]:
    """Every property of `a` that follows from the declared ones by the `fact` rules.

    Closed under `Property.implies`. Reads structure only, never values. With a
    `provenance` dictionary, each property a fact establishes is recorded under
    `(operator, property)` as that fact and the premises it used; where the fact needs
    only some part to hold, the first such part in order is the premise. An optional
    session-owned `memo` shares completed acyclic inferences, including descendants;
    provenance requests always recompute their premises.
    """
    # Memo entries hold actual operators, never recyclable object ids. The token
    # separates distinct rule collections even if a caller reuses its memo mapping.
    saved = (
        memo.setdefault(rules._memo_token, {}) if memo is not None and provenance is None else {}
    )
    known: dict[Operator, frozenset[Property]] = {}
    active: set[Operator] = set()
    cyclic = False

    def visit(operator, parent=None):
        nonlocal cyclic
        if operator in known:
            # A direct self-premise is settled by this operator's fixed point.
            # Recursion through a different operator can expose partial facts.
            cyclic |= operator is not parent and operator in active
            return known[operator]
        if operator in saved:
            return saved[operator]
        active.add(operator)
        result = implied(operator.properties)
        if isinstance(operator, Guarded):
            known[operator] = result
            inherited = visit(operator.operator, operator)
            if provenance is not None:
                for p in inherited - result:
                    if proof := provenance.get((operator.operator, p)):
                        provenance[operator, p] = proof
            result |= inherited
        facts = rules.facts_for(type(operator))
        while True:
            known[operator] = result
            for fact in facts:
                if not fact.matches(operator):
                    continue
                required, some, required_set, some_set, conclusions = fact._fact_properties
                parts = fact.body(operator)
                if fact.preserves:
                    (part,) = parts
                    preserved = visit(part, operator)
                    if provenance is not None:
                        for p in preserved - result:
                            provenance[operator, p] = fact, ((part, p),)
                    result |= preserved
                    continue
                if provenance is not None:
                    parts = tuple(parts)
                children = tuple(visit(part, operator) for part in parts)
                if all(required_set <= child for child in children) and (
                    not children or not some or any(some_set <= child for child in children)
                ):
                    if provenance is not None and not conclusions <= result:
                        premises = [(part, p) for part in parts for p in required]
                        if some and parts:
                            witness = next(
                                part
                                for part, child in zip(parts, children, strict=True)
                                if some_set <= child
                            )
                            premises.extend((witness, p) for p in some)
                        for p in conclusions - result:
                            provenance[operator, p] = fact, tuple(premises)
                    result |= conclusions
            if result == known[operator]:
                active.remove(operator)
                return known[operator]

    result = visit(a)
    # Cyclic premises retain the original root-local fixed point behavior.
    if not cyclic and provenance is None and memo is not None:
        saved.update(known)
    return result


@cache
def _subject(function):
    annotation = get_type_hints(function).get(next(iter(signature(function).parameters)), object)
    return object if annotation is Any else annotation


@dataclass(frozen=True)
class _DomainGuard:
    """Compose a rule's `where` guard with its `Law.domain` predicate."""

    rule: "Rule"
    user_where: Callable[..., bool] | None

    def __call__(self, subject: Any) -> bool:
        if self.user_where is not None and not self.user_where(subject):
            return False
        return self.rule._check_domain(subject) is None


@dataclass(frozen=True)
class Law:
    """A Lean theorem paired with an optional structural domain predicate."""

    theorem: str
    _: KW_ONLY
    domain: Callable[..., bool] | None = None

    def __post_init__(self):
        if type(self.theorem) is not str or not self.theorem:
            raise RuleDefinitionError("Law.theorem must be a non-empty string")
        if self.domain is not None and not callable(self.domain):
            raise RuleDefinitionError("Law.domain must be callable or None")


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class Rule:
    """One piece of knowledge. Two rules are the same only if they are the same object.

    `statement` is the mathematics in one line, taken from the docstring. `proof` names
    the Lean theorem that proves it, `law` holds the optional `Law` pairing that theorem
    with a structural domain predicate enforced across `where`, `matches`,
    `allows_equivalence` and `invoke`, and `reference` cites where a published method
    comes from. `explain` shows `statement`, `proof` and `reference`.
    `guarantee` describes the local contract. Reductions and differentials default
    to numerical for approximate methods. Fusions and differentials inherit their
    producers' numerical or stochastic guarantees unless explicitly specified.
    `when` lists the properties the rule assumes of its operator, or one tuple per
    operator for a joint rule. `differentiates_forms` is true only for a derivative or tangent
    that must differentiate the forms it asks for, as `pullback` explains.
    `fallback_for` names a factorization this one only stands in for: it is not tried
    where that rule, in the same rules and limits, can give its form, unless a flop or
    memory limit is set, when both are tried and the limit decides.
    `squares_condition` marks a route whose forward error grows with κ² of the operand
    it reduces, such as normal equations or a Cholesky factor of AᴴA. The default
    planner still ranks it by cost. `Limits(stability="unsquared")` refuses it.
    `columnwise_diagonal` extracts a diagonal by applying the operator to each
    basis vector. Automatic preconditioner trials avoid this fallback.
    `spectral_inertia` supplies signs through computed eigenvalues, directly
    or via a factorization. Minimum certificates need a resolution check for them.
    `derivative_kind` says what a derivative, tangent or variation computes, as
    `pullback` explains.
    """

    kind: RuleKind
    name: str
    statement: str
    body: Callable[..., Any]
    when: Properties = ()
    some: Properties = ()
    where: Callable[..., bool] | None = None
    query: QueryTypes | None = None
    method: type[Method] | None = None
    gives: Any = None
    fallback_for: "Rule | None" = None
    forms: Callable[..., Any] | None = None
    choices: Choices | None = None
    groups: Callable | None = None
    offer: Callable[[Query], Method | Query | None] | None = None
    specializes: "Rule | None" = None
    producers: tuple["Rule", ...] = ()
    linearize: Callable[[Operator, Operator], Operator] | None = None
    implies: tuple[Property, ...] = ()
    preserves: bool = False
    proof: str | None = None
    law: Law | None = None
    reference: str | None = None
    batchable: bool = False
    structured_rhs: bool = False
    materializes_dense: bool = False
    differentiates_forms: bool = False
    via: Callable[[Query], Query | None] | None = None
    equivalent_when: Callable[..., bool] | None = None

    gauge: str | None = None
    guarantee: str = "exact"
    derivative_kind: DerivativeKind = "exact"
    squares_condition: bool = False
    pattern: Any = None
    shares: bool = False
    matrix_cut: bool = False
    columnwise_diagonal: bool = False
    spectral_inertia: bool = False
    _has_subject_param: bool = field(default=False, init=False, repr=False)
    _subject_name: str | None = field(default=None, init=False, repr=False)
    _has_subject_default: bool = field(default=False, init=False, repr=False)
    _subject_default: Any = field(default=None, init=False, repr=False)

    @property
    def id(self):
        return f"{self.body.__module__}.{self.kind}.{self.name}"

    def __post_init__(self):
        if self.kind not in get_args(RuleKind):
            raise RuleDefinitionError(f"Unknown rule kind {self.kind!r}")
        if type(self.guarantee) is not str or self.guarantee not in (
            "exact",
            "numerical",
            "stochastic",
            "definitional",
        ):
            raise RuleDefinitionError(f"Invalid guarantee {self.guarantee!r} for {self.id}")
        if type(self.differentiates_forms) is not bool:
            raise RuleDefinitionError("differentiates_forms must be a boolean")
        for flag in ("squares_condition", "columnwise_diagonal", "spectral_inertia"):
            if type(getattr(self, flag)) is not bool:
                raise RuleDefinitionError(f"{flag} must be a boolean")
        if type(self.derivative_kind) is not str or self.derivative_kind not in DERIVATIVE_KINDS:
            raise RuleDefinitionError(
                "derivative_kind must be one of " + ", ".join(map(repr, DERIVATIVE_KINDS))
            )
        if self.derivative_kind != "exact" and self.kind not in DIFFERENTIALS:
            raise RuleDefinitionError("only a differential rule declares a derivative_kind")
        if (
            isinstance(self.pattern, Pattern)
            and self.where is not None
            and not isinstance(self.where, Predicate)
        ):
            raise RuleDefinitionError("Pattern guards must use static predicates")
        proof, law = _resolve_proof(self.proof, self.law)
        object.__setattr__(self, "proof", proof)
        object.__setattr__(self, "law", law)
        user_where = self.where.user_where if isinstance(self.where, _DomainGuard) else self.where
        if (
            not isinstance(self.pattern, Pattern)
            and self.law is not None
            and self.law.domain is not None
        ):
            object.__setattr__(self, "where", _DomainGuard(self, user_where))
        elif isinstance(self.where, _DomainGuard):
            object.__setattr__(self, "where", user_where)
        try:
            first = next(iter(signature(self.body).parameters.values()), None)
        except (TypeError, ValueError):
            first = None
        if first is not None and first.kind not in (first.VAR_POSITIONAL, first.VAR_KEYWORD):
            object.__setattr__(self, "_has_subject_param", True)
            if first.kind is not first.POSITIONAL_ONLY:
                object.__setattr__(self, "_subject_name", first.name)
            if first.default is not first.empty:
                object.__setattr__(self, "_has_subject_default", True)
                object.__setattr__(self, "_subject_default", first.default)

    def _check_domain(self, subject) -> Declined | None:
        if self.law is None or self.law.domain is None:
            return None
        try:
            result = self.law.domain(subject)
        except Declined as exc:
            return exc
        except Unsupported as exc:
            return Declined(str(exc))
        if isinstance(result, Declined):
            return result
        if not result:
            return Declined(f"{self.name} is outside the domain of {self.law.theorem}")
        return None

    def matches(self, subject, *, budget=None):
        if isinstance(self.pattern, Pattern):
            if (
                next(
                    self.pattern.match(
                        subject, where=self.where, facts=properties_of, budget=budget
                    ),
                    None,
                )
                is None
            ):
                return False
            return self._check_domain(subject) is None
        if self.pattern is not None and not isinstance(subject, self.pattern):
            return False
        return self.where is None or bool(self.where(subject))

    @contextmanager
    def _boundary(self, subject):
        """Only an unsupported operation can decline. Contract defects always propagate."""
        try:
            yield
        except (Declined, RuleError):
            raise
        except Unsupported as exc:
            raise Declined(str(exc)) from exc
        except (AttributeError, TypeError, ValueError, IndexError, KeyError) as exc:
            raise RuleError(self.id, subject, self.query, exc) from exc

    def allows_equivalence(self, subject, **kwargs) -> bool:
        """Check the extra premises for using this rewrite bidirectionally."""
        with self._boundary(subject):
            if self._check_domain(subject) is not None:
                return False
            if self.equivalent_when is None:
                return True
            result = self.equivalent_when(subject, **kwargs)
            if isinstance(result, Declined):
                raise result
            return bool(result)

    def invoke(self, *args, **kwargs):
        """Run a rule, preserving the Unsupported exception contract via Declined.

        A rewrite can publish several independent alternatives before declining.
        Keep iteration lazy so each step runs in the caller's active trace and budget.
        """
        if args:
            subject, has_subject = args[0], True
        elif self._subject_name is not None and self._subject_name in kwargs:
            subject, has_subject = kwargs[self._subject_name], True
        elif self._has_subject_default:
            subject, has_subject = self._subject_default, True
        elif not self._has_subject_param and kwargs:
            subject, has_subject = next(iter(kwargs.values())), True
        else:
            subject, has_subject = next(iter(kwargs.values()), None), False
        with self._boundary(subject):
            if has_subject and (declined := self._check_domain(subject)) is not None:
                raise declined
            if isinstance(self.pattern, Pattern) and "bindings" in signature(self.body).parameters:
                kwargs["bindings"] = next(
                    self.pattern.match(subject, where=self.where, facts=properties_of)
                )
            result = self.body(*args, **kwargs)
            if isinstance(result, Declined):
                raise result
            if self.kind in ("rewrite", "equivalence") or isinstance(result, Iterator):
                return self._alternatives(subject, iter(result))
            return result

    def _alternatives(self, subject, results):
        with self._boundary(subject):
            while True:
                try:
                    result = next(results)
                except StopIteration as end:
                    if isinstance(end.value, Declined):
                        raise end.value
                    return
                if isinstance(result, Declined):
                    raise result
                yield result

    @cached_property
    def _fact_properties(self):
        required = (self.when,) if isinstance(self.when, Property) else self.when
        some = (self.some,) if isinstance(self.some, Property) else self.some
        return required, some, frozenset(required), frozenset(some), implied(self.implies)

    @property
    def query_types(self) -> tuple[type[Query], ...]:
        """The query classes this rule answers."""
        if self.query is None:
            return ()
        return self.query if isinstance(self.query, tuple) else (self.query,)

    def _validate_query_fields(self) -> None:
        """Check the names supplied by a query after the positional subject and forms."""
        positional = 2 if self.forms is not None else 1
        names = tuple(signature(self.body).parameters)[positional:]
        supplied = {"requests"}
        if self.choices is not None:
            supplied.add("choice")
        if isinstance(self.pattern, Pattern):
            supplied.add("bindings")
        for query in self.query_types:
            available = tuple(f.name for f in fields(query))
            for name in names:
                if name not in supplied and name not in available:
                    raise RuleDefinitionError(
                        f"{self.id} requests unknown field {name!r} on {query.__name__}. "
                        f"Available fields are {', '.join(available)}"
                    )

    def __repr__(self) -> str:
        return f"Rule({self.kind!r}, {self.name!r})"


@dataclass(frozen=True)
class RewriteStep:
    """A rule application, retaining the choice and original direction of its proof."""

    rule: Rule
    label: tuple[str, Operand] | None
    choice: Any = field(compare=False)
    source: Operator = field(compare=False)
    result: Operator = field(compare=False)
    choice_index: int = field(default=0, compare=False)
    backwards: bool = False
    certificates: tuple[tuple[Operator, Property, Value], ...] = field(default=(), compare=False)

    def reverse(self) -> "RewriteStep":
        return replace(self, source=self.result, result=self.source, backwards=not self.backwards)

    @property
    def premise_subject(self) -> Operator:
        return self.result if self.backwards else self.source


def _default_guarantee(method: type[Method] | None, producers: tuple[Rule, ...]) -> str:
    """Method forwards a choice. Only a concrete algorithm contributes its own accuracy."""
    if any(p.guarantee == "stochastic" for p in producers):
        return "stochastic"
    if method is not None and method is not Method and not method.exact:
        return "numerical"
    return "numerical" if any(p.guarantee == "numerical" for p in producers) else "exact"


def _resolve_proof(
    proof: str | Law | None, law: Law | None = None
) -> tuple[str | None, Law | None]:
    if isinstance(proof, Law):
        return proof.theorem, proof
    if law is not None:
        if not isinstance(law, Law):
            raise RuleDefinitionError("law must be a Law or None")
        if proof != law.theorem:
            raise RuleDefinitionError("rule.proof must match rule.law.theorem")
        return proof, law
    if proof is not None and (type(proof) is not str or not proof):
        raise RuleDefinitionError("proof must be a non-empty string, a Law, or None")
    return proof, None


def _declare(kind: RuleKind, **fields: Any) -> Callable[[Callable], Rule]:
    if fields.get("guarantee") is None:
        fields["guarantee"] = _default_guarantee(fields.get("method"), fields.get("producers", ()))
    if "proof" in fields:
        fields["proof"], fields["law"] = _resolve_proof(fields["proof"])

    def declare(body: Callable) -> Rule:
        statement = (body.__doc__ or "").strip().split("\n\n")[0]
        return Rule(kind=kind, name=body.__name__, statement=statement, body=body, **fields)

    return declare


def equivalence(
    subject=None,
    *,
    statement: str,
    proof: str | Law | None = None,
    when: Properties = (),
    where=None,
):
    """Declare an equality between typed network representations.

    The body takes one annotated operator and yields equivalent operators built
    from its storage. The planner considers both directions of each equality.
    """
    theorem, law = _resolve_proof(proof)

    def declare(body):
        if len(set(signature(body).parameters) - {"bindings"}) != 1:
            raise TypeError("a network rewrite must accept one operator")
        return Rule(
            kind="equivalence",
            name=body.__name__,
            statement=statement,
            body=body,
            pattern=subject,
            proof=theorem,
            law=law,
            when=when,
            where=where,
        )

    return declare


def rewrite(
    subject=None,
    *,
    when: Properties = (),
    where: Callable[..., bool] | None = None,
    choices: Choices | None = None,
    equivalent_when: Callable[..., bool] | None = None,
    proof: str | Law | None = None,
    reference: str | None = None,
    squares_condition: bool = False,
) -> Callable[[Callable], Rule]:
    """Other expressions for the same map.

    The body takes an operator and yields operators equal to it, none when the rule
    does not apply. Every rewrite must make progress toward a form that can be
    answered, so that applying rewrites always ends: fewer terms, a smaller inverse, a
    smaller matrix to factor. With `choices`, the body runs once per structural choice,
    as for a reduction. `equivalent_when` supplies additional premises for
    recording a bidirectional equality. A directed application may check its
    pivots numerically when those premises are unknown. Declare
    `squares_condition=True` for an expression whose use squares κ, as `Rule` describes.
    """
    return _declare(
        "rewrite",
        pattern=subject,
        when=when,
        where=where,
        choices=choices,
        equivalent_when=equivalent_when,
        proof=proof,
        reference=reference,
        squares_condition=squares_condition,
    )


def recognition(subject, *, gives, proof: str | Law | None = None, where=None):
    """Recognize existing parts without emitting any instructions."""
    return _declare(
        "recognition",
        pattern=subject,
        gives=gives,
        proof=proof,
        where=where,
        guarantee="definitional",
    )


def preconditioner(
    subject,
    *,
    proof: str | Law | None = None,
    inherits=(),
    reference=None,
    where=None,
    choices=None,
):
    """Offer an approximation whose inverse must have a feasible exact plan.

    The body may accept `source_properties` to read proved premises. As for
    reductions, each structural choice is traced independently with `choice=`.
    """
    return _declare(
        "preconditioner",
        pattern=subject,
        choices=choices,
        when=inherits,
        proof=proof,
        reference=reference,
        where=where,
        guarantee="numerical",
    )


def factorization(
    subject: Any = None,
    *,
    gives=None,
    guarantee="exact",
    gauge: str | None = None,
    when: Properties = (),
    where: Callable[..., bool] | None = None,
    forms: Callable[..., Any] | None = None,
    fallback_for: Rule | None = None,
    materializes_dense: bool = False,
    shares=False,
    proof: str | Law | None = None,
    reference: str | None = None,
    spectral_inertia: bool = False,
    squares_condition: bool = False,
) -> Callable[[Callable], Rule]:
    """An operator equal to the given one, of the form `gives`, built from its values.

    `gives` is a form from `structax.rules.forms`, or a tuple of forms for a rule that
    gives several; its `forms` function then receives the requested one as `shape=`. The
    planner uses the rule when a reduction asks for that form. A rule that factors
    several operators jointly takes a tuple of them and returns one result for each,
    sharing factors.

    `forms`, when given, maps the operator to the forms of it or of its parts that the
    body needs, as a tuple of `forms.FormRequest`s; the body receives the results as its
    second argument. It may yield several such tuples when there is a choice, and the
    body is then run once for each. Declaring forms outside the body is what lets a body
    be run a single time, with every choice already made. A body that names a
    `requests` parameter receives the tuple of requests it was run for, aligned with
    its forms, so it knows which choice it is answering. A forms callback
    may accept the keyword-only argument `independent` to collapse equal-work
    bracketings when roots have disjoint inputs and the default objective
    applies. Repeated inputs inside the operator still need a local check.

    A call to `verify_promise` in the body records its actual runtime evidence.
    Declare `squares_condition=True` when the factor's accuracy depends on κ²,
    as `Rule` describes.
    """
    return _declare(
        "factorization",
        pattern=subject if gives is not None else None,
        gives=subject if gives is None else gives,
        guarantee=guarantee,
        gauge=gauge,
        when=when,
        where=where,
        forms=forms,
        fallback_for=fallback_for,
        materializes_dense=materializes_dense,
        shares=shares,
        proof=proof,
        reference=reference,
        spectral_inertia=spectral_inertia,
        squares_condition=squares_condition,
    )


def reduction(
    query: QueryTypes,
    subject=None,
    *,
    guarantee=None,
    shares=False,
    when: Properties = (),
    where: Callable[..., bool] | None = None,
    forms: Callable[..., Any] | None = None,
    choices: Choices | None = None,
    method: type[Method] | None = None,
    batchable: bool = False,
    structured_rhs: bool = False,
    linearize: Callable[[Operator, Operator], Operator] | None = None,
    offer: Callable[[Query], Method | Query | None] | None = None,
    proof: str | Law | None = None,
    reference: str | None = None,
    columnwise_diagonal: bool = False,
    spectral_inertia: bool = False,
    squares_condition: bool = False,
) -> Callable[[Callable], Rule]:
    """The answer to a `query` on an operator, from smaller queries.

    The body takes the operator, then the query's own fields (`vector`, `key`, …), and
    returns the value. With `forms`, it receives factored forms of the operator or its
    parts as its second argument, and `requests` if it names it, as for a factorization.
    A reduction with a `method` is used only when the user names that method on the
    query, and receives it as `method`; with `method=Method` it serves any method, or
    none, and passes it on to the queries it asks.
    An optional `offer(query)` proposes a setting of this method for an Auto query.
    It reads only structure and returns None outside its domain. A forwarding reduction
    may return its subquery to offer that query's methods.
    With `batchable=True`, applying the rule to a matrix returns the independent
    vector actions, with identical checks that depend only on the coefficient.
    With `structured_rhs=True`, an action rule receives the original operator-valued
    right-hand side with its tensor axes intact.
    A straight-line rule that forwards the named method to a single
    `ask(..., per_column=True)` inherits its diagnostics. A measurement by the caller
    with the same name takes precedence.
    With `choices`, the rule is a candidate once per structural choice: `choices(a)`
    reads structure only and yields `((role, operator), value)` pairs in a fixed order,
    where the operator is a part of `a`. The body receives the value as `choice`, and
    explanations and refusals name the role and the part's paths, e.g. `update
    K.terms[2]`. Any arithmetic on the choice belongs in the body.

    `linearize(varied, fixed)` supplies a common first-order expression for this
    operator type when nested inside a differentiated query. Its bases must
    depend only on the fixed inputs. The root uses its own derivative rules.
    Declare `squares_condition=True` for a route whose error grows with κ², as `Rule`
    describes.
    """
    return _declare(
        "reduction",
        query=query,
        when=when,
        where=where,
        forms=forms,
        choices=choices,
        method=method,
        batchable=batchable,
        structured_rhs=structured_rhs,
        linearize=linearize,
        offer=offer,
        proof=proof,
        guarantee=guarantee,
        shares=shares,
        pattern=subject,
        reference=reference,
        columnwise_diagonal=columnwise_diagonal,
        spectral_inertia=spectral_inertia,
        squares_condition=squares_condition,
    )


def fusion(
    groups,
    *,
    guarantee: str | None = None,
    producers: tuple[Rule, ...] = (),
    when: Properties = (),
    proof: str | Law | None = None,
    reference=None,
    squares_condition: bool = False,
):
    """Answer several queries with one computation.

    `groups(queries, identify)` yields pairs of a common operator and the queries
    the rule can answer together. The matcher reads structure only; use
    `identify(operator)` to group operators that share their inputs. By default it
    sees the requested queries. With `producers`, it also sees eligible calls to
    the named reductions inside other queries. The planner owns eligibility and
    preserves each caller's remaining computation, checks and diagnostics.

    The body receives the operator and the group's queries, and yields one answer
    per query in order. Call `measure` before yielding to attach a diagnostic to
    that answer. A recurrence may accept the keyword `precondition`.
    `precondition(method)` supplies the resolved preconditioner. Each query keeps
    its own status and derivative. Overlapping groups compete with independent
    reductions in the same plan. `squares_condition` is as for `reduction`.
    """
    return _declare(
        "reduction",
        query=JointQuery,
        groups=groups,
        producers=producers,
        when=when,
        guarantee=guarantee,
        proof=proof,
        reference=reference,
        squares_condition=squares_condition,
    )


def fact(
    *implies: Property,
    when: Properties = (),
    some: Properties = (),
    where: Callable[..., bool] | None = None,
    proof: str | Law | None = None,
    preserves: bool = False,
) -> Callable[[Callable], Rule]:
    """A property that an operator has when the parts returned by the body all have the
    properties in `when`, and at least one of them has those in `some`. An empty tuple of
    parts means the property holds unconditionally.

    With `preserves=True`, the body returns one equivalent part and the fact forwards
    every property of that part, including properties supplied by callers.
    """
    if preserves and (implies or when or some):
        raise ValueError("property forwarding requires one equivalent part and no conditions")
    return _declare(
        "fact",
        implies=implies,
        when=when,
        some=some,
        where=where,
        proof=proof,
        preserves=preserves,
    )


def pullback(
    query: QueryTypes,
    *,
    guarantee: str | None = None,
    where: Callable[[Query], bool] | None = None,
    differentiates_forms: bool = False,
    structured_rhs: bool = False,
    specializes: Rule | None = None,
    producers: tuple[Rule, ...] = (),
    via: Callable[[Query], Query | None] | None = None,
    proof: str | Law | None = None,
    reference: str | None = None,
    method: type[Method] | None = None,
    derivative_kind: DerivativeKind = "exact",
) -> Callable[[Callable], Rule]:
    """The cotangent of a `query`, for reverse mode.

    A single identity can serve a tuple of query classes. A rule may specialize a general
    differential on a narrower domain; when both match, the specialization supplies it.
    A differential declaring `producers` applies only to a call answered by one of them.
    The body takes the query, its value and the cotangent of the value, and returns a
    `Pullback`. It asks queries for what it needs, so a derivative reuses the factors of
    the plan and is itself planned and costed. A derivative body that names a `held`
    parameter receives an immutable mapping of the names and values saved by `hold(name, value)`.
    With `structured_rhs=True`, the rule receives the original right-hand side and
    handles its structure with the already masked output cotangent.

    With `via`, `delegate(value, cotangent)` runs the derivative of the indicated child
    query with the values retained for that call by the forward plan.

    The forms the plan computed are held fixed, so no factorization is differentiated.
    With `differentiates_forms=True` they are instead recomputed from the varied inputs and the
    backend differentiates the factorization that gives them. That is right only for a
    quantity defined by the factor itself, which is the case of `sample` alone; an
    iteration is never differentiated either way.

    `method` names the method class a rule selected by `where` serves, as producers
    do through theirs. `derivative_kind` says what the rule computes: `"exact"`, the
    derivative of the returned map; `"approximation"`, the derivative of a returned
    random estimate with its key fixed; `"target"`, the derivative of the quantity it
    estimates rather than of the estimate; or `"surrogate"`, that target only up to an
    inner solver tolerance or a sampled inner term. A rule for a method without
    `exact` must declare one of the last three. Plans resolve the kind of each output
    from its selected method, so one rule can serve exact and estimated queries.
    """
    return _declare(
        "pullback",
        query=query,
        where=where,
        differentiates_forms=differentiates_forms,
        structured_rhs=structured_rhs,
        specializes=specializes,
        producers=producers,
        via=via,
        guarantee=guarantee,
        proof=proof,
        reference=reference,
        method=method,
        derivative_kind=derivative_kind,
    )


def variation(
    query: QueryTypes,
    *,
    guarantee: str | None = None,
    proof: str | Law | None = None,
    tangent_space="real",
    producers=(),
    where=None,
    method: type[Method] | None = None,
    derivative_kind: DerivativeKind = "exact",
):
    """Define a real-linear map (primal query, answer, direction query) -> change.

    Its transpose is evaluated in the real Hilbert pairing. The direction has
    the original layout, including repeated slots. Discrete fields are fixed.
    Scope a rule to its producers when the result depends on a chosen gauge.
    `method` and `derivative_kind` are as for `pullback`.
    """
    if tangent_space != "real":
        raise RuleDefinitionError("variation requires a real tangent space")
    return _declare(
        "variation",
        query=query,
        producers=tuple(producers),
        guarantee=guarantee,
        proof=proof,
        where=where,
        structured_rhs=True,
        method=method,
        derivative_kind=derivative_kind,
    )


def tangent(
    query: QueryTypes,
    *,
    guarantee: str | None = None,
    where: Callable[[Query], bool] | None = None,
    differentiates_forms: bool = False,
    specializes: Rule | None = None,
    producers: tuple[Rule, ...] = (),
    via: Callable[[Query], Query | None] | None = None,
    proof: str | Law | None = None,
    reference: str | None = None,
    method: type[Method] | None = None,
    derivative_kind: DerivativeKind = "exact",
) -> Callable[[Callable], Rule]:
    """The tangent of a `query`, for forward mode: the reverse of `pullback`.

    The body takes the query, its value and `d`, and returns the tangent of the value.
    `d(f)` is the derivative of `f` at the current inputs along their tangents, where
    `f` takes the query with its arrays varied and returns an array. Like the scalar of
    a pullback, `f` asks queries with everything else held fixed, so it never factors or
    iterates on a varied input. What the body does with `d(f)` is planned as usual: the
    tangent of a solve is `d(f)` for `f(q) = q.vector − K x`, followed by a solve with K's
    factors held, or by the query's method. A tangent body that names a `held` parameter
    receives the same immutable named mapping as a derivative body. With `via`,
    `delegate(value, d)` runs the indicated child query's tangent with its retained values.
    `method` and `derivative_kind` are as for `pullback`.
    """
    return _declare(
        "tangent",
        query=query,
        where=where,
        differentiates_forms=differentiates_forms,
        specializes=specializes,
        producers=producers,
        via=via,
        guarantee=guarantee,
        proof=proof,
        reference=reference,
        method=method,
        derivative_kind=derivative_kind,
    )


def approximate_methods_of(rule: Rule) -> tuple[type[Method], ...]:
    """The method classes without `exact` that a rule or one of its producers serves."""
    declared = (rule.method, *(producer.method for producer in rule.producers))
    return tuple(
        dict.fromkeys(
            m
            for m in declared
            if isinstance(m, type) and issubclass(m, Method) and m is not Method and not m.exact
        )
    )


def unclassified_differentials(rules: Iterable[Rule]) -> tuple[Rule, ...]:
    """Differential rules for an approximate method that still claim an exact derivative.

    Plans fail closed on such a rule and report its outputs as `"surrogate"`. The
    installed rules must have none.
    """
    return tuple(
        rule
        for rule in rules
        if rule.kind in DIFFERENTIALS
        and rule.derivative_kind == "exact"
        and approximate_methods_of(rule)
    )


@dataclass(frozen=True)
class Pullback:
    """How a cotangent reaches the inputs of a query.

    `arguments` gives the cotangent of each array the query holds directly, such as its
    `vector`. For a structured argument it can supply a function that pairs the
    varied argument with its cotangent directly and returns a real scalar.
    The cotangents of the operator's arrays are the gradient of
    `scalar(operator)`, a real number computed from the operator by queries with
    everything else held fixed. For `x = K⁻¹ b` with cotangent x̄ and `λ = K⁻ᴴ x̄`, the
    scalar is `−Re⟨λ, K x⟩`: no matrix the size of K is formed, and no rule is needed
    for each kind of operator.
    """

    arguments: dict[str, Any]
    scalar: Callable[[Any], Any] | None = None


@dataclass(frozen=True, repr=False)
class Rules:
    """An immutable collection of rules. Pass one as `rules=`."""

    rules: tuple[Rule, ...]
    kernels: Kernels = CORE
    mode: str | tuple[str, ...] = "eager"
    device: str | None = None
    tf32: bool = False
    providers: tuple[Provider, ...] = ()
    codecs: Codecs | None = None

    @classmethod
    def compose(cls, *groups: "Provider | Rules") -> "Rules":
        """Combine complete provider selections and validate their pinned dependencies."""
        providers_list: list[Provider] = []
        for group in groups:
            if isinstance(group, Rules):
                # Flattening is lossless only for a complete provider selection.
                # Compare declarations directly: live kernels get fresh fingerprints.
                original = cls.compose(*group.providers) if group.providers else None
                if (
                    original is None
                    or group.rules != original.rules
                    or group.kernels.specs != original.kernels.specs
                    or group.codecs != original.codecs
                    or (group.mode, group.device, group.tf32)
                    != (original.mode, original.device, original.tf32)
                ):
                    raise ValueError(
                        "Cannot recompose bare or modified Rules. Pass Providers or "
                        "compose before modifying the selection."
                    )
                providers_list.extend(group.providers)
            else:
                providers_list.append(group)
        providers = tuple(providers_list)
        versions = {}
        for provider in providers:
            if not isinstance(provider, Provider):
                raise TypeError("Expected a Provider or a composed Rules")
            if provider.id in versions:
                raise ValueError(f"Duplicate provider {provider.id}")
            versions[provider.id] = provider.version
        dependencies = {}
        for p in providers:
            for name, version in p.requires:
                if versions.get(name) != version:
                    raise ValueError(f"{p.id} requires {name}@{version}")
            dependencies[p.id] = tuple(name for name, _ in p.requires)
        TopologicalSorter(dependencies).prepare()
        kernels = Kernels.compose(CORE, *(p.kernels for p in providers))
        edges = {name: spec.requires for name, spec in kernels.specs.items()}
        for name, required in edges.items():
            missing = set(required) - edges.keys()
            if missing:
                raise ValueError(f"Unresolved kernel dependency of {name}: {sorted(missing)}")
        TopologicalSorter(edges).prepare()
        codecs = Codecs.compose(*(p.codecs for p in providers))
        declarations = tuple(rule for p in providers for rule in p.rules)
        if len({rule.id for rule in declarations}) != len(declarations):
            raise ValueError("Duplicate rule ID in rules")
        return cls(declarations, kernels, providers=providers, codecs=codecs).finalize()

    @property
    def contracts(self):
        return tuple((p.id, p.version, p.requires) for p in self.providers)

    @cached_property
    def _validated(self):
        ids = {}
        forms = {}
        for rule in self.rules:
            if not isinstance(rule, Rule):
                raise RuleDefinitionError("Expected a Rule")
            if rule.id in ids and ids[rule.id] is not rule:
                raise RuleDefinitionError(f"Duplicate rule ID {rule.id}")
            ids[rule.id] = rule
            # Fusion bodies receive a group of queries directly.
            if rule.kind == "reduction" and rule.groups is None:
                rule._validate_query_fields()
            if rule.kind in ("factorization", "recognition"):
                for form in rule.gives if isinstance(rule.gives, tuple) else (rule.gives,):
                    if not hasattr(form, "id"):
                        raise RuleDefinitionError(f"Missing form for {rule.id}")
                    key = form.id, form.version, form.element
                    prior = forms.setdefault(key, form)
                    if prior is not form and (
                        prior.part_names != form.part_names
                        or prior.weakens_to != form.weakens_to
                        or prior.parts is not form.parts
                        and form.element is None
                    ):
                        raise RuleDefinitionError(f"Conflicting definitions for {form.id}")
        return tuple(forms.values())

    def finalize(self):
        """Validate once per immutable collection, preserving rule identity."""
        self._validated
        self.nested_linearizations
        return self

    def stronger_forms(self, form):
        return tuple(f for f in self._validated if form in f.weakens_to)

    def recognize(self, form, operator):
        """Read a representation without allocating new storage or emitting work."""
        for rule in self.of_kind("recognition"):
            if rule.gives != form:
                continue
            builder = current()
            mark = len(builder.body), len(builder.holes)
            try:
                parts = rule.invoke(operator) if rule.matches(operator) else None
            except Declined:
                parts = None
            if mark != (len(builder.body), len(builder.holes)):
                raise RuleError(rule.id, operator, form, "recognition emitted numerical work")
            if parts is not None:
                from ..fields import array_leaves

                available = {id(v) for v in array_leaves(operator)}
                if not isinstance(parts, tuple) or any(
                    id(v) not in available for v in array_leaves(parts)
                ):
                    raise RuleError(rule.id, operator, form, "recognition introduced storage")
                return parts
        return form.parts(operator)

    def with_kernels(self, kernels, *, mode="eager", device=None, tf32=False):
        """Use one immutable kernel library and target for all candidate rules."""
        return replace(self, kernels=kernels, mode=mode, device=device, tf32=tf32)

    def bind(self, backend):
        self.finalize()
        return self.kernels.bind(backend, mode=self.mode, device=self.device, tf32=self.tf32)

    def __repr__(self) -> str:
        count = len(self.rules)
        return f"Rules({count} {'rule' if count == 1 else 'rules'})"

    @cached_property
    def _by_kind(self):
        groups = {}
        for rule in self.rules:
            groups.setdefault(rule.kind, []).append(rule)
        return {kind: tuple(group) for kind, group in groups.items()}

    def of_kind(self, kind: RuleKind) -> tuple[Rule, ...]:
        """The rules of one kind in their declaration order."""
        return self._by_kind.get(kind, ())

    @cached_property
    def _dispatch(self):
        # Caches belong to this immutable collection and die with it. Results are
        # tuples in registration order, including duplicate rule registrations.
        return {}

    @cached_property
    def _memo_token(self):
        return object()

    def _typed(self, kind, operator_types):
        key = kind, operator_types
        if key not in self._dispatch:
            self._dispatch[key] = tuple(
                rule
                for rule in self.of_kind(kind)
                if any(
                    issubclass(
                        t,
                        tuple if get_origin(_subject(rule.body)) is tuple else _subject(rule.body),
                    )
                    for t in operator_types
                )
            )
        return self._dispatch[key]

    @property
    def nested_linearizations(self):
        """One provider-owned linearization per operator class in this rule set."""
        return MappingProxyType(self._linearizations)

    @cached_property
    def _linearizations(self):
        hooks = {}
        for rule in self.of_kind("reduction"):
            if rule.linearize is None:
                continue
            subject = _subject(rule.body)
            if not isinstance(subject, type) or not issubclass(subject, Operator):
                raise RuleDefinitionError(f"{rule.name} needs a single operator type to linearize")
            if hooks.setdefault(subject, rule.linearize) is not rule.linearize:
                raise RuleDefinitionError(f"Conflicting linearizations for {subject.__name__}")
        return hooks

    def reductions_for(self, query_type, operator_type=None):
        """Reductions matching a query and, optionally, an operator's MRO.

        A tuple of query types requests their union in declaration order. Omitting
        the operator lets callers delay that filter until after rewriting.
        """
        query_types = query_type if isinstance(query_type, tuple) else (query_type,)
        key = "reduction", query_types, operator_type
        if key not in self._dispatch:
            rules = (
                self.of_kind("reduction")
                if operator_type is None
                else self._typed("reduction", (operator_type,))
            )
            self._dispatch[key] = tuple(
                r for r in rules if any(issubclass(q, r.query) for q in query_types)
            )
        return self._dispatch[key]

    def rewrites_for(self, operator_type, *other_types):
        """Rewrites for any supplied operand type, keeping rule order across targets."""
        return self._typed("rewrite", (operator_type, *other_types))

    def saturation_rules_for(self, operator_type):
        """All structural equality rules for this operand, in registration order."""
        key = "operator equalities", operator_type
        if key not in self._dispatch:
            matches = set(self._typed("equivalence", (operator_type,)))
            matches.update(self.rewrites_for(operator_type))
            self._dispatch[key] = tuple(r for r in self.rules if r in matches)
        return self._dispatch[key]

    def factorizations_for(self, shape, operator_type):
        """Form producers matching the outer operand type, including joint tuples.

        Element types of joint operands are checked by the planner's matcher.
        """
        key = "factorization", shape, operator_type
        if key not in self._dispatch:
            self._dispatch[key] = tuple(
                r
                for r in self._typed("factorization", (operator_type,))
                if shape in (r.gives if isinstance(r.gives, tuple) else (r.gives,))
            )
        return self._dispatch[key]

    def facts_for(self, operator_type):
        """Facts matching an operator's MRO, in declaration order."""
        return self._typed("fact", (operator_type,))

    @property
    def equivalences(self):
        """Storage-preserving network equalities in registration order."""
        return self.of_kind("equivalence")

    @cached_property
    def fusion_rules(self):
        """Joint reductions in declaration order."""
        return tuple(r for r in self.of_kind("reduction") if r.groups is not None)

    def offer_reductions_for(self, query_type):
        """Method offers matching a query's MRO, in declaration order."""
        key = "offer", query_type
        if key not in self._dispatch:
            self._dispatch[key] = tuple(
                r for r in self.reductions_for(query_type) if r.offer is not None
            )
        return self._dispatch[key]

    def differentials_for(self, kind, query_type):
        """Differentials match exact query classes, rather than their MRO."""
        key = kind, query_type
        if key not in self._dispatch:
            self._dispatch[key] = tuple(
                r for r in self.of_kind(kind) if query_type in r.query_types
            )
        return self._dispatch[key]

    def extend(self, *rules: Rule) -> "Rules":
        """These rules followed by `rules`."""
        return replace(self, rules=self.rules + rules)

    def excluding(self, predicate: Callable[[Rule], bool]) -> "Rules":
        """Keep the library and its execution policy, excluding matching rules."""
        return replace(self, rules=tuple(rule for rule in self.rules if not predicate(rule)))

    def without(self, *names: str) -> "Rules":
        """These rules except the named ones."""
        return self.excluding(lambda rule: rule.name in names)

    def approximate_methods(self, query: Query) -> tuple[Method, ...]:
        """Methods offered by installed reductions for an Auto query, in declaration order."""
        if not isinstance(query.method, Auto):
            return ()

        def visit(q, forwarding):
            for rule in self.offer_reductions_for(type(q)):
                if rule in forwarding:
                    continue
                proposal = rule.offer(q)
                if isinstance(proposal, Query):
                    yield from visit(proposal, forwarding | {rule})
                elif proposal is not None:
                    if type(proposal) is not rule.method:
                        raise TypeError(f"{rule.name} must offer its declared method")
                    yield proposal

        return tuple(dict.fromkeys(visit(query, frozenset())))

    def differential(
        self, kind: Literal["tangent", "pullback"], query: Query, *, producer: Rule | None = None
    ) -> Rule:
        """The differentiation rule for a query, using the selected producer when supplied."""
        matches = [
            r
            for r in self.differentials_for(kind, type(query))
            if (not r.producers or producer in r.producers) and r.matches(query)
        ]
        if kind in ("pullback", "tangent"):
            variations = [
                r
                for r in self.differentials_for("variation", type(query))
                if (not r.producers or producer in r.producers) and r.matches(query)
            ]
            if variations and not any(r.producers or r.specializes for r in matches):
                matches = variations
        # Diagnostics describe the requested derivative, which may also be
        # supplied by a variation rule.
        operation = "derivative" if kind == "pullback" else kind
        if not matches:
            raise Unsupported(f"no {operation} rule for {type(query).__name__}")
        if len(matches) > 1:
            general = set()
            for rule in matches:
                parent = rule.specializes
                while parent is not None and parent not in general:
                    general.add(parent)
                    parent = parent.specializes
            matches = [rule for rule in matches if rule not in general]
        if len(matches) != 1:
            raise Unsupported(f"ambiguous {operation} rules: " + ", ".join(r.name for r in matches))
        return matches[0]

    def __iter__(self) -> Iterator[Rule]:
        return iter(self.rules)
