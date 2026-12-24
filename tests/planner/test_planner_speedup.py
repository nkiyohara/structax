"""Dispatch and arithmetic optimizations preserve ordered, exact planner behavior."""

from dataclasses import dataclass, field, replace
from fractions import Fraction
from time import perf_counter
from typing import Any, get_origin

import jax
import numpy as np
import pytest

import structax as stx
from structax.api import default_rules
from structax.families.hierarchical import hss
from structax.fields import LiteralFields, dataclass_fields
from structax.kernels import Poly, Work
from structax.operators import Dense, Operator, Sum
from structax.planner.goals import Answer, Form, Operand
from structax.planner.internal_queries import JointQuery
from structax.planner.structure import InputLayout
from structax.queries import Apply, LogDet, Query
from structax.rules import Rules
from structax.rules.core import Rule, _subject, fact, infer
from structax.rules.forms import dense, separated, solvable


def subject_matches(rule, operator_type):
    subject = _subject(rule.body)
    return issubclass(operator_type, tuple if get_origin(subject) is tuple else subject)


def descendants(cls):
    yield cls
    for child in cls.__subclasses__():
        yield from descendants(child)


@pytest.mark.parametrize("reverse", [False, True])
def test_dispatch_matches_ordered_scans(reverse):
    def untyped(a):
        return a

    def any_subject(a: Any):
        return a

    def tuple_subject(a: tuple[Operator, ...]):
        return a

    extra = (
        Rule(kind="reduction", name="generic", statement="", body=untyped, query=Query),
        Rule(kind="reduction", name="pair", statement="", body=any_subject, query=(Apply, LogDet)),
        Rule(
            kind="factorization",
            name="joint",
            statement="",
            body=tuple_subject,
            gives=(dense, separated),
        ),
        Rule(
            kind="factorization", name="untyped_joint", statement="", body=untyped, gives=separated
        ),
    )
    registered = (*default_rules.rules, *extra, extra[0])
    rules = Rules(tuple(reversed(registered)) if reverse else registered)
    operators = (*dict.fromkeys(descendants(Operator)), tuple, object)
    queries = tuple(dict.fromkeys((*descendants(Query), JointQuery)))
    shapes = tuple(
        dict.fromkeys(
            s
            for r in rules.of_kind("factorization")
            for s in (r.gives if isinstance(r.gives, tuple) else (r.gives,))
        )
    )
    for operator_type in operators:
        for kind, dispatch in (("rewrite", rules.rewrites_for), ("fact", rules.facts_for)):
            expected = tuple(r for r in rules.of_kind(kind) if subject_matches(r, operator_type))
            assert dispatch(operator_type) == expected
            assert dispatch(operator_type) is dispatch(operator_type)
        for shape in shapes:
            assert rules.factorizations_for(shape, operator_type) == tuple(
                r
                for r in rules.of_kind("factorization")
                if shape in (r.gives if isinstance(r.gives, tuple) else (r.gives,))
                and subject_matches(r, operator_type)
            )
        for query_type in queries:
            assert rules.reductions_for(query_type, operator_type) == tuple(
                r
                for r in rules.of_kind("reduction")
                if issubclass(query_type, r.query) and subject_matches(r, operator_type)
            )
    for query_type in queries:
        assert rules.reductions_for(query_type) == tuple(
            r for r in rules.of_kind("reduction") if issubclass(query_type, r.query)
        )
        assert rules.offer_reductions_for(query_type) == tuple(
            r
            for r in rules.of_kind("reduction")
            if r.offer is not None and issubclass(query_type, r.query)
        )
        for kind in ("tangent", "pullback"):
            assert rules.differentials_for(kind, query_type) == tuple(
                r for r in rules.of_kind(kind) if query_type in r.query_types
            )
    assert rules.fusion_rules == tuple(
        r for r in rules.of_kind("reduction") if r.groups is not None
    )
    assert rules.rewrites_for(Dense, Sum) == tuple(
        r for r in rules.of_kind("rewrite") if subject_matches(r, Dense) or subject_matches(r, Sum)
    )
    assert rules.reductions_for((Apply, LogDet)) == tuple(
        r
        for r in rules.of_kind("reduction")
        if issubclass(Apply, r.query) or issubclass(LogDet, r.query)
    )
    assert not rules.without(*(r.name for r in rules)).facts_for(Dense)


def test_fact_memo_is_local_to_rules_and_provenance_is_recomputed():
    calls = []

    @fact(stx.positive_definite)
    def leaf(a: Dense):
        calls.append(a)
        return ()

    @fact(stx.positive_definite, when=stx.positive_definite)
    def children(a: Sum):
        return a.terms

    rules = Rules((leaf, children))
    a, b, c = (stx.dense(np.eye(2) * i) for i in (1, 2, 3))
    first, second = a + b, a + c
    memo = {}
    assert infer(first, rules, memo=memo) == infer(first, rules)
    calls.clear()
    assert stx.positive_definite in infer(second, rules, memo=memo)
    assert a not in calls and c in calls
    assert not infer(a, Rules(()), memo=memo)
    expected, actual = {}, {}
    assert infer(second, rules, provenance=expected) == infer(
        second, rules, provenance=actual, memo=memo
    )
    assert actual == expected
    assert actual[second, stx.positive_definite][1] == (
        (a, stx.positive_definite),
        (c, stx.positive_definite),
    )


def assert_poly_equal(actual, expected):
    assert actual.terms == expected.terms
    assert actual.value == expected.value
    assert str(actual) == str(expected)


def assert_work_equal(actual, expected):
    for name in ("flops", "stored_entries", "depth"):
        assert_poly_equal(getattr(actual, name), getattr(expected, name))
    assert tuple(name for name, _ in actual.kernel_flops) == tuple(
        name for name, _ in expected.kernel_flops
    )
    for (_, a), (_, b) in zip(actual.kernel_flops, expected.kernel_flops, strict=True):
        assert_poly_equal(a, b)


def reference_add(a, b):
    # Exercise normalization, even when the optimized addition can reuse partitions.
    return Work(
        a.flops + b.flops,
        a.stored_entries + b.stored_entries,
        a.depth + b.depth,
        a.kernel_flops + b.kernel_flops,
    )


def test_linear_sums_preserve_rationals_logarithms_values_and_classes():
    n, m = Poly.symbol("n", 7), Poly.symbol("m", 3)
    polys = [
        n**3 / 3,
        2 * n**3 / 3,
        Poly.log2(n),
        m * Poly.log2(n + m, ceiling=True),
        -(n**3),
        Poly.constant(Fraction(1, 3)),
    ] * 8
    assert_poly_equal(Poly.sum(iter(polys)), sum(polys, Poly.constant(0)))
    assert str(Poly.sum([n / 3, n / 3])) == "2/3 n"
    assert str(n / 3) == "1/3 n"
    assert_poly_equal(Poly.sum([]), Poly.constant(0))
    works = [Work(p, n, Poly.log2(n), (("factor", p / 3), ("apply", p / 3))) for p in polys]
    expected = Work()
    for work in works:
        expected = reference_add(expected, work)
    assert_work_equal(Work.sum(iter(works)), expected)
    assert_work_equal(sum(works, Work()), expected)
    assert_work_equal(Work.sum([]), Work())


def test_small_additions_to_large_polynomials_and_equal_logarithm_spellings():
    named = Poly.log2(Poly.symbol("a b", 6))
    product = Poly.log2(Poly.symbol("a", 2) * Poly.symbol("b", 3))
    assert str(named) == str(product) and named.terms != product.terms
    total = Poly.sum([*(Poly.symbol(f"n{i}", i + 1) for i in range(30)), named])
    for addition in (product, -named, Poly.symbol("n15", 16) / 3, Poly.constant(2)):
        expected = Poly.sum((total, addition))
        total += addition
        assert_poly_equal(total, expected)
    uncollected = Poly((*reversed(total.terms), *total.terms), 2 * total.value)
    assert_poly_equal(uncollected + named, Poly.sum((uncollected, named)))
    zero_term = Poly((((("unused", 1),), 0),), 0)
    assert_poly_equal(total + zero_term, Poly.sum((total, zero_term)))


@pytest.mark.parametrize("zero_class", [False, True])
def test_work_cancellation_preserves_sequential_normalization(zero_class):
    x, y = Poly.symbol("x", 2), Poly.symbol("y", 2)
    works = [
        Work(x, kernel_flops=(("apply", x),)),
        Work(-y, kernel_flops=(("apply", -y),)),
        Work(3),
    ]
    if zero_class:
        works.insert(0, Work(x - y))
    expected = Work()
    for work in works:
        expected = reference_add(expected, work)
    assert_work_equal(Work.sum(iter(works)), expected)
    assert_work_equal(sum(works, Work()), expected)


def test_cached_goal_equality_and_ignored_fields():
    a = InputLayout(stx.identity(3), "numpy")
    b = InputLayout(stx.identity(3), "numpy")
    different = InputLayout(stx.identity(4), "numpy")
    assert a == a == b and hash(a) == hash(b)
    assert a != different and a != object()
    left, right = Operand(a, ()), Operand(b, ())
    assert left == right and hash(left) == hash(right)
    assert left != Operand(different, ())
    assert Form(left, dense) == Form(right, dense)
    assert hash(Form(left, dense)) == hash(Form(right, dense))
    assert Form(left, dense) != Form(left, solvable)
    answer = Answer(Apply, left, None, (("flag", 1),))
    same = replace(answer, operator=right, selected=object())
    assert answer == same and hash(answer) == hash(same)
    assert answer != replace(answer, arguments=(("flag", True),))
    assert answer != replace(answer, variant=True)
    assert answer != object()
    assert dataclass_fields(Answer) is dataclass_fields(Answer)

    @dataclass(frozen=True, eq=False)
    class Descriptor(LiteralFields):
        value: Any
        ignored: Any = field(default=None, compare=False)

    assert Descriptor(1) != Descriptor(True)
    assert Descriptor(1) == Descriptor(1, object())
    assert hash(Descriptor(1)) == hash(Descriptor(1, object()))


@pytest.mark.slow
def test_large_structured_cost_is_linear_and_accurate():
    from support.hierarchical import LIMITS, RULES, build_hierarchy, make_hss

    args, matrix = make_hss(6, np.float64, leaf_size=8)
    with jax.enable_x64():
        a = build_hierarchy(hss, args)
        n = len(matrix)
        start = perf_counter()
        plan = stx.plan((stx.solve(a, np.ones(n)), stx.slogdet(a)), rules=RULES, limits=LIMITS)
        cost = plan.cost()
        elapsed = perf_counter() - start
    assert elapsed < 30, f"structured planning and cost took {elapsed:.2f}s"
    works = (cost.factor, *cost.queries.values(), cost.checks)
    assert sum(w.flops for w in works) < n**3 / 3
    assert sum(w.stored_entries for w in works) < n**2
    assert float(Work.sum(works).flops) == pytest.approx(float(plan._program.work.flops))
