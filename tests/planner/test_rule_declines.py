"""Rule refusals are local to an alternative, including suspended rewrites."""

import numpy as np
import pytest

import structax as stx
from structax.backends.table import CapabilityRefusal
from structax.errors import Declined, PlanningError, RuleError, Unsupported
from structax.operators import Dense, Diagonal
from structax.queries import Apply
from structax.rules import Rules, equivalence, reduction, rewrite


@reduction(Apply)
def direct(a: Dense, vector):
    return a.matrix @ vector


@rewrite()
def unavailable(a: Dense):
    raise Unsupported("no representation")


@rewrite()
def partial(a: Dense):
    yield a
    raise Unsupported("no further representations")


@rewrite()
def explicit(a: Dense):
    return Declined("unsuitable shape")


@rewrite()
def terminal(a: Dense):
    yield a
    return Declined("no more choices")


@equivalence(statement="Try a structural representation")
def structural(a: Dense):
    raise Unsupported("no structural equality")


@reduction(Apply)
def rejected(a: Dense, vector):
    return Declined("cannot apply")


@pytest.mark.parametrize(
    "rule, reason",
    [
        (unavailable, "no representation"),
        (partial, "no further representations"),
        (explicit, "unsuitable shape"),
        (terminal, "no more choices"),
        (rejected, "cannot apply"),
        (structural, "no structural equality"),
    ],
)
def test_decline_keeps_alternatives_and_explains_failure(rule, reason):
    with stx.use_backend("numpy"):
        q = stx.dense(np.eye(2)) @ np.array([2.0, 3.0])
        plan = stx.plan(q, rules=Rules((rule, direct)))
        np.testing.assert_array_equal(plan(q), q.vector)
        with pytest.raises(PlanningError) as error:
            stx.plan(q, rules=Rules((rule,)))
    assert any(
        attempt["rule"] == rule.name and attempt["reason"] == reason
        for attempt in error.value.details()["attempts"]
    )


def test_directed_rewrite_keeps_a_result_yielded_before_declining():
    @rewrite()
    def materialize(a: Diagonal):
        yield stx.dense(stx.kernels.diag(a.values))
        raise Unsupported("no more forms")

    with stx.use_backend("numpy"):
        q = stx.diag(np.array([2.0, 3.0])) @ np.array([1.0, 2.0])
        rules = Rules((materialize, direct))
        with pytest.raises(PlanningError, match="max_dense_entries"):
            stx.plan(q, rules=rules)
        plan = stx.plan(q, rules=rules, limits=stx.Limits(max_dense_entries=4))
        np.testing.assert_array_equal(plan(q), [2.0, 6.0])
        with pytest.raises(PlanningError) as error:
            stx.plan(q, rules=Rules((materialize, rejected)))
    attempts = error.value.details()["attempts"]
    assert [a["reason"] for a in attempts if a["rule"] == materialize.name] == ["no more forms"]


@pytest.mark.parametrize("defect", [AttributeError, TypeError, ValueError, KeyError, IndexError])
@pytest.mark.parametrize("lazy", [False, True])
def test_rule_defects_stay_loud_even_with_a_fallback(defect, lazy):
    @rewrite()
    def broken(a: Dense):
        raise defect("rule defect")

    @rewrite()
    def interrupted(a: Dense):
        yield a
        raise defect("rule defect")

    rule = interrupted if lazy else broken
    with stx.use_backend("numpy"), pytest.raises(RuleError, match="rule defect") as error:
        stx.plan(stx.dense(np.eye(2)) @ np.ones(2), rules=Rules((rule, direct)))
    assert error.value.rule_id == rule.id
    assert type(error.value.__cause__) is defect


@pytest.mark.parametrize(
    "refusal",
    [
        Unsupported("no equality"),
        CapabilityRefusal("solve", False, "eager", "missing kernel"),
        Declined("no witness"),
    ],
)
def test_equivalence_predicate_can_decline(refusal):
    def predicate(a):
        raise refusal

    @rewrite(equivalent_when=predicate)
    def guarded(a: Dense):
        return ()

    with stx.use_backend("numpy"):
        q = stx.dense(np.eye(2)) @ np.array([2.0, 3.0])
        np.testing.assert_array_equal(stx.compute(q, rules=Rules((guarded, direct))), q.vector)
        with pytest.raises(PlanningError) as error:
            stx.plan(q, rules=Rules((guarded,)))
    assert any(
        attempt["rule"] == guarded.name and attempt["reason"] == str(refusal)
        for attempt in error.value.details()["attempts"]
    )


def test_equivalence_predicate_defect_propagates_with_a_fallback():
    def predicate(a):
        raise TypeError("predicate defect")

    @rewrite(equivalent_when=predicate)
    def broken(a: Dense):
        return ()

    with stx.use_backend("numpy"), pytest.raises(RuleError, match="predicate defect") as error:
        stx.plan(stx.dense(np.eye(2)) @ np.ones(2), rules=Rules((broken, direct)))
    assert error.value.rule_id == broken.id
    assert isinstance(error.value.__cause__, TypeError)
