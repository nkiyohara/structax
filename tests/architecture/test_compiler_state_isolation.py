"""Compiler-state isolation and explicit public extension boundaries."""

import importlib
import inspect
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.api import QueryFactory
from structax.serialization import plans


def test_plan_inspection_snapshots_cannot_change_cached_execution():
    with stx.use_backend("numpy"):
        query = stx.solve(stx.dense(np.array([[3.0, 1.0], [1.0, 2.0]])), np.ones(2))
        plan = stx.plan(query)
        before = plan(query).copy()
        with pytest.raises(TypeError):
            plan._forms[object()] = None
        with pytest.raises(TypeError):
            plan._choice[object()] = None
        graph = plan._graph
        graph.candidates.clear()
        graph.refusals.clear()
        graph.placeholders.clear()
        graph.residuals.clear()
        for candidate in plan._choice.values():
            candidate.held.clear()
        assert stx.plan(query) is plan
        assert plan._graph.candidates
        assert all(
            candidate.rule is None or candidate.rule in plan.rules_used
            for candidate in plan._choice.values()
        )
        np.testing.assert_array_equal(plan(query), before)
        assert plan.explain()


def test_custom_factor_factory_errors_propagate_once():
    calls = []

    def invalid(operator, rhs):
        calls.append(rhs.shape)
        raise ValueError("custom factory failed")

    with stx.use_backend("numpy"), pytest.raises(ValueError, match="custom factory failed"):
        stx.factor(stx.dense(np.ones((3, 2))), for_queries=invalid)
    assert calls == [(2,)]


def test_explicit_factor_query_adapter_uses_the_selected_space():
    calls = []

    def least_squares(operator, rhs):
        calls.append(rhs.shape)
        return stx.lstsq(operator, rhs)

    a = np.array([[2.0, 0.0], [0.0, 3.0], [1.0, 1.0]])
    with stx.use_backend("numpy"):
        retained = stx.factor(
            stx.dense(a), for_queries=QueryFactory(least_squares, "output_vector")
        )
        answer = stx.compute(stx.lstsq(retained, np.ones(3)))
    assert calls == [(3,)]
    np.testing.assert_allclose(answer, np.linalg.lstsq(a, np.ones(3), rcond=None)[0])


def test_installed_fingerprint_does_not_reread_sources_or_rules(monkeypatch):
    fingerprint = plans._rules_fingerprint(stx.api.default_rules)

    def forbidden(*args, **kwargs):
        raise AssertionError("recomputed immutable installed fingerprint")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(plans, "_dynamic_rules_fingerprint", forbidden)
    assert plans._rules_fingerprint(stx.api.default_rules) == fingerprint


def test_custom_rule_closure_changes_invalidate_fingerprint():
    state = [1]

    def body():
        return state[0]

    rule = replace(next(iter(stx.api.default_rules)), body=body)
    first = plans._rules_fingerprint((rule,))
    state[0] = 2
    assert plans._rules_fingerprint((rule,)) != first


def test_manifests_record_library_and_format_versions(tmp_path):
    with stx.use_backend("numpy"):
        operator = stx.diag(np.ones(2))
        plan = stx.plan(stx.trace(operator))
        stx.serialization.save_plan(plan, tmp_path / "plan.json")
        stx.serialization.save_operator(operator, tmp_path / "operator.npz")
    saved_plan = json.loads((tmp_path / "plan.json").read_text())
    with np.load(tmp_path / "operator.npz") as archive:
        saved_operator = json.loads(archive["manifest"].tobytes())
    for manifest in (saved_plan, saved_operator):
        assert manifest["library_version"] == stx.__version__
    assert saved_plan["version"] == 3
    assert saved_operator["version"] == 2
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({**saved_plan, "version": 2}))
    with pytest.raises(ValueError, match="schema/version"):
        stx.serialization.load_plan(path)

    for version in (1, 2.0, True):
        saved_plan["version"] = version
        saved_operator["version"] = version
        path = tmp_path / "invalid.json"
        path.write_text(json.dumps(saved_plan))
        with pytest.raises(ValueError, match="schema/version"):
            stx.serialization.load_plan(path)
        path = tmp_path / "invalid.npz"
        np.savez(path, manifest=np.frombuffer(json.dumps(saved_operator).encode(), dtype=np.uint8))
        with pytest.raises(ValueError, match="checkpoint version"):
            stx.serialization.load_operator(path, backend="numpy")


def test_optional_domain_modules_are_lazy_and_discoverable():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import structax as stx
names = ('implicit', 'riccati', 'distributions', 'curvature', 'interop')
assert not any('structax.' + name in sys.modules for name in names)
assert all(name in dir(stx) for name in names)
assert callable(stx.implicit.find_root)
assert callable(stx.riccati.solve_continuous_are)
assert stx.distributions.Gaussian
assert callable(stx.curvature.kfac)
assert stx.interop.jax
""",
        ],
        check=True,
    )


def test_root_methods_have_a_single_core_home():
    methods = importlib.import_module("structax.methods")
    for name in stx.methods.__all__:
        value = getattr(stx.methods, name)
        assert inspect.isclass(value) and issubclass(value, methods.Method)
        assert value.__module__ == methods.__name__ and value.__name__ == name
        assert getattr(methods, name) is value


def test_custom_rule_defaults_invalidate_fingerprint():
    def body(value=1, *, scale=1):
        return value * scale

    rule = replace(next(iter(stx.api.default_rules)), body=body)
    first = plans._rules_fingerprint((rule,))
    body.__defaults__ = (2,)
    second = plans._rules_fingerprint((rule,))
    assert first != second
    body.__kwdefaults__["scale"] = 2
    assert plans._rules_fingerprint((rule,)) != second


@pytest.mark.parametrize("network", [False, True], ids=["structured", "tensor-network"])
def test_plan_contract_and_cache_invalidation(network):
    from structax.algebra import TensorNetwork
    from structax.api import Plan, clear_plan_caches
    from structax.operators import Operator
    from structax.planner.goals import GoalGraph
    from structax.rules.core import equivalence

    visited = []

    @equivalence(
        statement="Observe a tensor input during saturation.",
        proof="rfl",
        where=lambda a: len(a.nodes) == 1 and not isinstance(a.nodes[0].value, Operator),
    )
    def observe(operator: TensorNetwork):
        visited.append(operator)
        return ()

    rules = stx.api.default_rules.extend(observe)
    with stx.use_backend("numpy"):
        matrix = np.diag([1.0, 2.0])
        op = (
            stx.tensor_ops.as_operator(matrix, out_axes=(0,), in_axes=(1,))
            if network
            else stx.dense(matrix)
        )
        query = stx.trace(op)
        plan = stx.plan(query, rules=rules)
        assert type(plan) is Plan
        assert isinstance(plan._graph, GoalGraph)
        assert bool(visited) == network
        visits = len(visited)
        assert plan is stx.plan(query, rules=rules)
        assert len(visited) == visits
        with stx.api.record_plans() as recording:
            answer = plan.compile()(query)
        assert answer == 3
        assert recording.plans == (plan,)
        assert recording.calls[0].relied_on == plan.relied_on
        assert recording.calls[0].verified == plan.verified
        assert plan.cost() == recording.calls[0].cost
        assert plan.explain(brief=True)
        assert plan._repr_html_()
        assert all(step.rule in plan.rules_used for step in plan.rewrite_steps)
        assert plan.exact == all(method.exact for method in plan.methods)
        assert plan.telemetry
        clear_plan_caches()
        assert stx.plan(query, rules=rules) is not plan
        assert (len(visited) > visits) == network


def test_contraction_reports_the_promises_its_kernels_check():
    with stx.use_backend("numpy"):
        matrix = stx.tensor_ops.as_operator(np.eye(2), out_axes=(0,), in_axes=(1,))
        op = stx.assume(matrix, stx.hermitian)
        plan = stx.plan(stx.eigvals(op))
        assert ("K", stx.hermitian) in plan.verified
        assert ("K", stx.hermitian) not in plan.relied_on
        unused = stx.plan(stx.trace(op))
        assert unused.verified == unused.relied_on == ()
