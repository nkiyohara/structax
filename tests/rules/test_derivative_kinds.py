"""What the derivative of a stochastic or iterative estimate computes.

Differential rules declare a derivative kind, every rule for an approximate method must
declare a kind other than exact, and plans resolve the kind of each output from its
selected method, through scalar expressions, Auto selections, fusion and reloading.
"""

import re
from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.calculus.derivatives import (
    logdet_pullback,
    sketch_diagonal_pullback,
    sketch_trace_pullback,
    slq_quadrature_pullback,
    trace_pullback,
)
from structax.calculus.named import trace_hutchpp, trace_xtrace
from structax.calculus.tangents import (
    logdet_tangent,
    sketch_trace_tangent,
    slq_quadrature_tangent,
    trace_tangent,
)
from structax.errors import RuleDefinitionError
from structax.generic.named import shared_krylov
from structax.ir import ask
from structax.methods import CG, SLQ, Hutchinson, HutchPP, Method, XDiag, XTrace
from structax.operators import Dense
from structax.queries import LogDet, Trace
from structax.rules import Pullback, pullback, reduction, tangent, variation
from structax.rules.core import DERIVATIVE_KINDS, Rule, unclassified_differentials
from structax.serialization.plans import load_plan, save_plan

jax.config.update("jax_enable_x64", True)

KEY = jax.random.key(0)
MATRIX = jnp.array([[3.0, 0.2, 0.1], [0.2, 4.0, 0.3], [0.1, 0.3, 2.0]])
NO_FORM = stx.Limits(max_dense_entries=0)


def operator(matrix=MATRIX):
    return stx.dense(matrix, stx.positive_definite)


def kinds(queries, **options):
    return tuple(entry.kind for entry in stx.plan(queries, **options).derivative_semantics)


def hvp(f, x, v):
    return jax.jvp(jax.grad(f), (x,), (v,))[1]


def test_installed_differentials_for_approximate_methods_declare_their_kind():
    assert unclassified_differentials(stx.api.default_rules) == ()
    recomposed = stx.rules.Rules.compose(*stx.api.default_rules.providers)
    assert unclassified_differentials(recomposed) == ()
    assert sketch_trace_pullback.derivative_kind == "target"
    assert sketch_trace_tangent.derivative_kind == "target"
    assert sketch_diagonal_pullback.derivative_kind == "target"
    for rule in (slq_quadrature_pullback, slq_quadrature_tangent):
        assert rule.derivative_kind == "approximation" and rule.method is SLQ
    # Jacobi's formula serves exact and SLQ queries; plans resolve each output.
    assert logdet_pullback.derivative_kind == "exact" and logdet_pullback.method is None
    assert all(type(rule.derivative_kind) is str for rule in stx.api.default_rules)


def _body(query, value, cotangent):
    return Pullback({})


@pytest.mark.parametrize(
    "declare",
    [
        lambda kind: pullback(Trace, producers=(trace_hutchpp,), derivative_kind=kind),
        lambda kind: tangent(LogDet, method=SLQ, derivative_kind=kind),
        lambda kind: variation(Trace, method=CG, derivative_kind=kind),
    ],
)
def test_an_approximate_differential_without_a_kind_fails_the_check(declare):
    unclassified = declare("exact")(_body)
    classified = declare("target")(_body)
    assert unclassified_differentials((unclassified, classified, trace_pullback)) == (unclassified,)
    extended = stx.api.default_rules.extend(unclassified)
    assert unclassified_differentials(extended) == (unclassified,)


def test_a_derivative_kind_is_one_plain_string_of_a_differential():
    with pytest.raises(RuleDefinitionError, match="derivative_kind must be one of"):
        pullback(Trace, derivative_kind="biased")(_body)
    with pytest.raises(RuleDefinitionError, match="derivative_kind must be one of"):
        pullback(Trace, derivative_kind=None)(_body)
    with pytest.raises(RuleDefinitionError, match="only a differential rule"):
        Rule(kind="reduction", name="r", statement="", body=_body, derivative_kind="target")
    assert DERIVATIVE_KINDS == ("exact", "approximation", "target", "surrogate")


@pytest.mark.parametrize(
    ("query", "expected", "phrase"),
    [
        (lambda: stx.logdet(operator()), "exact", None),
        (lambda: stx.logdet(operator(), method=SLQ(4), key=KEY), "approximation", "key"),
        (
            lambda: stx.logdet(operator(), method=SLQ(4, inner_method=CG()), key=KEY),
            "surrogate",
            "target up to inner solver tolerance",
        ),
        (
            lambda: stx.logdet(operator(), method=SLQ(4, derivative="logdet"), key=KEY),
            "target",
            "deterministic exact target",
        ),
        (
            lambda: stx.logdet(
                operator(), method=SLQ(4, derivative="logdet", inner_method=CG()), key=KEY
            ),
            "surrogate",
            "target up to inner solver tolerance",
        ),
        (lambda: stx.trace(operator(), method=Hutchinson(4), key=KEY), "approximation", "key"),
        (lambda: stx.diagonal(operator(), method=Hutchinson(4), key=KEY), "approximation", "key"),
        (
            lambda: stx.trace(
                stx.inv(operator()), method=Hutchinson(4, inner_method=CG()), key=KEY
            ),
            "surrogate",
            "target up to inner solver tolerance",
        ),
        (
            lambda: stx.trace(operator(), method=HutchPP(6), key=KEY),
            "target",
            "unbiased stochastic estimate",
        ),
        (
            lambda: stx.trace(operator(), method=XTrace(4), key=KEY),
            "target",
            "unbiased stochastic estimate",
        ),
        (
            lambda: stx.diagonal(operator(), method=XDiag(4), key=KEY),
            "target",
            "unbiased stochastic estimate",
        ),
        (lambda: stx.trace(operator(), method=XTrace(8), key=KEY), "exact", None),
        (
            lambda: stx.solve(operator(), jnp.ones(3), method=CG()),
            "surrogate",
            "tolerance of stx.methods.CG()",
        ),
    ],
)
def test_each_output_reports_what_its_derivative_computes(query, expected, phrase):
    plan = stx.plan(query())
    (entry,) = plan.derivative_semantics
    assert entry.kind == expected and type(entry.kind) is str
    assert entry.order == (None if expected == "exact" else 1)
    text = plan.explain()
    if phrase is None:
        assert "Derivatives" not in text
        return
    section = text.split("\nDerivatives\n")[1]
    assert section.splitlines()[0].endswith(f"  {expected}")
    assert phrase in section
    assert "first derivatives only" in section
    assert ("nonconservative" in section) == (expected in ("target", "surrogate"))
    assert "Derivatives" not in plan.explain(brief=True)
    assert phrase in plan.explain(derivative="reverse").split("Reverse mode")[1]


def test_a_complete_sweep_is_exact_only_when_column_loops_are_allowed():
    query = stx.trace(operator(), method=XTrace(8), key=KEY)
    assert kinds(query) == ("exact",)
    assert kinds(query, limits=stx.Limits(max_column_loops=0)) == ("target",)


def test_scalar_expressions_join_the_kinds_of_their_parts():
    exact = stx.logdet(operator())
    target = stx.logdet(operator(), method=SLQ(4, derivative="logdet"), key=KEY)
    approximation = stx.trace(operator(), method=Hutchinson(4), key=KEY)
    assert kinds(0.5 * target + exact) == ("target",)
    assert kinds(2.0 * approximation + exact) == ("approximation",)
    # Neither the derivative of the estimate nor of the target.
    entry = stx.plan(approximation + target).derivative_semantics[0]
    assert entry.kind == "surrogate"
    assert sorted(kind for _, kind, _ in entry.parts) == ["approximation", "target"]


def test_auto_reports_the_selected_slq_and_its_inner_policy():
    a, b, c = (
        stx.dense(jnp.asarray(m), stx.positive_definite)
        for m in ([[2.0, 0.3], [0.3, 4.0]], [[3.0, 0.5], [0.5, 2.0]], [[3.0, -0.9], [-0.9, 2.0]])
    )
    operator = stx.kron(a, b) + stx.kron(b, c) + stx.kron(c, a)
    plan = stx.plan(
        stx.logdet(operator, method=stx.methods.Auto(num_probes=8), key=KEY), limits=NO_FORM
    )
    assert plan.methods == (SLQ,)
    (entry,) = plan.derivative_semantics
    assert entry.kind == "surrogate"
    ((label, _, _),) = entry.parts
    assert "derivative='logdet'" in label and "inner_method=stx.methods.Auto" in label
    solve = stx.plan(stx.solve(operator, jnp.ones(4), method=stx.methods.Auto()), limits=NO_FORM)
    assert solve.methods == (CG,)
    assert [e.kind for e in solve.derivative_semantics] == ["surrogate"]
    assert kinds(stx.logdet(stx.kron(a, b), method=stx.methods.Auto())) == ("exact",)


def test_fused_and_joint_outputs_keep_their_own_kinds(tmp_path):
    matrix = jnp.asarray(np.diag([1.5, 2.5, 3.5, 4.5]) + 0.1)
    a = stx.dense(matrix, stx.positive_definite)
    queries = (
        stx.solve(a, jnp.ones(4), method=CG()),
        stx.logdet(a, method=SLQ(3, num_steps=2), key=KEY),
    )
    fused = stx.plan(queries, limits=NO_FORM)
    assert shared_krylov in fused.rules_used
    assert [e.kind for e in fused.derivative_semantics] == ["surrogate", "approximation"]

    joint = stx.plan(
        (stx.solve(a, jnp.ones(4)), stx.logdet(a, method=SLQ(3, derivative="logdet"), key=KEY))
    )
    assert [e.kind for e in joint.derivative_semantics] == ["exact", "target"]
    section = joint.explain().split("\nDerivatives\n")[1]
    assert section.startswith("solve(K, y)  exact\n")

    path = tmp_path / "plan.json"
    save_plan(joint, path)
    restored = load_plan(path)
    assert restored.derivative_semantics == joint.derivative_semantics
    assert restored.explain() == joint.explain()


def test_factored_operators_report_the_estimator_of_each_query():
    factored = stx.factor(operator(), for_queries=(stx.solve, stx.logdet))
    assert kinds(stx.logdet(factored)) == ("exact",)
    estimate = stx.logdet(factored, method=SLQ(4, derivative="logdet"), key=KEY)
    assert kinds(estimate) == ("target",)


def test_first_derivatives_of_every_kind_stay_available_under_vmap_and_jit():
    def estimate(matrix, method):
        return stx.compute(stx.logdet(operator(matrix), method=method, key=KEY))

    stack = jnp.stack([MATRIX, MATRIX + jnp.eye(3)])
    for method in (SLQ(4), SLQ(4, derivative="logdet"), SLQ(4, inner_method=CG(rtol=1e-12))):
        gradients = jax.jit(jax.vmap(jax.grad(lambda m, method=method: estimate(m, method))))(stack)
        for matrix, gradient in zip(stack, gradients, strict=True):
            np.testing.assert_allclose(
                gradient, jax.grad(estimate)(matrix, method), rtol=1e-8, atol=1e-12
            )
    exact = jax.grad(estimate)(MATRIX, SLQ(4, derivative="logdet"))
    np.testing.assert_allclose(exact, jnp.linalg.inv(MATRIX).T, rtol=1e-12)


def test_the_square_of_a_target_estimate_has_a_nonconservative_gradient():
    """0.5 * SLQ(K, derivative="logdet")**2 is differentiable but has no potential."""
    key = jax.random.key(4)

    def logdet(theta, derivative):
        a = jnp.array([[2.0 + theta[0], theta[1]], [theta[1], 3.0]])
        method = SLQ(1, num_steps=1, derivative=derivative)
        return stx.logdet(stx.dense(a, stx.positive_definite), method=method, key=key)

    def gradient(derivative):
        return jax.grad(lambda t: 0.5 * stx.compute(logdet(t, derivative)) ** 2)

    def curl(derivative, theta, h=1e-5):
        g = gradient(derivative)
        e1, e2 = jnp.array([h, 0.0]), jnp.array([0.0, h])
        return ((g(theta + e2) - g(theta - e2))[0] - (g(theta + e1) - g(theta - e1))[1]) / (2 * h)

    theta = jnp.array([0.3, 0.4])
    plan = stx.plan(logdet(theta, "logdet"))
    (entry,) = plan.derivative_semantics
    assert entry.kind == "target" and entry.order == 1
    text = plan.explain()
    assert "deterministic exact target" in text
    assert "nonconservative" in text and "affine consumer" in text
    assert "0.5 * logdet(K, method=stx.methods.SLQ(..., derivative='logdet'))**2" in text

    # First order is not refused: the chain rule multiplies Jacobi's gradient by the estimate.
    estimate = stx.compute(logdet(theta, "logdet"))
    a = jnp.array([[2.3, 0.4], [0.4, 3.0]])
    jacobi = jnp.linalg.inv(a)
    expected = estimate * jnp.array([jacobi[0, 0], 2 * jacobi[0, 1]])
    np.testing.assert_allclose(gradient("logdet")(theta), expected, rtol=1e-10)
    assert abs(curl("logdet", theta)) > 0.1
    # The fixed-key quadrature differentiates the returned estimate, a potential field.
    (fixed,) = stx.plan(logdet(theta, "quadrature")).derivative_semantics
    assert fixed.kind == "approximation"
    assert abs(curl("quadrature", theta)) < 1e-6


@reduction(LogDet, guarantee="numerical")
def estimated_logdet(a: Dense, key):
    """log det A by one SLQ probe of one Lanczos step."""
    return ask(stx.logdet(a, method=SLQ(1, num_steps=1), key=key))


@tangent(LogDet, specializes=logdet_tangent, derivative_kind="surrogate")
def rough_logdet_tangent(query, value, direction):
    """Jacobi's formula, declared as a surrogate."""
    return logdet_tangent.body(query, value, direction)


@dataclass(frozen=True)
class Direct(Method):
    """An exact method, to show that SLQ samples Jacobi's trace whatever its inner method."""

    exact: ClassVar[bool] = True


def test_an_unnamed_query_reading_a_selected_estimator_is_not_exact():
    rules = stx.api.default_rules.without("cholesky").extend(estimated_logdet)

    def query(matrix):
        return stx.logdet(operator(matrix), key=KEY)

    plan = stx.plan(query(MATRIX), rules=rules)
    assert estimated_logdet in plan.rules_used
    (entry,) = plan.derivative_semantics
    assert entry.kind == "surrogate"
    sources = [source for source, _, _ in entry.parts]
    assert "estimated_logdet" in sources
    assert "stx.methods.SLQ(num_probes=1, num_steps=1)" in sources
    assert "first derivatives only" in plan.explain()
    pattern = r"second derivatives of logdet\(K\) .*'surrogate'.*stx\.methods\.SLQ\(num_probes=1"
    for mode in ("hvp", "hessian"):
        with pytest.raises(stx.Unsupported, match=pattern):
            plan.cost(derivative=mode)

    def f(matrix):
        return 0.5 * stx.compute(query(matrix), rules=rules) ** 2

    assert jnp.all(jnp.isfinite(jax.grad(f)(MATRIX)))
    with pytest.raises(stx.Unsupported, match=pattern):
        hvp(f, MATRIX, jnp.eye(3))
    # Without the estimator below it the same query keeps its second derivatives.
    assert kinds(query(MATRIX)) == ("exact",)


def test_a_selected_surrogate_tangent_makes_its_output_a_surrogate():
    rules = stx.api.default_rules.extend(rough_logdet_tangent)
    query = stx.logdet(operator(), key=KEY)
    plan = stx.plan(query, rules=rules)
    (entry,) = plan.derivative_semantics
    assert entry.kind == "surrogate"
    with pytest.raises(stx.Unsupported, match=r"logdet\(K\) .*'surrogate'"):
        plan.cost(derivative="hvp")

    def f(matrix):
        return stx.compute(stx.logdet(operator(matrix), key=KEY), rules=rules)

    with pytest.raises(stx.Unsupported, match=r"logdet\(K\) .*'surrogate'"):
        hvp(f, MATRIX, jnp.eye(3))


def test_slq_samples_jacobis_trace_with_any_inner_method():
    method = SLQ(4, derivative="logdet", inner_method=Direct())
    query = stx.logdet(operator(), method=method, key=KEY)
    plan = stx.plan(query)
    (entry,) = plan.derivative_semantics
    assert entry.kind == "surrogate"
    assert "sampled" in plan.explain().split("\nDerivatives\n")[1]
    pattern = rf"'surrogate'.*{re.escape(method.describe())}"
    for mode in ("hvp", "hessian"):
        with pytest.raises(stx.Unsupported, match=pattern):
            plan.cost(derivative=mode)
        with pytest.raises(stx.Unsupported, match=pattern):
            plan.explain(derivative=mode)


def _fused(matrix, limits=NO_FORM):
    a = stx.dense(matrix, stx.positive_definite)
    return stx.compute(
        (stx.solve(a, jnp.ones(3), method=CG()), stx.logdet(a, method=SLQ(3), key=KEY)),
        limits=limits,
    )


def test_a_fused_plan_names_the_estimator_of_the_differentiated_output():
    def solved(matrix):
        return jnp.sum(_fused(matrix)[0])

    def estimated(matrix):
        return _fused(matrix)[1]

    direction = jnp.eye(3)
    with pytest.raises(stx.Unsupported) as refused:
        hvp(estimated, MATRIX, direction)
    message = str(refused.value)
    assert re.search(
        r"second derivatives of logdet\(K, .*'approximation'.*stx\.methods\.SLQ", message
    )
    assert "solve" not in message and "CG" not in message
    with pytest.raises(stx.Unsupported) as refused:
        hvp(solved, MATRIX, direction)
    assert "second derivatives of solve" in str(refused.value)
    assert "SLQ" not in str(refused.value)

    # Reverse over forward cannot see which output is differentiated: every one is named.
    with pytest.raises(stx.Unsupported) as refused:
        jax.grad(lambda m: jax.jvp(estimated, (m,), (direction,))[1])(MATRIX)
    message = str(refused.value)
    assert (
        "solve" in message and "stx.methods.SLQ" in message and "their first derivatives" in message
    )


def test_reverse_over_forward_through_an_exact_sibling_does_not_blame_an_estimator():
    def solved(matrix):
        a = stx.dense(matrix, stx.positive_definite)
        method = SLQ(4, derivative="logdet")
        x, _ = stx.compute((stx.solve(a, jnp.ones(3)), stx.logdet(a, method=method, key=KEY)))
        return jnp.sum(x**2)

    direction = jnp.eye(3)
    with pytest.raises(stx.Unsupported, match="require a scalar mixed variation"):
        jax.grad(lambda m: jax.jvp(solved, (m,), (direction,))[1])(MATRIX)
    # Forward over reverse differentiates the exact output alone.
    assert jnp.all(jnp.isfinite(hvp(solved, MATRIX, direction)))


@pytest.mark.torch
def test_a_torch_double_backward_names_the_estimator_it_differentiates():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        x = torch.tensor(np.asarray(MATRIX), requires_grad=True)
        a = stx.dense(x, stx.positive_definite)
        _, value = stx.compute(
            (
                stx.solve(a, torch.ones(3, dtype=x.dtype), method=CG()),
                stx.logdet(a, method=SLQ(3), key=torch.tensor(0)),
            ),
            limits=NO_FORM,
        )
        (g,) = torch.autograd.grad(value, x, create_graph=True)
        with pytest.raises(stx.Unsupported) as refused:
            torch.autograd.grad(g.sum(), x)
    message = str(refused.value)
    assert re.search(
        r"second derivatives of logdet\(K, .*'approximation'.*stx\.methods\.SLQ", message
    )
    assert "solve" not in message and "CG" not in message


@dataclass(frozen=True)
class Draw(Method):
    """A provider's method without its own derivative report."""


@reduction(Trace, method=Draw)
def draw_trace(a: Dense, method: Draw):
    """A draw that here returns the trace itself."""
    return ask(stx.trace(a))


@pullback(
    Trace, producers=(draw_trace,), specializes=trace_pullback, derivative_kind="approximation"
)
def draw_pullback(query, value, cotangent):
    """The derivative of the returned draw."""
    return trace_pullback.body(query, value, cotangent)


@tangent(Trace, producers=(draw_trace,), specializes=trace_tangent, derivative_kind="approximation")
def draw_tangent(query, value, d):
    """The derivative of the returned draw."""
    return trace_tangent.body(query, value, d)


def test_a_provider_method_keeps_the_kind_its_rules_declare():
    rules = stx.api.default_rules.extend(draw_trace, draw_pullback, draw_tangent)
    query = stx.trace(operator(), method=Draw())
    plan = stx.plan(query, rules=rules)
    assert draw_trace in plan.rules_used
    assert unclassified_differentials(rules) == ()
    (entry,) = plan.derivative_semantics
    assert entry.kind == "approximation"
    with pytest.raises(stx.Unsupported, match=r"'approximation'.*Draw"):
        plan.cost(derivative="hvp")

    def f(matrix):
        return stx.compute(stx.trace(operator(matrix), method=Draw()), rules=rules)

    np.testing.assert_allclose(jax.grad(f)(MATRIX), jnp.eye(3))
    # Without a declaration the same method fails closed.
    unclassified = stx.api.default_rules.extend(draw_trace)
    assert kinds(query, rules=unclassified) == ("surrogate",)


@pullback(Trace, producers=(trace_xtrace,), specializes=trace_pullback, derivative_kind="target")
def coarse_sketch_pullback(query, value, cotangent, *, held):
    """A provider's held sketch derivative, declared as a target."""
    return sketch_trace_pullback.body(query, value, cotangent, held=held)


def test_a_complete_sweep_does_not_make_another_sketch_rule_exact():
    query = stx.trace(operator(), method=XTrace(8), key=KEY)
    assert kinds(query) == ("exact",)
    rules = stx.api.default_rules.without("sketch_trace_pullback").extend(coarse_sketch_pullback)
    plan = stx.plan(query, rules=rules)
    (entry,) = plan.derivative_semantics
    assert entry.kind == "target"
    gradient = jax.grad(
        lambda m: stx.compute(stx.trace(operator(m), method=XTrace(8), key=KEY), rules=rules)
    )(MATRIX)
    np.testing.assert_allclose(gradient, jnp.eye(3), atol=1e-12)
    with pytest.raises(stx.Unsupported, match=r"'target'.*stx\.methods\.XTrace\(num_probes=8\)"):
        plan.cost(derivative="hvp")


@pytest.mark.parametrize("guarantee", ["numeric", "bogus", 1])
def test_invalid_guarantees_fail_when_declaring_a_rule(guarantee):
    with pytest.raises(RuleDefinitionError, match="guarantee"):
        tangent(Trace, guarantee=guarantee)(_body)


def test_a_methodless_numerical_fusion_limits_both_derivatives():
    from structax.generic.closure import logabsdet_leaf, slogdet_leaf

    def paired(queries, identify):
        signed, magnitude = queries
        if identify(signed.operator) == identify(magnitude.operator):
            yield signed.operator, queries

    @stx.rules.fusion(paired, guarantee="numerical")
    def estimated_pair(a, queries):
        phase, magnitude = slogdet_leaf.body(a)
        return (phase, magnitude), magnitude

    a = stx.diag(np.array([-2.0, 3.0]))
    rules = stx.rules.Rules((slogdet_leaf, logabsdet_leaf, estimated_pair))
    plan = stx.plan((stx.slogdet(a), stx.logabsdet(a)), rules=rules)
    assert plan.rules_used == (estimated_pair,)
    assert [s.kind for s in plan.derivative_semantics] == ["surrogate", "surrogate"]
    assert all(s.order == 1 and "estimated_pair" in s.describe() for s in plan.derivative_semantics)


def test_fused_hutchinson_projections_keep_the_fixed_key_derivative():
    a = operator()
    options = dict(method=Hutchinson(4), key=KEY)
    plan = stx.plan((stx.trace(a, **options), stx.diagonal(a, **options)))
    assert any(r.name == "shared_probes" for r in plan.rules_used)
    assert [s.kind for s in plan.derivative_semantics] == ["approximation", "approximation"]


def test_fused_slq_projections_keep_the_fixed_key_derivative():
    a = operator()
    options = dict(method=SLQ(4, num_steps=2), key=KEY)
    plan = stx.plan((stx.logdet(a, **options), stx.slogdet(a, **options)), limits=NO_FORM)
    assert any(r.name == "shared_lanczos" for r in plan.rules_used)
    assert [s.kind for s in plan.derivative_semantics] == ["approximation", "approximation"]


def test_metric_eigenvalues_inherit_exact_eigenpairs():
    plan = stx.plan(stx.eigvals(operator(), metric=operator(jnp.eye(3))))
    assert any(r.name == "metric_eigenvalues" for r in plan.rules_used)
    assert plan.exact
    assert [s.kind for s in plan.derivative_semantics] == ["exact"]


def test_exact_methods_do_not_hide_a_numerical_fusion():
    from structax import kernels
    from structax.queries import DiagonalEntries

    @reduction(Trace, method=Direct)
    def direct_trace(a: Dense, method: Direct):
        return kernels.sum(kernels.diagonal(a.matrix))

    @reduction(DiagonalEntries, method=Direct)
    def direct_diagonal(a: Dense, method: Direct):
        return kernels.diagonal(a.matrix)

    def paired(queries, identify):
        trace, diagonal = queries
        if identify(trace.operator) == identify(diagonal.operator):
            yield trace.operator, queries

    @stx.rules.fusion(paired, guarantee="numerical")
    def estimated_diagonal(a, queries):
        diagonal = kernels.diagonal(a.matrix)
        return kernels.sum(diagonal), diagonal

    a = operator()
    rules = stx.rules.Rules((direct_trace, direct_diagonal, estimated_diagonal))
    plan = stx.plan((stx.trace(a, method=Direct()), stx.diagonal(a, method=Direct())), rules=rules)
    assert plan.rules_used == (estimated_diagonal,)
    assert not plan.exact
    assert [(s.kind, s.order) for s in plan.derivative_semantics] == [("surrogate", 1)] * 2


def test_fused_complete_sketch_sweeps_keep_their_exact_derivatives():
    a = operator(jnp.eye(6))
    queries = (stx.trace(a, method=XTrace(16), key=KEY), stx.diagonal(a, method=XDiag(16), key=KEY))
    plan = stx.plan(queries)
    assert any(r.name == "shared_probes" for r in plan.rules_used)
    assert [(s.kind, s.order) for s in plan.derivative_semantics] == [("exact", None)] * 2
