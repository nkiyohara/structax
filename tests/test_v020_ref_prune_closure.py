"""Audit runtime-equivalent magnitude projections while retaining planner fast paths."""

from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    array = (
        pytest.importorskip("torch").as_tensor
        if name == "torch"
        else jnp.asarray
        if name == "jax"
        else np.asarray
    )
    with sx.use_backend(name):
        yield name, array


def _names(plan):
    return {rule.name for rule in plan.rules_used}


def _flops(plan):
    cost = plan.cost()
    return int(cost.factor.flops + cost.checks.flops + sum(w.flops for w in cost.queries.values()))


def _audit_leaf_projection(query):
    # The direct rule remains necessary for shared-goal selection budgets, even
    # though the generic projection has the same runtime instructions and cost.
    direct = sx.plan(
        query, rules=sx.rules.default_rules.without("logabsdet_unitary"), limits=sx.Limits(form=0)
    )
    projected = sx.plan(
        query,
        rules=sx.rules.default_rules.without("logabsdet_leaf", "logabsdet_unitary"),
        limits=sx.Limits(form=0),
    )
    assert "logabsdet_leaf" in _names(direct)
    assert {"logabsdet_from_slogdet", "slogdet_leaf"} <= _names(projected)

    def operations(plan):
        return Counter(
            (i.op, tuple((tuple(map(int, v.shape)), str(v.dtype)) for v in i.outputs))
            for i in plan.program.body
        )

    assert operations(direct) == operations(projected)
    assert _flops(direct) == _flops(projected)
    expected, answer = direct(query), projected(query)
    np.testing.assert_equal(np.asarray(answer.value), np.asarray(expected.value))
    np.testing.assert_array_equal(answer.status, expected.status)
    return projected, answer


def _oriented(a, orientation):
    return {"plain": a, "transpose": a.T, "adjoint": a.H, "conjugate": a.H.T}[orientation]


def _leaf(values, kind):
    return sx.diag(values) if kind == "diagonal" else sx.triangular(values, unit=kind == "unit")


@pytest.mark.parametrize("kind", ["diagonal", "triangular", "unit"])
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("edge", [2.0, 0.0, np.inf, np.nan])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_leaf_magnitude_projection(backend, kind, complex_, edge, orientation):
    _, array = backend
    entries = np.array([edge, -3.0], dtype=np.complex128 if complex_ else np.float64)
    if complex_:
        entries[1] += 0.5j
    matrix = np.diag(entries)
    if kind != "diagonal":
        matrix[1, 0] = 0.25
    a = _oriented(_leaf(array(entries if kind == "diagonal" else matrix), kind), orientation)
    query = sx.logabsdet(a)
    plan, answer = _audit_leaf_projection(query)
    ops = [i.op for i in plan.program.body]
    assert not {"prod", "div", "permutation_sign", "matmul", "slogdet"} & set(ops)
    if kind != "unit":
        assert ops.count("abs") == ops.count("log") == ops.count("sum") == 1
    else:
        assert not {"abs", "log", "sum", "diagonal"} & set(ops)
        np.fill_diagonal(matrix, 1)
    if not complex_:
        assert all(v.dtype.kind != "c" for i in plan.program.body for v in i.outputs)
    if kind != "unit" and (not np.isfinite(edge) or edge == 0):
        assert answer.status == sx.Status.UNRESOLVED
        assert np.isnan(np.asarray(answer.value))
    else:
        assert answer.status == sx.Status.OK
        np.testing.assert_allclose(answer.value, np.linalg.slogdet(matrix)[1], atol=1e-12)
    signed = sx.compute(sx.slogdet(a), limits=sx.Limits(form=0))
    np.testing.assert_equal(np.asarray(answer.value), np.asarray(signed.value[1]))
    np.testing.assert_array_equal(answer.status, signed.status)


@pytest.mark.parametrize("indices", [[1, 0], [0, 0], [0, 2], [-1, 0], []])
def test_permutation_phase_is_dead_but_bijection_checks_survive(backend, indices):
    _, array = backend
    a = sx.permutation(array(np.array(indices, dtype=np.int32)))
    query = sx.logabsdet(a)
    plan, answer = _audit_leaf_projection(query)
    assert "permutation_sign" not in {i.op for i in plan.program.body}
    if indices in ([1, 0], []):
        assert answer.status == sx.Status.OK and answer.value == 0
    else:
        assert answer.status == sx.Status.VIOLATED and np.isnan(np.asarray(answer.value))


@pytest.mark.parametrize("n", [0, 3])
def test_identity_generic_projection_has_no_phase_or_diagonal_work(backend, n):
    query = sx.logabsdet(sx.identity(n))
    plan, answer = _audit_leaf_projection(query)
    assert not {"prod", "div", "diagonal", "ones"} & {i.op for i in plan.program.body}
    assert answer.ok and answer.value == 0


@pytest.mark.parametrize("kind", ["diagonal", "triangular", "unit"])
@pytest.mark.parametrize("complex_", [False, True])
def test_leaf_derivatives_after_projection(backend, kind, complex_):
    name, array = backend
    entries = np.array([2.0, -3.0])
    direction = np.array([0.2, 0.4])
    if complex_:
        entries = entries + np.array([0.3j, -0.2j])
        direction = direction + np.array([0.1j, 0.3j])
    if kind != "diagonal":
        entries = np.diag(entries) + np.array([[0, 0], [0.4, 0]])
        direction = np.diag(direction) + np.array([[0, 0], [0.2, 0]])

    def value(x):
        return sx.compute(
            sx.logabsdet(_leaf(x, kind).H),
            rules=sx.rules.default_rules.without("logabsdet_leaf"),
            limits=sx.Limits(form=0),
        ).value

    def reference(x):
        matrix = np.diag(x) if kind == "diagonal" else np.tril(x).copy()
        if kind == "unit":
            np.fill_diagonal(matrix, 1)
        return np.linalg.slogdet(matrix)[1]

    step = 1e-5
    expected = (reference(entries + step * direction) - reference(entries - step * direction)) / (
        2 * step
    )
    point, tangent = array(entries), array(direction)
    if name == "jax":
        _, actual = jax.jvp(value, (point,), (tangent,))
        gradient = jax.grad(value)(point)
        np.testing.assert_allclose(jnp.real(jnp.sum(gradient * tangent)), expected, atol=1e-9)
        np.testing.assert_allclose(jax.jit(value)(point), reference(entries), atol=1e-12)
    elif name == "torch":
        torch = pytest.importorskip("torch")
        point.requires_grad_()
        _, actual = torch.func.jvp(value, (point,), (tangent,))
        actual = actual.detach()
        (gradient,) = torch.autograd.grad(value(point), point)
        np.testing.assert_allclose(
            torch.real(torch.sum(gradient.conj() * tangent)).detach(), expected, atol=1e-9
        )
    else:
        actual = (value(point + step * tangent) - value(point - step * tangent)) / (2 * step)
    np.testing.assert_allclose(actual, expected, atol=1e-9)


@pytest.mark.parametrize("kind", ["product", "kron", "blocks"])
def test_magnitude_composition_preserves_unitary_shortcuts(backend, kind):
    _, array = backend
    q = sx.dense(array(np.array([[0.0, -1.0], [1.0, 0.0]])), sx.unitary)
    d = sx.diag(array(np.array([2.0, 3.0])))
    a = {
        "product": lambda: q @ d,
        "kron": lambda: sx.kron(q, d),
        "blocks": lambda: sx.block_diag(q, d),
    }[kind]()
    rule = "logabsdet_product" if kind == "product" else "logabsdet_kron"
    query = sx.logabsdet(a)
    plan = sx.plan(query, limits=sx.Limits(form=0))
    assert {rule, "logabsdet_unitary"} <= _names(plan)
    assert plan(query).ok
    np.testing.assert_allclose(plan(query).value, (2 if kind == "kron" else 1) * np.log(6))
    with pytest.raises(sx.PlanningError):
        sx.plan(query, rules=sx.rules.default_rules.without(rule), limits=sx.Limits(form=0))


def test_inverse_magnitude_avoids_live_phase_checks(backend):
    _, array = backend
    query = sx.logabsdet(sx.inv(sx.diag(array(np.array([2.0, -3.0])))))
    direct = sx.plan(query, limits=sx.Limits(form=0))
    generic = sx.plan(
        query, rules=sx.rules.default_rules.without("logabsdet_inverse"), limits=sx.Limits(form=0)
    )
    assert "logabsdet_inverse" in _names(direct)
    assert _flops(direct) < _flops(generic)
    assert "prod" not in {i.op for i in direct.program.body}
    assert "prod" in {i.op for i in generic.program.body}
    np.testing.assert_allclose(direct(query).value, generic(query).value)


@pytest.mark.parametrize("orthonormal", [False, True])
def test_unitary_magnitude_stays_constant(backend, orthonormal):
    _, array = backend
    data = array(np.array([[0.0, -1.0], [1.0, 0.0]]))
    a = sx.orthonormal(data) if orthonormal else sx.dense(data, sx.unitary)
    query = sx.logabsdet(a)
    plan = sx.plan(query, limits=sx.Limits(form=0))
    assert "logabsdet_unitary" in _names(plan)
    assert not {"matmul", "slogdet", "qr", "cholesky"} & {i.op for i in plan.program.body}
    assert plan(query).ok and plan(query).value == 0


def test_congruence_and_positive_logdet_keep_specialized_paths(backend):
    _, array = backend
    x = sx.triangular(array(np.array([[1.0, 0.0], [0.2, 2.0]])))
    d = sx.diag(array(np.array([2.0, 3.0])))
    query = sx.logabsdet(x @ d @ x.H)
    plan = sx.plan(query, limits=sx.Limits(form=0))
    assert "logabsdet_congruent" in _names(plan)
    np.testing.assert_allclose(plan(query).value, np.log(24))
    for lower, status in [(4.0, sx.Status.OK), (-4.0, sx.Status.VIOLATED)]:
        matrix = np.array([[3.0, 0.2], [0.2, lower]])
        query = sx.logdet(sx.dense(array(matrix), sx.positive_definite))
        plan = sx.plan(query)
        assert {"logdet_congruent", "cholesky"} <= _names(plan)
        answer = plan(query)
        assert answer.status == status
        if status == sx.Status.OK:
            np.testing.assert_allclose(answer.value, np.linalg.slogdet(matrix)[1], atol=1e-12)


@pytest.mark.parametrize("kind", ["sum", "kron", "product"])
@pytest.mark.parametrize("complex_", [False, True])
def test_cheaper_trace_contractions_remain(backend, kind, complex_):
    _, array = backend
    left = np.array([[3.0, 1.0], [0.5, 4.0]])
    right = np.array([[2.0, 0.3], [1.0, 2.0]])
    if complex_:
        left = left + 0.2j
        right = right - 0.3j
    a, b = sx.dense(array(left)), sx.dense(array(right))
    if kind == "sum":
        operator, matrix, rule = a + b, left + right, "trace_sum"
    elif kind == "kron":
        operator, matrix, rule = sx.kron(a, b), np.kron(left, right), "trace_kron"
    else:
        operator, matrix, rule = a @ b, left @ right, "trace_of_stored_product"
    query = sx.trace(operator)
    plan = sx.plan(query, limits=sx.Limits(form=0))
    assert rule in _names(plan)
    assert not {"kron", "matmul", "map"} & {i.op for i in plan.program.body}
    assert plan(query).ok
    np.testing.assert_allclose(plan(query).value, np.trace(matrix), atol=1e-12)


def test_leaf_rule_preserves_shared_goal_selection_budget():
    rng = np.random.default_rng(892)
    n, rank = 30, 6
    diagonal = rng.uniform(1, 2, n)
    factors = rng.normal(size=(n, rank)) / np.sqrt(n)
    rhs = rng.normal(size=n)
    a = sum(
        (sx.low_rank(factors[:, i : i + 1]) for i in range(rank)),
        sx.diag(diagonal, sx.positive_definite),
    )
    queries = sx.solve(a, rhs), sx.logdet(a)
    # Removing the leaf rule makes this query exceed the default selection budget.
    plan = sx.plan(queries)
    assert "logabsdet_leaf" in _names(plan)
    solution, magnitude = plan(queries)
    assert solution.ok and magnitude.ok
    matrix = np.diag(diagonal) + factors @ factors.T
    np.testing.assert_allclose(solution.value, np.linalg.solve(matrix, rhs), atol=1e-12)
    np.testing.assert_allclose(magnitude.value, np.linalg.slogdet(matrix)[1], atol=1e-12)
