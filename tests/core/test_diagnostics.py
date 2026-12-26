"""Concrete structure suggestions never create operator promises."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify
from scipy.linalg import circulant, toeplitz
from support.arrays import to_host_array

import structax as stx
from structax import checks
from structax.api import worst_status
from structax.backends import register_kinds, use_backend
from structax.fields import PyTreeNode, static
from structax.queries import cond, rcond
from structax.result import Diagnostics, Result, Status
from structax.serialization.plans import (
    load_or_save_plan,
    load_plan,
    plan_cache_key,
    save_plan,
)


def test_diagonal_properties_suggestions_and_display():
    report = stx.api.suggest_structure(np.diag([2.0, 3.0, 5.0]))
    assert report.shape == (3, 3) and report.dtype == np.dtype("float64")
    assert report.symmetric and report.hermitian and report.positive_definite
    assert report.diagonal and report.triangular == "lower"
    assert not report.toeplitz and not report.circulant and not report.unitary
    assert (report.lower_bandwidth, report.upper_bandwidth) == (0, 0)
    assert report.density == 1 / 3
    assert report.suggestions[0] == "stx.diag(..., stx.positive_definite)"
    assert "density=33.3%" in repr(report)
    assert "check before promising" in str(report)
    assert "stx.dense(..., stx.positive_definite)" in str(report)


def test_tridiagonal_toeplitz_and_banded_spd():
    matrix = toeplitz([3.0, -1.0, 0.0, 0.0, 0.0])
    report = stx.api.suggest_structure(matrix)
    assert report.toeplitz and not report.circulant
    assert report.positive_definite and report.triangular is None
    assert (report.lower_bandwidth, report.upper_bandwidth) == (1, 1)
    assert "stx.toeplitz(..., stx.positive_definite)" in report.suggestions
    assert "stx.banded(..., ..., stx.positive_definite)" in report.suggestions
    matrix[2, 2] = 4
    banded = stx.api.suggest_structure(matrix)
    assert banded.positive_definite and not banded.toeplitz


@pytest.mark.parametrize("column", [[1.0, 2.0, 3.0], [1j, 2.0, 3 - 1j]])
def test_circulant_real_and_complex(column):
    report = stx.api.suggest_structure(circulant(column))
    assert report.circulant and report.toeplitz
    assert report.suggestions[0] == "stx.circulant(...)"


def test_triangular_sparse_and_general_dense():
    lower = np.tril(np.arange(1.0, 17.0).reshape(4, 4))
    for matrix, side in ((lower, "lower"), (lower.T, "upper")):
        report = stx.api.suggest_structure(matrix)
        assert report.triangular == side and report.positive_definite is None
        assert f"stx.triangular(..., lower={side == 'lower'})" in report.suggestions
    sparse = np.zeros((10, 10))
    sparse[2, 8], sparse[9, 1] = 2, -3
    report = stx.api.suggest_structure(sparse)
    assert report.density == 0.02
    assert any("stx.sparsity.static_sparse(" in snippet for snippet in report.suggestions)
    assert (report.lower_bandwidth, report.upper_bandwidth) == (8, 6)
    general = stx.api.suggest_structure(np.array([[1.0, 2, 4], [3, 5, 7]]))
    assert not general.symmetric and not general.hermitian and not general.unitary
    assert general.positive_definite is None and not general.toeplitz
    assert general.suggestions == ("stx.dense(...)",)


def test_unitary_and_complex_hermitian_indefinite():
    matrix = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    report = stx.api.suggest_structure(matrix)
    assert report.unitary and report.symmetric and not report.hermitian
    assert report.positive_definite is None
    assert "stx.dense(..., stx.properties.unitary)" in report.suggestions
    report = stx.api.suggest_structure(np.array([[1, 2j], [-2j, -1]]))
    assert report.hermitian and not report.symmetric
    assert report.positive_definite is False
    assert "stx.dense(..., stx.hermitian)" in report.suggestions


def test_tolerance_scale_empty_and_large_matrices():
    matrix = np.array([[2.0, 1e-10], [0, 3.0]])
    assert stx.api.suggest_structure(matrix).diagonal
    assert not stx.api.suggest_structure(matrix, rtol=0).diagonal
    assert stx.api.suggest_structure(matrix * 1e-100).diagonal
    empty = stx.api.suggest_structure(np.zeros((0, 3)))
    assert empty.density == 0 and empty.positive_definite is None
    assert stx.api.suggest_structure(np.eye(513)).positive_definite is None


@pytest.mark.torch
def test_jax_and_torch_arrays_are_concrete_and_not_modified():
    array = jnp.diag(jnp.array([2.0, 3.0]))
    assert stx.api.suggest_structure(array).positive_definite
    torch = pytest.importorskip("torch")
    array = torch.tensor([[2.0, 1j], [-1j, 3.0]], requires_grad=True)
    before = array.detach().clone()
    assert stx.api.suggest_structure(array.conj()).positive_definite
    torch.testing.assert_close(array, before)


def test_invalid_inputs_and_tracers_fail_clearly():
    with pytest.raises(TypeError, match="concrete array"):
        jax.jit(lambda x: stx.api.suggest_structure(x).density)(jnp.eye(2))
    for matrix in (np.ones(3), np.ones((2, 2, 2))):
        with pytest.raises(ValueError, match="two-dimensional"):
            stx.api.suggest_structure(matrix)
    with pytest.raises(TypeError, match="numeric"):
        stx.api.suggest_structure(np.array([["x"]]))
    with pytest.raises(ValueError, match="finite entries"):
        stx.api.suggest_structure(np.array([[np.nan]]))
    for tolerance in (-1, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="rtol"):
            stx.api.suggest_structure(np.eye(2), rtol=tolerance)


RULES = stx.api.default_rules


def test_diagnostics_defaults_and_static_origin():
    assert repr(Diagnostics()) == "Diagnostics()"
    d = Diagnostics(residual_norm=np.array(2.0), rhs_norm=np.array(3.0), origin="solve/guard")
    assert "residual_norm=2" in repr(d)
    assert "rhs_norm=3" in repr(d)
    assert "origin='solve/guard'" in repr(d)
    leaves, tree = jax.tree.flatten(d)
    assert all(value != "solve/guard" for value in leaves if isinstance(value, str))
    assert tree.unflatten(leaves).origin == "solve/guard"


def test_implicit_uses_unified_diagnostics():
    from structax import implicit

    assert not hasattr(implicit, "_RootDiagnostics")
    result = implicit.find_root.results(lambda x: x - 2, jnp.array([0.0]))
    assert type(result.diagnostics) is Diagnostics
    assert float(result.diagnostics.residual_norm) < 1e-10


@pytest.mark.parametrize("norm", [None, 4.0])
def test_residual_metrics_reuse_reductions(backend, monkeypatch, norm):
    array = backend.array
    calls = []
    original = checks._accuracy._lengths

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(checks._accuracy, "_lengths", counted)
    b = array(np.array([[3.0, 2.0], [4.0, -1.0]]))
    ax = array(np.array([[2.0, 1.0], [4.0, -3.0]]))
    x = array(np.array([[1.0, 1.0], [2.0, 3.0]]))
    error, residual, rhs = checks.backward_error_metrics(ax, x, b, norm)
    assert len(calls) == 1
    expected_residual = np.linalg.norm(to_host_array(b) - to_host_array(ax), axis=0)
    expected_rhs = np.linalg.norm(to_host_array(b), axis=0)
    bound = (
        np.linalg.norm(to_host_array(ax), axis=0)
        if norm is None
        else norm * np.linalg.norm(to_host_array(x), axis=0)
    )
    np.testing.assert_allclose(to_host_array(error), expected_residual / (bound + expected_rhs))
    np.testing.assert_allclose(to_host_array(residual), expected_residual)
    np.testing.assert_allclose(to_host_array(rhs), expected_rhs)


@pytest.mark.parametrize("scale", [1e-250, 1e250])
def test_residual_metrics_scaled(scale):
    with use_backend("numpy"):
        b = np.array([3.0, 4.0]) * scale
        ax = b * 0.5
        error, residual, rhs = checks.backward_error_metrics(ax, np.ones(2), b, None)
        assert error == pytest.approx(1 / 3)
        assert residual / scale == pytest.approx(2.5)
        assert rhs / scale == pytest.approx(5)


def operator_case(name, array):
    matrix = np.array([[4.0, 0.2, 0.0], [0.2, 3.0, 0.1], [0.0, 0.1, 2.0]])
    if name == "diagonal":
        return stx.diag(array(np.diag(matrix))), np.diag(np.diag(matrix))
    if name == "identity":
        return stx.identity(3), np.eye(3)
    if name == "orthonormal":
        q = np.array([[1.0, 1.0], [-1.0, 1.0]]) / np.sqrt(2)
        return stx.orthonormal(array(q)), q
    if name == "kronecker":
        a, b = stx.diag(array(np.array([2.0, 5.0]))), stx.diag(array(np.array([1.0, 3.0])))
        return stx.kron(a, b), np.kron(np.diag([2.0, 5.0]), np.diag([1.0, 3.0]))
    if name == "triangular":
        return stx.triangular(array(np.tril(matrix)), lower=True), np.tril(matrix)
    if name == "banded":
        return stx.banded(
            tuple(array(np.diag(matrix, i)) for i in (-1, 0, 1)), offsets=(-1, 0, 1)
        ), matrix
    if name == "lowrank":
        u = np.array([[0.1], [0.2], [0.3]])
        basis = stx.dense(array(u))
        return stx.diag(array(np.diag(matrix))) + basis @ basis.H, np.diag(
            np.diag(matrix)
        ) + u @ u.T
    return stx.dense(array(matrix)), matrix


@pytest.mark.parametrize(
    "kind",
    [
        "diagonal",
        "identity",
        "orthonormal",
        "kronecker",
        "dense",
        "triangular",
        "banded",
        "lowrank",
    ],
)
def test_condition_queries(backend, kind):
    array = backend.array
    a, dense = operator_case(kind, array)
    query = (cond(a, method=stx.methods.HagerHigham()), rcond(a, method=stx.methods.HagerHigham()))
    plan = stx.plan(query, rules=RULES)
    result, reciprocal = plan.results(query)
    assert result.ok and reciprocal.ok
    expected = np.linalg.cond(dense, 1)
    np.testing.assert_allclose(to_host_array(result.value), expected, rtol=0.15)
    np.testing.assert_allclose(
        to_host_array(reciprocal.value), 1 / to_host_array(result.value), rtol=1e-12
    )
    # A solve shares factors for every estimator probe, including adjoint probes.
    factors = [ins.op for ins in plan._program.body if ins.op in ("lu", "cholesky")]
    assert len(factors) <= 1
    if kind in ("diagonal", "identity", "kronecker", "banded", "lowrank"):
        assert "form_dense" not in {rule.name for rule in plan.rules_used}


def test_unitary_norm_distinction(backend):
    array = backend.array
    a, _ = operator_case("orthonormal", array)
    one, two = stx.compute((cond(a, method=stx.methods.HagerHigham()), cond(a, ord=2)), rules=RULES)
    assert to_host_array(one) == pytest.approx(2)
    assert to_host_array(two) == pytest.approx(1)


def test_condition_saved_factors_and_jit():
    a = stx.dense(jnp.array([[4.0, 1.0], [0.2, 3.0]]))
    saved = stx.factor(a)
    query = cond(saved, method=stx.methods.HagerHigham())
    plan = stx.plan(query, rules=RULES)
    assert not any(ins.op in ("lu", "cholesky") for ins in plan._program.body)
    result = jax.jit(lambda op: plan.results(cond(op, method=stx.methods.HagerHigham())))(saved)
    assert result.ok
    assert float(result.value) == pytest.approx(np.linalg.cond(np.asarray(a.matrix), 1))


def test_condition_validation_and_singular_reciprocal(backend):
    array = backend.array
    a = stx.diag(array(np.array([0.0, 2.0])))
    result = stx.results(rcond(a), rules=RULES)
    assert result.ok and float(result.value) == 0
    with pytest.raises(ValueError, match="ord="):
        cond(a, ord=3)
    with pytest.raises(ValueError, match="nonempty"):
        cond(stx.identity(0))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_condition_rectangular_kronecker(backend, reverse, shared):
    col = stx.dense(backend.array([[1.0], [0.0]]))
    row = col.T if shared else stx.dense(backend.array([[1.0, 0.0]]))
    a = stx.kron(row, col) if reverse else stx.kron(col, row)
    dense = stx.dense(backend.array(np.diag([1.0, 0.0])))
    for operator in (dense, a, stx.kron(stx.identity(2), a)):
        reciprocal = stx.results(rcond(operator))
        assert int(reciprocal.status) == Status.OK and float(reciprocal.value) == 0
        result = stx.results(cond(operator))
        assert int(result.status) == Status.UNRESOLVED and np.isnan(to_host_array(result.value))
        for query in (cond, rcond):
            with pytest.raises(stx.PlanningError):
                stx.plan(query(operator, ord=1))


def test_condition_rectangular_kronecker_preserves_failure(backend):
    col = stx.dense(backend.array([[np.nan], [0.0]]))
    row = stx.dense(backend.array([[1.0, 0.0]]))
    result = stx.results(rcond(stx.kron(col, row)))
    assert not result.ok and np.isnan(to_host_array(result.value))


def test_condition_square_kronecker_multiplies_factor_estimates():
    a = stx.kron(stx.diag(np.array([1.0, 2.0])), stx.diag(np.array([3.0, 1.0])))
    query = cond(a, ord=1)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert "cond_kronecker" in {rule.name for rule in plan.rules_used}
    assert plan.results(query).unwrap() == pytest.approx(6)


def test_unwrap_modes_and_provenance(backend):
    array = backend.array
    value = array(np.array([2.0]))
    good = Result(value, array(np.array(0, dtype=np.int32)), Diagnostics())
    bad = Result(
        value, array(np.array([0, 3], dtype=np.int32)), Diagnostics(origin="solve/promise")
    )
    assert good.unwrap() is value
    assert good.unwrap(mode="assert") is value
    with pytest.raises(RuntimeError, match="VIOLATED.*solve/promise"):
        bad.unwrap()
    assert "solve/promise" in repr(bad)
    with pytest.raises((AssertionError, RuntimeError), match="solve/promise"):
        bad.unwrap(mode="assert")
    with pytest.raises(ValueError, match="mode"):
        good.unwrap(mode="silent")


def test_unwrap_checkify_jit_and_export():
    def function(code):
        return Result(jnp.array(7.0), code, Diagnostics(origin="query/guard")).unwrap(
            mode="checkify"
        )

    checked = checkify.checkify(jax.jit(function))
    err, value = checked(jnp.int32(0))
    err.throw()
    assert float(value) == 7
    err, _ = checked(jnp.int32(2))
    with pytest.raises(checkify.JaxRuntimeError, match="query/guard"):
        err.throw()
    with pytest.raises(RuntimeError, match="concrete status"):
        jax.jit(lambda code: Result(7.0, code, Diagnostics()).unwrap(mode="host"))(jnp.int32(0))
    # Export a functionalized check, which has no host callback effect.
    from jax import export

    exported = export.export(jax.jit(checkify.checkify(function)))(
        jax.ShapeDtypeStruct((), jnp.int32)
    )
    error, _ = exported.call(jnp.int32(3))
    assert "query/guard" in error.get()


@pytest.mark.torch
def test_torch_assert_compile():
    torch = pytest.importorskip("torch")

    @torch.compile(backend="eager", fullgraph=True)
    def function(value, code):
        return Result(value, code, Diagnostics(origin="compiled/guard")).unwrap(mode="assert")

    torch.testing.assert_close(function(torch.ones(2), torch.tensor(0)), torch.ones(2))
    with pytest.raises((AssertionError, RuntimeError), match="compiled/guard"):
        function(torch.ones(2), torch.tensor(3))


@dataclass(frozen=True)
class ResultContainer(PyTreeNode):
    contents: object
    label: str = static(default="box")


register_kinds(ResultContainer)


def test_status_tree(backend):
    array = backend.array
    tree = {
        "first": Result(array(1.0), array(0), Diagnostics()),
        "rest": [
            ResultContainer((Result(array(2.0), array(np.array([1, 3])), Diagnostics()),)),
            Result(0, array(np.array([], dtype=np.int32)), Diagnostics()),
        ],
    }
    assert int(worst_status(tree)) == 3
    assert worst_status(tree) != Status.OK
    assert worst_status({}) == Status.OK
    good = [Result(1, array(np.array([0, 0])), Diagnostics())]
    assert worst_status(good) == Status.OK


def test_status_jit():
    @jax.jit
    def function(code):
        tree = ResultContainer(
            {
                "a": [Result(jnp.ones(1), code, Diagnostics())],
                "b": (Result(2.0, jnp.int32(1), Diagnostics()),),
            }
        )
        code = worst_status(tree)
        return code, code == int(Status.OK)

    code, success = function(jnp.array([0, 3], dtype=jnp.int32))
    assert int(code) == 3 and not bool(success)


@pytest.mark.parametrize("kind", ["solve", "logdet", "multi"])
def test_plan_roundtrip_without_search(backend, tmp_path, monkeypatch, kind):
    array = backend.array
    a = stx.assume(stx.dense(array(np.array([[3.0, 0.2], [0.2, 2.0]]))), stx.positive_definite)
    solve, logdet = stx.solve(a, array(np.ones(2))), stx.logdet(a)
    query = (
        solve
        if kind == "solve"
        else logdet
        if kind == "logdet"
        else {"x": solve, "d": [logdet, solve]}
    )
    plan = stx.plan(query, verify_residuals=False)
    expected = plan.results(query)
    path = tmp_path / "plan.json"
    save_plan(plan, path)

    def forbidden(*args, **kwargs):
        raise AssertionError("planner search must not run on load")

    from importlib import import_module

    monkeypatch.setattr(import_module("structax.api.plans"), "search", forbidden)
    loaded = load_plan(path)
    assert loaded._layout == plan._layout
    assert loaded._graph.verify_residuals is False
    assert loaded.explain() == plan.explain()
    got = loaded.results(query)
    expected_values = jax.tree.leaves(expected, is_leaf=lambda x: isinstance(x, Result))
    actual_values = jax.tree.leaves(got, is_leaf=lambda x: isinstance(x, Result))
    for x, y in zip(expected_values, actual_values, strict=True):
        np.testing.assert_allclose(to_host_array(x.value), to_host_array(y.value))
        np.testing.assert_array_equal(to_host_array(x.status), to_host_array(y.status))


def test_plan_rejects_tampering_and_mismatches(tmp_path):
    with use_backend("numpy"):
        query = stx.solve(stx.diag(np.array([2.0, 3.0])), np.ones(2))
        plan = stx.plan(query)
        path = tmp_path / "plan.json"
        save_plan(plan, path)
        original = json.loads(path.read_text())
        for field, value, match in [
            ("version", 999, "schema"),
            ("rules_fingerprint", "bad", "fingerprint"),
            ("checksum", "bad", "checksum"),
        ]:
            path.write_text(json.dumps({**original, field: value}))
            with pytest.raises(ValueError, match=match):
                load_plan(path)
        save_plan(plan, path)
        with pytest.raises(ValueError, match="fingerprint"):
            load_plan(path, rules=stx.api.default_rules.without("cond_diagonal"))


def test_rule_fingerprint_ignores_runtime_constant_references():
    from dataclasses import replace

    from structax.serialization.plans import _rules_fingerprint

    def body():
        return ("a retained code constant", 3.141592653589793)

    rule = replace(next(iter(stx.api.default_rules)), body=body)
    before = _rules_fingerprint((rule,))
    retained = body()
    assert _rules_fingerprint((rule,)) == before
    assert retained[0] == "a retained code constant"
    changed = body.__code__.replace(co_consts=(None, ("a changed code constant", 2.0)))
    original = body.__code__
    try:
        body.__code__ = changed
        assert _rules_fingerprint((rule,)) != before
    finally:
        body.__code__ = original


def test_disk_cache_and_atomic_readers(tmp_path):
    with use_backend("numpy"):
        query = stx.solve(stx.diag(np.array([2.0, 3.0])), np.ones(2))
        plan = stx.plan(query)
        key = plan_cache_key(plan._layout, plan.limits, True, plan.rules)
        assert key != plan_cache_key(plan._layout, plan.limits, False, plan.rules)
        calls = []

        def build():
            calls.append(1)
            return plan

        first = load_or_save_plan(tmp_path, key, build)
        second = load_or_save_plan(tmp_path, key, build)
        assert len(calls) == 1
        np.testing.assert_allclose(first(query), second(query))
        path = tmp_path / f"{key}.json"

        def write_or_read(i):
            if i % 2:
                save_plan(plan, path)
            else:
                assert load_plan(path)._layout == plan._layout

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(write_or_read, range(16)))
        assert list(tmp_path.glob(".*")) == []
        with pytest.raises(ValueError, match="SHA-256"):
            load_or_save_plan(tmp_path, "../bad", build)


def test_lean_condition_proofs_exist():
    source = (Path(__file__).parents[2] / "lean/Structax/ConditionNumber.lean").read_text()
    for name in (
        "cond_unitary_eq_one",
        "cond_identity_eq_one",
        "cond_lower_bound_one",
        "cond_diagonal_norms",
        "cond_spectral",
        "cond_kronecker_mul",
    ):
        assert f"theorem {name}" in source or f"lemma {name}" in source
    assert not any(word in source.split() for word in ("sorry", "admit", "axiom"))


@pytest.mark.torch
def test_status_torch_compile():
    torch = pytest.importorskip("torch")

    @torch.compile(backend="eager", fullgraph=True)
    def function(code):
        tree = {"answer": [Result(torch.ones(2), code, Diagnostics())]}
        code = worst_status(tree)
        return code, code == int(Status.OK)

    code, success = function(torch.tensor([0, 3]))
    assert int(code) == 3 and not bool(success)
    code, success = function(torch.tensor([0, 0]))
    assert int(code) == 0 and bool(success)


def test_condition_complex_scale_and_determinism(backend):
    array = backend.array
    matrix = np.array([[4.0, 0.2j], [0.1 + 0.1j, 2.0]])
    results = []
    for scale in (1.0, -2.0, 3j):
        operator = stx.dense(array(matrix * scale))
        query = cond(operator, method=stx.methods.HagerHigham())
        plan = stx.plan(query, rules=RULES)
        first, second = plan.results(query), plan.results(query)
        assert first.ok
        np.testing.assert_array_equal(to_host_array(first.value), to_host_array(second.value))
        results.append(float(first.value))
    np.testing.assert_allclose(results, np.linalg.cond(matrix, 1).real, rtol=0.05)


def test_lowrank_condition_respects_formation_limit():
    with use_backend("numpy"):
        operator, matrix = operator_case("lowrank", np.asarray)
        result = stx.results(
            cond(operator, method=stx.methods.HagerHigham()),
            rules=RULES,
            limits=stx.Limits(max_dense_entries=1),
        )
        assert result.ok
        assert float(result.value) == pytest.approx(np.linalg.cond(matrix, 1), rel=0.15)


def test_general_singular_condition_retains_solve_failure():
    with use_backend("numpy"):
        operator = stx.dense(np.array([[1.0, 1.0], [1.0, 1.0]]))
        result = stx.results(rcond(operator, method=stx.methods.HagerHigham()), rules=RULES)
        assert result.status == Status.UNRESOLVED
        assert np.isnan(result.value)


def test_status_custom_pytree():
    @jax.tree_util.register_pytree_node_class
    class Container:
        def __init__(self, value):
            self.value = value

        def tree_flatten(self):
            return (self.value,), None

        @classmethod
        def tree_unflatten(cls, auxiliary, children):
            return cls(children[0])

    @jax.jit
    def function(code):
        return worst_status(Container(Result(jnp.ones(2), code, Diagnostics())))

    assert int(function(jnp.int32(2))) == 2


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_nonfinite_reciprocal_is_not_success(backend, invalid):
    array = backend.array
    query = rcond(stx.diag(array(np.array([invalid, 2.0]))))
    result = stx.results(query, rules=RULES)
    assert not result.ok
    assert np.isnan(to_host_array(result.value))


def test_condition_integer_magnitudes(backend):
    array = backend.array
    operator = stx.diag(array(np.array([-(2**63), 2], dtype=np.int64)))
    result = stx.results(cond(operator), rules=RULES)
    assert result.ok
    assert float(result.value) == pytest.approx(2**62)


def test_unsigned_singular_reciprocal():
    with use_backend("numpy"):
        operator = stx.diag(np.array([0, 2, 8], dtype=np.uint32))
        result = stx.results(rcond(operator), rules=RULES)
        assert result.ok and result.value == 0


def test_solve_exposes_residual_norm_and_rhs_norm_diagnostics():
    a = np.array([[5.0, 1.0], [1.0, 4.0]])
    b = np.array([3.0, -2.0])
    with use_backend("numpy"):
        res = stx.results(stx.solve(stx.dense(a, stx.positive_definite), b))
    assert res.ok
    assert np.isfinite(res.diagnostics.backward_error)
    assert np.isfinite(res.diagnostics.residual_norm)
    assert np.isclose(res.diagnostics.rhs_norm, np.linalg.norm(b))
    assert res.diagnostics.residual_norm <= 1e-12
