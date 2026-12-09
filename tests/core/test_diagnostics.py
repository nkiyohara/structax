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

import structax as stx
from structax import checks
from structax.backends import register_kinds, use_backend
from structax.fields import Structured, static
from structax.queries import cond, rcond
from structax.result import Diagnostics, Result, Status, ok, status
from structax.serialization.plans import (
    load_or_save_plan,
    load_plan,
    plan_cache_key,
    save_plan,
)


def test_diagonal_properties_suggestions_and_display():
    report = stx.diagnose_structure(np.diag([2.0, 3.0, 5.0]))
    assert report.shape == (3, 3) and report.dtype == np.dtype("float64")
    assert report.symmetric and report.hermitian and report.positive_definite
    assert report.is_diagonal and report.is_triangular == "lower"
    assert not report.is_toeplitz and not report.is_circulant and not report.unitary
    assert (report.lower_bandwidth, report.upper_bandwidth) == (0, 0)
    assert report.density == 1 / 3
    assert report.suggestions[0] == "stx.diag(..., stx.positive_definite)"
    assert "density=33.3%" in repr(report)
    assert "check before promising" in str(report)
    assert "stx.dense(..., stx.positive_definite)" in str(report)


def test_tridiagonal_toeplitz_and_banded_spd():
    matrix = toeplitz([3.0, -1.0, 0.0, 0.0, 0.0])
    report = stx.diagnose_structure(matrix)
    assert report.is_toeplitz and not report.is_circulant
    assert report.positive_definite and report.is_triangular is None
    assert (report.lower_bandwidth, report.upper_bandwidth) == (1, 1)
    assert "stx.toeplitz(..., stx.positive_definite)" in report.suggestions
    assert "stx.banded(..., ..., stx.positive_definite)" in report.suggestions
    matrix[2, 2] = 4
    banded = stx.diagnose_structure(matrix)
    assert banded.positive_definite and not banded.is_toeplitz


@pytest.mark.parametrize("column", [[1.0, 2.0, 3.0], [1j, 2.0, 3 - 1j]])
def test_circulant_real_and_complex(column):
    report = stx.diagnose_structure(circulant(column))
    assert report.is_circulant and report.is_toeplitz
    assert report.suggestions[0] == "stx.circulant(...)"


def test_triangular_sparse_and_general_dense():
    lower = np.tril(np.arange(1.0, 17.0).reshape(4, 4))
    for matrix, side in ((lower, "lower"), (lower.T, "upper")):
        report = stx.diagnose_structure(matrix)
        assert report.is_triangular == side and report.positive_definite is None
        assert f"stx.triangular(..., lower={side == 'lower'})" in report.suggestions
    sparse = np.zeros((10, 10))
    sparse[2, 8], sparse[9, 1] = 2, -3
    report = stx.diagnose_structure(sparse)
    assert report.density == 0.02
    assert any("stx.static_sparse(" in snippet for snippet in report.suggestions)
    assert (report.lower_bandwidth, report.upper_bandwidth) == (8, 6)
    general = stx.diagnose_structure(np.array([[1.0, 2, 4], [3, 5, 7]]))
    assert not general.symmetric and not general.hermitian and not general.unitary
    assert general.positive_definite is None and not general.is_toeplitz
    assert general.suggestions == ("stx.dense(...)",)


def test_unitary_and_complex_hermitian_indefinite():
    matrix = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    report = stx.diagnose_structure(matrix)
    assert report.unitary and report.symmetric and not report.hermitian
    assert report.positive_definite is None
    assert "stx.dense(..., stx.unitary)" in report.suggestions
    report = stx.diagnose_structure(np.array([[1, 2j], [-2j, -1]]))
    assert report.hermitian and not report.symmetric
    assert report.positive_definite is False
    assert "stx.dense(..., stx.hermitian)" in report.suggestions


def test_tolerance_scale_empty_and_large_matrices():
    matrix = np.array([[2.0, 1e-10], [0, 3.0]])
    assert stx.diagnose_structure(matrix).is_diagonal
    assert not stx.diagnose_structure(matrix, rtol=0).is_diagonal
    assert stx.diagnose_structure(matrix * 1e-100).is_diagonal
    empty = stx.diagnose_structure(np.zeros((0, 3)))
    assert empty.density == 0 and empty.positive_definite is None
    assert stx.diagnose_structure(np.eye(513)).positive_definite is None


def test_jax_and_torch_arrays_are_concrete_and_not_modified():
    array = jnp.diag(jnp.array([2.0, 3.0]))
    assert stx.diagnose_structure(array).positive_definite
    torch = pytest.importorskip("torch")
    array = torch.tensor([[2.0, 1j], [-1j, 3.0]], requires_grad=True)
    before = array.detach().clone()
    assert stx.diagnose_structure(array.conj()).positive_definite
    torch.testing.assert_close(array, before)


def test_invalid_inputs_and_tracers_fail_clearly():
    with pytest.raises(TypeError, match="concrete array"):
        jax.jit(lambda x: stx.diagnose_structure(x).density)(jnp.eye(2))
    for matrix in (np.ones(3), np.ones((2, 2, 2))):
        with pytest.raises(ValueError, match="two-dimensional"):
            stx.diagnose_structure(matrix)
    with pytest.raises(TypeError, match="numeric"):
        stx.diagnose_structure(np.array([["x"]]))
    with pytest.raises(ValueError, match="finite entries"):
        stx.diagnose_structure(np.array([[np.nan]]))
    for tolerance in (-1, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="rtol"):
            stx.diagnose_structure(np.eye(2), rtol=tolerance)


jax.config.update("jax_enable_x64", True)

RULES = stx.rules.default_rules


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")

        def convert(value):
            return torch.as_tensor(np.array(value, copy=True))
    else:
        convert = np.asarray if name == "numpy" else jnp.asarray
    with use_backend(name):
        yield name, convert


def host(value):
    return value.detach().numpy() if hasattr(value, "detach") else np.asarray(value)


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
    result = implicit.find_root(lambda x: x - 2, jnp.array([0.0]), return_result=True)
    assert type(result.diagnostics) is Diagnostics
    assert float(result.diagnostics.residual_norm) < 1e-10


@pytest.mark.parametrize("norm", [None, 4.0])
def test_residual_metrics_reuse_reductions(backend, monkeypatch, norm):
    _, array = backend
    calls = []
    original = checks._scaled_residual

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(checks, "_scaled_residual", counted)
    b = array(np.array([[3.0, 2.0], [4.0, -1.0]]))
    ax = array(np.array([[2.0, 1.0], [4.0, -3.0]]))
    x = array(np.array([[1.0, 1.0], [2.0, 3.0]]))
    error, residual, rhs = checks.backward_error_metrics(ax, x, b, norm)
    assert len(calls) == 1
    expected_residual = np.linalg.norm(host(b) - host(ax), axis=0)
    expected_rhs = np.linalg.norm(host(b), axis=0)
    bound = (
        np.linalg.norm(host(ax), axis=0) if norm is None else norm * np.linalg.norm(host(x), axis=0)
    )
    np.testing.assert_allclose(host(error), expected_residual / (bound + expected_rhs))
    np.testing.assert_allclose(host(residual), expected_residual)
    np.testing.assert_allclose(host(rhs), expected_rhs)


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
    _, array = backend
    a, dense = operator_case(kind, array)
    query = (cond(a, method=stx.HagerHigham()), rcond(a, method=stx.HagerHigham()))
    plan = stx.plan(query, rules=RULES)
    result, reciprocal = plan(query, return_result=True)
    assert result.ok and reciprocal.ok
    expected = np.linalg.cond(dense, 1)
    np.testing.assert_allclose(host(result.value), expected, rtol=0.15)
    np.testing.assert_allclose(host(reciprocal.value), 1 / host(result.value), rtol=1e-12)
    # A solve shares factors for every estimator probe, including adjoint probes.
    factors = [ins.op for ins in plan._program.body if ins.op in ("lu", "cholesky")]
    assert len(factors) <= 1
    if kind in ("diagonal", "identity", "kronecker", "banded", "lowrank"):
        assert "form_dense" not in {rule.name for rule in plan.rules_used}


def test_unitary_norm_distinction(backend):
    _, array = backend
    a, _ = operator_case("orthonormal", array)
    one, two = stx.compute((cond(a, method=stx.HagerHigham()), cond(a, ord=2)), rules=RULES)
    assert host(one) == pytest.approx(2)
    assert host(two) == pytest.approx(1)


def test_condition_saved_factors_and_jit():
    a = stx.dense(jnp.array([[4.0, 1.0], [0.2, 3.0]]))
    saved = stx.factor(a)
    query = cond(saved, method=stx.HagerHigham())
    plan = stx.plan(query, rules=RULES)
    assert not any(ins.op in ("lu", "cholesky") for ins in plan._program.body)
    result = jax.jit(lambda op: plan(cond(op, method=stx.HagerHigham()), return_result=True))(saved)
    assert result.ok
    assert float(result.value) == pytest.approx(np.linalg.cond(np.asarray(a.matrix), 1))


def test_condition_validation_and_singular_reciprocal(backend):
    _, array = backend
    a = stx.diag(array(np.array([0.0, 2.0])))
    result = stx.compute(rcond(a), rules=RULES, return_result=True)
    assert result.ok and float(result.value) == 0
    with pytest.raises(ValueError, match="ord="):
        cond(a, ord=3)
    with pytest.raises(ValueError, match="nonempty"):
        cond(stx.identity(0))


def test_unwrap_modes_and_provenance(backend):
    _, array = backend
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
        jax.jit(lambda code: Result(7.0, code, Diagnostics()).unwrap(mode="raise"))(jnp.int32(0))
    # Export a functionalized check, which has no host callback effect.
    from jax import export

    exported = export.export(jax.jit(checkify.checkify(function)))(
        jax.ShapeDtypeStruct((), jnp.int32)
    )
    error, _ = exported.call(jnp.int32(3))
    assert "query/guard" in error.get()


def test_torch_assert_compile():
    torch = pytest.importorskip("torch")

    @torch.compile(backend="eager", fullgraph=True)
    def function(value, code):
        return Result(value, code, Diagnostics(origin="compiled/guard")).unwrap(mode="assert")

    torch.testing.assert_close(function(torch.ones(2), torch.tensor(0)), torch.ones(2))
    with pytest.raises((AssertionError, RuntimeError), match="compiled/guard"):
        function(torch.ones(2), torch.tensor(3))


@dataclass(frozen=True)
class Box(Structured):
    contents: object
    label: str = static(default="box")


register_kinds(Box)


def test_status_tree(backend):
    _, array = backend
    tree = {
        "first": Result(array(1.0), array(0), Diagnostics()),
        "rest": [
            Box((Result(array(2.0), array(np.array([1, 3])), Diagnostics()),)),
            Result(0, array(np.array([], dtype=np.int32)), Diagnostics()),
        ],
    }
    assert int(status(tree)) == 3
    assert ok(tree) is False
    assert status({}) == Status.OK and ok({}) is True
    good = [Result(1, array(np.array([0, 0])), Diagnostics())]
    assert ok(good) is True


def test_status_jit():
    @jax.jit
    def function(code):
        tree = Box(
            {
                "a": [Result(jnp.ones(1), code, Diagnostics())],
                "b": (Result(2.0, jnp.int32(1), Diagnostics()),),
            }
        )
        return status(tree), ok(tree)

    code, success = function(jnp.array([0, 3], dtype=jnp.int32))
    assert int(code) == 3 and not bool(success)


@pytest.mark.parametrize("kind", ["solve", "logdet", "multi"])
def test_plan_roundtrip_without_search(backend, tmp_path, monkeypatch, kind):
    _, array = backend
    a = stx.assume(stx.dense(array(np.array([[3.0, 0.2], [0.2, 2.0]]))), stx.positive_definite)
    solve, logdet = stx.solve(a, array(np.ones(2))), stx.logdet(a)
    query = (
        solve
        if kind == "solve"
        else logdet
        if kind == "logdet"
        else {"x": solve, "d": [logdet, solve]}
    )
    plan = stx.plan(query, check=False)
    expected = plan(query, return_result=True)
    path = tmp_path / "plan.json"
    save_plan(plan, path)

    def forbidden(*args, **kwargs):
        raise AssertionError("planner search must not run on load")

    from importlib import import_module

    monkeypatch.setattr(import_module("structax.api.plans"), "search", forbidden)
    loaded = load_plan(path)
    assert loaded.structure == plan.structure
    assert loaded._graph.check is False
    assert loaded.explain() == plan.explain()
    got = loaded(query, return_result=True)
    expected_values = jax.tree.leaves(expected, is_leaf=lambda x: isinstance(x, Result))
    actual_values = jax.tree.leaves(got, is_leaf=lambda x: isinstance(x, Result))
    for x, y in zip(expected_values, actual_values, strict=True):
        np.testing.assert_allclose(host(x.value), host(y.value))
        np.testing.assert_array_equal(host(x.status), host(y.status))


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
            load_plan(path, rules=stx.rules.default_rules.without("cond_diagonal"))


def test_rule_fingerprint_ignores_runtime_constant_references():
    from dataclasses import replace

    from structax.serialization.plans import _rules_fingerprint

    def body():
        return ("a retained code constant", 3.141592653589793)

    rule = replace(next(iter(stx.rules.default_rules)), body=body)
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
        key = plan_cache_key(plan.structure, plan.limits, True, plan.rules)
        assert key != plan_cache_key(plan.structure, plan.limits, False, plan.rules)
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
                assert load_plan(path).structure == plan.structure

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
        "cond_scale_invariant",
        "cond_kronecker_mul",
    ):
        assert f"theorem {name}" in source or f"lemma {name}" in source
    assert not any(word in source.split() for word in ("sorry", "admit", "axiom"))


def test_status_torch_compile():
    torch = pytest.importorskip("torch")

    @torch.compile(backend="eager", fullgraph=True)
    def function(code):
        tree = {"answer": [Result(torch.ones(2), code, Diagnostics())]}
        return status(tree), ok(tree)

    code, success = function(torch.tensor([0, 3]))
    assert int(code) == 3 and not bool(success)
    code, success = function(torch.tensor([0, 0]))
    assert int(code) == 0 and bool(success)


def test_condition_complex_scale_and_determinism(backend):
    _, array = backend
    matrix = np.array([[4.0, 0.2j], [0.1 + 0.1j, 2.0]])
    results = []
    for scale in (1.0, -2.0, 3j):
        operator = stx.dense(array(matrix * scale))
        query = cond(operator, method=stx.HagerHigham())
        plan = stx.plan(query, rules=RULES)
        first, second = plan(query, return_result=True), plan(query, return_result=True)
        assert first.ok
        np.testing.assert_array_equal(host(first.value), host(second.value))
        results.append(float(first.value))
    np.testing.assert_allclose(results, np.linalg.cond(matrix, 1).real, rtol=0.05)


def test_lowrank_condition_respects_formation_limit():
    with use_backend("numpy"):
        operator, matrix = operator_case("lowrank", np.asarray)
        result = stx.compute(
            cond(operator, method=stx.HagerHigham()),
            rules=RULES,
            limits=stx.Limits(form=1),
            return_result=True,
        )
        assert result.ok
        assert float(result.value) == pytest.approx(np.linalg.cond(matrix, 1), rel=0.15)


def test_general_singular_condition_retains_solve_failure():
    with use_backend("numpy"):
        operator = stx.dense(np.array([[1.0, 1.0], [1.0, 1.0]]))
        result = stx.compute(
            rcond(operator, method=stx.HagerHigham()), rules=RULES, return_result=True
        )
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
        return status(Container(Result(jnp.ones(2), code, Diagnostics())))

    assert int(function(jnp.int32(2))) == 2


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_nonfinite_reciprocal_is_not_success(backend, invalid):
    _, array = backend
    query = rcond(stx.diag(array(np.array([invalid, 2.0]))))
    result = stx.compute(query, rules=RULES, return_result=True)
    assert not result.ok
    assert np.isnan(host(result.value))


def test_condition_integer_magnitudes(backend):
    _, array = backend
    operator = stx.diag(array(np.array([-(2**63), 2], dtype=np.int64)))
    result = stx.compute(cond(operator), rules=RULES, return_result=True)
    assert result.ok
    assert float(result.value) == pytest.approx(2**62)


def test_unsigned_singular_reciprocal():
    with use_backend("numpy"):
        operator = stx.diag(np.array([0, 2, 8], dtype=np.uint32))
        result = stx.compute(rcond(operator), rules=RULES, return_result=True)
        assert result.ok and result.value == 0


def test_solve_exposes_residual_norm_and_rhs_norm_diagnostics():
    a = np.array([[5.0, 1.0], [1.0, 4.0]])
    b = np.array([3.0, -2.0])
    with use_backend("numpy"):
        res = stx.compute(stx.solve(stx.dense(a, stx.positive_definite), b), return_result=True)
    assert res.ok
    assert np.isfinite(res.diagnostics.backward_error)
    assert np.isfinite(res.diagnostics.residual_norm)
    assert np.isclose(res.diagnostics.rhs_norm, np.linalg.norm(b))
    assert res.diagnostics.residual_norm <= 1e-12
