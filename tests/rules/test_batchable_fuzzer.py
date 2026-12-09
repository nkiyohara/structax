"""Deterministic column fuzzing of action rules, including failed RHS columns.

Widths and seeds vary together so every family sees empty, singleton and wider
matrices. Each matrix and joint query is checked against fresh vector queries;
checking only two matrix executions could hide a shared status-axis bug.
"""

from dataclasses import fields
from functools import reduce
from operator import matmul

import jax
import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.backends import use_backend
from structax.structures.block_bands import block_tridiagonal
from structax.structures.displacement import cauchy_like
from structax.structures.hierarchical import hodlr, hss
from structax.structures.lti_state_space import lti_ssm
from structax.structures.semiseparable import semiseparable, semiseparable_triangular
from structax.structures.sparse_direct import static_sparse
from structax.structures.tiled import tiled_kernel

FAMILIES = (
    "dense",
    "diag",
    "triangular",
    "banded",
    "circulant",
    "toeplitz",
    "kron",
    "block",
    "block_diag",
    "stack",
    "low_rank",
    "block_banded",
    "semiseparable",
    "semiseparable_triangle",
    "hodlr",
    "hss",
    "cauchy",
    "lti",
    "sparse",
    "tiled",
    "tensor_train",
    "polar",
    "wy",
    "exp",
    "shifted",
    "sum",
    "product",
    "hadamard",
)


@pytest.fixture(params=("numpy", "jax", "torch"))
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")
        torch.set_num_threads(1)

        def convert(x):
            return torch.as_tensor(np.asarray(x).copy(), dtype=torch.float64)
    elif name == "jax":
        import jax.numpy as jnp

        def convert(x):
            return jnp.asarray(x, dtype=jnp.float64)
    else:

        def convert(x):
            return np.asarray(x, dtype=np.float64)

    with jax.enable_x64(), use_backend(name):
        yield convert


def _kernel(x, y):
    return 1 / (1 + (x[:, None] - y[None, :]) ** 2)


def _operator(family, array):
    rng = np.random.default_rng(417)
    raw = rng.normal(size=(4, 4)) / 10
    matrix = raw @ raw.T + 3 * np.eye(4)
    dense = stx.dense(array(matrix), stx.positive_definite)
    diagonal = stx.diag(array(np.arange(3.0, 7)), stx.positive_definite)
    small = stx.dense(array(matrix[:2, :2]), stx.positive_definite)
    if family == "dense":
        return dense
    if family == "diag":
        return diagonal
    if family == "triangular":
        return stx.triangular(array(np.tril(matrix)), lower=True)
    if family == "banded":
        return stx.banded((array(np.full(3, 0.1)), array(np.full(4, 3.0))), (-1, 0))
    if family == "circulant":
        return stx.circulant(array([3.0, 0.1, 0.2, 0.1]), stx.positive_definite)
    if family == "toeplitz":
        return stx.toeplitz(array([3.0, 0.1, 0.2, 0.1]), stx.positive_definite)
    if family == "kron":
        return stx.kron(small, small)
    if family == "block":
        zero = stx.dense(array(np.zeros((2, 2))))
        return stx.block([[small, zero], [zero, small]])
    if family == "block_diag":
        return stx.block_diag(small, small)
    if family == "stack":
        return stx.direct_sum(
            lambda matrix: stx.dense(matrix, stx.positive_definite),
            array(np.stack((matrix[:2, :2], matrix[:2, :2]))),
        )
    if family == "low_rank":
        return stx.low_rank(array(np.eye(4) + raw))
    if family == "block_banded":
        return block_tridiagonal(
            array(np.stack((matrix[:2, :2], matrix[:2, :2]))),
            array(np.ones((1, 2, 2)) / 20),
            stx.positive_definite,
            upper=None,
        )
    if family.startswith("semiseparable"):
        args = (
            array(np.full(4, 3.0)),
            array(np.ones((4, 1)) / 10),
            array(np.ones((4, 1)) / 10),
            array(np.full((3, 1), 0.5)),
        )
        if family.endswith("triangle"):
            return semiseparable_triangular(*args, chunk_size=2)
        return semiseparable(*args, stx.positive_definite)
    blocks = (array(matrix[:2, :2]), array(matrix[:2, :2]))
    bases = (array(np.ones((2, 1)) / 10), array(np.ones((2, 1)) / 10))
    if family == "hodlr":
        return hodlr(blocks, ((bases,),), stx.positive_definite)
    if family == "hss":
        return hss(blocks, bases, b_generators=((array([[0.1]]),),))
    if family == "cauchy":
        omega, lam = np.arange(4.0), np.arange(4.0) + 0.5
        return cauchy_like(
            array(omega),
            array(lam),
            array((omega[:, None] - lam[None, :]) * matrix),
            array(np.eye(4)),
        )
    if family == "lti":
        return lti_ssm(
            stx.diag(array([0.2, 0.3])), array([0.2, 0.1]), array([0.3, 0.2]), length=4, d=3.0
        )
    if family == "sparse":
        rows, cols = np.nonzero(matrix)
        return static_sparse(array(matrix[rows, cols]), rows, cols, (4, 4), stx.positive_definite)
    if family == "tiled":
        return tiled_kernel(_kernel, array(np.arange(4.0)), tile_size=2)
    if family == "tensor_train":
        return stx.tensor_train((array(matrix[:2, :2].reshape(1, 2, 2, 1)),) * 2)
    if family == "polar":
        x = stx.dense(array(np.eye(4) + raw))
        return x @ stx.inv_sqrt(x.H @ x)
    if family == "wy":
        return reduce(
            matmul, (stx.identity(4) - stx.low_rank(array(raw[:, j : j + 1])) for j in range(3))
        )
    if family == "exp":
        return stx.exp(dense)
    if family == "shifted":
        return dense + 0.25 * stx.identity(4)
    if family == "sum":
        return dense + diagonal
    if family == "product":
        return dense @ diagonal
    if family == "hadamard":
        return stx.hadamard(dense, diagonal)
    raise AssertionError(family)


def _compare(actual, expected):
    np.testing.assert_allclose(actual.value, expected.value, rtol=2e-10, atol=2e-11, equal_nan=True)
    np.testing.assert_array_equal(actual.status, expected.status)
    for field in fields(actual.diagnostics):
        left = getattr(actual.diagnostics, field.name)
        right = getattr(expected.diagnostics, field.name)
        if left is None or right is None:
            assert left is right
            continue
        if field.metadata.get("static"):
            assert left == right
            continue
        np.testing.assert_allclose(left, right, rtol=2e-9, atol=2e-13, equal_nan=True)


def _query(kind, op, rhs):
    if kind == "apply":
        return op @ rhs
    if kind == "quad":
        return stx.quad(op, rhs)
    if kind == "solve":
        return stx.solve(op, rhs)
    return stx.lstsq(op, rhs)


def test_batchable_rule_inventory():
    assert len(stx.default_rules.rules) >= 504
    assert sum(rule.batchable for rule in stx.default_rules) >= 45
    assert len({rule.name for rule in stx.default_rules}) == len(stx.default_rules.rules)
    assert all(rule.proof for rule in stx.default_rules if rule.batchable)
    rules = {rule.name: rule for rule in stx.default_rules}
    for name in (
        "apply_taylor_exp",
        "augmented_phi_action",
        "lstsq_kron",
        "apply_kron",
        "apply_hadamard_lowrank",
        "solve_structured_block_bidiagonal",
    ):
        assert not rules[name].batchable


def _check_packed_equals_independent(
    backend, family, kind, *, widths=(0, 1, 2, 4), invalid_values=(None, np.nan, np.inf)
):
    op = _operator(family, backend)
    limits = (
        stx.Limits(form=64)
        if kind == "lstsq" or family in ("tiled", "tensor_train")
        else stx.Limits()
    )
    for width in widths:
        rng = np.random.default_rng(71 + width)
        rhs = rng.normal(size=(op.shape[0] if kind in ("solve", "lstsq") else op.shape[1], width))
        query = _query(kind, op, backend(rhs))
        plan = stx.plan(query, limits=limits)
        result = plan(query, return_result=True)
        assert np.asarray(result.value).shape[-1:] == (width,)
        assert np.asarray(result.status).shape == (width,)
        if not width:
            continue
        # Reuse this plan on adversarial values; planning cannot depend on RHS data.
        for invalid in invalid_values:
            data = rhs.copy()
            if invalid is not None:
                data[0, -1] = invalid
            packed = plan(_query(kind, op, backend(data)), return_result=True)
            queries = tuple(_query(kind, op, backend(data[:, j])) for j in range(width))
            independent = tuple(stx.compute(q, limits=limits, return_result=True) for q in queries)
            joint = stx.plan(queries, limits=limits)(queries, return_result=True)
            for j, (single, together) in enumerate(zip(independent, joint, strict=True)):
                _compare(together, single)
                np.testing.assert_allclose(
                    np.asarray(packed.value)[..., j],
                    single.value,
                    rtol=2e-10,
                    atol=2e-11,
                    equal_nan=True,
                )
                np.testing.assert_array_equal(np.asarray(packed.status)[j], single.status)
                for field in fields(packed.diagnostics):
                    if getattr(packed.diagnostics, field.name) is None:
                        assert getattr(single.diagnostics, field.name) is None
                        continue
                    if field.metadata.get("static"):
                        assert getattr(packed.diagnostics, field.name) == getattr(
                            single.diagnostics, field.name
                        )
                        continue
                    value = np.asarray(getattr(packed.diagnostics, field.name))
                    np.testing.assert_allclose(
                        value[j] if value.ndim else value,
                        getattr(single.diagnostics, field.name),
                        rtol=2e-9,
                        atol=2e-13,
                        equal_nan=True,
                    )
            if invalid is not None and width > 1:
                assert np.all(np.asarray(packed.status)[:-1] == stx.Status.OK)


@pytest.mark.slow
@pytest.mark.parametrize(
    "kind,family",
    [
        (kind, family)
        for kind in ("apply", "solve", "quad", "lstsq")
        for family in FAMILIES
        if family not in ("exp", "hadamard") or kind in ("apply", "quad")
    ],
)
def test_packed_equals_independent(backend, family, kind):
    _check_packed_equals_independent(backend, family, kind)


@pytest.mark.parametrize(
    "kind,family",
    [
        (
            ("apply", "solve", "quad", "lstsq")[index % 4]
            if family not in ("exp", "hadamard")
            else "quad",
            family,
        )
        for index, family in enumerate(FAMILIES)
    ],
)
def test_packed_equals_independent_smoke(backend, family, kind):
    _check_packed_equals_independent(
        backend, family, kind, widths=(0, 2), invalid_values=(None, np.nan)
    )


@pytest.mark.parametrize("kind", ("solve", "quad"))
def test_fusion_reduces_solver_calls_and_keeps_failures_local(backend, kind):
    op = stx.diag(backend([2.0, 3.0, 5.0]), stx.positive_definite)
    method = stx.CG(max_iterations=1, preconditioner=None)
    rhs = np.array(
        [[0.0, 1.0, 1.0, np.nan, np.inf], [0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0]]
    )
    queries = tuple(
        stx.solve(op, backend(b), method=method)
        if kind == "solve"
        else stx.quad(stx.inv(op), backend(b), method=method)
        for b in rhs.T
    )
    plan = stx.plan(queries)
    independent = tuple(stx.plan(q) for q in queries)

    def count(p):
        return sum("conjugate_gradient" in i.op for i in p._program.body)

    assert count(plan) == 1 < sum(count(p) for p in independent)
    assert "batched_conjugate_gradient" in {i.op for i in plan._program.body}
    results = plan(queries, return_result=True)
    for result, single, query in zip(results, independent, queries, strict=True):
        _compare(result, single(query, return_result=True))
    assert int(results[0].status) == int(results[1].status) == stx.Status.OK
    assert int(results[2].status) == stx.Status.NOT_CONVERGED
    assert int(results[3].status) != stx.Status.OK
    assert int(results[4].status) != stx.Status.OK


SPECIALIZATIONS = (
    "solve_permutation",
    "apply_pseudoinverse",
    "apply_null_space",
    "apply_unitary_cancellation",
    "apply_product_with_unitary_pair",
    "apply_hadamard",
    "hadamard_lowrank",
    "solve_sylvester_schur",
    "solve_sylvester_hessenberg_schur",
    "solve_stein_schur",
    "matrix_function_schur",
    "exponential_kronecker_sum",
    "solve_reflective",
    "solve_gko",
    "solve_hss_ulv",
    "solve_sparse_triangular",
    "solve_cyclic_reduction",
    "solve_banded_lu",
    "solve_toeplitz",
    "lstsq_coupled_qr",
    "apply_product_column",
    "apply_selected_kronecker",
    "apply_structured_block_bidiagonal",
    "apply_component",
)


def _specialization(name, array):
    from structax.structures.block_bands import CyclicReduction

    rules = stx.default_rules
    kind, method, limit = "apply", None, 0
    dense = _operator("dense", array)
    if name == "solve_permutation":
        from structax.operators import Inverse

        op = Inverse(stx.permutation(kernels.astype(array([2, 0, 3, 1]), dtype=np.int64)))
    elif name in ("apply_pseudoinverse", "apply_null_space"):
        unpromised = stx.dense(array(np.eye(4)[:, :3]))
        op = stx.pinv(unpromised) if name == "apply_pseudoinverse" else stx.null_space(dense)
    elif name.startswith("apply_unitary") or name == "apply_product_with_unitary_pair":
        q, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(4, 4)))
        u = stx.dense(array(q), stx.unitary)
        op = u @ u.H
        if name == "apply_product_with_unitary_pair":
            op = dense @ u @ u.H @ dense
    elif name == "apply_hadamard":
        op = stx.hadamard(dense, dense)
        limit = 16
    elif name == "hadamard_lowrank":
        u = array(np.arange(8.0).reshape(4, 2) / 8)
        op = stx.hadamard(stx.low_rank(u), stx.low_rank(u))
    elif name in (
        "solve_sylvester_schur",
        "solve_sylvester_hessenberg_schur",
        "solve_stein_schur",
        "exponential_kronecker_sum",
    ):
        a = stx.dense(array([[0.2, 0.1], [-0.1, 0.3]]))
        b = stx.dense(array([[0.4, 0.2], [0.1, 0.5]]))
        op = stx.kron(a, stx.identity(2)) + stx.kron(stx.identity(2), b)
        kind = "solve"
        if name == "solve_stein_schur":
            op = stx.identity(4) - stx.kron(a, a.H.T)
        elif name == "exponential_kronecker_sum":
            op, kind = stx.exp(op), "apply"
        else:
            other = (
                "solve_sylvester_hessenberg_schur"
                if name.endswith("sylvester_schur")
                else "solve_sylvester_schur"
            )
            rules = rules.without(other, "solve_kron_multi")
    elif name == "matrix_function_schur":
        op = stx.exp(stx.dense(array([[0.2, 0.1], [0.0, 0.3]])))
    elif name == "solve_reflective":
        op, kind = stx.reflective_tridiagonal(4, array(3.0), array(-0.2)), "solve"
        rules = rules.without("through_a_form")
    elif name in ("solve_gko", "solve_hss_ulv", "solve_sparse_triangular", "solve_toeplitz"):
        family = {
            "solve_gko": "cauchy",
            "solve_hss_ulv": "hss",
            "solve_sparse_triangular": "sparse",
            "solve_toeplitz": "toeplitz",
        }[name]
        op, kind = _operator(family, array), "solve"
        if name == "solve_toeplitz":
            rules = rules.without("superfast_toeplitz")
    elif name == "solve_cyclic_reduction":
        op, kind, method = _operator("block_banded", array), "solve", CyclicReduction()
    elif name == "solve_banded_lu":
        op = stx.banded(
            (array(np.full(3, -0.1)), array(np.full(4, 3.0)), array(np.full(3, 0.2))), (-1, 0, 1)
        )
        kind = "solve"
    elif name == "lstsq_coupled_qr":
        rng = np.random.default_rng(7)
        shared = stx.dense(array(rng.normal(size=(8, 1))))
        local = stx.block_diag(*(stx.dense(array(rng.normal(size=(4, 1)))) for _ in range(2)))
        op, kind = stx.block([[shared, local]]), "lstsq"
        limit = 8
    elif name == "apply_product_column":
        limit = 16
        op = stx.inv(dense + stx.diag(array(np.ones(4)))) @ stx.dense(
            array(np.arange(1.0, 5)[:, None])
        )
    elif name == "apply_selected_kronecker":
        a = stx.dense(array(np.arange(9.0).reshape(3, 3) / 9))
        selection = stx.select(kernels.astype(array([1, 4, 7, 2]), dtype=np.int64), 9)
        op = selection @ stx.kron(a, a) @ selection.H
    elif name == "apply_structured_block_bidiagonal":
        from structax.structures.block_bands import block_bidiagonal

        block = stx.diag(array([3.0, 4.0]))
        op = block_bidiagonal((block, block), (block,))
    elif name == "apply_component":
        from structax.operators.expressions import RealPart

        op = RealPart(stx.exp(dense))
    else:
        raise AssertionError(name)
    return op, kind, method, rules, stx.Limits(form=limit)


def _check_specialized_rule_columns(
    backend, name, *, widths=(0, 1, 2, 4), invalid_values=(None, np.nan, np.inf)
):
    op, kind, method, rules, limits = _specialization(name, backend)

    def query(rhs):
        q = _query(kind, op, backend(rhs))
        if method is not None:
            from dataclasses import replace

            q = replace(q, method=method)
        return q

    selected = set()
    n = op.shape[0] if kind in ("solve", "lstsq") else op.shape[1]
    for width in widths:
        rhs = np.random.default_rng(112 + width).normal(size=(n, width))
        plan = stx.plan(query(rhs), rules=rules, limits=limits)
        selected.update(r.name for r in plan.rules_used)
        for invalid in invalid_values if width == max(widths) else (None,):
            data = rhs.copy()
            if invalid is not None:
                data[0, -1] = invalid
            packed = plan(query(data), return_result=True)
            assert np.asarray(packed.status).shape == (width,)
            for j in range(width):
                independent = stx.compute(
                    query(data[:, j]), rules=rules, limits=limits, return_result=True
                )
                np.testing.assert_allclose(
                    np.asarray(packed.value)[..., j],
                    independent.value,
                    rtol=2e-10,
                    atol=2e-11,
                    equal_nan=True,
                )
                np.testing.assert_array_equal(np.asarray(packed.status)[j], independent.status)
                for field in fields(packed.diagnostics):
                    if getattr(packed.diagnostics, field.name) is None:
                        assert getattr(independent.diagnostics, field.name) is None
                        continue
                    if field.metadata.get("static"):
                        assert getattr(packed.diagnostics, field.name) == getattr(
                            independent.diagnostics, field.name
                        )
                        continue
                    value = np.asarray(getattr(packed.diagnostics, field.name))
                    np.testing.assert_allclose(
                        value[j] if value.ndim else value,
                        getattr(independent.diagnostics, field.name),
                        atol=2e-13,
                        rtol=2e-9,
                        equal_nan=True,
                    )
    assert name in selected


@pytest.mark.slow
@pytest.mark.parametrize("name", SPECIALIZATIONS)
def test_specialized_rule_columns(backend, name):
    _check_specialized_rule_columns(backend, name)


@pytest.mark.parametrize("name", SPECIALIZATIONS)
def test_specialized_rule_columns_smoke(backend, name):
    _check_specialized_rule_columns(backend, name, widths=(2,), invalid_values=(None, np.nan))


def test_at_least_45_batchable_rules_are_exercised_by_the_fuzzer():
    """Every name counted here also executes in the parametrized numerical tests."""
    from dataclasses import replace

    covered = set()
    with use_backend("numpy"):
        for family in FAMILIES:
            op = _operator(family, np.asarray)
            for kind in ("apply", "solve", "quad", "lstsq"):
                if family in ("exp", "hadamard") and kind in ("solve", "lstsq"):
                    continue
                n = op.shape[0] if kind in ("solve", "lstsq") else op.shape[1]
                limits = (
                    stx.Limits(form=64)
                    if kind == "lstsq" or family in ("tiled", "tensor_train")
                    else stx.Limits()
                )
                plan = stx.plan(_query(kind, op, np.ones((n, 4))), limits=limits)
                covered.update(rule.name for rule in plan.rules_used if rule.batchable)
        for name in SPECIALIZATIONS:
            op, kind, method, rules, limits = _specialization(name, np.asarray)
            n = op.shape[0] if kind in ("solve", "lstsq") else op.shape[1]
            query = replace(_query(kind, op, np.ones((n, 4))), method=method)
            plan = stx.plan(query, rules=rules, limits=limits)
            covered.update(rule.name for rule in plan.rules_used if rule.batchable)
    assert len(covered) >= 45, sorted(covered)
