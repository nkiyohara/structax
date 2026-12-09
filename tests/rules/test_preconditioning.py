"""Explicit preconditioners, shifted solves, and colored products."""

import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax import preconditioning as pc
from structax.backends import use_backend
from structax.fields import array_leaves
from structax.functions import probing
from structax.operators import Circulant

RULES = stx.rules.default_rules

NO_FORM = stx.Limits(form=0)


@pytest.fixture(autouse=False)
def precision():
    with jax.enable_x64():
        yield


@pytest.fixture(params=["jax", "torch"])
def backend(request):
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        return torch.as_tensor, lambda seed: torch.tensor(seed, dtype=torch.int64)
    return jnp.asarray, jax.random.key


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("n", [1, 5, 6])
def test_circulant_factories_preserve_orientation_and_values(n):
    column = np.array([5, 2 + 1j, -0.25j])[:n]
    row = np.array([0, -0.2 + 0.5j, 0.25j])[:n]
    a = stx.toeplitz(column, n=n, row=row).H
    matrix = np.asarray(a.matvec(np.eye(n)))
    expected_chan = sum(np.roll(matrix, (i, i), axis=(0, 1)) for i in range(n)) / n
    chan = pc.chan_preconditioner(a)
    assert isinstance(chan, Circulant) and chan.orientation == a.orientation
    np.testing.assert_allclose(chan.matvec(np.eye(n)), expected_chan, atol=1e-14)

    strang = pc.strang_preconditioner(a)
    expected_strang = np.zeros(n, dtype=column.dtype)
    direct = matrix.T.conj()
    half = (n - 1) // 2
    expected_strang[: half + 1] = direct[: half + 1, 0]
    if half:
        expected_strang[-half:] = direct[0, 1 : half + 1][::-1]
    assert isinstance(strang, Circulant) and strang.orientation == a.orientation
    np.testing.assert_allclose(strang.column, expected_strang, atol=1e-14)
    for factory in (pc.strang_preconditioner, pc.chan_preconditioner):
        with pytest.raises(TypeError, match="Toeplitz"):
            factory(stx.identity(n))


@pytest.mark.usefixtures("precision")
def test_preconditioned_toeplitz_converges_faster(backend):
    array, _ = backend
    n = 24
    a = stx.toeplitz(array(np.array([2.02, -1.0])), stx.positive_definite, n=n)
    b = array(np.random.default_rng(3).normal(size=n))
    reference = np.linalg.solve(2.02 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1), b)
    chan = pc.chan_preconditioner(a)
    assert stx.positive_definite in chan.properties
    cases = (
        (partial(stx.CG, max_iterations=n + 2), chan),
        (partial(stx.GMRES, max_iterations=n + 2, restart=n), pc.strang_preconditioner(a)),
    )
    for method, pre in cases:
        base = stx.compute(
            stx.solve(a, b, method=method(rtol=1e-9, preconditioner=None)),
            limits=NO_FORM,
            return_result=True,
        )
        query = stx.solve(a, b, method=method(rtol=1e-9, preconditioner=pre))
        plan = stx.plan(query, limits=NO_FORM)
        answer = plan(query, return_result=True)
        assert base.ok and answer.ok
        assert int(answer.diagnostics.iterations) < int(base.diagnostics.iterations)
        np.testing.assert_allclose(answer.value, reference, rtol=1e-8, atol=1e-8)


@pytest.mark.usefixtures("precision")
def test_block_schur_solves_saddle_point_system(backend):
    array, _ = backend
    n = 6
    pivot = np.arange(2.0, 2.0 + n)
    coupling = np.linspace(0.5, 1.0, n)
    a11, a12 = stx.diag(array(pivot)), stx.diag(array(coupling))
    a = stx.block(((a11, a12), (a12.H, None)))
    b = array(np.linspace(0.5, 2, 2 * n))
    matrix = np.block([[np.diag(pivot), np.diag(coupling)], [np.diag(coupling), np.zeros((n, n))]])
    reference = np.linalg.solve(matrix, b)
    schur = stx.diag(array(-(coupling**2) / pivot))
    preconditioners = (
        pc.block_schur_preconditioner(a),
        pc.block_schur_preconditioner(a, form="upper", schur=schur),
        pc.block_schur_preconditioner(a, form="lower"),
    )
    for pre in preconditioners:
        method = stx.GMRES(rtol=1e-10, max_iterations=4, preconditioner=pre)
        answer = stx.compute(stx.solve(a, b, method=method), limits=NO_FORM, return_result=True)
        assert answer.ok
        np.testing.assert_allclose(answer.value, reference, atol=1e-10)
    pre = pc.block_schur_preconditioner(stx.block(((a11, a12), (a12.H, a11))))
    assert pre.blocks[-1] is a11
    toeplitz = stx.toeplitz(array(np.array([4.0, -0.5])), stx.positive_definite, n=n)
    pre = pc.block_schur_preconditioner(stx.block(((toeplitz, a12), (a12.H, None))))
    np.testing.assert_allclose(pre.blocks[-1].matvec(b[:n]), -(coupling**2 / 4) * np.asarray(b[:n]))
    with pytest.raises(ValueError, match="shape"):
        pc.block_schur_preconditioner(a, schur=stx.identity(n + 1))


@pytest.mark.usefixtures("precision")
# Full composition sweep; individual families and AD have default representatives.
@pytest.mark.slow
def test_nystrom_builders_compose_with_cg_and_lobpcg(backend):
    array, key = backend
    n, rank = 20, 6
    rng = np.random.default_rng(10)
    basis, _ = np.linalg.qr(rng.normal(size=(n, 3)))
    scales = np.array([90.0, 30.0, 15.0])
    matrix = np.eye(n) + (basis * scales) @ basis.T
    a = stx.assume(
        stx.identity(n) + stx.low_rank(array(basis * np.sqrt(scales))), stx.positive_definite
    )
    b = array(rng.normal(size=n))

    def adaptive(seed):
        return pc.adaptive_nystrom(a, max_rank=rank, block_size=2, key=key(seed), rtol=0.025)

    preconditioner = adaptive(2)
    preconditioner_again = adaptive(2)
    inverse = stx.inv(preconditioner)
    assert stx.positive_definite in inverse.properties
    assert (n, rank) in tuple(leaf.shape for leaf in array_leaves(inverse))
    assert all(len(leaf.shape) < 2 or leaf.shape[1] <= rank for leaf in array_leaves(inverse))
    for first, second in zip(
        array_leaves(preconditioner), array_leaves(preconditioner_again), strict=True
    ):
        np.testing.assert_array_equal(first, second)
    correction = inverse.terms[1].factors[1].values
    assert np.count_nonzero(np.asarray(correction)) < rank

    for pre in (preconditioner, stx.Nystrom(rank, key=key(2), shift=0.5)):
        method = stx.CG(rtol=1e-10, max_iterations=25, preconditioner=pre)
        query = stx.solve(a, b, method=method)
        plan = stx.plan(query, limits=NO_FORM)
        first = plan(query, return_result=True)
        repeated = plan(query)
        assert first.ok and np.array_equal(first.value, repeated)
        np.testing.assert_allclose(first.value, np.linalg.solve(matrix, b), atol=1e-8)

        method = stx.LOBPCG(rtol=1e-8, max_iterations=30, preconditioner=pre)
        query = stx.eigvals(a, k=2, which="largest", method=method, key=key(3))
        answer = stx.compute(query, limits=NO_FORM, return_result=True)
        assert answer.ok
        np.testing.assert_allclose(answer.value, [91, 31], atol=1e-7)

    with pytest.raises(ValueError, match="max_rank"):
        pc.adaptive_nystrom(a, max_rank=n, key=key(9))


def _laplacian(n):
    return 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)


def _banded_matrix(x, array):
    return stx.banded(tuple(array(np.diag(x, k).copy()) for k in (-1, 0, 1)), (-1, 0, 1))


def _sylvester(a, b, w1, w2):
    return w1 * stx.kron(a, stx.identity(b.shape[0])) + w2 * stx.kron(stx.identity(a.shape[0]), b)


@pytest.mark.slow
@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("storage", ["dense", "banded"])
@pytest.mark.parametrize("schedule", ["bounds", "explicit"])
def test_adi_solves_weighted_poisson_on_both_backends(backend, storage, schedule, monkeypatch):
    array, _ = backend
    m, n = 3, 4
    left, right = _laplacian(m), _laplacian(n)
    w1 = array(np.array(0.5))
    w2 = array(np.array(1.2))
    if storage == "banded":
        if not isinstance(w1, jax.Array):
            monkeypatch.setitem(sys.modules, "scipy.linalg.lapack", None)
        a, b = (_banded_matrix(x, array) for x in (left, right))
    else:
        a, b = (stx.dense(array(x)) for x in (left, right))
    matrix = 0.5 * np.kron(left, np.eye(n)) + 1.2 * np.kron(np.eye(m), right)
    rhs = array(np.random.default_rng(5).normal(size=(m * n, 2)))
    if schedule == "bounds":
        method = pc.ADI(bounds=((0.29, 1.71), (0.45, 4.35)), rtol=2e-8)
    else:
        shifts = array(0.5 * np.linalg.eigvalsh(left))
        method = pc.ADI(shifts=(shifts, -1.15), rtol=5e-8)
    limits = NO_FORM if storage == "banded" else stx.Limits(form=n * n)
    query = stx.solve(_sylvester(a, b, w1, w2), rhs, method=method)
    plan = stx.plan(query, rules=RULES, limits=limits)
    assert "solve_adi" in plan.explain()
    assert method.describe().startswith("stx.ADI(")
    assert "method=stx.ADI(" in plan.explain()
    if schedule == "bounds":
        assert method.describe() in plan.explain()
    assert all(
        step.op not in ("schur", "hessenberg", "sylvester_triangular")
        for step in plan._program.body
    )
    answer = plan(query, return_result=True)
    assert answer.ok
    rhs = np.asarray(rhs)
    value = np.asarray(answer.value)
    np.testing.assert_allclose(value, np.linalg.solve(matrix, rhs), atol=2e-7)
    assert np.all(
        np.linalg.norm(matrix @ value - rhs, axis=0) <= method.rtol * np.linalg.norm(rhs, axis=0)
    )


@pytest.mark.usefixtures("precision")
def test_adi_reports_a_missed_tolerance_and_validates_schedules():
    a = _banded_matrix(_laplacian(3), jnp.asarray)
    b = _banded_matrix(_laplacian(4), jnp.asarray)
    matrix = _sylvester(a, b, 1, 1)
    method = pc.ADI(bounds=((0.5, 3.5), (0.3, 3.7)), max_iterations=1, rtol=1e-12)
    rhs = jnp.stack((jnp.zeros(12), jnp.arange(1.0, 13.0)), axis=1)
    answer = stx.compute(
        stx.solve(matrix, rhs, method=method), rules=RULES, limits=NO_FORM, return_result=True
    )
    np.testing.assert_array_equal(answer.status, [stx.Status.OK, stx.Status.NOT_CONVERGED])
    assert np.isnan(answer.value[:, 1]).all()
    assert np.all(answer.value[:, 0] == 0)
    with pytest.raises(ValueError, match="disjoint"):
        pc.ADI(bounds=((-1, 2), (-1, 2)))
    with pytest.raises(ValueError, match="length"):
        pc.ADI(shifts=([1, 2], [3]))
    with pytest.raises(stx.PlanningError, match="pass ADI shifts"):
        stx.plan(stx.solve(matrix, rhs, method=pc.ADI()), rules=RULES, limits=NO_FORM)


@pytest.mark.usefixtures("precision")
def test_preconditioning_methods_are_pytrees():
    shifts = jnp.array([1.0, 2.0])
    adi = pc.ADI(shifts=(shifts, -1.0))
    np.testing.assert_array_equal(jax.jit(lambda method: method.shifts[0])(adi), shifts)
    graph = stx.GraphProbing([0, 1], [0, 1])
    assert jax.tree.leaves(graph) == []


@pytest.mark.usefixtures("precision")
def test_adi_jit_grad_and_jvp_use_the_equation():
    # The complex shifts annihilate the left-axis error in two steps. The adjoint
    # requires their conjugates to do the same for general complex directions.
    off = jnp.array([0.15j])
    left = jnp.array([1.2 + 0.9j, 1.7 + 0.4j])
    right = jnp.array([1.4 - 0.3j, 1.8 + 0.5j, 2.0 - 0.2j])
    rhs = jnp.arange(1.0, 7.0) + 0.1j

    def observed(left, right, rhs, p):
        a = stx.banded((left, off), (0, 1))
        b = stx.diag(right)
        method = pc.ADI(shifts=(p, -1.5 - 0.5j), rtol=1e-12)
        return stx.compute(
            stx.solve(_sylvester(a, b, 1, 1), rhs, method=method), rules=RULES, limits=NO_FORM
        )

    def expected(left, right, rhs, p):
        a = jnp.diag(left) + jnp.diag(off, k=1)
        b = jnp.diag(right)
        matrix = jnp.kron(a, jnp.eye(3)) + jnp.kron(jnp.eye(2), b)
        return jnp.linalg.solve(matrix, rhs)

    args = (left, right, rhs, left.copy())
    delta = (jnp.ones_like(left) * (0.3 + 0.4j), -right, rhs / 7, jnp.ones_like(left))
    np.testing.assert_allclose(jax.jit(observed)(*args), expected(*args), atol=1e-12)
    observed_jvp = jax.jvp(observed, args, delta)[1]
    expected_jvp = jax.jvp(expected, args, delta)[1]
    np.testing.assert_allclose(observed_jvp, expected_jvp, atol=1e-12)

    def loss(function):
        return lambda *args: jnp.real(jnp.vdot(rhs, function(*args)))

    gradients = tuple(jax.grad(loss(f), argnums=(0, 1, 2, 3))(*args) for f in (observed, expected))
    for actual, reference in zip(*gradients, strict=True):
        np.testing.assert_allclose(actual, reference, atol=1e-12)


@pytest.mark.usefixtures("precision")
def test_adi_handles_degenerate_bounds_and_real_results_with_complex_shifts(backend):
    array, _ = backend
    left = array(np.full(2, 2.0))
    right = array(np.array([1.0, 1.5, 2.0]))
    a, b = stx.diag(left), stx.diag(right)
    rhs = array(np.arange(1.0, 7.0))
    cases = (
        pc.ADI(bounds=((2, 2), (1, 2)), rtol=1e-12),
        pc.ADI(shifts=(2 + 0j, -1 - 0.5j), rtol=1e-12),
    )
    for method in cases:
        query = stx.solve(_sylvester(a, b, 1, 1), rhs, method=method)
        answer = stx.compute(query, rules=RULES, limits=NO_FORM, return_result=True)
        assert answer.ok
        assert np.asarray(answer.value).dtype == np.float64
        np.testing.assert_allclose(
            answer.value, np.asarray(rhs) / np.tile([3, 3.5, 4], 2), atol=1e-12
        )


@pytest.mark.usefixtures("precision")
def test_graph_coloring_respects_both_conflict_definitions():
    rows, cols = (0, 0, 1), (1, 2, 3)
    colors = probing.color_graph(rows, cols, 5)
    assert colors[1] != colors[2]
    assert colors == probing.color_graph(rows[::-1], cols[::-1], 5)
    colors = probing.color_graph((0, 1, 2), (1, 2, 3), 5, distance=2)
    assert len(set(colors[:3])) == 3 and colors[0] == colors[3]
    with pytest.raises(ValueError, match="shape"):
        probing.color_graph((1,), (0,), 1)
    with pytest.raises(ValueError, match="distance"):
        probing.color_graph((), (), 1, distance=3)


@pytest.mark.usefixtures("precision")
def test_graph_probing_exact_and_inverse_estimate(backend):
    array, _ = backend
    n = 11
    matrix = _laplacian(n) + 2 * np.eye(n)
    rows, cols = np.nonzero(matrix)
    a = stx.assume(_banded_matrix(matrix, array), stx.positive_definite)
    expected = np.diag(matrix)
    for distance in (1, 2):
        method = stx.GraphProbing(rows, cols, distance=distance)
        query = stx.diagonal(a, method=method)
        plan = stx.plan(query, rules=RULES, limits=NO_FORM)
        assert "Exact diagonal under the supplied sparsity promise" in plan.explain()
        assert method.describe().startswith("stx.GraphProbing(")
        assert method.describe() in plan.explain()
        assert sum(rule.name == "diagonal_graph" for rule in plan.rules_used) == 1
        answer = plan(query, return_result=True)
        assert answer.ok
        np.testing.assert_array_equal(answer.value, expected)

    exact_inverse = np.linalg.inv(matrix)
    colors = np.asarray(probing.color_graph(rows, cols, n, distance=2))
    same_color = colors[:, None] == colors
    expected = np.sum(np.where(same_color, exact_inverse, 0), axis=1)
    method = stx.GraphProbing(rows, cols, solve=stx.CG(preconditioner=None, rtol=1e-12))
    query = stx.diagonal(stx.inv(a), method=method)
    plan = stx.plan(query, rules=RULES, limits=NO_FORM)
    assert "Approximate the inverse diagonal" in plan.explain()
    answer = plan(query, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, expected, atol=1e-12)
    assert not np.allclose(answer.value, np.diag(exact_inverse), atol=1e-4)
    np.testing.assert_allclose(answer.value, np.diag(exact_inverse), atol=0.015)


@pytest.mark.usefixtures("precision")
def test_graph_probing_differentiates_the_colored_estimate():
    n = 7
    rows, cols = np.nonzero(_laplacian(n))
    colors = np.asarray(probing.color_graph(rows, cols, n, distance=2))
    same_color = jnp.asarray(colors[:, None] == colors)
    method = stx.GraphProbing(rows, cols, solve=stx.CG(preconditioner=None, rtol=1e-12))
    seed = jnp.arange(1.0, n + 1)

    def observed(x):
        a = stx.banded((x, -jnp.ones(n - 1), -jnp.ones(n - 1)), (0, -1, 1), stx.positive_definite)
        return stx.compute(stx.diagonal(stx.inv(a), method=method), rules=RULES, limits=NO_FORM)

    def expected(x):
        matrix = jnp.diag(x) - jnp.eye(n, k=1) - jnp.eye(n, k=-1)
        return jnp.sum(jnp.where(same_color, jnp.linalg.inv(matrix), 0), axis=1)

    values = jnp.linspace(3.0, 4.0, n)
    direction = seed / 7
    tangent = [jax.jvp(f, (values,), (direction,))[1] for f in (observed, expected)]
    np.testing.assert_allclose(*tangent, atol=1e-12)
    gradients = [jax.grad(lambda x: jnp.dot(seed, f(x)))(values) for f in (observed, expected)]
    np.testing.assert_allclose(*gradients, atol=1e-12)


@pytest.mark.usefixtures("precision")
def test_probe_sparse_recovers_hessian_in_three_products(backend):
    array, _ = backend
    n = 32
    probes = []

    def energy(x):
        coupling = x[:-1] - x[1:]
        return (x**2).sum() + (coupling**2).sum() / 2

    hessian = stx.hessian(energy, array(np.linspace(-1.0, 1.0, n)))
    matrix = 2 * np.eye(n) + _laplacian(n)
    matrix[0, 0] -= 1
    matrix[-1, -1] -= 1
    rows, cols = np.nonzero(matrix)

    def action(x, _):
        probes.append(x.shape)
        return hessian.matvec(x)

    counted = stx.linear(action, (n, n), np.float64, inputs=(array(np.array(0.0)),))
    actual = probing.probe_sparse(counted, rows[::-1], cols[::-1])
    np.testing.assert_array_equal(actual, matrix[rows[::-1], cols[::-1]])
    assert probes == [(n,)] * 3
    np.testing.assert_array_equal(probing.probe_sparse(hessian, rows, cols), matrix[rows, cols])

    query = stx.diagonal(hessian, method=stx.GraphProbing(rows, cols, distance=1))
    answer = stx.compute(query, rules=RULES, limits=NO_FORM, return_result=True)
    assert answer.ok
    np.testing.assert_array_equal(answer.value, np.diag(matrix))


@pytest.mark.usefixtures("precision")
def test_adi_shift_scan_has_constant_ir_size():
    a = _banded_matrix(_laplacian(20), jnp.asarray)
    n = a.shape[0]
    operator = _sylvester(a, a, 1, 1)
    rhs = jnp.ones(n * n)

    def plan(count):
        method = pc.ADI(bounds=((0.01, 4.0), (0.01, 4.0)), max_iterations=count, rtol=1e-7)
        query = stx.solve(operator, rhs, method=method)
        return stx.plan(query, rules=RULES, limits=NO_FORM)

    short, long = plan(2)._program, plan(40)._program
    assert len(short.body) == len(long.body)
    assert sum(ins.op == "_adi_scan" for ins in long.body) == 1


@pytest.mark.slow
@pytest.mark.parametrize(
    "precond", [stx.Nystrom(rank=4, key=jax.random.key(0)), stx.PivotedCholesky(rank=4)]
)
def test_gmres_accepts_nystrom_and_pivoted_cholesky_end_to_end(precond):
    rng = np.random.default_rng(7)
    u = rng.standard_normal((12, 3))
    mat = u @ u.T + 0.5 * np.eye(12)
    b = rng.standard_normal(12)
    with jax.enable_x64(), use_backend("jax"):
        op = stx.low_rank(jnp.asarray(u)) + 0.5 * stx.identity(12)
        q = stx.solve(op, jnp.asarray(b), method=stx.GMRES(preconditioner=precond, rtol=1e-10))
        res = stx.compute(q, limits=stx.Limits(form=48), return_result=True)
    assert res.ok
    np.testing.assert_allclose(res.value, np.linalg.solve(mat, b), rtol=1e-9, atol=1e-9)


@pytest.fixture(autouse=False)
def _d3_rules_precond_precision():
    with jax.enable_x64():
        yield


@pytest.mark.usefixtures("_d3_rules_precond_precision")
def test_block_schur_preconditioner_solves_original_system():
    diagonal, coupling = np.array([2.0, 3.0]), np.array([0.5, 1.0])
    a, b = stx.diag(jnp.asarray(diagonal)), stx.diag(jnp.asarray(coupling))
    operator = stx.block(((a, b), (b.H, None)))
    rhs = jnp.arange(1.0, 5.0)
    method = stx.GMRES(
        preconditioner=pc.block_schur_preconditioner(operator), rtol=1e-12, max_iterations=4
    )
    matrix = np.block(
        [[np.diag(diagonal), np.diag(coupling)], [np.diag(coupling), np.zeros((2, 2))]]
    )
    answer = stx.compute(
        stx.solve(operator, rhs, method=method), limits=stx.Limits(form=0), return_result=True
    )
    np.testing.assert_allclose(answer.unwrap(), np.linalg.solve(matrix, rhs), atol=1e-12)


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize(
    *representative_cases(("schedule", ["bounds", "explicit"]), ("storage", ["dense", "banded"]))
)
def test_adi_solves_weighted_poisson_on_both_backends_smoke(
    backend, storage, schedule, monkeypatch
):
    test_adi_solves_weighted_poisson_on_both_backends(backend, storage, schedule, monkeypatch)


@pytest.mark.parametrize(
    *representative_cases(
        ("precond", [stx.Nystrom(rank=4, key=jax.random.key(0)), stx.PivotedCholesky(rank=4)])
    )
)
def test_gmres_accepts_nystrom_and_pivoted_cholesky_end_to_end_smoke(precond):
    test_gmres_accepts_nystrom_and_pivoted_cholesky_end_to_end(precond)
