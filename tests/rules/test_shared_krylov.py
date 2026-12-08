"""Batched CG, shared solve and quadrature, and partial Cholesky preconditioning."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as sx
from structax import kernels
from structax.errors import Unsupported
from structax.ir import check, guard
from structax.methods import PivotedCholesky
from structax.operators import Diagonal
from structax.queries import Apply, Trace
from structax.rules import Rules, reduction
from structax.rules.named import conjugate_gradients, logdet_slq, shared_krylov

jax.config.update("jax_enable_x64", True)

NO_FORM = sx.Limits(form=0)

KRYLOV_KERNELS = {
    "conjugate_gradient",
    "lanczos_tridiagonal",
    "batched_conjugate_gradient",
    "cg_lanczos",
}


def spd(n, *, seed=8):
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return (basis * np.linspace(1.5, 4.5, n)) @ basis.T


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("preconditioned", [False, True])
def test_batched_kernel_solutions_and_tridiagonals(backend, preconditioned):
    n = 6
    matrix = spd(n)
    root = np.linspace(0.9, 1.4, n) if preconditioned else np.ones(n)
    whitened = matrix / root[:, None] / root
    _, eigenvectors = np.linalg.eigh(whitened)
    starts = np.column_stack((eigenvectors[:, 0], np.arange(1.0, n + 1), np.zeros(n)))
    rhs = root[:, None] * starts
    calls = []

    def run(a, inverse, b):
        def action(v):
            calls.append(v.shape)
            return a @ v

        return kernels.batched_conjugate_gradient(
            action,
            b,
            precondition=((lambda v: inverse[:, None] * v) if preconditioned else None),
            rtol=1e-12,
            atol=0,
            max_iterations=n,
            steps=n,
        )

    inverse = 1 / root**2
    if backend == "jax":
        result = jax.jit(run)(matrix, inverse, rhs)
    else:
        torch = pytest.importorskip("torch")
        result = run(*map(torch.as_tensor, (matrix, inverse, rhs)))
        assert calls == [(n, 3)] * (n + 1)
    independent = kernels.conjugate_gradient(
        lambda v: matrix @ v,
        rhs,
        precondition=((lambda v: inverse * v) if preconditioned else None),
        rtol=1e-12,
        atol=0,
        max_iterations=n,
    )
    reference = kernels.lanczos_tridiagonal(lambda v: whitened @ v, starts, steps=n)
    np.testing.assert_allclose(result.value, independent.value, atol=1e-12)
    np.testing.assert_array_equal(result.converged, True)
    np.testing.assert_array_equal(result.iterations, [1, n, 0])
    np.testing.assert_allclose(result.diagonal[:1, 0], reference.diagonal[:1, 0])
    np.testing.assert_allclose(result.diagonal[:, 1], reference.diagonal[:, 1], atol=1e-11)
    np.testing.assert_allclose(result.off_diagonal[:, 1], reference.off_diagonal[:, 1], atol=1e-11)
    np.testing.assert_array_equal(result.off_diagonal[:, [0, 2]], 0)
    assert np.all(np.asarray(result.diagonal) > 0)


def action_calls(plan):
    """The planned number of coefficient-action calls in the Krylov kernels."""
    calls = 0
    for instruction in plan.program.body:
        if instruction.op in KRYLOV_KERNELS:
            regions = kernels.declaration(instruction.op).regions(
                *instruction.inputs, **dict(instruction.static)
            )
            calls += sum(int(r.times) for r in regions if r.name == "action")
    return calls


def assert_shared(plan, separate):
    assert "shared_krylov" in plan.explain()
    (recurrence,) = [step for step in plan.program.body if step.op in KRYLOV_KERNELS]
    assert action_calls(plan) < sum(map(action_calls, separate))
    # The recurrence appears in one cost row, even though both roots use it.
    assert sum("k" in str(amount.flops) for amount in plan.cost().queries.values()) == 1
    return recurrence


@pytest.mark.slow
@pytest.mark.parametrize("preconditioner", [None, "pivoted", "nystrom"])
def test_joint_cg_and_slq(preconditioner):
    n = 6
    matrix = spd(n)
    a = sx.dense(matrix, sx.positive_definite)
    rhs = np.arange(1.0, n + 1)
    key = jax.random.key(10)
    if preconditioner == "pivoted":
        preconditioner = PivotedCholesky(3, shift=1.4)
    elif preconditioner == "nystrom":
        preconditioner = sx.Nystrom(3, shift=1.4, key=jax.random.key(9))
    cg = sx.CG(rtol=1e-12, max_iterations=n + 2, preconditioner=preconditioner)
    solve = sx.solve(a, rhs, method=cg)
    logdet = sx.logdet(a, method=sx.SLQ(80, steps=n, solve=cg), key=key)
    questions = solve, logdet
    plan = sx.plan(questions, limits=NO_FORM)
    separate = [sx.plan(q, limits=NO_FORM) for q in questions]
    recurrence = assert_shared(plan, separate)
    regions = kernels.declaration(recurrence.op).regions(
        *recurrence.inputs, **dict(recurrence.static)
    )
    shapes = {(r.name, recurrence.inputs[r.position].params[0].shape) for r in regions}
    assert ("action", (n, 81)) in shapes
    if preconditioner is not None:
        assert ("precondition", (n, 1)) in shapes
        assert sum(step.op == "svd" for step in plan.program.body) == 1

    x, estimate = plan(questions)
    assert x.ok and estimate.ok
    independent = separate[1](logdet)
    np.testing.assert_allclose(estimate.value, independent.value, atol=2e-12)
    np.testing.assert_allclose(
        estimate.diagnostics.standard_error, independent.diagnostics.standard_error
    )
    assert np.linalg.norm(matrix @ x.value - rhs) <= cg.rtol * np.linalg.norm(rhs)
    assert x.diagnostics.backward_error <= cg.rtol
    error = float(estimate.diagnostics.standard_error)
    assert error > 0
    assert abs(estimate.value - np.linalg.slogdet(matrix)[1]) < 4 * error


def test_a_memory_limit_can_stream_probes_instead_of_storing_the_joint_basis():
    n = 8
    a = sx.dense(spd(n), sx.positive_definite)
    queries = (
        sx.solve(a, np.arange(n, dtype=float), method=sx.CG(max_iterations=n)),
        sx.logdet(a, method=sx.SLQ(12, steps=5), key=jax.random.key(0)),
    )
    streaming = sx.plan(queries, rules=sx.rules.default_rules.without(shared_krylov.name))
    limit = int(streaming.program.work.memory)
    joint = sx.plan(queries)
    capped = sx.plan(queries, limits=sx.Limits(memory=limit))

    assert shared_krylov in joint.rules_used and int(joint.program.work.memory) > limit
    assert shared_krylov not in capped.rules_used and int(capped.program.work.memory) <= limit
    for packed, streamed in zip(joint(queries), capped(queries), strict=True):
        assert packed.ok and streamed.ok
        np.testing.assert_allclose(packed.value, streamed.value, rtol=1e-12)


def test_fixed_key_slq_is_independent_of_a_neighboring_solve_and_its_preconditioner():
    # Each sign probe of A is an eigenvector. Probing the preconditioned
    # matrix (the identity here) would return log(3) for every probe.
    a = sx.dense(np.array([[2.0, 1.0], [1.0, 2.0]]), sx.positive_definite)
    q = sx.logdet(a, method=sx.SLQ(1, steps=2), key=jax.random.key(0))
    single = sx.compute(q)
    assert single.ok
    assert not np.isclose(single.value, np.log(3.0))
    for preconditioner in (None, sx.identity(2), sx.identity_like(a), sx.identity_like, "auto", a):
        solve = sx.solve(a, np.ones(2), method=sx.CG(preconditioner=preconditioner))
        plan = sx.plan((solve, q))
        recurrences = [step.op for step in plan.program.body if step.op in KRYLOV_KERNELS]
        assert recurrences == ["cg_lanczos"]
        solved, estimate = plan((solve, q))
        assert solved.ok and estimate.ok
        np.testing.assert_allclose(solved.value, [1 / 3, 1 / 3])
        np.testing.assert_allclose(estimate.value, single.value, atol=2e-12)


def test_a_failed_preconditioner_leaves_an_independent_slq_estimate_usable():
    a = sx.diag(jnp.array([2.0, 3.0]), sx.positive_definite)
    m = sx.dense(jnp.array([[-1.0, 0.0], [0.0, 1.0]]), sx.positive_definite)
    q = sx.logdet(a, method=sx.SLQ(1, steps=2), key=jax.random.key(0))
    failed, estimate = sx.compute((sx.solve(a, jnp.ones(2), method=sx.CG(preconditioner=m)), q))
    assert failed.status == sx.Status.VIOLATED
    assert estimate.ok
    np.testing.assert_array_equal(estimate.value, sx.compute(q).value)


def test_joint_solves_hold_each_column_to_its_own_budget():
    a = sx.dense(np.diag([2.0, 3.0, 5.0]), sx.positive_definite)
    cg = sx.CG(rtol=1e-13, max_iterations=1, preconditioner=None)
    solved, failed = np.array([1.0, 0, 0]), np.ones(3)
    queries = sx.solve(a, solved, method=cg), sx.solve(a, failed, method=cg)
    plan = sx.plan(queries, limits=NO_FORM)
    assert_shared(plan, [sx.plan(q, limits=NO_FORM) for q in queries])
    first, second = plan(queries)
    assert first.ok
    np.testing.assert_array_equal(first.value, solved / 2)
    assert second.status == sx.Status.NOT_CONVERGED and np.isnan(second.value).all()


def test_probe_steps_can_outlast_a_failed_solve():
    a = sx.dense(np.diag([2.0, 3.0, 5.0]), sx.positive_definite)
    cg = sx.CG(rtol=1e-13, max_iterations=1, preconditioner=None)
    queries = (
        sx.solve(a, np.ones((3, 2)), method=cg),
        sx.logdet(a, method=sx.SLQ(4, steps=3), key=jax.random.key(0)),
    )
    plan = sx.plan(queries, limits=NO_FORM)
    assert "shared_krylov" in plan.explain()
    x, estimate = plan(queries)
    np.testing.assert_array_equal(x.status, sx.Status.NOT_CONVERGED)
    np.testing.assert_array_equal(x.diagnostics.iterations, 1)
    assert estimate.ok
    np.testing.assert_allclose(estimate.value, np.log(30))
    roundoff = np.finfo(estimate.value.dtype).eps * abs(estimate.value)
    assert 0 <= estimate.diagnostics.standard_error <= roundoff


@pytest.mark.slow
@pytest.mark.parametrize("incompatible", ["operator", "preconditioner"])
def test_incompatible_queries_plan_independently(incompatible):
    a = sx.dense(spd(5), sx.positive_definite)
    b = sx.dense(spd(5), sx.positive_definite) if incompatible == "operator" else a
    preconditioner = None
    if incompatible == "preconditioner":
        preconditioner = sx.diag(np.ones(5), sx.positive_definite)
    cg = sx.CG(rtol=1e-12, preconditioner=preconditioner)
    derivative_solver = cg
    queries = (
        sx.solve(a, np.arange(1.0, 6), method=cg),
        sx.logdet(b, method=sx.SLQ(4, steps=5, solve=derivative_solver), key=jax.random.key(1)),
    )
    plan = sx.plan(queries, limits=NO_FORM)
    assert ("shared_krylov" in plan.explain()) == (incompatible == "preconditioner")
    for question, result in zip(queries, plan(queries), strict=True):
        independent = sx.compute(question, limits=NO_FORM)
        assert result.ok and independent.ok
        np.testing.assert_allclose(result.value, independent.value, atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("quadratic", [False, True])
@pytest.mark.parametrize("derivative_solver", [False, True])
def test_joint_plan_jit_grad_and_jvp(quadratic, derivative_solver):
    key = jax.random.key(3)
    rhs = jnp.array([1.0, -1.5, 0.5, 0.1])
    cg = sx.CG(rtol=1e-12, preconditioner=None)
    slq = sx.SLQ(4, steps=4, solve=cg if derivative_solver else None, derivative="logdet")

    def questions(parameter):
        a = sx.dense(jnp.diag(jnp.arange(2.0, 6) + parameter), sx.positive_definite)
        solve = sx.quad(sx.inv(a), rhs, method=cg) if quadratic else sx.solve(a, rhs, method=cg)
        return solve, sx.logdet(a, method=slq, key=key)

    plan = sx.plan(questions(0.0), limits=NO_FORM)
    assert "shared_krylov" in plan.explain()

    def objective(parameter):
        x, estimate = plan(questions(parameter))
        return (x.value if quadratic else rhs @ x.value) / 2 + estimate.value / 2

    def exact(parameter):
        entries = jnp.arange(2.0, 6) + parameter
        return (jnp.sum(rhs**2 / entries) + jnp.sum(jnp.log(entries))) / 2

    value, derivative = jax.jit(jax.value_and_grad(objective))(0.25)
    _, tangent = jax.jit(lambda t: jax.jvp(objective, (t,), (2.0,)))(0.25)
    np.testing.assert_allclose(value, exact(0.25), atol=1e-12)
    np.testing.assert_allclose(derivative, jax.grad(exact)(0.25), atol=1e-11)
    np.testing.assert_allclose(tangent, 2 * derivative, atol=1e-11)


@pytest.mark.slow
@pytest.mark.parametrize("storage", ["dense", "kron", "sparse"])
def test_pivoted_cholesky_cg_and_lobpcg_with_no_matrix_formation(storage):
    factor = spd(3)
    matrix = np.kron(factor, factor)
    if storage == "dense":
        a = sx.dense(matrix, sx.positive_definite)
    elif storage == "kron":
        axis = sx.dense(factor, sx.positive_definite)
        a = sx.kron(axis, axis)
    else:
        # Use a block-diagonal sparsity pattern.
        matrix = np.kron(np.eye(3), factor)
        rows, columns = matrix.nonzero()
        a = sx.sparse(matrix[rows, columns], rows, columns, matrix.shape, sx.positive_definite)
    preconditioner = PivotedCholesky(3)
    cg = sx.CG(rtol=1e-11, max_iterations=60, preconditioner=preconditioner)
    lobpcg = sx.LOBPCG(rtol=1e-8, max_iterations=80, preconditioner=preconditioner)
    rhs = np.linspace(-1, 1, len(matrix))
    queries = (
        sx.solve(a, rhs, method=cg),
        sx.eigvals(a, k=2, method=lobpcg, key=jax.random.key(3)),
    )
    for query, expected in zip(
        queries, (np.linalg.solve(matrix, rhs), np.linalg.eigvalsh(matrix)[-1:-3:-1]), strict=True
    ):
        plan = sx.plan(query, limits=NO_FORM)
        assert "Harbrecht, Peters and Schneider" in plan.explain()
        assert sum(step.op == "pivoted_cholesky" for step in plan.program.body) == 1
        answer = plan(query)
        assert answer.ok
        np.testing.assert_allclose(answer.value, expected, atol=1e-8)


@pytest.mark.parametrize(
    "matrix",
    [
        np.diag([6.0, 4.0, -1.0]),
        np.array([[5.0, 4, 0], [4.0, 2, 0], [0.0, 0, 1]]),
        np.array([[5.0, 0, 0], [0.5, 3, 0], [0.0, 0, 1]]),
    ],
)
def test_pivoted_cholesky_detects_violated_promises(matrix):
    a = sx.dense(matrix, sx.positive_definite)
    cg = sx.CG(preconditioner=PivotedCholesky(1))
    query = sx.solve(a, np.ones(3), method=cg)
    plan = sx.plan(query, limits=NO_FORM)
    for rhs in (np.ones(3), np.zeros(3)):
        answer = plan(replace(query, vector=rhs))
        assert answer.status == sx.Status.VIOLATED
        assert np.isnan(answer.value).all()


def test_pivoted_cholesky_and_fixed_key_slq_on_torch_cpu():
    torch = pytest.importorskip("torch")
    entries = torch.tensor([2.0, 3.0, 5.0, 7.0], dtype=torch.float64)
    a = sx.dense(torch.diag(entries), sx.positive_definite)
    cg = sx.CG(rtol=1e-12, preconditioner=PivotedCholesky(2))
    rhs = torch.ones_like(entries)
    queries = (
        sx.solve(a, rhs, method=cg),
        sx.logdet(a, method=sx.SLQ(4, steps=4, solve=cg), key=torch.tensor(4)),
    )
    plan = sx.plan(queries, limits=NO_FORM)
    assert "shared_krylov" in plan.explain()
    solve, estimate = plan(queries)
    assert solve.ok and estimate.ok
    torch.testing.assert_close(solve.value, rhs / entries)
    torch.testing.assert_close(estimate.value, entries.log().sum())


@pytest.mark.slow
@pytest.mark.parametrize("quadrature", [False, True], ids=["two_solves", "solve_and_slq"])
@pytest.mark.parametrize(
    "collective", ["all", "max", "per_column", "per_column_max", "per_column_all"]
)
def test_a_guard_on_an_action_direction_keeps_each_querys_status(quadrature, collective):
    @reduction(Apply)
    def guarded_action(a: Diagonal, vector):
        magnitude = kernels.abs(vector[0])
        if collective == "all":
            valid = kernels.all(magnitude > 0.8)
        elif collective == "max":
            valid = kernels.max(magnitude) > 0.8
        elif collective == "per_column_max":
            valid = (magnitude >= 0) & (kernels.max(magnitude) > 0.8)
        elif collective == "per_column_all":
            valid = (magnitude > 0.8) & kernels.all(magnitude > 0.8)
        else:
            valid = magnitude > 0.8
        status = check(valid, sx.Status.VIOLATED, per_column=collective.startswith("per_column"))
        return guard(a.matvec(vector), status)

    rules = Rules((shared_krylov, conjugate_gradients, logdet_slq, guarded_action))
    a = sx.diag(jnp.ones(2), sx.positive_definite)
    method = sx.CG(preconditioner=None)
    first = sx.solve(a, jnp.array([1.0, 0.0]), method=method)
    second = (
        sx.logdet(a, method=sx.SLQ(1, steps=1), key=jax.random.key(3))
        if quadrature
        else sx.solve(a, jnp.array([0.0, 1.0]), method=method)
    )
    queries = first, second
    plan = sx.plan(queries, rules=rules)
    assert "shared_krylov" not in plan.explain()
    combined = plan(queries)
    separate = [sx.compute(query, rules=rules) for query in queries]
    for expected, observed in zip(separate, combined, strict=True):
        np.testing.assert_array_equal(observed.status, expected.status)
        np.testing.assert_allclose(observed.value, expected.value, equal_nan=True)
    assert combined[0].status == sx.Status.OK
    assert combined[1].status == sx.Status.VIOLATED


def test_shared_lanczos_reorthogonalizes_on_an_ill_conditioned_positive_matrix():
    n = 20
    basis, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(n, n)))
    spectrum = np.geomspace(1.0, 1e7, n)
    a = sx.dense(jnp.asarray((basis * spectrum) @ basis.T), sx.positive_definite)
    cg = sx.CG(preconditioner=sx.diag(jnp.arange(1.0, n + 1), sx.positive_definite))
    key = jax.random.key(1)
    estimate = sx.logdet(a, method=sx.SLQ(4, steps=n), key=key)
    joint = sx.plan((sx.solve(a, jnp.ones(n), method=cg), estimate), limits=NO_FORM)
    assert "shared_krylov" in joint.explain()
    _, draw = joint((sx.solve(a, jnp.ones(n), method=cg), estimate))
    standalone = sx.compute(estimate, limits=NO_FORM)
    assert draw.ok and standalone.ok
    starts = kernels.rademacher(key, shape=(n, 4), dtype=np.float64)
    samples = np.log(spectrum) @ np.abs(basis.T @ starts) ** 2
    np.testing.assert_allclose(draw.value, np.mean(samples), rtol=1e-9)
    np.testing.assert_allclose(draw.value, standalone.value, rtol=1e-9)
    np.testing.assert_allclose(
        draw.diagnostics.standard_error, standalone.diagnostics.standard_error, rtol=1e-9
    )


def test_joint_preconditioned_solve_and_truncated_slq_have_the_independent_derivatives():
    matrix = jnp.asarray(spd(4))
    direction = jnp.diag(jnp.array([-0.2, 1.5, 1.0, 0.1]))
    rhs = jnp.array([1.0, 2.0, -0.5, 0.75])
    cg = sx.CG(preconditioner=sx.diag(jnp.arange(1.0, 5.0), sx.positive_definite), rtol=1e-11)
    slq = sx.SLQ(3, steps=2)
    key = jax.random.key(2)

    def queries(t):
        a = sx.dense(matrix + t * direction, sx.positive_definite)
        return sx.solve(a, rhs, method=cg), sx.logdet(a, method=slq, key=key)

    joint = sx.plan(queries(0.0), limits=NO_FORM)
    assert "shared_krylov" in joint.explain()
    separate = [sx.plan(q, limits=NO_FORM) for q in queries(0.0)]

    def loss(t, grouped):
        qs = queries(t)
        x, estimate = joint(qs) if grouped else [p(q) for p, q in zip(separate, qs, strict=True)]
        return rhs @ x.value + estimate.value

    for transform in (jax.value_and_grad, lambda f: lambda t: jax.jvp(f, (t,), (1.0,))):
        actual = jax.jit(transform(lambda t: loss(t, True)))(0.2)
        expected = jax.jit(transform(lambda t: loss(t, False)))(0.2)
        np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_a_shared_coefficient_guard_keeps_the_single_action_batch():
    @reduction(Apply, batchable=True)
    def positive_entries(a: Diagonal, vector):
        valid = check(kernels.all(a.values > 0), sx.Status.VIOLATED)
        return guard(a.matvec(vector), valid)

    rules = Rules((shared_krylov, conjugate_gradients, logdet_slq, positive_entries))

    def questions(entries):
        a = sx.diag(jnp.array(entries), sx.positive_definite)
        return (
            sx.solve(a, jnp.ones(2), method=sx.CG(preconditioner=None)),
            sx.logdet(a, method=sx.SLQ(1, steps=2), key=jax.random.key(3)),
        )

    qs = questions([1.0, 2.0])
    plan = sx.plan(qs, rules=rules)
    assert_shared(plan, [sx.plan(q, rules=rules) for q in qs])
    assert all(answer.ok for answer in plan(qs))
    assert all(answer.status == sx.Status.VIOLATED for answer in plan(questions([-1.0, 2.0])))


def test_an_inadmissible_batch_leaves_unrelated_rule_choices_alone():
    @reduction(Apply)
    def guarded_action(a: Diagonal, vector):
        return guard(a.matvec(vector), check(kernels.all(kernels.abs(vector[0]) > 0.8)))

    @reduction(Trace)
    def sum_entries(a: Diagonal):
        return kernels.sum(a.values)

    # Each scalar query has two equally inexpensive candidates. Their 2**10
    # combinations cannot change whether the CG and SLQ directions may be batched.
    @reduction(Trace)
    def alternative_sum(a: Diagonal):
        return kernels.sum(a.values)

    rules = Rules(
        (
            shared_krylov,
            conjugate_gradients,
            logdet_slq,
            guarded_action,
            sum_entries,
            alternative_sum,
        )
    )
    a = sx.diag(jnp.ones(2), sx.positive_definite)
    queries = (
        sx.solve(a, jnp.array([1.0, 0.0]), method=sx.CG(preconditioner=None)),
        sx.logdet(a, method=sx.SLQ(1, steps=1), key=jax.random.key(3)),
        *(sx.trace(sx.diag(jnp.ones(i + 3))) for i in range(10)),
    )
    plan = sx.plan(queries, rules=rules, limits=sx.Limits(budget=300))
    assert "shared_krylov" not in plan.explain()
    x, estimate, *traces = plan(queries)
    assert x.ok and not estimate.ok
    np.testing.assert_array_equal([trace.value for trace in traces], np.arange(3, 13))


@pytest.mark.parametrize("coefficient_only", [False, True])
def test_a_scalar_specific_action_check_is_preserved(coefficient_only):
    @reduction(Apply)
    def guarded_vector(a: Diagonal, vector):
        value = a.matvec(vector)
        if vector.ndim == 1:
            observed = a.values[0] if coefficient_only else vector[0]
            return guard(value, check(kernels.abs(observed) > 0.8, sx.Status.VIOLATED))
        return value

    rules = Rules((shared_krylov, conjugate_gradients, logdet_slq, guarded_vector))
    a = sx.diag(jnp.array([0.5, 1.0]), sx.positive_definite)
    qs = (
        sx.solve(a, jnp.array([1.0, 0.0]), method=sx.CG(preconditioner=None)),
        sx.logdet(a, method=sx.SLQ(1, steps=1), key=jax.random.key(3)),
    )
    plan = sx.plan(qs, rules=rules)
    assert "shared_krylov" not in plan.explain()
    for query, answer in zip(qs, plan(qs), strict=True):
        assert answer.status == sx.compute(query, rules=rules).status


def test_different_coefficient_checks_on_scalar_and_matrix_actions_do_not_share():
    @reduction(Apply, batchable=True)
    def vector_action(a: Diagonal, vector):
        if vector.ndim != 1:
            raise Unsupported("requires one vector")
        return guard(a.matvec(vector), check(a.values[0] > 0.8, sx.Status.VIOLATED))

    @reduction(Apply, batchable=True)
    def matrix_action(a: Diagonal, vector):
        if vector.ndim != 2:
            raise Unsupported("requires a block")
        return a.matvec(vector)

    rules = Rules((shared_krylov, conjugate_gradients, logdet_slq, vector_action, matrix_action))
    a = sx.diag(jnp.array([0.5, 1.0]), sx.positive_definite)
    qs = (
        sx.solve(a, jnp.array([1.0, 0.0]), method=sx.CG(preconditioner=None)),
        sx.logdet(a, method=sx.SLQ(1, steps=1), key=jax.random.key(3)),
    )
    plan = sx.plan(qs, rules=rules)
    assert "shared_krylov" not in plan.explain()
    assert all(answer.status == sx.Status.VIOLATED for answer in plan(qs))


@pytest.mark.parametrize("one_per_shape", [True, False])
def test_a_shared_choice_label_does_not_identify_independent_action_rules(one_per_shape):
    def choices(a):
        return ((("coefficient", a), 0), (("coefficient", a), 1))

    @reduction(Apply, choices=choices, batchable=True)
    def chosen(a: Diagonal, vector, *, choice):
        if one_per_shape and vector.ndim != choice + 1:
            raise Unsupported("unavailable at this width")
        value = a.matvec(vector)
        return guard(value, check(a.values[0] > 0.8)) if choice == 0 else value

    rules = Rules((shared_krylov, conjugate_gradients, logdet_slq, chosen))
    a = sx.diag(jnp.array([0.5, 1.0]), sx.positive_definite)
    qs = (
        sx.solve(a, jnp.array([1.0, 0.0]), method=sx.CG(preconditioner=None)),
        sx.logdet(a, method=sx.SLQ(1, steps=1), key=jax.random.key(3)),
    )
    plan = sx.plan(qs, rules=rules)
    assert ("shared_krylov" not in plan.explain()) == one_per_shape
    for q, answer in zip(qs, plan(qs), strict=True):
        assert sx.compute(q, rules=rules).status == answer.status


def test_shared_actions_use_a_common_producer_even_when_an_incompatible_block_is_cheaper():
    @reduction(Apply, batchable=True)
    def block_only(a: Diagonal, vector):
        if vector.ndim != 2:
            raise Unsupported("requires a block")
        return a.matvec(vector)

    @reduction(Apply, batchable=True)
    def checked_entries(a: Diagonal, vector):
        value = a.matvec(vector)
        return guard(value, check(kernels.all(a.values > 0.8), sx.Status.VIOLATED))

    rules = Rules((shared_krylov, conjugate_gradients, logdet_slq, block_only, checked_entries))
    a = sx.diag(jnp.array([0.5, 1.0]), sx.positive_definite)
    queries = (
        sx.solve(a, jnp.ones(2), method=sx.CG(preconditioner=None)),
        sx.logdet(a, method=sx.SLQ(1, steps=2), key=jax.random.key(3)),
    )
    plan = sx.plan(queries, rules=rules)
    assert shared_krylov in plan.rules_used and checked_entries in plan.rules_used
    assert block_only not in plan.rules_used
    assert all(result.status == sx.Status.VIOLATED for result in plan(queries))


@pytest.mark.parametrize("coefficient_check", [False, True])
def test_a_nested_iteration_packs_only_column_independent_actions(coefficient_check):
    @reduction(Apply, batchable=coefficient_check)
    def checked_action(a: Diagonal, vector):
        source = a.values if coefficient_check else vector[0]
        valid = check(kernels.all(kernels.abs(source) > 0.8), sx.Status.VIOLATED)
        return guard(a.matvec(vector), valid)

    @sx.rules.fusion(shared_krylov.groups, producers=(conjugate_gradients,))
    def mapped_solve(a, queries):
        def solve_block(rhs):
            return kernels.batched_conjugate_gradient(
                lambda v: sx.rules.ask(sx.apply(a, v)),
                rhs,
                rtol=1e-12,
                atol=0.0,
                max_iterations=2,
                steps=0,
                probe_columns=0,
            ).value

        rhs = kernels.concatenate(tuple(q.vector[:, None] for q in queries), axis=1)
        image = kernels.map(solve_block, rhs[None, :, :], count=1)
        return tuple(image[0, :, i] for i in range(len(queries)))

    a = sx.diag(jnp.ones(2), sx.positive_definite)
    method = sx.CG(rtol=1e-12, max_iterations=2, preconditioner=None)
    queries = tuple(sx.solve(a, b, method=method) for b in jnp.eye(2))
    rules = Rules((checked_action, conjugate_gradients, mapped_solve))
    plan = sx.plan(queries, rules=rules)
    assert (mapped_solve in plan.rules_used) == coefficient_check
    first, second = plan(queries)
    assert first.ok
    assert second.status == (sx.Status.OK if coefficient_check else sx.Status.VIOLATED)


@pytest.fixture(autouse=False)
def precision():
    with jax.enable_x64():
        yield


@pytest.mark.usefixtures("precision")
def test_shifted_solves_share_the_krylov_space():
    diagonal = jnp.arange(1.0, 5.0)
    operator = sx.linear(
        lambda x, d: d * x, (4, 4), diagonal.dtype, sx.hermitian, inputs=(diagonal,)
    )
    rhs = jnp.ones(4)
    shifts = (0.5, 2.0)
    queries = sx.shifted_solves(
        operator, rhs, shifts, method=sx.CG(preconditioner=None, max_iterations=4, rtol=1e-12)
    )
    plan = sx.plan(queries, limits=sx.Limits(form=0))
    assert "shared_shifted_lanczos" in plan.explain()
    for result, shift in zip(plan(queries), shifts, strict=True):
        np.testing.assert_allclose(result.unwrap(), np.asarray(rhs) / (diagonal + shift))


@pytest.mark.parametrize(
    *representative_cases(("derivative_solver", [False, True]), ("quadratic", [False, True]))
)
def test_joint_plan_jit_grad_and_jvp_smoke(quadratic, derivative_solver):
    test_joint_plan_jit_grad_and_jvp(quadratic, derivative_solver)


@pytest.mark.parametrize(
    *representative_cases(
        ("collective", ["all", "max", "per_column", "per_column_max", "per_column_all"]),
        ("quadrature", [False, True]),
    )
)
def test_a_guard_on_an_action_direction_keeps_each_querys_status_smoke(quadrature, collective):
    test_a_guard_on_an_action_direction_keeps_each_querys_status(quadrature, collective)


@pytest.mark.parametrize(*representative_cases(("preconditioner", [None, "pivoted", "nystrom"])))
def test_joint_cg_and_slq_smoke(preconditioner):
    test_joint_cg_and_slq(preconditioner)


@pytest.mark.parametrize(*representative_cases(("incompatible", ["operator", "preconditioner"])))
def test_incompatible_queries_plan_independently_smoke(incompatible):
    test_incompatible_queries_plan_independently(incompatible)


@pytest.mark.parametrize(*representative_cases(("storage", ["dense", "kron", "sparse"])))
def test_pivoted_cholesky_cg_and_lobpcg_with_no_matrix_formation_smoke(storage):
    test_pivoted_cholesky_cg_and_lobpcg_with_no_matrix_formation(storage)
