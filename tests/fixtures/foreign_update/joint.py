"""Public builder, independent dense reference and portable two-output plan."""

import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.checks import solve_error_bounds
from structax.integrations.selected_diagonal import query_selected_diagonal
from structax.ir.program import live
from structax.serialization import load_plan, save_plan

from . import Update, library

LIMITS = stx.Limits(max_dense_entries=4, max_column_loops=0)


def queries(theta, b, u):
    d = stx.diag(jnp.exp(theta), stx.positive_definite)
    selection = stx.selection(jnp.array([2, 2, 0]), 6, like=b)
    return stx.solve(d + Update(u), b), selection @ d @ b


def check_dependencies(plan):
    objective = plan.objective
    assert objective.optimize == "joint" and objective.argnums == (0,)
    assert not objective.widened
    assert [origin.arguments for origin in objective.origins] == [{0}, {2}, {1}]
    assert plan.joint_cost.selected == objective.selected == (0,)
    assert int(plan.joint_cost.reverse.flops) > 0


def check_plan(plan, integrated):
    assert plan.limits == LIMITS
    check_dependencies(plan)
    assert "woodbury" in {rule.name for rule in plan.rules_used}
    assert (query_selected_diagonal in plan.rules_used) == integrated
    program = plan._program
    operations = [ins.op for ins in program.body]
    assert operations.count("gram_action") == 1
    assert operations.count("lu") == 1
    # Follow both public outputs back to the same diagonal check and RHS.
    solution, action = program.results[:2]
    solve_path, solve_inputs = live(program.body, [solution.value])
    action_path, action_inputs = live(program.body, [action.value])
    diagonal, _, rhs = program.inputs[:3]
    assert set(solve_inputs) & set(action_inputs) == {diagonal, rhs}
    (check,) = [i for i in program.body if i.op == "isfinite" and i.inputs == (diagonal,)]
    assert check in solve_path and check in action_path
    assert sum(i.op == "gather" for i in action_path) == (2 if integrated else 1)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)


def check_gradients(build, args, d, a, x, selection):
    g = np.arange(1.0, 7.0)
    h = np.array([2.0, -0.5, 3.0])
    z = np.linalg.solve(a.T, g)
    w = selection.T @ h
    expected_theta = d * (np.asarray(args[1]) * w - x * z)
    expected_b = z + d * w

    def loss(theta, b, u, *, detach=False):
        solution, action = build(jax.lax.stop_gradient(theta) if detach else theta, b, u)
        return g @ solution + h @ action, (solution, action)

    grad = jax.grad(loss, (0, 1), has_aux=True)
    for evaluate in (grad, jax.jit(grad, static_argnames=("detach",))):
        (dt, db), (solution, action) = evaluate(*args)
        close(solution, x)
        close(action, selection @ (d * np.asarray(args[1])))
        close(db, expected_b)
        close(dt, expected_theta)

        # Only the theta derivative is broken. Require the very same comparison to fail.
        (broken, db), (solution, action) = evaluate(*args, detach=True)
        close(solution, x)
        close(action, selection @ (d * np.asarray(args[1])))
        close(db, expected_b)
        np.testing.assert_array_equal(broken, np.zeros_like(expected_theta))
        with pytest.raises(AssertionError):
            close(broken, expected_theta)


def exercise(mode, integrated):
    route = "integrated" if integrated else "generic"
    lib = library()
    if not integrated:
        lib = stx.rules.Library(
            *(p for p in lib.providers if query_selected_diagonal not in p.rules)
        )
        assert query_selected_diagonal not in lib.rules
    theta = jnp.linspace(-1.0, 1.0, 6)
    u = jnp.arange(12.0).reshape(6, 2) / 30
    b = jnp.arange(1.0, 7.0) if mode == "save" else jnp.array([7.0, -4.0, 2.0, 1.0, -3.0, 9.0])
    args = theta, b, u
    d = np.exp(np.asarray(theta))
    a = np.diag(d) + np.asarray(u) @ np.asarray(u).T
    x = np.linalg.solve(a, np.asarray(b))
    selection = np.eye(6)[[2, 2, 0]]

    if mode == "save":
        build = stx.compute(queries, library=lib, limits=LIMITS, optimize="joint", argnums=0)
        plan = build.plan(*args)
        check_plan(plan, integrated)
        check_gradients(build, args, d, a, x, selection)
        save_plan(plan, "pair.json", library=lib)

        @stx.compute(library=lib, limits=LIMITS, optimize="joint", argnums=0)
        def constant(theta, b, u):
            return queries(jnp.linspace(-1.0, 1.0, 6), b, u)

        unconnected = constant.plan(*args)
        assert unconnected.objective.selected == ()
        with pytest.raises(AssertionError):
            check_dependencies(unconnected)
        print(f"completed save {route}")
        return

    without_kernel = stx.rules.Library(
        *(
            replace(p, kernels=kernels.Kernels()) if p.id == "foreign.update" else p
            for p in lib.providers
        )
    )
    with pytest.raises(ValueError, match="fingerprint"):
        load_plan("pair.json", library=without_kernel)
    incomplete = stx.compute(
        queries, library=without_kernel, limits=LIMITS, optimize="joint", argnums=0
    )
    with pytest.raises(stx.PlanningError):
        incomplete.plan(*args)
    plan = load_plan("pair.json", library=lib)
    check_plan(plan, integrated)
    pair = queries(*args)
    solution, action = plan.results(pair)
    actual = solution.unwrap()
    close(actual, x)
    close(action.unwrap(), selection @ (d * np.asarray(b)))
    # Re-evaluate the original action in its original order, without Woodbury factors.
    residual = jnp.linalg.norm(b - (jnp.exp(theta) * actual + u @ (u.T @ actual)))
    report = solve_error_bounds(solution)
    assert report.forward_error_upper is None
    assert report.missing == "missing inverse norm upper bound"
    assert 0 < float(residual) < 1e-12
    np.testing.assert_allclose(report.residual_norm, residual, rtol=1e-12, atol=0)
    close(solution.diagnostics.rhs_norm, np.linalg.norm(b))
    # A separate caller premise follows from A >= min(d) I since U U^T is PSD.
    supported = solve_error_bounds(solution, inverse_norm_upper=1 / d.min())
    assert supported.missing is None
    np.testing.assert_allclose(
        supported.forward_error_upper, residual / d.min(), rtol=1e-12, atol=0
    )
    print(f"completed restore {route}")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    with stx.use_backend("jax"):
        exercise(sys.argv[1], sys.argv[2] == "integrated")
