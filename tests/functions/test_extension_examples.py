"""Exercise four narrow contracts without enabling the experimental rules by default."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as s
from structax.api import experimental as ex
from structax.families.chain import Boundary, ChainComplex, triangle
from structax.planner.share import uses


def count(plan, name):
    return sum(i.op == name for i in plan._program.body)


@pytest.mark.parametrize("dense", [True, False])
def test_lazy_projector_closed_left_open_right(dense):
    with s.use_backend("numpy"):
        d = np.array([1.0, 2.0, 2.0, 3.0])
        a = s.dense(np.diag(d), s.hermitian) if dense else s.diag(d, s.hermitian)
        p = ex.spectral_projector(a, interval=(2, 3))
        b = np.arange(4.0)
        q = p @ b, s.trace(p), (p @ a @ p) @ b
        plan = s.plan(q, library=ex.library, limits=s.Limits(max_dense_entries=16 if dense else 0))
        y, tr, z = plan(q)
        np.testing.assert_allclose(y, [0, 1, 2, 0])
        np.testing.assert_allclose(tr, 2)
        np.testing.assert_allclose(z, 2 * y)
        assert count(plan, "eigh") == int(dense)
        for interval in [(3, 3), (2, np.nan)]:
            with pytest.raises(ValueError):
                ex.spectral_projector(a, interval=interval)
        with pytest.raises(ValueError, match="Hermitian"):
            ex.spectral_projector(s.dense(np.eye(2)), interval=(0, 1))


def test_refinement_precision_factor_reuse_and_failure_isolation():
    with s.use_backend("numpy"):
        a = np.array([[2.0, 0.25], [0.25, 3.0]], np.float32)
        b = np.eye(2, dtype=np.float32)

        def query(b, **kwargs):
            return s.solve(
                s.dense(a, s.positive_definite), b, method=ex.IterativeRefinement(**kwargs)
            )

        q = query(b)
        plan = s.plan(
            q, library=ex.library, limits=s.Limits(working_dtype="float64", max_dense_entries=0)
        )
        assert count(plan, "cholesky") == 1
        y = plan(q)
        assert y.dtype == a.dtype
        for i in plan._program.body:
            if i.op in ("cholesky", "solve_triangular"):
                assert i.outputs[0].dtype == np.float32
            elif i.op == "matmul":
                assert i.outputs[0].dtype == np.float64
        np.testing.assert_array_equal(y, np.linalg.inv(a.astype(float)).astype(a.dtype))
        failed = s.results(
            query(np.array([[0.0, 1.0], [0.0, 1.0]]), corrections=1, rtol=0), library=ex.library
        )
        np.testing.assert_array_equal(failed.status, [s.Status.OK, s.Status.NOT_CONVERGED])
        for args in [
            dict(corrections=0),
            dict(factor_dtype="float64", residual_dtype="float32"),
            dict(residual_dtype="int32"),
            dict(rtol=-1),
        ]:
            with pytest.raises(ValueError):
                ex.IterativeRefinement(**args)
        with pytest.raises(s.PlanningError):
            s.plan(s.solve(s.dense(a), b, method=ex.IterativeRefinement()), library=ex.library)


def test_refinement_uses_solved_equation_for_batched_reverse_mode():
    with s.use_backend("jax"):
        a = jnp.array([[2.0, 0.1], [0.1, 3.0]])

        def loss(a):
            q = s.solve(
                s.dense(a, s.positive_definite), jnp.ones(2), method=ex.IterativeRefinement()
            )
            return s.compute(q, library=ex.library).sum()

        batch = jnp.stack((a, 2 * a))
        x = np.linalg.inv(batch) @ np.ones(2)
        np.testing.assert_allclose(
            jax.jit(jax.vmap(jax.grad(loss)))(batch), -x[:, :, None] * x[:, None, :], rtol=1e-10
        )


def test_exponential_actions_share_compatible_bases_and_keep_local_status():
    with s.use_backend("numpy"), np.errstate(over="ignore", invalid="ignore"):
        d = np.array([2.0, 3.0, 4.0])
        a = s.diag(d, s.hermitian)
        b = np.ones(3)

        def actions(x, steps, *times):
            return ex.exp_action(a, x, steps=steps, times=times)

        q = actions(b, 3, 0, 0.1, 0.2, 1e3)
        limits = s.Limits(max_dense_entries=0)
        plan = s.plan(q, library=ex.library, limits=limits)
        assert count(plan, "arnoldi_projection") == count(plan, "eigh") == 1
        (basis,) = (u for u in uses(plan._assembled) if u.operation == "arnoldi_projection")
        (guarded_basis,) = (
            u
            for u in uses(plan._assembled)
            if u.operation == "guard" and u.reads[0] == basis.writes[0]
        )
        assert guarded_basis.references[0] >= 3
        distinct = tuple(actions(b.copy(), 3, t)[0] for t in (0.1, 0.2, 1e3))
        separate = s.plan(distinct, library=ex.library, limits=limits)
        assert count(separate, "arnoldi_projection") == 3
        assert int(plan._program.work.flops) < int(separate._program.work.flops)
        stored = int(plan._program.work.stored_entries)
        assert 0 < stored < int(separate._program.work.stored_entries)
        with pytest.raises(s.PlanningError):
            s.plan(
                q,
                library=ex.library,
                limits=s.Limits(max_dense_entries=0, max_stored_entries=stored - 1),
            )
        out = plan.results(q)
        for time, result in zip((0, 0.1, 0.2), out[:3], strict=True):
            assert result.status == s.Status.OK
            np.testing.assert_allclose(result.value, np.exp(time * d))
        assert out[-1].status != s.Status.OK
        other = q[:2] + actions(b.copy(), 3, 0.3) + actions(b, 1, 0.4)
        plan = s.plan(other, library=ex.library, limits=limits)
        assert count(plan, "arnoldi_projection") == 3
        assert plan.results(other)[-1].status != s.Status.OK
        for times in ((), (np.inf,)):
            with pytest.raises(ValueError):
                actions(b, 2, *times)


def test_boundary_of_boundary_and_boundary_adjoint():
    with s.use_backend("numpy"):
        c = triangle()
        x = np.array([1.0, 2.0, 4.0])
        y = np.array([3.0, 5.0, 8.0])
        z, u, v = s.compute(
            ((c.edges @ c.faces) @ np.ones(1), c.edges @ x, c.edges.H @ y),
            limits=s.Limits(max_dense_entries=0),
        )
        np.testing.assert_array_equal(z, 0)
        matrix = np.array([[-1.0, -1.0, 0.0], [1.0, 0.0, -1.0], [0.0, 1.0, 1.0]])
        np.testing.assert_array_equal(u, matrix @ x)
        np.testing.assert_array_equal(v, matrix.T @ y)
        np.testing.assert_equal(u @ y, x @ v)
        with pytest.raises(ValueError, match="compose to zero"):
            ChainComplex(c.edges, Boundary(3, (((0, 1),),)))
        with pytest.raises(ValueError, match="Incompatible"):
            ChainComplex(c.edges, c.edges.H)
        for index, sign in ((-1, 1), (1, 0), (3, 1)):
            with pytest.raises(ValueError):
                Boundary(3, (((index, sign),),))


def test_projector_endpoints_are_part_of_the_portable_identity(tmp_path):
    with s.use_backend("numpy"):
        a = s.diag(np.array([1.0, 2.0, 3.0]), s.hermitian)
        b = np.ones(3)
        for interval, expected in [((1, 2), [1, 0, 0]), ((2, 4), [0, 1, 1])]:
            for _ in range(2):
                q = ex.spectral_projector(a, interval=interval) @ b
                p = s.plan(q, library=ex.library, cache=tmp_path)
                np.testing.assert_allclose(p(q), expected)
        assert len(list(tmp_path.glob("*.json"))) == 2


@pytest.mark.usefixtures("jax_x64_disabled")
def test_refinement_rejects_missing_residual_precision_during_planning():
    with s.use_backend("jax"):
        a = s.dense(jnp.eye(3, dtype=jnp.float32), s.positive_definite)
        b = jnp.ones(3, dtype=jnp.float32)
        with pytest.raises(s.PlanningError, match="jax_enable_x64"):
            s.plan(s.solve(a, b, method=ex.IterativeRefinement()), library=ex.library)
        q = s.solve(a, b, method=ex.IterativeRefinement(residual_dtype="float32"))
        np.testing.assert_array_equal(s.compute(q, library=ex.library), b)
