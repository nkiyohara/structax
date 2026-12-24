"""Failure reporting at the concrete and traced value boundaries."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.checks import solve_tolerance


def test_warn_and_raise_share_root_tolerance():
    with stx.use_backend("numpy"):

        @stx.compute(errors="warn")
        def solve(d, b):
            return {
                "good": stx.solve(stx.diag(np.ones(4)), np.ones(4)),
                "bad": stx.solve(stx.diag(d), b),
            }

        args = np.array([1.0, 0.0, 2.0]), np.ones((3, 2))
        q = solve.build_queries(*args)
        plan = solve.plan(*args)
        compiled = plan.compile()
        with pytest.raises(stx.NumericalError) as failed:
            plan(q, errors="raise")
        message = str(failed.value)
        assert "output['bad']" in message and "UNRESOLVED" in message
        assert f"> tol={solve_tolerance(3, np.float64):.6g}" in message
        assert "Use higher precision" in message and "backward_error=" in message
        for call in (
            lambda: stx.compute(q, errors="warn"),
            lambda: solve(*args),
            lambda: plan(q, errors="warn"),
            lambda: compiled(q, errors="warn"),
        ):
            with pytest.warns(RuntimeWarning) as caught:
                answer = call()
            assert len(caught) == 1
            assert (
                str(caught[0].message)
                == message + " Inspect with stx.results(...) or pass errors='raise'."
            )
            assert np.isnan(answer["bad"]).all()
            np.testing.assert_array_equal(answer["good"], np.ones(4))
        with pytest.warns(RuntimeWarning) as caught:
            stx.values(plan.results(q), errors="warn")
        assert "tol=" not in str(caught[0].message)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            solve(np.ones(3), args[1])


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_warning_only_masks_failed_columns(dtype):
    status = np.array([0, 3, 1, 2, 1, 1, 1, 1, 1, 1, 1])
    diagnostics = stx.Diagnostics(
        backward_error=np.array([0, np.inf, np.nan, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]),
        origin="outer solve",
    )
    result = stx.Result(np.ones((2, 11), dtype=dtype), status, diagnostics)
    with pytest.warns(RuntimeWarning) as caught:
        values = stx.values({"x": result}, errors="warn")["x"]
    message = str(caught[0].message)
    assert "VIOLATED" in message and "origin='outer solve'" in message
    assert "failed columns=10, indices=[1, 2, 3, 4, 5, 6, 7, 8]" in message
    assert "backward_error=0.5" in message
    assert values.dtype == dtype and np.isnan(values[:, 1:]).all()
    np.testing.assert_array_equal(values[:, 0], np.ones(2))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_traced_warn_is_callback_free(dtype):
    @stx.compute(errors="warn")
    def solve(d):
        return stx.solve(stx.diag(d), jnp.ones_like(d))

    d = jnp.array([1.0, 0.0], dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        compiled = jax.jit(solve)
        assert "callback" not in str(jax.make_jaxpr(solve)(d))
        assert "callback" not in compiled.lower(d).as_text()
        assert np.isnan(compiled(d)).all()


@pytest.mark.parametrize("dtype", [jnp.bool_, jnp.int32])
def test_exact_values_still_raise(dtype):
    def project(status):
        result = stx.Result(jnp.asarray(1, dtype=dtype), status, stx.Diagnostics())
        return stx.values(result, errors="warn")

    failure = jnp.asarray(3)
    with pytest.warns(RuntimeWarning, match="VIOLATED"), pytest.raises(stx.NumericalError):
        project(failure)
    compiled = jax.jit(project)
    assert compiled(jnp.asarray(0)) == 1
    with pytest.raises(RuntimeError, match="VIOLATED"):
        compiled(failure).block_until_ready()


def test_cond_different_lstsq_sizes_share_result_layout():
    def fit(n):
        return stx.results(stx.lstsq(stx.dense(jnp.eye(n, 2)), jnp.ones(n)))

    @jax.jit
    def choose(pred):
        return jax.lax.cond(pred, lambda: fit(3), lambda: fit(5))

    for flag in (True, False):
        answer = choose(flag)
        assert answer.ok
        np.testing.assert_allclose(answer.value, [1.0, 1.0])


def test_zero_backward_error_never_implies_a_violated_tolerance():
    with stx.use_backend("numpy"):
        q = stx.solve(stx.diag(np.array([-1.0, 2.0]), stx.positive_definite), np.ones(2))
        with pytest.warns(RuntimeWarning, match="VIOLATED.*backward_error=0 <= tol="):
            assert np.isnan(stx.compute(q, errors="warn")).all()
        with pytest.warns(RuntimeWarning) as caught:
            assert np.isnan(stx.compute(q, errors="warn", verify_residuals=False)).all()
        assert "tol=" not in str(caught[0].message)


def test_exact_query_warns_then_raises():
    with stx.use_backend("numpy"):
        q = stx.linalg.inertia(stx.dense(np.diag([np.nan, 1.0]), stx.hermitian))
        with pytest.warns(RuntimeWarning, match="UNRESOLVED"), pytest.raises(stx.NumericalError):
            stx.compute(q, errors="warn")


@pytest.mark.torch
def test_graph_replay_stays_silent_on_concrete_tensors():
    torch = pytest.importorskip("torch")

    @stx.compute(errors="warn")
    def solve(d, b):
        return stx.solve(stx.diag(d), b)

    d, b = torch.tensor([0.0, 1.0]), torch.ones(2)
    for fn in (solve, solve.with_options(verify_residuals=False)):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            compiled = torch.compile(fn, fullgraph=True, backend="eager", isolate_recompiles=True)
            assert compiled(d, b).isnan().all()
            assert compiled(b, b).isfinite().all()
        with pytest.warns(RuntimeWarning, match="UNRESOLVED"):
            assert fn(d, b).isnan().all()


@pytest.mark.parametrize("dtype", [jnp.bool_, jnp.int32])
def test_nan_policy_checks_exact_status_under_jit(dtype):
    def project(status):
        return stx.values(
            stx.Result(jnp.asarray(1, dtype=dtype), status, stx.Diagnostics()), errors="nan"
        )

    compiled = jax.jit(project)
    assert compiled(jnp.asarray(0)) == 1
    with pytest.raises(RuntimeError, match="VIOLATED"):
        compiled(jnp.asarray(3)).block_until_ready()


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ["bool", "int32"])
def test_nan_policy_checks_exact_status_on_graph_replay(dtype):
    torch = pytest.importorskip("torch")

    def project(value, status):
        return stx.values(stx.Result(value, status, stx.Diagnostics()), errors="nan")

    value = torch.ones((), dtype=getattr(torch, dtype))
    compiled = torch.compile(project, backend="aot_eager", fullgraph=True)
    assert compiled(value, torch.tensor(0)) == 1
    with pytest.raises(RuntimeError, match="Structax result failed"):
        compiled(value, torch.tensor(3))


def test_nan_policy_checks_inertia_on_each_call(backend):
    def query(d):
        return stx.linalg.inertia(stx.dense(backend.array(np.diag(d)), stx.hermitian))

    good = query([2.0, -1.0])
    bad = query([2.0, np.nan])
    plan = stx.plan(good)
    options = {"backend": "eager", "fullgraph": True} if backend.name == "torch" else {}
    for run in (stx.compute, plan, plan.compile(**options)):
        np.testing.assert_array_equal(run(good, errors="nan"), [1, 1, 0])
        with pytest.raises(stx.NumericalError, match="UNRESOLVED"):
            run(bad, errors="nan")
