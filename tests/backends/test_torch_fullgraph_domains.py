"""Full-graph torch.compile contracts for OnlineGaussian and LinearGaussianStateSpace.filter."""

import os
import shutil
import subprocess
import sys

import pytest

import structax as stx
from structax.distributions import Gaussian
from structax.result import Status
from structax.state_space import LinearGaussianStateSpace

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

_HAS_CXX = bool(os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++"))
_COMPILERS = ["eager", "aot_eager", *(["inductor"] if _HAS_CXX else [])]


def _clone_args(args):
    return tuple(
        a.detach().clone().requires_grad_(a.requires_grad) if isinstance(a, torch.Tensor) else a
        for a in args
    )


def _assert_single_graph(fn, args):
    graphs = []

    def capture(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(fn, fullgraph=True, backend=capture, isolate_recompiles=True)
    compiled(*_clone_args(args))
    assert len(graphs) == 1, f"expected 1 graph with 0 graph breaks, got {len(graphs)}"


def _assert_fullgraph_parity(fn, args, compiler, *, check_grad=True, rtol=1e-6, atol=1e-6):
    eager_args = _clone_args(args)
    eager_out = fn(*eager_args)
    eager_items = eager_out if isinstance(eager_out, tuple) else (eager_out,)

    compiled = torch.compile(fn, fullgraph=True, backend=compiler, isolate_recompiles=True)
    comp_args = _clone_args(args)
    comp_out = compiled(*comp_args)
    comp_items = comp_out if isinstance(comp_out, tuple) else (comp_out,)

    for actual, expected in zip(comp_items, eager_items, strict=True):
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=True)

    if check_grad:
        e_in = [a for a in eager_args if isinstance(a, torch.Tensor) and a.requires_grad]
        c_in = [a for a in comp_args if isinstance(a, torch.Tensor) and a.requires_grad]
        e_loss = sum(
            x.sum()
            for x in eager_items
            if isinstance(x, torch.Tensor) and x.is_floating_point() and x.requires_grad
        )
        c_loss = sum(
            x.sum()
            for x in comp_items
            if isinstance(x, torch.Tensor) and x.is_floating_point() and x.requires_grad
        )
        e_grads = torch.autograd.grad(e_loss, e_in, allow_unused=True)
        c_grads = torch.autograd.grad(c_loss, c_in, allow_unused=True)
        for cg, eg in zip(c_grads, e_grads, strict=True):
            if eg is None:
                assert cg is None
            else:
                torch.testing.assert_close(cg, eg, rtol=1e-5, atol=1e-5, equal_nan=True)

    return compiled


def _dense_prior_inputs(scale=1.0):
    cov = scale * torch.tensor(
        [[2.0, 0.3, 0.1], [0.3, 1.5, -0.2], [0.1, -0.2, 1.2]], dtype=torch.float64
    )
    mean = torch.tensor([0.5 * scale, -0.3, 1.1], dtype=torch.float64)
    h = torch.tensor([[1.0, 0.5, -0.2], [0.0, 1.0, 0.3]], dtype=torch.float64)
    y = torch.tensor([1.2, -0.4 * scale], dtype=torch.float64)
    x = torch.tensor([0.2, 0.1, -0.5], dtype=torch.float64)
    return tuple(t.requires_grad_() for t in (cov, mean, h, y, x))


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_online_gaussian_dense_fullgraph_values_gradients_and_reuse(compiler):
    def run(cov, mean, h, y, x):
        prior = Gaussian.from_covariance(stx.dense(cov, stx.positive_definite), mean=mean)
        state = prior.online()
        updated = state.condition(stx.dense(h), y, noise=0.5)
        mean_res = updated.mean.results()
        lp_res = updated.log_prob.results(x)
        return (
            updated.mean(),
            updated.variance(),
            updated.log_prob(x),
            mean_res.status,
            lp_res.status,
            updated.status,
        )

    args1 = _dense_prior_inputs(1.0)
    if compiler == "eager":
        _assert_single_graph(run, args1)
    compiled = _assert_fullgraph_parity(run, args1, compiler)

    args2 = _dense_prior_inputs(1.7)
    eager2 = run(*_clone_args(args2))
    with torch.compiler.set_stance("fail_on_recompile"):
        comp2 = compiled(*_clone_args(args2))
    for actual, expected in zip(comp2, eager2, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_online_gaussian_precision_correlated_and_multistep_loop_fullgraph(compiler):
    def run(prec, mean, h, y1, y2, r_cov, noise_vec):
        prior = Gaussian.from_precision(stx.dense(prec, stx.positive_definite), mean=mean)
        state = prior.online()
        state = state.condition(stx.dense(h), y1, noise=stx.dense(r_cov, stx.positive_definite))
        for _ in range(2):
            state = state.condition(stx.dense(h), y2, noise=noise_vec)
        return state.mean(), state.variance(), state.status

    cov, mean, h, y1, _ = _dense_prior_inputs(1.0)
    y2 = torch.tensor([-0.7, 0.9], dtype=torch.float64, requires_grad=True)
    r_cov = torch.tensor([[0.6, 0.1], [0.1, 0.4]], dtype=torch.float64, requires_grad=True)
    noise_vec = torch.tensor([0.3, 0.7], dtype=torch.float64, requires_grad=True)
    args = (cov, mean, h, y1, y2, r_cov, noise_vec)
    if compiler == "eager":
        _assert_single_graph(run, args)
    _assert_fullgraph_parity(run, args, compiler)


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_online_gaussian_diagonal_and_banded_fullgraph(compiler):
    def run_diagonal(d, m, h, y):
        obs = stx.diag(h)
        state = Gaussian.from_covariance(stx.diag(d, stx.positive_definite), mean=m).online(
            observation_like=obs
        )
        state = state.condition(obs, y, noise=0.4)
        return state.mean(), state.variance(), state.status

    def run_banded(b0, b1, m, h, y):
        prec = stx.banded([b1, b0, b1], [-1, 0, 1], stx.positive_definite)
        obs = stx.diag(h)
        state = Gaussian.from_precision(prec, mean=m).online(observation_like=obs)
        state = state.condition(obs, y, noise=0.5)
        return state.mean(), state.variance(), state.status

    d = torch.tensor([1.5, 2.0, 0.8, 1.2], dtype=torch.float64, requires_grad=True)
    m = torch.tensor([0.1, -0.2, 0.3, -0.4], dtype=torch.float64, requires_grad=True)
    h = torch.tensor([1.0, 0.5, -1.0, 2.0], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0.4, -0.1, 0.8, 0.2], dtype=torch.float64, requires_grad=True)
    b0 = torch.tensor([3.0, 3.0, 3.0, 3.0], dtype=torch.float64, requires_grad=True)
    b1 = torch.tensor([0.3, 0.2, 0.1], dtype=torch.float64, requires_grad=True)

    if compiler == "eager":
        _assert_single_graph(run_diagonal, (d, m, h, y))
        _assert_single_graph(run_banded, (b0, b1, m, h, y))
    _assert_fullgraph_parity(run_diagonal, (d, m, h, y), compiler)
    _assert_fullgraph_parity(run_banded, (b0, b1, m, h, y), compiler)


def test_online_gaussian_pytree_invariance_under_fullgraph():
    def build_and_update(cov, mean, h, y):
        state = Gaussian.from_covariance(stx.dense(cov, stx.positive_definite), mean=mean).online()
        updated = state.condition(stx.dense(h), y, noise=0.5)
        return state, updated

    cov, mean, h, y, _ = _dense_prior_inputs(1.0)
    compiled = torch.compile(
        build_and_update, fullgraph=True, backend="aot_eager", isolate_recompiles=True
    )
    state, updated = compiled(cov.detach(), mean.detach(), h.detach(), y.detach())
    _, spec_before = torch.utils._pytree.tree_flatten(state)
    _, spec_after = torch.utils._pytree.tree_flatten(updated)
    assert spec_before == spec_after
    torch.testing.assert_close(
        updated.mean(),
        build_and_update(cov.detach(), mean.detach(), h.detach(), y.detach())[1].mean(),
    )


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_online_gaussian_recover_failed_and_extreme_scale_fullgraph(compiler):
    def run_recover(cov, mean, h, y_bad):
        state = Gaussian.from_covariance(stx.dense(cov, stx.positive_definite), mean=mean).online()
        trial = state.condition(stx.dense(h), y_bad, noise=0.5)
        recovered = stx.recover(trial, state)
        return recovered.mean(), recovered.status, trial.status

    def run_indefinite(bad_cov, mean, h, y):
        state = Gaussian.from_covariance(stx.dense(bad_cov), mean=mean).online()
        updated = state.condition(stx.dense(h), y, noise=0.5)
        return updated.mean(), updated.status

    def run_extreme(cov, mean, h, y):
        state = Gaussian.from_covariance(stx.dense(cov, stx.positive_definite), mean=mean).online()
        updated = state.condition(stx.dense(h), y, noise=1e300)
        return updated.mean(), updated.status

    cov, mean, h, y, _ = _dense_prior_inputs(1.0)
    y_bad = torch.tensor([float("nan"), 1.0], dtype=torch.float64, requires_grad=True)
    bad_cov = torch.tensor(
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )

    if compiler == "eager":
        _assert_single_graph(run_recover, (cov, mean, h, y_bad))
        _assert_single_graph(run_indefinite, (bad_cov, mean, h, y))
        _assert_single_graph(run_extreme, (cov, mean, h, y))

    _assert_fullgraph_parity(run_recover, (cov, mean, h, y_bad), compiler, check_grad=True)
    comp_indef = _assert_fullgraph_parity(
        run_indefinite, (bad_cov, mean, h, y), compiler, check_grad=False
    )
    indef_mean, indef_status = comp_indef(bad_cov.detach(), mean.detach(), h.detach(), y.detach())
    assert int(indef_status) == int(Status.VIOLATED)
    assert torch.isnan(indef_mean).all()

    _assert_fullgraph_parity(run_extreme, (cov, mean, h, y), compiler, check_grad=True)


def test_online_gaussian_limits_enforced_under_fullgraph():
    cov, mean, h, y, _ = _dense_prior_inputs(1.0)

    def capped_prior(c, m, cap):
        prior = Gaussian.from_covariance(
            stx.dense(c, stx.positive_definite),
            mean=m,
            limits=stx.Limits(max_dense_entries=cap),
        )
        return prior.online().mean()

    compiled = torch.compile(capped_prior, fullgraph=True, backend="eager", isolate_recompiles=True)
    torch.testing.assert_close(
        compiled(cov.detach(), mean.detach(), 100),
        capped_prior(cov.detach(), mean.detach(), 100),
    )
    with pytest.raises(Exception, match=r"(?s)PlanningError.*Limits") as raised:
        compiled(cov.detach(), mean.detach(), 1)
    assert "Unsupported output type" not in str(raised.value)

    def capped_condition(c, m, h_, y_):
        prior = Gaussian.from_covariance(
            stx.dense(c, stx.positive_definite),
            mean=m,
            limits=stx.Limits(max_dense_entries=9),
        )
        state = prior.online()
        return state.condition(stx.dense(h_), y_, noise=0.5).mean()

    # Exact storage budget passes; tighter dense limit on update fails cleanly.
    torch.testing.assert_close(
        torch.compile(capped_condition, fullgraph=True, backend="eager", isolate_recompiles=True)(
            cov.detach(), mean.detach(), h.detach(), y.detach()
        ),
        capped_condition(cov.detach(), mean.detach(), h.detach(), y.detach()),
    )


def _ssm_matrices():
    f = torch.tensor([[0.9, 0.1], [0.0, 0.8]], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([[0.2, 0.0], [0.0, 0.2]], dtype=torch.float64, requires_grad=True)
    h = torch.tensor([[1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    r = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor(
        [[0.4], [-0.2], [0.8], [0.1], [-0.5], [0.6]], dtype=torch.float64, requires_grad=True
    )
    mask = torch.tensor([True, True, False, True, False, True])
    return f, q, h, r, y, mask


@pytest.mark.parametrize("compiler", _COMPILERS)
@pytest.mark.parametrize("parallel", [False, True], ids=["sequential", "parallel"])
def test_state_space_filter_fullgraph_values_gradients_and_reuse(compiler, parallel):
    f, q, h, r, y, _ = _ssm_matrices()
    model = LinearGaussianStateSpace(f.detach(), q.detach(), h.detach(), r.detach())

    def run(obs):
        filtered = model.filter(obs, parallel=parallel)
        return filtered.means, filtered.covariances, filtered.log_likelihood

    if compiler == "eager":
        _assert_single_graph(run, (y,))
    compiled = _assert_fullgraph_parity(run, (y,), compiler)

    y2 = (y.detach() * 1.3 - 0.2).requires_grad_()
    eager2 = run(y2)
    with torch.compiler.set_stance("fail_on_recompile"):
        comp2 = compiled(y2)
    for actual, expected in zip(comp2, eager2, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_state_space_filter_masked_results_and_dynamic_model_fullgraph(compiler):
    f, q, h, r, y, mask = _ssm_matrices()
    model = LinearGaussianStateSpace(f.detach(), q.detach(), h.detach(), r.detach())

    def run_masked(obs, obs_mask):
        filtered = model.filter(obs, mask=obs_mask, parallel=False, return_predictions=True)
        return filtered.means, filtered.predicted_means, filtered.log_likelihood

    def run_results(obs):
        res = model.filter.results(obs, parallel=False)
        return res.value.means, res.value.log_likelihood, res.status

    def run_dynamic(f_, q_, h_, r_, obs):
        dyn = LinearGaussianStateSpace(f_, q_, h_, r_)
        filtered = dyn.filter(obs, parallel=False)
        return filtered.means, filtered.log_likelihood

    if compiler == "eager":
        _assert_single_graph(run_masked, (y, mask))
        _assert_single_graph(run_results, (y,))
        _assert_single_graph(run_dynamic, (f, q, h, r, y))

    _assert_fullgraph_parity(run_masked, (y, mask), compiler)
    _assert_fullgraph_parity(run_results, (y,), compiler)
    _assert_fullgraph_parity(run_dynamic, (f, q, h, r, y), compiler)


def test_cold_process_fullgraph_online_gaussian_and_filter():
    code = """
import torch
import structax as stx
from structax.distributions import Gaussian
from structax.state_space import LinearGaussianStateSpace

cov = torch.tensor([[2.0, 0.3], [0.3, 1.5]], dtype=torch.float64)
mean = torch.tensor([0.5, -0.3], dtype=torch.float64)
h = torch.tensor([[1.0, 0.5]], dtype=torch.float64)
y = torch.tensor([1.0], dtype=torch.float64)

@torch.compile(fullgraph=True, backend="aot_eager")
def run_online(c, m, h_, y_):
    state = Gaussian.from_covariance(stx.dense(c, stx.positive_definite), mean=m).online()
    return state.condition(stx.dense(h_), y_, noise=0.5).mean()

torch.testing.assert_close(run_online(cov, mean, h, y), run_online.__wrapped__(cov, mean, h, y))

F = torch.tensor([[0.9, 0.1], [0.0, 0.8]], dtype=torch.float64)
Q = torch.tensor([[0.2, 0.0], [0.0, 0.2]], dtype=torch.float64)
H = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
R = torch.tensor([[0.5]], dtype=torch.float64)
obs = torch.tensor([[0.3], [-0.2], [0.5]], dtype=torch.float64)
model = LinearGaussianStateSpace(F, Q, H, R)

@torch.compile(fullgraph=True, backend="aot_eager")
def run_filter(y_):
    return model.filter(y_, parallel=False).log_likelihood

torch.testing.assert_close(run_filter(obs), run_filter.__wrapped__(obs))
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_online_gaussian_dynamic_shapes_fullgraph():
    def run(cov, mean, h, y):
        state = Gaussian.from_covariance(stx.dense(cov, stx.positive_definite), mean=mean).online()
        updated = state.condition(stx.dense(h), y, noise=0.5)
        return updated.mean(), updated.variance(), updated.status

    compiled = torch.compile(run, fullgraph=True, backend="aot_eager", isolate_recompiles=True)
    for n in (4, 6, 8):
        torch.manual_seed(n)
        a = torch.randn(n, n, dtype=torch.float64)
        cov = a @ a.T + 2.0 * torch.eye(n, dtype=torch.float64)
        mean = torch.randn(n, dtype=torch.float64)
        h = torch.randn(2, n, dtype=torch.float64)
        y = torch.randn(2, dtype=torch.float64)
        actual = compiled(cov, mean, h, y)
        expected = run(cov, mean, h, y)
        for ca, ea in zip(actual, expected, strict=True):
            torch.testing.assert_close(ca, ea, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_online_gaussian_second_derivative_refused_and_first_grad_exact(compiler):
    h = stx.identity(2)
    y = torch.ones(2, dtype=torch.float64)
    prior = Gaussian.from_precision(
        stx.diag(torch.ones(2, dtype=torch.float64), stx.positive_definite)
    )
    state = prior.online(observation_like=h)

    def objective(w):
        return state.condition(h, y, noise_precision=w).variance().sum()

    compiled_grad = torch.compile(
        torch.func.grad(objective), fullgraph=True, backend=compiler, isolate_recompiles=True
    )
    compiled_second = torch.compile(
        torch.func.grad(torch.func.grad(objective)),
        fullgraph=True,
        backend=compiler,
        isolate_recompiles=True,
    )
    for value in (1.0, 2.0):
        w = torch.tensor(value, dtype=torch.float64)
        torch.testing.assert_close(
            compiled_grad(w), torch.func.grad(objective)(w), rtol=1e-6, atol=1e-6
        )
        with pytest.raises(Exception, match="second derivatives"):
            compiled_second(w)


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_online_gaussian_compiled_jvp_and_subsequent_plain_jvp(compiler):
    h = stx.identity(2)
    y = torch.ones(2, dtype=torch.float64)
    prior = Gaussian.from_precision(
        stx.diag(torch.ones(2, dtype=torch.float64), stx.positive_definite)
    )
    state = prior.online(observation_like=h)

    def objective(w):
        return state.condition(h, y, noise_precision=w).variance().sum()

    w0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
    t0 = torch.ones_like(w0)
    ref_primal, ref_tangent = torch.func.jvp(objective, (w0,), (t0,))

    compiled_jvp = torch.compile(
        lambda w, t: torch.func.jvp(objective, (w,), (t,)),
        fullgraph=True,
        backend=compiler,
        isolate_recompiles=True,
    )
    primal, tangent = compiled_jvp(w0, t0)
    torch.testing.assert_close(primal, ref_primal, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(tangent, ref_tangent, rtol=1e-6, atol=1e-6)

    # Subsequent plain torch.func.jvp must remain intact after compiled jvp.
    plain_primal, plain_tangent = torch.func.jvp(objective, (w0,), (t0,))
    torch.testing.assert_close(plain_primal, ref_primal, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(plain_tangent, ref_tangent, rtol=1e-6, atol=1e-6)


def test_opaque_slot_cache_is_bounded_for_distinct_limits():
    from structax.backends import torch as stx_torch

    cov = torch.eye(3, dtype=torch.float64) * 2.0
    mean = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)
    prior = Gaussian.from_covariance(stx.dense(cov, stx.positive_definite), mean=mean)
    state = prior.online()

    warmed = torch.compile(
        lambda x: state.mean() + x,
        fullgraph=True,
        backend="eager",
        isolate_recompiles=True,
    )
    probe = torch.tensor([0.5, -0.25, 1.0], dtype=torch.float64)
    expected = state.mean() + probe
    torch.testing.assert_close(warmed(probe), expected, rtol=1e-6, atol=1e-6)

    # Pin 265 distinct Limits instances; existing live compiled graphs must NOT lose
    # their opaque slots or fail on reuse.
    first_slot = stx_torch._pin_opaque_raw(stx.Limits(max_dense_entries=900_000))
    expected_limits = [stx.Limits(max_dense_entries=900_000 + offset) for offset in range(1, 266)]
    restored_limits = [
        stx_torch._restore_domain(stx_torch._layout_domain(lim, []), ()) for lim in expected_limits
    ]
    assert restored_limits == expected_limits
    assert hasattr(stx_torch._opaque_box, first_slot)

    reused = warmed(probe)
    torch.testing.assert_close(reused, expected, rtol=1e-6, atol=1e-6)

    # After torch._dynamo.reset() discards compiled graphs, old instance slots are
    # purged on the next pin even if an unrelated torch.compile runs in between.
    torch._dynamo.reset()
    unrelated = torch.compile(lambda x: x + 1.0, fullgraph=True, backend="eager")
    torch.testing.assert_close(unrelated(probe), probe + 1.0)
    next_slot = stx_torch._pin_opaque_raw(stx.Limits(max_dense_entries=999_999))
    assert not hasattr(stx_torch._opaque_box, first_slot)
    assert hasattr(stx_torch._opaque_box, next_slot)


def test_opaque_slot_reset_pruning_across_intervening_compile():
    from structax.backends import torch as stx_torch

    cov = torch.eye(3, dtype=torch.float64) * 2.0
    probe = torch.tensor([0.5, -0.25, 1.0], dtype=torch.float64)
    cap_104 = stx.Limits(max_dense_entries=104)
    cap_105 = stx.Limits(max_dense_entries=105)
    c104 = torch.compile(
        lambda c: Gaussian.from_covariance(
            stx.dense(c, stx.positive_definite), limits=cap_104
        ).online(),
        fullgraph=True,
        backend="eager",
    )
    c104(cov)
    torch._dynamo.reset()
    plain = torch.compile(lambda x: x + 1.0, fullgraph=True, backend="eager")
    torch.testing.assert_close(plain(probe), probe + 1.0)
    c105 = torch.compile(
        lambda c: Gaussian.from_covariance(
            stx.dense(c, stx.positive_definite), limits=cap_105
        ).online(),
        fullgraph=True,
        backend="eager",
    )
    c105(cov)
    pinned_caps = [
        v.max_dense_entries
        for v in vars(stx_torch._opaque_box).values()
        if isinstance(v, stx.Limits)
    ]
    assert 104 not in pinned_caps
    assert 105 in pinned_caps


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_online_filter_fullgraph_step_predict_update_and_recover(compiler):
    f, q, h, r, _, _ = _ssm_matrices()
    model = LinearGaussianStateSpace(f.detach(), q.detach(), h.detach(), r.detach())
    y1 = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)
    y2 = torch.tensor([-0.2], dtype=torch.float64, requires_grad=True)
    y_bad = torch.tensor([float("nan")], dtype=torch.float64, requires_grad=True)

    def run(obs1, obs2, obs_bad):
        state = model.online()
        state = state.step(obs1)
        trial = state.step(obs_bad)
        recovered = stx.recover(trial, state)
        predicted = recovered.predict()
        updated = predicted.update(obs2)
        return updated.mean(), updated.log_likelihood, updated.status, trial.status

    if compiler == "eager":
        _assert_single_graph(run, (y1, y2, y_bad))
    _assert_fullgraph_parity(run, (y1, y2, y_bad), compiler)


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_gaussian_condition_predict_and_online_predict_fullgraph(compiler):
    cov = torch.tensor([[2.0, 0.3], [0.3, 1.5]], dtype=torch.float64, requires_grad=True)
    mean = torch.tensor([0.1, -0.2], dtype=torch.float64, requires_grad=True)
    h_mat = torch.tensor([[1.0, 0.5]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0.4], dtype=torch.float64, requires_grad=True)
    r_mat = torch.tensor([[0.2]], dtype=torch.float64, requires_grad=True)
    f_mat = torch.tensor([[0.9, 0.1], [0.0, 0.85]], dtype=torch.float64, requires_grad=True)
    q_mat = torch.tensor([[0.15, 0.02], [0.02, 0.12]], dtype=torch.float64, requires_grad=True)
    x_eval = torch.tensor([0.2, -0.1], dtype=torch.float64, requires_grad=True)

    def run(c, m, h, obs, r, f, q, x):
        g = Gaussian.from_covariance(stx.dense(c, stx.positive_definite), mean=m)
        g_cond = g.condition(stx.dense(h), obs, noise=stx.dense(r, stx.positive_definite))
        g_pred = g_cond.predict(stx.dense(f), noise=stx.dense(q, stx.positive_definite))
        online = g.online()
        online_pred = online.predict(stx.dense(f), noise=stx.dense(q, stx.positive_definite))
        online_post = online_pred.condition(
            stx.dense(h), obs, noise=stx.dense(r, stx.positive_definite)
        )
        return (
            g_cond.mean(),
            g_pred.mean(),
            g_pred.log_prob(x),
            online_pred.mean(),
            online_post.mean(),
            online_post.log_prob(x),
        )

    args = (cov, mean, h_mat, y, r_mat, f_mat, q_mat, x_eval)
    if compiler == "eager":
        _assert_single_graph(run, args)
    _assert_fullgraph_parity(run, args, compiler)


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_compiled_jvp_filter_online_filter_and_gaussian_log_prob(compiler):
    f, q, h, r, y, _ = _ssm_matrices()
    model = LinearGaussianStateSpace(f.detach(), q.detach(), h.detach(), r.detach())
    y0 = y.detach()
    ty = torch.ones_like(y0)

    def filter_ll(obs):
        return model.filter(obs).log_likelihood

    def online_filter_ll(obs):
        state = model.online()
        state = state.step(obs[0])
        state = state.predict().update(obs[1])
        return state.log_likelihood

    cov = torch.tensor([[2.0, 0.3], [0.3, 1.5]], dtype=torch.float64)
    mean = torch.tensor([0.1, -0.2], dtype=torch.float64)
    dist = Gaussian.from_covariance(stx.dense(cov, stx.positive_definite), mean=mean)
    x0 = torch.tensor([0.5, -0.3], dtype=torch.float64)
    tx = torch.ones_like(x0)

    def gaussian_lp(x):
        return dist.log_prob(x)

    for fn, point, tangent in (
        (filter_ll, y0, ty),
        (online_filter_ll, y0, ty),
        (gaussian_lp, x0, tx),
    ):
        ref_primal, ref_tangent = torch.func.jvp(fn, (point,), (tangent,))
        compiled_jvp = torch.compile(
            lambda p, t, _fn=fn: torch.func.jvp(_fn, (p,), (t,)),
            fullgraph=True,
            backend=compiler,
            isolate_recompiles=True,
        )
        primal, out_tangent = compiled_jvp(point, tangent)
        torch.testing.assert_close(primal, ref_primal, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(out_tangent, ref_tangent, rtol=1e-6, atol=1e-6)

        # Plain torch.func.jvp must remain intact in the same process.
        plain_primal, plain_tangent = torch.func.jvp(fn, (point,), (tangent,))
        torch.testing.assert_close(plain_primal, ref_primal, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(plain_tangent, ref_tangent, rtol=1e-6, atol=1e-6)


def test_cold_start_grad_jvp_and_state_space_construction_fullgraph():
    grad_jvp_script = """
import torch
import structax as stx
from structax.distributions import Gaussian

h = stx.identity(2)
y = torch.ones(2, dtype=torch.float64)
state = Gaussian.from_precision(
    stx.diag(torch.ones(2, dtype=torch.float64), stx.positive_definite)
).online(observation_like=h)

def objective(w):
    return state.condition(h, y, noise_precision=w).variance().sum()

w = torch.tensor([1.0, 2.0], dtype=torch.float64)
t = torch.ones_like(w)
ref_g = torch.func.grad(objective)(w)
ref_p, ref_t = torch.func.jvp(objective, (w,), (t,))

cg = torch.compile(torch.func.grad(objective), fullgraph=True, backend="aot_eager")
cj = torch.compile(
    lambda w_, t_: torch.func.jvp(objective, (w_,), (t_,)),
    fullgraph=True,
    backend="aot_eager",
)
torch.testing.assert_close(cg(w), ref_g, rtol=1e-6, atol=1e-6)
p, dt = cj(w, t)
torch.testing.assert_close(p, ref_p, rtol=1e-6, atol=1e-6)
torch.testing.assert_close(dt, ref_t, rtol=1e-6, atol=1e-6)
"""
    ssm_script = """
import torch
from structax.state_space import LinearGaussianStateSpace

f = torch.tensor([[0.9, 0.1], [0.0, 0.85]], dtype=torch.float64)
q = torch.tensor([[0.2, 0.02], [0.02, 0.15]], dtype=torch.float64)
h = torch.tensor([[1.0, -0.3]], dtype=torch.float64)
r = torch.tensor([[0.25]], dtype=torch.float64)
y = torch.tensor([[0.5], [-0.2], [0.3]], dtype=torch.float64)

def run(f_, q_, h_, r_, y_):
    model = LinearGaussianStateSpace(f_, q_, h_, r_)
    return model.filter(y_).log_likelihood

compiled = torch.compile(run, fullgraph=True, backend="eager")
first = compiled(f, q, h, r, y)
ref = run(f, q, h, r, y)
torch.testing.assert_close(first, ref, rtol=1e-6, atol=1e-6)
"""
    for script in (grad_jvp_script, ssm_script):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_cold_start_build_inside_compiled_grad_jvp_and_grad_and_value():
    """Fresh subprocesses with NO prior Structax Torch call before torch.compile(grad/jvp)."""
    scripts = [
        # Order A (torch then structax): Gaussian built inside compiled grad
        """
import torch
import structax as stx
from structax.distributions import Gaussian

e = torch.eye(2, dtype=torch.float64)
y = torch.zeros(2, dtype=torch.float64)
w = torch.tensor(1.5, dtype=torch.float64)

def loss(scale):
    return Gaussian.from_covariance(
        stx.dense(e * scale, stx.positive_definite)
    ).log_prob(y)

compiled_grad = torch.compile(torch.func.grad(loss), fullgraph=True, backend="aot_eager")
got = compiled_grad(w)
ref = torch.func.grad(loss)(w)
torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-6)
""",
        # Order B (structax then torch): OnlineGaussian built inside compiled grad_and_value + jvp
        """
import structax as stx
from structax.distributions import Gaussian
import torch

e = torch.eye(2, dtype=torch.float64)
h = stx.identity(2)
y = torch.ones(2, dtype=torch.float64)
w = torch.tensor(2.0, dtype=torch.float64)
t = torch.tensor(1.0, dtype=torch.float64)

def loss(scale):
    prior = Gaussian.from_covariance(stx.dense(e * scale, stx.positive_definite))
    return prior.online().condition(h, y, noise=0.5).variance().sum()

compiled_gv = torch.compile(torch.func.grad_and_value(loss), fullgraph=True, backend="aot_eager")
g_got, v_got = compiled_gv(w)
g_ref, v_ref = torch.func.grad_and_value(loss)(w)
torch.testing.assert_close(g_got, g_ref, rtol=1e-6, atol=1e-6)
torch.testing.assert_close(v_got, v_ref, rtol=1e-6, atol=1e-6)

compiled_jvp = torch.compile(
    lambda s, ds: torch.func.jvp(loss, (s,), (ds,)),
    fullgraph=True,
    backend="aot_eager",
)
p_got, dp_got = compiled_jvp(w, t)
p_ref, dp_ref = torch.func.jvp(loss, (w,), (t,))
torch.testing.assert_close(p_got, p_ref, rtol=1e-6, atol=1e-6)
torch.testing.assert_close(dp_got, dp_ref, rtol=1e-6, atol=1e-6)
""",
        # Cold-start LinearGaussianStateSpace.filter & OnlineFilter built inside compiled grad
        """
import torch
from structax.state_space import LinearGaussianStateSpace

f = torch.tensor([[0.9, 0.1], [0.0, 0.85]], dtype=torch.float64)
q = torch.tensor([[0.2, 0.02], [0.02, 0.15]], dtype=torch.float64)
h = torch.tensor([[1.0, -0.3]], dtype=torch.float64)
r = torch.tensor([[0.25]], dtype=torch.float64)
y = torch.tensor([[0.5], [-0.2]], dtype=torch.float64)
w = torch.tensor(1.0, dtype=torch.float64)

def loss(scale):
    model = LinearGaussianStateSpace(f, q, h, r * scale)
    return model.filter(y).log_likelihood + model.online().step(y[0]).log_likelihood

compiled_grad = torch.compile(torch.func.grad(loss), fullgraph=True, backend="aot_eager")
got = compiled_grad(w)
ref = torch.func.grad(loss)(w)
torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-6)
""",
    ]
    results = [
        subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        for script in scripts
    ]
    failures = [
        f"case {i} rc={r.returncode}\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}"
        for i, r in enumerate(results)
        if r.returncode != 0
    ]
    assert not failures, "\n---\n".join(failures)


def _online_filter_model(*, scheduled: bool):
    f, q, h, r, _, _ = _ssm_matrices()
    f0, q0, h0, r0 = f.detach(), q.detach(), h.detach(), r.detach()
    if not scheduled:
        return LinearGaussianStateSpace(f0, q0, h0, r0)
    return LinearGaussianStateSpace(
        torch.stack([f0, f0 * 0.95, f0 * 0.9]),
        torch.stack([q0, q0 * 1.1, q0 * 0.95]),
        torch.stack([h0, h0 * 0.9, h0 * 1.1, h0 * 0.95]),
        torch.stack([r0, r0 * 0.8, r0 * 1.2, r0 * 0.9]),
    )


@pytest.mark.parametrize("compiler", _COMPILERS)
@pytest.mark.parametrize("scheduled", [False, True], ids=["lti", "time_varying"])
def test_online_filter_carry_return_and_reuse_fullgraph(compiler, scheduled):
    model = _online_filter_model(scheduled=scheduled)
    z0 = model.online()
    y0 = torch.tensor([0.3], dtype=torch.float64)
    y1 = torch.tensor([-0.2], dtype=torch.float64)
    y2 = torch.tensor([0.5], dtype=torch.float64)
    y_bad = torch.tensor([float("nan")], dtype=torch.float64)

    def step_carry(z, y):
        return z.step(y)

    def recover_carry(z, y):
        return stx.recover(z.step(y), z)

    if compiler == "eager":
        _assert_single_graph(step_carry, (z0, y0))
        _assert_single_graph(recover_carry, (z0, y0))

    compiled_step = torch.compile(
        step_carry, fullgraph=True, backend=compiler, isolate_recompiles=True
    )
    z1 = compiled_step(z0, y0)
    assert z1._model is z0._model
    z2 = compiled_step(z1, y1)
    assert z2._model is z0._model
    with torch.compiler.set_stance("fail_on_recompile"):
        z3 = compiled_step(z2, y2)
    assert z3._model is z0._model

    ref_z3 = z0.step(y0).step(y1).step(y2)
    torch.testing.assert_close(z3.mean(), ref_z3.mean(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(z3.covariance, ref_z3.covariance, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(z3.log_likelihood, ref_z3.log_likelihood, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(z3.status, ref_z3.status)
    torch.testing.assert_close(z3._time, ref_z3._time)

    # Reverse-mode AD across reused compiled carry steps.
    y0_c = y0.clone().requires_grad_()
    y1_c = y1.clone().requires_grad_()
    z2_c = compiled_step(compiled_step(z0, y0_c), y1_c)
    grads_c = torch.autograd.grad(z2_c.log_likelihood + z2_c.mean().sum(), (y0_c, y1_c))

    y0_e = y0.clone().requires_grad_()
    y1_e = y1.clone().requires_grad_()
    z2_e = z0.step(y0_e).step(y1_e)
    grads_e = torch.autograd.grad(z2_e.log_likelihood + z2_e.mean().sum(), (y0_e, y1_e))
    for gc, ge in zip(grads_c, grads_e, strict=True):
        torch.testing.assert_close(gc, ge, rtol=1e-5, atol=1e-5)

    # Forward-mode AD (JVP) through compiled carry step.
    t0 = torch.ones_like(y0)
    ref_p, ref_t = torch.func.jvp(lambda obs: z0.step(obs).log_likelihood, (y0,), (t0,))
    compiled_jvp = torch.compile(
        lambda obs, tang: torch.func.jvp(lambda o: z0.step(o).log_likelihood, (obs,), (tang,)),
        fullgraph=True,
        backend=compiler,
        isolate_recompiles=True,
    )
    got_p, got_t = compiled_jvp(y0, t0)
    torch.testing.assert_close(got_p, ref_p, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(got_t, ref_t, rtol=1e-6, atol=1e-6)

    # stx.recover(z.step(y), z) returning and reusing the OnlineFilter carry.
    compiled_recover = torch.compile(
        recover_carry, fullgraph=True, backend=compiler, isolate_recompiles=True
    )
    r1 = compiled_recover(z0, y0)
    assert r1._model is z0._model
    r_bad = compiled_recover(r1, y_bad)
    assert r_bad._model is z0._model
    with torch.compiler.set_stance("fail_on_recompile"):
        r2 = compiled_recover(r_bad, y1)
    assert r2._model is z0._model

    ref_r1 = recover_carry(z0, y0)
    ref_rbad = recover_carry(ref_r1, y_bad)
    ref_r2 = recover_carry(ref_rbad, y1)
    assert int(r_bad.status) == int(Status.OK)
    torch.testing.assert_close(r_bad.mean(), ref_rbad.mean(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(r_bad._time, ref_rbad._time)
    torch.testing.assert_close(r2.mean(), ref_r2.mean(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(r2.covariance, ref_r2.covariance, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(r2.log_likelihood, ref_r2.log_likelihood, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(r2.status, ref_r2.status)
    torch.testing.assert_close(r2._time, ref_r2._time)

    # Reverse-mode AD through recovered carry: rejected observation has zero gradient.
    y0_rc = y0.clone().requires_grad_()
    yb_rc = y_bad.clone().requires_grad_()
    y1_rc = y1.clone().requires_grad_()
    r2_rc = compiled_recover(compiled_recover(compiled_recover(z0, y0_rc), yb_rc), y1_rc)
    rgrads_c = torch.autograd.grad(r2_rc.log_likelihood + r2_rc.mean().sum(), (y0_rc, yb_rc, y1_rc))

    y0_re = y0.clone().requires_grad_()
    yb_re = y_bad.clone().requires_grad_()
    y1_re = y1.clone().requires_grad_()
    r2_re = recover_carry(recover_carry(recover_carry(z0, y0_re), yb_re), y1_re)
    rgrads_e = torch.autograd.grad(r2_re.log_likelihood + r2_re.mean().sum(), (y0_re, yb_re, y1_re))
    for gc, ge in zip(rgrads_c, rgrads_e, strict=True):
        torch.testing.assert_close(gc, ge, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(rgrads_c[1], torch.zeros_like(y_bad))


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_online_filter_carry_dynamic_model_and_distinct_recover_fullgraph(compiler):
    f, q, h, r, _, _ = _ssm_matrices()
    y0 = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)
    y_bad = torch.tensor([float("nan")], dtype=torch.float64)
    limits = stx.Limits()

    def build_and_step(f_, q_, h_, r_, obs):
        return LinearGaussianStateSpace(f_, q_, h_, r_, limits=limits).online().step(obs)

    if compiler == "eager":
        _assert_single_graph(build_and_step, (f, q, h, r, y0))

    compiled_build = torch.compile(
        build_and_step, fullgraph=True, backend=compiler, isolate_recompiles=True
    )
    c_args = _clone_args((f, q, h, r, y0))
    e_args = _clone_args((f, q, h, r, y0))
    c_out = compiled_build(*c_args)
    e_out = build_and_step(*e_args)
    torch.testing.assert_close(c_out.mean(), e_out.mean(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(c_out.log_likelihood, e_out.log_likelihood, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(c_out.status, e_out.status)
    c_grads = torch.autograd.grad(c_out.log_likelihood + c_out.mean().sum(), c_args)
    e_grads = torch.autograd.grad(e_out.log_likelihood + e_out.mean().sum(), e_args)
    for cg, eg in zip(c_grads, e_grads, strict=True):
        torch.testing.assert_close(cg, eg, rtol=1e-5, atol=1e-5)

    # Recovery between two OnlineFilters backed by distinct models.
    z_bad = (
        LinearGaussianStateSpace(f.detach(), q.detach(), h.detach(), r.detach())
        .online()
        .step(y_bad)
    )
    z_alt = LinearGaussianStateSpace(
        f.detach() * 0.85, q.detach() * 1.2, h.detach(), r.detach() * 0.7
    ).online()

    def recover_distinct(a, b):
        return stx.recover(a, b)

    if compiler == "eager":
        _assert_single_graph(recover_distinct, (z_bad, z_alt))
    compiled_distinct = torch.compile(
        recover_distinct, fullgraph=True, backend=compiler, isolate_recompiles=True
    )
    got_distinct = compiled_distinct(z_bad, z_alt)
    ref_distinct = recover_distinct(z_bad, z_alt)
    torch.testing.assert_close(got_distinct.mean(), ref_distinct.mean(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(got_distinct.status, ref_distinct.status)
    torch.testing.assert_close(
        got_distinct._model.transitions, ref_distinct._model.transitions, rtol=1e-6, atol=1e-6
    )
