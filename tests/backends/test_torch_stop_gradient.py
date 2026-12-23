"""Stopped records inside compiled PyTorch callers."""

import subprocess
import sys

import pytest

import structax as stx

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")


def _factor(a):
    return stx.factor(stx.dense(a, stx.positive_definite), for_queries=(stx.solve, stx.logdet))


@stx.compute
def _solve(f, b):
    return stx.solve(f, b)


@stx.compute
def _logdet(f):
    return stx.logdet(f)


@stx.compute
def _inside(a, b):
    K = stx.dense(a, stx.positive_definite)
    return stx.solve(stx.stop_gradient(K), b), stx.logdet(K)


@stx.compute
def _handle_inside(f, b):
    return stx.solve(stx.stop_gradient(f), b), stx.logdet(f)


def array(a, b):
    return (stx.stop_gradient(a) @ b).sum() + a.sum()


def operator(a, b):
    K = stx.dense(a, stx.positive_definite)
    return _solve(stx.stop_gradient(K), b).sum() + _logdet(K)


def handle(a, b):
    f = _factor(a)
    return _solve(stx.stop_gradient(f), b).sum() + _logdet(f)


def container(a, b):
    f = _factor(a)
    kept = stx.stop_gradient({"f": f, "b": [b, None]})
    return _solve(kept["f"], kept["b"][0]).sum() + _logdet(f) + b.sum()


def builder(a, b):
    x, logdet = _inside(a, b)
    return x.sum() + logdet


def handle_builder(a, b):
    x, logdet = _handle_inside(_factor(a), b)
    return x.sum() + logdet


FUNCTIONS = [array, operator, handle, container, builder, handle_builder]


def _inputs(scale):
    a = scale * torch.tensor([[3.0, 0.5], [0.5, 2.0]], dtype=torch.float64)
    return a.requires_grad_(), torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)


def _expected(run, a, b):
    """Differentiate dense linear algebra with the same detach."""
    if run is array:
        value = (a.detach() @ b).sum() + a.sum()
    else:
        held = b.detach() if run is container else b
        value = torch.linalg.solve(a.detach(), held).sum() + torch.logdet(a)
        if run is container:
            value = value + b.sum()
    return value, *torch.autograd.grad(value, (a, b))


@pytest.mark.parametrize("mode", [None, "eager", "aot_eager", "inductor"])
@pytest.mark.parametrize("fullgraph", [True, False])
@pytest.mark.parametrize("run", FUNCTIONS)
def test_stopped_uses_receive_no_gradient(run, fullgraph, mode):
    if mode is None and not fullgraph:
        pytest.skip("eager execution has no graph policy")
    call = run
    if mode is not None:
        call = torch.compile(run, backend=mode, fullgraph=fullgraph, isolate_recompiles=True)
    for scale in (1.0, 2.0):
        a, b = _inputs(scale)
        value = call(a, b)
        gradients = torch.autograd.grad(value, (a, b))
        for actual, expected in zip((value, *gradients), _expected(run, a, b), strict=True):
            torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("fullgraph", [True, False])
def test_prebuilt_handle_is_stopped_inside_the_graph(fullgraph):
    def run(f, b):
        return _solve(stx.stop_gradient(f), b)

    compiled = torch.compile(run, backend="eager", fullgraph=fullgraph)
    for scale in (1.0, 2.0):
        a, b = _inputs(scale)
        x = compiled(_factor(a), b)
        torch.testing.assert_close(x, torch.linalg.solve(a, b))
        da, db = torch.autograd.grad(x.sum(), (a, b), allow_unused=True)
        assert da is None or not da.any()
        torch.testing.assert_close(db, torch.linalg.solve(a.detach(), torch.ones_like(b)))


@pytest.mark.parametrize("shared", [False, True])
def test_returned_records_keep_type_and_sharing(shared):
    def run(a):
        return stx.stop_gradient(_factor(a) if shared else stx.dense(a, stx.positive_definite))

    a, b = _inputs(1.0)
    expected = run(a)
    actual = torch.compile(run, backend="eager", fullgraph=False)(a)
    assert type(actual) is type(expected) and actual.properties == expected.properties
    flatten = torch.utils._pytree.tree_flatten
    assert flatten(actual)[1] == flatten(expected)[1]
    assert not any(x.requires_grad for x in flatten(actual)[0])


def test_forward_mode_duals_are_cut():
    import torch.autograd.forward_ad as fwd

    a, _ = _inputs(1.0)
    with fwd.dual_level():
        dual = fwd.make_dual(a.detach(), torch.ones_like(a))
        K = stx.stop_gradient(stx.dense(dual, stx.positive_definite))
        assert fwd.unpack_dual(K.matrix).tangent is None
        assert fwd.unpack_dual(_logdet(K)).tangent is None
        assert fwd.unpack_dual(_logdet(stx.dense(dual, stx.positive_definite))).tangent is not None


@pytest.mark.parametrize("fullgraph", [True, False])
@pytest.mark.parametrize("body", ["stx.dense(a, PD)", "stx.factor(stx.dense(a, PD))"])
def test_first_call_of_a_process_can_be_compiled(body, fullgraph):
    source = f"""
import sys
import torch
import structax as stx

PD = stx.positive_definite

@stx.compute
def solve(K, b):
    return stx.solve(K, b)

@torch.compile(backend="eager", fullgraph={fullgraph})
def loss(a, b):
    return solve(stx.stop_gradient({body}), b).sum() + a.sum()

a, b = torch.eye(2, requires_grad=True), torch.ones(2, requires_grad=True)
loss(a, b).backward()
torch.testing.assert_close(a.grad, torch.ones(2, 2))
torch.testing.assert_close(b.grad, torch.ones(2))
assert "jax" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=180)


@pytest.mark.parametrize("fullgraph", [True, False])
def test_pending_query_is_refused_while_compiling(fullgraph):
    def run(a, b):
        return stx.compute(stx.stop_gradient(stx.solve(stx.dense(a), b)))

    with pytest.raises(Exception, match="pending query"):
        torch.compile(run, backend="eager", fullgraph=fullgraph)(*_inputs(1.0))
