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

    compiled = torch.compile(run, backend="eager", fullgraph=fullgraph, isolate_recompiles=True)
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
    actual = torch.compile(run, backend="eager", fullgraph=False, isolate_recompiles=True)(a)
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

@torch.compile(backend="eager", fullgraph={fullgraph}, isolate_recompiles=True)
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
        torch.compile(run, backend="eager", fullgraph=fullgraph, isolate_recompiles=True)(
            *_inputs(1.0)
        )


def _stateful(keys):
    x = torch.tensor([2.0, 4.0], dtype=torch.float64, requires_grad=True)
    d = stx.diag(x, stx.positive_definite)
    prior = stx.distributions.Gaussian.from_covariance(d, mean=x)
    tree = {
        "f": stx.factor(d),
        "o": prior.online(observation_like=d),
        "r": stx.results(stx.solve(d, torch.tensor([1.0, 2.0], dtype=torch.float64))),
        "d": d,
        "x": x,
    }
    return x, {key: tree[key] for key in keys}


@stx.compute
def _solve_with(K, b):
    return stx.solve(K, b)


def _read(tree):
    """Every value and status that a stopped state carries."""
    b = torch.tensor([1.0, 2.0], dtype=torch.float64)
    parts = []
    if "f" in tree:
        parts += [_solve_with(tree["f"], b).sum()]
    if "o" in tree:
        parts += [tree["o"]._rhs.sum(), tree["o"].status.sum()]
    if "r" in tree:
        parts += [tree["r"].value.sum(), tree["r"].status.sum()]
    if "d" in tree:
        parts += [_solve_with(tree["d"], tree["x"]).sum()]
    return parts


CONTAINERS = {
    "dict": (lambda tree: tree, lambda tree, keys: tree),
    "tuple": (
        lambda tree: tuple(tree.values()),
        lambda tree, keys: dict(zip(keys, tree, strict=True)),
    ),
    "list": (
        lambda tree: [*tree.values()],
        lambda tree, keys: dict(zip(keys, tree, strict=True)),
    ),
}


@pytest.mark.parametrize("mode", ["eager", "aot_eager", "inductor"])
@pytest.mark.parametrize("container", CONTAINERS)
@pytest.mark.parametrize("keys", ["fo", "fr", "for", "fordx"])
def test_handles_are_stopped_beside_other_records(keys, container, mode):
    pack, unpack = CONTAINERS[container]
    x, tree = _stateful(keys)
    packed = pack(tree)

    def run(x, packed):
        stopped = unpack(stx.stop_gradient(packed), keys)
        return [*_read(stopped), x.sum()]

    expected = run(x, packed)
    actual = torch.compile(run, backend=mode, fullgraph=True, isolate_recompiles=True)(x, packed)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)
    assert not any(a.requires_grad for a in actual[:-1])
    sum(actual).backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_a_handle_and_its_source_share_one_stopped_array_in_a_graph():
    x, tree = _stateful("fdx")

    def run(tree):
        stopped = stx.stop_gradient(tree)
        return stopped["d"].values is stopped["x"], stopped["x"] is tree["x"]

    assert run(tree) == (True, False)
    assert torch.compile(run, backend="eager", fullgraph=True, isolate_recompiles=True)(tree) == (
        True,
        False,
    )
