"""Full-graph PyTorch callers can build, update and reuse factor handles."""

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
def _joint(f, b):
    return stx.solve(f, b), stx.logdet(f)


@stx.compute
def _update(f, b, u):
    a = f + stx.low_rank(u)
    return stx.solve(a, b), stx.logdet(a)


@stx.compute
def _inside(a, b):
    f = _factor(a)
    return stx.solve(f, b), stx.logdet(f)


def _shared(a, b):
    f = _factor(a)
    return _solve(f, b), _logdet(f)


def _matrix(scale=1.0):
    return (scale * torch.tensor([[3.0, 0.5], [0.5, 2.0]], dtype=torch.float64)).requires_grad_()


@pytest.mark.parametrize("compiler", ["eager", "inductor"])
@pytest.mark.parametrize("fn", [_solve, _logdet, _joint, _update, _inside, _shared])
def test_factor_fullgraph_values_and_gradients(fn, compiler):
    compiled = torch.compile(fn, backend=compiler, fullgraph=True, isolate_recompiles=True)

    def evaluate(run, scale):
        a = _matrix(scale)
        b = torch.tensor([scale, -1.0], dtype=a.dtype, requires_grad=True)
        u = torch.tensor([[0.2], [scale]], dtype=a.dtype, requires_grad=True)
        args = (a if fn in (_inside, _shared) else _factor(a),)
        inputs = (a,)
        if fn is not _logdet:
            args += (b,)
            inputs += (b,)
        if fn is _update:
            args += (u,)
            inputs += (u,)
        result = run(*args)
        loss = sum(x.sum() for x in result) if isinstance(result, tuple) else result.sum()
        return result, torch.autograd.grad(loss, inputs)

    torch.testing.assert_close(evaluate(compiled, 1.0), evaluate(fn, 1.0))
    with torch.compiler.set_stance("fail_on_recompile"):
        torch.testing.assert_close(evaluate(compiled, 2.0), evaluate(fn, 2.0))


@pytest.mark.parametrize("kind", ["diag", "kron", "update"])
def test_structured_factor_in_fullgraph(kind):
    def run(d, u, b):
        k = stx.diag(d, stx.positive_definite)
        if kind == "kron":
            k = stx.kron(k, k)
        if kind == "update":
            k = k + stx.low_rank(u)
        return _joint(stx.factor(k, for_queries=(stx.solve, stx.logdet)), b)

    args = (torch.tensor([2.0, 3.0]), torch.ones(2, 1), torch.ones(4 if kind == "kron" else 2))
    compiled = torch.compile(run, backend="eager", fullgraph=True, isolate_recompiles=True)
    torch.testing.assert_close(compiled(*args), run(*args))


def test_failed_factor_in_fullgraph():
    def run(a, b):
        f = _factor(a)
        return f.status, _solve(f, b), _logdet(f)

    a = (-_matrix()).detach().requires_grad_()
    status, x, logdet = torch.compile(run, backend="eager", fullgraph=True)(a, a.new_ones(2))
    assert status == int(stx.Status.VIOLATED)
    assert x.isnan().all() and logdet.isnan()
    (x.sum() + logdet).backward()
    assert a.grad.isnan().all()


def test_recover_factor_in_fullgraph():
    def run(a, old, b):
        saved = stx.recover(_factor(a), old)
        return saved.status, _joint(saved, b)

    old = _factor(_matrix())
    b = torch.ones(2, dtype=torch.float64)
    compiled = torch.compile(run, backend="eager", fullgraph=True)
    for a in (-_matrix(), _matrix(2.0)):
        status, result = compiled(a, old, b)
        assert status == int(stx.Status.OK)
        torch.testing.assert_close(result, run(a, old, b)[1])


def test_cold_factor_fullgraph_does_not_import_jax():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import torch
import structax as stx

@stx.compute
def solve(f, b):
    return stx.solve(f, b)

graphs = []

def count(graph, inputs):
    graphs.append(graph)
    return graph.forward

@torch.compile(backend=count, fullgraph=True)
def loss(a, b):
    return solve(stx.factor(stx.dense(a, stx.positive_definite)), b).sum()

for scale in (1., 2.):
    a = (scale * torch.eye(2)).requires_grad_()
    value = loss(a, torch.ones(2))
    torch.testing.assert_close(value, torch.tensor(2. / scale))
    value.backward()
    torch.testing.assert_close(a.grad, -torch.ones_like(a) / scale**2)
assert len(graphs) == 1
assert "jax" not in sys.modules
""",
        ],
        check=True,
    )
