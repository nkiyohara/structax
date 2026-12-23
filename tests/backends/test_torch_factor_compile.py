"""Full-graph PyTorch callers can build, update and reuse factor handles."""

import subprocess
import sys
from dataclasses import dataclass
from typing import NamedTuple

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


def test_cold_factor_after_jax_import():
    pytest.importorskip("jax")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import jax
import torch
import structax as stx

@stx.compute
def solve(f, b):
    return stx.solve(f, b)

@torch.compile(backend="eager", fullgraph=True)
def loss(a, b):
    f = stx.factor(stx.dense(a, stx.positive_definite))
    return solve(f, b).sum()

a = torch.eye(2, requires_grad=True)
loss(a, torch.ones(2)).backward()
torch.testing.assert_close(a.grad, -torch.ones_like(a))
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("fullgraph", [False, True])
def test_changed_factor_limits(fullgraph):
    def run(a, b, limits):
        f = stx.factor(stx.dense(a, stx.positive_definite), limits=limits)
        return _solve(f, b)

    compiled = torch.compile(run, backend="eager", fullgraph=fullgraph, isolate_recompiles=True)
    b = torch.ones(2, dtype=torch.float64)
    for scale, budget in enumerate((10**9, 10**8), start=1):
        a = _matrix(scale)
        limits = stx.Limits(max_flops=budget)
        expected = run(a, b, limits)
        torch.testing.assert_close(compiled(a, b, limits), expected)


def test_recovered_factor_survives_graph_break():
    def run(f, old, b):
        saved = stx.recover(f, old)
        torch._dynamo.graph_break()
        return _solve(saved, b)

    compiled = torch.compile(run, backend="eager", fullgraph=False)
    b = torch.ones(2, dtype=torch.float64)
    old = _factor(_matrix())
    for a in (-_matrix(), _matrix(2.0)):
        f = _factor(a)
        torch.testing.assert_close(compiled(f, old, b), _solve(stx.recover(f, old), b))


class _Pair(NamedTuple):
    factor: object
    rhs: object


@dataclass(frozen=True)
class _Carry:
    factor: object
    rhs: object


@pytest.mark.parametrize("kind", ["tuple", "list", "dict", "dataclass", "namedtuple"])
def test_composite_factor_recovery(kind):
    def pack(f, x):
        if kind == "tuple":
            return f, x
        if kind == "list":
            return [f, x]
        if kind == "dict":
            return {"factor": f, "rhs": x}
        if kind == "dataclass":
            return _Carry(f, x)
        return _Pair(f, x)

    def run(a, x, old, x0):
        carry = stx.recover(pack(_factor(a), x), pack(old, x0))
        if kind == "dict":
            return _solve(carry["factor"], carry["rhs"])
        if kind in ("dataclass", "namedtuple"):
            return _solve(carry.factor, carry.rhs)
        return _solve(*carry)

    def evaluate(fn, scale):
        a, previous = _matrix(scale), _matrix()
        x = torch.tensor([1.0, -1.0], dtype=a.dtype, requires_grad=True)
        x0 = torch.ones_like(x, requires_grad=True)
        value = fn(a, x, _factor(previous), x0)
        return value, torch.autograd.grad(value.sum(), (a, x, previous, x0))

    compiled = torch.compile(run, backend="eager", fullgraph=True, isolate_recompiles=True)
    for scale in (2.0, -1.0):
        torch.testing.assert_close(evaluate(compiled, scale), evaluate(run, scale), equal_nan=True)


def test_list_factor_queries():
    from torch.utils._pytree import TreeSpec

    from structax.backends.torch_capture import _Record

    policies = set()

    def visit(spec):
        if spec.type is _Record and isinstance(spec.context, tuple):
            policies.add(spec.context)
        for child in spec.children():
            visit(child)

    def cache_policies(graph, inputs):
        # A compiler can key its plan cache by the static record context.
        for spec in vars(graph).values():
            if isinstance(spec, TreeSpec):
                visit(spec)
        return graph.forward

    def run(a, b):
        k = stx.dense(a, stx.positive_definite)
        return _joint(stx.factor(k, for_queries=[stx.solve, stx.logdet]), b)

    args = _matrix(), torch.ones(2, dtype=torch.float64)
    compiled = torch.compile(run, backend=cache_policies, fullgraph=True)
    expected = run(*args)
    torch.testing.assert_close(compiled(*args), expected)
    assert len(policies) == 1


def test_shared_factor_cholesky_count():
    compiled = torch.compile(_shared, backend="aot_eager", fullgraph=True, isolate_recompiles=True)
    b = torch.ones(2, dtype=torch.float64)
    x, ld = compiled(_matrix(), b)
    (x.sum() + ld).backward()

    with torch.autograd.profiler.profile() as forward:
        x, ld = compiled(_matrix(2.0), b)
    with torch.autograd.profiler.profile() as backward:
        (x.sum() + ld).backward()

    def count(profile):
        return sum(e.name == "aten::linalg_cholesky_ex" for e in profile.function_events)

    assert (count(forward), count(backward)) == (1, 0)


def test_factor_shape_and_dtype_changes():
    graphs = []

    def count(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(_shared, backend=count, fullgraph=True, isolate_recompiles=True)
    for n, dtype in ((2, torch.float32), (3, torch.float32), (3, torch.float64)):
        a = torch.diag(torch.arange(1, n + 1, dtype=dtype))
        b = torch.ones(n, dtype=dtype)
        torch.testing.assert_close(compiled(a, b), (torch.linalg.solve(a, b), torch.logdet(a)))
    assert len(graphs) == 3
