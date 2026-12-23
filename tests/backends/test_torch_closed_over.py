"""Matrix-free maps refuse PyTorch tensors that a derivative could not reach."""

from dataclasses import dataclass
from functools import partial

import pytest

import structax as stx

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

REFUSED = "closes over a trainable tensor"
GLOBAL = torch.eye(2, dtype=torch.float64).mul(2).requires_grad_()


def _matrix():
    return torch.tensor([[3.0, 0.5], [0.5, 2.0]], dtype=torch.float64, requires_grad=True)


def _vector():
    return torch.tensor([1.0, 2.0], dtype=torch.float64)


def _linear(function, **options):
    return stx.linear(function, (2, 2), torch.float64, **options)


BUILDERS = {
    "linear": _linear,
    "jacobian": lambda f: stx.jacobian(f, _vector()),
    "hessian": lambda f: stx.hessian(lambda x: (x * f(x)).sum(), _vector()),
}


class _Holder:
    def __init__(self, a):
        self.a = a

    def apply(self, v):
        return self.a @ v

    def constant(self, v):
        return 2 * v

    __call__ = apply


@dataclass(frozen=True, slots=True)
class _Slotted:
    a: object

    def __call__(self, v):
        return self.a @ v


def _closure(a):
    return lambda v: a @ v


def _default(a):
    def apply(v, a=a):
        return a @ v

    return apply


def _keyword_default(a):
    def apply(v, *, a=a):
        return a @ v

    return apply


def _helper(a):
    inner = _closure(a)
    return lambda v: inner(v)


def _operator(a):
    K = stx.dense(a)
    return lambda v: stx.compute(K @ v)


def _module(a):
    module = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
    return lambda v: module(v)


def _nested_module(a):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, dtype=torch.float64))
    return model.forward


CAPTURES = {
    "closure": _closure,
    "default": _default,
    "keyword-default": _keyword_default,
    "helper": _helper,
    "container": lambda a: (lambda held: lambda v: held["a"][0] @ v)({"a": [a]}),
    "partial": lambda a: partial(torch.matmul, a),
    "tensor-method": lambda a: a.matmul,
    "bound-method": lambda a: _Holder(a).apply,
    "callable": _Holder,
    "slots": _Slotted,
    "operator": _operator,
    "module-closure": _module,
    "module": lambda a: torch.nn.Linear(2, 2, dtype=torch.float64),
    "module-method": _nested_module,
    "global": lambda a: lambda v: GLOBAL @ v,
}


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("capture", CAPTURES)
def test_a_trainable_capture_is_refused(builder, capture):
    with pytest.raises(ValueError, match=REFUSED) as error:
        BUILDERS[builder](CAPTURES[capture](_matrix()))
    assert "stx.stop_gradient" in str(error.value)
    assert ("inputs=" if builder == "linear" else "*params") in str(error.value)


def test_an_adjoint_is_checked_like_the_action():
    a = _matrix()
    with pytest.raises(ValueError, match=REFUSED):
        _linear(lambda v, a: a @ v, adjoint=lambda v, held: a.mT @ v, inputs=(a,))


def test_a_mixed_loss_no_longer_hides_the_missing_gradient():
    a, b = _matrix(), _vector()

    def loss(build):
        return stx.compute(build(a) @ b).sum() + (a * a).sum()

    with pytest.raises(ValueError, match=REFUSED):
        loss(lambda a: _linear(lambda v: a @ v))
    loss(lambda a: _linear(lambda v, a: a @ v, inputs=(a,))).backward()
    expected = torch.ones(2, 1, dtype=torch.float64) * b + 2 * a.detach()
    torch.testing.assert_close(a.grad, expected)


CONSTANT = {
    "stopped": lambda a: _closure(stx.stop_gradient(a)),
    "detached": lambda a: _closure(a.detach()),
    "detached-inside": lambda a: lambda v: a.detach() @ v,
    "stopped-inside": lambda a: lambda v: stx.stop_gradient(a) @ v,
    "stopped-operator": lambda a: (lambda K: lambda v: stx.compute(K @ v))(
        stx.stop_gradient(stx.dense(a))
    ),
    "unused-attribute": lambda a: _Holder(a).constant,
    "frozen-module": lambda a: torch.nn.Linear(2, 2, dtype=torch.float64).requires_grad_(False),
    "shape-only": lambda a: lambda v: v * a.shape[0],
}


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("name", CONSTANT)
def test_constant_captures_are_accepted(builder, name):
    if (builder, name) == ("hessian", "stopped-operator"):
        BUILDERS[builder](CONSTANT[name](_matrix()))
        return  # PyTorch has no second derivative of the plan inside the function.
    K = BUILDERS[builder](CONSTANT[name](_matrix()))
    assert stx.compute(K @ _vector()).shape == (2,)


@pytest.mark.parametrize("builder", BUILDERS)
def test_an_inactive_capture_is_accepted_without_recording(builder):
    a = _matrix()
    with torch.no_grad():
        K = BUILDERS[builder](lambda v: a @ v)
        assert not stx.compute(K @ _vector()).requires_grad


def test_explicit_arrays_receive_their_gradients():
    a, v = _matrix(), _vector()

    def total(a):
        K = _linear(lambda x, a: a @ x, inputs=(a,))
        J = stx.jacobian(lambda x, a: a @ x, v, a)
        H = stx.hessian(lambda x, a: 0.5 * x @ (a * a) @ x, v, a)
        return sum(stx.compute(op @ v).sum() for op in (K, J, H))

    expected = 2 * torch.ones(2, 1, dtype=torch.float64) * v
    symmetric = torch.func.grad(lambda a: (0.5 * (a * a + (a * a).mT) @ v).sum())(a.detach())
    total(a).backward()
    torch.testing.assert_close(a.grad, expected + symmetric)
    torch.testing.assert_close(torch.func.grad(total)(a.detach()), expected + symmetric)


@pytest.mark.parametrize("builder", BUILDERS)
def test_functional_transforms_follow_the_same_rule(builder):
    v = _vector()

    def total(capture):
        return lambda a: stx.compute(BUILDERS[builder](capture(a)) @ v).sum() + (a * a).sum()

    a = _matrix().detach()
    for transform in (
        torch.func.grad,
        lambda f: lambda a: torch.func.jvp(f, (a,), (torch.ones_like(a),))[1],
    ):
        with pytest.raises(ValueError, match=REFUSED):
            transform(total(_closure))(a)
        transform(total(CONSTANT["stopped"]))(a)
    torch.testing.assert_close(torch.func.grad(total(CONSTANT["stopped"]))(a), 2 * a)


def test_callbacks_run_no_more_often_than_needed():
    calls = []

    def count(function):
        def run(*args):
            calls.append(1)
            return function(*args)

        return run

    a = _matrix()
    _linear(count(lambda v: 2 * v))
    _linear(count(lambda v, a: a @ v), inputs=(a,))
    _linear(count(_closure(a.detach())))
    assert not calls  # Nothing trainable is in reach.
    stx.jacobian(count(lambda x: 2 * x), _vector())
    assert len(calls) == 1  # The shape needs one evaluation.
    stx.jacobian(count(CONSTANT["detached-inside"](a)), _vector())
    assert len(calls) == 2
    _linear(count(CONSTANT["detached-inside"](a)))
    assert len(calls) == 3


def test_an_action_that_cannot_be_checked_is_refused():
    a = _matrix()

    def fail(v):
        raise RuntimeError("needs live data")

    def run(v):
        return a @ fail(v)

    with pytest.raises(ValueError, match=REFUSED) as error:
        _linear(run)
    assert "needs live data" in str(error.value.__cause__)


@stx.compute
def _explicit(a, v):
    return stx.linear(lambda x, a: a @ x, (2, 2), torch.float64, inputs=(a,)) @ v


@stx.compute
def _frozen(a, v):
    held = stx.stop_gradient(a)
    return stx.linear(lambda x: held @ x, (2, 2), torch.float64) @ v


@stx.compute
def _dropped(a, v):
    return stx.linear(lambda x: a @ x, (2, 2), torch.float64) @ v


@pytest.mark.parametrize("compiler", ["eager", "aot_eager", "inductor"])
def test_full_graph_builders(compiler):
    a, v = _matrix(), _vector().requires_grad_()
    x = torch.compile(_explicit, backend=compiler, fullgraph=True)(a, v)
    torch.testing.assert_close(x, a @ v)
    da, dv = torch.autograd.grad(x.sum(), (a, v))
    torch.testing.assert_close(da, torch.ones(2, 1, dtype=torch.float64) * v.detach())
    torch.testing.assert_close(dv, a.detach().sum(0))
    with pytest.raises(Exception, match=REFUSED):
        torch.compile(_dropped, backend=compiler, fullgraph=True)(a, v)
