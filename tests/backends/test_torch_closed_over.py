"""Matrix-free maps refuse PyTorch tensors that a derivative could not reach."""

from collections import UserDict, deque
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType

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


class _PlainSlots:
    __slots__ = ("m",)

    def __init__(self, m):
        self.m = m

    @property
    def unread(self):
        raise AssertionError("inspection must not evaluate a property")

    def mul(self, v):
        return self.m @ v


class _ClosedModule(torch.nn.Module):
    """A module without parameters, whose `forward` is a closure."""

    def __init__(self, a):
        super().__init__()
        self.forward = lambda v: a @ v


class _Opaque:
    """Holds the tensor where no inspection of attributes can find it."""

    def __init__(self, a):
        self.read = iter(lambda: a, None).__next__


class _InheritedSlots(_PlainSlots):
    __slots__ = ("empty",)


def _closure(a):
    return lambda v: a @ v


def _shortcut(a):
    return lambda v: v if (v == 0).all() else a @ v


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
    "plain-slots": lambda a: _PlainSlots(a).mul,
    "inherited-slots": lambda a: _InheritedSlots(a).mul,
    "zero-shortcut": _shortcut,
    "mapping-proxy": lambda a: (lambda h: lambda v: h["m"] @ v)(MappingProxyType({"m": a})),
    "user-dict": lambda a: (lambda h: lambda v: h["m"] @ v)(UserDict(m=a)),
    "deque": lambda a: (lambda h: lambda v: h[0] @ v)(deque([a])),
    "closed-callable": _ClosedModule,
    "opaque": lambda a: (lambda h: lambda v: h.read() @ v)(_Opaque(a)),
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
        stx.compute(BUILDERS[builder](CAPTURES[capture](_matrix())) @ _vector())
    assert "stx.stop_gradient" in str(error.value)
    assert ("inputs=" if builder == "linear" else "*params") in str(error.value)


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("capture", CAPTURES)
def test_building_without_recording_does_not_hide_a_capture(builder, capture):
    function = CAPTURES[capture](_matrix())
    with torch.no_grad():
        K = BUILDERS[builder](function)
        if (builder, capture) == ("hessian", "operator"):
            return  # PyTorch has no second derivative of the plan inside the function.
        assert not stx.compute(K @ _vector()).requires_grad
    with pytest.raises(ValueError, match=REFUSED):
        stx.compute(K @ _vector())
    with torch.no_grad():
        stx.compute(K @ _vector())


def test_a_prebuilt_plan_checks_each_call():
    a, v = _matrix(), _vector()
    with torch.no_grad():
        query = _linear(lambda x: a @ x) @ v
        plan = stx.plan(query)
        torch.testing.assert_close(plan(query), a @ v)
    with pytest.raises(ValueError, match=REFUSED):
        plan(query)


def test_an_adjoint_is_checked_like_the_action():
    a, v = _matrix(), _vector()
    K = _linear(lambda v, a: a @ v, adjoint=lambda v, held: a.mT @ v, inputs=(a,))
    torch.testing.assert_close(stx.compute(K @ v), a @ v)
    with pytest.raises(ValueError, match=REFUSED):
        stx.compute(K.H @ v)
    with pytest.raises(ValueError, match=REFUSED):
        stx.compute(_linear(lambda v: a @ v).H @ v)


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
    K = _linear(count(CONSTANT["detached-inside"](a)))
    assert not calls  # Building a map evaluates nothing.
    stx.compute(K @ _vector())
    assert len(calls) == 1  # The check reads the output of the one evaluation.
    calls.clear()
    stx.jacobian(count(lambda x: 2 * x), _vector())
    assert len(calls) == 1  # The shape needs one evaluation.
    stx.jacobian(count(CONSTANT["detached-inside"](a)), _vector())
    assert len(calls) == 2


def _counted_gradient(calls, held):
    """Count the runs of an action whose explicit input is differentiated."""

    def total(b):
        constant = held(b)

        def run(v):
            calls.append(1)
            return constant.detach() @ v

        return stx.compute(_linear(run) @ b).sum()

    return torch.func.grad(total)(_vector())


def test_only_a_reachable_functional_tensor_costs_another_run():
    """Not even a reachable one does: its only run is the one that is checked."""
    plain, reachable = [], []
    a = _matrix().detach()
    expected = a.sum(0)
    torch.testing.assert_close(_counted_gradient(plain, lambda b: a), expected)
    actual = _counted_gradient(reachable, lambda b: a + 0 * b)
    torch.testing.assert_close(actual, expected)
    assert len(reachable) == len(plain)


def _runs_once(a):
    batches = [torch.ones((), dtype=torch.float64)]

    def run(v):
        if not batches:
            raise RuntimeError("needs live data")
        return batches.pop() * (a @ v)

    return stx.compute(_linear(run) @ _vector()).sum()


def test_an_action_that_cannot_be_checked_is_refused():
    """An action that allows one run cannot be checked by another, so that run is checked."""
    with pytest.raises(ValueError, match=REFUSED) as error:
        torch.func.grad(_runs_once)(_matrix().detach())
    assert error.value.__cause__ is None  # The action did not have to run again.


def test_an_error_in_an_action_is_reported_unchanged():
    a = _matrix()

    def run(v):
        raise RuntimeError(f"needs live data {a.shape}")

    K = _linear(run)
    with pytest.raises(RuntimeError, match="needs live data"):
        stx.compute(K @ _vector())


# The other captures hold parameters of their own, which torch.func.grad leaves alone.
TRANSFORMED = [name for name in CAPTURES if name != "global" and not name.startswith("module")]


def _jvp(function):
    return lambda a: torch.func.jvp(function, (a,), (torch.ones_like(a),))


@pytest.mark.parametrize("transform", [torch.func.grad, _jvp, torch.func.jacfwd])
@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("capture", TRANSFORMED)
def test_functional_gradients_find_every_capture(capture, builder, transform):
    if (builder, capture) == ("hessian", "operator"):
        return  # PyTorch has no second derivative of the plan inside the function.

    def total(a):
        with torch.no_grad():
            K = BUILDERS[builder](CAPTURES[capture](a))
        return stx.compute(K @ _vector()).sum() + (a * a).sum()

    with pytest.raises(ValueError, match=REFUSED):
        transform(total)(_matrix().detach())


@pytest.mark.parametrize("transform", [torch.func.grad, _jvp, None])
@pytest.mark.parametrize("live_first", [True, False])
def test_an_action_cannot_hide_a_capture_by_changing_state(live_first, transform):
    """A check that ran the action again would see the other tensor, with equal values."""

    def total(a):
        stack = [a.detach(), a] if live_first else [a, a.detach(), a.detach()]
        K = _linear(lambda v: stack.pop() @ v)
        if not live_first:
            stx.compute(K @ _vector())
            stx.compute(K @ _vector())
        return stx.compute(K @ _vector()).sum()

    a = _matrix()
    with pytest.raises(ValueError, match=REFUSED):
        total(a) if transform is None else transform(total)(a.detach())


def test_a_clean_action_beside_others_runs_once():
    """No action of a joint query runs again because another one holds a tensor."""
    v, calls = _vector(), {"clean": 0, "detached": 0}

    def counted(name, function):
        def run(x):
            calls[name] += 1
            return function(x)

        return _linear(run)

    def total(a):
        held = a.detach()
        clean = counted("clean", lambda x: 2 * x)
        other = counted("detached", MappingProxyType({"m": lambda x: held @ x})["m"])
        x, y = stx.compute((clean @ v, other @ v))
        return x.sum() + y.sum() + (a * a).sum()

    a = _matrix().detach()
    torch.testing.assert_close(torch.func.grad(total)(a), 2 * a)
    assert calls == {"clean": 1, "detached": 1}


def _columns(K, b):
    return stx.compute(stx.solve(K, b, method=stx.methods.CG(rtol=1e-12)))


@pytest.mark.parametrize("transform", ["backward", "grad", "jvp", "per-sample", "mapped"])
def test_an_action_mapped_over_columns_is_checked(transform):
    """An iterative solve with several columns maps the action itself."""
    b = torch.tensor([[1.0, 2.0, 0.5], [0.0, 1.0, 3.0]], dtype=torch.float64)

    def total(hold):
        def run(a, b=b):
            held = hold(a)
            K = stx.linear(lambda v: held @ v, (2, 2), torch.float64, stx.positive_definite)
            return _columns(K, b).sum() + (a * a).sum()

        return run

    def apply(f):
        a = _matrix()
        if transform == "backward":
            return torch.autograd.grad(f(a), a)[0]
        a = a.detach()
        stacked = torch.stack([b, 2 * b])
        if transform == "grad":
            return torch.func.grad(f)(a)
        if transform == "jvp":
            return torch.func.jvp(f, (a,), (torch.ones_like(a),))[1]
        if transform == "per-sample":
            return torch.func.vmap(torch.func.grad(f), in_dims=(None, 0))(a, stacked)[1]
        mapped = torch.func.vmap(f, in_dims=(None, 0))
        return torch.func.grad(lambda a: mapped(a, stacked).sum() / 2)(a)

    a = _matrix().detach()
    expected = (2 * a).sum() if transform == "jvp" else 2 * a
    torch.testing.assert_close(apply(total(torch.Tensor.detach)), expected)
    with pytest.raises(ValueError, match=REFUSED):
        apply(total(lambda a: a))


def test_outer_gradients_of_explicit_arrays_are_not_captures():
    """An array tracked outside a functional transform is still an explicit input."""
    a, v = _matrix(), _vector()

    def total(v, a):
        K = _linear(lambda x, a: a @ x, inputs=(a,))
        J = stx.jacobian(lambda x, a: a @ x, v, a)
        return (stx.compute(K @ v) + stx.compute(J @ v)).sum()

    torch.testing.assert_close(torch.func.grad(total)(v, a.detach()), 2 * a.detach().sum(0))
    torch.func.vjp(lambda v: total(v, a), v)[0].backward()
    torch.testing.assert_close(a.grad, 2 * torch.ones(2, 1, dtype=torch.float64) * v)


def test_a_capture_tracked_outside_a_functional_transform_is_refused():
    a = _matrix()
    with pytest.raises(ValueError, match=REFUSED):
        torch.func.grad(lambda v: stx.compute(_linear(lambda x: a @ x) @ v).sum())(_vector())


def test_nested_plans_and_functional_levels_are_checked():
    v = _vector()

    def total(a):
        K = _linear(lambda x: stx.compute(_linear(lambda y: a @ y) @ x))
        return stx.compute(K @ v).sum()

    a = _matrix()
    with pytest.raises(ValueError, match=REFUSED):
        total(a)
    for transform in (torch.func.grad(total), torch.func.hessian(total)):
        with pytest.raises(ValueError, match=REFUSED):
            transform(a.detach())


def test_dual_tensors_are_refused():
    a, v = _matrix().detach(), _vector()
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(a, torch.ones_like(a))
        K = _linear(lambda x: dual @ x)
        with pytest.raises(ValueError, match=REFUSED):
            stx.compute(K @ v)
        held = stx.stop_gradient(dual)
        torch.testing.assert_close(stx.compute(_linear(lambda x: held @ x) @ v), a @ v)


def test_a_prebuilt_plan_is_checked_inside_a_graph():
    a, v = _matrix(), _vector()
    with torch.no_grad():
        K = _linear(lambda x: a @ x)
        plan = stx.plan(K @ v)
    for fullgraph in (True, False):
        compiled = torch.compile(
            plan, backend="eager", fullgraph=fullgraph, isolate_recompiles=True
        )
        with pytest.raises(Exception, match=REFUSED):
            compiled(K @ v)
        with torch.no_grad():
            torch.testing.assert_close(compiled(K @ v), a @ v)


@stx.compute
def _unrecorded(a, v):
    with torch.no_grad():
        K = stx.linear(lambda x: a @ x, (2, 2), torch.float64)
    return K @ v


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
    x = torch.compile(_explicit, backend=compiler, fullgraph=True, isolate_recompiles=True)(a, v)
    torch.testing.assert_close(x, a @ v)
    da, dv = torch.autograd.grad(x.sum(), (a, v))
    torch.testing.assert_close(da, torch.ones(2, 1, dtype=torch.float64) * v.detach())
    torch.testing.assert_close(dv, a.detach().sum(0))
    with pytest.raises(Exception, match=REFUSED):
        torch.compile(_dropped, backend=compiler, fullgraph=True, isolate_recompiles=True)(a, v)
    with pytest.raises(Exception, match=REFUSED):
        torch.compile(_unrecorded, backend=compiler, fullgraph=True, isolate_recompiles=True)(a, v)
    with torch.no_grad():
        x = torch.compile(_dropped, backend=compiler, fullgraph=True, isolate_recompiles=True)(a, v)
    torch.testing.assert_close(x, a.detach() @ v)
