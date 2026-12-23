"""Refuse a matrix-free callback whose output varies with a tensor it closes over.

A plan differentiates a callback through its explicit arrays only. The callback runs
inside a custom autograd Function, where PyTorch records nothing, so a closed-over
tensor would lose its gradient silently. The caller's derivative mode is kept while
the plan runs, and each callback runs in that mode on constant arguments. A derivative
left in its output belongs to a tensor that the callback reads by itself.

The output itself is checked, so detached and unused tensors are accepted, and no
callback runs an additional time. `torch.func` is the exception. It unwraps its
tensors inside a Function, which hides them. There a callback that can reach such a
tensor is run once more, outside the Function.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

import torch
from torch.autograd import forward_ad

from .captures import captured_arrays

_ft = torch._C._functorch


@dataclass
class _Mode:
    """What the caller of a plan records, and the builder of a map that can reach a
    `torch.func` tensor."""

    grad: bool
    forward: bool
    functional: bool
    suspect: str | None = None


_mode: ContextVar[_Mode | None] = ContextVar("structax_torch_derivatives", default=None)
# Dynamo treats an exception of a nonstrict call as an unsupported operation and falls
# back. A plan that it traces keeps the refusal here, and `raise_refusal` reports it.
_deferred: ContextVar[list | None] = ContextVar("structax_torch_refusals", default=None)
_refused: ContextVar[Exception | None] = ContextVar("structax_torch_refusal", default=None)


def closed_over(name):
    remedy = "inputs=" if name == "linear" else "*params"
    return ValueError(
        f"{name} differentiates only through its explicit arrays, and this function closes "
        f"over a trainable tensor. Pass it through {remedy}, or hold it constant with "
        "stx.stop_gradient(...)"
    )


def _builder(function):
    return getattr(function, "_structax_builder", "linear")


def records_derivative(value):
    """Whether an operation on the value would be differentiated here and now."""
    return (torch.is_grad_enabled() and value.requires_grad) or forward_ad.unpack_dual(
        value
    ).tangent is not None


def _tracked(value):
    """Whether any `torch.func` level differentiates the value."""
    while _ft.is_functorch_wrapped_tensor(value):
        if _ft.is_gradtrackingtensor(value):
            return True
        value = _ft.get_unwrapped(value)
    return False


def _constant(arrays):
    return [x.detach() if isinstance(x, torch.Tensor) else x for x in arrays]


@contextmanager
def _using(mode):
    token = _mode.set(mode)
    try:
        yield mode
    finally:
        _mode.reset(token)


def _caller_mode():
    outer = _mode.get()
    functional = torch._C._are_functorch_transforms_active()
    if outer is not None:
        # A Function has switched recording off for the plans that it runs.
        return replace(outer, functional=outer.functional or functional, suspect=None)
    forward = forward_ad._current_level >= 0 and forward_ad._is_fwd_grad_enabled()
    return _Mode(torch.is_grad_enabled(), forward, functional)


def defer_refusal(function, *args):
    """Run a plan under a tracing compiler, keeping the first refusal of a callback."""
    refusals: list = []
    token = _deferred.set(refusals)
    try:
        return function(*args)
    finally:
        _deferred.reset(token)
        _refused.set(refusals[0] if refusals else None)


@torch.compiler.assume_constant_result
def raise_refusal():
    """Raise what `defer_refusal` kept, where Dynamo reports an exception as it is."""
    error = _refused.get()
    _refused.set(None)
    if error is not None:
        raise error
    return True


def run_differentiated(apply, value, leaves, rebuild):
    """Run a custom Function, checking the callbacks of `value` in the caller's mode.

    `apply` receives the checked value. It can also run the derivative rule, whose
    callbacks carry tangents of their own and are left alone.
    """
    outer, mode = _mode.get(), _caller_mode()

    def checked(*args):
        with _using(mode):
            return value(*args)

    with _using(None):
        result = apply(checked)
    if mode.suspect:
        if outer is not None and outer.functional:
            outer.suspect = mode.suspect
        else:
            _recheck(value, rebuild(_constant(leaves)), mode)
    return result


def _recheck(value, arguments, mode):
    """Run a plan where its caller's `torch.func` tensors are visible."""
    refusals: list = []
    token = _deferred.set(refusals)
    try:
        with _using(replace(mode, functional=False, suspect=None)):
            value(*arguments)
    except Exception as failure:
        # The derivative is in doubt, for example if a callback can run only once.
        error = closed_over(mode.suspect)
        error.__cause__ = failure
        refusals.insert(0, error)
    finally:
        _deferred.reset(token)
    if refusals:
        _refuse(refusals[0])


def _refuse(error):
    refusals = _deferred.get()
    if refusals is None:
        raise error
    refusals.append(error)


def checked_call(function, call, *arrays):
    """Run a callback on constant arguments and refuse a derivative in its output."""
    mode = _mode.get()
    if mode is None or not (mode.grad or mode.forward):
        return call(*arrays)
    if any(isinstance(x, torch.Tensor) and _tracked(x) and x.requires_grad for x in arrays):
        # A derivative rule transforms the callback. Its value was checked before.
        return call(*arrays)
    if mode.functional and not mode.suspect:
        if any(map(_tracked, captured_arrays(function, reachable=True))):
            mode.suspect = _builder(function)
    with (
        _using(None),
        torch.set_grad_enabled(mode.grad),
        forward_ad._set_fwd_grad_enabled(mode.forward),
    ):
        result = call(*_constant(arrays))
        if isinstance(result, torch.Tensor) and records_derivative(result):
            _refuse(closed_over(_builder(function)))
            result = result.detach()
    return result


def evaluate_closed(name, function, *arrays):
    """The function at constant arguments, refused if it varies with a captured tensor."""
    result = function(*_constant(arrays))
    if isinstance(result, torch.Tensor) and records_derivative(result):
        raise closed_over(name)
    return result
