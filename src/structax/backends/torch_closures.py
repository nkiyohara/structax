"""Refuse a matrix-free callback whose output varies with a tensor it closes over.

A plan differentiates a callback through its explicit arrays only. The callback runs
inside a custom autograd Function, where PyTorch records nothing, so a closed-over
tensor would lose its gradient silently. Here each callback runs on constant arguments
in the derivative mode of the plan's caller. A derivative left in its output belongs
to a tensor that the callback reads by itself.

The output of the one real run is checked. Detached and unused tensors are therefore
accepted, no matter how the callback holds them, and nothing is searched or run again.
A Function also leaves the `torch.func` levels of its caller, which would strip their
tensors of any sign of a derivative. Those levels are restored around the callback.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch._functorch.pyfunctorch import (
    VmapInterpreter,
    retrieve_all_functorch_interpreters,
    temporarily_clear_interpreter_stack,
    temporarily_restore_interpreter_stack,
)
from torch.autograd import forward_ad

_ft = torch._C._functorch


@dataclass(frozen=True)
class _Mode:
    """What the caller of a plan records, with its `torch.func` levels."""

    grad: bool
    forward: bool
    layers: Any  # As PyTorch hands them over, the innermost first.
    # The levels that remain where the plan computes its value.
    depth: int = 0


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


def _varies(value):
    """Whether a derivative is recorded at any `torch.func` level, or outside them."""
    while isinstance(value, torch.Tensor):
        if records_derivative(value):
            return True
        if not _ft.is_functorch_wrapped_tensor(value):
            return False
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
    if outer is not None:
        # A Function has switched recording off for the plans that it runs.
        return outer
    forward = forward_ad._current_level >= 0 and forward_ad._is_fwd_grad_enabled()
    with temporarily_clear_interpreter_stack() as layers:
        pass
    return _Mode(torch.is_grad_enabled(), forward, layers)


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


def run_differentiated(apply, value):
    """Run a custom Function, checking the callbacks of `value` in the caller's mode.

    `apply` receives the checked value. It can also run the derivative rule, whose
    callbacks carry tangents of their own and are left alone.
    """
    mode = _caller_mode()

    def checked(*args):
        depth = len(retrieve_all_functorch_interpreters())
        with _using(replace(mode, depth=depth)):
            return value(*args)

    checked.unchecked = value
    with _using(None):
        return apply(checked)


def _refuse(error):
    refusals = _deferred.get()
    if refusals is None:
        raise error
    refusals.append(error)


def _split_batch(array, level):
    """The array below one mapped level, and its mapped axis."""
    if (
        isinstance(array, torch.Tensor)
        and _ft.is_batchedtensor(array)
        and _ft.maybe_get_level(array) == level
    ):
        return _ft.get_unwrapped(array), _ft.maybe_get_bdim(array)
    return array, None


def _without_levels(value, depth):
    """Remove the caller's levels from an output that has no derivative there."""
    while isinstance(value, torch.Tensor) and _ft.maybe_get_level(value) > depth:
        if _ft.is_batchedtensor(value):
            raise ValueError(
                "A matrix-free action closes over a tensor that torch.func.vmap maps. "
                "Pass it as an explicit input"
            )
        value = _ft.get_unwrapped(value)
    return value


def _run_for_caller(mode, call, arrays, name):
    """Run a callback at the levels of the plan's caller, and refuse a derivative."""
    with (
        _using(None),
        temporarily_clear_interpreter_stack(),
        temporarily_restore_interpreter_stack(mode.layers),
        torch.set_grad_enabled(mode.grad),
        forward_ad._set_fwd_grad_enabled(mode.forward),
    ):
        result = call(*_constant(arrays))
        if _varies(result):
            _refuse(closed_over(name))
            result = result.detach()
    return _without_levels(result, mode.depth)


def checked_call(function, call, *arrays):
    """Run a callback on constant arguments and refuse a derivative in its output."""
    mode = _mode.get()
    if mode is None or not (mode.grad or mode.forward):
        return call(*arrays)
    # A plan can map a callback over columns. Rebuild those maps above the caller's levels.
    own = [x for x in retrieve_all_functorch_interpreters() if x.level() > mode.depth]
    if not all(isinstance(x, VmapInterpreter) and x.batch_size() for x in own):
        # A derivative rule transforms the callback after its value was checked, and an
        # empty map computes nothing.
        return call(*arrays)
    levels = []
    for layer in sorted(own, key=lambda x: x.level(), reverse=True):
        arrays, axes = zip(*(_split_batch(x, layer.level()) for x in arrays), strict=True)
        if any(axis is not None for axis in axes):
            call = torch.func.vmap(call, in_dims=axes, randomness=layer.randomness())
            levels.append(layer.level())
    result = _run_for_caller(mode, call, arrays, _builder(function))
    if isinstance(result, torch.Tensor):
        for level in reversed(levels):
            result = _ft._add_batch_dim(result, 0, level)
    return result


def evaluate_closed(name, function, *arrays):
    """The function at constant arguments, refused if it varies with a captured tensor."""
    result = function(*_constant(arrays))
    if _varies(result):
        raise closed_over(name)
    return result
