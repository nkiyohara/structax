"""Cached instruction kernels follow the active library and end with their program."""

import copy
import gc
import weakref
from contextlib import ExitStack
from dataclasses import replace

import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.backends import by_name
from structax.backends.table import KernelTable
from structax.ir import Instruction, Output, Program, Value, run, runtime
from structax.kernels.cost import Work
from structax.kernels.library import current_binding


def library(scale, name="gain"):
    def gain(x):
        return scale * x

    declare = k.composite_kernel(
        name=name,
        kernel_id=f"tests.{name}",
        result=lambda x: (x.shape, x.dtype),
        flops=lambda x: x.shape[0],
    )
    return k.Kernels(declare(gain)), gain


def program(*operations):
    """Apply the operations in turn to a vector of two entries."""
    values = [Value((2,), np.dtype(float)) for _ in range(len(operations) + 1)]
    code = Value((), np.dtype(np.int32))
    body = [
        Instruction(op, (x,), (), (y,), Work())
        for op, x, y in zip(operations, values, values[1:], strict=False)
    ]
    zero = (("value", 0), ("dtype", np.dtype(np.int32)))
    body.append(Instruction("constant", (values[0],), zero, (code,), Work()))
    return Program((values[0],), tuple(body), (Output(values[-1], code),))


def value(target, backend):
    (result,) = run(target, (np.ones(2),), backend)
    return result.value


@pytest.fixture
def numpy_backend():
    with stx.use_backend("numpy"):
        yield by_name("numpy")


def with_constant(operations, backend):
    """Close a test library over the native kernel that forms the status."""
    return k.Kernels.compose(stx.api.default_rules.kernels, operations).bind(backend)


def test_repeated_runs_resolve_each_kernel_once(numpy_backend, monkeypatch):
    target = program("gain", "gain")
    binding = with_constant(library(2.0)[0], numpy_backend)
    resolved = []
    original = runtime.routine

    def counted(backend, op, **options):
        resolved.append(str(op))
        return original(backend, op, **options)

    monkeypatch.setattr(runtime, "routine", counted)
    with binding.use():
        for _ in range(3):
            np.testing.assert_equal(value(target, numpy_backend), [4, 4])
    assert resolved == ["gain", "gain", "constant"]


def test_switching_the_active_library_switches_the_kernel(numpy_backend):
    """A plain kernel name means whatever the active library declares."""
    target = program("gain")
    double, triple = (with_constant(library(s)[0], numpy_backend) for s in (2.0, 3.0))
    for binding, expected in ((double, 2), (triple, 3), (double, 2)):
        with binding.use():
            np.testing.assert_equal(value(target, numpy_backend), [expected] * 2)
    with pytest.raises(stx.Unsupported, match="no bound kernel"):
        value(target, numpy_backend)


def test_resolved_instruction_rejects_another_active_library(numpy_backend):
    double, triple = (with_constant(library(s)[0], numpy_backend) for s in (2.0, 3.0))
    target = program(double.resolve("gain"))
    with double.use():
        np.testing.assert_equal(value(target, numpy_backend), [2, 2])
    with triple.use(), pytest.raises(stx.Unsupported, match="Stale"):
        value(target, numpy_backend)
    np.testing.assert_equal(value(target, numpy_backend), [2, 2])


@pytest.mark.parametrize("resolved", [False, True])
def test_changed_capture_stops_a_cached_instruction(numpy_backend, resolved):
    operations, gain = library(2.0)
    binding = with_constant(operations, numpy_backend)
    target = program(binding.resolve("gain") if resolved else "gain")
    with binding.use():
        np.testing.assert_equal(value(target, numpy_backend), [2, 2])
        gain.__closure__[0].cell_contents = 5.0
        with pytest.raises(stx.Unsupported, match="Stale"):
            value(target, numpy_backend)
        gain.__closure__[0].cell_contents = 2.0


def test_capture_changed_during_a_run_stops_the_next_instruction(numpy_backend):
    """Each instruction is checked when it runs, not once for the whole program."""
    operations, gain = library(2.0)

    def spoil(x):
        gain.__closure__[0].cell_contents = 5.0
        return x

    change = k.composite_kernel(
        name="spoil",
        kernel_id="tests.spoil",
        portable=False,
        result=lambda x: (x.shape, x.dtype),
        flops=lambda x: 0,
    )(spoil)
    binding = with_constant(k.Kernels.compose(operations, k.Kernels(change)), numpy_backend)
    harmless, spoiled = program("gain", "gain"), program("gain", "spoil", "gain")
    with binding.use():
        np.testing.assert_equal(value(harmless, numpy_backend), [4, 4])
        with pytest.raises(stx.Unsupported, match="Stale"):
            value(spoiled, numpy_backend)
        with pytest.raises(stx.Unsupported, match="Stale"):
            value(spoiled, numpy_backend)
        gain.__closure__[0].cell_contents = 2.0


def test_replaced_native_table_is_read_again(numpy_backend, monkeypatch):
    target = program("neg")
    np.testing.assert_equal(value(target, numpy_backend), [-1, -1])
    patched = {**numpy_backend.kernels, "neg": lambda x: 7 * x}
    monkeypatch.setattr(numpy_backend, "kernels", patched)
    np.testing.assert_equal(value(target, numpy_backend), [7, 7])
    patched["neg"] = lambda x: 8 * x
    np.testing.assert_equal(value(target, numpy_backend), [8, 8])


def bound_steps():
    gc.collect()
    return sum(type(item) is runtime._BoundSteps for item in gc.get_objects())


def test_cached_steps_are_bounded_and_released_with_the_program(numpy_backend):
    before = bound_steps()
    target = program("gain")
    for scale in range(1, 9):
        with with_constant(library(float(scale))[0], numpy_backend).use():
            np.testing.assert_equal(value(target, numpy_backend), [scale] * 2)
    # Only the latest library's steps remain, and a copy does not share them.
    assert bound_steps() == before + 1
    assert "_bound" not in vars(replace(target))
    alive = weakref.ref(target)
    del target
    assert bound_steps() == before
    assert alive() is None


@pytest.mark.parametrize("resolved", [False, True])
@pytest.mark.parametrize("warm", [False, True])
def test_copied_backend_is_rejected_by_a_binding(numpy_backend, resolved, warm):
    """A shallow copy shares the kernel table, but the binding belongs to the original."""
    binding = with_constant(library(2.0)[0], numpy_backend)
    target = program(binding.resolve("gain") if resolved else "gain")
    twin = copy.copy(numpy_backend)
    assert twin.kernels is numpy_backend.kernels
    with binding.use():
        if warm:
            np.testing.assert_equal(value(target, numpy_backend), [2, 2])
        with pytest.raises(stx.Unsupported, match="another backend"):
            value(target, twin)
        np.testing.assert_equal(value(target, numpy_backend), [2, 2])


@pytest.mark.parametrize("warm", [False, True])
def test_table_replaced_by_an_observer_applies_to_the_next_instruction(
    numpy_backend, monkeypatch, warm
):
    target = program("neg", "neg")
    if warm:
        np.testing.assert_equal(value(target, numpy_backend), [1, 1])
    table = numpy_backend.kernels
    replacement = KernelTable(numpy_backend, {**table, "neg": lambda x: 7 * x})

    def swap(ins, result):
        monkeypatch.setattr(numpy_backend, "kernels", replacement)

    (result,) = run(target, (np.ones(2),), numpy_backend, observe=swap)
    np.testing.assert_equal(result.value, [-7, -7])
    monkeypatch.setattr(numpy_backend, "kernels", table)
    np.testing.assert_equal(value(target, numpy_backend), [1, 1])


def test_table_replaced_by_a_kernel_applies_to_the_next_instruction(numpy_backend, monkeypatch):
    target = program("neg", "abs", "neg")
    native = numpy_backend.kernels
    replacement = KernelTable(numpy_backend, {**native, "neg": lambda x: 7 * x})
    swapping = []

    def absolute(x):
        if swapping:
            monkeypatch.setattr(numpy_backend, "kernels", replacement)
        return abs(x)

    table = KernelTable(numpy_backend, {**native, "abs": absolute})
    monkeypatch.setattr(numpy_backend, "kernels", table)
    np.testing.assert_equal(value(target, numpy_backend), [-1, -1])
    swapping.append(True)
    np.testing.assert_equal(value(target, numpy_backend), [7, 7])


@pytest.mark.parametrize("warm", [False, True])
def test_library_activated_by_an_observer_applies_to_the_next_instruction(numpy_backend, warm):
    """A later instruction is resolved only when it is reached, as its library may change."""
    target = program("gain", "gain")
    double, triple = (with_constant(library(s)[0], numpy_backend) for s in (2.0, 3.0))
    if warm:
        with double.use():
            np.testing.assert_equal(value(target, numpy_backend), [4, 4])
    with double.use(), ExitStack() as stack:

        def switch(ins, result):
            if current_binding() is double:
                stack.enter_context(triple.use())

        (result,) = run(target, (np.ones(2),), numpy_backend, observe=switch)
    np.testing.assert_equal(result.value, [6, 6])


def test_unresolved_instruction_fails_when_it_is_reached(numpy_backend):
    seen = []
    with pytest.raises(stx.Unsupported, match="no bound kernel"):
        run(
            program("neg", "gain"),
            (np.ones(2),),
            numpy_backend,
            observe=lambda ins, result: seen.append(str(ins.op)),
        )
    assert seen == ["neg"]
