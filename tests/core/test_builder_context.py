"""Tracing belongs to the dynamic scope of each builder."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from structax import Unsupported, kernels
from structax.backends import by_name
from structax.ir import Builder, Value, run


def test_overlapping_builders_restore_their_own_context_after_an_exception():
    workers = 4
    barrier = Barrier(workers)
    dtype = np.dtype("float64")

    def build(index):
        x = Value((2,), dtype)
        with Builder((x,), default_dtype=dtype) as outer:
            barrier.wait(timeout=15)
            start = x + kernels.constant(value=index, dtype=dtype)
            with pytest.raises(ArithmeticError), Builder((x,), default_dtype=dtype) as inner:
                inner.finish(x * (index + 2))
                raise ArithmeticError
            barrier.wait(timeout=15)
            program = outer.finish(start + 1)
        assert all(ins.op != "mul" for ins in program.body)
        with pytest.raises(Unsupported, match="active Builder"):
            kernels.neg(x)
        return run(program, (np.array([1.0, 2.0]),), by_name("numpy"))[0].value

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(build, range(workers))):
            np.testing.assert_array_equal(result, [index + 2, index + 3])


def test_einsum_work_keeps_symbolic_contraction_dimensions():
    m, n, r = (kernels.Poly.symbol(label, value) for label, value in zip("mnr", (2, 3, 4)))
    dtype = np.dtype("float64")
    a, b = Value((m, r), dtype), Value((r, n), dtype)
    with Builder((a, b), default_dtype=dtype) as builder:
        program = builder.finish(kernels.einsum(a, b, subscripts="ir,rj->ij"))
    ins = program.body[0]
    assert ins.outputs[0].shape == (m, n)
    assert ins.work.flops.terms == (m * n * r).terms
    assert ins.work.stored_entries.terms == (m * n).terms
