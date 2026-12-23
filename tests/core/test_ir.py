import jax
import numpy as np
import pytest

from structax import Status, Unsupported, kernels
from structax.backends import backend_of, use_backend
from structax.ir import Builder, Output, Value, guard, require, run
from structax.ir.program import Region
from structax.ir.trace import variation


def test_equal_instructions_are_shared_and_dead_instructions_are_pruned():
    x = Value((kernels.Poly.constant(3),), np.dtype("float64"))
    with Builder((x,)) as builder:
        first = x + 2.0
        assert first is x + 2.0
        unused = first * x
        assert unused not in (first, x)
        status = require(kernels.all(first > 0))
        out = guard(first, status)
        assert status in (out + x).guards
        program = builder.finish((Output(out, status),))
    assert all(instruction.op != "mul" for instruction in program.body)
    data = np.array([1.0, 2.0, 3.0])
    (result,) = run(program, (data,), backend_of(data))
    np.testing.assert_allclose(result.value, data + 2)
    assert int(result.status) == 0
    with pytest.raises(Unsupported):
        bool(x)


@pytest.mark.parametrize("rows", [0, 2])
def test_map_returns_one_status_for_all_columns_of_its_slices(rows):
    x = Value((rows, 3), np.dtype("float64"))

    def checked(row):
        return guard(row, require(row > 0, per_column=True))

    with Builder((x,)) as builder:
        out = kernels.map(checked, x, count=rows)
        program = builder.finish(out)
    data = np.arange(rows * 3, dtype=float).reshape(rows, 3)
    (answer,) = run(program, (data,), backend_of(data))
    np.testing.assert_array_equal(answer.value, data)
    assert answer.status.shape == ()
    assert answer.status == (Status.UNRESOLVED if rows else Status.OK)


@pytest.mark.parametrize("axis", [0, 1, -1, (0, 1)])
def test_flip_keeps_column_failures_with_their_values(axis):
    x = Value((2, 3), np.dtype("float64"))
    with Builder((x,)) as builder:
        checked = guard(x, require(kernels.all(x > 0, axis=0), per_column=True))
        flipped = kernels.flip(checked, axis=axis)
        program = builder.finish(builder.result(flipped, columns=(3,)))
    data = np.array([[-1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    (answer,) = run(program, (data,), backend_of(data))
    expected = np.flip(data, axis=axis)
    np.testing.assert_array_equal(answer.value, expected)
    np.testing.assert_array_equal(answer.status, (expected < 0).any(axis=0) * Status.UNRESOLVED)


def test_flip_reduces_a_guard_without_matching_output_columns():
    x = Value((2, 3), np.dtype("float64"))
    with Builder((x,)) as builder:
        rows = require(kernels.all(x > 0, axis=1), per_column=True)
        flipped = kernels.flip(guard(x, rows), axis=1)
        program = builder.finish(builder.result(flipped, columns=(3,)))
    data = np.array([[-1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    (answer,) = run(program, (data,), backend_of(data))
    np.testing.assert_array_equal(answer.status, [Status.UNRESOLVED] * 3)


def test_variation_enters_a_region_declared_under_another_kernel_name():
    mapped = kernels.declaration("map")

    @kernels.kernel(result=mapped.result, flops=mapped.flops, regions=mapped.regions)
    def each_matrix(function, x, *, count): ...

    matrices = Value((3, 2, 2), np.dtype("float64"))
    with Builder((matrices,)) as builder:
        program = builder.finish(each_matrix(kernels.cholesky, matrices, count=3))
    assert variation(program.body, (matrices,))[1] == {"cholesky"}
    assert not variation(program.body, ())[1]


@pytest.mark.parametrize("optional", [(), (None,)])
def test_a_missing_optional_region_compiles_to_the_same_operands(optional):
    routine = kernels.declaration("conjugate_gradient")
    vector = Value((2,), np.dtype("float64"))
    with Builder((vector,)) as builder:
        x, _, _ = routine(lambda v: 2 * v, vector, *optional, rtol=1e-12, atol=0, max_iterations=1)
        program = builder.finish(x)
    (iteration,) = (ins for ins in program.body if ins.op == "conjugate_gradient")
    assert len(iteration.inputs) == 2
    b = np.array([1.0, -2.0])
    (answer,) = run(program, (b,), backend_of(b))
    np.testing.assert_allclose(answer.value, b / 2)


def test_nested_map_counts_stay_on_slices_and_leave_with_each_mapped_axis():
    x = Value((2, 3, 4), np.dtype("float64"))
    scale = Value((), x.dtype)
    with Builder((x, scale)) as builder:

        def outer(block):
            return kernels.map(lambda row: row + 2 * scale, block, count=3)

        out = kernels.map(outer, x, count=2)
        program = builder.finish(out)
    assert out.repeats == ()
    (outer_region,) = (v for ins in program.body for v in ins.inputs if isinstance(v, Region))
    (inner_region,) = (v for ins in outer_region.body for v in ins.inputs if isinstance(v, Region))
    assert outer_region.params[0].repeats == outer_region.results[0].repeats == (2,)
    assert inner_region.params[0].repeats == inner_region.results[0].repeats == (2, 3)
    assert all(v.repeats == () for v in inner_region.captures)
    data = np.arange(24.0).reshape(2, 3, 4)
    (answer,) = run(program, (data, np.array(2.0)), backend_of(data))
    np.testing.assert_allclose(answer.value, data + 4)


def test_hold_names_are_unique_within_each_fragment_and_return_the_value():
    from structax.ir import hold

    value = Value((2,), np.dtype("float64"))
    with Builder((value,)) as outer:
        assert hold("vector", value) is value
        for name in (None, 1, ""):
            with pytest.raises(ValueError, match="non-empty string"):
                hold(name, value)
        with pytest.raises(ValueError, match="duplicate held value 'vector'"):
            hold("vector", value)
        with Builder((value,)) as inner:
            hold("vector", value)
        assert inner.held == outer.held == {"vector": value}


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64, np.complex64])
@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("with_like", [False, True])
def test_scalar_constants_accept_numpy_values_without_dtype_warnings(dtype, array, with_like):
    scalar = np.asarray(2, dtype=dtype) if array else dtype(2)
    like = Value((), np.dtype("float64")) if with_like else None
    with Builder(()) as builder:
        value = builder.constant(scalar, like)
        program = builder.finish(value)
    expected_dtype = np.result_type(scalar.dtype, like.dtype) if with_like else scalar.dtype
    assert value.dtype == expected_dtype
    with use_backend("numpy"):
        (answer,) = run(program, (), backend_of(np.asarray(scalar)))
    assert answer.status == Status.OK
    np.testing.assert_array_equal(answer.value, scalar)


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_slq_inverse_differentiation_has_no_dtype_warnings():
    import jax.numpy as jnp

    import structax as stx

    def estimate(values):
        operator = stx.dense(jnp.diag(values), stx.positive_definite)
        inverse = stx.assume(stx.inv(operator), stx.positive_definite)
        query = stx.logdet(inverse, method=stx.methods.SLQ(2, num_steps=2), key=jax.random.key(15))
        return stx.compute(query)

    values = jnp.array([2.0, 5.0])
    value, gradient = jax.value_and_grad(estimate)(values)
    np.testing.assert_allclose(value, -np.log(10.0), rtol=1e-12)
    np.testing.assert_allclose(gradient, -1 / values, rtol=1e-12)
