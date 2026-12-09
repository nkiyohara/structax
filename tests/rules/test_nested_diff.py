"""First-order variation of composed exact queries."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.linalg import expm
from support.cases import representative_cases

import structax as stx
from structax import kernels
from structax.ir import Region


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


def _instructions(body):
    for instruction in body:
        yield instruction.op
        for argument in instruction.inputs:
            if isinstance(argument, Region):
                yield from _instructions(argument.body)


def _check_differential(function, reference, primals, directions):
    value, tangent = jax.jvp(function, primals, directions)
    expected, expected_tangent = jax.jvp(reference, primals, directions)
    np.testing.assert_allclose(value, expected, rtol=2e-10, atol=2e-10)
    np.testing.assert_allclose(tangent, expected_tangent, rtol=2e-10, atol=2e-10)

    _, vjp = jax.vjp(function, *primals)
    _, reference_vjp = jax.vjp(reference, *primals)
    seed = jnp.arange(value.size, dtype=value.real.dtype).reshape(value.shape) + 0.3
    if value.dtype.kind == "c":
        seed = seed + 0.4j
    cotangents = vjp(seed)
    for actual, wanted in zip(cotangents, reference_vjp(seed), strict=True):
        np.testing.assert_allclose(actual, wanted, rtol=2e-10, atol=2e-10)
    paired = sum(jnp.sum(c * d) for c, d in zip(cotangents, directions, strict=True))
    np.testing.assert_allclose(paired.real, jnp.sum(seed * tangent).real, atol=2e-10)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["right", "left", "trace"])
@pytest.mark.parametrize("complex_input", [False, True])
def test_nested_inverse(kind, complex_input):
    a = jnp.array([[0.6, -0.2], [0.1, 0.8]])
    b = jnp.array([[2.5, 0.4], [-0.1, 1.5]])
    x = jnp.array([[1.0, 0.4], [-1.0, 2.0]])
    if complex_input:
        a, b, x = a + 0.2j * b, b - 0.3j * a, x + 0.5j

    def query(a, b, x):
        left, inverse = stx.dense(a), stx.inv(stx.dense(b))
        if kind == "right":
            return stx.apply(left @ inverse, x)
        if kind == "left":
            return stx.apply(inverse @ left, x)
        return stx.trace(inverse @ left)

    def reference(a, b, x):
        if kind == "right":
            return a @ jnp.linalg.solve(b, x)
        if kind == "left":
            return jnp.linalg.solve(b, a @ x)
        return jnp.trace(jnp.linalg.solve(b, a))

    planned = stx.plan(query(a, b, x))
    function = jax.jit(lambda a, b, x: planned(query(a, b, x)))
    directions = (a.T / 7 + 0.2, -b.T / 9 + 0.1, x.T / 5)
    _check_differential(function, reference, (a, b, x), directions)
    assert list(_instructions(planned.forward.assembled.program.body)).count("lu") == 1
    for program in (planned.forward.program, planned.reverse.scalar_program):
        assert all(kernels.declaration(op).kind is None for op in _instructions(program.body))


def test_nested_inverse_failure_reaches_both_directions():
    matrix = jnp.array([[1.0, 0.0], [0.0, 0.0]])
    x = jnp.ones(2)

    def query(b):
        return stx.apply(stx.dense(jnp.eye(2) * 2) @ stx.inv(stx.dense(b)), x)

    result = stx.compute(query(matrix), return_result=True)
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(result.value).all()

    def function(b):
        return stx.compute(query(b))

    _, tangent = jax.jvp(function, (matrix,), (jnp.eye(2),))
    cotangent = jax.grad(lambda b: jnp.sum(function(b)))(matrix)
    assert np.isnan(tangent).all()
    assert np.isnan(cotangent).all()


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["sum", "product", "trace", "apply", "matrix"])
def test_nested_normal_function_chain(kind):
    a = jnp.array([[0.3, 0.1], [0.1, 0.5]])
    b = jnp.array([[0.6, -0.2], [0.1, 0.8]])
    x = jnp.array([1.0, -0.5])

    def query(a, b, x):
        chain = stx.exp(stx.exp(stx.dense(a, stx.hermitian)))
        operand = stx.dense(b)
        if kind == "apply":
            return chain @ x
        if kind == "matrix":
            return stx.matrix(chain)
        if kind == "sum":
            return stx.apply(chain + operand, x)
        if kind == "product":
            return stx.apply(operand @ chain, x)
        return stx.trace(operand @ chain)

    def reference(a, b, x):
        chain = expm(expm(a))
        if kind == "apply":
            return chain @ x
        if kind == "matrix":
            return chain
        if kind == "sum":
            return (chain + b) @ x
        if kind == "product":
            return b @ chain @ x
        return jnp.trace(b @ chain)

    planned = stx.plan(query(a, b, x))

    def function(a, b, x):
        return planned(query(a, b, x))

    da = jnp.array([[1.0, -0.2], [0.7, -0.4]])
    _check_differential(function, reference, (a, b, x), (da, b.T / 5, x / 3))
    for program in (planned.forward.program, planned.reverse.scalar_program):
        assert all(kernels.declaration(op).kind is None for op in _instructions(program.body))


def test_nested_normal_function_preserves_domain_status():
    matrix = stx.dense(jnp.array([[0.3, 1.0], [0.1, 0.5]]), stx.hermitian)
    operator = stx.exp(stx.exp(matrix))
    query = stx.trace(operator @ stx.dense(jnp.ones((2, 2))))
    answer = stx.compute(query, return_result=True)
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(answer.value)


@pytest.mark.parametrize(
    *representative_cases(("complex_input", [False, True]), ("kind", ["right", "left", "trace"]))
)
def test_nested_inverse_smoke(kind, complex_input):
    test_nested_inverse(kind, complex_input)


@pytest.mark.parametrize(
    *representative_cases(("kind", ["sum", "product", "trace", "apply", "matrix"]))
)
def test_nested_normal_function_chain_smoke(kind):
    test_nested_normal_function_chain(kind)
