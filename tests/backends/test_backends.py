import importlib
import importlib.util
import itertools
import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.backend_tables import assert_predicates_preserve_backend_tables
from support.cases import all_axis_cases as representative_cases

import structax as stx
from structax import kernels
from structax.backends import (
    backend_of,
    by_name,
    canonical_dtype,
    providing,
    register_kinds,
)
from structax.kernels import streams
from structax.operators import Dense
from structax.planner.structure import separate_inputs
from structax.preconditioning import solve_adi
from structax.queries import Apply


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_joint_stack_solve_and_logdet_share_one_mapped_banded_factorization(backend, monkeypatch):
    count, n = 3, 7
    rng = np.random.default_rng(45)
    off = rng.uniform(-0.4, 0.4, size=(count, n - 1))
    diagonal = 2 + rng.random((count, n))
    rhs = rng.normal(size=count * n)

    def queries(o, d, b):
        blocks = stx.structures.mapped_direct_sum(
            lambda a, v: stx.banded((a, v, a), (-1, 0, 1), stx.positive_definite), o, d
        )
        return stx.solve(blocks, b), stx.logdet(blocks)

    with jax.enable_x64():
        array = jnp.asarray if backend == "jax" else pytest.importorskip("torch").from_numpy
        arrays = tuple(map(array, (off, diagonal, rhs)))
        kernels = by_name(backend).kernels
        cholesky = kernels["banded_cholesky"]
        calls = []

        def factor(bands, *, width):
            calls.append((bands.shape, width))
            return cholesky(bands, width=width)

        monkeypatch.setattr(by_name(backend), "kernels", {**kernels, "banded_cholesky": factor})
        plan = stx.plan(queries(*arrays))
        if backend == "jax":
            lax_map = jax.lax.map
            factored_maps = []

            def mapped(function, xs):
                before = len(calls)
                result = lax_map(function, xs)
                if len(calls) > before:
                    factored_maps.append(xs[0].shape[0])
                return result

            monkeypatch.setattr(jax.lax, "map", mapped)
            solve, logdet = jax.jit(lambda *xs: plan.results(queries(*xs)))(*arrays)
            assert factored_maps == [count]
        else:
            solve, logdet = plan.results(queries(*arrays))

    assert calls == [((2, n), 1)]
    (mapped_factor,) = (
        ins
        for ins in plan._program.body
        if ins.op == "map" and any(j.op == "banded_cholesky" for j in ins.inputs[0].body)
    )
    body = mapped_factor.inputs[0].body
    (cholesky_step,) = (j for j in body if j.op == "banded_cholesky")
    assert dict(mapped_factor.static)["count"] == count
    assert cholesky_step.work.flops == 4 * n
    assert mapped_factor.work.flops == count * sum(j.work.flops for j in body)

    blocks = np.stack(
        [np.diag(d) + np.diag(o, 1) + np.diag(o, -1) for d, o in zip(diagonal, off, strict=True)]
    )
    assert solve.ok and logdet.ok
    expected = np.linalg.solve(blocks, rhs.reshape(count, n, 1))
    np.testing.assert_allclose(solve.value, expected.ravel(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(logdet.value, np.linalg.slogdet(blocks)[1].sum(), rtol=1e-12)


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("dtype", [np.int64, np.float64])
def test_numpy_solve_uses_the_same_physical_dtype_and_plan_under_jit(x64, dtype):
    def query(a, b):
        return stx.solve(stx.dense(a, stx.positive_definite), b)

    a = np.diag(np.array([2, 4], dtype=dtype))
    b = np.ones(2, dtype=dtype)
    with jax.enable_x64(x64):
        plan = stx.plan(query(a, b))
        expected = np.float64 if x64 else np.float32
        physical = dtype if x64 else (np.int32 if dtype == np.int64 else np.float32)
        assert canonical_dtype(a) == physical
        assert canonical_dtype(np.dtype(dtype)) == dtype

        def solve(a, b):
            q = query(a, b)
            assert stx.plan(q) is plan
            return plan(q)

        for value in (solve(a, b), jax.jit(solve)(a, b)):
            assert value.dtype == expected
            np.testing.assert_allclose(value, [0.5, 0.25])


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize(("order", "sign"), [([1, 0], -1), ([2, 0, 1], 1)])
def test_permutation_sign_is_signed_for_every_index_type(backend, dtype, order, sign):
    indices = np.array(order, dtype=dtype)
    with jax.enable_x64():
        if backend == "jax":
            indices = jnp.asarray(indices)
        elif backend == "torch":
            indices = pytest.importorskip("torch").from_numpy(indices)

        assert canonical_dtype(indices) == np.dtype(dtype)
        parity = kernels.permutation_sign(indices)
        assert canonical_dtype(parity) == np.dtype(np.int32)
        assert int(parity) == sign
        answer = stx.results(stx.slogdet(stx.permutation(indices)))
    assert answer.status == stx.Status.OK
    np.testing.assert_equal(tuple(map(float, answer.value)), (sign, 0.0))


@pytest.mark.torch
@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.uint64])
def test_torch_adjoint_permutation_accepts_unsigned_indices(dtype):
    torch = pytest.importorskip("torch")
    p = torch.from_numpy(np.array([1, 2, 0], dtype=dtype))
    inverse = kernels.inverse_permutation(p)
    assert inverse.dtype == p.dtype
    vector = torch.arange(3, dtype=torch.float64)
    answer = stx.results(stx.apply(stx.permutation(p).H, vector))
    assert answer.status == stx.Status.OK
    torch.testing.assert_close(answer.value, torch.tensor([2.0, 0.0, 1.0], dtype=vector.dtype))


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ["uint16", "uint32", "uint64"])
def test_torch_shell_dtypes_are_indices_but_cannot_be_matrix_entries_or_vectors(dtype):
    torch = pytest.importorskip("torch")
    indices = torch.tensor([1, 0], dtype=getattr(torch, dtype))
    message = rf"PyTorch has no arithmetic for torch\.{dtype}.*torch.int64 or a floating tensor"
    with pytest.raises(TypeError, match=message):
        stx.diag(indices)
    with pytest.raises(TypeError, match=message):
        stx.solve(stx.identity(2), indices)
    answer = stx.results(stx.apply(stx.permutation(indices), torch.tensor([3.0, 5.0])))
    assert answer.ok
    torch.testing.assert_close(answer.value, torch.tensor([5.0, 3.0]))


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_boolean_query_vector_needs_a_numeric_cast(backend):
    b = np.array([True, True])
    if backend == "jax":
        b = jnp.asarray(b)
    if backend == "torch":
        b = pytest.importorskip("torch").from_numpy(b)
    with pytest.raises(TypeError, match="cast.*integer or floating"):
        stx.quadratic_form(stx.identity(2), b)


@pytest.mark.parametrize("dtype", [np.int8, np.uint16, np.int32])
def test_exact_integer_trace_preserves_the_entry_dtype(dtype):
    with jax.enable_x64():
        answer = stx.compute(stx.trace(stx.diag(np.array([2, 3], dtype=dtype))))
        assert answer.dtype == dtype
        assert answer == 5


@pytest.mark.torch
def test_torch_dtype_dispatch_and_hilbert_pullback():
    torch = pytest.importorskip("torch")
    x = torch.tensor([0.4 + 0.3j, -1.2j], dtype=torch.complex128, requires_grad=True)
    indices = torch.tensor([1, 0], dtype=torch.int32)
    weights = torch.tensor([1.5j, -0.3 + 0.7j], dtype=x.dtype)
    backend = backend_of(x, indices)
    assert by_name("torch") is backend
    assert canonical_dtype(x) == canonical_dtype(x.dtype) == np.dtype("complex128")
    with pytest.raises(TypeError, match="mix"):
        backend_of(x, jnp.ones(2))

    def value(v, i):
        return (v[i] * weights).detach(), i

    def pullback(args, result, bars):
        return backend.vjp(lambda pair: pair[0][pair[1]] * weights, args, bars[0])

    y, i = backend.implicit(value, vjp=pullback)(x, indices)
    assert torch.equal(i, indices)
    y.abs().square().sum().backward()
    expected = 2 * x.detach() * weights.abs().square().flip((0,))
    torch.testing.assert_close(x.grad, expected)


@pytest.mark.torch
def test_torch_kernel_table_and_eager_scalar_operands():
    torch = pytest.importorskip("torch")
    x = torch.tensor([-1.0, 2.0], dtype=torch.float32)
    assert by_name("torch").kernels.keys() == by_name("jax").kernels.keys()
    assert providing("matmul") == (by_name("jax"), by_name("torch"))
    assert providing("directional") == (by_name("jax"), by_name("torch"))
    assert torch.equal(kernels.lt(0, x), x > 0)
    assert torch.equal(kernels.logical_and(True, x > 0), x > 0)
    torch.testing.assert_close(kernels.maximum(x, 0), torch.clamp_min(x, 0))
    padded = kernels.pad(kernels.flip(x), before=1, after=2)
    assert padded.device == x.device and padded.dtype == x.dtype
    torch.testing.assert_close(padded, x.new_tensor([0, 2, -1, 0, 0]))
    with pytest.raises(ValueError, match="nonnegative"):
        kernels.pad(x, before=-1)
    z = torch.complex(x, x.abs())
    assert torch.equal(kernels.lt(z, 2 + 3j), torch.tensor([True, True]))
    torch.testing.assert_close(kernels.maximum(z, 2 + 1j), z.new_tensor([2 + 1j, 2 + 2j]))


@pytest.mark.torch
def test_torch_registers_operators_and_queries_as_pytrees_on_first_use():
    torch = pytest.importorskip("torch")
    pytree = pytest.importorskip("torch.utils._pytree")

    a = torch.eye(3)
    b = torch.arange(3, dtype=a.dtype)
    scale = a.new_tensor(0.5)
    assert backend_of(a).name == "torch"
    query = stx.apply(stx.dense(a, stx.positive_definite) + scale * stx.identity(3), b)
    leaves, structure = pytree.tree_flatten(query)
    assert {id(v) for v in leaves} == {id(a), id(b), id(scale)}
    restored = pytree.tree_unflatten(leaves, structure)
    assert restored.operator.weights[0] == 1
    assert stx.positive_definite in restored.operator.terms[0].properties
    assert restored.vector is b


def test_using_only_jax_leaves_torch_unimported():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
import structax as stx
from structax.kernels import streams
from structax.backends import by_name, providing
stx.identity(1)
assert providing('matmul') == (by_name('jax'),)
assert providing('unknown') == ()
assert 'torch' not in sys.modules
""",
        ],
        check=True,
    )


@pytest.mark.torch
def test_structured_torch_solves_keep_device_and_precision():
    torch = pytest.importorskip("torch")
    c = torch.tensor([4.0, 0.5, 0.0, 0.5], dtype=torch.float32)
    i = torch.arange(4)
    b = torch.tensor([1.0, 2.0, -1.0, 0.5], dtype=c.dtype)
    off = c[1].repeat(3)
    cases = (
        (stx.circulant(c, stx.positive_definite), c[(i[:, None] - i) % 4]),
        (stx.toeplitz(c, stx.positive_definite), c[(i[:, None] - i).abs()]),
        (
            stx.banded((c[0].repeat(4), off, off), (0, -1, 1), stx.positive_definite),
            c[0] * torch.eye(4, dtype=c.dtype) + torch.diag(off, -1) + torch.diag(off, 1),
        ),
    )
    for operator, matrix in cases:
        x, determinant = stx.results((stx.solve(operator, b), stx.logdet(operator)))
        assert x.ok and determinant.ok
        assert x.value.dtype == c.dtype and x.value.device == c.device
        torch.testing.assert_close(x.value, torch.linalg.solve(matrix, b))
        torch.testing.assert_close(determinant.value, torch.linalg.slogdet(matrix)[1])


def test_dispatch_and_registration_preserve_data_and_structure():
    backend = backend_of()
    a = jnp.array([[4.0, 0.2], [0.2, 2.0]])
    b = jnp.array([1.0, 2.0])
    assert backend_of((a, b)) is backend_of(np.ones((2,))) is backend
    register_kinds()
    register_kinds()
    query = Apply(operator=Dense(a, orientation="transpose"), vector=b)
    np.testing.assert_array_equal(jax.tree.leaves(query)[0], a)
    assert len(jax.tree.leaves(query)) == 2
    compiled = jax.jit(lambda q: q)(query)
    assert compiled.operator.orientation == "transpose"
    np.testing.assert_array_equal(compiled.vector, b)
    result = jax.jit(lambda v: stx.Result(v, 0, stx.Diagnostics(v.sum(), 0, 0)))(b)
    np.testing.assert_array_equal(result.value, b)


def test_method_pytrees_and_nested_weights_share_the_planners_data_fields():
    rhs = jnp.array([1.0, 3.0])
    scale = jnp.array(0.7)
    coefficient = stx.dense(jnp.eye(2)) + scale * stx.diag(jnp.array([1.0, 2.0]))
    explicit = stx.diag(jnp.array([2.0, 3.0]))
    identity = jax.jit(lambda q: q)

    def unit(a):
        return stx.identity(a.shape[0])

    for preconditioner in ("auto", unit, explicit):
        q = stx.solve(coefficient, rhs, method=stx.methods.CG(preconditioner=preconditioner))
        _, arrays = separate_inputs(q)
        leaves = jax.tree.leaves(q)
        assert tuple(map(id, leaves)) == tuple(map(id, arrays))
        assert all(isinstance(x, jax.Array) for x in leaves)
        restored = identity(q)
        exact, dynamic = restored.operator.operand.weights
        assert type(exact) is int and exact == 1
        np.testing.assert_array_equal(dynamic, scale)
        actual = restored.method.preconditioner
        if preconditioner is explicit:
            np.testing.assert_array_equal(actual.values, explicit.values)
        else:
            assert actual is preconditioner


def test_typeless_identity_plans_follow_the_default_real_precision():
    unit = stx.identity(4)
    quantities = stx.slogdet(unit), stx.logdet(unit), stx.diagonal(unit)
    previous = None
    for x64, dtype in ((False, np.float32), (True, np.float64)):
        with jax.enable_x64(x64):
            plan = stx.plan(quantities)
            assert plan is not previous
            determinant, logarithm, diagonal = plan(quantities)
            for actual, expected in zip(
                (*determinant, logarithm, diagonal),
                (1, 0, 0, np.ones(4)),
                strict=True,
            ):
                assert actual.dtype == dtype
                np.testing.assert_array_equal(actual, expected)
            previous = plan


def test_reverse_rule_uses_adjoint_solve_under_jit():
    with jax.enable_x64(True):
        backend = backend_of()
        a = jnp.array([[3.0, 2.0], [0.4, 4.0]])
        b = jnp.array([1.0, -0.5])
        w = jnp.array([0.5, 1.0])

        def primal(a, b):
            return jax.lax.stop_gradient(jnp.linalg.solve(a, b))

        def pullback(args, result, cotangent):
            a, _ = args
            adjoint = jnp.linalg.solve(a.T, cotangent)
            return -jnp.outer(adjoint, result), adjoint

        solve = backend.implicit(primal, vjp=pullback)

        def loss(a, b):
            return w @ solve(a, b)

        gradients = jax.jit(jax.grad(loss, argnums=(0, 1)))(a, b)
        reference = jax.grad(lambda a, b: w @ jnp.linalg.solve(a, b), argnums=(0, 1))(a, b)
        for actual, expected in zip(gradients, reference, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-12)
        pulled = backend.vjp(lambda x: a @ x, b, w)
        np.testing.assert_allclose(pulled, a.T @ w)


def test_implicit_reverse_rule_batches_matrices_and_rhs():
    with jax.enable_x64(True):
        a = jnp.array([[[3.0, 0.5], [0.2, 4.0]], [[4.0, 1.0], [0.3, 3.0]]])
        b = jnp.array([[1.0, 2.0], [-1.0, 3.0]])
        w = jnp.array([0.5, 2.0])

        def solve(matrix, rhs):
            return jax.lax.stop_gradient(jnp.linalg.solve(matrix, rhs))

        def adjoint(args, x, bar):
            matrix, _ = args
            z = jnp.linalg.solve(matrix.T, bar)
            return -jnp.outer(z, x), z

        implicit = backend_of(a).implicit(solve, vjp=adjoint)

        def batched_gradient(fn):
            one = jax.grad(lambda matrix, rhs: w @ fn(matrix, rhs), argnums=(0, 1))
            return jax.jit(jax.vmap(one))(a, b)

        for actual, reference in zip(
            batched_gradient(implicit), batched_gradient(jnp.linalg.solve), strict=True
        ):
            np.testing.assert_allclose(actual, reference, atol=1e-12)


def test_complex_vjp_returns_the_adjoint_in_the_hilbert_pairing():
    with jax.enable_x64(True):
        backend = backend_of()
        a = jnp.array([[2j, 1 - 0.5j], [2 + 1j, -1j]])
        z = jnp.array([0.2 - 0.3j, -1 + 2j])
        weight = jnp.array([0.5 + 2j, 1 - 0.6j])
        coefficient = 0.3 + 0.7j
        bar = backend.vjp(lambda x: a @ x + coefficient * x.conj(), z, weight)
        reference = a.conj().T @ weight + coefficient * weight.conj()
        np.testing.assert_allclose(bar, reference, atol=1e-13)


@pytest.mark.parametrize("family", ["jax", "torch"])
def test_jvp_of_several_inputs_and_outputs(family):
    make = jnp.asarray if family == "jax" else pytest.importorskip("torch").as_tensor
    a, b, da, db = map(make, ([2.0, 3.0], [-1.0, 4.0], [0.5, 2.0], [3.0, -2.0]))

    def function(pair):
        x, y = pair
        return x * y, x @ y

    def derivative(x, y, dx, dy):
        return by_name(family).jvp(function, (x, y), (dx, dy))

    evaluations = (derivative, jax.jit(derivative)) if family == "jax" else (derivative,)
    for evaluate in evaluations:
        product, dot = evaluate(a, b, da, db)
        np.testing.assert_allclose(product, da * b + a * db)
        np.testing.assert_allclose(dot, da @ b + a @ db)


@pytest.mark.parametrize("family", ["jax", "torch"])
def test_scalar_pullback_uses_the_output_precision_for_its_seed(family):
    calls = []
    if family == "jax":
        make = jnp.asarray
        widen = jnp.float64
    else:
        torch = pytest.importorskip("torch")
        make = torch.as_tensor
        widen = torch.Tensor.double

    def loss(x):
        calls.append(1)
        return (widen(x) ** 3).sum()

    backend = by_name(family)
    x, dx = (make(np.array(row, np.float32)) for row in ([1.0, 2.0], [0.25, -1.0]))
    with jax.enable_x64():
        hessian_vector = backend.jvp(lambda point: backend.vjp(loss, point, 1), x, dx)
    assert calls == [1]
    assert canonical_dtype(hessian_vector) == np.float32
    np.testing.assert_allclose(hessian_vector, 6 * x * dx)


def test_hessian_of_a_constant_python_float_is_zero_in_eager_and_jitted_jax():
    def constant(point):
        return 1.0

    def action(point):
        return stx.compute(stx.apply(stx.hessian(constant, point), point))

    x = jnp.array([1.0, 2.0])
    np.testing.assert_array_equal(action(x), jnp.zeros_like(x))
    np.testing.assert_array_equal(jax.jit(action)(x), jnp.zeros_like(x))


def test_jax_output_spec_only_traces_the_model():
    calls = []
    backend = by_name("jax")

    def model(x, matrix):
        jax.debug.callback(calls.append, x)
        return (matrix @ x).astype(jnp.float32)

    point, matrix = jnp.ones(2), jnp.ones((3, 2))
    assert backend.output_spec(model, point, matrix) == ((3,), np.dtype("float32"))
    assert not calls
    with pytest.raises(TypeError, match="one array"):
        backend.output_spec(lambda x: (x, x), point)


@pytest.mark.torch
def test_torch_output_spec_evaluates_once_on_the_given_tensors_without_gradients():
    torch = pytest.importorskip("torch")
    backend = by_name("torch")
    point = torch.ones(2, requires_grad=True)
    matrix = torch.ones((3, 2))
    bias = torch.arange(3)
    calls = []

    def model(x, design):
        calls.append((x is point, design is matrix, torch.is_grad_enabled()))
        return (design @ x + bias).double()

    assert backend.output_spec(model, point, matrix) == ((3,), np.dtype("float64"))
    assert calls == [(True, True, False)]
    with pytest.raises(TypeError, match="one array"):
        backend.output_spec(lambda x: (x, x), point)


def test_complex_implicit_and_vjp_against_directional_differences():
    with jax.enable_x64(True):
        backend = backend_of()
        a = jnp.array([[1 + 2j, -0.5j], [2 - 0.2j, 1j]])
        z = jnp.array([0.4 - 0.7j, 1.1 + 0.5j])
        scale = 0.6
        weight = jnp.array([0.2 + 0.8j, -0.7 - 0.4j])

        def nonlinear(args):
            x, t = args
            return t * x.conj() ** 2, (jnp.vdot(x, x).real, jnp.int32(0))

        def primal(x, t):
            y, info = nonlinear((x, t))
            return a @ x + y, info

        def pullback(args, result, bars):
            dx, dt = backend.vjp(nonlinear, args, bars)
            return a.conj().T @ bars[0] + dx, dt

        custom = backend.implicit(
            lambda x, t: jax.tree.map(jax.lax.stop_gradient, primal(x, t)), vjp=pullback
        )

        def loss(function, x, t):
            y, (power, _) = function(x, t)
            return jnp.vdot(weight, y).real + 0.35 * power

        dz, dt = jax.jit(jax.grad(lambda x, t: loss(custom, x, t), argnums=(0, 1)))(z, scale)
        delta = 1e-5
        for v, s in ((jnp.array([0.0, 1j]), 0.0), (jnp.array([1 - 2j, 0.4 + 0.2j]), -0.5)):
            above = loss(primal, z + delta * v, scale + delta * s)
            below = loss(primal, z - delta * v, scale - delta * s)
            directional = jnp.sum(dz * v).real + dt * s
            np.testing.assert_allclose(directional, (above - below) / (2 * delta), atol=2e-10)


@pytest.mark.parametrize("family", ["jax", "torch"])
def test_complex_hilbert_pullback_returns_auxiliary_value_once(family):
    calls = []

    def function(x):
        calls.append(1)
        return x**2, x.real * 3

    make = jnp.asarray if family == "jax" else pytest.importorskip("torch").as_tensor
    x, bar = make(1 + 2j), make(-1 + 1j)
    result, aux = by_name(family).vjp(function, x, bar, has_aux=True)
    assert calls == [1]
    np.testing.assert_allclose(np.asarray(result), 2 * (1 - 2j) * (-1 + 1j))
    np.testing.assert_allclose(np.asarray(aux), 3)


@pytest.mark.parametrize("family", ["jax", "legacy", "torch"])
def test_random_keys_are_opaque_and_deterministic(family):
    from structax import kernels

    if family == "torch":
        torch = pytest.importorskip("torch")
        key, other = torch.tensor(91), torch.tensor(92)
        before = torch.get_rng_state()
    else:
        new_key = jax.random.key if family == "jax" else jax.random.PRNGKey
        key, other = new_key(91), new_key(92)
    assert canonical_dtype(key, key=True) == "key"
    if family == "jax":
        assert canonical_dtype(key) == "key"
        with pytest.raises(TypeError, match="key"):
            kernels.add(key, key)
    else:
        assert np.issubdtype(canonical_dtype(key), np.integer)

    def draws(seed):
        return kernels.normal(seed, shape=(8192,), dtype=np.complex64)

    make = jax.jit(draws) if family != "torch" else draws
    values = np.asarray(make(key))
    np.testing.assert_array_equal(values, np.asarray(make(key)))
    assert not np.array_equal(values, np.asarray(make(other)))
    for component in (values.real, values.imag):
        assert abs(component.mean()) < 0.03 and abs(component.var() - 0.5) < 0.03
    if family == "torch":
        assert torch.equal(before, torch.get_rng_state())


@pytest.mark.torch
@pytest.mark.parametrize("method", [stx.methods.Lanczos(), stx.methods.LOBPCG()])
def test_torch_seed_in_public_spectral_plans(method):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(57)
    matrix = rng.normal(size=(8, 8))
    matrix = matrix + matrix.T
    a = torch.as_tensor(matrix)
    operator = stx.linear(lambda x, m: m @ x, a.shape, np.float64, stx.hermitian, inputs=(a,))
    query = stx.eigvals(operator, k=2, method=method, key=torch.tensor(73))
    answer = stx.results(query)
    assert answer.ok and isinstance(answer.value, torch.Tensor)
    np.testing.assert_allclose(answer.value, np.linalg.eigvalsh(matrix)[-2:][::-1], rtol=1e-7)


@pytest.mark.parametrize("family", ["jax", "legacy", "torch"])
def test_split_keys_drive_independent_reproducible_sign_probes(family):
    from structax import ir, kernels

    if family == "torch":
        torch = pytest.importorskip("torch")
        key = torch.tensor(-13, dtype=torch.int64)
        global_state = torch.get_rng_state()
    else:
        make_key = jax.random.key if family == "jax" else jax.random.PRNGKey
        key = make_key(13)
    sym = ir.Value(key.shape, "key")
    with ir.Builder((sym,)) as builder:
        assert kernels.split_key(sym, count=0) == ()
        (only,) = kernels.split_key(sym, count=1)
        assert only.dtype == "key" and only.shape == key.shape
        children = kernels.split_key(sym, count=2)
        probes = [
            kernels.rademacher(child, shape=(4096,), dtype=np.complex64) for child in children
        ]
        program = builder.finish(probes)
    backend = backend_of(key)

    def draw(seed):
        return tuple(r.value for r in ir.run(program, (seed,), backend))

    run = jax.jit(draw) if family != "torch" else draw
    first, second = map(np.asarray, run(key))
    left, right = kernels.split_key(key, count=2)
    for probe, child in ((first, left), (second, right)):
        assert probe.dtype == np.complex64 and np.all((probe == 1) | (probe == -1))
        np.testing.assert_array_equal(
            probe, kernels.rademacher(child, shape=(4096,), dtype=np.complex64)
        )
        assert abs(probe.mean()) < 0.06
    assert abs(np.mean(first * second)) < 0.06
    np.testing.assert_array_equal(first, np.asarray(run(key)[0]))
    with pytest.raises(ValueError, match="nonnegative"):
        kernels.split_key(key, count=-1)
    assert kernels.split_key(key, count=0) == ()
    assert len(kernels.split_key(key, count=1)) == 1
    if family == "torch":
        high_bits = kernels.split_key(key + (1 << 32), count=2)
        assert not torch.equal(left, high_bits[0]) and left.device == key.device
        assert torch.equal(global_state, torch.get_rng_state())
    else:
        native = jax.random.split(key, 2)
        np.testing.assert_array_equal(jax.random.key_data(right), jax.random.key_data(native[1]))


def _loop_solve(matrix, rhs):
    def step(state):
        i, x = state
        return i + 1, x + (rhs - matrix @ x) / jnp.diag(matrix)

    return jax.lax.while_loop(lambda s: s[0] < 50, step, (0, jnp.zeros_like(rhs)))[1]


def _implicit_loop_solve():
    def tangent(args, directions, x):
        matrix, _ = args
        dm, db = directions
        return _loop_solve(matrix, db - dm @ x)

    def pullback(args, x, bar):
        matrix, _ = args
        adjoint = _loop_solve(matrix.T, bar)
        return -jnp.outer(adjoint, x), adjoint

    return by_name("jax").implicit(_loop_solve, jvp=tangent, vjp=pullback)


def test_implicit_loop_composes_with_jvp_grad_jit_and_nested_vmap():
    with jax.enable_x64():
        matrix = jnp.array([[3.0, 0.5], [-0.4, 2.0]])
        matrices = jnp.stack([matrix, 1.5 * matrix, 2 * matrix], axis=2)
        rhs, drhs = jnp.array([-0.5, 2.0]), jnp.array([0.3, -0.7])
        dm = jnp.array([[0.5, -0.25], [0.2, -0.4]])

        def exercise(solve):
            def value(m, b):
                return jnp.vdot(drhs, solve(m, b))

            def jvp(m, b):
                return jax.jvp(value, (m, b), (dm, drhs))

            grad = jax.grad(value, argnums=(0, 1))
            mapped = jax.vmap(value, in_axes=(2, None))
            nested = jax.vmap(jax.vmap(grad, in_axes=(2, None)), in_axes=(0, None))
            nested_values = jax.vmap(mapped, in_axes=(0, None))
            batches = jnp.stack([matrices, 2 * matrices])
            return (
                jvp(matrix, rhs),
                jax.jit(jvp)(matrix, rhs),
                jax.jvp(jax.jit(value), (matrix, rhs), (dm, drhs)),
                jax.jit(grad)(matrix, rhs),
                jax.grad(jax.jit(value), argnums=(0, 1))(matrix, rhs),
                jax.jit(jax.vmap(jvp, in_axes=(2, None)))(matrices, rhs),
                jax.jvp(mapped, (matrices, rhs), (jnp.stack([dm] * 3, axis=2), drhs)),
                jax.jit(jax.vmap(grad, in_axes=(2, None)))(matrices, rhs),
                jax.jit(jax.grad(lambda m, b: mapped(m, b).sum(), argnums=(0, 1)))(matrices, rhs),
                nested(batches, rhs),
                jax.jit(jax.grad(lambda b: nested_values(batches, b).sum()))(rhs),
                jax.grad(lambda m: value(m, rhs))(matrix),
            )

        actual, expected = exercise(_implicit_loop_solve()), exercise(jnp.linalg.solve)
        for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(x, y, atol=1e-12)


def test_implicit_complex_tangents_and_nondifferentiable_leaves():
    backend = by_name("jax")
    with jax.enable_x64():
        z = jnp.array([1 + 2j, -0.4j, 0.3 - 0.2j])
        dz = jnp.array([-0.2, 0.4 + 0.3j, 0.9j])
        index, key = jnp.array([2, 0, 1]), jax.random.key(5)
        coefficient = 0.75 + 0.5j

        def numerical(z):
            return coefficient * z[index] + jnp.conj(z)

        def value(z, index, key):
            return (numerical(z), index), (jnp.real(z[0]) * 0 + 1, key)

        def tangent(args, tangents, result):
            direction, di, dk = tangents
            assert di.dtype == dk.dtype == jax.dtypes.float0
            return (numerical(direction), None), (None, None)

        def pullback(args, result, cotangent):
            (bar, di), (unused, dk) = cotangent
            assert di.dtype == dk.dtype == jax.dtypes.float0
            return backend.vjp(numerical, args[0], bar), None, None

        wrapped = backend.implicit(value, jvp=tangent, vjp=pullback)
        (_, tangents) = jax.jit(
            lambda x, dx: jax.jvp(lambda y: wrapped(y, index, key), (x,), (dx,))
        )(z, dz)
        (dy, di), (zero, dk) = tangents
        assert di.dtype == dk.dtype == jax.dtypes.float0 and zero == 0
        np.testing.assert_allclose(dy, numerical(dz))
        actual = jax.grad(lambda x: jnp.vdot(dz, wrapped(x, index, key)[0][0]).real)(z)
        expected = jax.grad(lambda x: jnp.vdot(dz, numerical(x)).real)(z)
        np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("transform", ["jvp_grad", "grad_jvp", "hessian", "jacfwd_jacrev"])
def test_second_order_transforms_of_implicit_loops_are_refused(transform):
    solve = _implicit_loop_solve()
    direction = jnp.array([0.25, -0.5])
    point = jnp.array([0.5, 1.0])
    base = jnp.array([[3.0, 0.5], [0.3, 2.0]])

    def loss(x):
        return jnp.sum(solve(base + jnp.diag(x), direction))

    second = {
        "jvp_grad": lambda x: jax.jvp(jax.grad(loss), (x,), (direction,))[1],
        "grad_jvp": jax.grad(lambda x: jax.jvp(loss, (x,), (direction,))[1]),
        "hessian": jax.hessian(loss),
        "jacfwd_jacrev": jax.jacfwd(jax.jacrev(loss)),
    }[transform]
    for operation, x in (
        (second, point),
        (jax.jit(second), point),
        (jax.vmap(second), jnp.stack([point, 2 * point])),
        (jax.jit(jax.vmap(second)), jnp.stack([point, 2 * point])),
    ):
        with pytest.raises(stx.Unsupported, match="second derivatives of a plan"):
            operation(x)


@pytest.mark.torch
@pytest.mark.parametrize("query", ["dense solve", "sparse apply"])
@pytest.mark.parametrize("transform", ["functional_jvp", "double_backward"])
def test_torch_refuses_second_derivatives_of_a_plan(query, transform):
    torch = pytest.importorskip("torch")
    entries = torch.tensor([3.0, 1.0, -0.5, 2.0], requires_grad=True)
    vector = torch.tensor([2.0, -1.0], requires_grad=True)

    def value(v, x):
        if query == "dense solve":
            request = stx.solve(stx.dense(v.reshape(2, 2)), x)
        else:
            rows, cols = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 0, 0, 1])
            request = stx.sparse(v, rows, cols, (2, 2)) @ x
        return stx.compute(request)

    inputs = (entries, vector)
    if transform == "functional_jvp":
        directions = tuple(torch.ones_like(z) for z in inputs)
        with pytest.raises(stx.Unsupported, match="second derivatives of a Structax plan"):
            torch.autograd.functional.jvp(value, inputs, directions)
    else:
        left, right = torch.autograd.grad(value(*inputs).sum(), inputs, create_graph=True)
        with pytest.raises(stx.Unsupported, match="second derivatives of a Structax plan"):
            torch.autograd.grad(left.sum() + right.sum(), inputs)


@pytest.mark.torch
def test_implicit_missing_tangent_is_lazy():
    jax_fn = by_name("jax").implicit(lambda x: x * x, vjp=lambda args, y, bar: (2 * args[0] * bar,))
    x = jnp.array(2.0)
    assert jax.jit(jax.grad(jax_fn))(x) == 4
    with pytest.raises(stx.Unsupported, match="tangent"):
        jax.jvp(jax_fn, (x,), (x,))

    torch = pytest.importorskip("torch")
    x = torch.tensor(2.0, requires_grad=True)
    fn = by_name("torch").implicit(lambda v: v * v, vjp=lambda args, y, bar: (2 * args[0] * bar,))
    y = fn(x)
    assert y == 4 and torch.autograd.grad(y, x)[0] == 4
    assert torch.func.grad(fn)(x) == 4
    with pytest.raises(stx.Unsupported, match="tangent rule"):
        torch.func.jvp(fn, (x,), (torch.ones_like(x),))
    torch.testing.assert_close(torch.func.vmap(fn)(x[None]), (x * x)[None])
    empty = torch.empty((0, 2))
    torch.testing.assert_close(torch.func.vmap(fn)(empty), empty)
    with pytest.raises(stx.Unsupported, match="tangent rule"):
        torch.func.jacfwd(fn)(x)


def _multiply_probe(vector, matrix):
    return matrix @ vector


def _nested_estimate(estimator, matrix, diagonal, key, *, rtol=1e-12):
    a = stx.linear(
        _multiply_probe, matrix.shape, matrix.dtype, stx.positive_definite, inputs=(matrix,)
    )
    cg = stx.methods.CG(rtol=rtol, max_iterations=8, preconditioner=stx.diag(diagonal))
    if estimator is stx.methods.Hutchinson:
        return stx.trace(stx.inv(a), method=stx.methods.Hutchinson(7, inner_method=cg), key=key)
    return stx.logdet(
        a,
        method=stx.methods.SLQ(7, num_steps=matrix.shape[0], inner_method=cg, derivative="logdet"),
        key=key,
    )


def _probe_values(estimator, matrix, signs):
    if estimator is stx.methods.Hutchinson:
        return np.sum(signs * np.linalg.solve(matrix, signs), axis=0)
    eigenvalues, basis = np.linalg.eigh(matrix)
    return np.sum(np.log(eigenvalues)[:, None] * (basis.T @ signs) ** 2, axis=0)


@pytest.mark.slow
@pytest.mark.parametrize("estimator", [stx.methods.Hutchinson, stx.methods.SLQ])
@pytest.mark.parametrize("key", [jax.random.key, jax.random.PRNGKey], ids=["typed", "legacy"])
def test_nested_estimator_plan_batches_keys_and_preconditioner_values(estimator, key):
    with jax.enable_x64():
        matrix = jnp.array([[3.5, 0.5, -0.3], [0.5, 2.5, 0.25], [-0.3, 0.25, 1.8]])
        other = 0.8 * matrix + 0.7 * jnp.eye(3)
        inputs = [(matrix, jnp.diag(matrix), key(9)), (other, jnp.ones(3), key(26))]
        queries = [_nested_estimate(estimator, *args) for args in inputs]
        limits = stx.Limits(max_dense_entries=0)
        plan = stx.plan(queries[0], limits=limits)
        assert stx.plan(queries[1], limits=limits) is plan
        changed = _nested_estimate(estimator, *inputs[0], rtol=1e-6)
        assert stx.plan(changed, limits=limits) is not plan
        assert {id(x) for x in jax.tree.leaves(queries[0])} == {id(x) for x in inputs[0]}

        single = jax.jit(lambda q: plan.results(q))(queries[0])
        batch = jax.tree.map(lambda x, y: jnp.stack((x, y)), *queries)
        answers = jax.jit(jax.vmap(lambda q: plan.results(q)))(batch)
        assert single.ok and jnp.all(answers.ok)
        tag = streams.SLQ if estimator is stx.methods.SLQ else streams.HUTCHINSON
        samples = np.stack(
            [
                _probe_values(
                    estimator,
                    np.asarray(a),
                    np.asarray(jax.random.rademacher(jax.random.fold_in(k, tag), (3, 7), a.dtype)),
                )
                for a, _, k in inputs
            ]
        )
        np.testing.assert_allclose(single.value, samples[0].mean(), rtol=1e-11)
        np.testing.assert_allclose(answers.value, samples.mean(axis=1), rtol=1e-11)
        np.testing.assert_allclose(
            answers.diagnostics.standard_error, samples.std(axis=1, ddof=1) / np.sqrt(7), rtol=1e-11
        )


@pytest.mark.torch
@pytest.mark.parametrize("estimator", [stx.methods.Hutchinson, stx.methods.SLQ])
def test_torch_nested_estimator_and_gradient_use_the_seeded_probes(estimator):
    torch = pytest.importorskip("torch")
    matrix = torch.tensor(
        [[3.5, 0.5, -0.3], [0.5, 2.5, 0.25], [-0.3, 0.25, 1.8]],
        dtype=torch.float64,
        requires_grad=True,
    )
    direction = matrix.new_tensor([[0.25, -0.4, 0.6], [-0.4, 0.1, 0.3], [0.6, 0.3, -0.2]])
    key = torch.tensor(9, dtype=torch.int64)
    diagonal = matrix.detach().diagonal().clone()
    query = _nested_estimate(estimator, matrix, diagonal, key)
    rng_state = torch.get_rng_state()
    answer = stx.results(query, limits=stx.Limits(max_dense_entries=0))
    assert answer.ok
    (gradient,) = torch.autograd.grad(answer.value, matrix)
    assert torch.equal(rng_state, torch.get_rng_state())

    tag = streams.SLQ if estimator is stx.methods.SLQ else streams.HUTCHINSON
    bits = torch.randint(
        2,
        (3, 7),
        dtype=torch.int8,
        generator=torch.Generator().manual_seed(int(kernels.fold_in(key, tag=tag))),
    )
    signs = (2 * bits - 1).to(matrix.dtype)
    samples = _probe_values(estimator, matrix.detach().numpy(), signs.numpy())
    np.testing.assert_allclose(answer.value.detach(), samples.mean(), rtol=1e-11)
    solved = torch.linalg.solve(matrix.detach(), signs)
    right = -solved if estimator is stx.methods.Hutchinson else signs
    expected = (solved * (direction @ right)).sum(dim=0).mean()
    torch.testing.assert_close((gradient * direction).sum(), expected, rtol=1e-11, atol=1e-12)


def test_slq_applies_a_promised_inverse_by_its_named_solve():
    with jax.enable_x64():
        matrix = jnp.diag(jnp.array([2.0, 5.0]))
        a = stx.linear(
            _multiply_probe, matrix.shape, matrix.dtype, stx.positive_definite, inputs=(matrix,)
        )
        inverse = stx.assume(stx.inv(a), stx.positive_definite)
        cg = stx.methods.CG(rtol=1e-12, max_iterations=2, preconditioner=None)
        query = stx.logdet(
            inverse, method=stx.methods.SLQ(4, num_steps=2, inner_method=cg), key=jax.random.key(15)
        )
        answer = stx.results(query, limits=stx.Limits(max_dense_entries=0))
        assert answer.ok
        np.testing.assert_allclose(answer.value, -np.log(10.0), rtol=1e-12)


@pytest.mark.parametrize("name,kind", [("numpy", "NumPy"), ("jax", "JAX"), ("torch", "Torch")])
def test_adi_is_registered_on_each_backend_instance(name, kind):
    pytest.importorskip("torch" if name == "torch" else "jax" if name == "jax" else "scipy")
    backend = getattr(importlib.import_module(f"structax.backends.{name}"), kind)()
    assert {"_adi_scan", "_adi_shift_array"} <= backend.kernels.keys()
    assert solve_adi.where is None


ENV = {
    **os.environ,
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "CUDA_VISIBLE_DEVICES": "",
    "JAX_PLATFORMS": "cpu",
    "JAX_ENABLE_X64": "1",
}

INITIALIZE = """
import importlib
import json
import sys

import numpy as np
import torch
import structax as stx
from structax.kernels import streams
from structax.backends import by_name, use_backend

classes = {"numpy": "NumPy", "jax": "JAX", "torch": "Torch"}
tables = {}
for name in sys.argv[1:]:
    module = importlib.import_module("structax.backends." + name)
    backend = getattr(module, classes[name])()
    tables[name] = sorted(backend.kernels)
    by_name(name)

def instructions(body):
    return [
        [ins.op, [[list(map(str, v.shape)), str(v.dtype)] for v in ins.outputs],
         str(ins.work),
         [instructions(region.body) for region in ins.inputs if hasattr(region, "body")]]
        for ins in body
    ]

programs = {}
for name in classes:
    with use_backend(name):
        array = torch.as_tensor if name == "torch" else (
            importlib.import_module("jax.numpy").asarray if name == "jax" else np.asarray
        )
        diagonal = array(np.full(4, 3.0))
        u = array(np.full((4, 1), 0.1))
        rhs = array(np.arange(4, dtype=float))
        recurrence = stx.state_space.semiseparable_triangular(diagonal, u, u)
        toeplitz = stx.toeplitz(array(np.array([3., .2, .1, .05])), stx.positive_definite)
        rules = stx.api.default_rules.without("levinson", "diagonalize_tridiagonal_toeplitz")
        queries = (stx.solve(recurrence, rhs), stx.solve(toeplitz, rhs))
        plan = stx.plan(
            queries, rules=rules, limits=stx.Limits(max_dense_entries=0), verify_residuals=False
        )
        programs[name] = instructions(plan._program.body)
print(json.dumps({"tables": tables, "programs": programs}, sort_keys=True))
"""


@pytest.mark.torch
def test_backend_initialization_order_in_subprocesses():
    pytest.importorskip("jax")
    pytest.importorskip("torch")
    results = []
    for order in itertools.permutations(("numpy", "jax", "torch")):
        process = subprocess.run(
            [sys.executable, "-c", INITIALIZE, *order],
            env=ENV,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert process.returncode == 0, process.stderr
        results.append(json.loads(process.stdout))
    assert all(result == results[0] for result in results)
    tables = results[0]["tables"]
    assert tables["numpy"] == tables["jax"] == tables["torch"]
    programs = results[0]["programs"]
    assert programs["numpy"] == programs["jax"] == programs["torch"]


def test_backend_instances_own_their_kernel_tables():
    from structax.backends.numpy import NumPy

    left, right = NumPy(), NumPy()
    assert left.kernels is not right.kernels
    before = dict(right.kernels)
    with pytest.raises(TypeError):
        left.kernels["test_only"] = lambda: None
    assert right.kernels == before


def test_where_predicates_never_mutate_backend_tables():
    assert_predicates_preserve_backend_tables()


@pytest.mark.parametrize(
    *representative_cases(
        ("key", [jax.random.key, jax.random.PRNGKey]),
        ("estimator", [stx.methods.Hutchinson, stx.methods.SLQ]),
    )
)
def test_nested_estimator_plan_batches_keys_and_preconditioner_values_smoke(estimator, key):
    test_nested_estimator_plan_batches_keys_and_preconditioner_values(estimator, key)


def test_factored_pytree_axis_placeholders_and_aliases():
    from jax.custom_derivatives import SymbolicZero

    matrix = jnp.eye(2)
    operator = stx.dense(matrix)
    saved = stx.operators.Factored(operator, operator, jnp.array(0))
    leaves, tree = jax.tree.flatten(saved)
    assert len(leaves) == 2
    zero = SymbolicZero.from_primal_value(matrix)
    for placeholders in ((None, 0), (0, 0), (zero, zero)):
        axes = tree.unflatten(placeholders)
        mapped, axes_tree = jax.tree.flatten(axes, is_leaf=lambda v: v is None)
        assert axes_tree == tree
        assert all(a is b for a, b in zip(mapped, placeholders, strict=True))
    batched = tree.unflatten((jnp.stack((matrix, 2 * matrix)), leaves[1]))
    axes = tree.unflatten((0, None))
    values = jax.vmap(lambda op: op.factorization.matrix, in_axes=(axes,))(batched)
    np.testing.assert_array_equal(values, batched.operator.matrix)


def test_shared_leaves_revalidates_saved_aliases():
    from structax.fields import shared_leaves

    first, second = object(), object()
    _, indices = shared_leaves((first, first, second))
    assert shared_leaves((first, second, second), indices) == ((first, second), (0, 1, 1))
    assert shared_leaves((first, first), indices) == ((first,), (0, 0))
