"""Slice 3d: conversion between Structax and Lineax operators."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

import structax as sx
from structax.operators import Banded, Diagonal, Linear, Sum

lx = pytest.importorskip("lineax")

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(23)

n = 6

a = rng.standard_normal((n, n))

spd = a @ a.T + n * np.eye(n)

d = jnp.asarray(rng.uniform(1, 2, n))

y = jnp.asarray(rng.standard_normal(n))


def convert():
    from structax.interop.lineax import from_lineax, to_lineax

    return from_lineax, to_lineax


@pytest.mark.parametrize(
    ("make", "kind"),
    [
        (lambda: lx.MatrixLinearOperator(jnp.asarray(a)), "dense"),
        (lambda: lx.DiagonalLinearOperator(d), "diag"),
        (lambda: lx.IdentityLinearOperator(jax.ShapeDtypeStruct((n,), jnp.float64)), "identity"),
    ],
    ids=["matrix", "diagonal", "identity"],
)
def test_leaves_keep_their_kind(make, kind):
    from_lineax, _ = convert()
    op = make()
    K = from_lineax(op)
    np.testing.assert_allclose(sx.compute(K @ y).value, op.mv(y))
    assert kind in repr(K).lower()


def test_composites_keep_their_structure():
    from_lineax, _ = convert()
    op = lx.MatrixLinearOperator(jnp.asarray(a)) @ lx.DiagonalLinearOperator(d)
    op = op + 2.0 * lx.IdentityLinearOperator(jax.ShapeDtypeStruct((n,), jnp.float64))
    K = from_lineax(op)
    np.testing.assert_allclose(sx.compute(K @ y).value, op.mv(y))
    np.testing.assert_allclose(
        sx.compute(sx.solve(K, y)).value, jnp.linalg.solve(op.as_matrix(), y)
    )


def test_a_function_operator_becomes_a_map_known_by_its_action():
    from_lineax, _ = convert()
    matrix = jnp.asarray(spd)
    op = lx.FunctionLinearOperator(
        lambda x: matrix @ x, jax.ShapeDtypeStruct((n,), jnp.float64), lx.positive_semidefinite_tag
    )
    K = from_lineax(op)
    assert sx.positive_semidefinite in K.properties
    # Lineax has no tag for definiteness, so CG needs the stronger promise from the user.
    K = sx.assume(K, sx.positive_definite)
    x = sx.compute(sx.solve(K, y, method=sx.CG(rtol=1e-12)), limits=sx.Limits(form=0))
    assert x.ok
    np.testing.assert_allclose(x.value, np.linalg.solve(spd, y), rtol=1e-8)


def test_tags_become_promises():
    from_lineax, _ = convert()
    tagged = lx.MatrixLinearOperator(
        jnp.asarray(spd), (lx.symmetric_tag, lx.positive_semidefinite_tag)
    )
    K = from_lineax(tagged)
    assert sx.symmetric in K.properties
    assert sx.positive_semidefinite in K.properties


complex_symmetric = [[1.0, 1j], [1j, -1.0]]

complex_psd = [[1.0, 1j], [-1j, 1.0]]

real_psd = [[1.0, -1.0], [-1.0, 1.0]]


@pytest.mark.parametrize(
    ("matrix", "tag", "promises"),
    [
        (real_psd, lx.symmetric_tag, {sx.symmetric, sx.hermitian}),
        (complex_symmetric, lx.symmetric_tag, {sx.symmetric}),
        (real_psd, lx.positive_semidefinite_tag, {sx.positive_semidefinite}),
        (complex_psd, lx.positive_semidefinite_tag, {sx.positive_semidefinite}),
    ],
    ids=["real-symmetric", "complex-symmetric", "real-psd", "complex-psd"],
)
def test_imports_only_the_written_tags(matrix, tag, promises):
    from_lineax, _ = convert()
    matrix = jnp.array(matrix)
    wrapped = lx.TaggedLinearOperator(lx.MatrixLinearOperator(matrix), tag)
    operator = from_lineax(wrapped)
    assert operator.properties == promises
    np.testing.assert_allclose(sx.compute(operator.H @ y[:2]).value, matrix.conj().T @ y[:2])


@pytest.mark.parametrize(
    ("matrix", "promise", "tags"),
    [
        (real_psd, sx.symmetric, {lx.symmetric_tag}),
        (complex_symmetric, sx.symmetric, {lx.symmetric_tag}),
        (real_psd, sx.hermitian, {lx.symmetric_tag}),
        (complex_psd, sx.hermitian, set()),
        (real_psd, sx.positive_semidefinite, {lx.symmetric_tag, lx.positive_semidefinite_tag}),
        (complex_psd, sx.positive_semidefinite, {lx.positive_semidefinite_tag}),
        ([[2.0, 1j], [-1j, 2.0]], sx.positive_definite, {lx.positive_semidefinite_tag}),
    ],
    ids=[
        "real-symmetric",
        "complex-symmetric",
        "real-hermitian",
        "complex-hermitian",
        "real-psd",
        "complex-psd",
        "complex-pd",
    ],
)
def test_exports_only_the_implied_tags(matrix, promise, tags):
    _, to_lineax = convert()
    matrix = jnp.array(matrix)
    native = to_lineax(sx.dense(matrix, promise))
    assert native.tags == tags
    np.testing.assert_allclose(native.T.mv(y[:2]), matrix.T @ y[:2])


@pytest.mark.parametrize("size", [1, 4])
def test_tridiagonal_keeps_the_bands_in_their_original_order(size):
    from_lineax, _ = convert()
    off = jnp.arange(1.0, size)
    native = lx.TridiagonalLinearOperator(jnp.arange(1.0, size + 1), 2 * off, -off)
    operator = from_lineax(native)
    assert isinstance(operator, Banded)
    for op, matrix in ((operator, native.as_matrix()), (operator.T, native.as_matrix().T)):
        result = sx.compute(op @ y[:size], limits=sx.Limits(form=0))
        np.testing.assert_allclose(result.value, matrix @ y[:size])


@pytest.mark.parametrize(("dtype", "kind"), [(jnp.float32, Diagonal), (jnp.float64, Linear)])
def test_pytree_diagonal_keeps_each_leafs_arithmetic(dtype, kind):
    from_lineax, _ = convert()
    vector = (jnp.array(4097, dtype=jnp.float32), jnp.array(1, dtype=dtype))
    native = lx.DiagonalLinearOperator(vector)
    operator = from_lineax(native)
    answer = sx.compute(operator @ ravel_pytree(vector)[0], limits=sx.Limits(form=0))
    expected = ravel_pytree(native.mv(vector))[0]
    assert answer.ok and answer.value.dtype == expected.dtype
    np.testing.assert_array_equal(answer.value, expected)
    assert isinstance(operator, kind)


@pytest.mark.parametrize(
    ("dtype", "off"), [(jnp.float64, (1j, 2j)), (jnp.float32, (2**-25, 2**-24))]
)
@pytest.mark.filterwarnings("ignore:Casting complex values to real discards the imaginary part")
@pytest.mark.filterwarnings("ignore:scatter inputs have incompatible types")
def test_mixed_tridiagonal_accumulates_into_the_main_diagonal_dtype(dtype, off):
    from_lineax, _ = convert()
    native = lx.TridiagonalLinearOperator(
        jnp.array([2.0, 3.0], dtype=dtype), jnp.array([off[0]]), jnp.array([off[1]])
    )
    vector = jnp.ones(2, dtype=dtype)
    operator = from_lineax(native)
    answer = sx.compute(operator @ vector, limits=sx.Limits(form=0))
    expected = native.mv(vector)
    assert answer.ok and answer.value.dtype == expected.dtype
    np.testing.assert_array_equal(answer.value, expected)
    assert isinstance(operator, Linear)


@pytest.mark.parametrize(
    ("in_dtype", "out_dtype"),
    [(jnp.float64, jnp.float32), (jnp.float32, jnp.float64)],
)
def test_identity_between_widths_preserves_native_rounding(in_dtype, out_dtype):
    from_lineax, _ = convert()
    domain = jax.ShapeDtypeStruct((1,), in_dtype)
    codomain = jax.ShapeDtypeStruct((1,), out_dtype)
    native = lx.IdentityLinearOperator(domain, codomain)
    vector = jnp.array([1 + 2**-30], dtype=in_dtype)
    operator = from_lineax(native)
    assert isinstance(operator, Linear)
    result = sx.compute(operator @ vector, limits=sx.Limits(form=0))
    assert result.ok and result.value.dtype == jnp.result_type(in_dtype, out_dtype)
    np.testing.assert_array_equal(result.value, native.mv(vector))


def test_rectangular_identity_preserves_padding_and_transpose_truncation():
    from_lineax, _ = convert()
    domain = jax.ShapeDtypeStruct((2,), y.dtype)
    codomain = jax.ShapeDtypeStruct((3,), y.dtype)
    native = lx.IdentityLinearOperator(domain, codomain)
    operator = from_lineax(native)
    for op, source, vector in ((operator, native, y[:2]), (operator.T, native.T, y[:3])):
        answer = sx.compute(op @ vector, limits=sx.Limits(form=0))
        assert answer.ok
        np.testing.assert_array_equal(answer.value, source.mv(vector))


def test_imports_composite_weights_and_nested_tags():
    from_lineax, _ = convert()
    native = -(lx.DiagonalLinearOperator(d) * 0.75) / 2
    native = lx.TaggedLinearOperator(lx.TaggedLinearOperator(native, lx.symmetric_tag), ())
    operator = from_lineax(native)
    assert isinstance(operator, Sum)
    assert operator.properties == {sx.symmetric, sx.hermitian}
    np.testing.assert_allclose(sx.compute(operator @ y).value, native.mv(y))


def test_a_pytree_map_and_its_complex_adjoint_act_on_flat_vectors():
    from_lineax, _ = convert()
    matrix = jnp.array([[1j, 2, 3 - 1j], [2j, 4 + 1j, -1]])
    blocks = {k: (row[:2], row[2]) for k, row in zip(("a", "b"), matrix, strict=True)}
    scalar = jax.ShapeDtypeStruct((), matrix.dtype)
    native = lx.PyTreeLinearOperator(blocks, {"a": scalar, "b": scalar})
    operator = from_lineax(native)
    assert operator.shape == (2, 3)
    assert isinstance(operator, Linear)
    orientations = ((operator, matrix), (operator.H, matrix.conj().T), (operator.T, matrix.T))
    for op, reference in orientations:
        vector = (1 + 2j) * y[: reference.shape[1]]
        answer = sx.compute(op @ vector, limits=sx.Limits(form=0))
        assert answer.ok
        np.testing.assert_allclose(answer.value, reference @ vector)


@pytest.mark.parametrize(
    ("function", "fields"),
    [
        (lambda x: (1 + 2j) * x, jnp.float32),
        (lambda z: z.real, jnp.complex64),
        (lambda pair: pair[0] + pair[1].real, (jnp.float32, jnp.complex64)),
        (lambda x: (x, (1 + 2j) * x), jnp.float32),
    ],
    ids=["real-to-complex", "complex-to-real", "mixed-domain", "mixed-codomain"],
)
def test_a_single_operator_requires_one_scalar_field(function, fields):
    from_lineax, _ = convert()
    domain = jax.tree.map(lambda dtype: jax.ShapeDtypeStruct((), dtype), fields)
    native = lx.FunctionLinearOperator(function, domain)
    with pytest.raises(TypeError, match="real and imaginary parts as separate real leaves") as exc:
        from_lineax(native)
    assert "float32" in str(exc.value) and "complex64" in str(exc.value)


def test_a_real_function_acts_on_both_parts_of_a_complex_vector():
    from_lineax, _ = convert()
    matrix = jnp.array([[1.0, 2.0], [3.0, -1.0]], dtype=jnp.float32)
    domain = jax.ShapeDtypeStruct((2,), matrix.dtype)
    native = lx.FunctionLinearOperator(lambda x: matrix @ x, domain)
    operator = from_lineax(native)
    vector = jnp.array([2 + 3j, -1j])
    for op, reference in ((operator, matrix), (operator.H, matrix.T)):
        answer = sx.compute(op @ vector, limits=sx.Limits(form=0))
        assert answer.ok and answer.value.dtype == vector.dtype
        np.testing.assert_allclose(answer.value, reference @ vector)


def test_a_function_without_a_native_transpose_uses_its_linear_transpose():
    from_lineax, _ = convert()

    class ForwardOnly(lx.FunctionLinearOperator):
        def transpose(self):
            raise NotImplementedError

    matrix = jnp.array([[1j, 2.0], [-2j, 3.0]])
    native = ForwardOnly(lambda x: matrix @ x, jax.ShapeDtypeStruct((2,), matrix.dtype))
    vector = jnp.array([0.5j, 1.0])
    answer = sx.compute(from_lineax(native).H @ vector, limits=sx.Limits(form=0))
    assert answer.ok
    np.testing.assert_allclose(answer.value, matrix.conj().T @ vector)


def test_jacobian_arrays_remain_inputs_of_the_imported_map():
    from_lineax, _ = convert()
    x = jnp.array([2.0, -3.0])
    v = jnp.array([1.0 + 2j, -4j])

    def model(x, scale):
        return scale * x**2

    def imported(scale):
        return from_lineax(lx.JacobianLinearOperator(model, x, scale))

    def loss(scale):
        return sx.compute(imported(scale) @ v, limits=sx.Limits(form=0)).value.sum().real

    first, second = jnp.array([3.0, 1.5]), jnp.array([4.0, -2.0])
    assert sx.plan(imported(first) @ v) is sx.plan(imported(second) @ v)
    np.testing.assert_allclose(jax.jit(loss)(second), (2 * second * x * v).sum().real)
    np.testing.assert_allclose(jax.grad(loss)(second), 2 * x * v.real)


def test_to_lineax_applies_by_the_plan_and_solves_in_lineax():
    _, to_lineax = convert()
    K = sx.diag(d, sx.positive_definite) + sx.low_rank(jnp.asarray(rng.standard_normal((n, 2))))
    op = to_lineax(K, limits=sx.Limits(form=0))
    np.testing.assert_allclose(op.mv(y), sx.compute(K @ y, limits=sx.Limits(form=0)).value)
    assert lx.is_positive_semidefinite(op) and lx.is_symmetric(op)
    solution = lx.linear_solve(op, y, lx.CG(rtol=1e-12, atol=1e-12)).value
    np.testing.assert_allclose(solution, sx.compute(sx.solve(K, y)).value, rtol=1e-8)


def test_to_lineax_works_under_jit_and_grad():
    _, to_lineax = convert()

    def loss(d):
        op = to_lineax(sx.diag(d, sx.positive_definite), limits=sx.Limits(form=0))
        return jnp.sum(lx.linear_solve(op, y, lx.CG(rtol=1e-12, atol=1e-12)).value)

    np.testing.assert_allclose(jax.jit(loss)(d), jnp.sum(y / d))
    np.testing.assert_allclose(jax.grad(loss)(d), -y / d**2)
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(d), -y / d**2)


def test_a_round_trip_keeps_the_action():
    from_lineax, to_lineax = convert()
    K = sx.dense(spd, sx.positive_definite)
    back = from_lineax(to_lineax(K))
    np.testing.assert_allclose(sx.compute(back @ y).value, spd @ y)


def test_a_round_trip_keeps_an_oriented_banded_solve_plan():
    from_lineax, to_lineax = convert()
    lower = jnp.array([1j, -1j])
    matrix = sx.banded((lower, jnp.full(3, 4.0), lower.conj()), (-1, 0, 1), sx.positive_definite).T
    limits = sx.Limits(form=0)
    back = from_lineax(to_lineax(matrix, limits=limits))
    assert type(back) is type(matrix)
    assert (back.orientation, back.properties) == (matrix.orientation, matrix.properties)
    original = sx.solve(matrix, y[:3])
    restored = sx.solve(back, y[:3])
    assert sx.plan(restored, limits=limits) is sx.plan(original, limits=limits)
    answer = sx.compute(restored, limits=limits)
    assert answer.ok
    explicit = np.diag(np.full(3, 4.0)) + np.diag(lower, -1) + np.diag(lower.conj(), 1)
    np.testing.assert_allclose(answer.value, np.linalg.solve(explicit.T, y[:3]))


def test_lineax_materialisation_and_lu_respect_the_form_limit(monkeypatch):
    _, to_lineax = convert()
    u = jnp.asarray(a[:, :2])
    operator = sx.diag(d, sx.positive_definite) + sx.low_rank(u)
    expected = np.diag(d) + u @ u.T

    def no_basis(*args, **kwargs):
        pytest.fail("the form limit must be checked before the basis is allocated")

    for limit, cap in ((0, 0), (None, 12)):
        op = to_lineax(operator, limits=sx.Limits(form=limit))
        with monkeypatch.context() as patch:
            patch.setattr(jnp, "eye", no_basis)
            for form in (
                op.as_matrix,
                lambda: lx.materialise(op),
                lambda: lx.linear_solve(op, y, lx.LU()),
            ):
                with pytest.raises(sx.PlanningError, match=f"36 entries.*limit is {cap}"):
                    form()

    op = to_lineax(operator, limits=sx.Limits(form=36))
    np.testing.assert_allclose(op.as_matrix(), expected)
    np.testing.assert_allclose(lx.materialise(op).as_matrix(), expected)
    np.testing.assert_allclose(lx.linear_solve(op, y, lx.LU()).value, np.linalg.solve(expected, y))


def test_lineax_forms_through_the_shorter_side_and_transposes_without_conjugation(monkeypatch):
    _, to_lineax = convert()
    a = jnp.array([[1j, 2, -1], [3, 4j, 2]])
    b = jnp.array([2j, 3, 4])
    matrix = a * b
    dense = to_lineax(sx.dense(matrix).H, limits=sx.Limits(form=0))
    np.testing.assert_array_equal(dense.as_matrix(), matrix.conj().T)

    op = to_lineax(sx.dense(a) @ sx.diag(b), limits=sx.Limits(form=6))
    sizes = []
    eye = jnp.eye

    def basis(size, **kwargs):
        sizes.append(size)
        return eye(size, **kwargs)

    monkeypatch.setattr(jnp, "eye", basis)
    np.testing.assert_allclose(op.as_matrix(), matrix)
    np.testing.assert_allclose(op.T.as_matrix(), matrix.T)
    assert sizes == [2, 2]
    unformed = to_lineax(sx.dense(a) @ sx.diag(b), limits=sx.Limits(form=0))
    adjoint = lx.conj(unformed).T
    np.testing.assert_allclose(adjoint.mv(y[:2]), matrix.conj().T @ y[:2])
    with pytest.raises(sx.PlanningError, match="6 entries.*limit is 0"):
        adjoint.as_matrix()


def test_converted_arrays_are_pytree_leaves_and_reuse_the_action_plan():
    from structax.api import _compile

    _, to_lineax = convert()

    def make(values):
        term = sx.diag(values)
        return to_lineax(sx.kron(term, term), limits=sx.Limits(form=0))

    values = d[:3]
    first, second = make(values), make(2 * values)
    leaves, tree = jax.tree.flatten(first)
    assert len(leaves) == 1
    np.testing.assert_array_equal(leaves[0], values)
    assert jax.tree.structure(second) == tree
    rhs = jnp.arange(9.0)
    expected = jnp.kron(values, values) * rhs
    np.testing.assert_allclose(first.mv(rhs), expected)
    misses = _compile.cache_info().misses
    np.testing.assert_allclose(second.mv(rhs), 4 * expected)
    assert _compile.cache_info().misses == misses

    traces = []

    @jax.jit
    def apply(op, x):
        traces.append(None)
        return op.mv(x)

    np.testing.assert_allclose(apply(first, rhs), expected)
    np.testing.assert_allclose(apply(second, rhs), 4 * expected)
    assert len(traces) == 1


def test_failed_exact_matrix_is_nan_in_lineax_working_precision():
    _, to_lineax = convert()

    def form(row):
        a = sx.sparse(jnp.array([9]), row, jnp.array([0]), (2, 2))
        return to_lineax(a, limits=sx.Limits(form=4)).as_matrix()

    for run in (form, jax.jit(form)):
        assert np.isnan(run(jnp.array([2]))).all()
        np.testing.assert_array_equal(run(jnp.array([1])), [[0.0, 0.0], [9.0, 0.0]])
