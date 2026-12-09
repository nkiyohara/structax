import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.backends import backend_of, canonical_dtype
from structax.fields import array_leaves
from structax.operators import Product, Selection, Zero, identity_like, operators_in, same

jax.config.update("jax_enable_x64", True)


@pytest.fixture(params=["jax", "torch"])
def family(request):
    if request.param == "jax":
        return jnp.asarray, jax.devices("cpu")[0]
    torch = pytest.importorskip("torch")
    return torch.as_tensor, torch.device("cpu")


def array_values(values, dtype, imaginary=0):
    dtype = np.dtype(dtype)
    values = np.asarray(values)
    return np.asarray(
        values if dtype.kind != "c" else values + 1j * np.asarray(imaginary), dtype=dtype
    )


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("float32", "float64"),
        ("float64", "complex128"),
        ("complex64", "complex128"),
        ("complex128", "complex64"),
    ],
)
def test_astype_preserves_structure_entries_and_shared_arrays(family, source, target):
    make, _ = family
    values = make(np.array([2, 3, 5], dtype=source))
    entries = make(array_values(np.diag([2, 3, 5]), source, [[0, 1, 0], [-1, 0, 0], [0, 0, 0]]))
    coord = make(np.arange(3, dtype=np.int32))
    perm = make(np.array([2, 0, 1], dtype=np.int64))
    picks = make(np.array([2, 0], dtype=np.int16))
    weight = make(np.array(0.5, dtype=source))
    properties = () if source == "complex128" else (stx.positive_definite, stx.hermitian)
    diagonal = stx.diag(values, *properties)
    dense = stx.dense(entries, *properties).T
    sparse = stx.sparse(values, coord, coord, (3, 3), *properties)
    identity = stx.assume(stx.identity(3, dtype=source), *properties)
    banded = stx.banded((values,), (0,), *properties)
    zero = Zero((3, 3))
    selection = stx.select(picks, 3).H
    permutation = stx.permutation(perm).T
    summed = stx.assume(weight * dense + diagonal, *properties)
    cases = [
        dense,
        diagonal,
        identity,
        zero,
        banded,
        sparse,
        selection,
        permutation,
        stx.kron(diagonal, sparse),
        summed,
        dense @ diagonal,
        stx.block_diag(dense, banded),
    ]
    for operator in cases:
        changed = operator.astype(target)
        assert changed.dtype == np.dtype(target)
        assert changed.shape == operator.shape
        for first, second in zip(operators_in(operator), operators_in(changed), strict=True):
            assert type(first) is type(second)
            assert first.properties == second.properties
            if hasattr(first, "orientation"):
                assert first.orientation == second.orientation
        rhs = np.arange(operator.shape[1], dtype=target)
        limits = stx.Limits(form=operator.shape[0] * operator.shape[1])
        expected = np.asarray(stx.to_dense(operator, limits=limits)).astype(target) @ rhs
        actual = stx.compute(
            changed @ make(rhs), limits=stx.Limits(form=0), return_result=True
        ).unwrap()
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
        assert canonical_dtype(actual) == np.dtype(target)
    cast_sparse = sparse.astype(target)
    assert cast_sparse.rows is cast_sparse.cols is coord
    assert permutation.astype(target).indices is perm
    assert selection.astype(target).indices is picks
    cast_blocks = stx.block_diag(summed, sparse).astype(target)
    assert cast_blocks.blocks[0].terms[1].values is cast_blocks.blocks[1].values
    assert canonical_dtype(cast_blocks.blocks[0].weights[0]) == np.dtype(target)
    assert canonical_dtype(values) == np.dtype(source)


def test_cast_refuses_rounding_that_can_break_promises(family):
    make, _ = family
    narrow = stx.diag(make(np.array([1e-50, 1.0], dtype=np.float64)))
    promised = stx.assume(narrow + stx.identity(2) - stx.identity(2), stx.positive_definite)
    with pytest.raises(ValueError, match="promises"):
        promised.astype("float32")
    np.testing.assert_array_equal(narrow.astype("float32").values, [0, 1])
    with pytest.raises(ValueError, match="promises"):
        stx.orthonormal(make(np.eye(2))).astype("float32")
    with pytest.raises(ValueError, match="truncate"):
        narrow.astype("int32")
    with pytest.raises(ValueError, match="complex"):
        stx.diag(make(np.array([1j, 1]))).astype("float64")
    with pytest.raises(ValueError, match="complex weight"):
        (1j * narrow).astype("float64")
    with pytest.raises(TypeError, match="Boolean"):
        narrow.astype(bool)
    integer = stx.diag(make(np.array([1, 2], dtype=np.int32)))
    assert integer.astype("int32") is not integer
    with pytest.raises(ValueError, match="floating or complex"):
        stx.inv(integer).astype("int32")


def test_native_cpu_move_preserves_properties_coordinates_and_aliases(family):
    make, cpu = family
    x = make(np.array([2, 3, 5], dtype=np.float32))
    idx = make(np.arange(3, dtype=np.int32))
    op = stx.sparse(x, idx, idx, (3, 3), stx.positive_definite) + stx.diag(x)
    native_dtype = make(np.array(0, dtype=np.float64)).dtype
    moved = op.to(device=cpu, dtype=native_dtype)
    assert all(leaf.device == cpu for leaf in array_leaves(op.to("cpu")))
    assert type(moved) is type(op) and moved.shape == op.shape
    assert moved.terms[0].properties == op.terms[0].properties
    assert moved.terms[0].rows is moved.terms[0].cols
    assert moved.terms[0].values is moved.terms[1].values
    assert moved.dtype == np.dtype("float64")
    for leaf in array_leaves(moved):
        assert leaf.device == cpu
        assert backend_of(leaf).name == backend_of(x).name
    assert canonical_dtype(moved.terms[0].rows) == np.dtype("int32")
    np.testing.assert_array_equal(
        stx.compute(moved @ x, return_result=True).unwrap(), 2 * np.asarray(x) ** 2
    )


def test_cast_transform_precision_without_forming_a_matrix(family):
    make, cpu = family
    rhs = make(np.arange(1, 5, dtype=np.float32))
    fourier = stx.assume(stx.fourier(4).H, stx.unitary)
    sine = stx.assume(stx.sine(4), stx.hermitian)
    cast_fourier = fourier.to(cpu, dtype="complex128")
    cast_sine = sine.astype("float64")
    assert cast_fourier.orientation == fourier.orientation
    assert cast_fourier.properties == fourier.properties
    assert cast_sine.properties == sine.properties
    limits = stx.Limits(form=0)
    vector = np.asarray(rhs)
    for operator, expected in [
        (cast_fourier, np.fft.ifft(vector, norm="ortho")),
        (cast_sine, np.sqrt(2 / 5) * np.sin(np.pi / 5 * np.outer(vector, vector)) @ vector),
    ]:
        result = stx.compute(operator @ rhs, limits=limits, return_result=True).unwrap()
        assert canonical_dtype(result) == operator.dtype
        np.testing.assert_allclose(result, expected, rtol=2e-6, atol=2e-6)
    with pytest.raises(ValueError, match="complex dtype"):
        fourier.astype("float64")
    with pytest.raises(ValueError, match="floating or complex"):
        sine.astype("int32")


def test_action_only_device_moves_keep_model_dtype(family):
    make, cpu = family
    point = make(np.array([1.0, 2.0], dtype=np.float32))
    scale = make(np.array([3.0, 4.0], dtype=np.float32))

    def vector_function(x, a):
        return a * x**3

    def scalar_function(x, a):
        return vector_function(x, a).sum()

    cases = (
        (stx.linear(lambda v, a: a * v, (2, 2), point.dtype, inputs=(scale,)), [3, 8]),
        (stx.jacobian(vector_function, point, scale), [9, 96]),
        (stx.hessian(scalar_function, point, scale), [18, 96]),
    )
    for op, expected in cases:
        moved = op.to(cpu, dtype=point.dtype)
        assert moved.properties == op.properties
        assert moved.function is op.function
        assert all(leaf.device == cpu for leaf in moved.inputs)
        np.testing.assert_allclose(
            stx.compute(moved @ point, return_result=True).unwrap(), expected
        )
        with pytest.raises(TypeError, match="action-only operator"):
            op.astype("float64")


def test_stack_cast_and_saved_factorization(family):
    make, _ = family
    entries = make(np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32))
    stacked = stx.direct_sum(lambda row: stx.diag(row, stx.positive_definite), entries)
    cast = stacked.astype("complex128")
    assert cast.dtype == np.dtype("complex128") and cast.num_blocks == 2
    assert cast.bind_block().properties == stacked.bind_block().properties
    rhs = make(np.ones(4, dtype=np.complex128))
    np.testing.assert_array_equal(
        stx.compute(cast @ rhs, return_result=True).unwrap(), [2, 3, 4, 5]
    )
    saved = stx.factor(stx.dense(make(np.eye(2, dtype=np.float32)), stx.positive_definite))
    with pytest.raises(ValueError, match="before computing a factorization"):
        saved.astype("float64")


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_row_and_column_selections_for_leaves_sums_and_products(family, dtype):
    make, _ = family
    data = array_values(np.arange(1, 17).reshape(4, 4), dtype, np.arange(16, 0, -1).reshape(4, 4))
    diagonal = make(np.array([1, 2, 3, 4], dtype=dtype))
    dense, diag = stx.dense(make(data)), stx.diag(diagonal)
    picks = make(np.array([-1, 1, 1], dtype=np.int32))
    rows = [3, 1, 1]
    cols = [3, 1]
    limits = stx.Limits(form=16)
    for operator, reference in [
        (dense, data),
        (diag, np.diag(np.asarray(diagonal))),
        (dense + diag, data + np.diag(np.asarray(diagonal))),
        (dense @ diag, data * np.asarray(diagonal)),
    ]:
        view = operator[picks, -1:0:-2]
        assert isinstance(view, Product)
        assert isinstance(view.factors[0], Selection)
        assert isinstance(view.factors[-1], Selection)
        expected = reference[rows, :][:, cols]
        np.testing.assert_allclose(stx.to_dense(view, limits=limits), expected)
        np.testing.assert_allclose(stx.to_dense(view.H, limits=limits), expected.conj().T)
        np.testing.assert_allclose(stx.to_dense(operator[1:-1], limits=limits), reference[1:-1])
        assert operator[:, :] is operator
        assert operator[::-1, :].shape == operator.shape
    principal = diag[picks, picks]
    assert principal.factors[0].indices is principal.factors[-1].indices
    query = stx.diagonal(principal)
    limits = stx.Limits(form=0)
    assert "diagonal_selected_principal" in stx.explain(query, limits=limits)
    np.testing.assert_array_equal(
        stx.compute(query, limits=limits, return_result=True).unwrap(), [4, 2, 2]
    )


def test_selected_kronecker_uses_its_existing_matrix_free_rule(family):
    make, _ = family
    a = np.arange(63).reshape(7, 9) + 1j
    b = np.arange(88).reshape(11, 8) - 1j
    operator = stx.kron(stx.dense(make(a)), stx.dense(make(b)))
    rows, cols = [76, 2, 2], [71, 0, 47, 0]
    selected = operator[rows, cols]
    reference = np.kron(a, b)[rows, :][:, cols]
    x, y = make(np.arange(4) - 0.5j), make(np.arange(3) + 0.5j)
    queries = selected @ x, selected.H @ y
    plan = stx.plan(queries, limits=stx.Limits(form=0))
    assert "apply_selected_kronecker" in plan.explain()
    direct, adjoint = plan(queries, return_result=True)
    np.testing.assert_allclose(direct.unwrap(), reference @ np.asarray(x))
    np.testing.assert_allclose(adjoint.unwrap(), reference.conj().T @ np.asarray(y))


@pytest.mark.parametrize(
    ("key", "error"),
    [
        ((0, 1), TypeError),
        (0, TypeError),
        (([0],), IndexError),
        ((slice(None), [0], [1]), IndexError),
        ([True, False], TypeError),
        ([0, True], TypeError),
        ([1.0], TypeError),
        ([[0]], TypeError),
        (Ellipsis, TypeError),
        ([3], IndexError),
        ([-4], IndexError),
        (slice(None, None, 0), ValueError),
        (slice(None, None, 1.0), TypeError),
    ],
)
def test_index_validation(key, error):
    with pytest.raises(error):
        stx.identity(3)[key]


def test_empty_and_clipped_slices():
    operator = stx.dense(np.arange(12).reshape(3, 4))
    assert operator[:100, []].shape == (3, 0)
    assert operator[[], :].shape == (0, 4)
    np.testing.assert_array_equal(stx.to_dense(operator[:-100:-2, -100:100:2]), [[8, 10], [0, 2]])


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_left_and_right_vector_actions_are_lazy_and_use_transpose(family, dtype):
    make, _ = family
    matrix = array_values(np.array([[1, 2, 3], [4, 5, 6]]), dtype, [[2, -1, 0], [0, 3, 1]])
    left = array_values(np.array([1, 2]), dtype, [0.5, -1])
    right = array_values(np.array([3, 4, 5]), dtype, [0, 2, 1])
    op = stx.dense(make(matrix))
    for vector, operator in [(make(left) @ op, op.T), (op @ make(right), op)]:
        assert isinstance(vector, stx.Query)
        assert same(vector.operator, operator)
    actual_left, actual_right = stx.compute((make(left) @ op, op @ make(right)), return_result=True)
    np.testing.assert_allclose(actual_left.unwrap(), left @ matrix)
    np.testing.assert_allclose(actual_right.unwrap(), matrix @ right)
    if np.iscomplexobj(matrix):
        assert not np.allclose(actual_left.value, matrix.conj().T @ left)
    with pytest.raises(ValueError, match=r"A\.T @ B\.T"):
        make(left[None, :]) @ op
    with pytest.raises(ValueError, match="2 rows"):
        make(right) @ op
    batch_left = make(np.stack([left, left * 2]))
    np.testing.assert_allclose(
        stx.compute(op.T @ batch_left.T, return_result=True).unwrap().T,
        np.asarray(batch_left) @ matrix,
    )


def test_numpy_left_action():
    op = stx.dense(np.array([[1j, 2], [3, 4j]]))
    vector = np.array([2, 3j])
    query = vector @ op
    assert isinstance(query, stx.Query)
    np.testing.assert_allclose(
        stx.compute(query, return_result=True).unwrap(), vector @ np.asarray(op.matrix)
    )


def test_identity_like_respects_the_operator_dtype(family):
    make, _ = family
    for dtype in ["float32", "float64", "complex64", "complex128"]:
        operator = stx.diag(make(np.ones(3, dtype=dtype)))
        identity = identity_like(operator)
        assert identity.shape == (3, 3) and identity.dtype == np.dtype(dtype)
        assert identity_like(operator, dtype="int32").dtype == np.dtype("int32")
    assert identity_like(stx.permutation(make(np.arange(3)))).dtype is None
    assert identity_like(stx.fourier(3)).dtype == "complex"
    with pytest.raises(ValueError, match="square"):
        identity_like(stx.dense(make(np.ones((2, 3)))))
