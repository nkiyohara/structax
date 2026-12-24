"""SciPy sparse formats become coordinate operators without forming a matrix."""

import ast
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import linalg as spla

import structax as stx
from structax.interop import scipy as interop
from structax.operators import Linear, Zero

sp = pytest.importorskip("scipy.sparse")

from_scipy_sparse = pytest.importorskip("structax.interop.scipy").from_scipy_sparse

to_scipy_sparse = pytest.importorskip("structax.interop.scipy").to_scipy_sparse


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize(
    "format_name",
    ["csr_matrix", "csc_matrix", "coo_matrix", "csr_array", "csc_array", "coo_array", "lil_matrix"],
)
def test_formats_keep_shape_dtype_and_action(monkeypatch, dtype, format_name):
    reference = np.array([[0, 2, 0], [-3, 0, 4]], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        reference[1, 2] += 2j
    matrix = getattr(sp, format_name)(reference)

    def denied(*args, **kwargs):
        pytest.fail("The adapter formed a dense matrix")

    monkeypatch.setattr(matrix, "toarray", denied)
    monkeypatch.setattr(matrix, "todense", denied)
    with jax.enable_x64(True):
        operator = from_scipy_sparse(matrix)
        assert operator.shape == matrix.shape
        assert operator.dtype == matrix.dtype
        assert isinstance(operator.values, jax.Array)
        rhs = jnp.array([2, -1], dtype=dtype)
        answer = stx.results(operator.H @ rhs, limits=stx.Limits(max_dense_entries=0))
        assert answer.ok
        np.testing.assert_allclose(answer.value, reference.conj().T @ rhs)


def test_duplicate_coordinates_and_promises():
    matrix = sp.coo_array(([1.0, 3.0, 5.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
    with jax.enable_x64(True):
        operator = from_scipy_sparse(matrix, stx.symmetric, stx.positive_definite)
        assert operator.properties == {stx.symmetric, stx.positive_definite}
        assert operator.values.size == matrix.nnz == 3
        assert not matrix.has_canonical_format
        answer = stx.results(stx.diagonal(operator), limits=stx.Limits(max_dense_entries=0))
        assert answer.ok
        np.testing.assert_array_equal(answer.value, [4.0, 5.0])


@pytest.mark.parametrize("shape", [(3, 4), (0, 3), (3, 0)])
def test_empty_coordinates(shape):
    operator = from_scipy_sparse(sp.csr_array(shape, dtype=np.float32))
    assert operator.shape == shape
    assert operator.values.size == 0
    answer = stx.results(
        operator @ jnp.ones(shape[1], dtype=jnp.float32),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert answer.ok
    np.testing.assert_array_equal(answer.value, np.zeros(shape[0]))


@pytest.mark.torch
@pytest.mark.usefixtures("jax_x64_disabled")
def test_explicit_converter_selects_torch_and_preserves_precision():
    torch = pytest.importorskip("torch")
    matrix = sp.csc_matrix([[1 + 2j, 0], [0, 3 - 1j]])
    operator = from_scipy_sparse(matrix, backend="torch")
    answer = stx.results(operator @ torch.ones(2, dtype=torch.complex128))
    assert answer.ok
    torch.testing.assert_close(answer.value, torch.tensor([1 + 2j, 3 - 1j], dtype=torch.complex128))


@pytest.mark.usefixtures("jax_x64_disabled")
def test_invalid_input_and_jax_narrowing():
    with pytest.raises(TypeError, match="SciPy sparse matrix or array"):
        from_scipy_sparse(np.eye(2))
    with pytest.raises(ValueError, match="two-dimensional"):
        from_scipy_sparse(sp.coo_array(np.zeros(3)))
    with pytest.raises(ValueError, match="Enable JAX x64"):
        from_scipy_sparse(sp.eye(2, dtype=np.complex128))
    wide = sp.coo_array((np.ones(1, np.float32), ([0], [2**31])), shape=(1, 2**31 + 1))
    with pytest.raises(ValueError, match="Enable JAX x64"):
        from_scipy_sparse(wide)


@pytest.mark.parametrize("static_pattern", [False, True])
@pytest.mark.parametrize("format", ["coo", "csr", "csc"])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_export_round_trip_without_dense_conversion(
    monkeypatch, static_pattern, format, orientation
):
    source = sp.coo_array(
        (np.array([2 + 1j, -1j, 3 - 2j], np.complex64), ([1, 1, 0], [2, 2, 1])), shape=(2, 3)
    )
    operator = from_scipy_sparse(source, static_pattern=static_pattern)
    expected = source.toarray()
    if orientation in ("transpose", "adjoint"):
        operator, expected = operator.T, expected.T
    if orientation in ("adjoint", "conjugate"):
        operator, expected = operator.T.H, expected.conj()

    def denied(*args, **kwargs):
        pytest.fail("Sparse export must not form a dense matrix")

    with monkeypatch.context() as guard:
        guard.setattr(type(operator), "matvec", denied)
        guard.setattr(interop, "plan", denied)
        guard.setattr(sp.coo_array, "toarray", denied)
        exported = to_scipy_sparse(operator, format=format)
    assert isinstance(exported, getattr(sp, f"{format}_array"))
    assert exported.dtype == np.complex64 and exported.shape == expected.shape
    np.testing.assert_array_equal(exported.toarray(), expected)
    round_trip = from_scipy_sparse(exported, static_pattern=static_pattern)
    vector = jnp.arange(1.0, expected.shape[1] + 1, dtype=jnp.float32)
    answer = stx.results(round_trip @ vector, limits=stx.Limits(max_dense_entries=0))
    np.testing.assert_array_equal(answer.unwrap(), expected @ vector)


@pytest.mark.parametrize("static_pattern", [False, True])
def test_export_empty_patterns_and_independent_storage(static_pattern):
    operator = from_scipy_sparse(
        sp.coo_array((2, 3), dtype=np.float32), static_pattern=static_pattern
    )
    assert to_scipy_sparse(operator).nnz == 0
    values = np.array([1.0, 2.0], dtype=np.float32)
    operator = from_scipy_sparse(
        sp.diags_array(values), backend="numpy", static_pattern=static_pattern
    )
    exported = to_scipy_sparse(operator)
    exported.data[:] = 7
    np.testing.assert_array_equal(operator.values, values)


def test_export_rejects_nonsparse_and_unknown_format():
    with pytest.raises(TypeError, match="use stx.to_dense"):
        to_scipy_sparse(stx.dense(jnp.eye(2)))
    operator = from_scipy_sparse(sp.eye(2, dtype=np.float32))
    with pytest.raises(ValueError, match="format"):
        to_scipy_sparse(operator, format="lil")


@pytest.mark.torch
def test_export_torch_values_with_gradients_and_conjugation():
    torch = pytest.importorskip("torch")
    values = torch.tensor([2 + 1j, 3 - 2j], dtype=torch.complex128, requires_grad=True)
    operator = stx.sparsity.static_sparse(values.conj(), (0, 1), (1, 0), (2, 2)).H
    expected = np.array([[0, 3 - 2j], [2 + 1j, 0]])
    np.testing.assert_array_equal(to_scipy_sparse(operator).toarray(), expected)


@pytest.fixture(autouse=False)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


@pytest.mark.usefixtures("numpy_backend")
def test_numpy_import_and_actions_without_jax():
    # Package initialization eagerly registers JAX if installed. Simulate the
    # supported JAX-less environment rather than hiding an already imported module.
    script = textwrap.dedent("""
        import importlib.abc
        import sys
        class NoJax(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"jax", "jaxlib"}:
                    raise ModuleNotFoundError("JAX is unavailable", name=fullname)
        sys.meta_path.insert(0, NoJax())
        import numpy as np
        from scipy import sparse
        from scipy.sparse.linalg import aslinearoperator
        import structax as stx
        from structax.interop.scipy import (
            from_scipy_sparse, from_scipy_linear_operator, to_scipy_linear_operator,
        )
        for static in (False, True):
            a = from_scipy_sparse(sparse.eye_array(3), backend="numpy", static_pattern=static)
            result = stx.results(a @ np.ones(3))
            np.testing.assert_equal(result.unwrap(), np.ones(3))
        a = from_scipy_linear_operator(aslinearoperator(np.eye(3)))
        result = stx.results(a @ np.ones((3, 2)), limits=stx.Limits(max_dense_entries=0))
        np.testing.assert_equal(result.unwrap(), np.ones((3, 2)))
        np.testing.assert_equal(to_scipy_linear_operator(a) @ np.ones(3), np.ones(3))
        assert not any(n.split(".")[0] in {"jax", "jaxlib"} for n in sys.modules)
    """)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.usefixtures("numpy_backend")
def test_no_top_level_jax_imports():
    tree = ast.parse(Path(interop.__file__).read_text())

    def imports(nodes):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, ast.Import):
                yield from (alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                yield node.module or ""
            else:
                yield from imports(ast.iter_child_nodes(node))

    assert not any(name.split(".")[0] in {"jax", "jaxlib"} for name in imports(tree.body))


ORIENTATIONS = ("plain", "transpose", "adjoint", "conjugate")


def orient(a, reference, orientation):
    if orientation == "transpose":
        return a.T, reference.T
    if orientation == "adjoint":
        return a.H, reference.conj().T
    if orientation == "conjugate":
        return a.conj(), reference.conj()
    return a, reference


@pytest.mark.usefixtures("numpy_backend")
@pytest.mark.parametrize("complex_entries", [False, True])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_import_native_actions_and_roundtrip(complex_entries, orientation):
    reference = np.arange(12.0).reshape(3, 4) + 1
    if complex_entries:
        reference = reference + 1j * reference[::-1]
    calls = Counter()

    def action(name, matrix):
        def run(x):
            assert isinstance(x, np.ndarray)
            calls[name] += 1
            return matrix @ x

        return run

    op = spla.LinearOperator(
        reference.shape,
        dtype=reference.dtype,
        matvec=action("matvec", reference),
        matmat=action("matmat", reference),
        rmatvec=action("rmatvec", reference.conj().T),
        rmatmat=action("rmatmat", reference.conj().T),
    )
    wrapped = interop.from_scipy_linear_operator(op)
    assert isinstance(wrapped, Linear)
    assert wrapped.shape == reference.shape and wrapped.dtype == reference.dtype
    wrapped, reference = orient(wrapped, reference, orientation)
    for adjoint in (False, True):
        a, expected = (wrapped.H, reference.conj().T) if adjoint else (wrapped, reference)
        for columns in (None, 2):
            shape = (a.shape[1],) if columns is None else (a.shape[1], columns)
            x = np.arange(np.prod(shape), dtype=float).reshape(shape)
            np.testing.assert_allclose(
                stx.compute(a @ x, limits=stx.Limits(max_dense_entries=0), errors="raise"),
                expected @ x,
            )
    assert calls == Counter(matvec=1, matmat=1, rmatvec=1, rmatmat=1)
    exported = interop.to_scipy_linear_operator(wrapped, limits=stx.Limits(max_dense_entries=0))
    for a, expected in ((exported, reference), (exported.H, reference.conj().T)):
        for k in (None, 1, 3):
            x = np.ones((a.shape[1],) if k is None else (a.shape[1], k))
            np.testing.assert_allclose(a @ x, expected @ x)


@pytest.mark.usefixtures("numpy_backend")
def test_import_properties_conversion_and_scipy_fallbacks(monkeypatch):
    matrix = np.diag([2.0, 3.0])
    op = spla.LinearOperator(
        matrix.shape, matvec=lambda x: matrix @ x, rmatvec=lambda x: matrix @ x
    )
    conversions = []

    def convert(x):
        conversions.append(x.shape)
        return np.asarray(x)

    from types import SimpleNamespace

    monkeypatch.setattr(interop, "by_name", lambda name: SimpleNamespace(asarray=convert))
    a = interop.from_scipy_linear_operator(
        op, stx.hermitian, stx.positive_definite, backend="numpy"
    )
    assert a.properties == {stx.hermitian, stx.positive_definite}
    x = np.ones((2, 3))
    np.testing.assert_equal(stx.compute(a @ x, errors="raise"), matrix @ x)
    np.testing.assert_equal(stx.compute(a.H @ x, errors="raise"), matrix @ x)
    assert conversions == [(2, 3), (2, 3)]
    no_adjoint = interop.from_scipy_linear_operator(spla.LinearOperator((2, 2), matvec=lambda x: x))
    with pytest.raises(NotImplementedError):
        stx.compute(no_adjoint.H @ np.ones(2))


def sparse_cases():
    diagonal = np.array([2 + 1j, 3 - 2j, -1j])
    d = stx.diag(diagonal)
    sparse = sp.coo_array((np.array([1j, 2, 3 - 1j]), ([0, 0, 1], [2, 2, 0])), shape=(2, 3))
    bands = (np.array([1j, 2]), diagonal, np.array([3, -2j]))
    banded = np.diag(bands[0], -1) + np.diag(diagonal) + np.diag(bands[2], 1)
    blocks = (np.arange(12).reshape(2, 2, 3) + 1j, np.arange(6).reshape(1, 2, 3) - 2j)
    block_banded = np.zeros((4, 9), complex)
    block_banded[:2, :3], block_banded[2:4, 3:6] = blocks[0]
    block_banded[:2, 6:9] = blocks[1][0]
    return {
        "diagonal": (d, np.diag(diagonal)),
        "identity": (stx.identity(3, dtype=np.complex128), np.eye(3, dtype=complex)),
        "zero": (Zero((2, 3), np.dtype(complex)), np.zeros((2, 3), complex)),
        "banded": (stx.banded(bands, (-1, 0, 1)), banded),
        "permutation": (stx.permutation(np.array([2, 0, 1])), np.eye(3)[[2, 0, 1]]),
        "selection": (stx.selection(np.array([2, 0, 2, 1]), 3), np.eye(3)[[2, 0, 2, 1]]),
        "block_diagonal": (stx.block_diag(d, d), np.kron(np.eye(2), np.diag(diagonal))),
        "block_banded": (
            stx.structures.block_banded(blocks, (0, 2), block_shape=(2, 3)),
            block_banded,
        ),
        "kronecker": (stx.kron(d, d), np.kron(np.diag(diagonal), np.diag(diagonal))),
        "sum": (2j * d + stx.identity(3), 2j * np.diag(diagonal) + np.eye(3)),
        "sparse": (interop.from_scipy_sparse(sparse, backend="numpy"), sparse.toarray()),
        "static_sparse": (
            interop.from_scipy_sparse(sparse, backend="numpy", static_pattern=True),
            sparse.toarray(),
        ),
    }


@pytest.mark.usefixtures("numpy_backend")
@pytest.mark.parametrize(
    "kind",
    [
        "diagonal",
        "identity",
        "zero",
        "banded",
        "permutation",
        "selection",
        "block_diagonal",
        "block_banded",
        "kronecker",
        "sum",
        "sparse",
        "static_sparse",
    ],
)
@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("format", ["coo", "csr", "csc"])
def test_sparse_structure_export(monkeypatch, kind, orientation, format):
    a, reference = sparse_cases()[kind]
    a, reference = orient(a, reference, orientation)

    def denied(*args, **kwargs):
        pytest.fail("Sparse conversion must not form a dense matrix or run a plan")

    monkeypatch.setattr(type(a), "matvec", denied)
    monkeypatch.setattr(interop, "plan", denied)
    monkeypatch.setattr(sp.coo_array, "toarray", denied)
    result = interop.to_scipy_sparse(a, format=format)
    assert isinstance(result, getattr(sp, f"{format}_array"))
    np.testing.assert_array_equal(result.tocsr().toarray(), reference)


@pytest.mark.usefixtures("numpy_backend")
@pytest.mark.parametrize(
    "kind", ["inverse", "kronecker", "low_rank", "product", "block", "factored"]
)
@pytest.mark.parametrize("complex_entries", [False, True])
def test_composites(kind, complex_entries):
    matrix = np.array([[4.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]])
    if complex_entries:
        matrix = matrix + 1j * np.eye(3)
    dense = stx.dense(matrix)
    u, v = matrix[:, :2], matrix[:, 1:]
    cases = {
        "inverse": (stx.inv(dense), np.linalg.inv(matrix)),
        "kronecker": (
            stx.kron(dense, stx.diag(np.array([2.0, 3.0]))),
            np.kron(matrix, np.diag([2.0, 3.0])),
        ),
        "low_rank": (stx.low_rank(u, v), u @ v.conj().T),
        "product": (dense @ dense.H + stx.identity(3), matrix @ matrix.conj().T + np.eye(3)),
        "block": (
            stx.block([[dense, dense.H], [dense.H, dense]]),
            np.block([[matrix, matrix.conj().T], [matrix.conj().T, matrix]]),
        ),
        "factored": (stx.inv(stx.factor(dense)), np.linalg.inv(matrix)),
    }
    a, expected = cases[kind]
    exported = interop.to_scipy_linear_operator(a, limits=stx.Limits(max_dense_entries=0))
    for a, reference in ((exported, expected), (exported.H, expected.conj().T)):
        for k in (None, 1, 3):
            shape = (a.shape[1],) if k is None else (a.shape[1], k)
            x = np.arange(np.prod(shape)).reshape(shape) + 1j
            np.testing.assert_allclose(a @ x, reference @ x, rtol=1e-12, atol=1e-12)


@pytest.mark.usefixtures("numpy_backend")
@pytest.mark.parametrize("kind", ["hodlr", "hss", "semiseparable"])
def test_recursive_structures(kind):
    diagonal = np.diag([4.0, 5.0])
    u, v = np.array([[1j], [2.0]]), np.array([[2.0], [1j]])
    off = u @ v.conj().T
    expected = np.block([[diagonal, off], [off.conj().T, diagonal]])
    if kind == "hodlr":
        a = stx.structures.hodlr((diagonal, diagonal), (((u, v),),))
    elif kind == "hss":
        a = stx.structures.hss((diagonal, diagonal), (u, v), b_generators=((np.ones((1, 1)),),))
    else:
        u = np.array([[1j], [2.0], [3.0], [1j]])
        v = np.ones_like(u)
        a = stx.structures.semiseparable(np.arange(4.0) + 5, u, v)
        lower = np.tril(u @ v.T, -1)
        expected = np.diag(np.arange(4.0) + 5) + lower + lower.conj().T
    exported = interop.to_scipy_linear_operator(a, limits=stx.Limits(max_dense_entries=0))
    np.testing.assert_allclose(exported @ np.eye(4), expected)
    np.testing.assert_allclose(exported.H @ np.eye(4), expected.conj().T)


@pytest.mark.usefixtures("numpy_backend")
def test_scipy_iterative_algorithms():
    reference = np.diag(np.arange(1.0, 7.0)) + 0.1 * np.ones((6, 6))
    a = stx.diag(np.arange(1.0, 7.0)) + stx.low_rank(np.ones((6, 1)) / np.sqrt(10))
    op = interop.to_scipy_linear_operator(a, limits=stx.Limits(max_dense_entries=0))
    rhs = np.arange(6.0) + 1
    for solver in (spla.cg, spla.gmres):
        x, info = solver(op, rhs, rtol=1e-12)
        assert info == 0
        np.testing.assert_allclose(reference @ x, rhs, atol=1e-10)
    np.testing.assert_allclose(
        spla.eigsh(op, k=2, return_eigenvectors=False), np.linalg.eigvalsh(reference)[-2:]
    )
    rectangular = np.vstack((reference, np.ones((1, 6))))
    op = interop.to_scipy_linear_operator(stx.dense(rectangular))
    singular = spla.svds(op, k=2, return_singular_vectors=False, random_state=0)
    np.testing.assert_allclose(singular, np.linalg.svd(rectangular, compute_uv=False)[:2][::-1])
    rhs = rectangular @ np.arange(6.0)
    np.testing.assert_allclose(
        spla.lsqr(op, rhs, atol=1e-12, btol=1e-12)[0], np.arange(6.0), atol=1e-9
    )


@pytest.mark.usefixtures("numpy_backend")
def test_inverse_reuses_factors_and_snapshot(monkeypatch):
    from structax.backends import by_name

    backend = by_name("numpy")
    calls = Counter()
    for name in ("lu", "cholesky"):
        original = backend.kernels[name]

        def counted(*args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(backend, "kernels", {**backend.kernels, name: counted})
    matrix = np.array([[4.0, 1.0], [2.0, 3.0]])
    expected = np.linalg.inv(matrix)
    op = interop.to_scipy_linear_operator(
        stx.inv(stx.dense(matrix)), limits=stx.Limits(max_dense_entries=0)
    )
    prepared = calls.copy()
    assert sum(prepared.values()) > 0
    matrix[:] = 0
    for _ in range(2):
        np.testing.assert_allclose(op @ np.eye(2), expected)
        np.testing.assert_allclose(op.H @ np.eye(2), expected.T)
    assert calls == prepared


@pytest.mark.usefixtures("numpy_backend")
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_status_errors_and_planning_limits():
    op = interop.to_scipy_linear_operator(stx.inv(stx.diag(np.array([0.0, 1.0]))))
    with pytest.raises(RuntimeError):
        op @ np.ones(2)
    with pytest.raises(stx.PlanningError):
        interop.to_scipy_linear_operator(stx.dense(np.eye(3)), limits=stx.Limits(max_flops=0))
    with pytest.raises(TypeError, match="SciPy LinearOperator"):
        interop.from_scipy_linear_operator(np.eye(2))
    with pytest.raises(TypeError, match="Structax Operator"):
        interop.to_scipy_linear_operator(np.eye(2))
    with pytest.raises(TypeError, match="to_scipy_linear_operator"):
        interop.to_scipy_sparse(stx.dense(np.eye(2)))
    with pytest.raises(ValueError, match="format"):
        interop.to_scipy_sparse(stx.identity(3), format="lil")


@pytest.mark.usefixtures("numpy_backend")
def test_empty_sparse_structures():
    for a in (
        stx.diag(np.empty(0)),
        stx.identity(0),
        Zero((0, 3)),
        stx.selection(np.empty(0, int), 3),
    ):
        result = interop.to_scipy_sparse(a)
        assert result.shape == a.shape and result.nnz == 0


@pytest.mark.usefixtures("numpy_backend")
@pytest.mark.parametrize("dtype", ["real", "complex", np.float32, np.complex64])
def test_identity_scalar_types(dtype):
    expected = {"real": np.float64, "complex": np.complex128}.get(dtype, dtype)
    result = interop.to_scipy_sparse(stx.identity(2, dtype=dtype))
    assert result.dtype == np.dtype(expected)
    np.testing.assert_array_equal(result.toarray(), np.eye(2, dtype=expected))


@pytest.mark.usefixtures("numpy_backend")
def test_plan_options_and_reuse(monkeypatch):
    original = interop.plan
    calls = []
    limits = stx.Limits(max_dense_entries=0)
    rules = stx.api.default_rules

    def recorded(query, **kwargs):
        calls.append((query.vector.shape, kwargs))
        return original(query, **kwargs)

    monkeypatch.setattr(interop, "plan", recorded)
    op = interop.to_scipy_linear_operator(
        stx.diag(np.arange(3.0) + 1), limits=limits, verify_residuals=False, rules=rules
    )
    assert len(calls) == 4
    assert all(
        options == dict(limits=limits, verify_residuals=False, rules=rules) for _, options in calls
    )
    for _ in range(2):
        op @ np.ones(3)
        op.H @ np.ones(3)
        op @ np.ones((3, 2))
        op.H @ np.ones((3, 2))
    assert len(calls) == 6


@pytest.mark.usefixtures("numpy_backend")
def test_jax_host_export_and_explicit_precision_check():
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        matrix = jnp.array([[2 + 1j, 3], [-1j, 4]])
        a = stx.dense(matrix)
        op = interop.to_scipy_linear_operator(a)
        np.testing.assert_allclose(op @ np.ones(2), np.asarray(matrix) @ np.ones(2))
    with jax.enable_x64(False):
        with pytest.raises(ValueError, match="Enable JAX x64"):
            interop.from_scipy_sparse(sp.eye_array(2), backend="jax")


@pytest.mark.torch
@pytest.mark.usefixtures("numpy_backend")
def test_torch_host_export_and_converter():
    torch = pytest.importorskip("torch")
    matrix = torch.tensor([[2 + 1j, 3], [-1j, 4]], dtype=torch.complex128, requires_grad=True)
    a = stx.dense(matrix)
    op = interop.to_scipy_linear_operator(a)
    np.testing.assert_allclose(op @ np.ones(2), matrix.detach().numpy() @ np.ones(2))
    source = sp.eye_array(2, dtype=np.float64)
    a = interop.from_scipy_sparse(source, backend="torch")
    assert isinstance(a.values, torch.Tensor) and a.values.dtype == torch.float64
    imported = interop.from_scipy_linear_operator(spla.aslinearoperator(source), backend="torch")
    assert isinstance(imported.function(np.ones(2)), torch.Tensor)


def test_imported_linear_operator_binds_the_output_backend_at_wrap_time():
    op = spla.aslinearoperator(np.eye(2))
    with stx.use_backend("jax"):
        ambient = interop.from_scipy_linear_operator(op)
        explicit = interop.from_scipy_linear_operator(op, backend="numpy")
    with stx.use_backend("numpy"):
        x = np.ones(2)
        with pytest.raises(ValueError, match='backend="numpy"'):
            stx.compute(ambient @ x)
        np.testing.assert_array_equal(stx.compute(explicit @ x), x)
