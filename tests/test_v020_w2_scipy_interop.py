"""Host SciPy bridges preserve sparse structure, actions, and saved factors."""

import ast
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse as sp
from scipy.sparse import linalg as spla

import structax as sx
from structax.interop import scipy as interop
from structax.operators import Linear, Zero


@pytest.fixture(autouse=True)
def numpy_backend():
    with sx.use_backend("numpy"):
        yield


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
        import structax as sx
        from structax.interop.scipy import (
            from_scipy, from_scipy_linear_operator, to_scipy_linear_operator,
        )
        for static in (False, True):
            a = from_scipy(sparse.eye_array(3), asarray=np.asarray, static_pattern=static)
            np.testing.assert_equal(sx.compute(a @ np.ones(3)).unwrap(), np.ones(3))
        a = from_scipy_linear_operator(aslinearoperator(np.eye(3)))
        np.testing.assert_equal(
            sx.compute(a @ np.ones((3, 2)), limits=sx.Limits(form=0)).unwrap(),
            np.ones((3, 2)),
        )
        np.testing.assert_equal(to_scipy_linear_operator(a) @ np.ones(3), np.ones(3))
        assert not any(n.split(".")[0] in {"jax", "jaxlib"} for n in sys.modules)
    """)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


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
                sx.compute(a @ x, limits=sx.Limits(form=0)).unwrap(), expected @ x
            )
    assert calls == Counter(matvec=1, matmat=1, rmatvec=1, rmatmat=1)
    exported = interop.to_scipy_linear_operator(wrapped, plan_limits=sx.Limits(form=0))
    for a, expected in ((exported, reference), (exported.H, reference.conj().T)):
        for k in (None, 1, 3):
            x = np.ones((a.shape[1],) if k is None else (a.shape[1], k))
            np.testing.assert_allclose(a @ x, expected @ x)


def test_import_properties_conversion_and_scipy_fallbacks():
    matrix = np.diag([2.0, 3.0])
    op = spla.LinearOperator(
        matrix.shape, matvec=lambda x: matrix @ x, rmatvec=lambda x: matrix @ x
    )
    conversions = []

    def convert(x):
        conversions.append(x.shape)
        return np.asarray(x)

    a = interop.from_scipy_linear_operator(op, sx.hermitian, sx.positive_definite, asarray=convert)
    assert a.properties == {sx.hermitian, sx.positive_definite}
    x = np.ones((2, 3))
    np.testing.assert_equal(sx.compute(a @ x).unwrap(), matrix @ x)
    np.testing.assert_equal(sx.compute(a.H @ x).unwrap(), matrix @ x)
    assert conversions == [(2, 3), (2, 3)]
    no_adjoint = interop.from_scipy_linear_operator(spla.LinearOperator((2, 2), matvec=lambda x: x))
    with pytest.raises(NotImplementedError):
        sx.compute(no_adjoint.H @ np.ones(2))


def sparse_cases():
    diagonal = np.array([2 + 1j, 3 - 2j, -1j])
    d = sx.diag(diagonal)
    sparse = sp.coo_array((np.array([1j, 2, 3 - 1j]), ([0, 0, 1], [2, 2, 0])), shape=(2, 3))
    bands = (np.array([1j, 2]), diagonal, np.array([3, -2j]))
    banded = np.diag(bands[0], -1) + np.diag(diagonal) + np.diag(bands[2], 1)
    blocks = (np.arange(12).reshape(2, 2, 3) + 1j, np.arange(6).reshape(1, 2, 3) - 2j)
    block_banded = np.zeros((4, 9), complex)
    block_banded[:2, :3], block_banded[2:4, 3:6] = blocks[0]
    block_banded[:2, 6:9] = blocks[1][0]
    return {
        "diagonal": (d, np.diag(diagonal)),
        "identity": (sx.identity(3, np.complex128), np.eye(3, dtype=complex)),
        "zero": (Zero((2, 3), np.dtype(complex)), np.zeros((2, 3), complex)),
        "banded": (sx.banded(bands, (-1, 0, 1)), banded),
        "permutation": (sx.permutation(np.array([2, 0, 1])), np.eye(3)[[2, 0, 1]]),
        "selection": (sx.select(np.array([2, 0, 2, 1]), 3), np.eye(3)[[2, 0, 2, 1]]),
        "block_diagonal": (sx.block_diag(d, d), np.kron(np.eye(2), np.diag(diagonal))),
        "block_banded": (sx.block_banded(blocks, (0, 2), block_shape=(2, 3)), block_banded),
        "kronecker": (sx.kron(d, d), np.kron(np.diag(diagonal), np.diag(diagonal))),
        "sum": (2j * d + sx.identity(3), 2j * np.diag(diagonal) + np.eye(3)),
        "sparse": (interop.from_scipy(sparse, asarray=np.asarray), sparse.toarray()),
        "static_sparse": (
            interop.from_scipy(sparse, asarray=np.asarray, static_pattern=True),
            sparse.toarray(),
        ),
    }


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

    monkeypatch.setattr(sx, "to_dense", denied)
    monkeypatch.setattr(sx, "compute", denied)
    monkeypatch.setattr(interop, "plan", denied)
    monkeypatch.setattr(sp.coo_array, "toarray", denied)
    result = interop.to_scipy(a, format=format)
    assert isinstance(result, getattr(sp, f"{format}_array"))
    np.testing.assert_array_equal(result.tocsr().toarray(), reference)


@pytest.mark.parametrize(
    "kind", ["inverse", "kronecker", "low_rank", "product", "block", "factored"]
)
@pytest.mark.parametrize("complex_entries", [False, True])
def test_composites(kind, complex_entries):
    matrix = np.array([[4.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]])
    if complex_entries:
        matrix = matrix + 1j * np.eye(3)
    dense = sx.dense(matrix)
    u, v = matrix[:, :2], matrix[:, 1:]
    cases = {
        "inverse": (sx.inv(dense), np.linalg.inv(matrix)),
        "kronecker": (
            sx.kron(dense, sx.diag(np.array([2.0, 3.0]))),
            np.kron(matrix, np.diag([2.0, 3.0])),
        ),
        "low_rank": (sx.low_rank(u, v), u @ v.conj().T),
        "product": (dense @ dense.H + sx.identity(3), matrix @ matrix.conj().T + np.eye(3)),
        "block": (
            sx.block([[dense, dense.H], [dense.H, dense]]),
            np.block([[matrix, matrix.conj().T], [matrix.conj().T, matrix]]),
        ),
        "factored": (sx.inv(sx.factor(dense)), np.linalg.inv(matrix)),
    }
    a, expected = cases[kind]
    exported = interop.to_scipy_linear_operator(a, plan_limits=sx.Limits(form=0))
    for a, reference in ((exported, expected), (exported.H, expected.conj().T)):
        for k in (None, 1, 3):
            shape = (a.shape[1],) if k is None else (a.shape[1], k)
            x = np.arange(np.prod(shape)).reshape(shape) + 1j
            np.testing.assert_allclose(a @ x, reference @ x, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", ["hodlr", "hss", "semiseparable"])
def test_recursive_structures(kind):
    diagonal = np.diag([4.0, 5.0])
    u, v = np.array([[1j], [2.0]]), np.array([[2.0], [1j]])
    off = u @ v.conj().T
    expected = np.block([[diagonal, off], [off.conj().T, diagonal]])
    if kind == "hodlr":
        a = sx.hodlr((diagonal, diagonal), (((u, v),),))
    elif kind == "hss":
        a = sx.hss((diagonal, diagonal), (u, v), b_generators=((np.ones((1, 1)),),))
    else:
        u = np.array([[1j], [2.0], [3.0], [1j]])
        v = np.ones_like(u)
        a = sx.semiseparable(np.arange(4.0) + 5, u, v)
        lower = np.tril(u @ v.T, -1)
        expected = np.diag(np.arange(4.0) + 5) + lower + lower.conj().T
    exported = interop.to_scipy_linear_operator(a, plan_limits=sx.Limits(form=0))
    np.testing.assert_allclose(exported @ np.eye(4), expected)
    np.testing.assert_allclose(exported.H @ np.eye(4), expected.conj().T)


def test_scipy_iterative_algorithms():
    reference = np.diag(np.arange(1.0, 7.0)) + 0.1 * np.ones((6, 6))
    a = sx.diag(np.arange(1.0, 7.0)) + sx.low_rank(np.ones((6, 1)) / np.sqrt(10))
    op = interop.to_scipy_linear_operator(a, plan_limits=sx.Limits(form=0))
    rhs = np.arange(6.0) + 1
    for solver in (spla.cg, spla.gmres):
        x, info = solver(op, rhs, rtol=1e-12)
        assert info == 0
        np.testing.assert_allclose(reference @ x, rhs, atol=1e-10)
    np.testing.assert_allclose(
        spla.eigsh(op, k=2, return_eigenvectors=False), np.linalg.eigvalsh(reference)[-2:]
    )
    rectangular = np.vstack((reference, np.ones((1, 6))))
    op = interop.to_scipy_linear_operator(sx.dense(rectangular))
    singular = spla.svds(op, k=2, return_singular_vectors=False, random_state=0)
    np.testing.assert_allclose(singular, np.linalg.svd(rectangular, compute_uv=False)[:2][::-1])
    rhs = rectangular @ np.arange(6.0)
    np.testing.assert_allclose(
        spla.lsqr(op, rhs, atol=1e-12, btol=1e-12)[0], np.arange(6.0), atol=1e-9
    )


def test_inverse_reuses_factors_and_snapshot(monkeypatch):
    from structax.backends import by_name

    backend = by_name("numpy")
    calls = Counter()
    for name in ("lu", "cholesky"):
        original = backend.kernels[name]

        def counted(*args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setitem(backend.kernels, name, counted)
    matrix = np.array([[4.0, 1.0], [2.0, 3.0]])
    expected = np.linalg.inv(matrix)
    op = interop.to_scipy_linear_operator(sx.inv(sx.dense(matrix)), plan_limits=sx.Limits(form=0))
    prepared = calls.copy()
    assert sum(prepared.values()) > 0
    matrix[:] = 0
    for _ in range(2):
        np.testing.assert_allclose(op @ np.eye(2), expected)
        np.testing.assert_allclose(op.H @ np.eye(2), expected.T)
    assert calls == prepared


def test_status_errors_and_planning_limits():
    op = interop.to_scipy_linear_operator(sx.inv(sx.diag(np.array([0.0, 1.0]))))
    with pytest.raises(RuntimeError):
        op @ np.ones(2)
    with pytest.raises(sx.PlanningError):
        interop.to_scipy_linear_operator(sx.dense(np.eye(3)), plan_limits=sx.Limits(flops=0))
    with pytest.raises(TypeError, match="SciPy LinearOperator"):
        interop.from_scipy_linear_operator(np.eye(2))
    with pytest.raises(TypeError, match="Structax Operator"):
        interop.to_scipy_linear_operator(np.eye(2))
    with pytest.raises(TypeError, match="to_scipy_linear_operator"):
        interop.to_scipy(sx.dense(np.eye(2)))
    with pytest.raises(ValueError, match="format"):
        interop.to_scipy(sx.identity(3), format="lil")


def test_empty_sparse_structures():
    for a in (sx.diag(np.empty(0)), sx.identity(0), Zero((0, 3)), sx.select(np.empty(0, int), 3)):
        result = interop.to_scipy(a)
        assert result.shape == a.shape and result.nnz == 0


@pytest.mark.parametrize("dtype", ["real", "complex", np.float32, np.complex64])
def test_identity_scalar_types(dtype):
    expected = {"real": np.float64, "complex": np.complex128}.get(dtype, dtype)
    result = interop.to_scipy(sx.identity(2, dtype))
    assert result.dtype == np.dtype(expected)
    np.testing.assert_array_equal(result.toarray(), np.eye(2, dtype=expected))


def test_plan_options_and_reuse(monkeypatch):
    original = interop.plan
    calls = []
    limits = sx.Limits(form=0)
    rules = sx.rules.default_rules

    def recorded(query, **kwargs):
        calls.append((query.vector.shape, kwargs))
        return original(query, **kwargs)

    monkeypatch.setattr(interop, "plan", recorded)
    op = interop.to_scipy_linear_operator(
        sx.diag(np.arange(3.0) + 1), plan_limits=limits, check=False, rules=rules
    )
    assert len(calls) == 4
    assert all(options == dict(limits=limits, check=False, rules=rules) for _, options in calls)
    for _ in range(2):
        op @ np.ones(3)
        op.H @ np.ones(3)
        op @ np.ones((3, 2))
        op.H @ np.ones((3, 2))
    assert len(calls) == 6


def test_jax_host_export_and_explicit_precision_check():
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        matrix = jnp.array([[2 + 1j, 3], [-1j, 4]])
        a = sx.dense(matrix)
        op = interop.to_scipy_linear_operator(a)
        np.testing.assert_allclose(op @ np.ones(2), np.asarray(matrix) @ np.ones(2))
    with jax.enable_x64(False):
        with pytest.raises(ValueError, match="Enable JAX x64"):
            interop.from_scipy(sp.eye_array(2), asarray=jnp.asarray)


def test_torch_host_export_and_converter():
    torch = pytest.importorskip("torch")
    matrix = torch.tensor([[2 + 1j, 3], [-1j, 4]], dtype=torch.complex128, requires_grad=True)
    a = sx.dense(matrix)
    op = interop.to_scipy_linear_operator(a)
    np.testing.assert_allclose(op @ np.ones(2), matrix.detach().numpy() @ np.ones(2))
    source = sp.eye_array(2, dtype=np.float64)
    a = interop.from_scipy(source, asarray=torch.as_tensor)
    assert isinstance(a.values, torch.Tensor) and a.values.dtype == torch.float64
    imported = interop.from_scipy_linear_operator(
        spla.aslinearoperator(source), asarray=torch.as_tensor
    )
    assert isinstance(imported.function(np.ones(2)), torch.Tensor)
