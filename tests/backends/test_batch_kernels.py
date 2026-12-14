"""NumPy batch dispatch preserves core broadcasting and scalar dtype conventions."""

import numpy as np
import pytest

from structax.backends import by_name


@pytest.mark.parametrize(
    "left,right",
    (
        ((3,), (3,)),
        ((3,), (2, 3, 4)),
        ((2, 4, 3), (3,)),
        ((2, 4, 3), (3, 4)),
        ((4, 3), (2, 3, 4)),
    ),
)
def test_numpy_core_broadcasting(left, right):
    backend = by_name("numpy")
    a = np.arange(2 * np.prod(left), dtype=np.float32).reshape(2, *left) / 8
    b = np.arange(2 * np.prod(right), dtype=np.int64).reshape(2, *right)
    result = backend.batch_kernel("matmul", (a, b), (left, right), {}, 2)
    reference = np.stack([backend.kernels["matmul"](x, y) for x, y in zip(a, b, strict=True)])
    np.testing.assert_allclose(result, reference)
    assert result.dtype == reference.dtype


def test_numpy_outer_flattens_core():
    backend = by_name("numpy")
    a, b = np.ones((2, 3, 4)), np.arange(4.0).reshape(2, 2)
    result = backend.batch_kernel("outer", (a, b), ((3, 4), (2,)), {}, 2)
    reference = np.stack([np.outer(x, y) for x, y in zip(a, b, strict=True)])
    np.testing.assert_allclose(result, reference)


def test_numpy_integer_bands():
    backend = by_name("numpy")
    bands = np.array([[[4, 4, 4], [1, 1, 0]], [[5, 5, 5], [2, 2, 0]]], dtype=np.int32)
    result = backend.batch_kernel("banded_cholesky", (bands,), ((2, 3),), {"width": 1}, 2)
    reference = np.stack([backend.kernels["banded_cholesky"](a, width=1) for a in bands])
    np.testing.assert_allclose(result, reference)
    assert result.dtype == reference.dtype


@pytest.mark.parametrize("leading", ((), (2, 3)))
@pytest.mark.parametrize("n,width", ((0, 0), (1, 3), (5, 0), (5, 1), (5, 2), (5, 6)))
@pytest.mark.parametrize("dtype", (np.float32, np.complex128))
def test_numpy_band_recurrences_against_dense(leading, n, width, dtype):
    """One core handles scalar/batch storage, padding, orientations and empty RHSs."""
    table = by_name("numpy").kernels
    rng = np.random.default_rng(904)
    lower = np.zeros((*leading, n, n), dtype=dtype)
    bands = np.full((*leading, width + 1, n), np.nan, dtype=dtype)
    for offset in range(min(width + 1, n)):
        indices = np.arange(n - offset)
        values = rng.normal(size=(*leading, n - offset)) / 10
        if dtype == np.complex128:
            values = values + 1j * rng.normal(size=values.shape) / 10
        if offset == 0:
            values = np.abs(values) + 2
        lower[..., indices + offset, indices] = values
    matrix = lower @ lower.swapaxes(-1, -2).conj()
    diagonal = np.arange(n)
    matrix[..., diagonal, diagonal] = matrix[..., diagonal, diagonal].real
    for offset in range(min(width + 1, n)):
        indices = np.arange(n - offset)
        bands[..., offset, : n - offset] = matrix[..., indices + offset, indices]
    factor = table["banded_cholesky"](bands, width=width)
    for offset in range(width + 1):
        indices = np.arange(max(n - offset, 0))
        np.testing.assert_allclose(
            factor[..., offset, : len(indices)],
            lower[..., indices + offset, indices],
            rtol=2e-6,
            atol=2e-7,
        )
    inverse_diagonal = table["banded_inverse_diagonal"](factor, width=width)
    np.testing.assert_allclose(
        inverse_diagonal,
        np.linalg.inv(matrix).diagonal(axis1=-2, axis2=-1).real,
        rtol=2e-6,
        atol=2e-7,
    )
    for columns in (None, 0, 2):
        rhs = rng.normal(size=(*leading, n, *((columns,) if columns is not None else ())))
        rhs = rhs.astype(dtype)
        for orientation in ("plain", "conjugate", "transpose", "adjoint"):
            op = lower.conj() if orientation in ("conjugate", "adjoint") else lower
            if orientation in ("transpose", "adjoint"):
                op = op.swapaxes(-1, -2)
            result = table["banded_substitution"](factor, rhs, width=width, orientation=orientation)
            expected = np.linalg.solve(op, rhs[..., None] if columns is None else rhs)
            if columns is None:
                expected = expected[..., 0]
            np.testing.assert_allclose(result, expected, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("backend", ("numpy", "torch"))
def test_empty_mapped_program_uses_result_types(backend, monkeypatch):
    if backend == "torch":
        torch = pytest.importorskip("torch")

        def unexpected(*args, **kwargs):
            raise AssertionError("an empty mapped program must not invoke vmap")

        monkeypatch.setattr(torch.func, "vmap", unexpected)
    from structax import kernels, use_backend
    from structax.ir import Builder, Value, run
    from structax.ir.runtime import run_batch

    with use_backend(backend):
        x = Value((0, 3), np.dtype("float64"))
        with Builder((x,)) as builder:
            program = builder.finish(kernels.map(lambda row: row * 2, x, count=0))
        array = np.empty((0, 3)) if backend == "numpy" else torch.empty((0, 3), dtype=torch.float64)
        (answer,) = run(program, (array,), by_name(backend))
        assert answer.value.shape == (0, 3)
        assert int(answer.status) == 0
        if backend == "numpy":
            (answer,) = run_batch(program, (np.empty((2, 0, 3)),), by_name(backend), count=2)
            assert answer.value.shape == (2, 0, 3)
            np.testing.assert_array_equal(answer.status, [0, 0])


@pytest.mark.torch
def test_torch_native_map_keeps_real_errors_visible():
    torch = pytest.importorskip("torch")
    from structax import use_backend

    def broken(x):
        raise RuntimeError("deliberate numerical failure")

    with use_backend("torch"), pytest.raises(RuntimeError, match="deliberate numerical failure"):
        by_name("torch").kernels["map"](broken, torch.ones((2, 3)), count=2)
