"""Compare the PD shortcut to the floating-point boundary in 5691098a."""

import jax
import numpy as np
import pytest
from array_api_compat import array_namespace
from scipy import linalg
from support.arrays import to_host_array

from structax import Status
from structax._domain import adjoint, default_rtol, entry_scale, eye_like, pd_status


def spectral(matrix, *, positive=True):
    xp = array_namespace(matrix)
    finite = xp.all(xp.isfinite(matrix), axis=(-2, -1))
    safe = xp.where(finite[..., None, None], matrix, eye_like(matrix.shape[-1], matrix))
    scale = entry_scale(safe, axis=(-2, -1), keepdims=True)
    safe = safe / xp.where(scale > 0, scale, 1)
    tol = default_rtol(safe.dtype, matrix.shape[-1])
    hermitian = xp.max(xp.abs(safe - adjoint(safe)), axis=(-2, -1)) <= tol
    least = xp.min(xp.linalg.eigvalsh(safe), axis=-1)
    valid = least > 0 if positive else least >= -tol
    status = xp.where(hermitian & valid, 0, int(Status.VIOLATED))
    if positive:
        status = xp.where(hermitian & valid & (least <= tol), int(Status.UNRESOLVED), status)
    return xp.where(finite, status, int(Status.UNRESOLVED))


BOUNDARY = np.array([[1.0, 0.566], [0.566, 0.32035600000003744]])


def test_shifted_factor_alone_cannot_accept(monkeypatch):
    xp = array_namespace(BOUNDARY)
    original = xp.linalg.eigvalsh
    calls = []

    def record(a):
        calls.append(a)
        return original(a)

    monkeypatch.setattr(xp.linalg, "eigvalsh", record)
    np.linalg.cholesky(BOUNDARY - default_rtol(BOUNDARY.dtype, 2) * np.eye(2))
    assert pd_status(np.eye(2)) == Status.OK
    assert not calls
    assert pd_status(BOUNDARY) == Status.UNRESOLVED
    assert len(calls) == 1


def test_positive_pivots_cannot_override_backward_error(monkeypatch):
    # A finite factor with positive pivots can still exhaust the margin.
    def oversized_factor(a, **options):
        return np.array([[1.0, 0.0], [4.0, 1.0]])

    monkeypatch.setattr(linalg, "cholesky", oversized_factor)
    assert pd_status(BOUNDARY) == Status.UNRESOLVED


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_large_prior_skips_eigenvalues(backend, dtype, monkeypatch):
    # Same dense prior as the GPU streaming benchmark. Its correlation
    # determinant is tiny even though its normalized spectral gap is large.
    n = 256
    factor = np.random.default_rng(165).standard_normal((n, n))
    prior = np.eye(n) + factor @ factor.T / n
    if np.issubdtype(dtype, np.complexfloating):
        phase = np.where(np.arange(n) % 2, 1j, 1)
        prior = phase[:, None] * prior * phase.conj()
    tol = default_rtol(dtype, n)
    graded = np.geomspace(1, tol / 2, n)
    indefinite = graded.copy()
    indefinite[-1] = -tol
    matrices = [
        backend.array(a.astype(dtype))
        for a in (prior, np.diag(graded), np.diag(indefinite), BOUNDARY)
    ]
    expected = [to_host_array(spectral(a)) for a in matrices]
    assert expected[0] == Status.OK
    assert expected[1] == Status.UNRESOLVED
    assert expected[2] == Status.VIOLATED

    xp = array_namespace(matrices[0])
    original = xp.linalg.eigvalsh
    calls = []

    def record(a):
        if backend.name == "jax":
            # Both branches are traced. Count only executions on the device.
            jax.debug.callback(calls.append, a.shape[-1], ordered=True)
        else:
            calls.append(a.shape[-1])
        return original(a)

    monkeypatch.setattr(xp.linalg, "eigvalsh", record)
    check = jax.jit(lambda a: pd_status(a)) if backend.name == "jax" else pd_status
    for index, (a, status) in enumerate(zip(matrices, expected, strict=True)):
        np.testing.assert_array_equal(to_host_array(check(a)), status)
        if backend.name == "jax":
            jax.effects_barrier()
        assert len(calls) == index


def adversarial(dtype):
    info = np.finfo(dtype)
    tol = info.eps * 128
    rotation = np.array([[0.8, -0.6], [0.6, 0.8]], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        rotation[1] *= 1j
    matrices = [BOUNDARY, np.eye(2), np.zeros((2, 2)), [[1, 0], [0.01, 1]]]
    for small in (-1, -tol, 0, info.eps, 0.99 * tol, tol, 1.01 * tol, 8 * tol, 0.3):
        diagonal = np.diag([1, small]).astype(dtype)
        rotated = rotation @ diagonal @ rotation.conj().T
        for a in (diagonal, rotated):
            matrices.extend([a, a * info.tiny * 64, a * (info.max / 4)])
    matrices.extend([[[1, 0], [0, value]] for value in (np.nan, np.inf, -np.inf)])
    return np.asarray(matrices, dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_status_parity(backend, dtype):
    matrices = backend.array(adversarial(dtype))

    def check(actual, expected):
        np.testing.assert_array_equal(to_host_array(actual), to_host_array(expected))

    for positive in (True, False):
        check(pd_status(matrices, positive=positive), spectral(matrices, positive=positive))
    # Isolate each decision so a failed neighbor cannot force spectral evaluation.
    for matrix in matrices:
        check(pd_status(matrix), spectral(matrix))

    def objective(a):
        xp = array_namespace(a)
        return xp.sum(xp.where(pd_status(a) == 0, xp.real(a[..., 0, 0]), 0))

    expected = np.zeros_like(to_host_array(matrices))
    expected[:, 0, 0] = to_host_array(spectral(matrices)) == 0
    if backend.name == "jax":
        for transform in (jax.jit, lambda f: jax.jit(jax.vmap(f))):
            check(transform(pd_status)(matrices), transform(spectral)(matrices))
        check(jax.jit(jax.grad(objective))(matrices), expected)
    if backend.name == "torch":
        import torch

        compiled = torch.compile(pd_status, backend="eager", fullgraph=True)
        check(compiled(matrices), spectral(matrices))
        check(compiled(matrices[1]), spectral(matrices[1]))
        check(torch.vmap(pd_status)(matrices), torch.vmap(spectral)(matrices))
        matrices.requires_grad_()
        check(torch.autograd.grad(objective(matrices), matrices)[0], expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_rotated_graded_spectra(backend, dtype):
    rng = np.random.default_rng(169)
    basis = rng.standard_normal((8, 8))
    if np.issubdtype(dtype, np.complexfloating):
        basis = basis + 1j * rng.standard_normal((8, 8))
    rotation, _ = np.linalg.qr(basis)
    tol = default_rtol(dtype, 8)
    for smallest in (0.5, 2 * tol, tol, tol / 2, 0, -tol):
        spectrum = np.geomspace(1.0, tol**0.5, 8)
        spectrum[-1] = smallest
        rotated = (rotation * spectrum) @ rotation.conj().T
        for value in (np.diag(spectrum), (rotated + rotated.conj().T) / 2):
            matrix = backend.array(value.astype(dtype))
            np.testing.assert_array_equal(
                to_host_array(pd_status(matrix)), to_host_array(spectral(matrix))
            )


@pytest.mark.torch
def test_traced_pd_status_does_not_freeze_the_example():
    torch = pytest.importorskip("torch")
    good = torch.eye(2, dtype=torch.float64)
    bad = torch.diag(torch.tensor([1.0, -1.0], dtype=good.dtype))
    if hasattr(torch.jit, "trace"):
        traced = torch.jit.trace(pd_status, good)
    else:
        traced = torch.compile(pd_status, fullgraph=True, isolate_recompiles=True, backend="eager")
    assert traced(good) == Status.OK
    assert traced(bad) == Status.VIOLATED
    assert traced(torch.tensor(BOUNDARY)) == Status.UNRESOLVED


@pytest.mark.torch
@pytest.mark.parametrize("transform", ["grad", "jvp", "hessian"])
def test_compiled_pd_status_derivatives(transform):
    torch = pytest.importorskip("torch")

    def objective(a):
        return torch.where(pd_status(a) == 0, a.square().sum(), a.sum())

    def directional(a):
        return torch.func.jvp(objective, (a,), (torch.ones_like(a),))

    derivative = {
        "grad": torch.func.grad(objective),
        "jvp": directional,
        "hessian": torch.func.hessian(objective),
    }[transform]
    compiled = torch.compile(derivative, fullgraph=True, backend="eager")
    good = torch.eye(2, dtype=torch.float64)
    for a in (good, -good):
        torch.testing.assert_close(compiled(a), derivative(a), rtol=0, atol=0)
