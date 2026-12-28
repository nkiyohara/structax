"""Separation at the selection boundary of compact Hermitian eigensolvers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx


def _eigvals(d, update, k, which):
    if update is None:
        operator = stx.banded((d,), (0,), stx.hermitian)
    else:
        u = stx.dense(update)
        operator = stx.diag(d, stx.hermitian) + u @ u.H
    query = stx.eigvals(operator, k=k, which=which)
    return stx.compute(query, limits=stx.Limits(max_dense_entries=0))


def _derivatives(d, update, k, which):
    def values(x):
        return _eigvals(x, update, k, which)

    primal, tangent = jax.jvp(values, (d,), (jnp.array([1.0, -1.0, 3.0]),))
    gradient = jax.grad(lambda x: values(x).sum())(d)
    return primal, tangent, gradient


@pytest.mark.parametrize("family", ["banded", "secular"])
@pytest.mark.parametrize("which", ["smallest", "largest"])
@pytest.mark.parametrize("k", [1, 2])
def test_cutoff_tie_is_local_to_its_lane(family, which, k):
    # The first lane ties across the cutoff. In the second the tie is either
    # entirely omitted (k=1) or entirely selected (k=2).
    diagonals = jnp.array([[1.0, 2.0, 2.0], [5.0, 1.0, 1.0]])
    if k == 2:
        diagonals = diagonals[::-1]
    if which == "smallest":
        diagonals = -diagonals
    update = jnp.zeros((3, 1)) if family == "secular" else None

    def derivatives(d):
        return _derivatives(d, update, k, which)

    primal, tangent, gradient = jax.jit(jax.vmap(derivatives))(diagonals)
    expected = np.sort(diagonals, axis=1)
    if which == "largest":
        expected = expected[:, ::-1]
    np.testing.assert_allclose(primal, expected[:, :k], atol=1e-12)
    if k == 1:
        np.testing.assert_allclose(tangent[1], [1.0], atol=1e-12)
        np.testing.assert_allclose(gradient[1], [1.0, 0.0, 0.0], atol=1e-12)
    else:
        assert np.isnan(tangent[1]).all() and np.isnan(gradient[1]).all()
    assert np.isnan(tangent[0]).all() and np.isnan(gradient[0]).all()


def test_cutoff_gap_uses_the_full_spectral_scale():
    d = jnp.array([1e8, 1.0, 1.0 + 1e-9])
    primal, tangent, gradient = _derivatives(d, None, 1, "smallest")
    np.testing.assert_allclose(primal, [1.0], atol=1e-7)
    assert np.isnan(tangent).all() and np.isnan(gradient).all()


@pytest.mark.parametrize("family", ["banded", "secular"])
@pytest.mark.parametrize("which", ["smallest", "largest"])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_separated_derivatives_follow_requested_order(family, which, k):
    d = jnp.array([4.0, -2.0, 0.0])
    update = jnp.array([[0.5], [-0.25], [1.0]]) if family == "secular" else None
    primal, tangent, gradient = _derivatives(d, update, k, which)
    matrix = np.diag(d).copy()
    if update is not None:
        matrix += np.asarray(update @ update.T)
    values, basis = np.linalg.eigh(matrix)
    order = np.arange(3) if which == "smallest" else np.arange(3)[::-1]
    jacobian = basis[:, order[:k]].T ** 2
    np.testing.assert_allclose(primal, values[order[:k]], atol=1e-12)
    np.testing.assert_allclose(tangent, jacobian @ [1.0, -1.0, 3.0], atol=1e-12)
    np.testing.assert_allclose(gradient, jacobian.sum(axis=0), atol=1e-12)


@pytest.mark.torch
@pytest.mark.parametrize("family", ["banded", "secular"])
@pytest.mark.parametrize("which", ["smallest", "largest"])
@pytest.mark.parametrize("k", [1, 2])
def test_torch_cutoff_tie(family, which, k):
    torch = pytest.importorskip("torch")
    entries = [1.0, 2.0, 2.0] if k == 1 else [5.0, 1.0, 1.0]
    if which == "smallest":
        entries = [-x for x in entries]
    d = torch.tensor(entries, dtype=torch.float64, requires_grad=True)
    update = d.new_zeros((3, 1)) if family == "secular" else None
    with stx.use_backend("torch"):
        values = _eigvals(d, update, k, which)
        values.sum().backward()
    expected = sorted(entries, reverse=which == "largest")[:k]
    np.testing.assert_allclose(values.detach().numpy(), expected, atol=1e-12)
    assert torch.isnan(d.grad).all()


def _spectral_path_query(path, d, *, k, which, key=None):
    if path == "generic":
        op = stx.kron(stx.diag(d, stx.hermitian), stx.identity(1))
        return stx.eigvals(op, k=k, which=which), {}
    if path == "banded":
        op = stx.banded((d,), (0,), stx.hermitian)
        return stx.eigvals(op, k=k, which=which), {"limits": stx.Limits(max_dense_entries=0)}
    if path == "secular":
        u = stx.dense(stx.kernels.zeros((3, 1), dtype=d.dtype, like=d))
        op = stx.diag(d, stx.hermitian) + u @ u.H
        return stx.eigvals(op, k=k, which=which), {"limits": stx.Limits(max_dense_entries=0)}
    if path == "ritz_lanczos":
        op = stx.diag(d, stx.hermitian)
        return stx.eigvals(op, k=k, which=which, method=stx.methods.Lanczos(), key=key), {}
    raise ValueError(path)


@pytest.mark.parametrize("path", ["generic", "banded", "secular", "ritz_lanczos"])
@pytest.mark.parametrize("which", ["largest", "smallest"])
def test_partial_hermitian_separation_parity_primal(backend, path, which):
    """Primal partial Hermitian eigvals agree across generic, banded, secular, and Ritz."""
    entries = np.array([5.0, 1.0, 1.0], dtype=np.float64)
    if which == "smallest":
        entries = -entries
    d = backend.array(entries)
    key = backend.key(0) if path == "ritz_lanczos" else None
    query, rkw = _spectral_path_query(path, d, k=1, which=which, key=key)
    res = stx.results(query, **rkw)
    assert int(res.status) == int(stx.Status.OK)
    expected = -5.0 if which == "smallest" else 5.0
    np.testing.assert_allclose(np.asarray(res.value), [expected], atol=1e-12)


@pytest.mark.parametrize("path", ["generic", "banded", "secular", "ritz_lanczos"])
@pytest.mark.parametrize("which", ["largest", "smallest"])
def test_partial_hermitian_separation_parity_jax(path, which):
    """Omitted-only ties succeed while boundary ties fail uniformly across all four paths."""
    with jax.enable_x64():
        sign = -1.0 if which == "smallest" else 1.0
        d_omitted_tie = jnp.array([5.0, 1.0, 1.0], dtype=jnp.float64) * sign
        d_boundary_tie = jnp.array([5.0, 5.0, 1.0], dtype=jnp.float64) * sign
        key = jax.random.key(0) if path == "ritz_lanczos" else None

        def val(x):
            query, rkw = _spectral_path_query(path, x, k=1, which=which, key=key)
            return stx.results(query, **rkw).value[0]

        grad_omit = jax.grad(val)(d_omitted_tie)
        _, tang_omit = jax.jvp(val, (d_omitted_tie,), (jnp.array([1.0, 2.0, 3.0]),))
        np.testing.assert_allclose(np.asarray(grad_omit), [1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(float(tang_omit), 1.0, atol=1e-12)

        grad_bdy = jax.grad(val)(d_boundary_tie)
        _, tang_bdy = jax.jvp(val, (d_boundary_tie,), (jnp.array([1.0, 2.0, 3.0]),))
        assert np.isnan(np.asarray(grad_bdy)).all()
        assert np.isnan(float(tang_bdy))


@pytest.mark.torch
@pytest.mark.parametrize("path", ["generic", "banded", "secular", "ritz_lanczos"])
@pytest.mark.parametrize("which", ["largest", "smallest"])
def test_partial_hermitian_separation_parity_torch(path, which):
    """PyTorch AD parity across generic, banded, secular, and Ritz on omitted vs boundary ties."""
    torch = pytest.importorskip("torch")
    sign = -1.0 if which == "smallest" else 1.0
    with stx.use_backend("torch"):
        d_omit = torch.tensor([5.0 * sign, 1.0 * sign, 1.0 * sign], dtype=torch.float64)
        d_omit.requires_grad_(True)
        key = torch.Generator().manual_seed(0) if path == "ritz_lanczos" else None
        q_omit, rkw = _spectral_path_query(path, d_omit, k=1, which=which, key=key)
        res_omit = stx.results(q_omit, **rkw)
        assert int(res_omit.status) == int(stx.Status.OK)
        res_omit.value.sum().backward()
        np.testing.assert_allclose(d_omit.grad.numpy(), [1.0, 0.0, 0.0], atol=1e-12)

        d_bdy = torch.tensor([5.0 * sign, 5.0 * sign, 1.0 * sign], dtype=torch.float64)
        d_bdy.requires_grad_(True)
        key_b = torch.Generator().manual_seed(0) if path == "ritz_lanczos" else None
        q_bdy, rkw = _spectral_path_query(path, d_bdy, k=1, which=which, key=key_b)
        res_bdy = stx.results(q_bdy, **rkw)
        assert int(res_bdy.status) == int(stx.Status.OK)
        res_bdy.value.sum().backward()
        assert torch.isnan(d_bdy.grad).all()


@pytest.mark.parametrize("path", ["generic", "banded", "secular", "ritz_lanczos"])
def test_partial_hermitian_cutoff_uses_full_spectral_scale(path):
    """Full spectral scale must be evaluated before slicing ordered[:k + 1] on all four paths."""
    with jax.enable_x64():
        d = jnp.array([1e7, 1.0, 1.0 + 4.5e-8], dtype=jnp.float64)
        key = jax.random.key(0) if path == "ritz_lanczos" else None

        def val(x):
            query, rkw = _spectral_path_query(path, x, k=1, which="smallest", key=key)
            return stx.results(query, **rkw).value[0]

        grad = jax.grad(val)(d)
        _, tang = jax.jvp(val, (d,), (jnp.array([1.0, -1.0, 2.0]),))
        assert np.isnan(np.asarray(grad)).all()
        assert np.isnan(float(tang))

        # A gap well above the full-scale rounding floor (0.1 vs ~5e-8) must still succeed
        # on all four paths, including Ritz, without inflating rtol by full_scale.
        d_sep = jnp.array([1e7, 1.0, 1.1], dtype=jnp.float64)
        grad_sep = jax.grad(val)(d_sep)
        _, tang_sep = jax.jvp(val, (d_sep,), (jnp.array([1.0, -1.0, 2.0]),))
        np.testing.assert_allclose(np.asarray(grad_sep), [0.0, 1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(float(tang_sep), -1.0, atol=1e-12)


def test_ritz_matrix_free_cutoff_uses_full_spectral_scale():
    """Matrix-free Lanczos without stored norm bounds still scales separation by ‖A‖₂."""
    with jax.enable_x64():
        d = jnp.array([1e7, 1.0, 1.0 + 4.5e-8], dtype=jnp.float64)
        key = jax.random.key(0)

        def val(x):
            op = stx.assume(
                stx.linear(
                    lambda v, diag: diag * v,
                    shape=(3, 3),
                    dtype=x.dtype,
                    adjoint=lambda v, diag: diag * v,
                    inputs=(x,),
                ),
                stx.hermitian,
            )
            return stx.results(
                stx.eigvals(op, k=1, which="smallest", method=stx.methods.Lanczos(), key=key)
            ).value[0]

        grad = jax.grad(val)(d)
        _, tang = jax.jvp(val, (d,), (jnp.array([1.0, -1.0, 2.0]),))
        assert np.isnan(np.asarray(grad)).all()
        assert np.isnan(float(tang))

        # A gap well above the full-scale rounding floor (0.1 vs ~5e-8) must still succeed
        # on all four paths, including Ritz, without inflating rtol by full_scale.
        d_sep = jnp.array([1e7, 1.0, 1.1], dtype=jnp.float64)
        grad_sep = jax.grad(val)(d_sep)
        _, tang_sep = jax.jvp(val, (d_sep,), (jnp.array([1.0, -1.0, 2.0]),))
        np.testing.assert_allclose(np.asarray(grad_sep), [0.0, 1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(float(tang_sep), -1.0, atol=1e-12)
