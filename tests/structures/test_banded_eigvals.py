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
