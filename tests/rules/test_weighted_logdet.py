"""Checked log determinants under real scaling and complex phase cancellation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_ok_value, to_host_array

import structax as stx

NO_FORMATION = stx.Limits(max_dense_entries=0)
D = np.diag([2.0, 3.0])


@pytest.mark.parametrize("limits", [stx.Limits(), NO_FORMATION])
@pytest.mark.parametrize("weight", [-1.0, np.array(-1.0), np.array(2.0)])
def test_scaled_hermitian_dense(weight, limits):
    part = stx.dense(np.sign(weight) * D, stx.hermitian)
    with stx.use_backend("numpy"):
        result = stx.results(stx.logdet(weight * part), limits=limits)
    assert result.ok
    np.testing.assert_allclose(result.value, np.log(6) + 2 * np.log(abs(weight)))


@pytest.mark.parametrize("limit", [0, 4])
@pytest.mark.parametrize("weight", [-1.0, np.array(-1.0), np.array(2.0)])
def test_scaled_kronecker(weight, limit):
    left = stx.dense(np.sign(weight) * D, stx.hermitian)
    right = stx.dense(D, stx.hermitian)
    query = stx.logdet(weight * stx.kron(left, right))
    with stx.use_backend("numpy"):
        result = stx.results(query, limits=stx.Limits(max_dense_entries=limit))
    assert result.ok
    np.testing.assert_allclose(result.value, 4 * (np.log(6) + np.log(abs(weight))))


def test_scaled_kronecker_with_negated_operator():
    h = stx.dense(D, stx.hermitian)
    query = stx.logdet(np.array(-1.0) * stx.kron(-h, h))
    result = stx.results(query, limits=NO_FORMATION)
    assert result.ok
    np.testing.assert_allclose(result.value, 4 * np.log(6))


def test_scaled_complex_adjoint(backend):
    a = backend.array(1j * D)
    w = backend.array(2j)
    for part, expected in (
        (stx.dense(a).H, np.log(24)),
        (stx.kron(stx.dense(a).H, stx.dense(backend.array(D))), 4 * np.log(12)),
    ):
        result = stx.results(stx.logdet(w * part), limits=NO_FORMATION)
        assert_ok_value(result, expected, rtol=1e-12, atol=1e-12)


def test_negative_scaling_inside_direct_sum():
    blocks = stx.block_diag(-1.0 * stx.dense(-D, stx.hermitian), stx.dense(D))
    result = stx.results(stx.logdet(blocks), limits=NO_FORMATION)
    assert result.ok
    np.testing.assert_allclose(result.value, 2 * np.log(6))


def test_logdet_rejects_nonpositive_operators():
    part = stx.dense(D, stx.hermitian)
    for operator in (
        np.array(-1.0) * stx.kron(part, part),
        -1.0 * stx.dense(np.diag([-2.0, 3.0]), stx.hermitian),
        stx.dense(-D),
        0.0 * part,
        np.array(0.0) * part,
        np.array(-1.0) * stx.dense(D, stx.positive_definite),
        stx.positive_scalar(np.array(-1.0)) * stx.dense(-D),
        stx.positive_scalar(np.array(np.nan)) * part,
    ):
        result = stx.results(stx.logdet(operator), limits=NO_FORMATION)
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(result.value)


@pytest.mark.parametrize("property_", [stx.hermitian, stx.positive_definite])
@pytest.mark.parametrize("weight", [np.nan, np.inf, -np.inf])
def test_nonfinite_scaling_is_unresolved(property_, weight):
    for w in (weight, np.array(weight)):
        query = stx.logdet(w * stx.dense(D, property_))
        with stx.use_backend("numpy"):
            result = stx.results(query, limits=NO_FORMATION)
        assert result.status == stx.Status.UNRESOLVED
        assert np.isnan(result.value)


def _scaled_logdet(w, a):
    return stx.compute(stx.logdet(w * stx.dense(a, stx.hermitian)), limits=NO_FORMATION)


def test_scaled_logdet_rebinds_sign_and_differentiates():
    evaluate = jax.jit(jax.value_and_grad(_scaled_logdet, argnums=(0, 1)))
    for w in (2.0, -2.0):
        a = np.sign(w) * D
        value, (dw, da) = evaluate(jnp.asarray(w), jnp.asarray(a))
        np.testing.assert_allclose(value, np.log(24))
        np.testing.assert_allclose(dw, 2 / w)
        np.testing.assert_allclose(da, np.linalg.inv(a))


@pytest.mark.torch
def test_scaled_logdet_torch_gradients():
    torch = pytest.importorskip("torch")
    for scale in (2.0, -2.0):
        w = torch.tensor(scale, dtype=torch.float64, requires_grad=True)
        a = torch.tensor(np.sign(scale) * D, requires_grad=True)
        value = _scaled_logdet(w, a)
        dw, da = torch.autograd.grad(value, (w, a))
        np.testing.assert_allclose(value.detach(), np.log(24))
        np.testing.assert_allclose(dw, 2 / scale)
        np.testing.assert_allclose(da, np.linalg.inv(np.sign(scale) * D))


@pytest.mark.parametrize(
    "kind,limit",
    [
        ("banded_kron", None),
        ("banded_kron", 64),
        ("inverse_kron", None),
        ("inverse_kron", 64),
        ("inverse_kron", 0),
        ("gram", 0),
        ("inverse", 0),
        ("permuted", 0),
    ],
)
def test_scaled_structured_logdet(backend, kind, limit):
    n = 8
    diagonal = np.arange(2.0, n + 2.0)
    off = np.full(n - 1, 0.25)
    matrix = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
    logdet = np.linalg.slogdet(matrix)[1]
    array = backend.array
    limits = stx.Limits() if limit is None else stx.Limits(max_dense_entries=limit)

    def band(sign):
        bands = tuple(array(sign * d) for d in (off, diagonal, off))
        return stx.banded(bands, (-1, 0, 1), stx.hermitian)

    def operator(sign):
        h = stx.dense(array(sign * matrix), stx.hermitian)
        if kind == "banded_kron":
            return stx.kron(band(sign), band(1)), 2 * n * logdet
        if kind == "inverse_kron":
            other = stx.dense(array(matrix), stx.hermitian)
            return stx.kron(stx.inv(h), stx.inv(other)), -2 * n * logdet
        if kind == "gram":
            b = stx.dense(array(matrix))
            return b @ b.H, 2 * logdet
        if kind == "inverse":
            return stx.inv(h), -logdet
        p = stx.permutation(array(np.arange(n)[::-1].copy()))
        return p @ h @ p.T, logdet

    part, expected = operator(1)
    result = stx.results(stx.logdet(array(2.0) * part), limits=limits)
    assert_ok_value(result, expected + part.shape[0] * np.log(2), rtol=1e-12, atol=1e-12)
    rejected = stx.results(stx.logdet(array(-1.0) * part), limits=limits)
    assert rejected.status == stx.Status.VIOLATED
    assert np.isnan(to_host_array(rejected.value))

    if kind != "gram":
        negative, _ = operator(-1)
        result = stx.results(stx.logdet(array(-1.0) * negative), limits=limits)
        assert_ok_value(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("kind", ["dense", "promised", "diagonal", "inverse_basis", "inverse"])
def test_weighted_congruence(backend, kind, complex_data):
    array = backend.array
    z = 0.25j if complex_data else 0.25
    b = np.array([[1.5, z], [0.5, 2.0]])
    basis = stx.dense(array(b))
    if kind == "inverse_basis":
        basis = stx.inv(basis)
        b = np.linalg.inv(b)
    h = D if kind == "diagonal" else np.array([[2.0, z], [np.conj(z), 3.0]])
    reference = b @ h @ b.conj().T
    if kind == "inverse":
        reference = np.linalg.inv(reference)

    def evaluate(weight, entries):
        if kind == "diagonal":
            middle = stx.diag(array(entries.diagonal().copy()), stx.hermitian)
        else:
            middle = stx.dense(array(entries), stx.hermitian)
        product = basis @ middle @ basis.H
        if kind == "promised":
            product = stx.assume(product, stx.hermitian)
        if kind == "inverse":
            product = stx.inv(product)
        return stx.results(stx.logdet(array(weight) * product), limits=NO_FORMATION)

    for weight, sign in ((2.0, 1), (-1.0, -1)):
        expected = np.linalg.slogdet(abs(weight) * reference)[1]
        assert_ok_value(evaluate(weight, sign * h), expected, rtol=1e-12, atol=1e-12)
    for entries in (h, np.diag([-2.0, 3.0])):
        rejected = evaluate(-1.0, entries)
        assert rejected.status == stx.Status.VIOLATED
        assert np.isnan(to_host_array(rejected.value))


@pytest.mark.parametrize("limits", [stx.Limits(), NO_FORMATION])
@pytest.mark.parametrize("kind", ["direct", "inverse", "mixed"])
def test_weighted_congruence_with_block_middle(backend, kind, limits):
    array = backend.array
    b = np.array([[1.5, 0.25], [0.5, 2.0]])
    factor = stx.dense(array(b))
    if kind == "direct":
        basis = stx.block_diag(factor, factor)
        g = np.kron(np.eye(2), b)
    elif kind == "inverse":
        basis = stx.kron(factor, factor)
        g = np.kron(b, b)
    else:
        bands = (np.full(3, 0.25), np.arange(2.0, 6.0), np.full(3, 0.25))
        basis = stx.banded(tuple(map(array, bands)), (-1, 0, 1), stx.hermitian)
        g = np.diag(bands[1]) + np.diag(bands[0], -1) + np.diag(bands[2], 1)

    def evaluate(weight, left, right):
        first = stx.dense(array(left), stx.hermitian)
        second = stx.dense(array(right), stx.hermitian)
        middle = stx.block_diag(stx.inv(first) if kind == "mixed" else first, second)
        if kind == "inverse":
            middle = stx.inv(middle)
        return stx.results(stx.logdet(array(weight) * (basis @ middle @ basis.H)), limits=limits)

    h = np.array([[2.0, 0.25j], [-0.25j, 3.0]])
    multiplicity = {"direct": 2, "inverse": -2, "mixed": 0}[kind]
    expected = 2 * np.linalg.slogdet(g)[1] + multiplicity * np.linalg.slogdet(h)[1]
    for weight, sign in ((2.0, 1), (-1.0, -1)):
        result = evaluate(weight, sign * h, sign * h)
        assert_ok_value(result, expected + 4 * np.log(abs(weight)), rtol=1e-12, atol=1e-12)
    for left, right in ((h, h), (-h, np.diag([-2.0, 3.0]))):
        rejected = evaluate(-1.0, left, right)
        assert rejected.status == stx.Status.VIOLATED
        assert np.isnan(to_host_array(rejected.value))


@pytest.mark.parametrize("limits", [stx.Limits(), NO_FORMATION])
@pytest.mark.parametrize("kind", ["shift", "inverse", "identity", "banded", "gram", "scaled"])
def test_weighted_composite_middle(backend, kind, limits):
    array = backend.array
    b = np.array([[1.5, 0.25], [0.5, 2.0]])
    factor = stx.dense(array(b))
    basis = stx.kron(factor, factor)
    g = np.kron(b, b)

    def evaluate(weight, entries):
        h = np.kron(np.eye(2), entries)
        block = stx.dense(array(entries), stx.hermitian)
        if kind in ("shift", "inverse"):
            middle = stx.block_diag(block, block) + stx.identity(4)
            h = h + np.eye(4)
            if kind == "inverse":
                query = stx.logdet(array(weight) * stx.inv(middle))
                return stx.results(query, limits=limits), np.linalg.inv(h)
        elif kind == "scaled":
            middle = 2.0 * stx.block_diag(block, block)
            h = 2 * h
        else:
            if kind == "identity":
                first = stx.identity(2)
                h[:2, :2] = np.eye(2)
            elif kind == "gram":
                first = factor @ factor.H
                h[:2, :2] = b @ b.T
            else:
                bands = tuple(array(d) for d in ([0.25], [2.0, 3.0], [0.25]))
                first = stx.banded(bands, (-1, 0, 1), stx.positive_definite)
                h[:2, :2] = [[2.0, 0.25], [0.25, 3.0]]
            middle = stx.block_diag(first, block)
        query = stx.logdet(array(weight) * (basis @ middle @ basis.H))
        return stx.results(query, limits=limits), g @ h @ g.T

    for weight in (2.0, -1.0):
        if weight < 0 and kind in ("identity", "gram", "banded"):
            continue
        result, reference = evaluate(weight, np.sign(weight) * D)
        expected = np.linalg.slogdet(weight * reference)[1]
        assert_ok_value(result, expected, rtol=1e-12, atol=1e-12)
    for weight, entries in ((-1.0, D), (2.0, np.diag([-2.0, 3.0]))):
        rejected, _ = evaluate(weight, entries)
        assert rejected.status == stx.Status.VIOLATED
        assert np.isnan(to_host_array(rejected.value))


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("inverse", [False, True])
def test_weighted_mixed_inverse_kronecker(backend, inverse, complex_data):
    z = 0.25j if complex_data else 0.25
    h = stx.dense(backend.array([[2.0, z], [np.conj(z), 3.0]]), stx.hermitian)
    product = stx.kron(stx.inv(h), h)
    if inverse:
        product = stx.inv(product)
    query = stx.logdet(backend.array(2.0) * product)
    result = stx.results(query, limits=NO_FORMATION)
    assert_ok_value(result, 4 * np.log(2), rtol=1e-12, atol=1e-12)
    rejected = stx.results(stx.logdet(backend.array(-1.0) * product), limits=NO_FORMATION)
    assert rejected.status == stx.Status.VIOLATED
    assert np.isnan(to_host_array(rejected.value))
