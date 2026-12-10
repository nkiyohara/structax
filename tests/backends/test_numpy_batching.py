"""NumPy batch kernels give each lane the answer of the scalar kernel."""

import numpy as np
import pytest

import structax as stx
from structax.backends import by_name
from structax.errors import Unsupported


def _positive_definite(rng, n, dtype=np.float64):
    root = rng.normal(size=(n, n))
    if np.issubdtype(dtype, np.complexfloating):
        root = root + 1j * rng.normal(size=(n, n))
    return (root @ root.conj().T + n * np.eye(n)).astype(dtype)


def _batch_cholesky(lanes):
    lanes = np.stack(lanes)
    return by_name("numpy").batch_kernel("cholesky", (lanes,), (lanes.shape[1:],), {}, len(lanes))


FAILING_NEIGHBOURS = {
    "valid": lambda n: 2 * np.eye(n),
    "indefinite": lambda n: -np.eye(n),
    "singular": lambda n: np.zeros((n, n)),
    "nan": lambda n: np.full((n, n), np.nan),
    "infinite": lambda n: np.full((n, n), np.inf),
}


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_batch_cholesky_lanes_ignore_their_neighbours(monkeypatch, dtype):
    def refuse(*args, **kwargs):
        raise AssertionError("one LAPACK call factored every lane together")

    monkeypatch.setattr(np.linalg, "cholesky", refuse)
    scalar = by_name("numpy").kernels["cholesky"]
    valid = _positive_definite(np.random.default_rng(11), 6, dtype)
    expected = scalar(valid)
    assert np.isfinite(expected).all()
    for position in (0, 1):
        for neighbour in FAILING_NEIGHBOURS.values():
            other = neighbour(6).astype(dtype)
            lanes = (other, valid) if position else (valid, other)
            factors = _batch_cholesky(lanes)
            assert factors.dtype == expected.dtype
            # Bit for bit: no neighbour chooses the library or the answer.
            np.testing.assert_array_equal(factors[position], expected)
            np.testing.assert_array_equal(factors[1 - position], scalar(other))
    assert np.isnan(_batch_cholesky((valid, -np.eye(6, dtype=dtype)))[1]).all()


@pytest.mark.parametrize("neighbour", ["float16", "int32", "bool"])
def test_batch_cholesky_follows_the_scalar_dtype_policy(neighbour):
    scalar = by_name("numpy").kernels["cholesky"]
    lanes = (4 * np.eye(3)).astype(neighbour), np.eye(3).astype(neighbour)
    if neighbour == "float16":
        with pytest.raises(Unsupported, match="float32 or higher precision"):
            scalar(lanes[0])
        with pytest.raises(Unsupported, match="float32 or higher precision"):
            _batch_cholesky(lanes)
        return
    factors = _batch_cholesky(lanes)
    assert factors.dtype == np.float64
    np.testing.assert_array_equal(factors, np.stack([scalar(lane) for lane in lanes]))
    np.testing.assert_array_equal(factors[1], np.eye(3))


def test_batched_logdet_keeps_each_lane_status_and_value():
    rng = np.random.default_rng(13)
    valid = _positive_definite(rng, 5)

    def logdet(matrix):
        return stx.logdet(stx.assume(stx.dense(matrix), stx.positive_definite))

    alone = stx.results(logdet(valid))
    assert alone.ok
    for neighbour in FAILING_NEIGHBOURS.values():
        other = neighbour(5)
        expected = stx.results(logdet(other))
        for lanes in ((valid, other), (other, valid), (valid, other, valid)):
            answer = stx.results(stx.batch(logdet, np.stack(lanes)))
            for lane, status, value in zip(lanes, answer.status, answer.value, strict=True):
                reference = alone if lane is valid else expected
                assert status == reference.status
                np.testing.assert_array_equal(value, reference.value)


@pytest.mark.parametrize(
    "dtype", [np.bool_, np.int8, np.uint8, np.int16, np.int64, np.float16, np.float32, np.complex64]
)
@pytest.mark.parametrize("core", [(3,), (3, 2), (0, 2)])
def test_batch_sum_squares_squares_in_the_scalar_dtype(dtype, core):
    backend = by_name("numpy")
    scalar = backend.kernels["sum_squares"]
    # 100 and above square past int8, and past uint8 after two terms.
    values = (np.arange(2 * int(np.prod(core))).reshape(2, *core) * 9 + 100).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        values = values * (1 - 2j)
    result = backend.batch_kernel("sum_squares", (values,), (core,), {}, 2)
    reference = np.stack([scalar(lane) for lane in values])
    assert result.dtype == reference.dtype
    assert result.dtype.kind == "f"
    assert result.shape == (2, *core[1:])
    np.testing.assert_allclose(result, reference, rtol=1e-6)
    if dtype != np.float16:  # These squares do pass the largest float16.
        exact = (np.abs(values.astype(np.complex128)) ** 2).sum(axis=1)
        np.testing.assert_allclose(result, exact, rtol=1e-6)
