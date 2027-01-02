"""One matrix times a batch of narrow matrices runs as a single product on a Torch CPU."""

import numpy as np
import pytest

import structax as stx
from structax.backends import by_name

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from structax.backends import torch as backend  # noqa: E402

MATMUL = by_name("torch").kernels["matmul"]
DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]
SHAPES = [(16, 24, 40, 1), (16, 40, 24, 5), (24, 32, 32, 17)]


@pytest.fixture(autouse=True)
def reset_dynamo():
    torch._dynamo.reset()


@pytest.fixture
def shared_calls(monkeypatch):
    calls = []
    original = backend._shared_matmul
    monkeypatch.setattr(
        backend, "_shared_matmul", lambda a, b: calls.append(b.shape) or original(a, b)
    )
    return calls


def sample(shape, dtype, seed=0):
    return torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(seed))


def expanded(a, b):
    """The definition: one separate product for each entry of the batch."""
    return torch.stack([a @ x for x in b])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_values_and_derivatives_equal_the_separate_products(dtype, shape, shared_calls):
    batch, rows, inner, columns = shape
    a, b = sample((rows, inner), dtype), sample((batch, inner, columns), dtype, 1)
    da, db = sample(a.shape, dtype, 2), sample(b.shape, dtype, 3)
    seed = sample((batch, rows, columns), dtype, 4)
    tolerance = {"rtol": 0, "atol": 2e-4 if a.real.dtype == torch.float32 else 1e-12}
    for left, right in ((a, b), (a.conj(), b), (a, b.conj())):
        actual = MATMUL(left, right)
        assert actual.dtype == dtype
        torch.testing.assert_close(actual, expanded(left, right), **tolerance)
        # Native products of a batch fail here for a lazily conjugated operand.
        torch.testing.assert_close(
            torch.func.jvp(MATMUL, (left, right), (da, db))[1],
            expanded(da, right) + expanded(left, db),
            **tolerance,
        )
        for x, y in zip(
            torch.func.vjp(MATMUL, left, right)[1](seed),
            torch.func.vjp(expanded, left, right)[1](seed),
            strict=True,
        ):
            torch.testing.assert_close(x, y, **tolerance)
    assert shared_calls


def test_second_derivatives_and_outer_maps():
    a, b = sample((16, 24), torch.float64), sample((32, 24, 3), torch.float64, 1)
    a.requires_grad_()
    b.requires_grad_()

    def gradient(product):
        (first,) = torch.autograd.grad(product(a, b).pow(3).sum(), a, create_graph=True)
        return torch.autograd.grad(first.square().sum(), (a, b))

    for x, y in zip(gradient(MATMUL), gradient(expanded), strict=True):
        torch.testing.assert_close(x, y, rtol=1e-10, atol=1e-10)
    lanes = sample((3, 16, 24), torch.float64, 5)
    torch.testing.assert_close(
        torch.func.vmap(MATMUL, in_dims=(0, None))(lanes, b),
        torch.stack([expanded(lane, b) for lane in lanes]),
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("columns", [1, 3])
def test_a_nonfinite_entry_stays_in_its_own_column(bad, columns):
    a, b = sample((24, 32), torch.float64).abs() + 0.1, sample((16, 32, columns), torch.float64)
    clean = MATMUL(a, b)
    b[5, 7, 0] = bad
    actual = MATMUL(a, b)
    affected = torch.zeros(actual.shape, dtype=torch.bool)
    affected[5, :, 0] = True
    assert not actual[affected].isfinite().any()
    torch.testing.assert_close(actual[~affected], clean[~affected], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 128, 4),  # There is no batch to share.
        (8, 32, 32, 32),  # Wide entries are efficient already.
        (4, 4, 4, 2),  # The rearrangement would cost more than the product.
        (0, 32, 32, 1),
        (4, 32, 0, 0),
    ],
)
def test_other_shapes_keep_the_native_product(shape, shared_calls):
    batch, rows, inner, columns = shape
    a, b = sample((rows, inner), torch.float64), sample((batch, inner, columns), torch.float64)
    assert torch.equal(MATMUL(a, b), a @ b)
    assert not shared_calls


def test_mismatched_shapes_still_fail():
    with pytest.raises(RuntimeError):
        MATMUL(torch.ones(32, 31), torch.ones(16, 32, 2))
    with pytest.raises(RuntimeError):
        MATMUL(torch.ones(32, 31), torch.ones(16, 32, 1))


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("columns", [None, 1, 5])
@pytest.mark.parametrize("sizes", [((24, 24), (24, 24)), ((20, 28), (36, 24))])
def test_kronecker_action_matches_the_dense_matrix(dtype, columns, sizes, shared_calls):
    left, right = (sample(size, getattr(torch, dtype), i) for i, size in enumerate(sizes))
    width = left.shape[1] * right.shape[1]
    x = sample((width,) if columns is None else (width, columns), left.dtype, 7)

    def action(left, right, x):
        return stx.compute(
            stx.apply(stx.kron(stx.dense(left), stx.dense(right)), x),
            limits=stx.Limits(max_dense_entries=0),
        )

    def dense(left, right, x):
        return torch.kron(left, right) @ x

    tolerance = {"rtol": 0, "atol": 2e-3 if left.real.dtype == torch.float32 else 1e-11}
    torch.testing.assert_close(action(left, right, x), dense(left, right, x), **tolerance)
    assert shared_calls
    with stx.use_backend("numpy"):
        reference = action(*(value.numpy() for value in (left, right, x)))
    np.testing.assert_allclose(action(left, right, x), reference, **tolerance)
    inputs = tuple(value.requires_grad_() for value in (left, right, x))
    for actual, expected in zip(
        torch.autograd.grad(action(*inputs).abs().square().sum(), inputs),
        torch.autograd.grad(dense(*inputs).abs().square().sum(), inputs),
        strict=True,
    ):
        scale = float(expected.abs().max())
        torch.testing.assert_close(
            actual / scale, expected / scale, rtol=0, atol=tolerance["atol"] / 10
        )


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex64])
@pytest.mark.parametrize("columns", [None, 5])
def test_compiled_kronecker_action_and_gradient(dtype, columns, shared_calls):
    left, right = sample((24, 24), dtype), sample((20, 28), dtype, 1)
    x = sample((24 * 28,) if columns is None else (24 * 28, columns), dtype, 2)

    @stx.compute(limits=stx.Limits(max_dense_entries=0))
    def action(left, right, x):
        return stx.apply(stx.kron(stx.dense(left), stx.dense(right)), x)

    compiled = torch.compile(action, fullgraph=True, backend="aot_eager")
    tolerance = {"rtol": 0, "atol": 1e-2 if dtype == torch.complex64 else 1e-10}
    inputs = tuple(value.requires_grad_() for value in (left, right, x))
    value, expected = compiled(*inputs), torch.kron(left, right) @ x
    assert shared_calls
    torch.testing.assert_close(value, expected, **tolerance)
    for actual, dense in zip(
        torch.autograd.grad(value.abs().square().sum(), inputs),
        torch.autograd.grad(expected.abs().square().sum(), inputs),
        strict=True,
    ):
        torch.testing.assert_close(actual, dense, **tolerance)
