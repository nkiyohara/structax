"""End-to-end compositions on PyTorch tensors match dense references."""

from unittest.mock import patch

import numpy as np
import pytest
from support.matrices import random_spd

import structax as stx

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module", autouse=True)
def double_precision():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


rng = np.random.default_rng(2)

m, n = 5, 4


a, b, c, d = (
    torch.tensor(random_spd(m, seed=rng)),
    torch.tensor(random_spd(n, seed=rng)),
    torch.tensor(random_spd(m, seed=rng)),
    torch.tensor(random_spd(n, seed=rng)),
)

e = torch.tensor(rng.standard_normal((m, m)))

u = torch.tensor(rng.standard_normal((m * n, 2)))


def cases():
    A, B = stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite)
    C, D = stx.dense(c, stx.positive_semidefinite), stx.dense(d, stx.positive_semidefinite)
    E = stx.dense(e, stx.invertible)
    k = torch.kron(a, b) + torch.kron(c, d)
    return {
        "dense": (A, a),
        "product": (A @ E, a @ e),
        "kron": (stx.kron(A, B), torch.kron(a, b)),
        "two Kronecker terms": (stx.kron(A, B) + stx.kron(C, D), k),
        "low-rank update": (stx.kron(A, B) + stx.kron(C, D) + stx.low_rank(u), k + u @ u.T),
    }


@pytest.mark.parametrize(
    "name", ["dense", "product", "kron", "two Kronecker terms", "low-rank update"]
)
def test_solve_and_determinant_on_tensors(name):
    operator, reference = cases()[name]
    y = torch.tensor(rng.standard_normal(reference.shape[0]))
    x, determinant = stx.compute(
        (stx.solve(operator, y), stx.slogdet(operator)), return_result=True
    )
    assert isinstance(x.value, torch.Tensor)
    assert bool(x.ok) and torch.allclose(x.value, torch.linalg.solve(reference, y))
    assert torch.allclose(determinant.value[1], torch.linalg.slogdet(reference)[1])


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_solve_and_inverse_sample_run_one_cholesky_on_torch(dtype):
    entry = 1 + 2j if dtype.is_complex else 1.0
    lower = torch.tensor([[2, 0], [entry, 3]], dtype=dtype)
    precision = lower @ lower.mH
    rhs = torch.tensor([1, -2], dtype=dtype)
    seed = torch.tensor(17, dtype=torch.int64)
    operator = stx.dense(precision, stx.positive_definite)
    queries = stx.solve(operator, rhs), stx.sample(stx.inv(operator), seed)
    plan = stx.plan(queries)

    with patch.object(torch.linalg, "cholesky_ex", wraps=torch.linalg.cholesky_ex) as cholesky:
        solve, sample = plan(queries, return_result=True)
    cholesky.assert_called_once()
    torch.testing.assert_close(cholesky.call_args.args[0], precision)
    assert sum(step.op == "cholesky" for step in plan._program.body) == 1

    assert solve.ok and sample.ok
    torch.testing.assert_close(
        solve.value, torch.linalg.solve(precision, rhs), rtol=1e-12, atol=1e-12
    )
    generator = torch.Generator().manual_seed(int(seed))
    noise = torch.randn(rhs.shape, dtype=dtype, generator=generator)
    expected = torch.linalg.solve_triangular(lower.mH, noise[:, None], upper=True)[:, 0]
    torch.testing.assert_close(sample.value, expected, rtol=1e-12, atol=1e-12)


def test_gradient_through_autograd_matches_dense():
    y = torch.tensor(rng.standard_normal(m * n))

    def loss(scale):
        operator = stx.kron(
            stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite)
        )
        operator = operator + scale * stx.kron(
            stx.dense(c, stx.positive_semidefinite), stx.dense(d, stx.positive_semidefinite)
        )
        fit, logdet = stx.compute((stx.quad(stx.inv(operator), y), stx.logdet(operator)))
        return fit + logdet

    def dense_loss(scale):
        k = torch.kron(a, b) + scale * torch.kron(c, d)
        return y @ torch.linalg.solve(k, y) + torch.linalg.slogdet(k)[1]

    s1 = torch.tensor(0.7, requires_grad=True)
    s2 = torch.tensor(0.7, requires_grad=True)
    loss(s1).backward()
    dense_loss(s2).backward()
    assert torch.allclose(s1.grad, s2.grad)


def test_selection_adjoint_accumulates_complex_columns_and_backpropagates():
    positions = [3, 0, 3, 1]
    indices = torch.tensor(positions, dtype=torch.uint16)
    selector = stx.select(indices, 5)
    matrix = torch.eye(5, dtype=torch.complex128)[positions]
    real = torch.arange(8, dtype=torch.float64).reshape(4, 2)
    values = torch.complex(real, real.flip((0,))).requires_grad_()
    real = torch.arange(10, dtype=torch.float64).reshape(5, 2)
    cotangent = torch.complex(real.flip((0,)), real)

    result = stx.compute(selector.H @ values, return_result=True)
    assert result.ok
    torch.testing.assert_close(result.value, matrix.mH @ values)
    torch.testing.assert_close(selector.T.matvec(values), result.value)
    torch.vdot(cotangent.flatten(), result.value.flatten()).real.backward()
    torch.testing.assert_close(values.grad, matrix @ cotangent)


def test_torch_damped_selection_gram_solves_and_takes_its_logdet():
    indices = torch.tensor([2, 0, 4, 2, 4, 2], dtype=torch.int32)
    weights = torch.tensor([2.0, 1.25, 4.0, 0.5, 1.5, 3.0], dtype=torch.float64)
    size = 7
    rhs = torch.arange(1, 2 * size + 1, dtype=weights.dtype).reshape(size, 2)
    selection = stx.select(indices, size)
    operator = selection.H @ stx.diag(weights, stx.positive_definite) @ selection
    operator = operator + 0.5 * stx.identity(size)
    queries = stx.solve(operator, rhs), stx.logdet(operator)
    plan = stx.plan(queries, limits=stx.Limits(form=0))
    assert "contract_selection" in plan.explain()

    solve, logdet = plan(queries, return_result=True)
    assert solve.ok.all() and logdet.ok
    identity = torch.eye(size, dtype=weights.dtype)
    pick = identity[indices.long()]
    reference = pick.T @ (weights[:, None] * pick) + 0.5 * identity
    torch.testing.assert_close(
        solve.value, torch.linalg.solve(reference, rhs), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        logdet.value, torch.linalg.slogdet(reference).logabsdet, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("dtype,invalid", [(torch.int16, -1), (torch.uint64, 2**64 - 1)])
def test_torch_selection_substitutes_zero_and_reports_invalid_indices(dtype, invalid):
    selection = stx.select(torch.tensor([1, invalid], dtype=dtype), 3)
    vector = torch.tensor([2.0, 3.0, 5.0])
    updates = torch.tensor([7, 11])
    picked, scattered = stx.compute((selection @ vector, selection.H @ updates), return_result=True)
    assert picked.status == scattered.status == stx.Status.VIOLATED
    assert torch.isnan(picked.value).all()
    torch.testing.assert_close(scattered.value, torch.zeros(3, dtype=updates.dtype))
    torch.testing.assert_close(selection.matvec(vector), torch.tensor([3.0, 2.0]))
    torch.testing.assert_close(selection.H.matvec(updates), torch.tensor([11, 7, 0]))


def test_conjugate_gradients_on_tensors():
    operator = stx.assume(
        stx.kron(stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite)),
        stx.positive_definite,
    )
    y = torch.tensor(rng.standard_normal(m * n))
    x = stx.compute(
        stx.solve(operator, y, method=stx.CG(rtol=1e-12, preconditioner=None)), return_result=True
    )
    assert bool(x.ok) and torch.allclose(x.value, torch.linalg.solve(torch.kron(a, b), y))


def test_plans_are_not_shared_between_backends():
    A = stx.dense(a, stx.positive_definite)
    jax_plan = stx.plan(stx.solve(stx.dense(a.numpy(), stx.positive_definite), a.numpy()[0]))
    torch_plan = stx.plan(stx.solve(A, a[0]))
    assert jax_plan is not torch_plan
