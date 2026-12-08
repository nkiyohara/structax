"""Vectorized maps and full-graph execution of preplanned Torch programs."""

import jax
import numpy as np
import pytest

import structax as sx
from structax.backends import by_name
from structax.planner.structure import split

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def reset_dynamo():
    # Independent plans share the same Python entry point and its cache limit.
    torch._dynamo.reset()


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_mapped_lu_solve_and_nested_vmap(dtype):
    diagonal = torch.tensor([[3, 4], [5, 6], [7, 8]], dtype=getattr(torch, dtype))
    if diagonal.is_complex():
        diagonal = diagonal + 0.5j
    matrices = torch.diag_embed(diagonal)
    matrices[:, 1, 0] = 1.5 * diagonal[:, 0]  # Require a pivot swap.
    matrices.requires_grad_()
    rhs = torch.arange(1, 7, dtype=diagonal.real.dtype).to(diagonal.dtype).view(3, 2)
    query = sx.solve(sx.direct_sum(sx.dense, matrices), rhs.flatten())
    plan = sx.plan(query)
    assert any(ins.op == "map" for ins in plan.program.body)
    answer = plan(query)
    dense = torch.linalg.solve(matrices, rhs)
    assert answer.status == sx.Status.OK
    torch.testing.assert_close(answer.value.reshape_as(rhs), dense)
    with jax.enable_x64():
        reference = sx.compute(
            sx.solve(sx.direct_sum(sx.dense, matrices.detach().numpy()), rhs.flatten().numpy())
        )
    np.testing.assert_allclose(answer.value.detach(), reference.value, rtol=1e-5, atol=1e-6)
    (gradient,) = torch.autograd.grad(answer.value.abs().square().sum(), matrices)
    (expected_gradient,) = torch.autograd.grad(dense.abs().square().sum(), matrices)
    torch.testing.assert_close(gradient, expected_gradient)

    mapped = by_name("torch").kernels["map"]

    def norm(v):
        return v.abs().square().sum(), v.new_zeros((), dtype=torch.int32)

    def by_row(x):
        return mapped(norm, x, count=x.shape[0])

    batch = torch.stack((rhs, 2 * rhs)).requires_grad_()
    norms, statuses = torch.func.vmap(by_row)(batch)
    torch.testing.assert_close(norms, batch.abs().square().sum(dim=-1))
    assert statuses.shape == batch.shape[:2] and (statuses == sx.Status.OK).all()
    torch.testing.assert_close(torch.autograd.grad(norms.sum(), batch)[0], 2 * batch)


def test_map_runs_one_vectorized_body_and_preserves_empty_shapes():
    mapped = by_name("torch").kernels["map"]
    calls = []

    def body(x):
        calls.append(x.shape)
        return (x.sin(), x.unsqueeze(0)), x.new_zeros((), dtype=torch.int32)

    for x in (torch.empty(0, 2), torch.empty(3, 0), torch.ones(3, 2)):
        calls.clear()
        (sine, row), statuses = mapped(body, x, count=len(x))
        assert calls == [x.shape[1:]]
        assert sine.shape == x.shape and row.shape == (len(x), 1, x.shape[1])
        assert statuses.shape == (len(x),) and statuses.dtype == torch.int32

    with pytest.raises(ValueError, match="leading axis"):
        mapped(body, torch.tensor(1.0), count=1)


def test_map_falls_back_for_scalar_control_flow_and_propagates_unrelated_errors():
    mapped = by_name("torch").kernels["map"]
    eager_inputs = []

    def piecewise(x):
        if x.sum() > 0:
            result = x.square()
        else:
            result = -x
        eager_inputs.append(x)
        return result, x.new_zeros((), dtype=torch.int32)

    x = torch.tensor([[-2.0], [3.0]], requires_grad=True)
    y, statuses = mapped(piecewise, x, count=2)
    assert len(eager_inputs) == 2
    torch.testing.assert_close(y, x.new_tensor([[2.0], [9.0]]))
    assert (statuses == sx.Status.OK).all()
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], x.new_tensor([[-1.0], [6.0]]))

    def invalid(x):
        raise RuntimeError("invalid region")

    with pytest.raises(RuntimeError, match="invalid region"):
        mapped(invalid, x, count=2)


def test_indexed_map_streams_implicit_columns():
    mapped = by_name("torch").kernels["map"]
    calls = []

    def entry(index):
        calls.append(index.shape)
        column = torch.arange(4) == index
        return column.sum()

    values = mapped(entry, torch.arange(4), count=4)
    torch.testing.assert_close(values, torch.ones(4, dtype=values.dtype))
    assert calls == [()] * 4
    assert mapped(entry, torch.arange(0), count=0).shape == (0,)


def _compiled_answers(queries, *, explain=False, limits=sx.Limits()):
    plan = sx.plan(queries, limits=limits)
    _, arrays = split(queries)
    # Construct queries and run the planner outside the tensor graph.
    eager, _ = plan.call(*arrays)
    compiled, _ = torch.compile(plan.call, backend="eager", fullgraph=True)(*arrays)
    torch.testing.assert_close(compiled, eager, equal_nan=True)
    if explain:
        report = torch._dynamo.explain(plan.call)(*arrays)
        assert report.graph_count == 1 and report.graph_break_count == 0
    return plan, compiled


def _problem():
    d = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64)
    off = d.new_tensor([0.25, -0.5])
    a = d.diag() + off.diag(-1)
    b = d.new_tensor([1, -2, 3])
    return a, b, d, off


@pytest.mark.parametrize(
    "name", ["dense", "diagonal", "triangular", "block_diagonal", "stack", "woodbury", "kronecker"]
)
def test_compiled_direct_solve(name):
    a, b, d, off = _problem()
    if name == "dense":
        queries, exact = sx.solve(sx.dense(a), b), a
    elif name == "diagonal":
        queries, exact = sx.solve(sx.diag(d), b), d.diag()
    elif name == "triangular":
        queries, exact = sx.solve(sx.triangular(a), b), a
    elif name == "block_diagonal":
        operator = sx.block_diag(sx.diag(d), sx.triangular(a))
        b, exact = b.repeat(2), torch.block_diag(d.diag(), a)
        queries = sx.solve(operator, b)
    elif name == "stack":
        entries = torch.stack((a, 2 * a))
        b, exact = b.repeat(2), torch.block_diag(*entries)
        queries = sx.solve(sx.direct_sum(sx.dense, entries), b)
    elif name == "woodbury":
        u = off.new_tensor([[1.0], [-0.5], [0.25]])
        operator = sx.diag(d, sx.positive_definite) + sx.low_rank(u)
        queries, exact = sx.solve(operator, b), d.diag() + u @ u.T
    else:
        operator = sx.kron(sx.diag(d), sx.triangular(a))
        b, exact = b.repeat(3), torch.kron(d.diag(), a)
        queries = sx.solve(operator, b)
    limits = sx.Limits(form=1) if name == "woodbury" else sx.Limits()
    plan, ((value, status, _),) = _compiled_answers(queries, explain=name == "stack", limits=limits)
    assert status == sx.Status.OK
    torch.testing.assert_close(value, torch.linalg.solve(exact, b))
    if name == "woodbury":
        assert "woodbury" in plan.explain()


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_compiled_logdet_inverse_diagonal_and_seeded_sample(dtype):
    a, _, _, _ = _problem()
    a = a.to(getattr(torch, dtype))
    if a.is_complex():
        a[1, 0] += 0.5j
    matrix = a @ a.mH
    operator = sx.dense(matrix, sx.positive_definite)
    seed = torch.tensor(17)
    state = torch.get_rng_state()
    queries = sx.logdet(operator), sx.diagonal(sx.inv(operator)), sx.sample(operator, seed)
    _, ((logdet, status, _), (diagonal, diag_status, _), (sample, sample_status, _)) = (
        _compiled_answers(queries, explain=True)
    )
    assert status == diag_status == sample_status == sx.Status.OK
    torch.testing.assert_close(logdet, torch.linalg.slogdet(matrix).logabsdet)
    torch.testing.assert_close(diagonal, torch.linalg.inv(matrix).diagonal().to(diagonal.dtype))
    noise = torch.randn((len(a),), dtype=a.dtype, generator=torch.Generator().manual_seed(17))
    torch.testing.assert_close(sample, a @ noise)
    assert torch.equal(torch.get_rng_state(), state)


def test_compiled_sparse_spmv():
    _, b, d, _ = _problem()
    rows, cols = torch.tensor([0, 1, 0]), torch.tensor([1, 2, 1])
    query = sx.sparse(d, rows, cols, (3, 3)) @ b
    _, ((value, status, _),) = _compiled_answers(query)
    assert status == sx.Status.OK
    torch.testing.assert_close(value, b.new_tensor([-20, 15, 0]))


def test_compiled_sampling_uses_new_keys_without_recompiling():
    _, _, d, _ = _problem()
    seed = torch.tensor(17)
    query = sx.sample(sx.diag(d, sx.positive_definite), seed, count=2)
    plan = sx.plan(query)
    _, arrays = split(query)
    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(plan.call, backend=capture, fullgraph=True)
    first, _ = compiled(*arrays)
    rekeyed = tuple(seed + 1 if value is seed else value for value in arrays)
    second, _ = compiled(*rekeyed)
    eager, _ = plan.call(*rekeyed)
    torch.testing.assert_close(second, eager)
    assert not torch.equal(first[0][0], second[0][0])
    assert len(graphs) == 1


@pytest.mark.parametrize("name", ["cg", "gmres", "banded", "banded_spd", "toeplitz"])
def test_compiled_structured_and_iterative_solves(name):
    a, b, d, off = _problem()
    if name == "cg":
        matrix = a @ a.T
        method = sx.CG(rtol=1e-10, max_iterations=6, preconditioner=None)
        query = sx.solve(sx.dense(matrix, sx.positive_definite), b, method=method)
    elif name == "gmres":
        matrix = a
        method = sx.GMRES(rtol=1e-10, max_iterations=6, restart=3, preconditioner=None)
        query = sx.solve(
            sx.dense(matrix), torch.stack((b, torch.zeros_like(b)), dim=1), method=method
        )
        b = query.vector
    elif name == "banded":
        matrix = a + 2 * off.diag(1)
        operator = sx.banded((off, d, 2 * off), (-1, 0, 1))
        query = sx.solve(operator, b)
    elif name == "banded_spd":
        matrix = a + off.diag(1)
        operator = sx.banded((off, d, off), (-1, 0, 1), sx.positive_definite)
        query = sx.solve(operator, b)
    else:
        column = d.new_tensor([4, -0.5, 0.25])
        i = torch.arange(len(column))
        matrix = column[(i[:, None] - i).abs()]
        query = sx.solve(sx.toeplitz(column, sx.positive_definite), b)
    plan, ((value, status, _),) = _compiled_answers(query, explain=name == "cg")
    kernel = {
        "cg": "conjugate_gradient",
        "gmres": "gmres",
        "banded": "banded_lu",
        "banded_spd": "banded_cholesky",
        "toeplitz": "levinson",
    }[name]
    assert any(ins.op == kernel for ins in plan.program.body)
    assert (status == sx.Status.OK).all()
    torch.testing.assert_close(value, torch.linalg.solve(matrix, b), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("name", ["singular", "non_spd", "selection", "iteration_limit"])
def test_compiled_status_and_nan_on_failure(name):
    a, b, d, _ = _problem()
    if name == "singular":
        a[-1] = 0
        query = sx.solve(sx.dense(a), b)
        expected = sx.Status.UNRESOLVED
    elif name == "non_spd":
        query = sx.solve(sx.dense(-d.diag(), sx.positive_definite), b)
        expected = sx.Status.VIOLATED
    elif name == "selection":
        query = sx.select(torch.tensor([1, -1]), 3) @ b
        expected = sx.Status.VIOLATED
    else:
        method = sx.GMRES(max_iterations=0, preconditioner=None)
        query = sx.solve(sx.dense(a), b, method=method)
        expected = sx.Status.NOT_CONVERGED
    _, ((value, status, _),) = _compiled_answers(query)
    assert status == expected
    assert torch.isnan(value).all()


@pytest.mark.parametrize("name", ["diagonal", "positive_definite"])
def test_aot_compiled_rule_gradient_matches_dense(name):
    a, b, d, _ = _problem()
    b.requires_grad_()
    entries = d if name == "diagonal" else a @ a.T
    entries.requires_grad_()
    operator = sx.diag(entries) if name == "diagonal" else sx.dense(entries, sx.positive_definite)
    query = sx.solve(operator, b)
    plan = sx.plan(query)
    _, arrays = split(query)

    compiled = torch.compile(plan.call, backend="aot_eager", fullgraph=True)
    (((value, status, _),), _) = compiled(*arrays)
    eager = plan(query)
    matrix = entries.diag() if name == "diagonal" else entries
    expected = torch.autograd.grad(torch.linalg.solve(matrix, b).square().sum(), (entries, b))
    assert status == eager.status == sx.Status.OK
    torch.testing.assert_close(value, eager.value)
    torch.testing.assert_close(
        torch.autograd.grad(eager.value.square().sum(), (entries, b)), expected
    )
    torch.testing.assert_close(torch.autograd.grad(value.square().sum(), (entries, b)), expected)
