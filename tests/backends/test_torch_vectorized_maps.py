"""Vectorized maps and full-graph execution of preplanned Torch programs."""

import jax
import numpy as np
import pytest

import structax as stx
from structax.backends import by_name
from structax.planner.structure import separate_inputs

pytestmark = pytest.mark.torch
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
    query = stx.solve(stx.structures.mapped_direct_sum(stx.dense, matrices), rhs.flatten())
    plan = stx.plan(query)
    assert any(ins.op == "map" for ins in plan._program.body)
    answer = plan.results(query)
    dense = torch.linalg.solve(matrices, rhs)
    assert answer.status == stx.Status.OK
    torch.testing.assert_close(answer.value.reshape_as(rhs), dense)
    with jax.enable_x64():
        reference = stx.compute(
            stx.solve(
                stx.structures.mapped_direct_sum(stx.dense, matrices.detach().numpy()),
                rhs.flatten().numpy(),
            )
        )
    np.testing.assert_allclose(answer.value.detach(), reference, rtol=1e-5, atol=1e-6)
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
    assert statuses.shape == batch.shape[:2] and (statuses == stx.Status.OK).all()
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
    with pytest.warns(RuntimeWarning, match="executing sequentially"):
        y, statuses = mapped(piecewise, x, count=2)
    assert len(eager_inputs) == 2
    torch.testing.assert_close(y, x.new_tensor([[2.0], [9.0]]))
    assert (statuses == stx.Status.OK).all()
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


@pytest.mark.parametrize("column_loop", [False, True], ids=["indexed", "column_loop"])
def test_streamed_scalar_guard_visits_each_column_once(column_loop):
    mapped = by_name("torch").kernels["map"]
    attempts = []

    def guarded(x, *indices):
        attempts.append(x.shape)
        return x.square() if x > 0 else -x

    x = torch.tensor([-2.0, 3.0], requires_grad=True)
    arrays = (x,) if column_loop else (x, torch.arange(2))
    with pytest.warns(
        RuntimeWarning, match="needs scalar tensor operations; executing sequentially"
    ):
        y = mapped(guarded, *arrays, count=2, column_loop=column_loop)
    # The first vmap attempt fails at the guard, then each column runs once.
    probe, *calls = attempts
    assert probe == ()
    assert calls == [(), ()]
    torch.testing.assert_close(y, x.new_tensor([2.0, 9.0]))
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], x.new_tensor([-1.0, 6.0]))


def _compiled_answers(queries, *, explain=False, limits=stx.Limits()):
    plan = stx.plan(queries, limits=limits)
    _, arrays = separate_inputs(queries)
    # Construct queries and run the planner outside the tensor graph.
    eager, _ = plan._call(*arrays)
    compiled, _ = torch.compile(
        plan._call, backend="eager", fullgraph=True, isolate_recompiles=True
    )(*arrays)
    torch.testing.assert_close(compiled, eager, equal_nan=True)
    if explain:
        report = torch._dynamo.explain(plan._call)(*arrays)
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
        queries, exact = stx.solve(stx.dense(a), b), a
    elif name == "diagonal":
        queries, exact = stx.solve(stx.diag(d), b), d.diag()
    elif name == "triangular":
        queries, exact = stx.solve(stx.triangular(a), b), a
    elif name == "block_diagonal":
        operator = stx.block_diag(stx.diag(d), stx.triangular(a))
        b, exact = b.repeat(2), torch.block_diag(d.diag(), a)
        queries = stx.solve(operator, b)
    elif name == "stack":
        entries = torch.stack((a, 2 * a))
        b, exact = b.repeat(2), torch.block_diag(*entries)
        queries = stx.solve(stx.structures.mapped_direct_sum(stx.dense, entries), b)
    elif name == "woodbury":
        u = off.new_tensor([[1.0], [-0.5], [0.25]])
        operator = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
        queries, exact = stx.solve(operator, b), d.diag() + u @ u.T
    else:
        operator = stx.kron(stx.diag(d), stx.triangular(a))
        b, exact = b.repeat(3), torch.kron(d.diag(), a)
        queries = stx.solve(operator, b)
    limits = stx.Limits(max_dense_entries=1) if name == "woodbury" else stx.Limits()
    plan, ((value, status, _),) = _compiled_answers(queries, explain=name == "stack", limits=limits)
    assert status == stx.Status.OK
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
    operator = stx.dense(matrix, stx.positive_definite)
    seed = torch.tensor(17)
    state = torch.get_rng_state()
    queries = stx.logdet(operator), stx.diagonal(stx.inv(operator)), stx.sample(operator, seed)
    _, ((logdet, status, _), (diagonal, diag_status, _), (sample, sample_status, _)) = (
        _compiled_answers(queries, explain=True)
    )
    assert status == diag_status == sample_status == stx.Status.OK
    torch.testing.assert_close(logdet, torch.linalg.slogdet(matrix).logabsdet)
    torch.testing.assert_close(diagonal, torch.linalg.inv(matrix).diagonal().to(diagonal.dtype))
    noise = torch.randn((len(a),), dtype=a.dtype, generator=torch.Generator().manual_seed(17))
    torch.testing.assert_close(sample, a @ noise)
    assert torch.equal(torch.get_rng_state(), state)


def test_compiled_sparse_spmv():
    _, b, d, _ = _problem()
    rows, cols = torch.tensor([0, 1, 0]), torch.tensor([1, 2, 1])
    query = stx.sparse(d, rows, cols, (3, 3)) @ b
    _, ((value, status, _),) = _compiled_answers(query)
    assert status == stx.Status.OK
    torch.testing.assert_close(value, b.new_tensor([-20, 15, 0]))


def test_compiled_sampling_uses_new_keys_without_recompiling():
    _, _, d, _ = _problem()
    seed = torch.tensor(17)
    query = stx.sample(stx.diag(d, stx.positive_definite), seed, num_samples=2)
    plan = stx.plan(query)
    _, arrays = separate_inputs(query)
    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(plan._call, backend=capture, fullgraph=True, isolate_recompiles=True)
    first, _ = compiled(*arrays)
    rekeyed = tuple(seed + 1 if value is seed else value for value in arrays)
    second, _ = compiled(*rekeyed)
    eager, _ = plan._call(*rekeyed)
    torch.testing.assert_close(second, eager)
    assert not torch.equal(first[0][0], second[0][0])
    assert len(graphs) == 1


@pytest.mark.parametrize("name", ["cg", "gmres", "banded", "banded_spd", "toeplitz"])
def test_compiled_structured_and_iterative_solves(name):
    a, b, d, off = _problem()
    if name == "cg":
        matrix = a @ a.T
        method = stx.methods.CG(rtol=1e-10, max_iterations=6, preconditioner=None)
        query = stx.solve(stx.dense(matrix, stx.positive_definite), b, method=method)
    elif name == "gmres":
        matrix = a
        method = stx.methods.GMRES(rtol=1e-10, max_iterations=6, restart=3, preconditioner=None)
        query = stx.solve(
            stx.dense(matrix), torch.stack((b, torch.zeros_like(b)), dim=1), method=method
        )
        b = query.vector
    elif name == "banded":
        matrix = a + 2 * off.diag(1)
        operator = stx.banded((off, d, 2 * off), (-1, 0, 1))
        query = stx.solve(operator, b)
    elif name == "banded_spd":
        matrix = a + off.diag(1)
        operator = stx.banded((off, d, off), (-1, 0, 1), stx.positive_definite)
        query = stx.solve(operator, b)
    else:
        column = d.new_tensor([4, -0.5, 0.25])
        i = torch.arange(len(column))
        matrix = column[(i[:, None] - i).abs()]
        query = stx.solve(stx.toeplitz(column, stx.positive_definite), b)
    plan, ((value, status, _),) = _compiled_answers(query, explain=name == "cg")
    kernel = {
        "cg": "conjugate_gradient",
        "gmres": "gmres",
        "banded": "banded_lu",
        "banded_spd": "banded_cholesky",
        "toeplitz": "levinson",
    }[name]
    assert any(ins.op == kernel for ins in plan._program.body)
    assert (status == stx.Status.OK).all()
    torch.testing.assert_close(value, torch.linalg.solve(matrix, b), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("name", ["singular", "non_spd", "selection", "iteration_limit"])
def test_compiled_status_and_nan_on_failure(name):
    a, b, d, _ = _problem()
    if name == "singular":
        a[-1] = 0
        query = stx.solve(stx.dense(a), b)
        expected = stx.Status.UNRESOLVED
    elif name == "non_spd":
        query = stx.solve(stx.dense(-d.diag(), stx.positive_definite), b)
        expected = stx.Status.VIOLATED
    elif name == "selection":
        query = stx.selection(torch.tensor([1, -1]), 3) @ b
        expected = stx.Status.VIOLATED
    else:
        method = stx.methods.GMRES(max_iterations=0, preconditioner=None)
        query = stx.solve(stx.dense(a), b, method=method)
        expected = stx.Status.NOT_CONVERGED
    _, ((value, status, _),) = _compiled_answers(query)
    assert status == expected
    assert torch.isnan(value).all()


@pytest.mark.parametrize("name", ["diagonal", "positive_definite"])
def test_aot_compiled_rule_gradient_matches_dense(name):
    a, b, d, _ = _problem()
    b.requires_grad_()
    entries = d if name == "diagonal" else a @ a.T
    entries.requires_grad_()
    operator = (
        stx.diag(entries) if name == "diagonal" else stx.dense(entries, stx.positive_definite)
    )
    query = stx.solve(operator, b)
    plan = stx.plan(query)
    _, arrays = separate_inputs(query)

    compiled = torch.compile(
        plan._call, backend="aot_eager", fullgraph=True, isolate_recompiles=True
    )
    (((value, status, _),), _) = compiled(*arrays)
    eager = plan.results(query)
    matrix = entries.diag() if name == "diagonal" else entries
    expected = torch.autograd.grad(torch.linalg.solve(matrix, b).square().sum(), (entries, b))
    assert status == eager.status == stx.Status.OK
    torch.testing.assert_close(value, eager.value)
    torch.testing.assert_close(
        torch.autograd.grad(eager.value.square().sum(), (entries, b)), expected
    )
    torch.testing.assert_close(torch.autograd.grad(value.square().sum(), (entries, b)), expected)


def test_map_never_retries_a_region_error_that_looks_like_a_framework_message():
    calls = []

    def broken(x):
        calls.append(x.shape)
        raise RuntimeError("Batching rule not implemented by this application")

    with pytest.raises(RuntimeError, match="this application"):
        by_name("torch").kernels["map"](broken, torch.ones((3, 2)), count=3)
    assert calls == [(2,)]


@pytest.mark.parametrize("name", ("component_abs", "sum_squares", "imag"))
def test_parts_of_a_lazy_conjugate_batch(name):
    """The imaginary part of a conjugate view is a negative view, which vmap cannot batch."""
    x = torch.complex(torch.arange(6.0).reshape(2, 3), torch.arange(1.0, 7.0).reshape(2, 3))
    kernel = by_name("torch").kernels[name]
    actual = torch.func.vmap(lambda row: kernel(torch.conj(row)))(x)
    expected = torch.stack([kernel(torch.conj(row).resolve_conj()) for row in x])
    torch.testing.assert_close(actual, expected)
