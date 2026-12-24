"""Numerical witnesses for selected DAGs, contraction paths and checked answers."""

from functools import reduce
from math import prod
from operator import add

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_ok_value

import structax as stx
from structax import Limits, Status
from structax.algebra import Axis, TensorNetwork, einsum
from structax.backends import by_name
from structax.ir import ask
from structax.operators import Dense
from structax.queries import TensorEntries
from structax.rules import Rules, reduction
from structax.rules import forms as factored_forms


@pytest.fixture(scope="module")
def compound():
    rng = np.random.default_rng(513)
    n = 18
    u, v = (rng.normal(size=(2, n, 2)).astype("f") * 0.09 for _ in range(2))
    d = np.linspace(1.0, 2.0, n, dtype="f")
    y = rng.normal(size=n).astype("f")
    return u, v, d, y


def compound_queries(u, v, d, y):
    matrix = stx.diag(d, stx.positive_definite) + einsum("bir,bjr->i|j", u, v)
    return stx.solve(matrix, y), stx.logabsdet(matrix)


def compound_plan(args):
    return stx.plan(compound_queries(*args), limits=Limits(max_dense_entries=len(args[-1]) * 4))


def reference(u, v, d, y):
    a = np.diag(d) + np.einsum("bir,bjr->ij", u, v)
    return np.linalg.solve(a, y), np.linalg.slogdet(a)[1]


def test_compound_shares_factorization_without_ambient_formation(compound, monkeypatch):
    shapes = []
    kernels = by_name("numpy").kernels
    contract = kernels["einsum"]

    def record_shape(*operands, **kwargs):
        value = contract(*operands, **kwargs)
        shapes.append(value.shape)
        return value

    monkeypatch.setattr(by_name("numpy"), "kernels", {**kernels, "einsum": record_shape})
    n = len(compound[-1])
    with stx.use_backend("numpy"):
        queries = compound_queries(*compound)
        with stx.api.record_plans() as recording:
            answers = stx.results(queries, limits=Limits(max_dense_entries=n * 4))
        for result, ref in zip(answers, reference(*compound), strict=True):
            assert_ok_value(result, ref, rtol=2e-5, atol=2e-5)
        assert answers[0].diagnostics.backward_error < 1e-6
        (plan,) = recording.plans
        assert [ins.inputs[0].shape for ins in plan._program.body if ins.op == "lu"] == [(4, 4)]
        assert "woodbury" in plan.explain(brief=True).lower()
        assert plan.cost().factor.flops > 0
    assert shapes and max(map(prod, shapes)) <= n * 4


def test_compound_jit_vmap_grad(compound):
    args = compound
    u, v, d, y = map(jnp.asarray, args)
    plan = compound_plan((u, v, d, y))

    def run(u, v, d, y):
        return plan.results(compound_queries(u, v, d, y))

    def equations(graph):
        for eqn in graph.eqns:
            yield eqn
            for subgraph in eqn.params.values():
                if hasattr(subgraph, "eqns"):
                    yield from equations(subgraph)

    program = tuple(equations(jax.make_jaxpr(run)(u, v, d, y)))
    assert [eqn.invars[0].aval.shape for eqn in program if eqn.primitive.name == "lu"] == [(4, 4)]
    assert all(var.aval.shape != (len(y), len(y)) for eqn in program for var in eqn.outvars)
    batched = jax.jit(jax.vmap(run, in_axes=(0, None, None, 0)))(
        jnp.stack((u, 2 * u)), v, d, jnp.stack((y, -y))
    )
    references = [reference(*args), reference(2 * args[0], args[1], args[2], -args[3])]
    for result, refs in zip(batched, zip(*references, strict=True), strict=True):
        assert_ok_value(result, np.stack(refs), rtol=2e-5, atol=2e-5)

    def objective(t):
        x, log = run(t, v, d, y)
        return jnp.sum(x.value) + log.value

    def dense(t):
        a = jnp.diag(d) + jnp.einsum("bir,bjr->ij", t, v)
        return jnp.linalg.solve(a, y).sum() + jnp.linalg.slogdet(a)[1]

    np.testing.assert_allclose(
        jax.jit(jax.grad(objective))(u), jax.jit(jax.grad(dense))(u), rtol=2e-5, atol=2e-6
    )


@pytest.mark.torch
def test_compound_torch_vmap(compound):
    torch = pytest.importorskip("torch")
    args = compound
    with stx.use_backend("torch"):
        u, v, d, y = map(torch.from_numpy, args)
        plan = compound_plan((u, v, d, y))

        def run(u, v, d, y):
            return plan.results(compound_queries(u, v, d, y))

        results = torch.vmap(run, in_dims=(0, None, None, 0))(
            torch.stack((u, 2 * u)), v, d, torch.stack((y, -y))
        )
        refs = [reference(*args), reference(2 * args[0], args[1], args[2], -args[3])]
        for result, expected in zip(results, zip(*refs, strict=True), strict=True):
            assert_ok_value(result, np.stack(expected), rtol=2e-5, atol=2e-5)


def test_weighted_wires_reduction_trace_and_order():
    rng = np.random.default_rng(441)
    a = rng.normal(size=(3, 4, 3))
    w = np.arange(4.0) + 1j
    copy = TensorNetwork.from_wire(Axis(3), outputs=2, inputs=1)

    def queries(weights):
        reduced = einsum("iji,jk->k|", a, TensorNetwork.from_diagonal(weights).H)
        return TensorEntries(operator=reduced), TensorEntries(operator=copy)

    with stx.use_backend("numpy"):
        plan = stx.plan(queries(w), limits=Limits(max_dense_entries=27))
        x, delta = plan.results(queries(w))
        assert_ok_value(x, np.einsum("iji,j->j", a, w.conj()), rtol=2e-5, atol=2e-5)
        i, j, k = np.indices((3, 3, 3))
        assert_ok_value(delta, (i == j) & (j == k), rtol=2e-5, atol=2e-5)
        assert_ok_value(plan.results(queries(2 * w))[0], 2 * x.value, rtol=2e-5, atol=2e-5)


def test_inverse_after_upstream_contraction():
    rng = np.random.default_rng(45)
    n, r, c = 9, 2, 4
    core, u, v, z = [rng.normal(size=s) for s in ((r, r, c), (n, r), (n, r), (c,))]
    tensor = einsum("abc,ia,jb->ij|c", core, u, v)
    d, e = [1 + rng.random(n) for _ in range(2)]
    diagonals = TensorNetwork.from_diagonal(d).tensor_product(TensorNetwork.from_diagonal(e))
    inverse = TensorNetwork.from_array(stx.inv(diagonals), signature=diagonals.signature)
    query = stx.apply(inverse @ tensor, z)
    with stx.use_backend("numpy"):
        plan = stx.plan(query, limits=Limits(max_dense_entries=0))
        result = plan.results(query)

    expected = np.linalg.solve(
        np.kron(np.diag(d), np.diag(e)), np.einsum("abc,ia,jb,c->ij", core, u, v, z).ravel()
    ).reshape(n, n)
    assert_ok_value(result, expected.ravel(), rtol=2e-5, atol=2e-5)
    assert max(prod(out.shape) for ins in plan._program.body for out in ins.outputs) <= n * n


def test_absorbed_tucker_modes():
    rng = np.random.default_rng(71)
    n, r = 10, 2
    u, v = [rng.normal(size=(n, r)) for _ in range(2)]
    core = rng.normal(size=(r, r))
    d, e = [1 + rng.random(n) for _ in range(2)]

    def solve(d, e, core, u, v):
        op = TensorNetwork.from_diagonal(d).tensor_product(TensorNetwork.from_diagonal(e))
        return stx.solve(op, einsum("ab,ia,jb->ij|", core, u, v))

    def dense(d, e, core, u, v):
        return (u @ core @ v.T) / (d[:, None] * e)

    args = d, e, core, u, v
    query = solve(*args)
    limits = Limits(max_dense_entries=n * r)
    with stx.use_backend("numpy"):
        plan = stx.plan(query, limits=limits, verify_residuals=False)
        assert "apply_tucker_rhs" in plan.explain(brief=True)
        checked = stx.plan(query, limits=limits)
        assert "apply_tucker_rhs" in checked.explain(brief=True)
        assert max(prod(out.shape) for ins in checked._program.body for out in ins.outputs) <= n**2
        x = checked.results(query)
    assert_ok_value(x, dense(*args), rtol=2e-5, atol=2e-5)
    assert x.diagnostics.backward_error < 1e-12

    with stx.use_backend("jax"):
        points = tuple(map(jnp.asarray, args))
        plan = stx.plan(solve(*points), limits=limits)

        def compiled(*inputs):
            return plan(solve(*inputs))

        directions = tuple(jnp.ones_like(point) for point in points)
        _, tangent = jax.jvp(compiled, points, directions)
        _, expected_tangent = jax.jvp(dense, points, directions)
        np.testing.assert_allclose(tangent, expected_tangent, rtol=2e-5, atol=2e-5)

        seed = jnp.ones((n, n), dtype=points[0].dtype)
        _, pullback = jax.vjp(compiled, *points)
        _, expected_pullback = jax.vjp(dense, *points)
        for cotangent, expected in zip(pullback(seed), expected_pullback(seed), strict=True):
            np.testing.assert_allclose(cotangent, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("unseeded_nan_column", [False, True])
def test_rectangular_tucker_apply_pullback(unseeded_nan_column):
    rng = np.random.default_rng(13)
    m, p, n, q, rank, columns = 2, 3, 10, 12, 2, 2

    def sample(shape):
        return jnp.asarray(
            rng.normal(size=shape) + 1j * rng.normal(size=shape), dtype=jnp.complex64
        )

    def query(a, b, core, u, v):
        return stx.apply(
            einsum("pi,qj->pq|ij", a, b),
            einsum("abc,ia,jb->ij|c", core, u, v),
        )

    def dense(a, b, core, u, v):
        rhs = jnp.einsum("abc,ia,jb->ijc", core, u, v).reshape((n * q, columns))
        return (jnp.kron(a, b) @ rhs).reshape((m, p, columns))

    args = tuple(
        sample(shape) for shape in ((m, n), (p, q), (rank, rank, columns), (n, rank), (q, rank))
    )
    seed = sample((m, p, columns))
    points = args
    if unseeded_nan_column:
        a, b, core, u, v = args
        points = a, b, core.at[..., 1].set(jnp.nan), u, v
        seed = seed.at[..., 1].set(0)
    # Each stored factor and the output fit, while the full RHS needs 240 entries.
    limits = Limits(max_dense_entries=p * q, max_column_loops=0)
    with stx.use_backend("jax"):
        plan = stx.plan(query(*points), limits=limits)
        assert "apply_tucker_rhs" in plan.explain(brief=True)

        def compiled(*inputs):
            return plan(query(*inputs))

        actual, pullback = jax.vjp(compiled, *points)
        expected, dense_pullback = jax.vjp(dense, *args)
        if unseeded_nan_column:
            assert np.isnan(actual[..., 1]).all()
            actual, expected = actual[..., 0], expected[..., 0]
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
        for cotangent, reference in zip(pullback(seed), dense_pullback(seed), strict=True):
            np.testing.assert_allclose(cotangent, reference, rtol=2e-5, atol=2e-5)
        program = plan._reverse.scalar_program
        assert max(prod(out.shape) for ins in program.body for out in ins.outputs) <= p * q


def test_disconnected_kronecker():
    a = np.array([[3.0, 1.0], [-0.5, 2.0]])
    b = np.array([[1.0, 0.1, 0], [0, 3.0, 0.2], [0, 0, -0.7]])
    h = einsum("ia,jb->ij|ab", a, b)
    y = np.arange(6.0).reshape(2, 3)
    queries = stx.solve(h, y), stx.slogdet(h), stx.eigvals(h)
    with stx.use_backend("numpy"):
        plan = stx.plan(queries, limits=Limits(max_dense_entries=9))
        explanation = plan.explain(brief=True)
        assert "apply_kron" in explanation
        assert "eigvals_kronecker" in explanation
        assert max(prod(out.shape) for ins in plan._program.body for out in ins.outputs) <= 9
        x, sd, ev = plan.results(queries)
    k = np.kron(a, b)
    assert_ok_value(x, np.linalg.solve(k, y.ravel()).reshape(y.shape), rtol=2e-5, atol=2e-5)
    sign, log = np.linalg.slogdet(k)
    assert_ok_value(sd, (sign, log), rtol=2e-5, atol=2e-5)
    assert ev.ok
    np.testing.assert_allclose(
        np.sort_complex(ev.value.ravel()), np.sort_complex(np.linalg.eigvals(k))
    )


def test_shared_fourier_basis():
    rng = np.random.default_rng(9)
    columns = [rng.normal(size=9) * 0.1 for _ in range(2)]
    for col in columns:
        col[0] += 2
    op = reduce(add, (TensorNetwork.from_array(stx.circulant(col)) for col in columns))
    y = rng.normal(size=9)
    queries = stx.solve(op, y), stx.slogdet(op)
    with stx.use_backend("numpy"):
        plan = stx.plan(queries, limits=Limits(max_dense_entries=0))
        assert any(ins.op == "fft" for ins in plan._program.body)
        assert all(out.shape != (9, 9) for ins in plan._program.body for out in ins.outputs)
        x, ld = plan.results(queries)
    col = sum(columns)
    matrix = np.stack([np.roll(col, j) for j in range(9)], axis=1)
    assert_ok_value(x, np.linalg.solve(matrix, y), rtol=2e-5, atol=2e-5)
    assert_ok_value(ld, np.linalg.slogdet(matrix), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("method", ["cg", "gmres"])
def test_matrix_free_iterative(method):
    rng = np.random.default_rng(10)
    a = np.eye(6) + 0.07 * rng.normal(size=(6, 6))
    # Conjugate transpose supplies the positive operator for CG.
    if method == "cg":
        a = np.eye(6) + np.diag(rng.normal(size=5) * 0.07, -1)
        factor = TensorNetwork.from_array(
            stx.operators.Banded((a.diagonal(-1), a.diagonal()), (-1, 0))
        )
        h = factor @ TensorNetwork.from_array(
            stx.operators.Banded((a.diagonal(), a.diagonal(-1)), (0, 1))
        )
    else:
        h = einsum("ia,aj->ij", a, a.T.copy())
    if method == "cg":
        h = stx.assume(h, stx.positive_definite)
    y = rng.normal(size=6)
    algorithm = stx.methods.CG(rtol=1e-13) if method == "cg" else stx.methods.GMRES(rtol=1e-13)
    query = stx.solve(h, y, method=algorithm)
    with stx.use_backend("numpy"):
        plan = stx.plan(query, limits=Limits(max_dense_entries=0))
        assert type(algorithm) in plan.methods
        x = plan.results(query)
    assert_ok_value(x, np.linalg.solve(a @ a.T, y), rtol=2e-5, atol=2e-5)
    assert x.diagnostics.iterations > 0 and x.diagnostics.backward_error < 1e-12


@pytest.mark.parametrize("tensor", (False, True), ids=("dense", "network"))
def test_checked_status_and_optional_residual(tensor):
    def queries(matrix, rhs):
        entries = np.asarray(matrix)
        a = einsum("ij->i|j", entries) if tensor else stx.dense(entries)
        a = stx.assume(a, stx.positive_definite)
        return stx.solve(a, rhs), stx.logdet(a)

    y = np.array([1e300, -1e300])
    good = queries(np.eye(2), y)
    with stx.use_backend("numpy"):
        checked = stx.plan(good)
        unchecked = stx.plan(good, verify_residuals=False)
        for plan in (checked, unchecked):
            assert [ins.op for ins in plan._program.body if ins.op in {"cholesky", "lu"}] == [
                "cholesky"
            ]
        x, _ = checked.results(good)
        assert_ok_value(x, y, rtol=2e-5, atol=2e-5)
        assert x.diagnostics.backward_error == 0
        assert checked.cost().checks.flops > unchecked.cost().checks.flops
        x, _ = unchecked.results(good)
        assert x.ok and np.isnan(x.diagnostics.backward_error)
        for m, status in (
            ([[1.0, 0.0], [0.0, -1.0]], Status.VIOLATED),
            ([[1.0, 0.0], [0.0, 0.0]], Status.VIOLATED),
            ([[np.nan, 0.0], [0.0, 1.0]], Status.UNRESOLVED),
            ([[1.0, np.inf], [0.0, 1.0]], Status.UNRESOLVED),
        ):
            for result in unchecked.results(queries(m, y)):
                assert result.status == status and np.isnan(result.value).all()


@pytest.mark.parametrize("form", ["lu", "qr", "eigh", "cholesky", "schur"])
def test_explicit_decompositions(form):
    from structax.families.dense import cholesky, eigh, lu, qr
    from structax.generic.protocols import contract_operator
    from structax.generic.schur import schur_factorization

    decompositions = {
        "lu": (lu, factored_forms.solvable, stx.properties.full_column_rank),
        "qr": (qr, factored_forms.isometric, stx.properties.full_column_rank),
        "eigh": (eigh, factored_forms.eigen, stx.positive_definite),
        "cholesky": (cholesky, factored_forms.sqrt_factor, stx.positive_definite),
        "schur": (schur_factorization, factored_forms.schur, stx.properties.full_column_rank),
    }
    chosen, shape, promise = decompositions[form]

    @reduction(TensorEntries, forms=lambda a: (factored_forms.FormRequest(a, shape),))
    def contract_from_form(a: Dense, forms):
        return ask(stx.linalg.dense_entries(forms[0]))

    competing = {rule for rule, _, _ in decompositions.values() if rule is not chosen}
    rules = Rules(
        tuple(
            rule
            for rule in stx.api.default_rules.rules
            if rule not in competing and rule is not contract_operator
        )
    )
    rules = rules.extend(contract_from_form)
    a = np.array([[4.0, 0.3, 1.0], [0.3, 2.0, -0.5], [1.0, -0.5, 3.0]])
    y = np.array([2.0, 3.0, -2.0])
    limits = Limits(max_dense_entries=9)
    with stx.use_backend("numpy"):
        with stx.api.record_plans() as recording:
            saved = stx.factor(
                stx.dense(a, promise),
                for_queries=lambda op: TensorEntries(operator=op),
                rules=rules,
                limits=limits,
            )
        (plan,) = recording.plans
        assert chosen in plan.rules_used
        x, ld = stx.results((stx.solve(saved, y), stx.slogdet(saved)), limits=limits)
    assert_ok_value(x, np.linalg.solve(a, y), rtol=2e-5, atol=2e-5)
    assert_ok_value(ld, np.linalg.slogdet(a), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("name,p", [("exp", None), ("sqrt", None), ("log", None), ("power", 1.25)])
def test_functions_on_defective_blocks(name, p):
    from scipy import linalg

    m = np.array([[2.0, 1.0], [0.0, 2.0]])
    a = stx.dense(m)
    f = {
        "exp": stx.expm,
        "sqrt": stx.linalg.sqrtm,
        "log": stx.linalg.logm,
        "power": lambda x: stx.linalg.fractional_matrix_power(x, p),
    }[name]
    query = stx.linalg.dense_entries(stx.block_diag(a, f(a)))
    fn = {
        "exp": linalg.expm,
        "sqrt": linalg.sqrtm,
        "log": linalg.logm,
        "power": lambda x: linalg.fractional_matrix_power(x, p),
    }[name]
    with stx.use_backend("numpy"):
        x = stx.results(query, limits=Limits(max_dense_entries=16))
    assert_ok_value(x, linalg.block_diag(m, fn(m)), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("product", [False, True])
def test_multi_axis_schur(product):
    matrices = [
        np.array([[1.0, -0.3], [0.4, 2.0]]),
        np.array([[2.0, 0.7], [-0.2, 1.0]]),
        np.array([[3.0, 0.3], [0, 1.0]]),
    ]
    factors = [stx.dense(a) for a in matrices]
    if product:
        op = 1.5 * stx.kron(*factors) + 2 * stx.identity(8)
        reference = 1.5 * np.kron(matrices[0], np.kron(*matrices[1:]))
    else:
        first = stx.dense(matrices[0] + 2 * np.eye(2))
        op = stx.kron_sum(first, *factors[1:])
        reference = np.zeros((8, 8))
        for i in range(3):
            a, b, c = [matrices[j] if j == i else np.eye(2) for j in range(3)]
            reference += np.kron(a, np.kron(b, c))
    y = np.arange(8.0)
    query = stx.solve(op, y)
    with stx.use_backend("numpy"):
        plan = stx.plan(query, limits=Limits(max_dense_entries=4))
        assert "schur" in plan.explain(brief=True).lower()
        x = plan.results(query)
    assert_ok_value(
        x,
        np.linalg.solve(reference + 2 * np.eye(8), y.ravel()).reshape(y.shape),
        rtol=2e-5,
        atol=2e-5,
    )


def test_selected_pairwise_order(monkeypatch):
    rng = np.random.default_rng(42)
    a, b, c = [rng.normal(size=s) for s in ((12, 2), (2, 19), (19, 3))]
    query = TensorEntries(operator=einsum("ia,ab,bj->i|j", a, b, c))
    products = []
    kernels = by_name("numpy").kernels
    contract = kernels["einsum"]

    def record(*values, **kwargs):
        result = contract(*values, **kwargs)
        if len(values) > 1:
            assert len(values) == 2
            products.append(sorted(result.shape))
        return result

    monkeypatch.setattr(by_name("numpy"), "kernels", {**kernels, "einsum": record})
    with stx.use_backend("numpy"):
        plan = stx.plan(query, limits=Limits(max_dense_entries=12 * 3))
        binary = [ins for ins in plan._program.body if ins.op == "einsum" and len(ins.inputs) == 2]
        assert sum(ins.work.flops for ins in binary) == 2 * 19 * 3 + 12 * 2 * 3
        answer = plan.results(query)
    assert_ok_value(answer, a @ b @ c, rtol=2e-5, atol=2e-5)
    assert products == [[2, 3], [3, 12]]


def test_singular_unresolved_and_per_column_masking():
    def queries(matrix, y):
        a = stx.dense(matrix)
        return stx.solve(a, y), stx.slogdet(a)

    y = np.ones((3, 2))
    singular = queries(np.diag([1.0, 2.0, 0.0]), y)
    with stx.use_backend("numpy"), np.errstate(divide="ignore", invalid="ignore"):
        plan = stx.plan(singular, limits=Limits(max_dense_entries=9))
        for result in plan.results(singular):
            assert (result.status == Status.UNRESOLVED).all()
            assert all(np.isnan(value).all() for value in jax.tree.leaves(result.value))
        y[:, 1] = np.nan
        x, ld = plan.results(queries(np.eye(3), y))
        np.testing.assert_array_equal(x.status, [Status.OK, Status.UNRESOLVED])
        np.testing.assert_allclose(x.value[:, 0], y[:, 0])
        assert np.isnan(x.value[:, 1]).all() and ld.ok


def test_power_semisimple_zero_and_function_domain():
    def query(matrix):
        return stx.linalg.dense_entries(stx.linalg.fractional_matrix_power(stx.dense(matrix), 0.25))

    with stx.use_backend("numpy"):
        good = query(np.array([[16.0, 2.0], [0.0, 0.0]]))
        plan = stx.plan(good, limits=Limits(max_dense_entries=4))
        assert_ok_value(plan.results(good), [[2.0, 0.25], [0.0, 0.0]], rtol=2e-5, atol=2e-5)
        x = plan.results(query(np.diag([-1.0, 1.0])))
        assert x.status == Status.VIOLATED and np.isnan(x.value).all()


def test_inverse_diagonal_and_keyed_sampling():
    m = np.diag([1.0, 2.0, 3.0])
    a = stx.dense(m, stx.positive_definite)
    queries = stx.diagonal(stx.inv(a)), stx.sample(a, np.array(4))
    with stx.use_backend("numpy"):
        invd, draw = stx.results(queries, limits=Limits(max_dense_entries=9))
    assert_ok_value(invd, 1 / m.diagonal(), rtol=2e-5, atol=2e-5)
    assert_ok_value(
        draw, np.linalg.cholesky(m) @ np.random.default_rng(4).normal(size=3), rtol=2e-5, atol=2e-5
    )


def test_permuted_kronecker_components():
    rng = np.random.default_rng(82)
    a = np.eye(4) + rng.normal(size=(4, 4)) * 0.1
    b = np.diag([1.0, 2.0, 3.0])
    h = einsum("ikac,jb->ijk|abc", a.reshape(2, 2, 2, 2), b)
    y = rng.normal(size=(2, 3, 2))
    mat = np.einsum("ikac,jb->ijkabc", a.reshape(2, 2, 2, 2), b).reshape(12, 12)
    query = stx.solve(h, y)
    with stx.use_backend("numpy"):
        plan = stx.plan(query, limits=Limits(max_dense_entries=16))
        assert any(rule.name == "disconnected_kronecker" for rule in plan.rules_used)
        x = plan.results(query)
    assert_ok_value(x, np.linalg.solve(mat, y.ravel()).reshape(y.shape), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("check", (False, True))
def test_cancelled_network_preserves_factor_status(check):
    with stx.use_backend("numpy"):
        d = stx.diag(np.array([2.0, 3.0]))
        op = TensorNetwork.from_array(stx.operators.Factored(d, d, np.int32(stx.Status.VIOLATED)))
        result = stx.results(
            TensorEntries(operator=op - op),
            limits=Limits(max_dense_entries=4),
            verify_residuals=check,
        )
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(result.value).all()
