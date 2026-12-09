"""Numerical witnesses for selected DAGs, contraction paths and checked answers."""

from dataclasses import replace
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_ok_value

import structax as stx
from structax import Limits, Status
from structax.algebra import Axis, Signature, TensorNetwork, TensorSpace, einsum
from structax.egraph import (
    DirectSumNode,
    EGraph,
    FactorizationNode,
    FunctionNode,
    InverseNode,
    LeafNode,
    NetworkNode,
    QueryNode,
    SumNode,
    add_network,
    execute,
    extract,
    make_runner,
    saturate,
)
from structax.egraph import _wire_execution as wire_execution

runtime = import_module("structax.egraph.execution")


def goals(g, a, *names, rhs=None):
    return tuple(g.add(QueryNode(q, (a, rhs) if q in ("solve", "apply") else (a,))) for q in names)


def rhs_slot(g, sig):
    return g.add(LeafNode(Signature(outputs=sig.outputs), "dense", "y"))


def plan(g, roots, form):
    saturate(g, stx.default_rules.network_rewrites)
    return extract(g, roots, Limits(max_dense_entries=form))


@pytest.fixture(scope="module")
def compound():
    rng = np.random.default_rng(513)
    n = 18
    u, v = (rng.normal(size=(2, n, 2)).astype("f") * 0.09 for _ in range(2))
    d = np.linspace(1.0, 2.0, n, dtype="f")
    y = rng.normal(size=n).astype("f")
    h = einsum("bir,bjr->ij", u, v)
    g = EGraph()
    low_rank = add_network(g, h)
    diagonal = g.add(
        LeafNode(h.signature, "diagonal", "d", {"properties": frozenset({stx.positive_definite})})
    )
    a = g.add(SumNode(h.signature, ((1, diagonal), (1, low_rank))))
    p = plan(g, goals(g, a, "solve", "slogdet", rhs=rhs_slot(g, h.signature)), n * 4)
    assert {"woodbury", "slogdet_lemma"} <= set(p.strategies.values())
    assert [i for i in p.shared_eclasses if p.strategies[i] == "lu"]

    def run(u1, v1, d1, y1):
        x, sd = execute(p, {id(u): u1, id(v): v1, "d": d1, "y": y1})
        return x, replace(sd, value=sd.value[1])

    return run, (u, v, d, y)


def reference(u, v, d, y):
    a = np.diag(d) + np.einsum("bir,bjr->ij", u, v)
    return np.linalg.solve(a, y), np.linalg.slogdet(a)[1]


def test_compound_shares_factorization_without_ambient_formation(compound, monkeypatch):
    run, args = compound
    u, v, d, y = args
    shapes = []
    contract = wire_execution._einsum

    def record_shape(*operands, **kwargs):
        value = contract(*operands, **kwargs)
        shapes.append(value.shape)
        return value

    monkeypatch.setattr(wire_execution, "_einsum", record_shape)
    with stx.use_backend("numpy"):
        answers = run(*args)
        for result, ref in zip(answers, reference(*args), strict=True):
            assert_ok_value(result, ref, rtol=2e-5, atol=2e-5)
        assert answers[0].diagnostics.backward_error < 1e-6

        matrix = stx.diag(d, stx.positive_definite) + stx.einsum("bir,bjr->ij", u, v)
        queries = stx.solve(matrix, y), stx.logabsdet(matrix)
        limits = stx.Limits(max_dense_entries=len(y) * 4)
        with stx.record_plans() as recording:
            actual = stx.compute(queries, limits=limits)
        for value, ref in zip(actual, reference(*args), strict=True):
            np.testing.assert_allclose(value, ref, rtol=2e-5, atol=2e-5)
        (plan,) = recording.plans
        assert [
            line.strip() for line in plan.explain().splitlines() if line.strip().startswith("lu")
        ] == ["lu [shared]"]
        assert plan.cost().factor.flops > 0
    assert shapes and max(np.prod(s) for s in shapes) <= len(y) * 4


def test_compound_jit_vmap_grad(compound):
    run, args = compound
    u, v, d, y = map(jnp.asarray, args)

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


def test_compound_torch_vmap(compound):
    torch = pytest.importorskip("torch")
    run, args = compound
    with stx.use_backend("torch"):
        u, v, d, y = map(torch.from_numpy, args)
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
    h = einsum("iji,jk->k|", a, TensorNetwork.from_diagonal(w).H)
    g = EGraph()
    net = add_network(g, h)
    copy = add_network(g, TensorNetwork.from_wire(Axis(3), outputs=2, inputs=1))
    roots = goals(g, net, "contract") + goals(g, copy, "contract")
    with stx.use_backend("numpy"):
        run = make_runner(g, roots, Limits(max_dense_entries=27))
        x, delta = run()
        assert_ok_value(x, np.einsum("iji,j->j", a, w.conj()), rtol=2e-5, atol=2e-5)
        i, j, k = np.indices((3, 3, 3))
        assert_ok_value(delta, (i == j) & (j == k), rtol=2e-5, atol=2e-5)
        assert_ok_value(run({id(w): 2 * w})[0], 2 * x.value, rtol=2e-5, atol=2e-5)


def test_inverse_after_upstream_contraction(monkeypatch):
    rng = np.random.default_rng(45)
    n, r, c = 9, 2, 4
    core, u, v, z = [rng.normal(size=s) for s in ((r, r, c), (n, r), (n, r), (c,))]
    h = einsum("abc,ia,jb->ijc", core, u, v)
    # The composite is a map from channels to spatial modes. Applying it to z
    # can consume the channel before forming either spatial output mode.
    t = h._recut((0, 1), (2,))
    d, e = [1 + rng.random(n) for _ in range(2)]
    g = EGraph()
    k = add_network(
        g, TensorNetwork.from_diagonal(d).tensor_product(TensorNetwork.from_diagonal(e))
    )
    inverse = g.add(InverseNode(g[k].signature, k))
    tensor = add_network(g, t)
    composite = g.add(
        NetworkNode(
            t.signature,
            1,
            ((0, 1, 2, 3), (2, 3, 4)),
            (False, False),
            (inverse, tensor),
            tuple(Axis(size) for size in (n, n, n, n, c)),
            (None,) * 5,
            (0, 1),
            (4,),
        )
    )
    y = add_network(g, TensorNetwork.from_array(z))
    p = plan(g, goals(g, composite, "apply", rhs=y), 0)
    assert p.strategies[g.find(inverse)] == "kronecker"
    assert p.contraction_trees[g.find(tensor)].action and p.peak_formation == 0
    assert max(t.peak for t in p.contraction_trees.values()) <= n * n
    shapes = []
    contract = wire_execution._einsum

    def record(*args):
        value = contract(*args)
        shapes.append(value.shape)
        return value

    monkeypatch.setattr(wire_execution, "_einsum", record)
    with stx.use_backend("numpy"):
        (result,) = execute(p, g.storage)
    tensor = np.einsum("abc,ia,jb->ijc", core, u, v)
    expected = np.linalg.solve(np.kron(np.diag(d), np.diag(e)), (tensor @ z).ravel()).reshape(
        (n, n)
    )
    assert_ok_value(result, expected, rtol=2e-5, atol=2e-5)
    assert shapes and max(np.prod(s) for s in shapes) <= n * n


def test_absorbed_tucker_modes():
    rng = np.random.default_rng(71)
    n, r = 10, 2
    u, v = [rng.normal(size=(n, r)) for _ in range(2)]
    core = rng.normal(size=(r, r))
    ds = [1 + rng.random(n) for _ in range(2)]
    g = EGraph()
    op = add_network(
        g, TensorNetwork.from_diagonal(ds[0]).tensor_product(TensorNetwork.from_diagonal(ds[1]))
    )
    b = add_network(g, einsum("ab,ia,jb->ij|", core, u, v))
    roots = goals(g, op, "solve", rhs=b)
    p = plan(g, roots, n * r)
    assert (
        extract(g, roots, Limits(max_dense_entries=n * r), verify_residuals=False).strategies[
            p.roots[0]
        ]
        == "tucker"
    )
    with stx.use_backend("numpy"):
        (x,) = execute(p, g.storage)
    assert_ok_value(x, (u @ core @ v.T) / (ds[0][:, None] * ds[1]), rtol=2e-5, atol=2e-5)
    assert x.diagnostics.backward_error < 1e-12


def test_disconnected_kronecker():
    a = np.array([[3.0, 1.0], [-0.5, 2.0]])
    b = np.array([[1.0, 0.1, 0], [0, 3.0, 0.2], [0, 0, -0.7]])
    h = einsum("ia,jb->ij|ab", a, b)
    g = EGraph()
    op = add_network(g, h)
    roots = goals(g, op, "solve", "slogdet", "eigenvalues", rhs=rhs_slot(g, h.signature))
    p = plan(g, roots, 9)
    assert {"kronecker", "kronecker_slogdet", "eigenvalue_products"} <= set(p.strategies.values())
    y = np.arange(6.0).reshape(2, 3)
    with stx.use_backend("numpy"):
        x, sd, ev = execute(p, g.storage | {"y": y})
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
    g = EGraph()
    for col in columns:
        col[0] += 2
    nodes = [
        add_network(g, TensorNetwork.from_array(stx.operators.Circulant(col))) for col in columns
    ]
    sig = g[nodes[0]].signature
    a = g.add(SumNode(sig, tuple((1, j) for j in nodes)))
    p = plan(g, goals(g, a, "solve", "slogdet", rhs=rhs_slot(g, sig)), 0)
    assert "basis_congruence" in p.strategies.values() and "diagonal sum" in p.strategies.values()
    y = rng.normal(size=9)
    with stx.use_backend("numpy"):
        x, ld = execute(p, g.storage | {"y": y})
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
    g = EGraph()
    op = add_network(g, h)
    if method == "cg":
        g.union(
            op,
            g.add(
                LeafNode(
                    h.signature,
                    "dense",
                    "promise",
                    {"properties": frozenset({stx.positive_definite})},
                )
            ),
        )
    rhs = rhs_slot(g, h.signature)
    query = g.add(QueryNode("solve", (op, rhs), method))
    p = plan(g, (query,), 0)
    assert p.contraction_trees[g.find(op)].action and p.peak_formation == 0
    y = rng.normal(size=6)
    with stx.use_backend("numpy"):
        (x,) = execute(p, g.storage | {"y": y})
    assert_ok_value(x, np.linalg.solve(a @ a.T, y), rtol=2e-5, atol=2e-5)
    assert x.diagnostics.iterations > 0 and x.diagnostics.backward_error < 1e-12


def test_checked_status_and_optional_residual(monkeypatch):
    sig = Signature(inputs=TensorSpace((Axis(2),)), outputs=TensorSpace((Axis(2),)))
    g = EGraph()
    a = g.add(LeafNode(sig, "dense", "a", {"properties": frozenset({stx.positive_definite})}))
    roots = goals(g, a, "solve", "logdet", rhs=rhs_slot(g, sig))
    p = plan(g, roots, 4)
    with stx.use_backend("numpy"):

        def solve(m, y, verify_residuals=True):
            return execute(
                p, {"a": np.array(m), "y": np.array(y)}, verify_residuals=verify_residuals
            )

        y = np.array([1e300, -1e300])
        x, _ = solve(np.eye(2), y)
        assert_ok_value(x, y, rtol=2e-5, atol=2e-5)
        assert x.diagnostics.backward_error == 0
        monkeypatch.setattr(
            runtime.checks, "backward_error", lambda *args: pytest.fail("residual ran")
        )
        x, _ = solve(np.eye(2), y, False)
        assert x.ok and np.isnan(x.diagnostics.backward_error)
        for m, status in (
            ([[1.0, 0.0], [0.0, -1.0]], Status.VIOLATED),
            ([[1.0, 0.0], [0.0, 0.0]], Status.VIOLATED),
            ([[np.nan, 0.0], [0.0, 1.0]], Status.UNRESOLVED),
        ):
            for result in solve(m, y, False):
                assert result.status == status and np.isnan(result.value).all()


@pytest.mark.parametrize("form", ["lu", "qr", "eigh", "cholesky", "schur"])
def test_explicit_decompositions(form):
    g = EGraph()
    dim = TensorSpace((Axis(3),))
    sig = Signature(inputs=dim, outputs=dim)
    op = g.add(LeafNode(sig, "dense", "a"))
    decomposed = g.add(FactorizationNode(sig, form, (op,)))
    roots = goals(g, decomposed, "solve", "logdet", rhs=rhs_slot(g, sig))
    a = np.array([[4.0, 0.3, 1.0], [0.3, 2.0, -0.5], [1.0, -0.5, 3.0]])
    y = np.array([2.0, 3.0, -2.0])
    p = extract(g, roots, Limits(max_dense_entries=9))
    assert form in p.strategies.values()
    with stx.use_backend("numpy"):
        x, ld = execute(p, {"a": a, "y": y})
    assert_ok_value(x, np.linalg.solve(a, y), rtol=2e-5, atol=2e-5)
    assert_ok_value(ld, np.linalg.slogdet(a)[1], rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("name,p", [("exp", None), ("sqrt", None), ("log", None), ("power", 1.25)])
def test_functions_on_defective_blocks(name, p):
    from scipy import linalg

    g = EGraph()
    dim = TensorSpace((Axis(2),))
    sig = Signature(inputs=dim, outputs=dim)
    a = g.add(LeafNode(sig, "dense", "a"))
    f = g.add(FunctionNode(sig, name, a, () if p is None else (p,)))
    total = TensorSpace((Axis(4),))
    block = g.add(DirectSumNode(Signature(inputs=total, outputs=total), (a, f)))
    roots = goals(g, block, "contract")
    m = np.array([[2.0, 1.0], [0.0, 2.0]])
    fn = {
        "exp": linalg.expm,
        "sqrt": linalg.sqrtm,
        "log": linalg.logm,
        "power": lambda x: linalg.fractional_matrix_power(x, p),
    }[name]
    with stx.use_backend("numpy"):
        (x,) = execute(extract(g, roots, Limits(max_dense_entries=16)), {"a": m})
    assert_ok_value(x, linalg.block_diag(m, fn(m)), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("product", [False, True])
def test_multi_axis_schur(product):
    g = EGraph()
    matrices = [
        np.array([[1.0, -0.3], [0.4, 2.0]]),
        np.array([[2.0, 0.7], [-0.2, 1.0]]),
        np.array([[3.0, 0.3], [0, 1.0]]),
    ]
    eye = TensorNetwork.from_wire(Axis(2))

    def kron(factors):
        return add_network(g, factors[0].tensor_product(factors[1]).tensor_product(factors[2]))

    factors = [einsum("ij->i|j", a) for a in matrices]
    identity = kron([eye] * 3)
    if product:
        terms = [(1.5, kron(factors))]
        reference = 1.5 * np.kron(matrices[0], np.kron(*matrices[1:]))
    else:
        terms = []
        reference = 0
        for i in range(3):
            axes = [eye] * 3
            axes[i] = factors[i]
            terms.append((1, kron(axes)))
            arrays = [np.eye(2)] * 3
            arrays[i] = matrices[i]
            reference = reference + np.kron(arrays[0], np.kron(*arrays[1:]))
    sig = g[identity].signature
    op = g.add(SumNode(sig, ((2, identity), *terms)))
    (root,) = goals(g, op, "solve", rhs=rhs_slot(g, sig))
    p = plan(g, root, 4)
    assert ("shifted_kronecker_schur" if product else "sylvester_schur") in p.strategies.values()
    y = np.arange(8.0).reshape(2, 2, 2)
    with stx.use_backend("numpy"):
        (x,) = execute(p, g.storage | {"y": y})
    assert_ok_value(
        x,
        np.linalg.solve(reference + 2 * np.eye(8), y.ravel()).reshape(y.shape),
        rtol=2e-5,
        atol=2e-5,
    )


def test_selected_pairwise_order(monkeypatch):
    rng = np.random.default_rng(42)
    a, b, c = [rng.normal(size=s) for s in ((12, 2), (2, 19), (19, 3))]
    h = einsum("ia,ab,bj->ij", a, b, c)
    g = EGraph()
    net = add_network(g, h)
    p = plan(g, goals(g, net, "contract"), 12 * 3)
    t = p.contraction_trees[g.find(net)]
    assert t.flops == 2 * 19 * 3 + 12 * 2 * 3
    products = []
    contract = wire_execution._einsum

    def record(values, labels, outputs):
        result = contract(values, labels, outputs)
        if len(values) > 1:
            assert len(values) == 2
            products.append(sorted(result.shape))
        return result

    monkeypatch.setattr(wire_execution, "_einsum", record)
    with stx.use_backend("numpy"):
        (answer,) = execute(p, g.storage)
    assert_ok_value(answer, a @ b @ c, rtol=2e-5, atol=2e-5)
    assert products == [[2, 3], [3, 12]]


def test_singular_unresolved_and_per_column_masking():
    space = TensorSpace((Axis(3),))
    sig = Signature(inputs=space, outputs=space)
    g = EGraph()
    a = g.add(LeafNode(sig, "dense", "a"))
    b = g.add(LeafNode(Signature(inputs=TensorSpace((Axis(2),)), outputs=space), "dense", "y"))
    roots = goals(g, a, "solve", "slogdet", rhs=b)
    p = plan(g, roots, 9)
    y = np.ones((3, 2))
    with stx.use_backend("numpy"), np.errstate(divide="ignore", invalid="ignore"):
        x, ld = execute(p, {"a": np.diag([1.0, 2.0, 0.0]), "y": y})
        for result in (x, ld):
            assert (result.status == Status.UNRESOLVED).all() and np.isnan(result.value).all()
        y[:, 1] = np.nan
        x, ld = execute(p, {"a": np.eye(3), "y": y})
        np.testing.assert_array_equal(x.status, [Status.OK, Status.UNRESOLVED])
        np.testing.assert_allclose(x.value[:, 0], y[:, 0])
        assert np.isnan(x.value[:, 1]).all() and ld.ok


def test_power_semisimple_zero_and_function_domain():
    dim = TensorSpace((Axis(2),))
    sig = Signature(inputs=dim, outputs=dim)
    g = EGraph()
    a = g.add(LeafNode(sig, "dense", "a"))
    f = g.add(FunctionNode(sig, "power", a, (0.25,)))
    p = extract(g, f, Limits(max_dense_entries=4))
    with stx.use_backend("numpy"):
        (x,) = execute(p, {"a": np.array([[16.0, 2.0], [0.0, 0.0]])})
        assert_ok_value(x, [[2.0, 0.25], [0.0, 0.0]], rtol=2e-5, atol=2e-5)
        (x,) = execute(p, {"a": np.diag([-1.0, 1.0])})
        assert x.status == Status.VIOLATED and np.isnan(x.value).all()


def test_inverse_diagonal_and_keyed_sampling():
    dim = TensorSpace((Axis(3),))
    sig = Signature(inputs=dim, outputs=dim)
    g = EGraph()
    a = g.add(LeafNode(sig, "dense", "a", {"properties": frozenset({stx.positive_definite})}))
    key = g.add(LeafNode(Signature(), "dense", "seed"))
    inv = g.add(InverseNode(sig, a))
    s = g.add(QueryNode("sample", (a, key)))
    p = plan(g, (*goals(g, inv, "diagonal"), s), 9)
    m = np.diag([1.0, 2.0, 3.0])
    with stx.use_backend("numpy"):
        invd, draw = execute(p, {"a": m, "seed": np.array(4)})
    assert_ok_value(invd, 1 / m.diagonal(), rtol=2e-5, atol=2e-5)
    assert_ok_value(
        draw, np.linalg.cholesky(m) @ np.random.default_rng(4).normal(size=3), rtol=2e-5, atol=2e-5
    )


def test_permuted_kronecker_components():
    rng = np.random.default_rng(82)
    a = np.eye(4) + rng.normal(size=(4, 4)) * 0.1
    b = np.diag([1.0, 2.0, 3.0])
    h = einsum("ikac,jb->ijk|abc", a.reshape(2, 2, 2, 2), b)
    g = EGraph()
    op = add_network(g, h)
    p = plan(g, goals(g, op, "solve", rhs=rhs_slot(g, h.signature)), 16)
    assert "permuted_kronecker" in p.strategies.values()
    y = rng.normal(size=(2, 3, 2))
    mat = np.einsum("ikac,jb->ijkabc", a.reshape(2, 2, 2, 2), b).reshape(12, 12)
    with stx.use_backend("numpy"):
        (x,) = execute(p, g.storage | {"y": y})
    assert_ok_value(x, np.linalg.solve(mat, y.ravel()).reshape(y.shape), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("check", (False, True))
def test_direct_egraph_cancellation_preserves_factor_status(check):
    with stx.use_backend("numpy"):
        d = stx.diag(np.array([2.0, 3.0]))
        op = TensorNetwork.from_array(stx.operators.Factored(d, d, np.int32(stx.Status.VIOLATED)))
        graph = EGraph()
        source = add_network(graph, op)
        zero = graph.add(SumNode(op.signature, ((1, source), (-1, source))))
        root = graph.add(QueryNode("contract", (zero,)))
        (result,) = make_runner(graph, root, verify_residuals=check)()
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(result.value).all()
