"""Exact hierarchical matrices, direct factors and their transformations."""

from dataclasses import replace
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax import kernels
from structax.structures.hierarchical import HSSULV, HODLRFactor, hodlr, hss
from structax.structures.hierarchical import rules as hierarchical_rules

LIMITS = sx.Limits(form=0)
RULES = sx.rules.default_rules.extend(
    *(rule for rule in hierarchical_rules if rule not in sx.rules.default_rules.rules)
)
ORIENTATIONS = (
    (lambda a: a, lambda a: a),
    (lambda a: a.T, lambda a: a.T),
    (lambda a: a.H, lambda a: a.conj().T),
    (lambda a: a.conj(), lambda a: a.conj()),
)

pytestmark = pytest.mark.usefixtures("double_precision")


@pytest.fixture
def double_precision():
    with jax.enable_x64():
        yield


@pytest.fixture(autouse=True)
def solvable_shapes(monkeypatch):
    # Standalone extension tests use the same whitelist entries as the Wave Gate.
    if all(rule in sx.rules.default_rules.rules for rule in hierarchical_rules):
        return
    shapes = sx.rules.shapes
    original = shapes._solvable

    def solvable(a):
        return (a,) if isinstance(a, (HODLRFactor, HSSULV)) else original(a)

    monkeypatch.setattr(shapes, "_solvable", solvable)
    monkeypatch.setattr(shapes, "solvable", replace(shapes.solvable, parts=solvable))


def random_array(rng, shape, dtype):
    x = rng.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=shape)
    return x.astype(dtype) / 8


def make_hodlr(levels, dtype, *, general=False, nonuniform=False, leaf_size=3):
    rng = np.random.default_rng(14)

    def entries(shape):
        return random_array(rng, shape, dtype)

    count = 2**levels
    sizes = tuple(leaf_size + (i % 3 if nonuniform else 0) for i in range(count))
    blocks = []
    for n in sizes:
        d = entries((n, n))
        blocks.append(np.eye(n, dtype=dtype) * 4 + (d if general else (d + d.conj().T)))
    dense = blocks
    off_diagonal = []
    for level in range(levels):
        nodes, parents = [], []
        for i, (dl, dr) in enumerate(zip(dense[::2], dense[1::2], strict=True)):
            m, n = len(dl), len(dr)
            rank = (level + i) % 3 if nonuniform else 1
            u, v = entries((m, rank)), entries((n, rank))
            upper = u @ v.conj().T
            if general:
                u2, v2 = entries((n, rank + 1)), entries((m, rank + 1))
                lower = u2 @ v2.conj().T
                nodes.append(((u, v), (u2, v2)))
            else:
                lower = upper.conj().T
                nodes.append((u, v))
            parents.append(np.block([[dl, upper], [lower, dr]]))
        dense = parents
        off_diagonal.append(tuple(nodes))
    props = () if general else (sx.positive_definite,)
    return (tuple(blocks), tuple(off_diagonal), *props), dense[0]


def make_hss(levels, dtype, *, general=False, nonuniform=False, leaf_size=3):
    rng = np.random.default_rng(19)

    def entries(shape):
        return random_array(rng, shape, dtype)

    sizes = tuple(leaf_size + (i % 2 if nonuniform else 0) for i in range(2**levels))
    ds, us, vs = [], [], []
    for i, n in enumerate(sizes):
        d = entries((n, n))
        ds.append(np.eye(n, dtype=dtype) * 3 + (d if general else (d + d.conj().T)))
        us.append(entries((n, i % 3 if nonuniform else 1)))
        vs.append(entries((n, (i + 2) % 3 if nonuniform else 1)) if general else us[-1])
    dense, u, v = ds, us, vs
    bs, rs, ws = [], [], []
    for level in range(levels):
        generators, rt, wt, next_u, next_v, parents = [], [], [], [], [], []
        for i in range(0, len(dense), 2):
            dl, dr = dense[i : i + 2]
            ul, ur = u[i : i + 2]
            vl, vr = v[i : i + 2]
            b = entries((ul.shape[1], vr.shape[1]))
            c = entries((ur.shape[1], vl.shape[1])) if general else b.conj().T
            generators.append((b, c) if general else b)
            parents.append(
                np.block(
                    [
                        [dl, ul @ b @ vr.conj().T],
                        [ur @ c @ vl.conj().T, dr],
                    ]
                )
            )
            if level + 1 < levels:
                ru = (level + i + 2) % 3 if nonuniform else 1
                rv = (level + i + 1) % 3 if general and nonuniform else ru
                rl, rr = entries((ul.shape[1], ru)), entries((ur.shape[1], ru))
                wl, wr = (
                    (entries((vl.shape[1], rv)), entries((vr.shape[1], rv)))
                    if general
                    else (rl, rr)
                )
                rt.append((rl, rr))
                wt.append((wl, wr))
                next_u.append(np.concatenate((ul @ rl, ur @ rr)))
                next_v.append(np.concatenate((vl @ wl, vr @ wr)))
        dense, u, v = parents, next_u, next_v
        bs.append(tuple(generators))
        if level + 1 < levels:
            rs.append(tuple(rt))
            ws.append(tuple(wt))
    return (
        tuple(ds),
        tuple(us),
        tuple(vs) if general else None,
        tuple(bs),
        tuple(rs),
        tuple(ws) if general else None,
    ), dense[0]


def compute(q):
    return sx.compute(q, limits=LIMITS, rules=RULES)


def plan(q):
    return sx.plan(q, limits=LIMITS, rules=RULES)


def close(got, want):
    np.testing.assert_allclose(got, want, rtol=2e-11, atol=2e-11)


@pytest.mark.parametrize("constructor,data", [(hodlr, make_hodlr), (hss, make_hss)])
@pytest.mark.parametrize(
    ("levels", "dtype", "nonuniform", "general"),
    [
        (2, np.float64, False, False),
        (3, np.complex128, False, True),
        (4, np.complex128, True, True),
    ],
)
def test_actions(constructor, data, levels, dtype, nonuniform, general):
    args, matrix = data(levels, dtype, nonuniform=nonuniform, general=general)
    a = constructor(*args)
    rhs = random_array(np.random.default_rng(9), (len(matrix), 3), dtype)
    assert a.shape == matrix.shape
    assert a.dtype == matrix.dtype
    for orient, ref_orient in ORIENTATIONS:
        op, dense = orient(a), ref_orient(matrix)
        answers = compute((sx.apply(op, rhs), sx.diagonal(op), sx.trace(op)))
        assert all(ans.ok for ans in answers)
        close(answers[0].value, dense @ rhs)
        close(op.matvec(rhs[:, 0]), dense @ rhs[:, 0])
        close(answers[1].value, np.diag(dense))
        close(answers[2].value, np.trace(dense))
        assert op.norm_bound() >= np.linalg.norm(dense, ord=2) * (1 - 1e-12)


@pytest.mark.parametrize("constructor,data", [(hodlr, make_hodlr), (hss, make_hss)])
def test_operators_are_pytrees(constructor, data):
    args, matrix = data(1, np.float64)
    a = constructor(*args)
    rhs = jnp.arange(len(matrix), dtype=matrix.dtype)
    close(jax.jit(lambda op, x: op.matvec(x))(a, rhs), matrix @ rhs)


@pytest.mark.parametrize("nonuniform", [False, True])
def test_cholesky_solve_det_and_samples(nonuniform):
    args, matrix = make_hodlr(2, np.complex128, nonuniform=nonuniform)
    a = hodlr(*args)
    rhs = random_array(np.random.default_rng(3), (len(matrix), 2), np.complex128)
    key = jax.random.key(34)
    q = (
        sx.solve(a, rhs),
        sx.logdet(a),
        sx.slogdet(a),
        sx.sample(a, key, count=3),
        sx.sample(sx.inv(a), key, count=3),
    )
    planned = plan(q)
    assert "hodlr_cholesky" in planned.explain()
    assert {sx.hermitian, sx.positive_definite} <= {prop for _, prop in planned.verified}
    solve, logdet, slogdet, sample, inverse_sample = planned(q)
    assert all(np.all(x.ok) for x in (solve, logdet, slogdet, sample, inverse_sample))
    close(solve.value, np.linalg.solve(matrix, rhs))
    assert np.all(solve.diagnostics.backward_error < 1e-13)
    close(logdet.value, np.linalg.slogdet(matrix)[1])
    close(slogdet.value, np.linalg.slogdet(matrix))

    factored = sx.factor(a, serve=(sx.solve, sx.logdet, sx.sample), limits=LIMITS, rules=RULES)
    (root,) = sx.rules.shapes.root.parts(factored.form)
    assert isinstance(root, HODLRFactor)
    root_matrix = root.matvec(np.eye(len(matrix), dtype=matrix.dtype))
    close(root_matrix @ root_matrix.conj().T, matrix)
    normal = kernels.normal(key, shape=(len(matrix), 3), dtype=matrix.dtype)
    close(sample.value, root_matrix @ normal)
    close(inverse_sample.value, np.linalg.solve(root_matrix.conj().T, normal))
    transposed = compute(sx.solve(a.T, rhs))
    assert transposed.ok
    close(transposed.value, np.linalg.solve(matrix.T, rhs))


@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_ulv_solve_and_det(general, dtype):
    args, matrix = make_hss(3, dtype, general=general, nonuniform=general)
    a = hss(*args)
    rhs = random_array(np.random.default_rng(8), (len(matrix), 2), dtype)
    q = (sx.solve(a, rhs), sx.slogdet(a), sx.logabsdet(a))
    planned = plan(q)
    assert "hss_ulv" in planned.explain()
    solve, slogdet, logabsdet = planned(q)
    assert all(np.all(result.ok) for result in (solve, slogdet, logabsdet))
    close(solve.value, np.linalg.solve(matrix, rhs))
    assert np.all(solve.diagnostics.backward_error < 1e-13)
    close(slogdet.value, np.linalg.slogdet(matrix))
    close(logabsdet.value, np.linalg.slogdet(matrix)[1])

    factored = sx.factor(a, serve=(sx.solve, sx.slogdet), limits=LIMITS, rules=RULES)
    assert isinstance(factored.form, HSSULV)
    for orient, ref_orient in ORIENTATIONS:
        op, dense = orient(factored.form), ref_orient(matrix)
        solve, determinant = compute((sx.solve(op, rhs), sx.slogdet(op)))
        assert np.all(solve.ok) and determinant.ok
        close(solve.value, np.linalg.solve(dense, rhs))
        close(determinant.value, np.linalg.slogdet(dense))


def test_failed_factors():
    block = np.eye(2)
    u = np.ones((2, 1))
    indefinite = hodlr((block, block), (((u, u),),), sx.positive_definite)
    empty = u[:, :0]
    bad_promise = hodlr((block, block), ((((empty, empty), (u, u)),),), sx.positive_definite)
    for a in (indefinite, bad_promise):
        for ans in compute((sx.solve(a, np.ones(4)), sx.logdet(a))):
            assert ans.status == sx.Status.VIOLATED
            assert np.isnan(ans.value).all()

    zeros = np.zeros_like(block)
    singular = hss((block, zeros), (u, u), None, ((np.zeros((1, 1)),),))
    solve, slogdet, logabsdet = compute(
        (sx.solve(singular, np.ones(4)), sx.slogdet(singular), sx.logabsdet(singular))
    )
    assert all(answer.status == sx.Status.UNRESOLVED for answer in (solve, slogdet, logabsdet))
    assert all(np.isnan(v).all() for v in (solve.value, *slogdet.value, logabsdet.value))

    negative = hss((-block, -block), (u, u), None, ((np.zeros((1, 1)),),))
    positive_phase = compute(sx.slogdet(negative))
    assert positive_phase.ok and positive_phase.value[0] == 1
    logdet = compute(sx.logdet(sx.assume(negative, sx.positive_definite)))
    assert logdet.status == sx.Status.VIOLATED and np.isnan(logdet.value)


def test_ulv_determinant_tracks_a_pivot_and_complex_phase():
    block = np.array([[0, 1j], [1, 0]])
    empty = np.empty((2, 0), dtype=complex)
    a = hss(
        (block, block.conj().T + 1j * np.eye(2)),
        (empty, empty),
        None,
        ((np.empty((0, 0), dtype=complex),),),
    )
    ref = np.block(
        [[block, np.zeros_like(block)], [np.zeros_like(block), block.conj().T + 1j * np.eye(2)]]
    )
    b = np.arange(4.0) + 1j
    solve, determinant = compute((sx.solve(a, b), sx.slogdet(a)))
    assert solve.ok and determinant.ok
    close(solve.value, np.linalg.solve(ref, b))
    close(determinant.value, np.linalg.slogdet(ref))


def test_uncompressed_ulv_root_respects_form_limit():
    block = np.array([[2.0]])
    basis = np.array([[1.0]])
    a = hss((block, block), (basis, basis), None, ((basis,),))
    q = sx.solve(a, np.ones(2))
    with pytest.raises(sx.PlanningError, match="the limit is 0"):
        plan(q)
    result = sx.compute(q, rules=RULES, limits=sx.Limits(form=4))
    assert result.ok
    close(result.value, np.full(2, 1 / 3))


@pytest.mark.parametrize("kind", ["hodlr", "hss"])
def test_jax_derivatives(kind):
    d = jnp.array([[3.0, 0.2], [0.2, 2.0]])
    e = jnp.array([[2.0, 0.1], [0.1, 3.0]])
    v = jnp.array([[0.1], [0.3]])
    rhs = jnp.arange(1.0, 5.0)

    def structured(u):
        if kind == "hodlr":
            a = hodlr((d, e), (((u, v),),), sx.positive_definite)
        else:
            a = hss((d, e), (u, v), None, ((jnp.ones((1, 1)),),))
        positive = sx.assume(a, sx.positive_definite)
        results = compute(
            (
                sx.apply(a, rhs),
                sx.solve(a, rhs),
                sx.logdet(positive),
                sx.slogdet(a),
                sx.quad(sx.inv(a), rhs),
            )
        )
        apply, solve, logdet, slogdet, quad = (answer.value for answer in results)
        return apply, solve, logdet, slogdet[1], quad

    def reference(u):
        matrix = jnp.block([[d, u @ v.T], [v @ u.T, e]])
        inverse = jnp.linalg.solve(matrix, rhs)
        logdet = jnp.linalg.slogdet(matrix)[1]
        return matrix @ rhs, inverse, logdet, logdet, rhs @ inverse

    def scalar(fun, u):
        return sum(jnp.sum(x) for x in fun(u))

    u = jnp.array([[0.2], [-0.1]])
    direction = jnp.array([[0.3], [-0.2]])
    value, tangent = jax.jvp(structured, (u,), (direction,))
    expected, expected_tangent = jax.jvp(reference, (u,), (direction,))
    for row in (value, jax.jit(structured)(u)):
        for actual, wanted in zip(row, expected, strict=True):
            close(actual, wanted)
    for actual, wanted in zip(tangent, expected_tangent, strict=True):
        close(actual, wanted)
    close(jax.grad(lambda x: scalar(structured, x))(u), jax.grad(lambda x: scalar(reference, x))(u))


@pytest.mark.parametrize("constructor,data", [(hodlr, make_hodlr), (hss, make_hss)])
def test_structured_cost(constructor, data):
    args, matrix = data(6, np.float64, leaf_size=8)
    a = constructor(*args)
    n = len(matrix)
    planned = plan((sx.solve(a, np.ones(n)), sx.slogdet(a)))
    cost = planned.cost()
    work = (cost.factor, *cost.queries.values(), cost.checks)
    assert sum(w.flops for w in work) < n**3 / 3
    assert sum(w.memory for w in work) < n**2
    kernels_in_plan = [ins for ins in planned.program.body if ins.op == "matmul"]
    assert all(max(prod(x.shape) for x in ins.outputs) < n**2 for ins in kernels_in_plan)


def test_uniform_hodlr_action_batches_each_level():
    levels = 4
    args, matrix = make_hodlr(levels, np.float64)
    planned = plan(sx.apply(hodlr(*args), np.ones(len(matrix))))
    products = [ins for ins in planned.program.body if ins.op == "matmul"]
    assert len(products) <= 4 * levels + 1
    assert any(len(ins.outputs[0].shape) == 3 for ins in products)


def test_torch_cpu():
    torch = pytest.importorskip("torch")
    for constructor, data in ((hodlr, make_hodlr), (hss, make_hss)):
        args, matrix = data(2, np.complex128)

        def torch_array(x):
            if isinstance(x, tuple):
                return tuple(map(torch_array, x))
            return torch.from_numpy(x) if isinstance(x, np.ndarray) else x

        a = constructor(*torch_array(args))
        rhs = torch.ones((len(matrix), 2), dtype=torch.complex128)
        q = (sx.apply(a, rhs), sx.solve(a, rhs), sx.slogdet(a))
        apply, solve, det = compute(q)
        assert bool(torch.all(apply.ok)) and bool(torch.all(solve.ok)) and bool(det.ok)
        close(apply.value.numpy(), matrix @ rhs.numpy())
        close(solve.value.numpy(), np.linalg.solve(matrix, rhs.numpy()))
        close(tuple(x.numpy() for x in det.value), np.linalg.slogdet(matrix))
