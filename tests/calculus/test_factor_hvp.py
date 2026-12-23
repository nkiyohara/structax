"""Second derivatives through factor handles reuse the factorization they hold."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx

PD = stx.positive_definite
TOL = {"rtol": 1e-10, "atol": 1e-12}
RNG = np.random.default_rng(150)
N = 4
_M = RNG.normal(size=(N, N))
MATRIX = jnp.asarray(_M @ _M.T + N * np.eye(N))
B = jnp.asarray(RNG.normal(size=N))
DB = jnp.asarray(RNG.normal(size=N))
_V = RNG.normal(size=(N, N))
D = jnp.arange(2.0, N + 2.0)
U = jnp.asarray(RNG.normal(size=(N, 2))) * 0.3
KEY = jax.random.key(7)
SMALL = jnp.array([[2.0, 0.3], [0.3, 1.5]])
OTHER = SMALL + jnp.eye(2)

# A parameter, a direction, the operator and its dense matrix.
STRUCTURES = {
    "dense": (MATRIX, jnp.asarray(_V + _V.T), lambda a: stx.dense(a, PD), lambda a: a),
    "diagonal": (D, jnp.cos(D), lambda d: stx.diag(d, PD), jnp.diag),
    "kronecker": (
        SMALL,
        jnp.array([[0.3, 0.1], [0.1, -0.2]]),
        lambda s: stx.kron(stx.dense(s, PD), stx.dense(OTHER, PD)),
        lambda s: jnp.kron(s, OTHER),
    ),
    "woodbury": (
        D,
        jnp.cos(D),
        lambda d: stx.diag(d, PD) + stx.low_rank(U),
        lambda d: jnp.diag(d) + U @ U.T,
    ),
}


def _losses(solve, logdet, quadratic, apply):
    return {
        "solve": lambda a, b: 0.5 * jnp.sum(solve(a, b) ** 2),
        "sin": lambda a, b: jnp.sum(jnp.sin(solve(a, b))),
        "logdet": lambda a, b: logdet(a) + 0.0 * jnp.sum(b),
        "quadratic": quadratic,
        "apply": lambda a, b: jnp.sum(jnp.sin(apply(a, b))),
    }


def _joint(f, b):
    x, value = stx.compute((stx.solve(f, b), stx.logdet(f)))
    return 0.5 * jnp.sum(x**2) + value


def _dense_joint(a, b):
    return 0.5 * jnp.sum(jnp.linalg.solve(a, b) ** 2) + jnp.linalg.slogdet(a)[1]


LOSSES = {
    **_losses(
        lambda f, b: stx.compute(stx.solve(f, b)),
        lambda f: stx.compute(stx.logdet(f)),
        lambda f, b: stx.compute(stx.quadratic_form(stx.inv(f), b)),
        lambda f, b: stx.compute(stx.apply(f, b)),
    ),
    "joint": _joint,
}
REFERENCES = {
    **_losses(
        jnp.linalg.solve,
        lambda a: jnp.linalg.slogdet(a)[1],
        lambda a, b: b @ jnp.linalg.solve(a, b),
        lambda a, b: a @ b,
    ),
    "joint": _dense_joint,
}


def _hvp(f, x, v):
    return jax.jvp(jax.grad(f), (x,), (v,))[1]


def _reverse_hvp(f, x, v):
    return jax.grad(lambda y: jax.jvp(f, (y,), (v,))[1])(x)


ORDERS = {
    "forward over reverse": _hvp,
    "reverse over forward": _reverse_hvp,
    "jit forward over reverse": jax.jit(_hvp, static_argnums=0),
    "jit reverse over forward": jax.jit(_reverse_hvp, static_argnums=0),
}


def _factor(operator):
    return stx.factor(operator, for_queries=(stx.solve, stx.logdet))


def _close(actual, expected):
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, e, **TOL)


@pytest.mark.parametrize("query", LOSSES)
@pytest.mark.parametrize("structure", STRUCTURES)
def test_both_orders_match_the_dense_hessian(structure, query):
    p, dp, build, matrix = STRUCTURES[structure]

    def loss(q, b):
        return LOSSES[query](_factor(build(q)), b)

    def reference(q, b):
        return REFERENCES[query](matrix(q), b)

    with stx.use_backend("jax"):
        for order in ORDERS.values():
            _close(order(lambda q: loss(q, B), p, dp), _hvp(lambda q: reference(q, B), p, dp))
            _close(order(lambda b: loss(p, b), B, DB), _hvp(lambda b: reference(p, b), B, DB))
            _close(
                order(lambda pb: loss(*pb), (p, B), (dp, DB)),
                _hvp(lambda pb: reference(*pb), (p, B), (dp, DB)),
            )


@pytest.mark.parametrize("structure", STRUCTURES)
def test_hessians_cross_derivatives_and_maps(structure):
    p, dp, build, matrix = STRUCTURES[structure]

    def loss(q, b):
        return _joint(_factor(build(q)), b)

    def reference(q, b):
        return _dense_joint(matrix(q), b)

    with stx.use_backend("jax"):
        for argnums in (0, 1):
            expected = jax.hessian(reference, argnums)(p, B)
            _close(jax.hessian(loss, argnums)(p, B), expected)
            _close(jax.jit(jax.hessian(loss, argnums))(p, B), expected)
            _close(jax.jacrev(jax.jacfwd(loss, argnums), argnums)(p, B), expected)
        for transform in (jax.jacrev(jax.jacfwd(loss, 1), 0), jax.jacfwd(jax.jacrev(loss, 1), 0)):
            _close(transform(p, B), jax.jacfwd(jax.jacrev(reference, 1), 0)(p, B))
        points, directions = jnp.stack((p, 1.1 * p)), jnp.stack((dp, -dp))
        expected = jax.vmap(lambda q, v: _hvp(lambda r: reference(r, B), q, v))(points, directions)
        for order in (_hvp, _reverse_hvp):
            mapped = jax.vmap(lambda q, v, order=order: order(lambda r: loss(r, B), q, v))
            _close(jax.jit(mapped)(points, directions), expected)
        _close(
            jax.jvp(lambda q: jax.jvp(lambda r: loss(r, B), (q,), (dp,))[1], (p,), (dp,))[1],
            jax.jvp(lambda q: jax.jvp(lambda r: reference(r, B), (q,), (dp,))[1], (p,), (dp,))[1],
        )
        _close(
            jax.jacfwd(jax.jacfwd(lambda q: stx.compute(stx.solve(_factor(build(q)), B))))(p),
            jax.jacfwd(jax.jacfwd(lambda q: jnp.linalg.solve(matrix(q), B)))(p),
        )


@pytest.mark.parametrize("structure", STRUCTURES)
def test_a_handle_passed_in_varies_with_its_operator(structure):
    p, dp, build, matrix = STRUCTURES[structure]
    with stx.use_backend("jax"):
        handle = _factor(build(p))
        leaves, tree = jax.tree.flatten(handle)
        inexact = [i for i, x in enumerate(leaves) if jnp.issubdtype(x.dtype, jnp.inexact)]
        # The operator's own leaves come first. The direction of the stored factors
        # is ignored: a factorization supplies solves, never a variation of its own.
        operator = [x.shape for x in jax.tree.leaves(build(p))]
        assert [leaves[i].shape for i in inexact[: len(operator)]] == operator
        along = jax.jvp(lambda q: jax.tree.leaves(build(q)), (p,), (dp,))[1]
        count = len(along)
        point = [leaves[i] for i in inexact]
        direction = along + [jnp.ones_like(x) for x in point[count:]]

        def rebuild(values):
            merged = list(leaves)
            for i, x in zip(inexact, values, strict=True):
                merged[i] = x
            return jax.tree.unflatten(tree, merged)

        def project(bars):
            return jax.vjp(lambda q: jax.tree.leaves(build(q)), p)[1](bars[:count])[0]

        expected = _hvp(lambda q: _dense_joint(matrix(q), B), p, dp)
        joint = _hvp(lambda pb: _dense_joint(matrix(pb[0]), pb[1]), (p, B), (dp, DB))
        for order in (_hvp, _reverse_hvp):
            bars = order(lambda values: _joint(rebuild(values), B), point, direction)
            _close(project(bars), expected)
            assert all(not jnp.any(bar) for bar in bars[count:])
            _close(
                order(lambda b: _joint(handle, b), B, DB),
                _hvp(lambda b: _dense_joint(matrix(p), b), B, DB),
            )
            bars, rhs = order(lambda vb: _joint(rebuild(vb[0]), vb[1]), (point, B), (direction, DB))
            _close((project(bars), rhs), joint)
        gradient = jax.grad(lambda f: _joint(f, B), allow_int=True)(handle)
        assert jax.tree.structure(gradient) == tree


FACTORIZATIONS = {"cholesky", "lu", "qr", "eig", "eigh", "svd", "schur", "geqrf", "potrf", "getrf"}


def _factorizations(jaxpr, counts=None):
    counts = {} if counts is None else counts
    for equation in jaxpr.eqns:
        if equation.primitive.name in FACTORIZATIONS:
            key = (equation.primitive.name, tuple(equation.invars[0].aval.shape))
            counts[key] = counts.get(key, 0) + 1
        for parameter in equation.params.values():
            for inner in parameter if isinstance(parameter, (tuple, list)) else (parameter,):
                inner = getattr(inner, "jaxpr", inner)
                if hasattr(inner, "eqns"):
                    _factorizations(inner, counts)
    return counts


# The one primal factorization: of A, of each Kronecker factor, or of the capacitance.
PRIMAL = {
    "dense": {("cholesky", (N, N)): 1},
    "diagonal": {},
    "kronecker": {("cholesky", (2, 2)): 2},
    "woodbury": {("cholesky", (2, 2)): 1},
}


@pytest.mark.parametrize("structure", STRUCTURES)
def test_second_derivatives_never_refactor(structure):
    p, dp, build, _ = STRUCTURES[structure]

    def loss(q):
        return _joint(_factor(build(q)), B)

    with stx.use_backend("jax"):
        primal = _factorizations(jax.make_jaxpr(loss)(p).jaxpr)
        assert primal == PRIMAL[structure]
        for order in (_hvp, _reverse_hvp):
            graph = jax.make_jaxpr(lambda q, v, order=order: order(loss, q, v))(p, dp).jaxpr
            assert _factorizations(graph) == primal
        assert _factorizations(jax.make_jaxpr(jax.hessian(loss))(p).jaxpr) == primal


INDEFINITE = jnp.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
DEFINITE = jnp.array([[3.0, 0.2, 0.1], [0.2, 4.0, 0.3], [0.1, 0.3, 2.0]])
RHS = jnp.array([1.0, -2.0, 0.5])


def _guarded(query):
    def loss(a):
        f = _factor(stx.dense(a, PD))
        if query == "logdet":
            return stx.compute(stx.logdet(f), errors="nan")
        x = stx.compute(stx.solve(f, RHS), errors="nan")
        return jnp.sum(jnp.sin(x)) if query == "solve" else _joint(f, RHS) + 0 * x[0]

    return loss


@pytest.mark.parametrize("query", ["solve", "logdet", "joint"])
def test_a_failed_factorization_gives_nan_second_derivatives(query):
    loss = _guarded(query)
    with stx.use_backend("jax"):
        assert int(_factor(stx.dense(INDEFINITE, PD)).status) == int(stx.Status.VIOLATED)
        for order in (_hvp, _reverse_hvp):
            assert jnp.isnan(order(loss, INDEFINITE, jnp.eye(3))).all()
            lanes = jax.jit(jax.vmap(lambda a, order=order: order(loss, a, jnp.ones((3, 3)))))(
                jnp.stack((DEFINITE, INDEFINITE))
            )
            assert jnp.isfinite(lanes[0]).all() and jnp.isnan(lanes[1]).all()


def test_unseeded_and_unchanged_parts_contribute_no_nan():
    def masked(a):
        rhs = jnp.stack((RHS, jnp.array([jnp.nan, 1.0, 1.0])), axis=1)
        return jnp.sum(stx.compute(stx.solve(_factor(stx.dense(a, PD)), rhs), errors="nan")[:, 0])

    def sibling(a):
        f = _factor(stx.dense(a, PD))
        _, value = stx.compute((stx.solve(f, RHS), stx.logdet(f)))
        return value

    direction = jnp.cos(DEFINITE)
    inverse = jnp.linalg.inv(DEFINITE)
    with stx.use_backend("jax"):
        for order in (_hvp, _reverse_hvp):
            expected = _hvp(lambda a: jnp.sum(jnp.linalg.solve(a, RHS)), DEFINITE, direction)
            _close(order(masked, DEFINITE, direction), expected)
            _close(order(sibling, DEFINITE, direction), -inverse.T @ direction.T @ inverse.T)
            zero = order(lambda a: _joint(_factor(stx.dense(a, PD)), RHS), DEFINITE, 0 * direction)
            np.testing.assert_array_equal(zero, 0)


def test_recover_differentiates_the_lane_it_keeps():
    def loss(a):
        trial = _factor(stx.dense(a, PD))
        fallback = _factor(stx.dense(a + 10 * jnp.eye(3), PD))
        return _joint(stx.recover(trial, fallback), RHS)

    direction = jnp.cos(DEFINITE)
    with stx.use_backend("jax"):
        for a, kept in ((DEFINITE, DEFINITE), (INDEFINITE, INDEFINITE + 10 * jnp.eye(3))):
            # The factors of a failed trial are never transposed.
            _close(jax.grad(loss)(a), jax.grad(_dense_joint)(kept, RHS))
            for order in (_hvp, _reverse_hvp):
                expected = _hvp(lambda m: _dense_joint(m, RHS), kept, direction)
                _close(order(loss, a, direction), expected)


def test_a_sample_still_differentiates_its_factor():
    def draw(a, factored):
        k = stx.dense(a, PD)
        return jnp.sum(stx.compute(stx.sample(stx.factor(k) if factored else k, KEY)) ** 2)

    with stx.use_backend("jax"):
        gradient = jax.grad(draw)(DEFINITE, True)
        assert jnp.any(gradient != 0) and jnp.isfinite(gradient).all()
        np.testing.assert_allclose(gradient, jax.grad(draw)(DEFINITE, False), rtol=1e-12)


def test_an_estimator_on_a_handle_refuses_second_derivatives():
    def loss(a):
        f = _factor(stx.dense(a, PD))
        method = stx.methods.SLQ(4, derivative="logdet")
        x, value = stx.compute((stx.solve(f, RHS), stx.logdet(f, method=method, key=KEY)))
        return jnp.sum(x**2) + value

    with stx.use_backend("jax"):
        assert jnp.isfinite(jax.grad(loss)(DEFINITE)).all()
        for order in (_hvp, lambda f, x, v: jax.hessian(f)(x)):
            with pytest.raises(
                stx.Unsupported, match=r"logdet\(K, method=stx\.methods\.SLQ.*'target'"
            ):
                order(loss, DEFINITE, jnp.eye(3))
        with pytest.raises(stx.Unsupported, match="with an estimated output"):
            _reverse_hvp(loss, DEFINITE, jnp.eye(3))


def test_complex_hermitian_and_general_update_handles():
    skew = jnp.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.5], [0.0, -0.5, 0.0]])
    a = DEFINITE + 0.1j * skew
    rhs = RHS + 0.3j
    direction = jnp.ones((3, 3)) + 0.5j * jnp.eye(3)

    def loss(m):
        return jnp.sum(jnp.abs(stx.compute(stx.solve(_factor(stx.dense(m, PD)), rhs))) ** 2)

    def reference(m):
        return jnp.sum(jnp.abs(jnp.linalg.solve(m, rhs)) ** 2)

    left = jnp.array([[0.3, 0.1], [0.2, -0.4], [0.1, 0.2]])
    right = jnp.array([[0.2, 0.1, -0.3], [0.1, 0.3, 0.2]])

    def update(d):
        f = stx.factor(stx.diag(d) + stx.dense(left) @ stx.dense(right))
        x, value = stx.compute((stx.solve(f, RHS), stx.logabsdet(f)))
        return 0.5 * jnp.sum(x**2) + value

    def dense_update(d):
        return _dense_joint(jnp.diag(d) + left @ right, RHS)

    d = jnp.array([2.0, 3.0, 4.0])
    with stx.use_backend("jax"):
        for order in (_hvp, _reverse_hvp):
            _close(order(loss, a, direction), _hvp(reference, a, direction))
            _close(order(update, d, jnp.cos(d)), _hvp(dense_update, d, jnp.cos(d)))


RHS5 = jnp.array([1.0, -2.0, 0.5, 0.3, -0.7])


def _update_case(kind, rank):
    """Parameters (d, L, R), a direction, the handle and the dense matrix of D + U V."""
    rng = np.random.default_rng(rank)
    n = 5
    params = (
        jnp.asarray(rng.uniform(1.0, 2.0, n)),
        jnp.asarray(rng.normal(size=(n, rank))),
        jnp.asarray(rng.normal(size=(rank, n)) * 0.3),
    )
    direction = tuple(jnp.asarray(rng.normal(size=x.shape)) for x in params)

    def parts(q):
        d, left, right = q
        if kind == "general":
            return stx.diag(d) + stx.dense(left) @ stx.dense(right), left @ right
        # A complex Gram takes its imaginary part from the second array.
        u = left if kind == "gram" else left + 1j * right.T
        return stx.diag(d, PD) + stx.low_rank(u), u @ u.conj().T

    def loss(q):
        f = stx.factor(parts(q)[0])
        value = stx.logabsdet(f) if kind == "general" else stx.logdet(f)
        x, value = stx.compute((stx.solve(f, RHS5 + 0j * (kind == "complex")), value))
        return 0.5 * jnp.sum(jnp.abs(x) ** 2) + jnp.real(value)

    def reference(q):
        a = jnp.diag(q[0]) + parts(q)[1]
        x = jnp.linalg.solve(a, RHS5 + 0j * (kind == "complex"))
        return 0.5 * jnp.sum(jnp.abs(x) ** 2) + jnp.linalg.slogdet(a)[1]

    return params, direction, loss, reference


@pytest.mark.parametrize("rank", (1, 2, 3))
@pytest.mark.parametrize("kind", ("gram", "complex", "general"))
def test_an_update_handle_varies_its_thin_factors(kind, rank):
    params, direction, loss, reference = _update_case(kind, rank)
    with stx.use_backend("jax"):
        expected = _hvp(reference, params, direction)
        for order in ORDERS.values():
            _close(order(loss, params, direction), expected)
        # The capacitance factor of order r is the only one, at every order.
        primal = _factorizations(jax.make_jaxpr(loss)(params).jaxpr)
        name = "lu" if kind == "general" else "cholesky"
        assert primal == {(name, (rank, rank)): 1}
        graphs = [
            jax.make_jaxpr(lambda q, v, order=order: order(loss, q, v))(params, direction)
            for order in (_hvp, _reverse_hvp)
        ]
        graphs += [jax.make_jaxpr(t(loss))(params) for t in (jax.hessian, jax.grad)]
        for graph in graphs:
            assert _factorizations(graph.jaxpr) == primal


def test_a_thin_factor_alone_varies_the_determinant():
    def loss(t):
        f = _factor(stx.diag(jnp.ones(4), PD) + stx.low_rank(t * jnp.eye(4)[:, :1]))
        return stx.compute(stx.logdet(f))

    # log det = log(1 + t²), whose second derivative is 2 (1 − t²) / (1 + t²)².
    with stx.use_backend("jax"):
        for t, expected in ((1.0, 0.0), (0.0, 2.0), (0.5, 0.96)):
            t = jnp.asarray(t)
            for order in ORDERS.values():
                _close(order(loss, t, jnp.ones(())), jnp.asarray(expected))
            _close(jax.hessian(loss)(t), jnp.asarray(expected))


def _pivot_case(kind, rank, pivot):
    """log |det(D + U V)| with D = diag(pivot, 1, 2, 3, 4), well conditioned for any pivot."""
    rng = np.random.default_rng(rank)
    left = jnp.eye(5)[:, :rank] + 0.1 * jnp.asarray(rng.normal(size=(5, rank)))
    right = left.T if kind == "gram" else left.T + 0.1 * jnp.asarray(rng.normal(size=(rank, 5)))

    def loss(d):
        if kind == "gram":
            return stx.compute(stx.logdet(_factor(stx.diag(d, PD) + stx.low_rank(left))))
        f = stx.factor(stx.diag(d) + stx.dense(left) @ stx.dense(right))
        return stx.compute(stx.logabsdet(f))

    def reference(d):
        return jnp.linalg.slogdet(jnp.diag(d) + left @ right)[1]

    return jnp.array([pivot, 1.0, 2.0, 3.0, 4.0]), loss, reference


PIVOT_DIRECTION = jnp.array([1.0, 0.5, -0.3, 0.2, 0.1])


@pytest.mark.parametrize("kind", ("gram", "general"))
def test_a_rank_one_update_keeps_a_small_pivot_exact(kind):
    # The capacitance of the pivot 1e-9 is about 1e9, but bordering that pivot
    # in closed form needs neither it nor another factorization.
    d, loss, reference = _pivot_case(kind, 1, 1e-9)
    with stx.use_backend("jax"):
        _close(jax.grad(loss)(d), jax.grad(reference)(d))
        expected = _hvp(reference, d, PIVOT_DIRECTION)
        for order in ORDERS.values():
            _close(order(loss, d, PIVOT_DIRECTION), expected)


@pytest.mark.parametrize(("kind", "rank"), (("gram", 2), ("gram", 3), ("general", 2)))
def test_a_pivot_the_retained_factor_cannot_resolve_gives_nan(kind, rank):
    with stx.use_backend("jax"):
        # At 1e-3 each row keeps 1e-3 of its diagonal entry of A⁻¹, losing about ε / 1e-6.
        d, loss, reference = _pivot_case(kind, rank, 1e-3)
        expected = _hvp(reference, d, PIVOT_DIRECTION)
        for order in ORDERS.values():
            np.testing.assert_allclose(order(loss, d, PIVOT_DIRECTION), expected, rtol=1e-8)
        # At 1e-9 the entries of C⁻¹ cancel in uᵢ C⁻¹ vᵢ, which would lose every digit
        # of either variation, so no value is guessed.
        d, loss, reference = _pivot_case(kind, rank, 1e-9)
        for order in ORDERS.values():
            assert jnp.isnan(order(loss, d, PIVOT_DIRECTION)).all()
        if kind == "gram" and rank == 2:
            # The first variation of a rank-two Gram deletes the row in closed form.
            np.testing.assert_allclose(jax.grad(loss)(d), jax.grad(reference)(d), rtol=1e-8)
        else:
            assert jnp.isnan(jax.grad(loss)(d)).all()


def _cancelling_row(dtype):
    """log det(diag(t, c, 1, 1) + e₀ e₀ᵀ): row 0 cancels, row 1 has the least pivot."""
    t = 1e-5 if dtype == "float32" else 1e-8
    return t, -1 / (1 + t) ** 2


@pytest.mark.parametrize("tied", (False, True))
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_a_rank_one_update_borders_its_cancelling_row(dtype, tied):
    t, expected = _cancelling_row(dtype)
    update = jnp.eye(4, dtype=dtype)[:, :1]

    def loss(d):
        return stx.compute(stx.logdet(_factor(stx.diag(d, PD) + stx.low_rank(update))))

    d = jnp.array([t, t if tied else t / 10, 1.0, 1.0], dtype=dtype)
    rtol = 1e-5 if dtype == "float32" else 1e-12
    with stx.use_backend("jax"):
        for order in ORDERS.values():
            curvature = order(loss, d, jnp.eye(4, dtype=dtype)[0])[0]
            np.testing.assert_allclose(curvature, expected, rtol=rtol)


# D, U and V with leverages ℓ of −1, +2 and +i, none of which cancels.
LEVERAGES = {
    "negative": (jnp.ones(5), jnp.eye(5)[:, :2], jnp.stack([-0.5 * jnp.eye(5)[0], jnp.eye(5)[1]])),
    "above one": (jnp.ones(4), jnp.eye(4)[:, :2], -2 * jnp.eye(4)[:2]),
    "imaginary": (jnp.ones(4), jnp.eye(4)[:, :2] + 0j, (-1 + 1j) / 2 * jnp.eye(4)[:2]),
}


@pytest.mark.parametrize("case", LEVERAGES)
def test_a_signed_leverage_cancels_nothing(case):
    d, left, right = LEVERAGES[case]

    def loss(d):
        f = stx.factor(stx.diag(d) + stx.dense(left) @ stx.dense(right))
        return stx.compute(stx.logabsdet(f))

    def reference(d):
        return jnp.linalg.slogdet(jnp.diag(d) + left @ right)[1]

    direction = jnp.cos(jnp.arange(d.shape[0]) * 1.0)
    with stx.use_backend("jax"):
        _close(jax.grad(loss)(d), jax.grad(reference)(d))
        for order in ORDERS.values():
            _close(order(loss, d, direction), _hvp(reference, d, direction))


TINY = jnp.array([1e-9, 1.0, 1.0, 1.0, 1.0])


@pytest.mark.parametrize("kind", ("gram", "general"))
def test_a_diagonal_capacitance_keeps_the_first_variation_of_a_tiny_pivot(kind):
    # C = I + V D⁻¹ U is diagonal, so the entries of C⁻¹ do not cancel and a first
    # variation loses only about ε / 1e-9. A second would lose ε / 1e-18.
    rank = 3 if kind == "gram" else 2
    update = jnp.eye(5)[:, :rank]

    def loss(d):
        if kind == "gram":
            return stx.compute(stx.logdet(_factor(stx.diag(d, PD) + stx.low_rank(update))))
        f = stx.factor(stx.diag(d) + stx.dense(update) @ stx.dense(update.T))
        return stx.compute(stx.logabsdet(f))

    def reference(d):
        return jnp.linalg.slogdet(jnp.diag(d) + update @ update.T)[1]

    with stx.use_backend("jax"):
        np.testing.assert_allclose(jax.grad(loss)(TINY), jax.grad(reference)(TINY), rtol=1e-6)
        for order in ORDERS.values():
            assert jnp.isnan(order(loss, TINY, jnp.ones(5))).all()


def _kernel_case(dtype):
    """log det(δ I + U Uᵀ) of rank three, with condition numbers about 1e4 and 1e2.

    Three rows lie almost in the span of U, so their leverages are about 1 − δ.
    """
    rng = np.random.default_rng(3)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    update = np.vstack((rotation, 1e-3 * rng.normal(size=(5, 3))))
    delta = 1e-4 if dtype == "float64" else 1e-2
    return np.full(8, delta), update, np.cos(np.arange(8.0))


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_a_well_conditioned_kernel_keeps_its_derivatives(dtype):
    d, update, direction = _kernel_case(dtype)
    low = jnp.asarray(update, dtype=dtype)

    def loss(d):
        return stx.compute(stx.logdet(_factor(stx.diag(d, PD) + stx.low_rank(low))))

    def reference(d):
        return jnp.linalg.slogdet(jnp.diag(d) + update @ update.T)[1]

    # Each row keeps δ of its diagonal entry: about ε / δ² lost in a second variation.
    tolerance = {"rtol": 1e-3 if dtype == "float32" else 1e-7}
    point, step = jnp.asarray(d, dtype=dtype), jnp.asarray(direction, dtype=dtype)
    with stx.use_backend("jax"):
        np.testing.assert_allclose(jax.grad(loss)(point), jax.grad(reference)(d), **tolerance)
        expected = _hvp(reference, jnp.asarray(d), jnp.asarray(direction))
        for order in ORDERS.values():
            np.testing.assert_allclose(order(loss, point, step), expected, **tolerance)
        primal = _factorizations(jax.make_jaxpr(loss)(point).jaxpr)
        assert primal == {("cholesky", (3, 3)): 1}
        for order in (_hvp, _reverse_hvp):
            graph = jax.make_jaxpr(lambda q, v, order=order: order(loss, q, v))(point, step)
            assert _factorizations(graph.jaxpr) == primal


# 2ᵉ for the scale S of an update at either end of the range of each dtype.
SCALES = {("float32", "large"): 125, ("float32", "small"): -120}
SCALES |= {("float64", "large"): 1021, ("float64", "small"): -1000}
# A general update held as U 2ᵐ and 2⁻ᵐ V, the same operator: (dtype, S, k, m). Each
# keeps U and V normal and leaves the range in a product of the unbalanced terms.
UNBALANCED = (("float32", "small", 0, 61), ("float32", "large", 3, -61))
UNBALANCED += (("float32", "large", 0, 64), ("float64", "large", 3, -510))
UNBALANCED += (("float64", "large", 0, 512), ("float64", "small", 0, 518))
# δ = 2ᵉ of a bordered row whose 2x2 subtracts 2 from 2 + t δ.
CANCELLING = {"float32": -22, "float64": -51}


def _scaled_case(dtype, size, kind, index, t, xp, skew=0):
    """log |det(D + u uᵀ)| for z = S (1/64, 1/64, 1/64, 1), u = √(2z), D = z with tₖ zₖ.

    It is a constant + log t + log(7 + 2/t): 7/9 and −49/81 at t = 1, at any S. A
    general update holds u uᵀ as (u 2ᵐ)(2⁻ᵐ uᵀ) for m = `skew`.
    """
    z = 2.0 ** SCALES[dtype, size] * np.array([1 / 64, 1 / 64, 1 / 64, 1])
    u = np.sqrt(2 * z)[:, None]
    arrays = (z, u * 2.0**skew, u.T * 2.0**-skew)
    base, left, right = (xp.asarray(x, dtype=getattr(xp, dtype)) for x in arrays)
    scale = xp.where(xp.arange(4) == index, t, xp.ones((), dtype=base.dtype))
    d = base * scale
    if kind == "gram":
        return stx.compute(stx.logdet(_factor(stx.diag(d, PD) + stx.low_rank(left))))
    f = stx.factor(stx.diag(d) + stx.dense(left) @ stx.dense(right))
    return stx.compute(stx.logabsdet(f))


def _cancelled_case(dtype, t, xp):
    """log |det A| for A = diag(δ, δ, δ, 2 + t δ) + e (δ − 2) eᵀ = δ diag(1, 1, 1, 1 + t).

    The bordered 2x2 of the last row subtracts 2 from 2 + t δ: 1 and −1 at t = 0.
    """
    delta = 2.0 ** CANCELLING[dtype]
    arrays = ([delta] * 3 + [2.0], [0.0] * 3 + [delta], [[0.0]] * 3 + [[1.0]])
    base, step, e = (xp.asarray(x, dtype=getattr(xp, dtype)) for x in arrays)
    f = stx.factor(stx.diag(base + t * step) + stx.dense(e) @ stx.dense((delta - 2) * e.T))
    return stx.compute(stx.logabsdet(f))


def _closeness(dtype):
    return partial(np.testing.assert_allclose, rtol=1e-5 if dtype == "float32" else 1e-12)


def _assert_jax(loss, dtype, at, gradient, curvature):
    """The gradient and curvature at t = `at` in JAX, by every order, jit and map."""
    point, one, close = jnp.full((), at, dtype=dtype), jnp.ones((), dtype=dtype), _closeness(dtype)
    with stx.use_backend("jax"):
        close(jax.grad(loss)(point), gradient)
        close(jax.jvp(loss, (point,), (one,))[1], gradient)
        close(jax.vmap(jax.grad(loss))(jnp.stack((point, point))), (gradient,) * 2)
        for order in ORDERS.values():
            close(order(loss, point, one), curvature)
        close(jax.jit(jax.hessian(loss))(point), curvature)


def _assert_torch(make, dtype, at, gradient, curvature):
    """The gradient and curvature at t = `at` by PyTorch double backward."""
    torch = pytest.importorskip("torch")
    t = torch.full((), at, dtype=getattr(torch, dtype), requires_grad=True)
    with stx.use_backend("torch"):
        (first,) = torch.autograd.grad(make(t, torch), t, create_graph=True)
        (second,) = torch.autograd.grad(first, t)
    _closeness(dtype)(first.detach().numpy(), gradient)
    _closeness(dtype)(second.numpy(), curvature)


@pytest.mark.parametrize("index", (0, 3))
@pytest.mark.parametrize("kind", ("gram", "general"))
@pytest.mark.parametrize(("dtype", "size"), tuple(SCALES))
def test_a_bordered_row_stays_in_range_at_any_scale(dtype, size, kind, index):
    def loss(t):
        return _scaled_case(dtype, size, kind, index, t, jnp)

    one = jnp.ones((), dtype=dtype)
    rtol = 1e-5 if dtype == "float32" else 1e-12
    with stx.use_backend("jax"):
        np.testing.assert_allclose(jax.grad(loss)(one), 7 / 9, rtol=rtol)
        for order in ORDERS.values():
            np.testing.assert_allclose(order(loss, one, one), -49 / 81, rtol=rtol)
        np.testing.assert_allclose(jax.jit(jax.hessian(loss))(one), -49 / 81, rtol=rtol)


@pytest.mark.parametrize(("dtype", "size", "index", "skew"), UNBALANCED)
def test_an_update_held_unbalanced_keeps_its_derivatives(dtype, size, index, skew):
    def loss(t):
        return _scaled_case(dtype, size, "general", index, t, jnp, skew)

    _assert_jax(loss, dtype, 1, 7 / 9, -49 / 81)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_a_bordered_row_cancels_without_rounding(dtype):
    _assert_jax(lambda t: _cancelled_case(dtype, t, jnp), dtype, 0, 1, -1)


# Exponents (a, b) of U = (2ᵃ, 2ᵇ, 0, 0)ᵀ in I + U V, whose terms cannot be balanced fully.
TERMS = {
    "zero row": {"float32": (100, -104), "float64": (900, -800)},
    "wide column": {"float32": (100, -60), "float64": (900, -500)},
}


def _term_case(dtype, case, t, xp):
    """log |det(I + U V)| = log(1 + V U) for U = (2ᵃ, 2ᵇ, 0, 0)ᵀ.

    A zero row V = (0, 2⁻ᵇ t, 0, 0) gives log(1 + t): 1 and −1 at t = 0. A wide column,
    V = (2⁻ᵃ, t, 0, 0), gives log(2 + 2ᵇ t): 2ᵇ⁻¹ and −2²ᵇ⁻² at t = 0.
    """
    a, b = TERMS[case][dtype]
    first, step = (0.0, 2.0**-b) if case == "zero row" else (2.0**-a, 1.0)
    arrays = ([[2.0**a], [2.0**b], [0.0], [0.0]], [[first, 0, 0, 0]], [[0, step, 0, 0]])
    u, v, dv = (xp.asarray(x, dtype=getattr(xp, dtype)) for x in arrays)
    identity = stx.diag(xp.ones(4, dtype=getattr(xp, dtype)))
    return stx.compute(stx.logabsdet(stx.factor(identity + stx.dense(u) @ stx.dense(v + t * dv))))


def _term_derivatives(dtype, case):
    b = TERMS[case][dtype][1]
    return (1.0, -1.0) if case == "zero row" else (2.0 ** (b - 1), -(2.0 ** (2 * b - 2)))


@pytest.mark.parametrize("case", tuple(TERMS))
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_a_term_balanced_within_its_room_keeps_its_derivatives(dtype, case):
    def loss(t):
        return _term_case(dtype, case, t, jnp)

    _assert_jax(loss, dtype, 0, *_term_derivatives(dtype, case))


# (m, e): the unbalanced update of S = SCALES[dtype, "small"] beside a row U₅ = 2ᵉ.
OUTLYING = {"float32": (61, -65), "float64": (518, -520)}
# (a, b, c): U = (2ᵃ, 2⁻ᶜ t, 0, 0)ᵀ and V = (2ᵇ, 2ᶜ t, 0, 0), balanced past q unless capped.
CAPPED = {"float32": (60, -120, 55), "float64": (500, -1000, 480)}
# (dtype, e): rows U₅ = 2ᵉ inside the middle half, at its edge, and outside it.
EDGES = (("float32", -63), ("float32", -65), ("float32", -95))
EDGES += (("float64", -520), ("float64", -767))
# (a, b, c): U = (2ᵃ, 2ᵇ, 0, 0)ᵀ and V = (2⁻ᵃ, 2ᶜ t, 0, 0), a small entry of U that varies.
MIXED = {"float32": (40, -65, 10), "float64": (400, -520, 32)}
# (m, a, b, c, h): D = 2ᵐ I, U = (2ᵃ, 2ᵇ, 0, 0)ᵀ and V = (2ᶜ, 2ʰ t, 0, 0) with m = a + c.
CONGRUENT = {"large variation": (-32, 32, -48, -64, 66), "small update": (-64, -125, -125, 61, 0)}
# (a, b): U = (2⁻ᵃ, 2ᵃ t, 0, 0)ᵀ and V = (2ᵇ, 2⁻ᵃ, 0, 0) beside D = 4 I, with b = a + 2.
FLUSHED = {"float32": (62, 64), "float64": (510, 512)}


def _outlying_case(dtype, t, xp, e=None, unit=False):
    """The unbalanced update of the small scale at k = 0, with a fifth row D₅ = S, or 1 if
    `unit`, U₅ = 2ᵉ below the middle half of the range and V₅ = 0: still 7/9 and −49/81
    at t = 1."""
    skew, outlying = OUTLYING[dtype]
    e = outlying if e is None else e
    z = 2.0 ** SCALES[dtype, "small"] * np.array([1 / 64, 1 / 64, 1 / 64, 1, 1])
    z[-1] = 1 if unit else z[-1]
    u = np.sqrt(2 * z[:4])[:, None]
    left = np.vstack((u * 2.0**skew, [[2.0**e]]))
    right = np.hstack((u.T * 2.0**-skew, [[0.0]]))
    base, left, right = (xp.asarray(x, dtype=getattr(xp, dtype)) for x in (z, left, right))
    scale = xp.where(xp.arange(5) == 0, t, xp.ones((), dtype=base.dtype))
    f = stx.factor(stx.diag(base * scale) + stx.dense(left) @ stx.dense(right))
    return stx.compute(stx.logabsdet(f))


def _complex_case(t, xp):
    """log |det(I + U V)| = log |2 + (2⁻¹⁰⁰ − i) t| in complex64, for U = (2¹⁰⁰, 1 + 2⁻¹⁰⁰ i,
    0, 0)ᵀ and V = (2⁻¹⁰⁰, −i t, 0, 0): 2⁻¹⁰¹ and 1/4 at t = 0, as 2⁻²⁰² underflows."""
    arrays = ([[2.0**100], [1 + 2.0**-100 * 1j], [0], [0]], [[2.0**-100, 0, 0, 0]])
    arrays += ([[0, -1j, 0, 0]],)
    u, v, dv = (xp.asarray(x, dtype=xp.complex64) for x in arrays)
    identity = stx.diag(xp.ones(4, dtype=xp.complex64))
    return stx.compute(stx.logabsdet(stx.factor(identity + stx.dense(u) @ stx.dense(v + t * dv))))


def _capped_case(dtype, t, xp):
    """log |det(I + U V)| = log(1 + 2ᵃ⁺ᵇ + t²) for U = (2ᵃ, 2⁻ᶜ t, 0, 0)ᵀ and V = (2ᵇ, 2ᶜ t,
    0, 0): 0 and 2 / (1 + 2ᵃ⁺ᵇ) at t = 0."""
    a, b, c = CAPPED[dtype]
    arrays = ([[2.0**a], [0], [0], [0]], [[0], [2.0**-c], [0], [0]])
    arrays += ([[2.0**b, 0, 0, 0]], [[0, 2.0**c, 0, 0]])
    u, du, v, dv = (xp.asarray(x, dtype=getattr(xp, dtype)) for x in arrays)
    identity = stx.diag(xp.ones(4, dtype=getattr(xp, dtype)))
    f = stx.factor(identity + stx.dense(u + t * du) @ stx.dense(v + t * dv))
    return stx.compute(stx.logabsdet(f))


def _capped_curvature(dtype):
    a, b, _ = CAPPED[dtype]
    return 2 / (1 + 2.0 ** (a + b))


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_a_part_outside_the_middle_half_keeps_the_balance(dtype):
    def loss(t):
        return _outlying_case(dtype, t, jnp)

    _assert_jax(loss, dtype, 1, 7 / 9, -49 / 81)


def test_a_small_imaginary_part_bounds_the_balance():
    def loss(t):
        return _complex_case(t, jnp)

    _assert_jax(loss, "float32", 0, 2.0**-101, 0.25)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_the_balance_stops_at_a_quarter_of_the_range(dtype):
    def loss(t):
        return _capped_case(dtype, t, jnp)

    _assert_jax(loss, dtype, 0, 0.0, _capped_curvature(dtype))


@pytest.mark.parametrize(("dtype", "e"), EDGES)
def test_a_part_near_the_middle_half_keeps_the_derivatives(dtype, e):
    def loss(t):
        return _outlying_case(dtype, t, jnp, e)

    _assert_jax(loss, dtype, 1, 7 / 9, -49 / 81)


def _mixed_case(dtype, t, xp):
    """log |det(I + U V)| = log(2 + 2ᵇ⁺ᶜ t) for U = (2ᵃ, 2ᵇ, 0, 0)ᵀ and V = (2⁻ᵃ, 2ᶜ t,
    0, 0): 2ᵇ⁺ᶜ⁻¹ and −2²⁽ᵇ⁺ᶜ⁻¹⁾ at t = 0."""
    a, b, c = MIXED[dtype]
    arrays = ([[2.0**a], [2.0**b], [0], [0]], [[2.0**-a, 0, 0, 0]], [[0, 2.0**c, 0, 0]])
    u, v, dv = (xp.asarray(x, dtype=getattr(xp, dtype)) for x in arrays)
    identity = stx.diag(xp.ones(4, dtype=getattr(xp, dtype)))
    return stx.compute(stx.logabsdet(stx.factor(identity + stx.dense(u) @ stx.dense(v + t * dv))))


def _mixed_derivatives(dtype):
    _, b, c = MIXED[dtype]
    return 2.0 ** (b + c - 1), -(2.0 ** (2 * (b + c - 1)))


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_a_small_entry_of_u_keeps_its_mixed_term(dtype):
    def loss(t):
        return _mixed_case(dtype, t, jnp)

    _assert_jax(loss, dtype, 0, *_mixed_derivatives(dtype))


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_a_unit_row_beside_an_unbalanced_update_keeps_the_derivatives(dtype):
    def loss(t):
        return _outlying_case(dtype, t, jnp, unit=True)

    _assert_jax(loss, dtype, 1, 7 / 9, -49 / 81)


def _wide_case(t, xp):
    """log |det(2⁶⁴ I + U V)| = 256 log 2 + log(2 + 2⁻⁴⁸ t) in float32, for U = (2⁹⁶, 1, 0,
    0)ᵀ and V = (2⁻³², 2¹⁶ t, 0, 0): 2⁻⁴⁹ and −2⁻⁹⁸ at t = 0."""
    arrays = ([[2.0**96], [1], [0], [0]], [[2.0**-32, 0, 0, 0]], [[0, 2.0**16, 0, 0]])
    u, v, dv = (xp.asarray(x, dtype=xp.float32) for x in arrays)
    wide = stx.diag(xp.full((4,), 2.0**64, dtype=xp.float32))
    return stx.compute(stx.logabsdet(stx.factor(wide + stx.dense(u) @ stx.dense(v + t * dv))))


def test_a_wide_diagonal_keeps_the_mixed_term_of_its_update():
    _assert_jax(lambda t: _wide_case(t, jnp), "float32", 0, 2.0**-49, -(2.0**-98))


def _envelope_case(a, t, xp):
    """log |det(I + U V)| = log(2 + 2¹⁰ t) in float32, for U = (2ᵃ, 2²⁰, 0, 0)ᵀ and V = (2⁻ᵃ,
    2⁻¹⁰ t, 0, 0): 2⁹ and −2¹⁸ at t = 0."""
    arrays = ([[2.0**a], [2.0**20], [0], [0]], [[2.0**-a, 0, 0, 0]], [[0, 2.0**-10, 0, 0]])
    u, v, dv = (xp.asarray(x, dtype=xp.float32) for x in arrays)
    identity = stx.diag(xp.ones(4, dtype=xp.float32))
    return stx.compute(stx.logabsdet(stx.factor(identity + stx.dense(u) @ stx.dense(v + t * dv))))


def test_an_update_within_the_envelope_keeps_its_curvature():
    _assert_jax(lambda t: _envelope_case(60, t, jnp), "float32", 0, 2.0**9, -(2.0**18))


def _congruent_case(case, t, xp):
    """log |det(D + U V)| = 4 m log 2 + log(2 + σ t) in float32 for σ = 2ᵇ⁺ʰ⁻ᵐ."""
    m, a, b, c, h = CONGRUENT[case]
    arrays = ([[2.0**a], [2.0**b], [0], [0]], [[2.0**c, 0, 0, 0]], [[0, 2.0**h, 0, 0]])
    u, v, dv = (xp.asarray(x, dtype=xp.float32) for x in arrays)
    scaled = stx.diag(xp.full((4,), 2.0**m, dtype=xp.float32))
    return stx.compute(stx.logabsdet(stx.factor(scaled + stx.dense(u) @ stx.dense(v + t * dv))))


def _congruent_derivatives(case):
    m, _, b, _, h = CONGRUENT[case]
    slope = 2.0 ** (b + h - m)
    return slope / 2, -(slope**2) / 4


@pytest.mark.parametrize("case", tuple(CONGRUENT))
def test_a_scaled_diagonal_keeps_the_units_of_the_variations(case):
    def loss(t):
        return _congruent_case(case, t, jnp)

    _assert_jax(loss, "float32", 0, *_congruent_derivatives(case))


def _flushed_case(dtype, swap, t, xp):
    """log |det(4 I + U V)| = 4 log 4 + log(2 + t / 4) for U = (2⁻ᵃ, 2ᵃ t, 0, 0)ᵀ and
    V = (2ᵇ, 2⁻ᵃ, 0, 0), or for U = (2ᵇ, 2⁻ᵃ, 0, 0)ᵀ and V = (2⁻ᵃ, 2ᵃ t, 0, 0) if `swap`:
    1/8 and −1/64 at t = 0."""
    a, b = FLUSHED[dtype]
    fixed, varied = [2.0**-a, 0, 0, 0], [0, 2.0**a, 0, 0]
    other = [2.0**b, 2.0**-a, 0, 0]
    dtype = getattr(xp, dtype)
    fixed, varied, other = (xp.asarray(x, dtype=dtype) for x in (fixed, varied, other))
    moving = fixed + t * varied
    u, v = (other, moving) if swap else (moving, other)
    scaled = stx.diag(xp.full((4,), 4.0, dtype=dtype))
    update = stx.dense(u[:, None]) @ stx.dense(v[None, :])
    return stx.compute(stx.logabsdet(stx.factor(scaled + update)))


@pytest.mark.parametrize("swap", (False, True))
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_a_bordered_row_reads_its_actions_from_the_bordered_system(dtype, swap):
    def loss(t):
        return _flushed_case(dtype, swap, t, jnp)

    _assert_jax(loss, dtype, 0, 1 / 8, -1 / 64)


def test_an_update_past_the_envelope_has_no_curvature():
    def loss(t):
        return _envelope_case(120, t, jnp)

    point, one, close = jnp.zeros((), "float32"), jnp.ones((), "float32"), _closeness("float32")
    with stx.use_backend("jax"):
        close(jax.grad(loss)(point), 2.0**9)
        close(jax.jvp(loss, (point,), (one,))[1], 2.0**9)
        for order in ORDERS.values():
            assert np.isnan(order(loss, point, one))
        assert np.isnan(jax.jit(jax.hessian(loss))(point))
        assert np.isnan(jax.vmap(jax.hessian(loss))(jnp.stack((point, point)))).all()


@pytest.mark.parametrize("definite", (True, False))
def test_nested_maps_differentiate_each_lane(definite):
    def lane(t):
        a = (1 + t) * jnp.eye(2)
        f = stx.factor(stx.dense(a, PD) if definite else stx.dense(a))
        return jnp.sum(stx.compute(stx.solve(f, jnp.ones(2))))

    # Each lane is 2 / (1 + t), with second derivative 4 / (1 + t)³.
    def curvature(t):
        return 4 / (1 + t) ** 3

    with stx.use_backend("jax"):
        for size in (2, 3):
            p = jnp.linspace(0.5, 1.0, size)
            hessian = jax.jacrev(jax.jacfwd(lambda q: jax.vmap(lane)(q).sum()))(p)
            _close(hessian, jnp.diag(curvature(p)))
        for shape in ((2, 4), (3, 2)):
            grid = jnp.linspace(0.2, 1.0, shape[0] * shape[1]).reshape(shape)

            def total(q):
                return jax.vmap(jax.vmap(lane))(q).sum()

            for order in ORDERS.values():
                _close(order(total, grid, jnp.cos(grid)), curvature(grid) * jnp.cos(grid))


def test_banded_handles_solve_and_refuse_determinants():
    off = jnp.full(3, 0.2)
    d = jnp.arange(2.0, 6.0)

    def solve(x):
        f = stx.factor(stx.banded((x, off, off), (0, -1, 1), PD))
        return jnp.sum(jnp.sin(stx.compute(stx.solve(f, jnp.ones(4)))))

    def reference(x):
        a = jnp.diag(x) + jnp.diag(off, 1) + jnp.diag(off, -1)
        return jnp.sum(jnp.sin(jnp.linalg.solve(a, jnp.ones(4))))

    def logdet(x):
        f = _factor(stx.banded((x, off, off), (0, -1, 1), PD))
        return stx.compute(stx.logdet(f))

    with stx.use_backend("jax"):
        for order in (_hvp, _reverse_hvp):
            _close(order(solve, d, jnp.cos(d)), _hvp(reference, d, jnp.cos(d)))
            with pytest.raises(stx.Unsupported, match="structured Jacobi variation"):
                order(logdet, d, jnp.cos(d))


@pytest.mark.torch
@pytest.mark.parametrize("structure", STRUCTURES)
def test_torch_double_backward_through_a_handle(structure):
    torch = pytest.importorskip("torch")
    p, dp = (torch.tensor(np.asarray(x)) for x in STRUCTURES[structure][:2])
    b, db = (torch.tensor(np.asarray(x)) for x in (B, DB))
    other, update = (torch.tensor(np.asarray(x)) for x in (OTHER, U))
    build, matrix = {
        "dense": (lambda a: stx.dense(a, PD), lambda a: a),
        "diagonal": (lambda d: stx.diag(d, PD), torch.diag),
        "kronecker": (
            lambda s: stx.kron(stx.dense(s, PD), stx.dense(other, PD)),
            lambda s: torch.kron(s, other),
        ),
        "woodbury": (
            lambda d: stx.diag(d, PD) + stx.low_rank(update),
            lambda d: torch.diag(d) + update @ update.T,
        ),
    }[structure]

    # Each query is a plan with one scalar output.
    def loss(q, rhs):
        f = _factor(build(q))
        fit = stx.compute(stx.quadratic_form(stx.inv(f), rhs))
        return torch.sin(fit) + stx.compute(stx.logdet(f))

    def reference(q, rhs):
        a = matrix(q)
        return torch.sin(rhs @ torch.linalg.solve(a, rhs)) + torch.linalg.slogdet(a)[1]

    def double_backward(f):
        q, rhs = p.clone().requires_grad_(), b.clone().requires_grad_()
        gradients = torch.autograd.grad(f(q, rhs), (q, rhs), create_graph=True)
        return torch.autograd.grad(gradients, (q, rhs), (dp, db))

    with stx.use_backend("torch"):
        expected = double_backward(reference)
        for actual in (
            double_backward(loss),
            torch.autograd.functional.vhp(loss, (p, b), (dp, db))[1],
        ):
            for a, e in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-12)
        with pytest.raises(stx.Unsupported, match="third graph"):
            torch.autograd.functional.hvp(loss, (p, b), (dp, db))
        with pytest.raises(stx.Unsupported, match="second derivatives"):
            torch.func.jvp(torch.func.grad(lambda q: loss(q, b)), (p,), (dp,))
        # A solve has a vector result. PyTorch withholds its second derivatives.
        q = p.clone().requires_grad_()
        x = stx.compute(stx.solve(_factor(build(q)), b))
        (gradient,) = torch.autograd.grad((x**2).sum(), q, create_graph=True)
        with pytest.raises(stx.Unsupported, match="second derivatives of a Structax plan"):
            torch.autograd.grad(gradient, q, dp)


@pytest.mark.torch
@pytest.mark.parametrize("rank", (1, 2, 3))
def test_torch_update_handles_vary_their_thin_factors(rank):
    torch = pytest.importorskip("torch")
    params, direction, _, _ = _update_case("gram", rank)
    (d, u, _), (dd, du, _) = (
        tuple(torch.tensor(np.asarray(x)) for x in xs) for xs in (params, direction)
    )

    def loss(d, u):
        return stx.compute(stx.logdet(_factor(stx.diag(d, PD) + stx.low_rank(u))))

    def reference(d, u):
        return torch.linalg.slogdet(torch.diag(d) + u @ u.T)[1]

    def double_backward(f):
        q = (d.clone().requires_grad_(), u.clone().requires_grad_())
        gradients = torch.autograd.grad(f(*q), q, create_graph=True)
        return torch.autograd.grad(gradients, q, (dd, du))

    with stx.use_backend("torch"):
        for a, e in zip(double_backward(loss), double_backward(reference), strict=True):
            torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-12)


@pytest.mark.torch
def test_torch_small_pivot_keeps_its_second_derivative():
    torch = pytest.importorskip("torch")
    s = torch.zeros((), dtype=torch.float64, requires_grad=True)
    d = torch.cat(((1e-9 + s)[None], torch.ones(3, dtype=torch.float64)))
    update = torch.eye(4, dtype=torch.float64)[:, :1]
    with stx.use_backend("torch"):
        value = stx.compute(stx.logdet(_factor(stx.diag(d, PD) + stx.low_rank(update))))
        (gradient,) = torch.autograd.grad(value, s, create_graph=True)
        (curvature,) = torch.autograd.grad(gradient, s)
    # log det = log(1e-9 + s + 1) in s.
    torch.testing.assert_close(
        curvature, torch.tensor(-1 / (1 + 1e-9) ** 2, dtype=torch.float64), rtol=1e-12, atol=0
    )


@pytest.mark.torch
@pytest.mark.parametrize("sibling", ("exact", "estimated"))
def test_torch_refuses_double_backward_beside_a_sibling_output(sibling):
    torch = pytest.importorskip("torch")
    update = torch.tensor(np.asarray(U))
    rhs = torch.tensor(np.asarray(B))
    q = torch.tensor(np.asarray(D)).requires_grad_()
    with stx.use_backend("torch"):
        f = _factor(stx.diag(q, PD) + stx.low_rank(update))
        other = (
            stx.logdet(f)
            if sibling == "exact"
            else stx.logdet(f, method=stx.methods.SLQ(4, derivative="logdet"), key=torch.tensor(0))
        )
        fit = stx.compute((stx.quadratic_form(stx.inv(f), rhs), other))[0]
        (gradient,) = torch.autograd.grad(fit, q, create_graph=True)
        with pytest.raises(stx.Unsupported, match="second derivatives"):
            torch.autograd.grad(gradient.sum(), q)


@pytest.mark.torch
@pytest.mark.parametrize("tied", (False, True))
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_torch_rank_one_update_borders_its_cancelling_row(dtype, tied):
    torch = pytest.importorskip("torch")
    kind = getattr(torch, dtype)
    t, expected = _cancelling_row(dtype)
    s = torch.zeros((), dtype=kind, requires_grad=True)
    d = torch.cat(((t + s)[None], torch.tensor([t if tied else t / 10, 1.0, 1.0], dtype=kind)))
    update = torch.eye(4, dtype=kind)[:, :1]
    with stx.use_backend("torch"):
        value = stx.compute(stx.logdet(_factor(stx.diag(d, PD) + stx.low_rank(update))))
        (gradient,) = torch.autograd.grad(value, s, create_graph=True)
        (curvature,) = torch.autograd.grad(gradient, s)
    rtol = 1e-5 if dtype == "float32" else 1e-12
    torch.testing.assert_close(curvature, torch.tensor(expected, dtype=kind), rtol=rtol, atol=0)


@pytest.mark.torch
@pytest.mark.parametrize("case", LEVERAGES)
def test_torch_signed_leverage_cancels_nothing(case):
    torch = pytest.importorskip("torch")
    d, left, right = (torch.tensor(np.asarray(x)) for x in LEVERAGES[case])
    direction = torch.cos(torch.arange(d.shape[0], dtype=torch.float64))

    def loss(d):
        f = stx.factor(stx.diag(d) + stx.dense(left) @ stx.dense(right))
        return stx.compute(stx.logabsdet(f))

    def reference(d):
        return torch.linalg.slogdet(torch.diag(d).to(left.dtype) + left @ right)[1]

    def derivatives(f):
        q = d.clone().requires_grad_()
        (gradient,) = torch.autograd.grad(f(q), q, create_graph=True)
        return gradient.detach(), torch.autograd.grad(gradient, q, direction)[0]

    with stx.use_backend("torch"):
        for a, e in zip(derivatives(loss), derivatives(reference), strict=True):
            torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-12)


@pytest.mark.torch
@pytest.mark.parametrize("index", (0, 3))
@pytest.mark.parametrize("kind", ("gram", "general"))
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_torch_bordered_row_stays_in_range_at_a_large_scale(dtype, kind, index):
    size = "large"
    torch = pytest.importorskip("torch")
    t = torch.ones((), dtype=getattr(torch, dtype), requires_grad=True)
    with stx.use_backend("torch"):
        value = _scaled_case(dtype, size, kind, index, t, torch)
        (gradient,) = torch.autograd.grad(value, t, create_graph=True)
        (curvature,) = torch.autograd.grad(gradient, t)
    rtol = 1e-5 if dtype == "float32" else 1e-12
    np.testing.assert_allclose(gradient.detach().numpy(), 7 / 9, rtol=rtol)
    np.testing.assert_allclose(curvature.numpy(), -49 / 81, rtol=rtol)


@pytest.mark.torch
@pytest.mark.parametrize("index", (0, 3))
@pytest.mark.parametrize("kind", ("gram", "general"))
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_torch_bordered_row_stays_in_range_at_a_small_scale(dtype, kind, index):
    # The handle is formed inside the differentiated function, so a zero bar carried
    # into its formation would meet a division by a tiny entry.
    def make(t, torch):
        return _scaled_case(dtype, "small", kind, index, t, torch)

    _assert_torch(make, dtype, 1, 7 / 9, -49 / 81)


@pytest.mark.torch
@pytest.mark.parametrize(("dtype", "size", "index", "skew"), UNBALANCED)
def test_torch_update_held_unbalanced_keeps_its_derivatives(dtype, size, index, skew):
    def make(t, torch):
        return _scaled_case(dtype, size, "general", index, t, torch, skew)

    _assert_torch(make, dtype, 1, 7 / 9, -49 / 81)


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_torch_bordered_row_cancels_without_rounding(dtype):
    _assert_torch(lambda t, torch: _cancelled_case(dtype, t, torch), dtype, 0, 1, -1)


@pytest.mark.torch
@pytest.mark.parametrize("case", tuple(TERMS))
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_torch_term_balanced_within_its_room_keeps_its_derivatives(dtype, case):
    def make(t, torch):
        return _term_case(dtype, case, t, torch)

    _assert_torch(make, dtype, 0, *_term_derivatives(dtype, case))


@pytest.mark.torch
def test_torch_leaf_storage_of_a_rebuilt_handle_has_a_zero_bar():
    torch = pytest.importorskip("torch")
    from torch.utils._pytree import tree_flatten, tree_unflatten

    with stx.use_backend("torch"):
        handle = stx.factor(stx.dense(2 * torch.eye(3, dtype=torch.float64), PD))
        leaves, tree = tree_flatten(handle)
        leaves = [x.detach().clone().requires_grad_(x.is_floating_point()) for x in leaves]
        floating = [x for x in leaves if x.requires_grad]
        value = stx.compute(stx.logdet(tree_unflatten(leaves, tree)))
        bars = torch.autograd.grad(value, floating, create_graph=True)
    # The operator's own array comes first: d log det A / dA = A⁻ᵀ = I / 2.
    torch.testing.assert_close(bars[0], torch.eye(3, dtype=torch.float64) / 2)
    assert len(bars) > 1
    assert all(not bar.any() for bar in bars[1:])


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_torch_part_outside_the_middle_half_keeps_the_balance(dtype):
    _assert_torch(lambda t, torch: _outlying_case(dtype, t, torch), dtype, 1, 7 / 9, -49 / 81)


@pytest.mark.torch
def test_torch_small_imaginary_part_bounds_the_balance():
    _assert_torch(lambda t, torch: _complex_case(t, torch), "float32", 0, 2.0**-101, 0.25)


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_torch_balance_stops_at_a_quarter_of_the_range(dtype):
    def make(t, torch):
        return _capped_case(dtype, t, torch)

    _assert_torch(make, dtype, 0, 0.0, _capped_curvature(dtype))


@pytest.mark.torch
def test_torch_leaf_storage_of_a_rebuilt_handle_has_a_zero_mixed_term():
    torch = pytest.importorskip("torch")
    from torch.utils._pytree import tree_flatten, tree_unflatten

    with stx.use_backend("torch"):
        handle = stx.factor(stx.dense(2 * torch.eye(3, dtype=torch.float64), PD))
        leaves, tree = tree_flatten(handle)
        leaves = [x.detach().clone().requires_grad_(x.is_floating_point()) for x in leaves]
        floating = [x for x in leaves if x.requires_grad]
        value = stx.compute(stx.logdet(tree_unflatten(leaves, tree)))
        (bar, *_) = torch.autograd.grad(value, floating, create_graph=True)
        mixed = torch.autograd.grad(bar.sum(), floating)
    # The sum of A⁻ᵀ varies as −A⁻ᵀ 1 1ᵀ A⁻ᵀ, which is −1/4 in every entry at A = 2 I.
    torch.testing.assert_close(mixed[0], -torch.ones(3, 3, dtype=torch.float64) / 4)
    assert len(mixed) > 1
    assert all(not m.any() for m in mixed[1:])


@pytest.mark.torch
@pytest.mark.parametrize(("dtype", "e"), EDGES)
def test_torch_part_near_the_middle_half_keeps_the_derivatives(dtype, e):
    def make(t, torch):
        return _outlying_case(dtype, t, torch, e)

    _assert_torch(make, dtype, 1, 7 / 9, -49 / 81)


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_torch_small_entry_of_u_keeps_its_mixed_term(dtype):
    def make(t, torch):
        return _mixed_case(dtype, t, torch)

    _assert_torch(make, dtype, 0, *_mixed_derivatives(dtype))


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_torch_unit_row_beside_an_unbalanced_update_keeps_the_derivatives(dtype):
    def make(t, torch):
        return _outlying_case(dtype, t, torch, unit=True)

    _assert_torch(make, dtype, 1, 7 / 9, -49 / 81)


@pytest.mark.torch
def test_torch_wide_diagonal_keeps_the_mixed_term_of_its_update():
    _assert_torch(lambda t, torch: _wide_case(t, torch), "float32", 0, 2.0**-49, -(2.0**-98))


@pytest.mark.torch
def test_torch_update_within_the_envelope_keeps_its_curvature():
    def make(t, torch):
        return _envelope_case(60, t, torch)

    _assert_torch(make, "float32", 0, 2.0**9, -(2.0**18))


@pytest.mark.torch
def test_torch_update_past_the_envelope_has_no_curvature():
    torch = pytest.importorskip("torch")
    t = torch.zeros((), dtype=torch.float32, requires_grad=True)
    with stx.use_backend("torch"):
        (first,) = torch.autograd.grad(_envelope_case(120, t, torch), t, create_graph=True)
        (second,) = torch.autograd.grad(first, t)
    _closeness("float32")(first.detach().numpy(), 2.0**9)
    assert torch.isnan(second)


@pytest.mark.torch
@pytest.mark.parametrize("case", tuple(CONGRUENT))
def test_torch_scaled_diagonal_keeps_the_units_of_the_variations(case):
    def make(t, torch):
        return _congruent_case(case, t, torch)

    _assert_torch(make, "float32", 0, *_congruent_derivatives(case))


@pytest.mark.torch
@pytest.mark.parametrize("swap", (False, True))
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_torch_bordered_row_reads_its_actions_from_the_bordered_system(dtype, swap):
    def make(t, torch):
        return _flushed_case(dtype, swap, t, torch)

    _assert_torch(make, dtype, 0, 1 / 8, -1 / 64)
