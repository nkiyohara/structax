"""General HODLR systems through two-sided Woodbury elimination, and its refusals."""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array
from support.hierarchical import LIMITS, make_hodlr

import structax as stx
from structax.families.hierarchical import HODLRWoodbury, hodlr

ORIENTATIONS = {
    "plain": (lambda a: a, lambda a: a),
    "transpose": (lambda a: a.T, lambda a: a.T),
    "adjoint": (lambda a: a.H, lambda a: a.conj().T),
    "conjugate": (lambda a: a.conj(), lambda a: a.conj()),
}


def names(plan):
    return {rule.name for rule in plan.rules_used}


def answer(query, limits=LIMITS):
    plan = stx.plan(query, limits=limits)
    result = plan.results(query)
    assert np.all(to_host_array(result.ok)), (result.status, plan.explain())
    return result.value, plan


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize(
    ("levels", "dtype", "nonuniform"), [(1, np.float64, False), (2, np.complex128, True)]
)
def test_solve_and_determinant(backend, orientation, levels, dtype, nonuniform):
    args, matrix = make_hodlr(levels, dtype, general=True, nonuniform=nonuniform)
    orient, reference = ORIENTATIONS[orientation]
    a, dense = orient(hodlr(*backend.array(args))), reference(matrix)
    rhs = np.random.default_rng(2).normal(size=(len(dense), 2)).astype(dtype)
    x, plan = answer(stx.solve(a, backend.array(rhs)))
    assert {"hodlr_woodbury", "solve_hodlr_woodbury"} <= names(plan)
    assert plan.relied_on == ()
    np.testing.assert_allclose(to_host_array(x), np.linalg.solve(dense, rhs), atol=1e-13)
    (sign, magnitude), plan = answer(stx.slogdet(a))
    assert {"hodlr_woodbury", "slogdet_hodlr_woodbury"} <= names(plan)
    expected = np.linalg.slogdet(dense)
    np.testing.assert_allclose(to_host_array(sign), expected[0], atol=1e-13)
    np.testing.assert_allclose(to_host_array(magnitude), expected[1], atol=1e-12)
    value, _ = answer(stx.logabsdet(a))
    np.testing.assert_allclose(to_host_array(value), expected[1], atol=1e-12)


@pytest.mark.slow
def test_deep_complex_tree():
    args, matrix = make_hodlr(4, np.complex128, general=True, nonuniform=True)
    with stx.use_backend("numpy"):
        a = hodlr(*args)
        rhs = np.ones((len(matrix), 2))
        np.testing.assert_allclose(
            answer(stx.solve(a, rhs))[0], np.linalg.solve(matrix, rhs), atol=1e-12
        )
        np.testing.assert_allclose(answer(stx.slogdet(a))[0], np.linalg.slogdet(matrix))


def test_hermitian_indefinite_and_odd_trees():
    rng = np.random.default_rng(6)
    blocks = [
        np.diag(rng.normal(size=n)) + 3 * (-1) ** i * np.eye(n) for i, n in enumerate((2, 3, 2))
    ]
    u, v = rng.normal(size=(2, 1)), rng.normal(size=(3, 1))
    p, q = rng.normal(size=(5, 2)), rng.normal(size=(2, 2))
    left = np.block([[blocks[0], u @ v.T], [v @ u.T, blocks[1]]])
    matrix = np.block([[left, p @ q.T], [q @ p.T, blocks[2]]])
    with stx.use_backend("numpy"):
        a = hodlr(blocks, (((u, v),), ((p, q),)), stx.hermitian)
        x, plan = answer(stx.solve(a, np.ones(7)))
        np.testing.assert_allclose(x, np.linalg.solve(matrix, np.ones(7)), atol=1e-12)
        assert "hodlr_woodbury" in names(plan)
        sign, magnitude = answer(stx.slogdet(a))[0]
        np.testing.assert_allclose((sign, magnitude), np.linalg.slogdet(matrix), atol=1e-12)
        assert sign == -1


@pytest.mark.parametrize("ranks", [(0, 0), (0, 2), (2, 0)])
def test_missing_interactions(ranks):
    rng = np.random.default_rng(4)
    d, e = rng.normal(size=(3, 3)) + 3 * np.eye(3), rng.normal(size=(4, 4)) + 3 * np.eye(4)
    upper = rng.normal(size=(3, ranks[0])), rng.normal(size=(4, ranks[0]))
    lower = rng.normal(size=(4, ranks[1])), rng.normal(size=(3, ranks[1]))
    matrix = np.block([[d, upper[0] @ upper[1].T], [lower[0] @ lower[1].T, e]])
    with stx.use_backend("numpy"):
        a = hodlr((d, e), (((upper, lower),),))
        for op, dense in ((a, matrix), (a.T, matrix.T)):
            np.testing.assert_allclose(
                answer(stx.solve(op, np.eye(7)))[0], np.linalg.inv(dense), atol=1e-12
            )
        np.testing.assert_allclose(answer(stx.slogdet(a))[0], np.linalg.slogdet(matrix))


def test_solve_and_determinant_share_one_factorization():
    args, matrix = make_hodlr(2, np.float64, general=True)
    with stx.use_backend("numpy"):
        a = hodlr(*args)
        query = (stx.solve(a, np.ones(len(matrix))), stx.slogdet(a), stx.solve(a.T, np.ones(12)))
        plan = stx.plan(query, limits=LIMITS)
        results = plan.results(query)
        assert all(result.ok for result in results)
        # Four leaves and three sibling cores.
        assert [ins.op for ins in plan._program.body].count("lu") == 7


def test_shifted_and_summed_trees_inherit_the_elimination():
    args, matrix = make_hodlr(2, np.float64, general=True)
    with stx.use_backend("numpy"):
        a = hodlr(*args)
        shifted = 2 * a + stx.diag(np.arange(12.0)) + a.T
        dense = 2 * matrix + np.diag(np.arange(12.0)) + matrix.T
        x, plan = answer(stx.solve(shifted, np.ones(12)))
        assert {"sum_hodlr", "hodlr_woodbury"} <= names(plan)
        np.testing.assert_allclose(x, np.linalg.solve(dense, np.ones(12)), atol=1e-12)
        np.testing.assert_allclose(answer(stx.slogdet(shifted))[0], np.linalg.slogdet(dense))


def test_positive_definite_trees_keep_their_cholesky():
    args, _ = make_hodlr(2, np.float64)
    with stx.use_backend("numpy"):
        _, plan = answer(stx.solve(hodlr(*args), np.ones(12)))
    assert "hodlr_cholesky" in names(plan) and "hodlr_woodbury" not in names(plan)


def rejected(a, *, limits=LIMITS):
    """Every answer through the factor is NaN with a failed status."""
    n = a.shape[0]
    queries = (
        stx.solve(a, np.stack((np.ones(n), np.zeros(n)), axis=1)),
        stx.solve(a.H, np.ones(n)),
        stx.slogdet(a),
        stx.logabsdet(a),
    )
    with np.errstate(all="ignore"):
        for query in queries:
            plan = stx.plan(query, limits=limits)
            assert "hodlr_woodbury" in names(plan)
            result = plan.results(query)
            assert not np.any(result.ok), (query, result)
            assert np.all(np.isin(result.status, (stx.Status.UNRESOLVED, stx.Status.VIOLATED)))
            value = result.value if isinstance(result.value, tuple) else (result.value,)
            assert all(np.all(np.isnan(v)) for v in value), (query, result)


def coupled(d, e, u, v, p, q):
    upper, lower = u @ v.conj().T, p @ q.conj().T
    return hodlr((d, e), ((((u, v), (p, q)),),)), np.block([[d, upper], [lower, e]])


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("kind", ["zero", "deficient", "rounded"])
def test_singular_leaf_is_refused_or_replaced(complex_values, position, kind):
    # The whole matrix is well conditioned. Only one diagonal leaf is singular.
    rng = np.random.default_rng(21)
    unit = np.eye(2) * (1j if complex_values else 1)
    q = np.linalg.qr(
        rng.normal(size=(2, 2)) + (1j * rng.normal(size=(2, 2)) if complex_values else 0)
    )[0]
    leaf = {
        "zero": np.zeros((2, 2)),
        "deficient": np.ones((2, 2)),
        "rounded": q @ np.diag([1.0, 1e-17]) @ q.conj().T,
    }[kind].astype(unit.dtype)
    leaves = [leaf, 0.5 * unit] if position == 0 else [0.5 * unit, leaf]
    with stx.use_backend("numpy"):
        a, dense = coupled(*leaves, 2 * unit, np.eye(2), 3 * unit, np.eye(2))
        assert np.linalg.cond(dense) < 100
        rejected(a)
        # A pivoted whole factorization needs no invertible leaf and is used when it fits.
        x, plan = answer(stx.solve(a, np.ones(4)), stx.Limits(max_dense_entries=16))
        assert "hodlr_woodbury" not in names(plan)
        np.testing.assert_allclose(x, np.linalg.solve(dense, np.ones(4)), atol=1e-12)
        value, _ = answer(stx.slogdet(a), stx.Limits(max_dense_entries=16))
        np.testing.assert_allclose(value, np.linalg.slogdet(dense), atol=1e-12)


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("gap", [0.0, 1e-17, 1e-16, 4e-16])
def test_singular_core_is_refused(complex_values, gap):
    # det K = 1 − g₁ g₂ vanishes while both leaves are the identity.
    phase = 1j if complex_values else 1.0
    u = np.array([[1.0], [0.0]]) * phase
    with stx.use_backend("numpy"):
        a, dense = coupled(
            np.eye(2) * phase, np.eye(2) * phase, u, u / phase, u * (1 + gap), u / phase
        )
        assert np.linalg.cond(dense) > 1e15
        rejected(a)
        if gap == 0:
            # A limit that admits the whole matrix uses pivoted dense LU instead.
            with np.errstate(all="ignore"):
                query = stx.solve(a, np.ones(4))
                assert not stx.results(query, limits=stx.Limits(max_dense_entries=16)).ok


def test_deep_singular_core_is_refused():
    # The failing sibling pair is below the root of an otherwise regular tree.
    e = np.array([[1.0], [0.0]])
    zero = np.zeros((4, 1))
    with stx.use_backend("numpy"):
        pair = ((e, e), (e, e))
        small = ((0.1 * e, e), (0.1 * e, e))
        a = hodlr((np.eye(2),) * 4, ((small, pair), (((zero, zero), (zero, zero)),)))
        rejected(a)


STRICT = stx.Limits(max_dense_entries=0)


def refused_without_residuals(a):
    rejected(a, limits=STRICT)
    n = a.shape[0]
    with np.errstate(all="ignore"):
        for query in (
            stx.solve(a, np.stack((np.ones(n), np.zeros(n)), axis=1)),
            stx.solve(a.H, np.ones(n)),
            stx.slogdet(a),
            stx.logabsdet(a),
        ):
            result = stx.results(query, limits=STRICT, verify_residuals=False)
            assert np.all(result.status == stx.Status.UNRESOLVED), (query, result)
            value = result.value if isinstance(result.value, tuple) else (result.value,)
            assert all(np.all(np.isnan(v)) for v in value), query


def agrees(a, dense):
    n = len(dense)
    for verify in (True, False):
        for query, reference in (
            (stx.solve(a, np.arange(1.0, n + 1)), np.linalg.solve(dense, np.arange(1.0, n + 1))),
            (stx.slogdet(a), np.linalg.slogdet(dense)),
            (stx.logabsdet(a), np.linalg.slogdet(dense)[1]),
        ):
            result = stx.results(query, limits=STRICT, verify_residuals=verify)
            assert result.ok, (query, result)
            np.testing.assert_allclose(result.value, reference, rtol=1e-8)


@pytest.mark.parametrize("first", [True, False])
def test_dependent_rows_of_unequal_scale_in_a_leaf(first):
    # Row one is exactly 49 times row three, but elimination rounds 1/49.
    leaf = np.array([[49.0, 49.0, 0.0], [0.0, 1e-7, 1.0], [1.0, 1.0, 0.0]])
    zero = np.zeros((3, 1))
    with stx.use_backend("numpy"):
        for shift in (0.0, 1.0):
            block = leaf.copy()
            block[2, 1] += shift
            d, e = (block, np.eye(3)) if first else (np.eye(3), block)
            a, dense = coupled(d, e, zero, zero, zero, zero)
            agrees(a, dense) if shift else refused_without_residuals(a)


def cancelling_core(size, middle):
    """A sibling pair over identity leaves whose core has determinant 1 − `middle`."""
    e = np.array([[1.0], [0.0], [0.0]])
    v = np.array([[size], [middle], [-size]])
    return coupled(np.eye(3), np.eye(3), np.ones((3, 1)), e, e, v)


def test_core_lost_to_cancellation_is_refused_by_every_consumer():
    with stx.use_backend("numpy"):
        refused_without_residuals(cancelling_core(2.0**54, 1.0)[0])
        agrees(*cancelling_core(2.0**10, 3.0))


def below_root(a, dense, depth):
    """Place a tree last among `depth` levels of uncoupled identity siblings."""
    n = a.diagonal_blocks[0].shape[0]
    blocks, levels = list(a.diagonal_blocks), [list(x) for x in a.off_diagonal]
    for _ in range(depth):
        count = len(blocks)
        flat = [np.zeros((n * 2**i, 1)) for i in range(len(levels))]
        levels = [[((z, z), (z, z))] * len(x) + x for x, z in zip(levels, flat)]
        blocks = [np.eye(n)] * count + blocks
        wide = np.zeros((n * count, 1))
        levels.append([((wide, wide), (wide, wide))])
        empty = np.zeros_like(dense)
        dense = np.block([[np.eye(len(dense)), empty], [empty, dense]])
    return hodlr(tuple(blocks), tuple(map(tuple, levels))), dense


@pytest.mark.parametrize("depth", [1, 2])
def test_core_lost_to_cancellation_below_the_root(depth):
    with stx.use_backend("numpy"):
        a, _ = below_root(*cancelling_core(2.0**54, 1.0), depth)
        refused_without_residuals(a)
        agrees(*below_root(*cancelling_core(2.0**10, 3.0), depth))


def cancelling_dual(size, middle, *, adjoint=False):
    """A sibling pair with determinant 1 − `middle`², whose adjoint leaf solve cancels the
    one entry that carries the error of the primal solve."""
    leaf = np.eye(7)
    leaf[:3, 3] = leaf[3, 4:] = 1
    t = [size, middle, -size]
    u, v = np.zeros((7, 1)), np.zeros((7, 1))
    u[4:, 0] = v[:3, 0] = t
    e = np.eye(7)[:, :1]
    if adjoint:
        return coupled(leaf.T, np.eye(7), v, e, e, u)
    return coupled(leaf, np.eye(7), u, e, e, v)


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("depth", [0, 1, 2])
def test_cancelled_dual_entry_does_not_hide_a_singular_core(adjoint, depth):
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        for middle in (1.0, 2.0):
            a, dense = cancelling_dual(2.0**56, middle, adjoint=adjoint)
            if middle == 1.0 and not adjoint:
                null = np.array([1, 1, 1, -1, 2.0**56, 1, -(2.0**56), -1, 0, 0, 0, 0, 0, 0])
                assert not np.any(dense @ null)
            a, dense = below_root(a, dense, depth)
            # The determinant 1 − 4 is not resolved either, so it is refused, not guessed.
            refused_without_residuals(a)
            for verify in (True, False):
                query = stx.solve(a, np.zeros(len(dense)))
                result = stx.results(query, limits=STRICT, verify_residuals=verify)
                assert result.status == stx.Status.UNRESOLVED and np.all(np.isnan(result.value))
        agrees(*below_root(*cancelling_dual(2.0**6, 2.0, adjoint=adjoint), depth))


def exact_determinant(matrix):
    rows = [[Fraction(float(x)) for x in row] for row in matrix]
    value = Fraction(1)
    for j in range(len(rows)):
        pivot = next((i for i in range(j, len(rows)) if rows[i][j]), None)
        if pivot is None:
            return Fraction(0)
        if pivot != j:
            rows[j], rows[pivot] = rows[pivot], rows[j]
            value = -value
        value *= rows[j][j]
        for row in rows[j + 1 :]:
            factor = row[j] / rows[j][j]
            if factor:
                row[j:] = [x - factor * y for x, y in zip(row[j:], rows[j][j:])]
    return value


def test_determinant_digits_lost_in_an_ill_conditioned_core_are_refused():
    # The matrix is regular, but its core loses about fifteen digits to its own rounding.
    d = np.array([[1.0, 2, -1, 0], [0, 0, 1, -1], [0, 0, 0, 1], [0, 1, 2, 2]])
    e = np.array([[0, 0, 0, 2**-4], [0, 32, -32, 0], [2**-12, 0, -(2**-11), 2**-11]])
    e = np.vstack((e, [0.0, 0.0, 2.0**19, 0.0]))
    u = np.array([[-2.0, 0], [-2, -1], [1, -2], [-1, 2]])
    v = np.array([[-(2.0**49), 2], [2, -1], [-2, -2], [2.0**49, 0]])
    p = np.array([[1.0, 2], [2, 2], [2, -1], [0, 2]])
    q = np.array([[0.0, 2], [-2, 0], [2, 0], [-1, 1]])
    with stx.use_backend("numpy"):
        a, _ = coupled(d, e, u, v, p, q)
        result = stx.results(stx.slogdet(a), limits=STRICT)
    assert result.status == stx.Status.UNRESOLVED
    assert all(np.isnan(x) for x in result.value)


def lossy_leaf(gap):
    """A well conditioned core over a leaf whose last pivot is `gap` away from zero."""
    d = np.array([[3.0, 1.0], [1.0, 1 / 3 + gap]])
    first, second = np.eye(2)[:, :1], np.eye(2)[:, 1:]
    return coupled(d, np.diag([2.0**22, 2.0**22 * 4 / 3]), first, first, second, second)


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.parametrize("verify", [True, False])
def test_determinant_digits_lost_in_a_leaf_are_refused(adjoint, depth, verify):
    with stx.use_backend("numpy"):
        for gap, ok in ((2.0**-46, False), (2.0**-2, True)):
            a, dense = lossy_leaf(gap)
            exact = exact_determinant(dense)
            assert exact > 0
            if not ok:
                assert exact == Fraction(4605681218924226987, 4611686018427387904)
            a, _ = below_root(a, dense, depth)
            a = a.H if adjoint else a
            expected = float(np.log(float(exact)))
            for query in (stx.slogdet(a), stx.logabsdet(a)):
                result = stx.results(query, limits=STRICT, verify_residuals=verify)
                value = result.value if isinstance(result.value, tuple) else (result.value,)
                if ok:
                    assert result.ok
                    np.testing.assert_allclose(value[-1], expected, rtol=1e-14)
                    assert len(value) == 1 or value[0] == 1
                else:
                    assert result.status == stx.Status.UNRESOLVED
                    assert all(np.isnan(x) for x in value)


def test_a_lossy_leaf_determinant_does_not_refuse_the_solve():
    with stx.use_backend("numpy"):
        a, dense = lossy_leaf(2.0**-30)
        solution = np.array([1.0, -2.0, 0.5, 4.0])
        # The right-hand side is rounded, so compare through the exact rational solution.
        rhs = dense @ solution
        whole = exact_determinant(dense)
        exact = []
        for i in range(4):
            replaced = dense.copy()
            replaced[:, i] = rhs
            exact.append(float(exact_determinant(replaced) / whole))
        assert not stx.results(stx.slogdet(a), limits=STRICT).ok
        value, _ = answer(stx.solve(a, rhs), STRICT)
        np.testing.assert_allclose(value, exact, rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_large_well_conditioned_leaves_keep_their_determinant(dtype):
    rng = np.random.default_rng(41)
    n = 96
    d, e = ((rng.normal(size=(n, n)) / n**0.5 + 3 * np.eye(n)).astype(dtype) for _ in range(2))
    bases = [(rng.normal(size=(n, 2)) / n**0.5).astype(dtype) for _ in range(4)]
    with stx.use_backend("numpy"):
        a, dense = coupled(d, e, *bases)
        (sign, magnitude), _ = answer(stx.slogdet(a), STRICT)
    expected = np.linalg.slogdet(dense.astype(np.float64))
    assert sign == expected[0]
    np.testing.assert_allclose(magnitude, expected[1], rtol=1e3 * np.finfo(dtype).eps)


def test_accepted_determinants_agree_with_rational_arithmetic():
    # Unit triangular leaves and large cancelling entries lose whole components of
    # the primal and dual solutions, for singular and for regular matrices.
    rng = np.random.default_rng(37)
    answered = singular = 0
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        for trial in range(120):
            size = 2.0 ** rng.integers(0, 60)

            def leaf():
                x = np.eye(4) + np.triu(rng.integers(-1, 2, size=(4, 4)), 1)
                order = rng.permutation(4)
                return x[order] if trial % 2 else x[order].T

            def basis():
                x = rng.integers(-2, 3, size=(4, 1)).astype(float)
                i, j = rng.choice(4, size=2, replace=False)
                x[i], x[j] = size, -size
                return x

            small = [np.eye(4)[:, [i]] for i in rng.integers(0, 4, size=2)]
            d, e, u, q = leaf(), leaf(), basis(), basis()
            if trial % 3 == 0:
                # Make both interface entries one, so that the core is singular.
                e, small = np.eye(4), [np.eye(4)[:, :1]] * 2
                z = np.rint(np.linalg.inv(d)).astype(int).astype(object) @ u[:, 0].astype(int)
                for i in range(4):
                    if abs(z[i]) == 1:
                        rest = sum(int(q[j, 0]) * z[j] for j in range(4) if j != i)
                        q[i, 0] = z[i] * (1 - rest)
                        break
            a, dense = coupled(d, e, u, small[0], small[1], q)
            exact = exact_determinant(dense)
            singular += not exact
            result = stx.results(stx.slogdet(a), limits=STRICT, verify_residuals=False)
            solved = stx.results(stx.solve(a, np.zeros(8)), limits=STRICT, verify_residuals=False)
            if not exact:
                assert not result.ok and not solved.ok, dense
            elif result.ok:
                answered += 1
                sign, magnitude = result.value
                assert sign == (1 if exact > 0 else -1)
                np.testing.assert_allclose(magnitude, np.log(float(abs(exact))), atol=1e-6)
    assert answered > 20 and singular > 5


@pytest.mark.parametrize("complex_values", [False, True])
def test_exactly_singular_integer_trees_are_never_accepted(complex_values):
    # The null vector is an integer vector of the whole matrix, so the failure can appear
    # in the sibling core while both leaves are regular.
    rng = np.random.default_rng(31)

    def draw(shape):
        x = rng.integers(-5, 6, size=shape).astype(float)
        return x + 1j * rng.integers(-5, 6, size=shape) if complex_values else x

    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        for _ in range(25):
            e, u, p, q = draw((3, 3)), draw((3, 1)), draw((3, 1)), draw((3, 1))
            x, y = draw((3,)), draw((3,))
            x[0] = 1.0
            v = draw((3, 1))
            # Choose the first columns of both leaves so that M [x; y] = 0 exactly.
            d = draw((3, 3))
            d[:, 0] = -(d[:, 1:] @ x[1:] + u[:, 0] * np.vdot(v, y))
            y[0] = 1.0
            d[:, 0] = -(d[:, 1:] @ x[1:] + u[:, 0] * np.vdot(v, y))
            e[:, 0] = -(e[:, 1:] @ y[1:] + p[:, 0] * np.vdot(q, x))
            a, dense = coupled(d, e, u, v, p, q)
            assert not np.any(dense @ np.concatenate((x, y)))
            for query in (stx.solve(a, np.ones(6)), stx.slogdet(a)):
                result = stx.results(query, limits=STRICT, verify_residuals=False)
                assert result.status == stx.Status.UNRESOLVED, (dense, result)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_ill_conditioned_leaf_has_no_false_success(dtype):
    """Sweep a leaf towards singularity inside a well conditioned matrix."""
    rng = np.random.default_rng(12)

    def orthogonal():
        x = rng.normal(size=(4, 4))
        if np.dtype(dtype).kind == "c":
            x = x + 1j * rng.normal(size=(4, 4))
        return np.linalg.qr(x)[0]

    q, p, s, t = (orthogonal() for _ in range(4))
    real = np.finfo(dtype).dtype
    accepted = []
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        for exponent in range(17):
            d = q @ np.diag([1.0, 0.7, 0.5, 10.0**-exponent]) @ p
            e = s @ np.diag([1.0, 0.8, 0.9, 0.6]) @ t
            parts = [x.astype(dtype) for x in (d, e, q, s.conj().T, 0.9 * s, p.conj().T @ q)]
            a, dense = coupled(*parts)
            if np.linalg.cond(dense) > 1e3:
                continue
            rhs = np.ones(8, dtype)
            solve = stx.results(stx.solve(a, rhs), limits=LIMITS)
            wide = dense.astype(np.result_type(dtype, np.float64))
            tolerance = 1e3 * np.sqrt(np.finfo(real).eps)
            if solve.ok:
                np.testing.assert_allclose(
                    solve.value, np.linalg.solve(wide, rhs), atol=1e4 * np.finfo(real).eps
                )
            else:
                assert np.all(np.isnan(solve.value))
            determinant = stx.results(stx.slogdet(a), limits=LIMITS)
            accepted.append(bool(determinant.ok))
            if determinant.ok:
                for x, y in zip(determinant.value, np.linalg.slogdet(wide), strict=True):
                    np.testing.assert_allclose(x, y, atol=tolerance)
            else:
                assert all(np.isnan(x) for x in determinant.value)
    # The check must distinguish the two ends of the sweep.
    assert accepted[0] and not accepted[-1]
    assert accepted == sorted(accepted, reverse=True)


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_core_check_does_not_depend_on_the_split_of_a_block(scale):
    args, matrix = make_hodlr(1, np.float64, general=True)
    (d, e), (((upper, lower),),) = args
    with stx.use_backend("numpy"):
        a = hodlr((d, e), (((tuple(x * s for x, s in zip(upper, (scale, 1 / scale))), lower),),))
        np.testing.assert_allclose(
            answer(stx.solve(a, np.ones(6)))[0], np.linalg.solve(matrix, np.ones(6)), atol=1e-12
        )
        np.testing.assert_allclose(answer(stx.slogdet(a))[0], np.linalg.slogdet(matrix))


def test_failed_columns_stay_isolated():
    args, matrix = make_hodlr(2, np.float64, general=True)
    rhs = np.random.default_rng(1).normal(size=(12, 3))
    rhs[4, 1] = np.nan
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        result = stx.results(stx.solve(hodlr(*args), rhs), limits=LIMITS)
    np.testing.assert_array_equal(result.status == stx.Status.OK, [True, False, True])
    assert np.all(np.isnan(result.value[:, 1]))
    np.testing.assert_allclose(result.value[:, ::2], np.linalg.solve(matrix, rhs[:, ::2]))


@pytest.mark.parametrize("field", ["leaf", "column", "row"])
def test_nonfinite_entries_are_refused(field):
    args, _ = make_hodlr(1, np.float64, general=True)
    (d, e), (((upper, lower),),) = jax.tree.map(np.copy, args)
    {"leaf": d, "column": upper[0], "row": lower[1]}[field][0, 0] = np.nan
    with stx.use_backend("numpy"):
        rejected(hodlr((d, e), (((upper, lower),),)))


def test_dtype_is_preserved_in_single_precision():
    args, matrix = make_hodlr(2, np.float32, general=True)
    with stx.use_backend("numpy"):
        a = hodlr(*args)
        x, _ = answer(stx.solve(a, np.ones(12, np.float32)))
        sign, magnitude = answer(stx.slogdet(a))[0]
    assert x.dtype == sign.dtype == magnitude.dtype == np.float32
    np.testing.assert_allclose(x, np.linalg.solve(matrix, np.ones(12)), atol=1e-5)
    np.testing.assert_allclose(magnitude, np.linalg.slogdet(matrix)[1], atol=1e-4)


@pytest.mark.parametrize("complex_values", [False, True])
def test_derivatives_under_jit(complex_values):
    args, _ = make_hodlr(1, np.complex128 if complex_values else np.float64, general=True)
    args = jax.tree.map(jnp.asarray, args)
    rhs = jnp.linspace(-1.0, 1.0, 6)

    def dense(tree):
        (d, e), (((upper, lower),),) = tree
        return jnp.block([[d, upper[0] @ upper[1].conj().T], [lower[0] @ lower[1].conj().T, e]])

    def structured(tree, rhs):
        a = hodlr(*tree)
        x = stx.compute(stx.solve(a, rhs), limits=LIMITS)
        return jnp.sum(jnp.abs(x) ** 2) + stx.compute(stx.slogdet(a), limits=LIMITS)[1]

    def reference(tree, rhs):
        a = dense(tree)
        x = jnp.linalg.solve(a, rhs)
        return jnp.sum(jnp.abs(x) ** 2) + jnp.linalg.slogdet(a)[1]

    np.testing.assert_allclose(jax.jit(structured)(args, rhs), reference(args, rhs))
    actual = jax.jit(jax.grad(structured, argnums=(0, 1)))(args, rhs)
    expected = jax.grad(reference, argnums=(0, 1))(args, rhs)
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=1e-11), actual, expected)
    tangents = jax.tree.map(jnp.ones_like, (args, rhs))
    np.testing.assert_allclose(
        jax.jvp(structured, (args, rhs), tangents)[1],
        jax.jvp(reference, (args, rhs), tangents)[1],
    )


def test_work_grows_almost_linearly():
    def flops(levels):
        args, matrix = make_hodlr(levels, np.float64, general=True)
        with stx.use_backend("numpy"):
            query = stx.solve(hodlr(*args), np.ones(len(matrix)))
            cost = stx.plan(query, limits=LIMITS).cost()
            return float(cost.factor.flops), len(matrix)

    (small, n), (large, m) = flops(2), flops(4)
    assert large / small < (m / n) ** 2


def test_a_retained_factor_serves_every_orientation():
    args, matrix = make_hodlr(2, np.complex128, general=True)
    with stx.use_backend("numpy"):
        held = stx.factor(hodlr(*args), for_queries=(stx.solve, stx.slogdet), limits=LIMITS)
        assert isinstance(held.factorization, HODLRWoodbury)
        for orient, reference in ORIENTATIONS.values():
            op, dense = orient(held.factorization), reference(matrix)
            query = (stx.solve(op, np.ones(12)), stx.slogdet(op), stx.apply(op, np.ones(12)))
            plan = stx.plan(query, limits=LIMITS)
            assert "lu" not in {ins.op for ins in plan._program.body}
            solve, determinant, image = (result.value for result in plan.results(query))
            np.testing.assert_allclose(solve, np.linalg.solve(dense, np.ones(12)), atol=1e-12)
            np.testing.assert_allclose(determinant, np.linalg.slogdet(dense), atol=1e-12)
            np.testing.assert_allclose(image, dense @ np.ones(12), atol=1e-12)
