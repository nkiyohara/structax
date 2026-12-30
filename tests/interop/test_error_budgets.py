"""Evidence of composite matrices against dense references and exact arithmetic."""

import copy
import math
from dataclasses import dataclass, fields, replace
from fractions import Fraction

import numpy as np
import pytest

from structax import certification
from structax.interop.lean import (
    Budget,
    Enclosure,
    NormBounds,
    StabilityBounds,
    TcbTier,
    Verdict,
    _budgets,
    _enclosures,
)

F = Fraction


def _enclosure(lower, upper):
    return Enclosure(
        quantity="error", lower=F(lower), upper=F(upper), tcb_tier=TcbTier.INDEPENDENTLY_CHECKED
    )


def _spd(rng, n):
    a = rng.normal(size=(n, n))
    a = (a + a.T) / 8
    return a + np.diag(n + rng.uniform(size=n))


def _cases():
    """Each rule on its own and two nested trees, with the composite formed densely."""
    rng = np.random.default_rng(84)
    d, e = rng.uniform(1, 3, 4), -rng.uniform(1, 2, 3)
    a, b, c = _spd(rng, 4), _spd(rng, 3), rng.normal(size=(3, 3)) + 5 * np.eye(3)
    u, v = rng.normal(size=(4, 2)), rng.normal(size=(12, 1))
    eye3, eye4 = np.eye(3), np.eye(4)
    diagonal, dense = Budget.diagonal, Budget.dense
    block = np.zeros((7, 7))
    block[:4, :4], block[4:, 4:] = np.diag(d), c
    shifted = np.kron(a, b) + v @ v.T
    return {
        "diagonal": (diagonal(d), (d,), np.diag(d)),
        "negative": (diagonal(e), (e,), np.diag(e)),
        "dense": (dense(c), (c,), c),
        "rectangular": (dense(u), (u,), u),
        "product": (dense(a) @ diagonal(d), (a, d), a @ np.diag(d)),
        "low_rank": (diagonal(d).low_rank(dense(u)), (d, u), np.diag(d) + u @ u.T),
        "block": (Budget.block_diagonal(diagonal(d), dense(c)), (d, c), block),
        "kronecker": (dense(a).kronecker(dense(c)), (a, c), np.kron(a, c)),
        "kronecker_sum": (
            dense(a).kronecker_sum(diagonal(e)),
            (a, e),
            np.kron(a, eye3) + np.kron(eye4, np.diag(e)),
        ),
        "update_of_kronecker": (
            dense(a).kronecker(dense(b)).low_rank(dense(v)),
            (a, b, v),
            shifted,
        ),
        "product_of_blocks": (
            Budget.block_diagonal(diagonal(d), dense(c))
            @ Budget.block_diagonal(dense(b), dense(a)),
            (d, c, b, a),
            block @ np.block([[b, np.zeros((3, 4))], [np.zeros((4, 3)), a]]),
        ),
    }


CASES = _cases()


def _exact_dense(budget):
    """Entries of the composite matrix from its exact action on the unit vectors."""
    n = budget.shape[1]
    units = (tuple(F(int(i == j)) for i in range(n)) for j in range(n))
    return [list(row) for row in zip(*(budget._apply(x) for x in units), strict=True)]


@pytest.mark.parametrize("name", CASES)
def test_evidence_encloses_the_singular_values_of_the_dense_matrix(name):
    budget, _, dense = CASES[name]
    assert budget.shape == dense.shape
    values = np.linalg.svd(dense, compute_uv=False)
    slack = 1e-12 * values[0]
    assert float(budget.norm.lower) <= values[0] + slack
    assert values[0] <= float(budget.norm.upper) + slack
    if budget.stability is not None:
        assert float(budget.stability.singular_lower) <= values[-1] + slack
        if budget.stability.coercivity is not None:
            least = np.linalg.eigvalsh((dense + dense.T) / 2)[0]
            assert float(budget.stability.coercivity) <= least + slack
    assert not budget.symmetric or np.allclose(dense, dense.T)


def test_rules_keep_a_positive_bound_where_a_premise_survives():
    for name in CASES.keys() - {"rectangular", "negative"}:
        assert CASES[name][0].stability.inverse_upper > 0, name
    # Distance from singularity and coercivity differ for a negative definite matrix.
    negative = CASES["negative"][0].stability
    assert negative.coercivity < 0 < negative.min_singular
    assert CASES["rectangular"][0].stability is None


@pytest.mark.parametrize("name", CASES)
def test_the_action_agrees_with_the_dense_matrix_in_both_directions(name):
    budget, _, dense = CASES[name]
    entries = _exact_dense(budget)
    np.testing.assert_allclose(np.array(entries, float), dense, rtol=1e-12, atol=1e-12)
    m = budget.shape[0]
    y = tuple(F(i + 1, 3) for i in range(m))
    assert budget._apply(y, True) == tuple(
        sum((entries[i][j] * y[i] for i in range(m)), F()) for j in range(budget.shape[1])
    )


def test_each_rule_computes_its_law_in_exact_arithmetic():
    d, e = Budget.diagonal(np.array([2.0, -3.0])), Budget.diagonal(np.array([5.0, 7.0]))
    assert (d.norm.lower, d.norm.upper) == (3, 3)
    assert (d.stability.min_singular, d.stability.coercivity) == (2, -3)
    product = d @ e
    assert (product.norm.lower, product.norm.upper) == (2 * 7, 3 * 7)
    assert product.stability == StabilityBounds(min_singular=F(10))
    block = Budget.block_diagonal(d, e)
    assert (block.norm.lower, block.norm.upper) == (7, 7)
    assert block.stability == StabilityBounds(min_singular=F(2), coercivity=F(-3))
    kron = d.kronecker(e)
    assert (kron.norm.lower, kron.norm.upper) == (21, 21)
    # A negative constant multiplies to nothing. The singular values still multiply.
    assert kron.stability == StabilityBounds(min_singular=F(10))
    assert e.kronecker(e).stability == StabilityBounds(min_singular=F(25), coercivity=F(25))
    # The positive term compensates the negative one in a sum.
    total = d.kronecker_sum(e)
    assert total.stability == StabilityBounds(coercivity=F(2))
    assert (total.norm.lower, total.norm.upper) == (2, 10)
    u = Budget.dense(np.array([[3.0], [4.0]]))
    assert (u.norm.lower, u.norm.upper) == (5, 5)
    update = e.low_rank(u)
    assert update.stability == StabilityBounds(coercivity=F(5))
    assert (update.norm.lower, update.norm.upper) == (5, 7 + 25)


def test_weights_recover_dominance_of_a_badly_scaled_matrix():
    matrix = np.array([[1.0, 4.0], [0.0, 16.0]])
    plain = Budget.dense(matrix)
    assert plain.stability == StabilityBounds(min_singular=F(0), coercivity=F(-1))
    assert plain.stability.inverse_upper is None
    scaled = Budget.dense(matrix, weights=(F(4), F(1)))
    assert scaled.stability == StabilityBounds(min_singular=F(1, 2), coercivity=F(1, 2))
    assert 0.5 <= np.linalg.svd(matrix, compute_uv=False)[-1]
    for weights in ((F(1), F(0)), (F(1), F(-1)), (F(1),)):
        with pytest.raises(ValueError, match="positive weight"):
            Budget.dense(matrix, weights=weights)
    with pytest.raises(TypeError, match="weight must be a Fraction"):
        Budget.dense(matrix, weights=(4.0, 1.0))


@pytest.mark.parametrize("kind", ["product", "low_rank", "block", "kronecker", "kronecker_sum"])
def test_the_propagated_error_encloses_the_observed_distance(kind):
    rng = np.random.default_rng(5)
    a, b = _spd(rng, 3), _spd(rng, 3)
    da, db = rng.normal(size=(2, 3, 3)) / 50

    def observed(exact, delta):
        size = np.linalg.norm(delta, 2)
        return Budget.dense(exact).observe(_enclosure(size * (1 - 1e-12), size * (1 + 1e-12)))

    p, q, eye = observed(a, da), observed(b, db), np.eye(3)
    budget, form = {
        "product": (lambda: p @ q, lambda x, y: x @ y),
        "low_rank": (lambda: p.low_rank(q), lambda x, y: x + y @ y.T),
        "block": (
            lambda: Budget.block_diagonal(p, q),
            lambda x, y: np.block([[x, 0 * x], [0 * y, y]]),
        ),
        "kronecker": (lambda: p.kronecker(q), np.kron),
        "kronecker_sum": (
            lambda: p.kronecker_sum(q),
            lambda x, y: np.kron(x, eye) + np.kron(eye, y),
        ),
    }[kind]
    error = budget().error
    out = form(a + da, b + db)
    distance = np.linalg.norm(out - form(a, b), 2)
    assert float(error.lower) <= distance * (1 + 1e-10)
    assert distance <= float(error.upper) * (1 + 1e-10)
    # The largest block error is attained. The other rules have only an upper side.
    assert (error.lower > 0) == (kind == "block")

    # A later error that dominates cannot be cancelled by the propagated one.
    local = 3 * np.diag(rng.uniform(1, 2, len(out)))
    size = np.linalg.norm(local, 2)
    total = budget().observe(_enclosure(size, size)).error
    actual = np.linalg.norm(out + local - form(a, b), 2)
    assert 0 < float(total.lower) <= actual <= float(total.upper)


def test_a_product_of_budgets_returns_the_numbers_of_the_checked_rule():
    # `Composition.comp_extends_product` proves this equality for every input.
    a = Budget.diagonal(np.array([2.0, 3.0])).observe(_enclosure(0, F(1, 7)))
    b = Budget.diagonal(np.array([5.0, 4.0])).observe(_enclosure(0, F(1, 9)))
    out = (a @ b).observe(_enclosure(0, F(1, 11)))
    assert out.norm.upper == 3 * 5
    assert out.error.upper == F(1, 11) + F(1, 7) * 5 + 3 * F(1, 9) + F(1, 7) * F(1, 9)


def test_composites_never_form_their_entries():
    d = Budget.diagonal(np.arange(1.0, 100_001.0))
    huge = d.kronecker(d).kronecker_sum(Budget.diagonal(np.ones(1000)))
    assert huge.shape == (10**13, 10**13)
    assert huge.entries == 101_000
    assert huge.stability.coercivity == 2 and huge.norm.upper == 10**10 + 1
    assert huge.leaves[0] is huge.leaves[1]


def _columns(name, rng, error):
    """A system with a known rational solution and an answer at a known distance."""
    budget, operands, _ = CASES[name]
    n = budget.shape[0]
    y = rng.normal(size=n)
    b = np.array([float(v) for v in budget._apply(tuple(map(F, y)))])
    answer = y + error * rng.normal(size=n)
    return budget, operands, b, answer


def _solve_exactly(budget, b):
    rows = [row + [F(float(v))] for row, v in zip(_exact_dense(budget), b, strict=True)]
    n = len(rows)
    for k in range(n):
        pivot = next(i for i in range(k, n) if rows[i][k])
        rows[k], rows[pivot] = rows[pivot], rows[k]
        rows[k] = [v / rows[k][k] for v in rows[k]]
        for i in range(n):
            if i != k and rows[i][k]:
                rows[i] = [v - rows[i][k] * w for v, w in zip(rows[i], rows[k], strict=True)]
    return [row[-1] for row in rows]


@pytest.mark.parametrize("error", [0.0, 1e-9, 1e-2])
@pytest.mark.parametrize("name", sorted(CASES.keys() - {"rectangular"}))
def test_both_sides_enclose_the_exact_errors(name, error):
    budget, operands, b, y = _columns(name, np.random.default_rng(3), error)
    (column,) = budget.solve_errors(operands, b, y)
    x = _solve_exactly(budget, b)
    distance = sum((F(float(v)) - u) ** 2 for v, u in zip(y, x, strict=True))
    assert column.forward.lower**2 <= distance <= column.forward.upper**2
    residual = [F(float(v)) - u for v, u in zip(b, budget._apply(tuple(map(F, y))), strict=True)]
    square = sum(r * r for r in residual)
    assert column.residual.lower**2 <= square <= column.residual.upper**2
    dense = np.array(_exact_dense(budget), float)
    scale = np.linalg.norm(dense, 2) * np.linalg.norm(y) + np.linalg.norm(b)
    backward = math.sqrt(square) / scale
    assert float(column.backward.lower) <= backward * (1 + 1e-12)
    assert backward <= float(column.backward.upper) * (1 + 1e-12)


def test_verdicts_cover_pass_fail_and_an_open_question():
    d = np.array([1.0, 4.0])
    (column,) = Budget.diagonal(d).solve_errors((d,), np.array([1.0, 4.0]), np.array([1.0, 1.5]))
    # The residual is 2. The error is 1/2, which the norms place between 1/2 and 2.
    assert (column.residual.lower, column.residual.upper) == (2, 2)
    assert (column.forward.lower, column.forward.upper) == (F(1, 2), 2)
    assert column.forward.decide(F(2)) is Verdict.PASS
    assert column.forward.decide(F(1, 4)) is Verdict.FAIL
    assert column.forward.decide(F(1)) is Verdict.UNRESOLVED
    assert column.forward.decide(F(1, 2)) is Verdict.UNRESOLVED
    with pytest.raises(TypeError, match="tolerance must be a Fraction"):
        column.forward.decide(1.0)
    exact = Enclosure(quantity="x", exact=F(1), tcb_tier=TcbTier.INDEPENDENTLY_CHECKED)
    assert (exact.decide(F(1)), exact.decide(F(0))) == (Verdict.PASS, Verdict.FAIL)


def test_the_backward_error_of_a_scalar_column_is_exact():
    # The same column is evaluated in tests/fixtures/proofs/ErrorAlgebra.lean.
    one = np.array([1.0])
    (column,) = Budget.diagonal(one).solve_errors((one,), one, np.array([0.875]))
    assert column.backward.lower == column.backward.upper == F(1, 15)
    assert column.backward.decide(F(1, 16)) is Verdict.FAIL


# Negative controls


def test_a_missing_stability_premise_leaves_the_error_open():
    # D is orthogonal up to sign, and the update is singular. Only coercivity would carry over.
    d, u = np.array([-1.0, 1.0]), np.array([[1.0], [0.0]])
    update = Budget.diagonal(d).low_rank(Budget.dense(u))
    assert np.linalg.matrix_rank(np.diag(d) + u @ u.T) == 1
    assert update.stability == StabilityBounds(coercivity=F(-1))
    assert update.stability.inverse_upper is None
    (column,) = update.solve_errors((d, u), np.array([0.0, 2.0]), np.array([100.0, 1.0]))
    assert column.forward.upper is None and column.forward.lower > 0
    assert column.forward.decide(F(10**9)) is Verdict.UNRESOLVED
    assert column.forward.decide(F(0)) is Verdict.FAIL
    # Without coercivity on the left term no evidence remains at all.
    product = Budget.diagonal(d) @ Budget.diagonal(d)
    assert product.low_rank(Budget.dense(u)).stability is None


def test_coercivity_of_a_kronecker_product_needs_symmetric_factors():
    # The symmetric part of this matrix is the identity. That of its Kronecker square is
    # not positive. The same matrix appears in `Stability.kron_coercive_alone`.
    matrix = np.array([[1.0, -2.0], [2.0, 1.0]])
    # No rule derives its constant 1. The law itself gets it here, since a budget that
    # stores it is refused.
    coercive, symmetric = (copy.copy(Budget.dense(matrix)) for _ in range(2))
    for budget in (coercive, symmetric):
        object.__setattr__(budget, "stability", StabilityBounds(coercivity=F(1)))
    object.__setattr__(symmetric, "symmetric", True)
    with pytest.raises(ValueError, match="does not follow from its parts"):
        coercive.kronecker(coercive)
    square = _budgets._kronecker(coercive, coercive)
    dense = np.kron(matrix, matrix)
    assert np.linalg.eigvalsh((dense + dense.T) / 2)[0] < 0
    assert square.stability == StabilityBounds(min_singular=F(1))
    assert _budgets._kronecker(symmetric, symmetric).stability == StabilityBounds(
        min_singular=F(1), coercivity=F(1)
    )


def test_norm_evidence_is_not_stability_evidence():
    singular = np.array([[1.0, 0.0], [0.0, 0.0]])
    budget = Budget.dense(singular)
    assert budget.norm.lower == 1 and budget.stability.inverse_upper is None
    assert not hasattr(budget.norm, "inverse_upper")
    for name in ("min_singular", "coercivity"):
        with pytest.raises(TypeError, match=f"{name} must be a Fraction"):
            StabilityBounds(**{name: budget.norm})
    with pytest.raises(ValueError, match="needs min_singular or coercivity"):
        StabilityBounds()
    with pytest.raises(ValueError, match="0 <= min_singular"):
        StabilityBounds(min_singular=F(-1))


def test_the_wrong_norm_side_would_exclude_the_backward_error():
    # This product is diag(2, 4) with the norm 4, which its factors place between 2 and 8.
    # Each end of the backward error is sound with one of them and wrong with the other.
    left, right = np.array([1.0, 4.0]), np.array([2.0, 1.0])
    loose = Budget.diagonal(left) @ Budget.diagonal(right)
    assert (loose.norm.lower, loose.norm.upper) == (2, 8)
    (column,) = loose.solve_errors((left, right), np.array([2.0, 0.0]), np.array([0.875, 0.0]))
    truth = F(1, 4) / (4 * F(7, 8) + 2)
    assert column.backward.lower == F(1, 4) / (8 * F(7, 8) + 2) < truth
    assert column.backward.upper == F(1, 4) / (2 * F(7, 8) + 2) > truth
    for lower, upper in ((F(2), F(1)), (F(-1), F(1))):
        with pytest.raises(ValueError, match="lower <= upper"):
            NormBounds(lower=lower, upper=upper)
    with pytest.raises(TypeError, match="upper must be a Fraction"):
        NormBounds(lower=F(1), upper=2.0)


def test_a_stale_or_mismatched_operand_is_refused():
    d, u = np.array([2.0, 3.0]), np.array([[1.0], [2.0]])
    b, y = np.ones(2), np.ones(2)
    budget = Budget.diagonal(d).low_rank(Budget.dense(u))
    before = budget.solve_errors((d, u), b, y)
    assert budget.solve_errors((d.copy(), u.copy()), b, y) == before
    d[0] = np.nextafter(2.0, 3.0)
    with pytest.raises(ValueError, match="Operand 0 differs"):
        budget.solve_errors((d, u), b, y)
    d[0] = 2.0
    assert budget.solve_errors((d, u), b, y) == before
    with pytest.raises(ValueError, match="Operand 1 differs"):
        budget.solve_errors((d, u.T), b, y)
    with pytest.raises(ValueError, match="Operand 0 differs"):
        budget.solve_errors((d.astype(np.float32), u), b, y)
    with pytest.raises(ValueError, match="Expected 2 operands"):
        budget.solve_errors((d,), b, y)


def test_shapes_and_entries_outside_the_rules_are_refused():
    d = Budget.diagonal(np.ones(2))
    tall = Budget.dense(np.ones((3, 2)))
    with pytest.raises(ValueError, match="Cannot multiply"):
        d @ tall
    with pytest.raises(ValueError, match="Cannot update"):
        d.low_rank(tall)
    with pytest.raises(ValueError, match="square terms"):
        d.kronecker_sum(tall)
    with pytest.raises(ValueError, match="at least one block"):
        Budget.block_diagonal()
    with pytest.raises(ValueError, match="square matrix"):
        tall.solve_errors((np.ones((3, 2)),), np.ones(3), np.ones(3))
    with pytest.raises(ValueError, match="finite"):
        Budget.diagonal(np.array([1.0, np.nan]))
    with pytest.raises(TypeError, match="float32 or float64"):
        Budget.diagonal(np.array([1j]))
    with pytest.raises(ValueError, match="nonempty"):
        Budget.diagonal(np.ones(0))
    unbounded = Enclosure(quantity="error", lower=F(1), tcb_tier=TcbTier.INDEPENDENTLY_CHECKED)
    with pytest.raises(ValueError, match="without an upper bound"):
        d.observe(unbounded)


def test_fractions_of_numpy_integers_do_not_wrap_around():
    # A Fraction keeps NumPy integers. These products exceed 63 bits.
    w = F(np.int64(2**61), np.int64(1))
    matrix = np.array([[3.0, 2.0], [2.0, 3.0]])
    budget = Budget.dense(matrix, weights=(w, w))
    assert budget.stability == Budget.dense(matrix).stability
    assert budget.stability.singular_lower == 1
    (column,) = budget.solve_errors((matrix,), np.array([1.0, 0.0]), np.zeros(2))
    # The solution is (3, -2) / 5.
    assert column.forward.lower**2 <= F(13, 25) <= column.forward.upper**2
    assert column.forward.decide(F(1, 2)) is not Verdict.PASS

    two = Enclosure(quantity="x", exact=F(2), tcb_tier=TcbTier.INDEPENDENTLY_CHECKED)
    tiny = F(np.int64(1), np.int64(2**62))
    assert [two.decide(t) for t in (F(0), tiny, F(1), F(2))] == [Verdict.FAIL] * 3 + [Verdict.PASS]


@pytest.mark.parametrize("integer", [np.int8, np.int64, np.uint64])
def test_each_boundary_stores_python_integers(integer):
    value = F(integer(3), integer(2))
    assert type(value.numerator) is integer
    tier = TcbTier.INDEPENDENTLY_CHECKED
    enclosure = Enclosure(
        quantity="x", lower=value, exact=value, upper=value, threshold=value, tcb_tier=tier
    )
    norm = NormBounds(lower=value, upper=value)
    stability = StabilityBounds(min_singular=value, coercivity=value)
    observed = Budget.diagonal(np.ones(2)).observe(
        Enclosure(quantity="error", lower=value, upper=value, tcb_tier=tier)
    )
    for stored in (
        *(enclosure.lower, enclosure.exact, enclosure.upper, enclosure.threshold),
        *(norm.lower, norm.upper, stability.min_singular, stability.coercivity),
        *(observed.error.lower, observed.error.upper),
    ):
        assert stored == F(3, 2)
        assert type(stored.numerator) is type(stored.denominator) is int


def test_an_order_that_wraps_around_is_still_refused():
    # 2 <= 2**-62 holds in 64 bits.
    tiny = F(np.int64(1), np.int64(2**62))
    with pytest.raises(ValueError, match="lower <= exact <= upper"):
        Enclosure(quantity="x", lower=F(2), upper=tiny, tcb_tier=TcbTier.INDEPENDENTLY_CHECKED)
    with pytest.raises(ValueError, match="lower <= upper"):
        NormBounds(lower=F(2), upper=tiny)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_evidence_of_another_matrix_cannot_be_grafted(dtype):
    d, b = np.array([1.0, 1024.0], dtype), np.eye(2, dtype=dtype)
    budget, other = Budget.diagonal(d), Budget.diagonal(np.array([1024.0, 1024.0], dtype))
    # The errors are 1 and 1/1024. The grafts below certified the opposite verdicts.
    first, second = budget.solve_errors((d,), b, np.zeros((2, 2), dtype))
    assert first.forward.decide(F(1, 2)) is not Verdict.PASS
    assert second.forward.decide(F(1, 2)) is not Verdict.FAIL
    with pytest.raises(TypeError, match="derives its evidence"):
        replace(budget, stability=other.stability)
    with pytest.raises(TypeError, match="derives its evidence"):
        replace(budget, norm=NormBounds(lower=F(1), upper=F(1)))


@pytest.mark.parametrize(
    "name",
    [
        *("rule", "shape", "norm", "stability", "symmetric"),
        *("error", "operands", "_rows", "_source"),
        *("_weights", "_observed"),
    ],
)
def test_no_field_of_a_budget_can_be_replaced_at_any_depth(name):
    small, large = Budget.diagonal(np.ones(2)), Budget.diagonal(np.array([4.0, 8.0]))
    tree, other = (
        Budget.block_diagonal(x @ x, x).observe(_enclosure(0, x.norm.upper)) for x in (small, large)
    )
    for target, source in ((tree, other), (tree.operands[0], other.operands[0]), (small, large)):
        with pytest.raises(TypeError, match="derives its evidence"):
            replace(target, **{name: getattr(source, name)})
        with pytest.raises(AttributeError):
            setattr(target, name, getattr(source, name))


def test_a_budget_has_no_public_constructor():
    d = Budget.diagonal(np.ones(2))
    with pytest.raises(TypeError, match="derives its evidence"):
        Budget("diagonal", d.shape, d.norm, d.stability, True)
    with pytest.raises(TypeError, match="derives its evidence"):
        Budget()


def _uses(budget):
    """Each way to rely on a budget with the diagonal (1, 1024), as an operand or itself."""
    d, other = np.array([1.0, 1024.0]), Budget.diagonal(np.ones(2))
    return {
        "solve_errors": lambda: budget.solve_errors((d,), np.eye(2), np.zeros((2, 2))),
        "observe": lambda: Budget.observe(budget, _enclosure(0, 0)),
        "left product": lambda: Budget.__matmul__(budget, other),
        "right product": lambda: other @ budget,
        "low_rank": lambda: budget.low_rank(other),
        "low_rank factor": lambda: other.low_rank(budget),
        "block_diagonal": lambda: Budget.block_diagonal(budget),
        "kronecker": lambda: other.kronecker(budget),
        "kronecker_sum": lambda: other.kronecker_sum(budget),
        "nested": lambda: Budget.block_diagonal(other, budget),
    }


USES = tuple(_uses(None))


@pytest.mark.parametrize("cls", [Budget, NormBounds, StabilityBounds, Enclosure])
def test_evidence_types_cannot_be_subclassed(cls):
    with pytest.raises(TypeError, match=f"{cls.__name__} cannot be subclassed"):
        type("Graft", (cls,), {})


@pytest.mark.parametrize("use", USES)
def test_a_subclass_with_grafted_evidence_is_refused(use, monkeypatch):
    # The types refuse subclasses. Remove that to reach the check in each method.
    if "__init_subclass__" in vars(Budget):
        monkeypatch.delattr(Budget, "__init_subclass__")

    @dataclass(frozen=True, eq=False)
    class Graft(Budget):
        pass

    honest = Budget.diagonal(np.array([1.0, 1024.0]))
    copied = Graft(**{f.name: getattr(honest, f.name) for f in fields(Budget)})
    for graft in (copied, replace(copied, stability=StabilityBounds(min_singular=F(1024)))):
        with pytest.raises(TypeError, match="Expected a Budget, not Graft"):
            _uses(graft)[use]()


def _write(target, name, value):
    object.__setattr__(target, name, value)


TAMPERING = {
    "stability": lambda b: _write(b, "stability", StabilityBounds(min_singular=F(1024))),
    "stability init": lambda b: b.stability.__init__(min_singular=F(1024)),
    "stability fraction": lambda b: _write(b.stability.min_singular, "_numerator", 1024),
    "stability numpy": lambda b: _write(b.stability, "min_singular", F(np.int64(1), np.int64(1))),
    "norm": lambda b: _write(b, "norm", NormBounds(lower=F(1), upper=F(1))),
    "norm init": lambda b: b.norm.__init__(lower=F(1), upper=F(1)),
    "error": lambda b: _write(b, "error", _enclosure(1, 2)),
    "error field": lambda b: _write(b.error, "upper", F(1)),
    "symmetric": lambda b: _write(b, "symmetric", False),
    "shape": lambda b: _write(b, "shape", (2, 1)),
    "rule": lambda b: _write(b, "rule", "circulant"),
    "entries": lambda b: _write(b, "_rows", ((F(1024), F(1024)),)),
}


@pytest.mark.parametrize("use", USES)
@pytest.mark.parametrize("attack", TAMPERING)
def test_evidence_written_past_the_frozen_class_is_refused(attack, use):
    budget = Budget.diagonal(np.array([1.0, 1024.0]))
    _uses(budget)[use]()
    TAMPERING[attack](budget)
    with pytest.raises(ValueError, match="does not follow from its parts|proves nothing"):
        _uses(budget)[use]()


@pytest.mark.parametrize("attack", TAMPERING)
def test_tampering_with_an_operand_after_the_composition_is_refused(attack):
    d, rhs = np.array([1.0, 1024.0]), np.array([1.0, 0.0])
    budget = Budget.diagonal(d)
    tree = Budget.block_diagonal(budget).observe(_enclosure(0, 1))
    (column,) = tree.solve_errors((d,), rhs, np.zeros(2))
    assert column.forward.decide(F(1, 2)) is Verdict.UNRESOLVED
    TAMPERING[attack](budget)
    with pytest.raises(ValueError, match="does not follow from its parts|proves nothing"):
        tree.solve_errors((d,), rhs, np.zeros(2))
    with pytest.raises(ValueError, match="does not follow from its parts|proves nothing"):
        tree @ tree


def test_a_consistent_forgery_is_compared_with_the_array():
    # Every field agrees with the diagonal (1024, 1024), except for the digest of the array.
    d = np.array([1.0, 1024.0])
    budget, other = Budget.diagonal(d), Budget.diagonal(np.array([1024.0, 1024.0]))
    for target in fields(Budget):
        if target.name != "_source":
            _write(budget, target.name, getattr(other, target.name))
    for forged in (budget, Budget.block_diagonal(budget)):
        with pytest.raises(ValueError, match="entries of operand 0 differ"):
            forged.solve_errors((d,), np.array([1.0, 0.0]), np.zeros(2))


def test_invalid_weights_and_errors_are_refused_when_they_are_used_again():
    matrix = np.array([[1.0, 4.0], [0.0, 16.0]])
    for weights in ((F(1), F(-1)), (F(1),)):
        budget = Budget.dense(matrix)
        _write(budget, "_weights", weights)
        with pytest.raises(ValueError, match="positive weight"):
            budget @ budget
    budget = Budget.dense(matrix).observe(_enclosure(1, 2))
    _write(budget._observed[0], "tcb_tier", TcbTier.DIAGNOSTIC)
    with pytest.raises(ValueError, match="tier Diagnostic"):
        budget @ budget
    claim = _enclosure(1, 2)
    _write(claim, "upper", F(0))
    with pytest.raises(ValueError, match="lower <= exact <= upper"):
        Budget.dense(matrix).observe(claim)


def test_budgets_do_not_share_evidence():
    first = Budget.diagonal(np.ones(2))
    _write(first.error, "upper", F(9))
    assert Budget.diagonal(np.ones(2)).error.upper == 0
    claim = _enclosure(0, 1)
    second = Budget.diagonal(np.ones(2)).observe(claim)
    _write(claim, "upper", F(9))
    assert (second @ second).error.upper == 3


@pytest.mark.parametrize("name", ["singular_lower", "min_singular", "coercivity"])
def test_writing_into_a_returned_zero_changes_no_other_budget(name):
    # A zero shared by the module made the last column pass at 1/2. Its error is 1.
    zero = getattr(Budget.diagonal(np.zeros(1)).stability, name)
    matrix, rhs, answer = np.diag([1.0, 1024.0]), np.array([2.0, 0.0]), np.array([1.0, 0.0])
    _write(zero, "_numerator", 1024)
    try:
        for budget in (Budget.dense(matrix), Budget.diagonal(np.array([1.0, 1024.0]))):
            assert budget.stability == StabilityBounds(min_singular=F(1), coercivity=F(1))
            assert (budget.error.lower, budget.error.upper) == (0, 0)
        (column,) = Budget.dense(matrix).solve_errors((matrix,), rhs, answer)
    finally:
        _write(zero, "_numerator", 0)
    assert column.forward.upper == 1
    assert column.forward.decide(F(1, 2)) is Verdict.UNRESOLVED


def test_writing_into_the_returned_bounds_does_not_reach_the_evidence():
    stability = Budget.diagonal(np.array([2.0, 4.0])).stability
    for name in ("singular_lower", "inverse_upper"):
        _write(getattr(stability, name), "_numerator", 1024)
    assert (stability.singular_lower, stability.inverse_upper) == (2, F(1, 2))


def test_the_modules_hold_no_shared_fraction():
    for module in (_budgets, _enclosures):
        shared = [name for name, value in vars(module).items() if isinstance(value, F)]
        assert not shared, module.__name__


def test_using_a_budget_again_keeps_its_weights_and_errors():
    matrix = np.array([[1.0, 4.0], [0.0, 16.0]])
    budget = Budget.dense(matrix, weights=(F(4), F(1)))
    for upper in (2, 3):
        budget = budget.observe(_enclosure(0, upper))
    assert (budget.error.lower, budget.error.upper) == (0, 5)
    tree = Budget.block_diagonal(budget, budget)
    assert tree.stability == StabilityBounds(min_singular=F(1, 2), coercivity=F(1, 2))
    assert tree.error.upper == 5
    assert tree.entries == 4
    # A shared operand is derived once. Otherwise this loop would take 2**40 steps.
    power = Budget.diagonal(np.ones(1))
    for _ in range(40):
        power = power @ power
    assert power.norm.upper == 1


@pytest.mark.parametrize("sides", [{"exact": F(0)}, {"lower": F(0), "upper": F(1)}])
def test_diagnostic_evidence_cannot_enter_a_budget(sides):
    d = Budget.diagonal(np.array([2.0, 3.0]))
    for tier in TcbTier:
        claim = Enclosure(quantity="error", tcb_tier=tier, **sides)
        if tier.verified:
            assert (d @ d.observe(claim)).error.upper == 3 * max(sides.values())
            continue
        with pytest.raises(ValueError, match="tier Diagnostic cannot enter a budget"):
            d.observe(claim)


@pytest.mark.parametrize(
    "sides",
    [
        {"exact": F(-1)},
        {"lower": F(-1), "upper": F(1)},
        {"lower": F(-2), "upper": F(-1)},
        {"upper": F(-1)},
        {"lower": F(-1), "exact": F(0)},
    ],
)
def test_a_negative_error_norm_is_refused(sides):
    d = Budget.diagonal(np.array([2.0, 3.0])).observe(_enclosure(0, 2))
    claim = Enclosure(quantity="error", tcb_tier=TcbTier.INDEPENDENTLY_CHECKED, **sides)
    with pytest.raises(ValueError, match="cannot be negative"):
        d.observe(claim)
    assert (d.error.lower, d.error.upper) == (0, 2)


def test_degenerate_and_failed_columns_stay_separate():
    d = np.array([2.0, 4.0])
    b = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 4.0]])
    y = np.array([[0.0, np.nan, 1.0], [0.0, 0.0, 1.0]])
    zero, failed, solved = Budget.diagonal(d).solve_errors((d,), b, y)
    assert failed is None
    for column in (zero, solved):
        for enclosure in (column.residual, column.forward, column.backward):
            assert enclosure.lower == enclosure.upper == 0
            assert enclosure.decide(F(0)) is Verdict.PASS
    # A zero matrix explains no nonzero right-hand side. The error never exceeds one.
    none = np.zeros(1)
    (column,) = Budget.diagonal(none).solve_errors((none,), np.ones(1), np.ones(1))
    assert column.backward.lower == column.backward.upper == 1
    assert column.forward.upper is None


@pytest.mark.parametrize("scale", [1e-300, 1e-160, 1.0, 1e150, 1e300])
def test_rational_roots_stay_sharp_at_extreme_magnitudes(scale):
    vector = np.array([[scale], [2 * scale]])
    norm = Budget.dense(vector).norm
    square = 5 * F(scale) ** 2
    assert norm.lower**2 < square < norm.upper**2
    assert norm.upper - norm.lower <= norm.lower / 2**62


def test_budget_reexports_are_the_same_implementation():
    assert _budgets is certification.budgets
    assert _enclosures is certification.enclosures
    assert Budget is certification.Budget
    assert Enclosure is certification.Enclosure
    assert NormBounds is certification.NormBounds
    assert StabilityBounds is certification.StabilityBounds
    assert TcbTier is certification.TcbTier
    assert Verdict is certification.Verdict
