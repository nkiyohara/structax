"""Slice 3s-2: Rᴴ diag(d) R is the diagonal of d added back by a scatter-add."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax.planner import report
from structax.planner.assemble import assemble
from structax.planner.extract import extract
from structax.planner.search import search

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(13)

n = 6

indices = jnp.asarray([4, 0, 4, 5, 2])

weights = jnp.asarray(rng.uniform(1, 2, 5))

selection = jnp.zeros((5, n)).at[jnp.arange(5), indices].set(1.0)

y = jnp.asarray(rng.standard_normal(n))


def gram(weighted=True, orientation="H"):
    R = sx.select(indices, n)
    Rt = R.H if orientation == "H" else R.T
    middle = sx.diag(weights, sx.positive_definite) if weighted else sx.identity(5)
    return Rt @ middle @ R


def dense(weighted=True):
    middle = jnp.diag(weights) if weighted else jnp.eye(5)
    return selection.T @ middle @ selection


@pytest.mark.parametrize("orientation", ["H", "T"])
@pytest.mark.parametrize("weighted", [True, False])
def test_the_gram_of_a_selection_is_a_diagonal(weighted, orientation):
    K = gram(weighted, orientation)
    text = sx.explain(sx.diagonal(K), limits=sx.Limits(form=0))
    assert "contract_selection" in text
    np.testing.assert_allclose(
        sx.compute(sx.diagonal(K), limits=sx.Limits(form=0)).value, jnp.diag(dense(weighted))
    )


@pytest.mark.parametrize("orientation", ["H", "T"])
def test_contraction_keeps_the_orientation_of_a_complex_diagonal(orientation):
    R = sx.select(indices, n)
    left = R.H if orientation == "H" else R.T
    values = weights + 1j * jnp.arange(1, 6)
    query = sx.diagonal(left @ sx.diag(values).H @ R)
    plan = sx.plan(query, limits=sx.Limits(form=0))
    answer = plan(query)
    assert "contract_selection" in plan.explain() and answer.ok
    expected = selection.T @ jnp.diag(values.conj()) @ selection
    np.testing.assert_allclose(answer.value, jnp.diag(expected))


def test_opposite_or_different_selections_are_not_contracted():
    first = jnp.array([1, 1, 2])
    second = jnp.array([0, 2, 1])
    R, S = sx.select(first, 3), sx.select(second, 3)
    r, s = np.eye(3)[first], np.eye(3)[second]
    d = np.array([1.0, -2.0, 3.0])
    for operator, reference in (
        (R @ sx.diag(d) @ R.H, r @ np.diag(d) @ r.T),
        (R.H @ sx.diag(d) @ S, r.T @ np.diag(d) @ s),
    ):
        query = sx.diagonal(operator)
        plan = sx.plan(query, limits=sx.Limits(form=0))
        answer = plan(query)
        assert answer.ok and "contract_selection" not in plan.explain()
        np.testing.assert_allclose(answer.value, np.diag(reference))


def test_a_damped_gram_is_solved_directly_without_forming():
    """Rᴴ D R + λ I is diagonal, so it is solved exactly, with no iteration."""
    K = gram() + 0.5 * sx.identity(n)
    x, logdet = sx.compute((sx.solve(K, y), sx.logdet(K)), limits=sx.Limits(form=0))
    reference = dense() + 0.5 * jnp.eye(n)
    assert x.ok and logdet.ok
    np.testing.assert_allclose(x.value, jnp.linalg.solve(reference, y))
    np.testing.assert_allclose(logdet.value, jnp.linalg.slogdet(reference)[1])


@pytest.mark.parametrize("combine", ["product", "kronecker"])
def test_products_of_two_contracted_diagonals_compose(combine):
    other = jnp.array([0, 1, 0, 2])
    S = sx.select(other, n)
    sides = (gram(weighted=False), S.H @ S)
    first = np.diag(dense(weighted=False))
    second = np.bincount(other, minlength=n)
    if combine == "product":
        product = sides[0] @ sides[1]
        entries = first * second
    else:
        product = sx.kron(*sides)
        entries = np.kron(first, second)
    vector = np.arange(1.0, entries.size + 1)
    query = sx.solve(sx.identity(entries.size) + product, vector)
    plan = sx.plan(query, limits=sx.Limits(form=0))
    answer = plan(query)
    assert answer.ok and "merge_diagonals" in plan.explain()
    np.testing.assert_allclose(answer.value, vector / (1 + entries))


def test_twelve_nondiagonal_factors_refuse_within_a_small_search_budget():
    random = np.random.default_rng(19)
    product = sx.identity(3)
    for _ in range(12):
        product = product @ sx.dense(random.normal(size=(3, 3)))
    query = sx.solve(sx.identity(3) + product, np.ones(3))
    with pytest.raises(sx.PlanningError, match="forming the matrix needs 9 entries") as failure:
        sx.plan(query, limits=sx.Limits(form=0, budget=200))
    assert not isinstance(failure.value, sx.SearchBudgetExceeded)


def test_with_a_low_rank_term_it_composes_with_woodbury():
    """Rᴴ D R + λ I + U Uᴴ: the diagonal part is contracted and the update goes through
    the determinant lemma and Woodbury. Woodbury forms its 2 × 2 core, so the limit
    allows that and nothing of side n."""
    u = jnp.asarray(rng.standard_normal((n, 2)))
    K = gram() + 0.5 * sx.identity(n) + sx.low_rank(u)
    queries = (sx.solve(K, y), sx.logdet(K))
    plan = sx.plan(queries, limits=sx.Limits(form=4))
    x, logdet = plan(queries)
    text = plan.explain()
    assert "woodbury  (K)  [update K.terms[2]]" in text
    assert "logdet_lowrank_update  (K)  [update K.terms[2]]" in text
    factorizations = [i for i in plan.program.body if i.op in ("cholesky", "lu", "eigh", "svd")]
    assert [(i.op, i.outputs[0].shape) for i in factorizations] == [("cholesky", (2, 2))]
    reference = dense() + 0.5 * jnp.eye(n) + u @ u.T
    assert x.ok and logdet.ok
    np.testing.assert_allclose(x.value, jnp.linalg.solve(reference, y))
    np.testing.assert_allclose(logdet.value, jnp.linalg.slogdet(reference)[1])


@pytest.mark.parametrize("kind", [sx.logdet, sx.slogdet])
def test_determinant_chooses_the_same_small_update_in_either_term_order(kind):
    random = np.random.default_rng(24)
    u = random.normal(size=(n, 2))
    v = u if kind is sx.logdet else random.normal(size=(n, 2))
    update = sx.low_rank(u, v)
    picks, shift = gram(weighted=False), 0.5 * sx.identity(n)
    reference = np.linalg.slogdet(dense(weighted=False) + 0.5 * np.eye(n) + u @ v.T)
    explanations = []
    for K, pick_index, update_index in (
        (picks + shift + update, 0, 2),
        (update + shift + picks, 2, 0),
    ):
        query = kind(K)
        plan = sx.plan(query, limits=sx.Limits(form=4))
        answer = plan(query)
        assert answer.ok
        np.testing.assert_allclose(answer.value, reference[1] if kind is sx.logdet else reference)
        graph = search(plan.structure, plan.rules, plan.limits, check=True)
        text = plan.explain()
        assert text == report.explain(assemble(graph, extract(graph)))
        assert f"[update K.terms[{update_index}]]" in text
        assert ("logdet_lowrank_update" if kind is sx.logdet else "determinant_lemma") in text
        explanations.append(
            text.replace(f"K.terms[{pick_index}]", "selection Gram").replace(
                f"K.terms[{update_index}]", "rank-two update"
            )
        )
    assert explanations[0] == explanations[1]


def test_an_out_of_range_index_reaches_the_contracted_diagonal():
    R = sx.select(jnp.asarray([4, 0, 6, 5, 2]), n)
    K = R.H @ sx.diag(weights, sx.positive_definite) @ R + 0.5 * sx.identity(n)
    x = sx.compute(sx.solve(K, y), limits=sx.Limits(form=0))
    assert int(x.status) == int(sx.Status.VIOLATED)
    assert np.isnan(x.value).all()


def test_bad_index_in_an_integer_contraction_returns_violated_and_zeros():
    R = sx.select(jnp.array([1, -1, 1]), 4)
    query = sx.diagonal(R.H @ sx.diag(jnp.array([4, 8, 2], dtype=jnp.int32)) @ R)
    plan = sx.plan(query, limits=sx.Limits(form=0))
    answer = plan(query)
    assert "contract_selection" in plan.explain()
    assert answer.status == sx.Status.VIOLATED
    assert answer.value.dtype == jnp.int32
    np.testing.assert_array_equal(answer.value, jnp.zeros(4, dtype=jnp.int32))


def test_derivatives_with_respect_to_the_weights():
    def logdet(w):
        R = sx.select(indices, n)
        K = R.H @ sx.diag(w, sx.positive_definite) @ R + 0.5 * sx.identity(n)
        return sx.compute(sx.logdet(K), limits=sx.Limits(form=0)).value

    def reference(w):
        return jnp.linalg.slogdet(selection.T @ jnp.diag(w) @ selection + 0.5 * jnp.eye(n))[1]

    np.testing.assert_allclose(jax.grad(logdet)(weights), jax.grad(reference)(weights))
    v = jnp.asarray(rng.standard_normal(5))
    np.testing.assert_allclose(
        jax.jvp(logdet, (weights,), (v,))[1], jax.jvp(reference, (weights,), (v,))[1]
    )
