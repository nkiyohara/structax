"""Public queries, object representations, error messages, and plan explanations."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.matrices import random_spd

import structax as stx

rng = np.random.default_rng(10)


def psd(k):
    x = rng.standard_normal((k, k))
    return jnp.asarray(x @ x.T)


a, b, c, d = (
    jnp.asarray(random_spd(30, seed=rng)),
    jnp.asarray(random_spd(20, seed=rng)),
    psd(30),
    psd(20),
)

A, B = stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite)

C, D = stx.dense(c, stx.positive_semidefinite), stx.dense(d, stx.positive_semidefinite)

K = stx.kron(A, B) + stx.kron(C, D)

y = jnp.asarray(rng.standard_normal(600))

e, f = psd(30), psd(20)

dense = jnp.kron(a, b) + jnp.kron(c, d)


def test_an_operator_times_an_array_is_a_lazy_query():
    q = K @ y
    assert isinstance(q, stx.api.Query)
    np.testing.assert_allclose(stx.compute(q), dense @ y)
    np.testing.assert_allclose(stx.compute(stx.inv(K) @ y), jnp.linalg.solve(dense, y))


def test_matvec_stays_the_explicit_unchecked_action():
    np.testing.assert_allclose(K.matvec(y), dense @ y)


def test_arithmetic_on_a_query_says_it_is_lazy():
    with pytest.raises(TypeError, match=r"stx\.compute"):
        (K @ y) + 1.0


def test_a_right_associated_product_says_how_to_write_it():
    with pytest.raises(TypeError, match=r"A @ B @ b"):
        A @ (A @ y[:30])


@pytest.mark.parametrize("given", ["operator", "array"])
def test_compute_says_what_to_pass(given):
    value = K if given == "operator" else y
    with pytest.raises(TypeError, match=r"stx\.solve\(K, b\)|K @ b"):
        stx.compute(value)


def test_repr_is_short_and_shows_structure_not_values():
    for obj in (K, stx.inv(K) @ y, stx.logdet(K)):
        text = repr(obj)
        assert len(text) < 240, text
        assert "array(" not in text and "[[" not in text
    assert "positive_definite" in repr(A)
    assert "30×30" in repr(A)


def test_a_refusal_names_what_its_options_fix():
    """The README's refusal: its first options promise A or B positive definite, which
    is what the pencil of a factor pair needs, so that is what the missing line names."""
    K2 = stx.kron(stx.dense(a), stx.dense(b)) + stx.kron(C, D)
    with pytest.raises(stx.PlanningError) as error:
        stx.plan(stx.solve(K2, y))
    text = str(error.value)
    missing = next(line for line in text.splitlines() if "missing" in line)
    assert "pencil" in missing, text


def test_explain_shows_only_the_users_expression_and_its_forms():
    """No internal path such as K.form.factors[1]; a part of a form is named by what it
    is a form of."""
    m, n = 6, 40
    col = jnp.zeros(m).at[0].set(3.0).at[1].set(-0.5).at[-1].set(-0.5)
    off, main = jnp.full(n - 1, 0.2), jnp.full(n, 2.0)
    C1 = stx.circulant(col, stx.positive_definite)
    B1 = stx.banded((off, main, off), (-1, 0, 1), stx.positive_definite)
    B2 = stx.banded((2 * off, main, 2 * off), (-1, 0, 1), stx.positive_definite)
    C2 = stx.circulant(0.5 * col, stx.positive_definite)
    K3 = stx.kron(C1, B1) + stx.kron(C2, B2)
    text = stx.explain(stx.solve(K3, jnp.ones(m * n)))
    assert ".form" not in text


def test_lazy_product_and_solve_compose_with_jit_and_vmap():
    diagonal = jnp.array([[1.0, 2.0], [4.0, 8.0]])
    rhs = jnp.array([[2.0, 6.0], [8.0, 32.0]])

    def both(entries, b):
        operator = stx.diag(entries)
        return stx.results((operator @ b, stx.inv(operator) @ b))

    product, solve = jax.jit(jax.vmap(both))(diagonal, rhs)
    assert isinstance(product, stx.Result) and product.ok and solve.ok
    np.testing.assert_allclose(product.value, diagonal * rhs)
    np.testing.assert_allclose(solve.value, rhs / diagonal)


def test_constructing_a_query_does_not_call_an_action():
    def action(x):
        pytest.fail("the operator was applied while constructing a query")

    operator = stx.linear(action, (3, 2), np.float64)
    rhs = np.ones((2, 4))
    query = operator @ rhs
    assert query.operator is operator and query.vector is rhs
    with pytest.raises(ValueError, match="2 rows"):
        operator @ rhs.T


def test_reflected_and_unary_arithmetic_point_to_the_computed_value():
    query = stx.logdet(stx.identity(2))
    for operation in (
        lambda: np.ones(2) + query,
        lambda: jnp.ones(2) / query,
        lambda: stx.identity(2) * query,
        lambda: query @ np.eye(2),
        lambda: -stx.solve(stx.identity(2), np.ones(2)),
        lambda: 2**query,
    ):
        with pytest.raises(TypeError, match=r"stx\.compute\(query\) for arithmetic"):
            operation()


def test_operator_and_query_repr_show_structure_and_settings_without_reading_values():
    entries = jax.ShapeDtypeStruct((3, 2), np.complex128)
    operator = stx.dense(entries).H
    assert repr(operator) == str(operator) == "Dense(2×3, complex128, adjoint)"
    scaled = jax.ShapeDtypeStruct((), np.float64) * operator
    assert "scalar[float64]" in repr(scaled)
    q = stx.lstsq(scaled, jax.ShapeDtypeStruct((2,), np.float64), rtol=0.002)
    assert "vector=(2,) float64" in repr(q) and "rtol=0.002" in repr(q)
    estimated = stx.trace(
        stx.identity(3), method=stx.methods.Hutchinson(8), key=jax.random.key(12345)
    )
    assert "stx.methods.Hutchinson(num_probes=8)" in str(estimated)
    assert "key=() key" in str(estimated) and "12345" not in str(estimated)
    wide = stx.kron(*(stx.diag(np.ones(2)) for _ in range(20)))
    assert "…" in repr(wide) and len(repr(wide)) < 240
    deep = stx.dense(np.eye(2))
    for _ in range(12):
        deep = stx.linalg.sqrtm(deep)
    assert "…" in repr(deep) and len(repr(deep)) < 240


def test_preconditioner_factory_repr_does_not_show_its_captured_array():
    def factory(operator, *, weights):
        return stx.diag(weights)

    captured = partial(factory, weights=np.arange(1000.0))
    query = stx.solve(stx.identity(2), np.ones(2), method=stx.methods.CG(preconditioner=captured))
    text = repr(query)
    assert len(text) < 160 and "preconditioner=<factory>" in text
    assert "array(" not in text
    named = stx.methods.Hutchinson(8, inner_method=stx.methods.CG(preconditioner=factory))
    assert f"preconditioner={factory.__qualname__}" in named.describe()


def test_jit_can_display_a_closed_over_status_and_diagnostics():
    status = jnp.array([stx.Status.OK, stx.Status.VIOLATED], dtype=jnp.int32)
    errors = jnp.array([np.nan, 1e-16])
    unused = jnp.full(2, np.nan)
    shown = []

    @jax.jit
    def show(vector):
        shown.append(repr(stx.Result(vector, status, stx.Diagnostics(errors, unused, unused))))
        return vector

    show(jnp.zeros(2))
    assert shown == [
        "Result(value=(2,) float64, status=(2,) (worst VIOLATED), backward_error=(2,) float64)"
    ]


@pytest.mark.parametrize("family", ["jax", "torch"])
def test_results_summarize_concrete_and_traced_statuses_and_diagnostics(family):
    make = jnp.asarray if family == "jax" else pytest.importorskip("torch").as_tensor
    status = make(np.array([0, 1], dtype=np.int32))
    errors = make(np.array([np.nan, 2.4e-16], dtype=np.float64))
    nan = float("nan")
    measured = stx.Diagnostics(errors[1], nan, nan)
    scalar = stx.Result(errors, status[0], measured)
    assert repr(scalar) == "Result(value=(2,) float64, status=OK, backward_error=2.4e-16)"
    assert repr(measured) == "Diagnostics(backward_error=2.4e-16)"
    assert repr(stx.Diagnostics(errors * nan, nan, nan)) == "Diagnostics()"
    shown = []

    def show(s, e):
        result = stx.Result((e, e), s, stx.Diagnostics(e, nan, nan))
        shown.append(str(result))
        return s

    show(status, errors)
    assert shown.pop() == (
        "Result(value=((2,) float64, (2,) float64), status=(2,) (worst NOT_CONVERGED), "
        "backward_error=(2,) float64)"
    )
    if family == "jax":
        jax.jit(show)(status, errors)
    else:
        torch = pytest.importorskip("torch")
        torch.func.vmap(show)(status[None, :], errors[None, :])
    assert shown == [
        "Result(value=((2,) float64, (2,) float64), status=(2,) int32, backward_error=(2,) float64)"
    ]


def test_explain_uses_display_names_in_rules_and_promises():
    queries = stx.solve(K, y), stx.logdet(K)
    A, B = K.terms[0].factors
    C, _ = K.terms[1].factors
    planned = stx.plan(queries)
    plain = planned.explain()
    named = stx.explain(queries, names={K: "precision", A: "A", B: "B", C: "C"})
    assert "solve(precision, y)" in named
    assert "pencil  (A, C)" in named
    verified = next(line for line in named.splitlines() if line.startswith("verified"))
    relied = next(line for line in named.splitlines() if line.startswith("relied on"))
    assert "A positive_definite" in verified
    assert "A hermitian" in relied
    assert stx.plan(queries) is planned and planned.explain() == plain
    with pytest.raises(ValueError, match="not part of these queries"):
        stx.explain(queries, names={stx.diag(jnp.ones(2)): "unused"})


@pytest.mark.parametrize(
    ("failure", "remedy"),
    [
        (stx.Status.NOT_CONVERGED, "max_iterations"),
        (stx.Status.UNRESOLVED, "higher precision"),
        (stx.Status.VIOLATED, "promises"),
    ],
)
def test_unwrap_reports_status_diagnostics_and_remedy(failure, remedy):
    value = jnp.array([1.0, jnp.nan])
    result = stx.Result(
        value, jnp.array([stx.Status.OK, failure]), stx.Diagnostics(0.001, 4, np.nan)
    )
    message = rf"{failure.name}.*backward_error=.*iterations=4.*{remedy}"
    with pytest.raises(RuntimeError, match=message):
        result.unwrap()


def test_unwrap_checks_results_under_jax_transformations():
    def answer(vector):
        return stx.compute(stx.diag(jnp.array([2.0, 3.0])) @ vector, errors="raise")

    vector = jnp.ones(2)
    np.testing.assert_array_equal(answer(vector), [2.0, 3.0])
    np.testing.assert_array_equal(jax.jit(answer)(vector), [2.0, 3.0])
    np.testing.assert_array_equal(jax.jit(jax.vmap(answer))(vector[None, :]), [[2.0, 3.0]])


def test_to_dense_supports_jax_transforms_and_checks_each_mapped_lane():
    limits = stx.Limits(max_dense_entries=4)

    def form(d):
        return stx.to_dense(stx.inv(stx.diag(d)), limits=limits)

    d = jnp.array([2.0, 4.0])
    expected = jnp.diag(1 / d)
    np.testing.assert_array_equal(jax.jit(form)(d), expected)
    np.testing.assert_array_equal(jax.jit(jax.vmap(form))(d[None]), expected[None])
    dg = -1 / d**2
    np.testing.assert_array_equal(jax.jvp(form, (d,), (jnp.ones_like(d),))[1], jnp.diag(dg))
    np.testing.assert_array_equal(jax.jit(jax.grad(lambda x: form(x).sum()))(d), dg)

    def pick(indices):
        return stx.to_dense(stx.selection(indices, 2), limits=limits)

    batch = jnp.array([[0, 1], [1, 0]])
    for inputs in (batch, batch[None]):
        mapped = jax.vmap(pick) if inputs.ndim == 2 else jax.vmap(jax.vmap(pick))
        run = jax.jit(mapped)
        np.testing.assert_array_equal(run(inputs), jnp.eye(2)[inputs])
        with pytest.raises(RuntimeError, match="VIOLATED"):
            run(inputs.at[..., 0, 1].set(-1)).block_until_ready()


def test_unwrap_after_a_mapped_conditional_checks_only_selected_branches():
    limits = stx.Limits(max_dense_entries=4)

    def choose(enabled, indices):
        return jax.lax.cond(
            enabled,
            lambda i: stx.results(stx.linalg.dense_entries(stx.selection(i, 2)), limits=limits),
            lambda _: stx.results(stx.linalg.dense_entries(stx.identity(2)), limits=limits),
            indices,
        )

    choose_batch = jax.jit(lambda flags, rows: jax.vmap(choose)(flags, rows).unwrap())
    valid_in_used_lane = jnp.array([[1, 0], [0, -1]])
    np.testing.assert_array_equal(
        choose_batch(jnp.array([True, False]), valid_in_used_lane),
        jnp.array([[[0, 1], [1, 0]], [[1, 0], [0, 1]]]),
    )

    with pytest.raises(RuntimeError, match="VIOLATED"):
        choose_batch(jnp.array([False, True]), valid_in_used_lane).block_until_ready()


def test_unwrap_checks_an_exact_integer_result_under_jit():
    @jax.jit
    def pick(indices):
        return stx.compute(stx.selection(indices, 2) @ jnp.array([5, 7]), errors="raise")

    np.testing.assert_array_equal(pick(jnp.array([1, 0])), [7, 5])
    with pytest.raises(RuntimeError, match="VIOLATED"):
        pick(jnp.array([1, -1])).block_until_ready()


@pytest.mark.torch
def test_to_dense_checks_the_status_in_torch_func_grad_and_jvp():
    torch = pytest.importorskip("torch")

    def form(d):
        return stx.to_dense(stx.inv(stx.diag(d)), limits=stx.Limits(max_dense_entries=4))

    d = torch.tensor([2.0, 4.0])
    gradient = -1 / d.square()
    torch.testing.assert_close(torch.func.grad(lambda z: form(z).sum())(d), gradient)
    _, tangent = torch.func.jvp(form, (d,), (torch.ones_like(d),))
    torch.testing.assert_close(tangent, torch.diag(gradient))
    with pytest.raises(RuntimeError, match="UNRESOLVED"):
        torch.func.jvp(form, (torch.zeros_like(d),), (torch.ones_like(d),))


@pytest.mark.usefixtures("jax_x64_disabled")
def test_to_dense_preserves_numpy_storage_precision_and_obeys_explicit_backend():
    for value in (2**32 + 1, 1.0 + 2.0**-35):
        raw = np.array([[value, 0]])
        source = stx.dense(raw).T
        actual = stx.to_dense(source, limits=stx.Limits(max_dense_entries=0))
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == raw.dtype
        np.testing.assert_array_equal(actual, raw.T)
        with stx.use_backend("jax"):
            selected = stx.to_dense(source, limits=stx.Limits(max_dense_entries=0))
            assert selected.dtype == jnp.asarray(raw).dtype


def test_to_dense_checks_the_budget_and_uses_the_shorter_side(monkeypatch):
    a = jnp.array([[1j, 2, -1], [3, 4j, 2]])
    b = jnp.array([2j, 3, 4])
    # With scaling on both sides, materialization still needs the shorter basis.
    rows = jnp.array([2, -3])
    operator = stx.diag(rows) @ stx.dense(a) @ stx.diag(b)
    matrix = rows[:, None] * a * b
    eye = jnp.eye
    sizes = []

    def basis(n, **kwargs):
        sizes.append(n)
        return eye(n, **kwargs)

    monkeypatch.setattr(jnp, "eye", basis)
    with pytest.raises(stx.PlanningError, match="6 entries.*Limits.max_dense_entries is 5"):
        stx.to_dense(operator, limits=stx.Limits(max_dense_entries=5))
    assert sizes == []
    np.testing.assert_array_equal(stx.to_dense(operator), matrix)
    np.testing.assert_array_equal(stx.to_dense(operator.H), matrix.conj().T)
    stored = stx.to_dense(stx.dense(matrix).H, limits=stx.Limits(max_dense_entries=0))
    np.testing.assert_array_equal(stored, matrix.conj().T)
    assert sizes == [2, 2]
