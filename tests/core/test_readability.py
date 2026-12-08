"""Readability: how a first-time user writes queries, inspects objects, and reads
errors and explanations."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(10)


def spd(k):
    x = rng.standard_normal((k, k))
    return jnp.asarray(x @ x.T + k * np.eye(k))


def psd(k):
    x = rng.standard_normal((k, k))
    return jnp.asarray(x @ x.T)


a, b, c, d = spd(30), spd(20), psd(30), psd(20)

A, B = sx.dense(a, sx.positive_definite), sx.dense(b, sx.positive_definite)

C, D = sx.dense(c, sx.positive_semidefinite), sx.dense(d, sx.positive_semidefinite)

K = sx.kron(A, B) + sx.kron(C, D)

y = jnp.asarray(rng.standard_normal(600))

e, f = psd(30), psd(20)

dense = jnp.kron(a, b) + jnp.kron(c, d)


def test_an_operator_times_an_array_is_a_lazy_query():
    q = K @ y
    assert isinstance(q, sx.Query)
    np.testing.assert_allclose(sx.compute(q).value, dense @ y)
    np.testing.assert_allclose(sx.compute(sx.inv(K) @ y).value, jnp.linalg.solve(dense, y))


def test_matvec_stays_the_explicit_unchecked_action():
    np.testing.assert_allclose(K.matvec(y), dense @ y)


def test_arithmetic_on_a_query_says_it_is_lazy():
    with pytest.raises(TypeError, match=r"sx\.compute"):
        (K @ y) + 1.0


def test_a_right_associated_product_says_how_to_write_it():
    with pytest.raises(TypeError, match=r"A @ B @ b"):
        A @ (A @ y[:30])


@pytest.mark.parametrize("given", ["operator", "array"])
def test_compute_says_what_to_pass(given):
    value = K if given == "operator" else y
    with pytest.raises(TypeError, match=r"sx\.solve\(K, b\)|K @ b"):
        sx.compute(value)


def test_repr_is_short_and_shows_structure_not_values():
    for obj in (K, sx.inv(K) @ y, sx.logdet(K)):
        text = repr(obj)
        assert len(text) < 240, text
        assert "array(" not in text and "[[" not in text
    assert "positive_definite" in repr(A)
    assert "30×30" in repr(A)


def test_a_refusal_names_what_its_options_fix():
    """The README's refusal: its first options promise A or B positive definite, which
    is what the pencil of a factor pair needs, so that is what the missing line names."""
    K2 = sx.kron(sx.dense(a), sx.dense(b)) + sx.kron(C, D)
    with pytest.raises(sx.PlanningError) as error:
        sx.plan(sx.solve(K2, y))
    text = str(error.value)
    missing = next(line for line in text.splitlines() if "missing" in line)
    assert "pencil" in missing, text


def test_explain_shows_only_the_users_expression_and_its_forms():
    """No internal path such as K.form.factors[1]; a part of a form is named by what it
    is a form of."""
    m, n = 6, 40
    col = jnp.zeros(m).at[0].set(3.0).at[1].set(-0.5).at[-1].set(-0.5)
    off, main = jnp.full(n - 1, 0.2), jnp.full(n, 2.0)
    C1 = sx.circulant(col, sx.positive_definite)
    B1 = sx.banded((off, main, off), (-1, 0, 1), sx.positive_definite)
    B2 = sx.banded((2 * off, main, 2 * off), (-1, 0, 1), sx.positive_definite)
    C2 = sx.circulant(0.5 * col, sx.positive_definite)
    K3 = sx.kron(C1, B1) + sx.kron(C2, B2)
    text = sx.explain(sx.solve(K3, jnp.ones(m * n)))
    assert ".form" not in text


def test_lazy_product_and_solve_compose_with_jit_and_vmap():
    diagonal = jnp.array([[1.0, 2.0], [4.0, 8.0]])
    rhs = jnp.array([[2.0, 6.0], [8.0, 32.0]])

    def both(entries, b):
        operator = sx.diag(entries)
        return sx.compute((operator @ b, sx.inv(operator) @ b))

    product, solve = jax.jit(jax.vmap(both))(diagonal, rhs)
    assert isinstance(product, sx.Result) and product.ok and solve.ok
    np.testing.assert_allclose(product.value, diagonal * rhs)
    np.testing.assert_allclose(solve.value, rhs / diagonal)


def test_constructing_a_query_does_not_call_an_action():
    def action(x):
        pytest.fail("the operator was applied while constructing a query")

    operator = sx.linear(action, (3, 2), np.float64)
    rhs = np.ones((2, 4))
    query = operator @ rhs
    assert query.operator is operator and query.vector is rhs
    with pytest.raises(ValueError, match="2 rows"):
        operator @ rhs.T


def test_reflected_and_unary_arithmetic_point_to_the_computed_value():
    query = sx.logdet(sx.identity(2))
    for operation in (
        lambda: np.ones(2) + query,
        lambda: jnp.ones(2) / query,
        lambda: sx.identity(2) * query,
        lambda: query @ np.eye(2),
        lambda: -query,
        lambda: 2**query,
    ):
        with pytest.raises(TypeError, match=r"sx\.compute\(query\)\.value"):
            operation()


def test_operator_and_query_repr_show_structure_and_settings_without_reading_values():
    entries = jax.ShapeDtypeStruct((3, 2), np.complex128)
    operator = sx.dense(entries).H
    assert repr(operator) == str(operator) == "Dense(2×3, complex128, adjoint)"
    scaled = jax.ShapeDtypeStruct((), np.float64) * operator
    assert "scalar[float64]" in repr(scaled)
    q = sx.lstsq(scaled, jax.ShapeDtypeStruct((2,), np.float64), rtol=0.002)
    assert "vector=(2,) float64" in repr(q) and "rtol=0.002" in repr(q)
    estimated = sx.trace(sx.identity(3), method=sx.Hutchinson(8), key=jax.random.key(12345))
    assert "sx.Hutchinson(probes=8)" in str(estimated)
    assert "key=() key" in str(estimated) and "12345" not in str(estimated)
    wide = sx.kron(*(sx.diag(np.ones(2)) for _ in range(20)))
    assert "…" in repr(wide) and len(repr(wide)) < 240
    deep = sx.dense(np.eye(2))
    for _ in range(12):
        deep = sx.sqrt(deep)
    assert "…" in repr(deep) and len(repr(deep)) < 240


def test_preconditioner_factory_repr_does_not_show_its_captured_array():
    def factory(operator, *, weights):
        return sx.diag(weights)

    captured = partial(factory, weights=np.arange(1000.0))
    query = sx.solve(sx.identity(2), np.ones(2), method=sx.CG(preconditioner=captured))
    text = repr(query)
    assert len(text) < 160 and "preconditioner=<factory>" in text
    assert "array(" not in text
    named = sx.Hutchinson(8, solve=sx.CG(preconditioner=factory))
    assert f"preconditioner={factory.__qualname__}" in named.describe()


def test_jit_can_display_a_closed_over_status_and_diagnostics():
    status = jnp.array([sx.Status.OK, sx.Status.VIOLATED], dtype=jnp.int32)
    errors = jnp.array([np.nan, 1e-16])
    unused = jnp.full(2, np.nan)
    shown = []

    @jax.jit
    def show(vector):
        shown.append(repr(sx.Result(vector, status, sx.Diagnostics(errors, unused, unused))))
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
    measured = sx.Diagnostics(errors[1], nan, nan)
    scalar = sx.Result(errors, status[0], measured)
    assert repr(scalar) == "Result(value=(2,) float64, status=OK, backward_error=2.4e-16)"
    assert repr(measured) == "Diagnostics(backward_error=2.4e-16)"
    assert repr(sx.Diagnostics(errors * nan, nan, nan)) == "Diagnostics()"
    shown = []

    def show(s, e):
        result = sx.Result((e, e), s, sx.Diagnostics(e, nan, nan))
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
    queries = sx.solve(K, y), sx.logdet(K)
    A, B = K.terms[0].factors
    C, _ = K.terms[1].factors
    planned = sx.plan(queries)
    plain = planned.explain()
    named = sx.explain(queries, names={K: "precision", A: "A", B: "B", C: "C"})
    assert "solve(precision, y)" in named
    assert "pencil  (A, C)" in named
    verified = next(line for line in named.splitlines() if line.startswith("verified"))
    relied = next(line for line in named.splitlines() if line.startswith("relied on"))
    assert "A positive_definite" in verified
    assert "A hermitian" in relied
    assert sx.plan(queries) is planned and planned.explain() == plain
    with pytest.raises(ValueError, match="not part of these queries"):
        sx.explain(queries, names={sx.diag(jnp.ones(2)): "unused"})


@pytest.mark.parametrize(
    ("failure", "remedy"),
    [
        (sx.Status.NOT_CONVERGED, "max_iterations"),
        (sx.Status.UNRESOLVED, "higher precision"),
        (sx.Status.VIOLATED, "promises"),
    ],
)
def test_unwrap_reports_status_diagnostics_and_remedy(failure, remedy):
    value = jnp.array([1.0, jnp.nan])
    result = sx.Result(value, jnp.array([sx.Status.OK, failure]), sx.Diagnostics(0.001, 4, np.nan))
    message = rf"{failure.name}.*backward_error=.*iterations=4.*{remedy}"
    with pytest.raises(RuntimeError, match=message):
        result.unwrap()


def test_unwrap_checks_results_under_jax_transformations():
    def answer(vector):
        return sx.compute(sx.diag(jnp.array([2.0, 3.0])) @ vector).unwrap()

    vector = jnp.ones(2)
    np.testing.assert_array_equal(answer(vector), [2.0, 3.0])
    np.testing.assert_array_equal(jax.jit(answer)(vector), [2.0, 3.0])
    np.testing.assert_array_equal(jax.jit(jax.vmap(answer))(vector[None, :]), [[2.0, 3.0]])


def test_to_dense_supports_jax_transforms_and_checks_each_mapped_lane():
    limits = sx.Limits(form=4)

    def form(d):
        return sx.to_dense(sx.inv(sx.diag(d)), limits=limits)

    d = jnp.array([2.0, 4.0])
    expected = jnp.diag(1 / d)
    np.testing.assert_array_equal(jax.jit(form)(d), expected)
    np.testing.assert_array_equal(jax.jit(jax.vmap(form))(d[None]), expected[None])
    dg = -1 / d**2
    np.testing.assert_array_equal(jax.jvp(form, (d,), (jnp.ones_like(d),))[1], jnp.diag(dg))
    np.testing.assert_array_equal(jax.jit(jax.grad(lambda x: form(x).sum()))(d), dg)

    def pick(indices):
        return sx.to_dense(sx.select(indices, 2), limits=limits)

    batch = jnp.array([[0, 1], [1, 0]])
    for inputs in (batch, batch[None]):
        mapped = jax.vmap(pick) if inputs.ndim == 2 else jax.vmap(jax.vmap(pick))
        run = jax.jit(mapped)
        np.testing.assert_array_equal(run(inputs), jnp.eye(2)[inputs])
        with pytest.raises(RuntimeError, match="VIOLATED"):
            run(inputs.at[..., 0, 1].set(-1)).block_until_ready()


def test_unwrap_after_a_mapped_conditional_checks_only_selected_branches():
    limits = sx.Limits(form=4)

    def choose(enabled, indices):
        return jax.lax.cond(
            enabled,
            lambda i: sx.compute(sx.matrix(sx.select(i, 2)), limits=limits),
            lambda _: sx.compute(sx.matrix(sx.identity(2)), limits=limits),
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
        return sx.compute(sx.select(indices, 2) @ jnp.array([5, 7])).unwrap()

    np.testing.assert_array_equal(pick(jnp.array([1, 0])), [7, 5])
    with pytest.raises(RuntimeError, match="VIOLATED"):
        pick(jnp.array([1, -1])).block_until_ready()


def test_to_dense_checks_the_status_in_torch_func_grad_and_jvp():
    torch = pytest.importorskip("torch")

    def form(d):
        return sx.to_dense(sx.inv(sx.diag(d)), limits=sx.Limits(form=4))

    d = torch.tensor([2.0, 4.0])
    gradient = -1 / d.square()
    torch.testing.assert_close(torch.func.grad(lambda z: form(z).sum())(d), gradient)
    _, tangent = torch.func.jvp(form, (d,), (torch.ones_like(d),))
    torch.testing.assert_close(tangent, torch.diag(gradient))
    with pytest.raises(RuntimeError, match="UNRESOLVED"):
        torch.func.jvp(form, (torch.zeros_like(d),), (torch.ones_like(d),))


def test_to_dense_preserves_numpy_storage_precision_and_obeys_explicit_backend():
    with jax.enable_x64(False):
        for value in (2**32 + 1, 1.0 + 2.0**-35):
            raw = np.array([[value, 0]])
            source = sx.dense(raw).T
            actual = sx.to_dense(source, limits=sx.Limits(form=0))
            assert isinstance(actual, np.ndarray)
            assert actual.dtype == raw.dtype
            np.testing.assert_array_equal(actual, raw.T)
            with sx.use_backend("jax"):
                selected = sx.to_dense(source, limits=sx.Limits(form=0))
                assert selected.dtype == jnp.asarray(raw).dtype


def test_to_dense_checks_the_budget_and_uses_the_shorter_side(monkeypatch):
    a = jnp.array([[1j, 2, -1], [3, 4j, 2]])
    b = jnp.array([2j, 3, 4])
    matrix = a * b
    operator = sx.dense(a) @ sx.diag(b)
    eye = jnp.eye
    sizes = []

    def basis(n, **kwargs):
        sizes.append(n)
        return eye(n, **kwargs)

    monkeypatch.setattr(jnp, "eye", basis)
    with pytest.raises(sx.PlanningError, match="6 entries.*limit is 5"):
        sx.to_dense(operator, limits=sx.Limits(form=5))
    assert sizes == []
    np.testing.assert_array_equal(sx.to_dense(operator), matrix)
    np.testing.assert_array_equal(sx.to_dense(operator.H), matrix.conj().T)
    stored = sx.to_dense(sx.dense(matrix).H, limits=sx.Limits(form=0))
    np.testing.assert_array_equal(stored, matrix.conj().T)
    assert sizes == [2, 2]
