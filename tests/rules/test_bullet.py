import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases
from support.slicing import CASES, operators

import structax as stx
from structax import kernels
from structax.errors import Unsupported
from structax.ir import Region
from structax.operators import Dense, Identity, Sum
from structax.planner.search import search
from structax.planner.structure import split
from structax.queries import Apply, Trace, logabsdet
from structax.rules import Rules, check, derivatives, guard, reduction

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("failure", ("forward", "adjoint"))
def test_cotangent_status_is_isolated_by_rhs_column(failure):
    @reduction(Apply)
    def positive_inputs(a: Dense, vector):
        good = kernels.all(vector >= 0, axis=0)
        return guard(a.matvec(vector), check(good, per_column=True))

    rules = Rules((positive_inputs, derivatives.apply_pullback))

    def apply(matrix, rhs):
        return stx.compute(stx.apply(stx.dense(matrix), rhs), rules=rules).value

    a = jnp.array([[2.0, 0.5], [0.1, 3.0]])
    b = jnp.array([[1.0, 2.0, 0.5], [0.5, 1.0, 4.0]])
    if failure == "forward":
        b = b.at[0, 1].set(-2.0)
    _, pullback = jax.vjp(apply, a, b)
    seeds = jnp.ones_like(b).at[:, 1].set(0)
    da, db = pullback(seeds)
    np.testing.assert_allclose(da, seeds @ b.T)
    np.testing.assert_allclose(db, a.T @ seeds)

    seeds = seeds.at[:, 1].set(-1 if failure == "adjoint" else 1)
    da, db = pullback(seeds)
    assert np.isnan(da).all() and np.isnan(db[:, 1]).all()
    np.testing.assert_allclose(db[:, ::2], (a.T @ seeds)[:, ::2])


def test_nested_square_root_derivatives_at_a_scaled_identity():
    matrix = 2 * jnp.eye(2)
    factor = jnp.ones((2, 3))
    vector = jnp.ones(3)
    direction = jnp.array([[1.0, 0.25], [0.25, -0.5]])
    seed = jnp.array([0.5, -1.0])

    def value(a):
        root = stx.sqrt(stx.dense(a, stx.positive_definite))
        return stx.compute(stx.apply(root @ stx.dense(factor), vector)).value

    _, tangent = jax.jvp(value, (matrix,), (direction,))
    _, pullback = jax.vjp(value, matrix)
    (cotangent,) = pullback(seed)

    # At A = 2I, the Sylvester equation gives d sqrt(A) = dA / (2 sqrt(2)).
    rhs = (factor @ vector) / (2 * np.sqrt(2))
    np.testing.assert_allclose(tangent, direction @ rhs)
    np.testing.assert_allclose(cotangent, jnp.outer(seed, rhs))
    np.testing.assert_allclose(jnp.vdot(seed, tangent), jnp.vdot(cotangent, direction))


def test_dense_solve_and_logdet_under_jit_and_reverse_mode():
    matrix = jnp.array([[4.0, 1.0], [1.0, 3.0]])
    rhs = jnp.array([2.0, -1.0])
    weight = jnp.array([-0.3, 0.8])

    def structured(a, b):
        operator = stx.dense(a, stx.positive_definite)
        x, ell = stx.compute((stx.solve(operator, b), stx.logdet(operator)))
        return x.value, ell.value

    def reference(a, b):
        return jnp.linalg.solve(a, b), jnp.linalg.slogdet(a)[1]

    actual = jax.jit(structured)(matrix, rhs)
    expected = reference(matrix, rhs)
    for value, target in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, target, rtol=1e-12, atol=1e-12)

    for solve_weight, determinant_weight in ((weight, 0.0), (jnp.zeros_like(weight), 1.0)):

        def loss(function, a, b):
            x, ell = function(a, b)
            return solve_weight @ x + determinant_weight * ell

        gradients = jax.jit(jax.grad(lambda a, b: loss(structured, a, b), argnums=(0, 1)))
        targets = jax.grad(lambda a, b: loss(reference, a, b), argnums=(0, 1))
        for got, wanted in zip(gradients(matrix, rhs), targets(matrix, rhs), strict=True):
            np.testing.assert_allclose(got, wanted, rtol=1e-12, atol=1e-12)

    operator = stx.dense(matrix, stx.positive_definite)
    plan = stx.plan((stx.solve(operator, rhs), stx.logdet(operator)))
    forward = [instruction.op for instruction in plan.program.body]
    backward = [instruction.op for instruction in plan.reverse.scalar_program.body]
    assert forward.count("cholesky") == 1
    assert "solve_triangular" in backward
    assert {"lu", "cholesky", "eigh"}.isdisjoint(backward)


def test_complex_quad_pullbacks_agree_with_real_directional_differences():
    matrix = jnp.array([[2 + 0.3j, 0.4j], [-0.2 + 0.1j, 1.5 - 0.2j]])
    vector = jnp.array([0.6 + 0.8j, -0.2j])
    da = jnp.array([[0.1j, -0.5], [0.3 - 0.4j, 0.2j]])
    db = jnp.array([0.4 - 0.2j, 0.9j])
    weight = 0.75 - 0.6j
    for inverse in (False, True):

        def loss(a, b):
            operator = stx.dense(a)
            q = stx.quad(stx.inv(operator) if inverse else operator, b)
            return jnp.real(jnp.conj(weight) * stx.compute(q).value)

        def reference(a, b):
            x = jnp.linalg.solve(a, b) if inverse else a @ b
            return jnp.real(jnp.conj(weight) * jnp.vdot(b, x))

        ga, gb = jax.grad(loss, argnums=(0, 1))(matrix, vector)
        directional = jnp.real(jnp.sum(ga * da) + jnp.sum(gb * db))
        h = 1e-5
        finite = (
            reference(matrix + h * da, vector + h * db)
            - reference(matrix - h * da, vector - h * db)
        ) / (2 * h)
        np.testing.assert_allclose(directional, finite, rtol=1e-8, atol=1e-9)


def test_explicit_cg_preconditioner_is_factored_once_and_status_is_per_column():
    a = stx.diag(jnp.array([2.0, 3.0, 5.0]), stx.positive_definite)
    preconditioner = stx.dense(jnp.diag(jnp.array([4.0, 1.0, 1.0])), stx.positive_definite)
    b = jnp.array([[1.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    query = stx.solve(
        a, b, method=stx.CG(rtol=1e-12, max_iterations=1, preconditioner=preconditioner)
    )
    planned = stx.plan(query)
    root, _ = planned.graph.roots[0]
    trips = [int(times) for _, _, _, _, times in planned.choice[root].holes]
    assert trips == [4, 2]  # One iteration per column, plus a final action per column.
    answer = planned(query)
    np.testing.assert_array_equal(answer.status, [stx.Status.OK, stx.Status.NOT_CONVERGED])
    np.testing.assert_allclose(answer.value[:, 0], [0.5, 0.0, 0.0])
    assert np.isnan(answer.value[:, 1]).all()
    instructions = planned.program.body
    assert sum(i.op == "cholesky" for i in instructions) == 1
    (loop,) = (i for i in instructions if i.op == "conjugate_gradient")
    precondition = loop.inputs[2]
    assert "solve_triangular" in [i.op for i in precondition.body]
    assert "cholesky" not in [i.op for i in precondition.body]


@pytest.mark.slow
@pytest.mark.parametrize(
    "name",
    [
        *CASES,
        "structured quadratic",
        "weighted quadratic",
        "CG",
        "low-rank logdet",
        "complex Hermitian",
        "inverse diagonal and trace",
    ],
)
def test_pullback_programs_keep_factorizations_and_loops_independent_of_varied_inputs(name):
    examples = operators()
    if name in CASES:
        a, reference = examples.cases[name]()
        queries = (stx.solve(a, np.ones(reference.shape[0])), stx.slogdet(a))
    elif name in ("weighted quadratic", "structured quadratic", "CG"):
        scale = jnp.asarray(0.7) if name != "structured quadratic" else 1
        a = stx.kron(examples.A, examples.B) + scale * stx.kron(examples.C, examples.D)
        rhs = np.ones(a.shape[0])
        if name == "CG":
            queries = stx.solve(
                stx.assume(a, stx.positive_definite),
                rhs,
                method=stx.CG(rtol=1e-12, preconditioner=None),
            )
        else:
            queries = (stx.quad(stx.inv(a), rhs), stx.logdet(a))
    elif name == "low-rank logdet":
        update = np.arange(examples.A.shape[0], dtype=float)[:, None] / 5
        queries = stx.logdet(examples.A + stx.low_rank(update))
    else:
        h = stx.dense(jnp.array([[3 + 0j, 1j], [-1j, 2 + 0j]]), stx.positive_definite)
        if name == "complex Hermitian":
            queries = (stx.quad(stx.inv(h), jnp.ones(2)), stx.logdet(h))
        else:
            queries = (stx.diagonal(stx.inv(h)), stx.trace(stx.inv(h)))

    plan = stx.plan(queries)
    scalar = plan.reverse.scalar_program
    varied = set(scalar.inputs[-len(plan.program.inputs) :])
    _check_instructions(scalar.body, varied)


def _check_instructions(body, varied):
    for ins in body:
        arrays = [v for v in ins.inputs if not isinstance(v, Region)]
        regions = [v for v in ins.inputs if isinstance(v, Region)]
        if ins.op == "map":
            (region,) = regions
            local = varied.intersection(region.captures)
            local.update(p for p, v in zip(region.params, arrays, strict=True) if v in varied)
            _check_instructions(region.body, local)
            outputs = (*region.results, region.status)
            varied.update(out for out, v in zip(ins.outputs, outputs, strict=True) if v in local)
            continue
        depends = any(v in varied for v in arrays)
        for region in regions:
            depends |= bool(varied.intersection(region.captures))
            local = varied.intersection(region.captures)
            if depends:
                local.update(region.params)
            _check_instructions(region.body, local)
        if depends:
            assert kernels.kernel_kind(ins.op) is None, ins.op
            varied.update(ins.outputs)


def test_pullback_rejects_a_factorization_inside_a_map_and_selects_a_valid_trace():
    @reduction(Trace, proof="Structax.Derivatives.trace")
    def trace_by_mapped_cholesky(a: Dense):
        # ||L||_F² equals tr(A) for positive definite A = L Lᴴ.
        matrices = kernels.reshape(a.matrix, shape=(1, *a.shape))

        def trace(matrix):
            lower = kernels.cholesky(matrix)
            return kernels.sum(lower * kernels.conj(lower))

        traces = kernels.map(trace, matrices, count=1)
        return kernels.sum(traces)

    @reduction(Trace, proof="Structax.Derivatives.trace")
    def trace_by_map(a: Dense):
        rows = kernels.map(
            lambda pair, mask: kernels.sum(pair * mask),
            (a.matrix, kernels.eye(n=a.shape[0], dtype=a.dtype)),
            count=a.shape[0],
        )
        return kernels.sum(rows)

    a = jnp.array([[3.0, 0.5], [0.5, 2.0]])
    q = stx.trace(stx.dense(a, stx.positive_definite))
    only_cholesky = stx.rules.Rules(
        (trace_by_mapped_cholesky, stx.rules.derivatives.trace_pullback)
    )
    with pytest.raises(Unsupported, match=r"Trace\(Dense\).*cholesky"):
        stx.plan(q, rules=only_cholesky).reverse.scalar_program

    safe = only_cholesky.extend(trace_by_map)
    program = stx.plan(q, rules=safe).reverse.scalar_program
    (mapped,) = [ins for ins in program.body if ins.op == "map"]
    assert "cholesky" not in [ins.op for ins in mapped.inputs[0].body]
    grad = jax.grad(
        lambda matrix: (
            stx.compute(stx.trace(stx.dense(matrix, stx.positive_definite)), rules=safe).value
        )
    )
    np.testing.assert_allclose(grad(a), np.eye(2))


def test_unused_factorization_in_a_map_with_a_subquery_is_pruned():
    @reduction(Trace, proof="Structax.Derivatives.trace")
    def mapped_trace(a: Dense):
        def traced(matrix):
            kernels.cholesky(matrix)
            product = stx.rules.ask(stx.apply(stx.identity(a.shape[0]), matrix))
            return kernels.sum(kernels.diagonal(product))

        matrices = kernels.reshape(a.matrix, shape=(1, *a.shape))
        return kernels.sum(kernels.map(traced, matrices, count=1))

    rules = stx.rules.Rules((mapped_trace, stx.rules.closure.apply_leaf))
    rules = rules.extend(stx.rules.derivatives.trace_pullback)
    matrix = jnp.array([[2.0, 0.2], [0.2, 3.0]])
    query = stx.trace(stx.dense(matrix))
    plan = stx.plan(query, rules=rules)
    for program in (plan.program, plan.reverse.scalar_program):
        (mapped,) = (ins for ins in program.body if ins.op == "map")
        assert all(ins.op != "cholesky" for ins in mapped.inputs[0].body)
    np.testing.assert_allclose(plan(query).value, np.trace(matrix))


def test_pullback_verifier_refuses_cholesky_on_a_subquery_right_hand_side():
    @reduction(Apply)
    def identity_by_solve(a: Identity, vector):
        # L is nonsingular for every real R, so solving L X = L Rᵀ returns Rᵀ.
        transposed = kernels.transpose(vector)
        gram = transposed @ vector + kernels.eye(n=vector.shape[1], dtype=vector.dtype)
        lower = kernels.cholesky(gram)
        return kernels.transpose(kernels.solve_triangular(lower, lower @ transposed, lower=True))

    @reduction(Trace)
    def trace_via_identity(a: Dense):
        image = stx.rules.ask(stx.apply(stx.identity(a.shape[0]), a.matrix))
        return kernels.sum(kernels.diagonal(image))

    rules = stx.rules.Rules(
        (identity_by_solve, trace_via_identity, stx.rules.derivatives.trace_pullback)
    )
    matrix = jnp.array([[1.0, 2.0], [-0.5, 3.0]])
    query = stx.trace(stx.dense(matrix))
    plan = stx.plan(query, rules=rules)
    np.testing.assert_allclose(plan(query).value, np.trace(matrix))
    message = r"No admissible derivative for Trace\(Dense\): varied inputs reach cholesky"
    with pytest.raises(Unsupported, match=message):
        _ = plan.reverse.scalar_program
    with pytest.raises(Unsupported, match=message):
        jax.grad(lambda a: stx.compute(stx.trace(stx.dense(a)), rules=rules).value)(matrix)


@pytest.mark.parametrize("quantity", ["apply", "solve", "logdet"])
def test_hadamard_pullbacks_use_linear_form_producers(quantity):
    a = jnp.array([[2.0, 0.2], [0.2, 3.0]])
    b = jnp.array([[3.0, 0.5], [0.5, 1.0]])
    rhs = jnp.array([0.7, -0.3])
    weight = jnp.array([-0.6, 0.8])

    def structured(x, y):
        operator = stx.assume(stx.hadamard(stx.dense(x), stx.dense(y)), stx.positive_definite)
        if quantity == "logdet":
            return stx.compute(stx.logdet(operator)).value
        query = stx.solve(operator, rhs) if quantity == "solve" else stx.apply(operator, rhs)
        return weight @ stx.compute(query).value

    def reference(x, y):
        matrix = x * y
        if quantity == "logdet":
            return jnp.linalg.slogdet(matrix)[1]
        return weight @ (jnp.linalg.solve(matrix, rhs) if quantity == "solve" else matrix @ rhs)

    got = jax.jit(jax.grad(structured, argnums=(0, 1)))(a, b)
    expected = jax.grad(reference, argnums=(0, 1))(a, b)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_pullback_checks_a_dense_form_reached_through_a_rewrite():
    @stx.rules.rewrite()
    def store_sum(a: Sum):
        yield stx.dense(
            sum(w * t.matrix for w, t in zip(a.weights, a.terms, strict=True)), *a.properties
        )

    @reduction(
        Trace,
        when=stx.positive_definite,
        forms=lambda a: (stx.rules.shapes.Request(a, stx.rules.shapes.dense),),
    )
    def trace_from_lower(a: Dense, forms):
        lower = kernels.cholesky(forms[0].matrix)
        return kernels.sum(lower * lower)

    rules = stx.rules.Rules((store_sum, trace_from_lower, stx.rules.derivatives.trace_pullback))
    a, b = stx.dense(np.eye(2)), stx.dense(np.diag([2.0, 3.0]))
    query = stx.trace(stx.assume(a + b, stx.positive_definite))
    graph = search(split(query)[0], rules, stx.Limits(), check=False, varied=(0,))
    root, _ = graph.roots[0]
    assert not graph.candidates[root]
    assert any(r.rule is trace_from_lower and "cholesky" in r.reason for r in graph.refusals[root])


@pytest.mark.parametrize("inverse", [False, True])
def test_logabsdet_pullback_matches_the_magnitude_of_a_complex_determinant(inverse):
    matrix = jnp.array([[1.0 + 2.0j, 0.5j], [-0.3, -2.0 + 0.1j]])

    def loss(x):
        a = stx.dense(x)
        return stx.compute(logabsdet(stx.inv(a) if inverse else a)).value

    expected = jax.grad(lambda x: jnp.linalg.slogdet(jnp.linalg.inv(x) if inverse else x)[1])
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(matrix), expected(matrix), rtol=1e-12)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "name",
            [
                *CASES,
                "structured quadratic",
                "weighted quadratic",
                "CG",
                "low-rank logdet",
                "complex Hermitian",
                "inverse diagonal and trace",
            ],
        )
    )
)
def test_pullback_programs_keep_factorizations_and_loops_independent_of_varied_inputs_smoke(
    name,
):
    test_pullback_programs_keep_factorizations_and_loops_independent_of_varied_inputs(name)
