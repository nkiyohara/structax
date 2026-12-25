"""Search-time capability admissibility, frozen-plan targets and the stability tier.

Each detector has an allowed example and a control it must reject: an unverified
nested mode combination, a refused device or TF32 request, unavailable precision
for a frozen plan, and a route that squares the condition number.
"""

from dataclasses import dataclass, replace

import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.backends import by_name
from structax.egraph import saturate_operators
from structax.errors import RuleDefinitionError, Unsupported
from structax.generic import closure
from structax.ir.runtime import requested_mode, validate_target
from structax.limits import STABILITY_TIERS
from structax.operators import BlockDiagonal, Dense, Diagonal
from structax.operators.expressions import Product
from structax.queries import Apply, Trace
from structax.rules import reduction, rewrite

ALL = ("eager", "compiled", "batched", "differentiated")
COMBINED = ("compiled", "batched", "differentiated")


def _kernel(requires, *, flops, combinations=()):
    return k.composite_kernel(
        kernel_id=None,
        result=lambda x: (x.shape, x.dtype),
        flops=lambda x: flops * x.shape[0],
        requires=requires,
        modes=ALL,
        combinations=combinations,
    )


# Each mode is supported separately, but the combination is not certified.
@_kernel(("mul",), flops=1)
def separate_inner(x):
    return x * 2


# Certifies the combination, but depends on a kernel that does not.
@_kernel(("separate_inner",), flops=1, combinations=(COMBINED,))
def nested_outer(x):
    return separate_inner(x)


@_kernel(("mul",), flops=3, combinations=(COMBINED,))
def certified_inner(x):
    return x * 2


@_kernel(("certified_inner",), flops=3, combinations=(COMBINED,))
def certified_outer(x):
    return certified_inner(x)


@k.composite_kernel(
    kernel_id="v041.eager_scale",
    result=lambda x: (x.shape, x.dtype),
    flops=lambda x: x.shape[0],
    requires=("mul",),
    modes=("eager",),
)
def eager_scale(x):
    return x * 2


LIBRARY = k.Kernels.compose(
    k.CORE, k.Kernels(separate_inner, nested_outer, certified_inner, certified_outer, eager_scale)
)


@reduction(Apply)
def cheap_nested(a: Diagonal, vector):
    return nested_outer(vector) * (a.values * 0.5)


@reduction(Apply)
def dear_certified(a: Diagonal, vector):
    return certified_outer(vector) * (a.values * 0.5)


@reduction(Apply)
def cheap_eager(a: Diagonal, vector):
    return eager_scale(vector) * (a.values * 0.5)


ROUTES = stx.rules.Rules((cheap_nested, dear_certified))


def _jax():
    return pytest.importorskip("jax")


def _diagonal_query(xp):
    return stx.diag(xp.asarray([2.0, 4.0])) @ xp.asarray([1.0, 2.0])


def test_nested_combination_needs_certification_at_every_level():
    _jax()
    binding = LIBRARY.bind(by_name("jax"))
    table = binding.table
    # Allowed: every level certifies the ordered combination.
    assert binding.supports("certified_outer", mode=COMBINED) is True
    assert table.refusal("certified_outer", mode=COMBINED) is None
    # Separate support for each mode is not enough, also one dependency down.
    for mode in COMBINED:
        assert binding.supports("separate_inner", mode=mode) is True
        assert binding.supports("nested_outer", mode=mode) is True
    assert binding.supports("separate_inner", mode=COMBINED) is None
    assert binding.supports("nested_outer", mode=COMBINED) is None
    why = table.refusal("nested_outer", mode=COMBINED)
    assert why.startswith("nested_outer -> separate_inner")
    assert "ordered combination" in why
    # The order of a combination is part of the request.
    reordered = ("batched", "compiled", "differentiated")
    assert binding.supports("certified_outer", mode=reordered) is None
    assert "ordered combination" in table.refusal("certified_outer", mode=reordered)
    # A refused mode anywhere in the dependency chain wins over an unverified one.
    assert binding.supports("eager_scale", mode=COMBINED) is False
    assert "eager_scale does not support compiled" in table.refusal("eager_scale", mode=COMBINED)


def test_device_dtype_and_tf32_refusals_name_their_axis():
    table = k.Kernels.compose(k.CORE, k.Kernels(eager_scale)).bind(by_name("numpy")).table
    assert table.supports("eager_scale", device="cpu") is True
    assert table.supports("eager_scale", device="cuda") is False
    assert "device 'cuda'" in table.refusal("eager_scale", device="cuda")
    assert table.supports("eager_scale", tf32=True) is False
    assert "TF32" in table.refusal("eager_scale", tf32=True)
    assert table.supports("cholesky", dtypes=(np.dtype("float16"),)) is False
    assert "float16" in table.refusal("cholesky", dtypes=(np.dtype("float16"),))
    assert table.refusal("cholesky", dtypes=(np.dtype("float32"),)) is None
    # Unverified device support propagates from the native dependency.
    _jax()
    jax_table = LIBRARY.bind(by_name("jax")).table
    assert jax_table.supports("certified_outer", device="cuda") is None
    assert "device 'cuda'" in jax_table.refusal("certified_outer", device="cuda")


def test_search_filters_unverified_combination_before_selection():
    _jax()
    import jax.numpy as jnp

    with stx.use_backend("jax"):
        query = _diagonal_query(jnp)
        # Allowed: eager ranking keeps the cheaper route.
        eager = stx.plan(query, rules=ROUTES.with_kernels(LIBRARY))
        assert cheap_nested in eager.rules_used
        # The certified alternative wins the combined request without a late failure.
        combined = stx.plan(query, rules=ROUTES.with_kernels(LIBRARY, mode=COMBINED))
        assert dear_certified in combined.rules_used
        assert cheap_nested not in combined.rules_used
        np.testing.assert_array_equal(combined(query), [2.0, 8.0])
        np.testing.assert_array_equal(combined.compile()(query), [2.0, 8.0])
        # Control: without the certified route the request is refused during search.
        only_nested = ROUTES.without("dear_certified").with_kernels(LIBRARY, mode=COMBINED)
        with pytest.raises(stx.PlanningError, match="cheap_nested.*nested_outer"):
            stx.plan(query, rules=only_nested)


def test_compile_validates_frozen_choices_without_replanning():
    _jax()
    import jax.numpy as jnp

    with stx.use_backend("jax"):
        query = _diagonal_query(jnp)
        alternatives = stx.rules.Rules((cheap_eager, dear_certified)).with_kernels(LIBRARY)
        eager = stx.plan(query, rules=alternatives)
        assert cheap_eager in eager.rules_used
        before = (eager.rules_used, str(eager.cost()), eager._program)
        with pytest.raises(
            Unsupported,
            match=(
                r"eager_scale is unsupported for compiled execution: eager_scale does not "
                r"support compiled execution\. .*replan with "
                r"rules\.with_kernels\(rules\.kernels, mode='compiled'\)"
            ),
        ):
            eager.compile()
        # A refused compile keeps the frozen choices, costs and eager execution.
        assert (eager.rules_used, str(eager.cost()), eager._program) == before
        np.testing.assert_array_equal(eager(query), [2.0, 8.0])

        # Allowed: an eager plan whose choices support compilation keeps them.
        supported = stx.plan(query, rules=ROUTES.without("cheap_nested").with_kernels(LIBRARY))
        chosen = (supported.rules_used, str(supported.cost()))
        compiled = supported.compile()
        assert compiled.plan is supported
        assert (compiled.plan.rules_used, str(compiled.plan.cost())) == chosen
        np.testing.assert_array_equal(compiled(query), [2.0, 8.0])


def test_compile_checks_the_plan_target_including_its_combination():
    _jax()
    import jax.numpy as jnp

    assert requested_mode("eager", "compiled") == "compiled"
    assert requested_mode("batched", "compiled") == "compiled"
    assert requested_mode(COMBINED, "compiled") == COMBINED
    assert requested_mode(("batched", "differentiated"), "compiled") == "compiled"
    with stx.use_backend("jax"):
        query = _diagonal_query(jnp)
        eager = stx.plan(query, rules=ROUTES.with_kernels(LIBRARY))
        assert cheap_nested in eager.rules_used
        eager.compile()  # Allowed: each instruction supports compilation alone.
        # Control: the same frozen choices under a combined target are refused.
        # No search runs: the refusal names the existing instruction.
        frozen = replace(eager, rules=ROUTES.with_kernels(LIBRARY, mode=COMBINED))
        with pytest.raises(
            Unsupported,
            match=r"nested_outer is unverified for compiled then batched then differentiated"
            r".*separate_inner.*ordered combination.*mode=\('compiled', 'batched'",
        ):
            frozen.compile()
        assert frozen.rules_used == eager.rules_used


def test_frozen_target_refuses_device_and_tf32():
    _jax()
    import jax.numpy as jnp

    with stx.use_backend("jax"):
        query = _diagonal_query(jnp)
        plan = stx.plan(query, rules=ROUTES.with_kernels(LIBRARY, device="cpu"))
        validate_target(plan._program, plan.rules.bind(plan.backend), mode="compiled")
        for target, pattern in (
            ({"device": "cuda"}, r"on device 'cuda'.*device='cuda'"),
            ({"tf32": True}, r"with TF32.*TF32.*tf32=True"),
        ):
            binding = ROUTES.with_kernels(LIBRARY, **target).bind(plan.backend)
            with pytest.raises(Unsupported, match=pattern):
                validate_target(plan._program, binding, mode="compiled")


def test_compile_refuses_precision_the_target_cannot_provide():
    jax = _jax()
    import jax.numpy as jnp

    enabled = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", True)
        with stx.use_backend("jax"):
            d = jnp.asarray([2.0, 4.0], dtype=jnp.float32)
            query = stx.solve(stx.diag(d, stx.positive_definite), jnp.ones(2, jnp.float32))
            plan = stx.plan(query, limits=stx.Limits(working_dtype="float64"))
            plan.compile()  # Allowed: the precision is available.
            jax.config.update("jax_enable_x64", False)
            # Control: JAX would silently narrow float64 to float32.
            with pytest.raises(Unsupported, match=r"float64.*jax_enable_x64"):
                plan.compile()
    finally:
        jax.config.update("jax_enable_x64", enabled)


def test_numpy_compile_keeps_its_eager_wrapper():
    with stx.use_backend("numpy"):
        query = _diagonal_query(np)
        rules = stx.rules.Rules((cheap_eager,)).with_kernels(LIBRARY)
        plan = stx.plan(query, rules=rules)
        np.testing.assert_array_equal(plan.compile()(query), [2.0, 8.0])


@reduction(Apply, squares_condition=True)
def squaring_route(a: Diagonal, vector):
    return vector * a.values


@reduction(Apply)
def unsquared_route(a: Diagonal, vector):
    return (vector * 2) * (a.values * 0.5)


def test_stability_tier_is_opt_in_and_validated():
    assert STABILITY_TIERS[0] == "any"
    assert stx.Limits().stability == "any"
    assert "stability" not in repr(stx.Limits())
    assert repr(stx.Limits(stability="unsquared")) == "Limits(stability='unsquared')"
    for invalid in ("UNSQUARED", None, 2):
        with pytest.raises(ValueError, match="stability"):
            stx.Limits(stability=invalid)
    assert squaring_route.squares_condition and not unsquared_route.squares_condition
    with pytest.raises(RuleDefinitionError, match="squares_condition"):
        replace(unsquared_route, squares_condition=1)


def test_unsquared_tier_refuses_kappa_squared_routes_during_search():
    rules = stx.rules.Rules((squaring_route, unsquared_route)).with_kernels(k.CORE)
    with stx.use_backend("numpy"):
        query = _diagonal_query(np)
        # Allowed: the default tier ranks by cost alone, with no stability penalty.
        default = stx.plan(query, rules=rules)
        assert squaring_route in default.rules_used
        alone = stx.plan(query, rules=rules.without("unsquared_route"))
        assert str(default.cost()) == str(alone.cost())
        stable = stx.plan(query, rules=rules, limits=stx.Limits(stability="unsquared"))
        assert squaring_route not in stable.rules_used
        assert unsquared_route in stable.rules_used
        np.testing.assert_array_equal(stable(query), default(query))
        # Control: with no other route, the tier refuses during search and says why.
        with pytest.raises(stx.PlanningError, match=r"squaring_route squares.*κ²") as error:
            stx.plan(
                query,
                rules=rules.without("unsquared_route"),
                limits=stx.Limits(stability="unsquared"),
            )
        assert "stability='any'" in str(error.value)


def test_unsquared_tier_reaches_factorizations():
    with stx.use_backend("numpy"):
        a = np.array([[4.0, 1.0], [1.0, 3.0]])
        query = stx.solve(stx.assume(stx.dense(a), stx.positive_definite), np.ones(2))
        rules = stx.api.default_rules
        cholesky = next(rule for rule in rules if rule.name == "cholesky")
        assert not cholesky.squares_condition
        marked = replace(cholesky, squares_condition=True)
        squared = stx.rules.Rules(
            tuple(marked if r is cholesky else r for r in rules)
        ).with_kernels(rules.kernels)
        assert marked in stx.plan(query, rules=squared).rules_used
        stable = stx.plan(query, rules=squared, limits=stx.Limits(stability="unsquared"))
        assert marked not in stable.rules_used
        np.testing.assert_allclose(stable(query), np.linalg.solve(a, np.ones(2)))


# Rewrites, optional norm bounds and public diagnostics under a refused target.
DEFAULT_LIBRARY = k.Kernels.compose(stx.api.default_rules.kernels, k.Kernels(eager_scale))


@rewrite(Product)
def scaled_diagonal_product(a):
    """D₁ D₂ is diagonal, formed with an eager-only kernel."""
    if len(a.factors) == 2 and all(isinstance(f, Diagonal) for f in a.factors):
        yield Diagonal(eager_scale(a.factors[0].values) * a.factors[1].values * 0.5)


@rewrite(Product)
def fold_diagonal_product(a):
    """D₁ D₂ is the diagonal of the products."""
    if len(a.factors) == 2 and all(isinstance(f, Diagonal) for f in a.factors):
        yield Diagonal(a.factors[0].values * a.factors[1].values)


@dataclass(frozen=True, repr=False, eq=False)
class MyDiagonal(Diagonal):
    def norm_bound(self):
        return k.max(k.abs(eager_scale(self.values))) * 0.5


@k.composite_kernel(
    kernel_id="v041.lower_factor",
    result=lambda x: (x.shape, x.dtype),
    flops=lambda x: x.shape[0] ** 3,
    requires=("cholesky",),
)
def lower_factor(x):
    return k.cholesky(x)


@reduction(Apply)
def apply_through_factor(a: Dense, vector):
    lower = lower_factor(a.matrix)
    return lower @ (lower.T @ vector)


def test_refused_rewrite_kernel_leaves_direct_routes_searchable():
    _jax()
    import jax.numpy as jnp

    with stx.use_backend("jax"):
        query = (stx.diag(jnp.asarray([2.0, 4.0])) @ stx.diag(jnp.asarray([3.0, 5.0]))) @ (
            jnp.ones(2)
        )
        only = stx.rules.Rules((scaled_diagonal_product, closure.apply_leaf))
        # Allowed: the rewrite is the eager route.
        eager = stx.plan(query, rules=only.with_kernels(DEFAULT_LIBRARY))
        assert scaled_diagonal_product in eager.rules_used
        np.testing.assert_array_equal(eager(query), [6.0, 20.0])
        # Control: compiled search refuses the rewrite and names its kernel.
        with pytest.raises(
            stx.PlanningError,
            match=r"scaled_diagonal_product: eager_scale is unsupported for compiled",
        ):
            stx.plan(query, rules=only.with_kernels(DEFAULT_LIBRARY, mode="compiled"))
        # A valid direct product reduction still wins without an aborted search.
        both = stx.rules.Rules((scaled_diagonal_product, closure.apply_leaf, closure.apply_product))
        compiled = stx.plan(query, rules=both.with_kernels(DEFAULT_LIBRARY, mode="compiled"))
        assert closure.apply_product in compiled.rules_used
        assert scaled_diagonal_product not in compiled.rules_used
        np.testing.assert_array_equal(compiled.compile()(query), [6.0, 20.0])


def test_refused_norm_bound_falls_back_to_the_planned_helper():
    _jax()
    import jax.numpy as jnp

    with stx.use_backend("jax"):
        query = stx.solve(MyDiagonal(jnp.asarray([2.0, 4.0])), jnp.ones(2))
        # Allowed: eager execution uses the operator's own bound.
        eager = stx.plan(query, rules=stx.api.default_rules.with_kernels(DEFAULT_LIBRARY))
        np.testing.assert_array_equal(eager(query), [0.5, 0.25])
        # Control: compiled search and assembly both fall back to the stored norm.
        rules = stx.api.default_rules.with_kernels(DEFAULT_LIBRARY, mode="compiled")
        compiled = stx.plan(query, rules=rules, verify_residuals=True)
        assert "norm_stored" in {rule.name for rule in compiled.rules_used}
        np.testing.assert_array_equal(compiled(query), [0.5, 0.25])
        np.testing.assert_array_equal(compiled.compile()(query), [0.5, 0.25])


def test_planner_errors_keep_capability_reasons():
    _jax()
    import jax.numpy as jnp

    with stx.use_backend("jax"):
        query = _diagonal_query(jnp)
        rules = stx.rules.Rules((cheap_eager,))
        reasons = {}
        for target, expected in (
            ({"device": "cuda"}, "eager_scale has no verified support on device 'cuda'"),
            ({"tf32": True}, "eager_scale has no verified TF32 support"),
            ({"mode": "compiled"}, "eager_scale does not support compiled execution"),
        ):
            with pytest.raises(stx.PlanningError) as error:
                stx.plan(query, rules=rules.with_kernels(LIBRARY, **target))
            assert expected in str(error.value)
            reasons[expected] = str(error.value)
        assert len(set(reasons.values())) == 3
    with stx.use_backend("numpy"):
        a = np.array([[4.0, 1.0], [1.0, 3.0]])
        factored = stx.rules.Rules((apply_through_factor,)).with_kernels(
            k.Kernels.compose(k.CORE, k.Kernels(lower_factor))
        )
        # Allowed: float32 factors through the nested Cholesky.
        single = stx.dense(a.astype(np.float32)) @ np.ones(2, np.float32)
        np.testing.assert_allclose(stx.plan(single, rules=factored)(single), a @ np.ones(2))
        # Control: float16 keeps the dependency path and the precision remedy.
        half = stx.dense(a.astype(np.float16)) @ np.ones(2, np.float16)
        with pytest.raises(stx.PlanningError) as error:
            stx.plan(half, rules=factored)
        message = str(error.value)
        assert "lower_factor is unsupported for eager execution" in message
        assert "lower_factor -> cholesky refuses float16" in message
        assert 'Limits(working_dtype="float32")' in message


def test_unsquared_tier_refuses_kappa_squared_rewrites():
    with stx.use_backend("numpy"):
        query = stx.logdet(
            stx.diag(np.array([2.0, 4.0, 1.0])) @ stx.diag(np.array([3.0, 5.0, 2.0]))
        )
        marked = replace(fold_diagonal_product, squares_condition=True)
        assert rewrite(Product, squares_condition=True)(
            fold_diagonal_product.body
        ).squares_condition
        rules = stx.api.default_rules.extend(marked)
        # Allowed: the default tier selects the marked rewrite by cost.
        default = stx.plan(query, rules=rules)
        assert marked in default.rules_used
        # Control: the unsquared tier refuses it and selects another route.
        stable = stx.plan(query, rules=rules, limits=stx.Limits(stability="unsquared"))
        assert marked not in stable.rules_used
        np.testing.assert_allclose(stable(query), np.log(2.0 * 3 * 4 * 5 * 1 * 2))


@rewrite(squares_condition=True)
def marked_unwrap(a: Product):
    if len(a.factors) == 1 and isinstance(a.factors[0], BlockDiagonal):
        if len(a.factors[0].blocks) == 1:
            yield a.factors[0].blocks[0]


@rewrite()
def single_factor(a: Product):
    if len(a.factors) == 1:
        yield a.factors[0]


@rewrite()
def single_block(a: BlockDiagonal):
    if len(a.blocks) == 1:
        yield a.blocks[0]


@reduction(Trace, where=lambda a: all(isinstance(b, Dense) for b in a.blocks))
def scalar_blocks(a: BlockDiagonal):
    return sum(b.matrix[0, 0] for b in a.blocks)


@pytest.mark.parametrize(
    "order",
    [
        (single_factor, single_block),
        (marked_unwrap, single_factor, single_block),
        (single_factor, single_block, marked_unwrap),
    ],
    ids=["unmarked", "marked-first", "marked-last"],
)
def test_refused_rewrite_never_shadows_a_permitted_path(order):
    with stx.use_backend("numpy"):
        a, b = (stx.dense(np.array([[v]])) for v in (2.0, 3.0))
        query = stx.trace(BlockDiagonal((Product((BlockDiagonal((a,)),)), b)))
        rules = stx.rules.Rules((*order, scalar_blocks))
        unsquared = stx.Limits(stability="unsquared")
        # Saturation skips the marked rule in every registration order.
        plan = stx.plan(query, rules=rules, limits=unsquared)
        assert plan(query) == 5
        assert marked_unwrap not in plan.rules_used
        assert all(step.rule is not marked_unwrap for step in plan.rewrite_steps)
        # Allowed: the default tier may still use it.
        assert stx.plan(query, rules=rules)(query) == 5


def _proof_to_block(graph, root):
    """Rule names on each proof path from the root to its dense block."""
    return {
        tuple(step.rule.name for step in path)
        for other, path in graph.equivalents(root)
        if isinstance(other, Dense)
    }


@pytest.mark.parametrize("reuse", ["saturate", "fork", "lookup_index"])
def test_narrower_tier_rebuilds_a_reused_egraph(reuse):
    with stx.use_backend("numpy"):
        a = stx.dense(np.array([[2.0]]))
        root = Product((BlockDiagonal((a,)),))
        rules = stx.rules.Rules((marked_unwrap, single_factor, single_block, scalar_blocks))
        unsquared = stx.Limits(stability="unsquared")
        permissive = saturate_operators(root, rules, stx.Limits())
        # Allowed: the default tier proves the block through the marked rewrite.
        assert _proof_to_block(permissive, root) == {("marked_unwrap",)}
        fresh = _proof_to_block(saturate_operators(root, rules, unsquared), root)
        assert fresh == {("single_factor", "single_block")}
        graph = {
            "saturate": lambda: permissive,
            "fork": permissive.fork,
            "lookup_index": permissive.lookup_index,
        }[reuse]()
        # Control: narrowing the tier forgets the union, as a fresh graph does.
        graph.saturate(rules, unsquared)
        assert _proof_to_block(graph, root) == fresh
        if reuse != "saturate":
            assert _proof_to_block(permissive, root) == {("marked_unwrap",)}


@pytest.mark.parametrize("reuse", ["saturate", "fork", "lookup_index"])
def test_narrower_tier_rechecks_premises_of_rebuilt_equalities(reuse):
    def proofs(graph, root):
        return {tuple(step.rule.name for step in path) for _, path in graph.equivalents(root)}

    with stx.use_backend("numpy"):
        a = stx.dense(np.array([[2.0]]), stx.positive_definite)
        root = Product((BlockDiagonal((a,)),))
        conditional = replace(single_factor, when=stx.positive_definite)
        rules = stx.rules.Rules((marked_unwrap, conditional))
        unsquared = stx.Limits(stability="unsquared")
        permissive = saturate_operators(root, rules, stx.Limits())
        # Allowed: the marked union proves the premise of the conditional rewrite.
        assert any("single_factor" in path for path in proofs(permissive, root))
        fresh = proofs(saturate_operators(root, rules, unsquared), root)
        assert fresh == {()}
        graph = {
            "saturate": lambda: permissive,
            "fork": permissive.fork,
            "lookup_index": permissive.lookup_index,
        }[reuse]()
        # Control: the premise is rechecked, so neither equality survives narrowing.
        graph.saturate(rules, unsquared)
        assert proofs(graph, root) == fresh


def test_batched_queries_keep_the_planned_batched_target():
    _jax()
    import jax.numpy as jnp

    def scale(d, x):
        return stx.diag(d) @ x

    with stx.use_backend("jax"):
        query = _diagonal_query(jnp)
        d = jnp.asarray([[2.0, 4.0], [1.0, 3.0]])
        x = jnp.asarray([[1.0, 2.0], [3.0, 4.0]])
        batch = stx.batch(scale, d, x, ndims=(1, 1))
        expected = np.asarray(d * x)
        # Allowed: a plan searched for the combination maps its certified choices.
        combined = stx.plan(query, rules=ROUTES.with_kernels(LIBRARY, mode=COMBINED))
        assert dear_certified in combined.rules_used
        np.testing.assert_array_equal(combined.results(batch).unwrap(), expected)
        np.testing.assert_array_equal(combined.compile().results(batch).unwrap(), expected)
        # An eager plan maps through the backend, as before.
        eager = stx.plan(query, rules=ROUTES.with_kernels(LIBRARY))
        np.testing.assert_array_equal(eager.results(batch).unwrap(), expected)
        # Control: the same frozen choices under the combined target are refused.
        frozen = replace(eager, rules=ROUTES.with_kernels(LIBRARY, mode=COMBINED))
        with pytest.raises(Unsupported, match=r"nested_outer is unverified.*ordered combination"):
            frozen.results(batch)


def test_batched_target_rechecks_precision_on_every_call():
    jax = _jax()
    import jax.numpy as jnp

    def scale(d, x):
        return stx.diag(d) @ x

    enabled = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", True)
        with stx.use_backend("jax"):
            fine = 1 + 2.0**-40
            d = jnp.asarray([[fine, 1.0], [1.0, fine]], dtype=jnp.float64)
            x = jnp.ones((2, 2), dtype=jnp.float64)
            batch = stx.batch(scale, d, x, ndims=(1, 1))
            query = stx.diag(d[0]) @ x[0]
            plan = stx.plan(query, rules=ROUTES.with_kernels(LIBRARY, mode=COMBINED))
            # Allowed: the warm call keeps float64.
            np.testing.assert_array_equal(plan.results(batch).unwrap(), [[fine, 1], [1, fine]])
            jax.config.update("jax_enable_x64", False)
            # Control: the repeated call cannot reuse the earlier check.
            with pytest.raises(Unsupported, match=r"float64.*jax_enable_x64"):
                plan.results(batch)
    finally:
        jax.config.update("jax_enable_x64", enabled)


def test_rejected_union_is_not_replayed_by_a_rebuild():
    with stx.use_backend("numpy"):
        a = stx.dense(np.array([[2.0]]))
        root = Product((BlockDiagonal((a,)),))
        rules = stx.rules.Rules((marked_unwrap, single_factor, single_block, scalar_blocks))
        graph = saturate_operators(root, rules, stx.Limits())
        wide = graph.add(stx.dense(np.ones((1, 2))))
        with pytest.raises(ValueError, match="different matrix shapes"):
            graph.union(graph.add(root), wide)
        # Control: narrowing rebuilds from the accepted state only.
        graph.saturate(rules, stx.Limits(stability="unsquared"))
        assert _proof_to_block(graph, root) == {("single_factor", "single_block")}


@pytest.mark.parametrize("objective", ["forward", "empty", "rhs"])
def test_combination_refusal_is_independent_of_pricing(objective):
    _jax()
    import jax.numpy as jnp

    with stx.use_backend("jax"):
        query = _diagonal_query(jnp)
        rules = ROUTES.without("dear_certified").with_kernels(LIBRARY, mode=COMBINED)
        options = {}
        if objective != "forward":
            options = dict(optimize="joint", wrt=() if objective == "empty" else (query.vector,))
        with pytest.raises(stx.PlanningError, match="separate_inner.*ordered combination"):
            stx.plan(query, rules=rules, **options)
