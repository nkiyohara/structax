"""Tests and failing controls for domain-carrying Law citations."""

import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.api import default_rules
from structax.backends import use_backend
from structax.egraph.operator_egraph import OperatorEGraph
from structax.errors import Declined, PlanningError, RuleDefinitionError
from structax.families.toeplitz import bccb, block_circulant, block_toeplitz
from structax.families.toeplitz.rules import (
    add_bccb,
    block_circulant_root,
    diagonal_inverse_bccb,
    eigvals_bccb,
    logdet_bccb,
    multiply_bccb,
    sample_bccb,
    slogdet_bccb,
    solve_bccb,
    solve_block_circulant_root,
    square_blocks,
    svdvals_bccb,
)
from structax.ir import Builder, Value
from structax.operators import Dense, Diagonal, Inverse, Operator, Product, same
from structax.queries import Apply, Trace
from structax.rules import Rules, fact, reduction, rewrite
from structax.rules.core import Law, Rule

FOURIER_RULES = (
    solve_bccb,
    slogdet_bccb,
    logdet_bccb,
    diagonal_inverse_bccb,
    sample_bccb,
    block_circulant_root,
    solve_block_circulant_root,
    eigvals_bccb,
    svdvals_bccb,
    add_bccb,
    multiply_bccb,
)

SQUARE_FOURIER_RULES = (
    solve_bccb,
    slogdet_bccb,
    logdet_bccb,
    diagonal_inverse_bccb,
    sample_bccb,
    block_circulant_root,
    solve_block_circulant_root,
    eigvals_bccb,
    multiply_bccb,
)


def test_law_validation_and_rule_normalization():
    with pytest.raises(RuleDefinitionError):
        Law("")
    with pytest.raises(RuleDefinitionError):
        Law("Structax.BlockToeplitz.fourier_solve", domain="not-callable")  # type: ignore[arg-type]

    law = Law("Structax.BlockToeplitz.fourier_solve", domain=square_blocks)
    rule = Rule(
        kind="reduction",
        name="direct",
        statement="direct",
        body=lambda a, vector: vector,
        query=Apply,
        proof=law,  # type: ignore[arg-type]
    )
    assert rule.proof == "Structax.BlockToeplitz.fourier_solve"
    assert rule.law == law

    with pytest.raises(RuleDefinitionError):
        Rule(
            kind="reduction",
            name="mismatch",
            statement="mismatch",
            body=lambda a, vector: vector,
            query=Apply,
            proof="Structax.BlockToeplitz.fourier_det",
            law=law,
        )


def test_fourier_cluster_uses_laws_and_exposes_lean_citations():
    from structax.interop import lean

    declared = lean.theorems()
    assert len(FOURIER_RULES) == 11
    theorems = {rule.proof for rule in FOURIER_RULES}
    assert len(theorems) == 8
    for rule in FOURIER_RULES:
        assert rule.law is not None
        assert rule.proof == rule.law.theorem
        assert rule.proof in declared
        obligation = lean.Obligation(rule, rule.proof)
        assert obligation.theorem == rule.proof
        assert obligation.role == "identity"

    for rule in SQUARE_FOURIER_RULES:
        assert rule.law is not None
        assert rule.law.domain is square_blocks

    # Verify offline Lean audit sees migrated Law theorems identically to plain string proofs.
    with use_backend("numpy"):
        h = np.zeros((3, 2, 2))
        h[0] = [[5.0, 0.3], [0.3, 4.0]]
        h[1] = [[0.2, 0.1], [-0.1, 0.15]]
        h[2] = h[1].T
        a = block_circulant(h)
        plan = stx.plan(
            (stx.solve(a, np.ones(6)), stx.slogdet(a), stx.diagonal(stx.inv(a)), stx.eigvals(a)),
            limits=stx.Limits(max_dense_entries=0),
        )
        proof = lean.prove(plan)
        assert not proof.missing
        assert {
            "Structax.BlockToeplitz.fourier_solve",
            "Structax.BlockToeplitz.fourier_det",
            "Structax.BlockToeplitz.fourier_inverse_diagonal",
            "Structax.BlockToeplitz.fourier_eigenvalues",
        } <= set(proof.theorems)


def test_rectangular_block_circulant_and_toeplitz_refused_by_law_domain():
    """Failing controls: rectangular blocks are cleanly refused by Law.domain across all
    square-block Fourier rules, including inverse_diagonal which previously omitted the check."""
    with use_backend("numpy"):
        h_rect = np.arange(12.0).reshape(2, 2, 3) + 1.0
        rect = block_circulant(h_rect)
        rect_inv = Inverse(rect)
        rect_prod = rect @ rect.H  # Overall shape is (4, 4) square, but factors have (2, 3) blocks!

        col = np.arange(18.0).reshape(3, 2, 3) + 1.0
        row = np.arange(18.0).reshape(3, 2, 3) + 2.0
        bt_rect = block_toeplitz(col, row=row)

        assert not square_blocks(rect)
        assert not square_blocks(rect.T)
        assert not square_blocks(rect_inv)
        assert not square_blocks(rect_prod)
        assert not square_blocks(bt_rect)
        assert not square_blocks(Inverse(bt_rect))

        x = Value((rect.shape[1],), np.dtype(float))
        key = Value((), "key")
        with Builder((x, key)):
            # solve (including out-of-order keyword arguments)
            assert not solve_bccb.matches(rect_inv)
            with pytest.raises(Declined, match="fourier_solve"):
                solve_bccb.invoke(rect_inv, x)
            with pytest.raises(Declined, match="fourier_solve"):
                solve_bccb.invoke(vector=x, a=rect_inv)

            # product (square overall product of rectangular block-circulant factors)
            assert rect_prod.shape == (4, 4)
            assert not multiply_bccb.matches(rect_prod)
            assert not multiply_bccb.allows_equivalence(rect_prod)
            with pytest.raises(Declined, match="fourier_product"):
                list(multiply_bccb.invoke(rect_prod))

            # slogdet
            assert not slogdet_bccb.matches(rect)
            with pytest.raises(Declined, match="fourier_det"):
                slogdet_bccb.invoke(rect)

            # logdet
            assert not logdet_bccb.matches(rect)
            with pytest.raises(Declined, match="fourier_det"):
                logdet_bccb.invoke(rect)

            # eigvals (including out-of-order keyword arguments)
            assert not eigvals_bccb.matches(rect)
            with pytest.raises(Declined, match="fourier_eigenvalues"):
                eigvals_bccb.invoke(rect, None, "largest")
            with pytest.raises(Declined, match="fourier_eigenvalues"):
                eigvals_bccb.invoke(which="largest", k=None, a=rect)

            # inverse_diagonal (previously omitted the square-block guard!)
            assert not diagonal_inverse_bccb.matches(rect_inv)
            with pytest.raises(Declined, match="fourier_inverse_diagonal"):
                diagonal_inverse_bccb.invoke(rect_inv, 0)
            with pytest.raises(Declined, match="fourier_inverse_diagonal"):
                diagonal_inverse_bccb.invoke(offset=0, a=rect_inv)

            # sample and block_circulant_root
            assert not sample_bccb.matches(rect)
            with pytest.raises(Declined, match="fourier_covariance"):
                sample_bccb.invoke(rect, key, None)
            assert not block_circulant_root.matches(rect)
            with pytest.raises(Declined, match="fourier_covariance"):
                block_circulant_root.invoke(rect)

            # add_bccb with mismatched grids is also cleanly declined by its Law domain
            other = bccb(np.ones((4,)))
            other_grid = block_circulant(np.ones((1, 4, 6)))
            mismatched = rect + other_grid
            assert not add_bccb.matches(mismatched)
            with pytest.raises(Declined, match="fourier_add"):
                list(add_bccb.invoke(mismatched))
            assert square_blocks(other)

        # End-to-end planning on square overall product of rectangular factors still works
        # without touching multiply_bccb.
        plan = stx.plan(
            stx.apply(rect_prod, np.ones(4)),
            limits=stx.Limits(max_dense_entries=0),
        )
        assert all(step.rule is not multiply_bccb for step in plan.rewrite_steps)


def test_synthetic_law_unmet_domain_declines_cleanly():
    """Failing control: a synthetic rule citing Law(..., domain=...) with an unmet domain
    declines cleanly without entering its body or leaking AssertionError / raw crashes."""
    even_only = Law(
        "Structax.BlockToeplitz.fourier_solve",
        domain=lambda a: int(a.shape[0]) % 2 == 0,
    )

    @reduction(Apply, proof=even_only)
    def even_diag_apply(a: Diagonal, vector):
        """Apply only on even-order diagonals."""
        assert int(a.shape[0]) % 2 == 0, "body must never execute outside Law.domain"
        return a.values * vector

    @rewrite(proof=even_only, equivalent_when=lambda a: True)
    def even_diag_rewrite(a: Diagonal):
        """Rewrite only on even-order diagonals."""
        assert int(a.shape[0]) % 2 == 0, "rewrite body must never execute outside Law.domain"
        yield a

    @fact(stx.properties.symmetric, proof=even_only)
    def even_diag_fact(a: Operator):
        """Fact guarded by Law.domain."""
        return ()

    with use_backend("numpy"):
        odd_op = stx.diag(np.array([1.0, 2.0, 3.0]))
        even_op = stx.diag(np.array([1.0, 2.0, 3.0, 4.0]))
        v_odd = Value((3,), np.dtype(float))

        assert even_diag_apply.proof == "Structax.BlockToeplitz.fourier_solve"
        assert even_diag_apply.law == even_only
        assert not even_diag_apply.matches(odd_op)
        assert even_diag_apply.matches(even_op)
        assert not even_diag_rewrite.allows_equivalence(odd_op)
        assert even_diag_rewrite.allows_equivalence(even_op)

        # Direct invoke on unmet domain raises Declined, never AssertionError,
        # including when keyword arguments are passed out of positional order.
        v_even = Value((4,), np.dtype(float))
        with Builder((v_odd, v_even)):
            with pytest.raises(Declined, match="fourier_solve"):
                even_diag_apply.invoke(odd_op, v_odd)
            with pytest.raises(Declined, match="fourier_solve"):
                even_diag_apply.invoke(vector=v_odd, a=odd_op)
            with pytest.raises(Declined, match="fourier_solve"):
                list(even_diag_rewrite.invoke(odd_op))
            assert even_diag_apply.invoke(vector=v_even, a=even_op).shape == (4,)

        # Fact with Law.domain only fires in-domain.
        fact_rules = Rules((even_diag_fact,)).finalize()
        assert stx.properties.symmetric not in stx.rules.infer(odd_op, fact_rules)
        assert stx.properties.symmetric in stx.rules.infer(even_op, fact_rules)

        # Planner declines cleanly with PlanningError when no other rule matches,
        # and succeeds on even order or when default_rules provides a fallback.
        only_even = Rules((even_diag_apply,)).finalize()
        with pytest.raises(PlanningError):
            stx.plan(stx.apply(odd_op, np.ones(3)), rules=only_even)
        np.testing.assert_allclose(
            stx.compute(stx.apply(even_op, np.ones(4)), rules=only_even),
            np.array([1.0, 2.0, 3.0, 4.0]),
        )
        np.testing.assert_allclose(
            stx.compute(stx.apply(odd_op, np.ones(3)), rules=default_rules.extend(even_diag_apply)),
            np.array([1.0, 2.0, 3.0]),
        )


def test_composite_fact_enforces_law_domain_in_egraph():
    """Regression control: composite facts in operator_egraph must honor Law.domain
    so a same-factor-only fact cannot mark (2I)(3I) and let a reduction return 4 instead of 6."""
    same_factors = Law(
        "Structax.Algebra.mul_conjTranspose_posSemidef",
        domain=lambda p: len(p.factors) == 2 and same(p.factors[0], p.factors[1]),
    )

    @fact(stx.properties.positive_definite, proof=same_factors)
    def same_factor_square_pd(a: Product):
        """A product of an operator with itself is positive definite in this test library."""
        return ()

    # Deliberately relies ONLY on the property established by the composite fact
    # (no extra `where` or `Law.domain` on this reduction), isolating e-graph fact gating.
    @reduction(Trace, when=stx.properties.positive_definite, proof="Structax.Closure.trace_mul")
    def trace_same_factor_square(a: Product):
        """Compute tr(A^2) from the first factor alone; wrong (4 vs 6) if factors differ."""
        first = a.factors[0]
        assert isinstance(first, Dense)
        d = k.diagonal(first.matrix)
        return k.sum(d * d)

    rules = default_rules.extend(same_factor_square_pd, trace_same_factor_square)
    with use_backend("numpy"):
        # 2x2 dense matrices: trace_same_factor_square (O(n)) strictly beats
        # trace_of_stored_product (O(n^2)), so a leaked composite fact would return 4 instead of 6.
        two = stx.dense(np.diag([2.0, 0.0]))
        three = stx.dense(np.diag([3.0, 0.0]))
        distinct = two @ three
        repeated = two @ two

        # Verify directly through OperatorEGraph (composite fact path at operator_egraph.py:593).
        graph = OperatorEGraph(rules, backend="numpy")
        assert stx.properties.positive_definite not in graph.properties(distinct)
        assert stx.properties.positive_definite in graph.properties(repeated)

        # End-to-end planning: distinct (2I)(3I) must return 6, never 4.
        distinct_plan = stx.plan(stx.trace(distinct), rules=rules)
        assert trace_same_factor_square not in distinct_plan.rules_used
        assert float(distinct_plan(stx.trace(distinct))) == pytest.approx(6.0)

        # Matching factors (2I)(2I): composite fact fires and reduction returns 4.
        same_plan = stx.plan(stx.trace(repeated), rules=rules)
        assert trace_same_factor_square in same_plan.rules_used
        assert float(same_plan(stx.trace(repeated))) == pytest.approx(4.0)


def test_law_invoke_enforces_default_subject_and_unhashable_callable_body():
    """Regression controls: omitted default subject still enforces Law.domain, and
    unhashable callable rule bodies work on positional and keyword invoke()."""
    even_only = Law(
        "Structax.BlockToeplitz.fourier_solve",
        domain=lambda a: int(a.shape[0]) % 2 == 0,
    )
    with use_backend("numpy"):
        odd_op = stx.diag(np.array([1.0, 2.0, 3.0]))
        even_op = stx.diag(np.array([1.0, 2.0, 3.0, 4.0]))
        v_odd = Value((3,), np.dtype(float))
        v_even = Value((4,), np.dtype(float))

        @reduction(Apply, proof=even_only)
        def default_odd_apply(a: Diagonal = odd_op, vector=None):
            """Default subject fails domain; body must never run when omitted."""
            assert int(a.shape[0]) % 2 == 0, "default subject bypassed Law.domain"
            return a.values * vector

        @reduction(Apply, proof=even_only)
        def default_even_apply(a: Diagonal = even_op, vector=v_even):
            """Default subject satisfies domain."""
            return a.values * vector

        class UnhashableBody:
            __hash__ = None  # type: ignore[assignment]

            def __call__(self, a: Diagonal, vector):
                assert int(a.shape[0]) % 2 == 0, "unhashable body bypassed Law.domain"
                return a.values * vector

        body = UnhashableBody()
        with pytest.raises(TypeError):
            hash(body)
        unhashable_rule = Rule(
            kind="reduction",
            name="unhashable_apply",
            statement="Apply on even diagonal with unhashable callable body.",
            body=body,
            query=Apply,
            proof=even_only,  # type: ignore[arg-type]
        )

        with Builder((v_odd, v_even)):
            # Omitted default subject that violates domain must decline, never run body.
            with pytest.raises(Declined, match="fourier_solve"):
                default_odd_apply.invoke()
            with pytest.raises(Declined, match="fourier_solve"):
                default_odd_apply.invoke(vector=v_odd)
            # In-domain default subject succeeds when omitted.
            assert default_even_apply.invoke().shape == (4,)

            # Unhashable callable body works on positional and out-of-order keyword invoke().
            with pytest.raises(Declined, match="fourier_solve"):
                unhashable_rule.invoke(odd_op, v_odd)
            with pytest.raises(Declined, match="fourier_solve"):
                unhashable_rule.invoke(vector=v_odd, a=odd_op)
            assert unhashable_rule.invoke(even_op, v_even).shape == (4,)
            assert unhashable_rule.invoke(vector=v_even, a=even_op).shape == (4,)
