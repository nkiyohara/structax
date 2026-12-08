"""The public interface is importable, complete and described."""

import inspect
from collections import Counter

import numpy as np
import pytest

import structax as sx
from structax.interop import lean


def test_every_public_name_exists():
    assert [name for name in sx.__all__ if not hasattr(sx, name)] == []


def test_concrete_operators_and_queries_live_in_their_own_modules():
    bases = {sx.Operator, sx.Factored, sx.Query}
    for name in sx.__all__:
        value = getattr(sx, name)
        if inspect.isclass(value) and issubclass(value, (sx.Operator, sx.Query)):
            assert value in bases, name


def test_public_methods_describe_their_exported_constructors():
    required = {
        "Nystrom": (2,),
        "PivotedCholesky": (2,),
        "Hutchinson": (6,),
        "HutchPP": (6,),
        "XTrace": (6,),
        "XDiag": (6,),
        "SLQ": (6,),
        "GraphProbing": ((0, 1), (0, 1)),
    }
    for name in sx.__all__:
        kind = getattr(sx, name)
        if inspect.isclass(kind) and issubclass(kind, sx.Method):
            method = kind(*required.get(name, ()))
            description = method.describe()
            assert description.startswith(f"sx.{name}("), description
            assert eval(description, {"sx": sx}) == method

    class Custom(sx.Method):
        pass

    assert Custom().describe() == "Custom()"


def test_spectral_queries_share_the_same_default_end():
    for query in (sx.eigvals, sx.eigenpairs):
        assert inspect.signature(query).parameters["which"].default == "largest"
    assert set(inspect.signature(sx.Arnoldi).parameters) == {"subspace", "restarts", "rtol"}


def test_every_rule_states_its_mathematics():
    for rule in sx.rules.default_rules:
        assert rule.statement, rule.name


def test_rule_names_are_unique():
    names = Counter(rule.name for rule in sx.rules.default_rules)
    assert [name for name, count in names.items() if count > 1] == []


def test_exact_rules_name_a_proof():
    """Rewrites, factorizations and reductions that pass a method on name their exact
    identity: a plan's correctness rests on them."""
    unproved = [
        rule.name
        for rule in sx.rules.default_rules
        if (rule.kind in ("rewrite", "factorization") or rule.method is sx.Method)
        and rule.proof is None
    ]
    assert unproved == []


def test_published_methods_are_credited():
    for rule in sx.rules.default_rules:
        if rule.method not in (None, sx.Method):
            assert rule.reference, rule.name


def test_rules_and_signatures_have_readable_repr():
    rule = next(iter(sx.rules.default_rules))
    assert repr(rule) == f"Rule({rule.kind!r}, {rule.name!r})"
    assert repr(sx.rules.Rules((rule,))) == "Rules(1 rule)"
    expected = f"Rules({len(sx.rules.default_rules.rules)} rules)"
    assert repr(sx.rules.default_rules) == expected
    assert str(inspect.signature(sx.compute).parameters["rules"]).endswith(f"= {expected}")


def test_lean_interop_declares_all():
    assert set(lean.__all__) == {
        "Composition",
        "Premise",
        "Proof",
        "Unvalidated",
        "Validation",
        "proof",
        "theorems",
    }
    assert all(hasattr(lean, name) for name in lean.__all__)


@pytest.mark.parametrize("query_fn", [sx.apply, sx.solve, sx.quad, sx.lstsq])
def test_vector_queries_reject_non_arrays_cleanly(query_fn):
    a = sx.diag(np.array([1.0, 2.0]))
    with pytest.raises(TypeError, match="expected an array vector or matrix, got list"):
        query_fn(a, [1.0, 2.0])


def test_top_level_wave2_batch_a_exports():
    for name in (
        "positive",
        "PositiveScalar",
        "cond",
        "rcond",
        "status",
        "ok",
        "save_plan",
        "load_plan",
        "BiCGSTAB",
        "Chebyshev",
        "FlexibleCG",
        "FlexibleGMRES",
        "BlockCG",
        "BlockGMRES",
        "block_jacobi_preconditioner",
        "kronecker_nearest_preconditioner",
        "ic0_preconditioner",
        "randomized_svd_operator",
        "nystrom_operator",
        "interpolative_decomposition",
        "cur_decomposition",
    ):
        assert hasattr(sx, name), name
        assert name in sx.__all__, name
