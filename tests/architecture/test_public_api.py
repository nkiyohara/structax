"""The public interface is importable, complete and described."""

import ast
import builtins
import importlib
import inspect
import keyword
import pkgutil
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import structax as stx
from structax.interop import lean


def _constructor(name):
    for module in (stx, stx.linalg, stx.structures):
        if name in module.__all__:
            return getattr(module, name)
    raise AttributeError(name)


def test_every_public_name_exists():
    assert [name for name in stx.__all__ if not hasattr(stx, name)] == []


def test_concrete_operators_and_queries_live_in_their_own_modules():
    bases = {stx.Operator, stx.operators.Factored, stx.tensor_ops.TensorNetwork, stx.api.Query}
    for name in stx.__all__:
        value = getattr(stx, name)
        if inspect.isclass(value) and issubclass(value, (stx.Operator, stx.api.Query)):
            assert value in bases, name


def test_public_methods_describe_their_exported_constructors():
    required = {
        "Hutchinson": (6,),
        "HutchPP": (6,),
        "XTrace": (6,),
        "XDiag": (6,),
        "SLQ": (6,),
        "GraphProbing": ((0,), (0,)),
        "Nystrom": (1,),
        "PivotedCholesky": (1,),
    }
    for name in stx.methods.__all__:
        kind = getattr(stx.methods, name)
        if inspect.isclass(kind) and issubclass(kind, stx.methods.Method):
            method = kind(*required.get(name, ()))
            description = method.describe()
            assert description.startswith(f"stx.methods.{name}("), description
            assert eval(description, {"stx": stx}) == method

    class Custom(stx.methods.Method):
        pass

    assert Custom().describe() == "Custom()"


def test_spectral_queries_share_the_same_default_end():
    for query in (stx.eigvals, stx.eigenpairs):
        assert inspect.signature(query).parameters["which"].default == "largest"
    assert set(inspect.signature(stx.methods.Arnoldi).parameters) == {
        "num_steps",
        "num_cycles",
        "rtol",
    }


@pytest.mark.parametrize("name", ["fusion", "pullback", "tangent", "variation"])
def test_rule_authors_can_declare_a_local_guarantee(name):
    parameter = inspect.signature(getattr(stx.rules, name)).parameters["guarantee"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None


@pytest.mark.parametrize(
    "name, flag",
    [
        ("reduction", "columnwise_diagonal"),
        ("reduction", "spectral_inertia"),
        ("factorization", "spectral_inertia"),
    ],
)
def test_rule_capabilities_are_opt_in(name, flag):
    parameter = inspect.signature(getattr(stx.rules, name)).parameters[flag]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is False


def test_rule_author_names_and_tensor_query_signature():
    forms = stx.rules.forms
    assert isinstance(forms.sqrt_factor, forms.FactoredForm)
    assert (
        forms.sqrt_factor.part_names == forms.qr_sqrt_factor.part_names == ("square-root factor",)
    )
    assert stx.api.default_rules.equivalences == stx.api.default_rules.of_kind("equivalence")
    assert inspect.signature(stx.queries.TensorEntries).parameters["operator"].kind is (
        inspect.Parameter.KEYWORD_ONLY
    )
    assert not hasattr(stx.rules, "network_rewrite")
    assert not hasattr(stx.rules, "shapes")
    assert not hasattr(stx.queries, "Contract")


@pytest.mark.parametrize(
    "name, extra",
    [("expm", ()), ("sqrtm", ()), ("logm", ()), ("fractional_matrix_power", (0.3,)), ("sinm", ())],
)
def test_matrix_function_descriptors_match_builder_names(name, extra):
    op = stx.identity(3)
    expr = getattr(stx.functions, name)(op, *extra)
    assert isinstance(expr, stx.operators.AppliedFunction)
    assert expr.function.name == name
    assert repr(expr).startswith(f"{name}(Identity(")
    if extra:
        assert ", 0.3)" in repr(expr)


def test_singular_value_function_displays_the_scalar_action():
    op = stx.identity(3)
    mapped = stx.linalg.singular_value_function(op, np.sqrt)
    assert isinstance(mapped, stx.operators.SingularValueFunction)
    assert repr(mapped).startswith("singular_value_function(Identity(")
    assert ", sqrt)" in repr(mapped)
    assert repr(stx.linalg.polar(op)).startswith("polar(Identity(")


def test_every_rule_states_its_mathematics():
    for rule in stx.api.default_rules:
        assert rule.statement, rule.name


def test_rule_names_are_unique():
    names = Counter(rule.name for rule in stx.api.default_rules)
    assert [name for name, count in names.items() if count > 1] == []


def test_exact_rules_name_a_proof():
    """Rewrites, factorizations and reductions that pass a method on name their exact
    identity: a plan's correctness rests on them."""
    unproved = [
        rule.name
        for rule in stx.api.default_rules
        if (
            rule.kind in ("rewrite", "equivalence", "factorization")
            or rule.method is stx.methods.Method
        )
        and rule.proof is None
    ]
    assert unproved == []


def test_published_methods_are_credited():
    for rule in stx.api.default_rules:
        if rule.method not in (None, stx.methods.Method):
            assert rule.reference, rule.name


def test_rules_and_signatures_have_readable_repr():
    rule = next(iter(stx.api.default_rules))
    assert repr(rule) == f"Rule({rule.kind!r}, {rule.name!r})"
    assert repr(stx.rules.Rules((rule,))) == "Rules(1 rule)"
    expected = f"Rules({len(stx.api.default_rules.rules)} rules)"
    assert repr(stx.api.default_rules) == expected
    for function in (stx.compute, stx.plan, stx.results):
        params = inspect.signature(function).parameters
        assert params["rules"].default is None and "library" not in params


def test_reject_unreviewed_lean_checker(monkeypatch):
    monkeypatch.setattr(lean, "__all__", [*lean.__all__, "CheckedSchurSolve"])
    with pytest.raises(AssertionError):
        test_each_public_namespace_lists_exactly_its_curated_names("interop.lean")


def test_lean_interop_declares_all():
    assert set(lean.__all__) == {
        "BoundObligation",
        "Budget",
        "Certificate",
        "CertificateGap",
        "CertificateStep",
        "Checked",
        "ColumnBounds",
        "ProductBound",
        "ProductObligation",
        "Composition",
        "Coverage",
        "Dyadic",
        "DyadicCertificate",
        "Enclosure",
        "Guarantee",
        "KernelReplay",
        "NormBounds",
        "NumericalSpec",
        "Obligation",
        "Premise",
        "Proof",
        "SolveErrors",
        "StabilityBounds",
        "TcbTier",
        "UnvalidatedStep",
        "Validation",
        "Verdict",
        "VerificationAttempt",
        "VerificationError",
        "VerificationReport",
        "VerifiedPlan",
        "VerifiedRun",
        "check",
        "plan",
        "prove",
        "theorems",
    }
    assert all(hasattr(lean, name) for name in lean.__all__)


@pytest.mark.parametrize("query_fn", [stx.apply, stx.solve, stx.quadratic_form, stx.lstsq])
def test_vector_queries_reject_non_arrays_cleanly(query_fn):
    a = stx.diag(np.array([1.0, 2.0]))
    with pytest.raises(TypeError, match="expected an array vector or matrix, got list"):
        query_fn(a, [1.0, 2.0])


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("apply", (np.ones(2),)),
        ("solve", (np.ones(2),)),
        ("quadratic_form", (np.ones(2),)),
        ("diagonal", ()),
        ("dense_entries", ()),
        ("trace", ()),
        ("logdet", ()),
        ("logabsdet", ()),
        ("slogdet", ()),
        ("lstsq", (np.ones(2),)),
        ("svdvals", ()),
        ("eigvals", ()),
        ("eigenpairs", ()),
        ("singular_triplets", ()),
        ("sample", (0,)),
        ("norm", ()),
        ("sqrt_factor", ()),
        ("entries", ((0,), (0,))),
        ("inertia", ()),
        ("cond", ()),
        ("rcond", ()),
        ("det_polynomial", (1,)),
        ("shifted_solves", (np.ones(2), (0.0,))),
        ("identity_like", ()),
        ("inv", ()),
        ("pinv", ()),
        ("null_space", ()),
        ("orth_complement", ()),
        ("polar", ()),
        ("assume", (stx.invertible,)),
        ("sqrtm", ()),
        ("expm", ()),
        ("logm", ()),
        ("fractional_matrix_power", (0.5,)),
        ("sinm", ()),
        ("cosm", ()),
        ("sinhm", ()),
        ("coshm", ()),
        ("tanhm", ()),
        ("inv_sqrtm", ()),
        ("spectral_projector", ()),
    ],
)
@pytest.mark.parametrize("operand", [np.eye(2), [[1, 0], [0, 1]], "matrix"])
def test_operator_arguments_report_the_constructor_name(name, args, operand):
    with pytest.raises(TypeError) as exc:
        _constructor(name)(operand, *args)
    assert str(exc.value) == (
        f"{name} expects a Structax operator, got {type(operand).__name__}. "
        "Wrap arrays with stx.dense(...)."
    )


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("kron", lambda a: (a,)),
        ("kron", lambda a: (stx.identity(2), a)),
        ("kron_sum", lambda a: (stx.identity(2), a)),
        ("block", lambda a: (((stx.identity(2), a),),)),
        ("block_diag", lambda a: (a,)),
        ("block_diag", lambda a: (stx.identity(2), a)),
        ("multi_dot", lambda a: ((stx.identity(2), a),)),
        ("mapped_direct_sum", lambda a: (lambda _: a, np.ones((1, 2)))),
    ],
)
@pytest.mark.parametrize("operand", [np.eye(2), [[1, 0], [0, 1]], "matrix"])
def test_composite_operators_validate_each_operand(name, arguments, operand):
    with pytest.raises(TypeError) as exc:
        _constructor(name)(*arguments(operand))
    assert str(exc.value) == (
        f"{name} expects a Structax operator, got {type(operand).__name__}. "
        "Wrap arrays with stx.dense(...)."
    )


@pytest.mark.parametrize(
    ("query", "keyword"),
    [
        (stx.eigenpairs, "metric"),
        (stx.singular_triplets, "left_metric"),
        (stx.singular_triplets, "right_metric"),
    ],
)
def test_spectral_metrics_require_operators(query, keyword):
    with pytest.raises(TypeError, match="Wrap arrays with stx.dense"):
        query(stx.identity(2), **{keyword: np.eye(2)})


@pytest.mark.parametrize("operand", [np.eye(2), [[1, 0], [0, 1]], "matrix"])
def test_krylov_projection_validates_the_operator_before_its_shape(operand):
    with pytest.raises(TypeError, match="krylov_projection.*Wrap arrays with stx.dense"):
        stx.linalg.krylov_projection(operand, np.ones(2), method=stx.methods.Lanczos())


def test_custom_matrix_function_reports_its_name():
    function = stx.linalg.matrix_function("custom", lambda x: x)
    with pytest.raises(TypeError) as exc:
        function(np.eye(2))
    assert str(exc.value) == (
        "custom expects a Structax operator, got ndarray. Wrap arrays with stx.dense(...)."
    )


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("apply", (np.ones(2),)),
        ("solve", (np.ones(2),)),
        ("quadratic_form", (np.ones(2),)),
        ("diagonal", ()),
        ("trace", ()),
        ("logdet", ()),
        ("logabsdet", ()),
        ("slogdet", ()),
        ("lstsq", (np.ones(2),)),
        ("svdvals", ()),
        ("eigvals", ()),
        ("eigenpairs", ()),
        ("singular_triplets", ()),
        ("sample", (0,)),
        ("sqrt_factor", ()),
        ("krylov_projection", (np.ones(2),)),
        ("cond", ()),
        ("rcond", ()),
        ("shifted_solves", (np.ones(2), (0.0,))),
    ],
)
@pytest.mark.parametrize(
    ("method", "message"), [("cg", "got str"), (stx.methods.CG, r"Pass stx\.methods\.CG\(\)")]
)
def test_query_methods_need_instances(name, args, method, message):
    with pytest.raises(TypeError, match=message):
        _constructor(name)(stx.identity(2), *args, method=method)


@pytest.mark.parametrize("method", [stx.methods.CG, (None, stx.methods.CG)])
def test_shifted_solve_methods_in_sequences_need_instances(method):
    with pytest.raises(TypeError, match=r"Pass stx\.methods\.CG\(\)"):
        stx.linalg.shifted_solves(stx.identity(2), np.ones(2), (1.0, 2.0), method=method)


def test_public_builders_and_default_registry():
    assert "default_rules" in stx.api.__all__ and "rules" in stx.__all__
    assert not hasattr(stx, "Wavelet") and not hasattr(stx, "SparseSketch")
    assert (
        inspect.signature(stx.singular_triplets).parameters["k"].kind
        is inspect.Parameter.KEYWORD_ONLY
    )
    assert (
        stx.linalg.polar.__module__
        == stx.structures.symplectic_form.__module__
        == "structax.operators.builders"
    )


TOP_LEVEL = [
    "compute",
    "results",
    "values",
    "recover",
    "stop_gradient",
    "plan",
    "explain",
    "cost",
    "factor",
    "to_dense",
    "batch",
    "Limits",
    "Result",
    "Status",
    "Diagnostics",
    "certify",
    "Certification",
    "CertificationLevel",
    "use_backend",
    "StructaxError",
    "NumericalError",
    "PlanningError",
    "SearchBudgetExceeded",
    "Unsupported",
    "Operator",
    "dense",
    "diag",
    "identity",
    "triangular",
    "orthonormal",
    "permutation",
    "selection",
    "sparse",
    "low_rank",
    "positive_scalar",
    "banded",
    "toeplitz",
    "circulant",
    "kron",
    "kron_sum",
    "block",
    "block_diag",
    "linear",
    "jacobian",
    "hessian",
    "inv",
    "pinv",
    "expm",
    "einsum",
    "assume",
    "hermitian",
    "symmetric",
    "positive_definite",
    "positive_semidefinite",
    "invertible",
    "apply",
    "solve",
    "lstsq",
    "quadratic_form",
    "diagonal",
    "trace",
    "norm",
    "logdet",
    "logabsdet",
    "slogdet",
    "sample",
    "eigvals",
    "svdvals",
    "eigenpairs",
    "singular_triplets",
    "api",
    "rules",
    "structures",
    "sparsity",
    "state_space",
    "preconditioning",
    "randomized",
    "factor_updates",
    "serialization",
    "distributions",
    "riccati",
    "curvature",
    "implicit",
    "scaling",
    "interop",
    "tensor_ops",
    "linalg",
    "methods",
    "properties",
]

CURATED = {
    "api": [
        "Query",
        "record_plans",
        "suggest_structure",
        "calibrate_hardware",
        "default_rules",
        "Tuning",
        "Plan",
        "Diagram",
        "ComputeFunction",
        "DomainFunction",
        "CompiledPlan",
        "Batch",
        "clear_plan_caches",
        "QueryFactory",
        "SupportsFactorQuery",
        "QueryTree",
        "ResultTree",
        "Cost",
        "CostModel",
        "HardwareProfile",
        "PlanRecording",
        "RecordedCall",
        "DuplicateFactorization",
        "StructureSuggestion",
        "worst_status",
    ],
    "rules": [
        "Rules",
        "Provider",
        "Rule",
        "Pullback",
        "pullback",
        "recognition",
        "preconditioner",
        "Factorization",
        "FactoredForm",
        "fact",
        "factorization",
        "reduction",
        "rewrite",
        "equivalence",
        "fusion",
        "tangent",
        "variation",
        "infer",
        "properties_of",
        "ask",
        "require",
        "verify_promise",
        "guard",
        "measure",
        "norm_witness",
    ],
    "structures": [
        "identity_like",
        "reversal",
        "cyclic_shift",
        "zero_padding",
        "finite_difference",
        "prefix_sum",
        "hankel",
        "tridiagonal_toeplitz",
        "reflective_tridiagonal",
        "symplectic_form",
        "dft",
        "dct",
        "dst",
        "wavelet",
        "multi_dot",
        "mapped_direct_sum",
        "semiseparable",
        "semiseparable_triangular",
        "causal_state_space",
        "block_causal_state_space",
        "diagonal_low_rank_transitions",
        "compact_wy_transitions",
        "householder_transitions",
        "block_toeplitz",
        "block_circulant",
        "bttb",
        "bccb",
        "cauchy_like",
        "loewner",
        "toeplitz_to_cauchy_like",
        "hodlr",
        "hss",
        "block_banded",
        "block_bidiagonal",
        "block_tridiagonal",
        "bordered_block_banded",
        "periodic_block_tridiagonal",
        "inverse_blocks",
        "lti_state_space",
        "tiled_kernel",
        "convolution",
        "tensor_train",
        "tensor_train_vector",
        "tensor_train_add",
        "tensor_train_matmul",
        "tensor_train_round",
    ],
    "sparsity": [
        "static_sparse",
        "SparseOrdering",
        "analyze_sparse",
        "analyze_sparse_qr",
        "SparsePatternAssumptions",
        "SparseFactorClosure",
        "sparse_factor_closure",
        "selected_inverse_entries",
        "sparse_inverse_block",
        "update_sparse_cholesky",
        "color_graph",
        "probe_sparse",
    ],
    "state_space": [
        "LinearGaussianStateSpace",
        "OnlineFilter",
        "FilteringState",
        "SmoothingState",
        "BridgeState",
        "state_response",
        "bilinear_step",
        "zoh_step",
        "van_loan_step",
    ],
    "preconditioning": [
        "block_jacobi_preconditioner",
        "block_schur_preconditioner",
        "circulant_preconditioner",
        "kronecker_nearest_preconditioner",
        "incomplete_cholesky_preconditioner",
        "adaptive_nystrom_preconditioner",
    ],
    "randomized": [
        "randomized_svd_operator",
        "nystrom_operator",
        "interpolative_decomposition",
        "cur_decomposition",
        "hodlr_compress",
        "hss_compress",
        "sparse_sketch",
    ],
    "factor_updates": [
        "update_cholesky",
        "append_cholesky",
        "delete_cholesky",
        "update_qr",
        "update_factor",
    ],
    "serialization": [
        "Codec",
        "Codecs",
        "codec",
        "save_operator",
        "load_operator",
        "save_plan",
        "load_plan",
        "plan_summary",
        "save_plan_metadata",
    ],
    "distributions": ["Gaussian", "OnlineGaussian", "StudentT"],
    "riccati": [
        "solve_continuous_are",
        "solve_discrete_are",
        "solve_lyapunov_factor",
        "finite_horizon_lqr",
        "FiniteHorizonLQR",
    ],
    "curvature": [
        "kfac",
        "factored_kfac",
        "ekfac",
        "gauss_newton",
        "empirical_fisher",
        "softmax_jacobian",
        "layer_norm_jacobian",
        "rms_norm_jacobian",
        "dirichlet_fisher",
        "bfgs",
        "bfgs_inverse",
    ],
    "implicit": ["find_root", "minimize", "fixed_point"],
    "scaling": ["matrix_scaling", "ScalingSolution"],
    "interop": ["equinox", "flax", "jax", "lean", "lineax", "scipy", "torch"],
    "tensor_ops": [
        "Axis",
        "TensorSpace",
        "Signature",
        "TensorNetwork",
        "as_operator",
        "sum",
        "mean",
        "multiply",
        "tensordot",
        "inner",
        "outer",
        "broadcast_to",
        "concatenate",
        "stack",
        "expand_dims",
        "squeeze",
        "moveaxis",
        "swapaxes",
        "reshape",
        "repeat",
        "tile",
        "flip",
        "roll",
        "pad",
        "diff",
        "cumsum",
        "ones",
        "ones_like",
        "zeros",
        "zeros_like",
        "partial_trace",
        "axis_permutation",
        "rowwise_kron",
        "cp_unfold",
        "tucker_unfold",
    ],
    "linalg": [
        "null_space",
        "orth_complement",
        "polar",
        "logm",
        "sqrtm",
        "inv_sqrtm",
        "fractional_matrix_power",
        "sinm",
        "cosm",
        "sinhm",
        "coshm",
        "tanhm",
        "matrix_function",
        "singular_value_function",
        "spectral_projector",
        "compatible_solve",
        "constrained_solve",
        "shifted_solves",
        "dense_entries",
        "entries",
        "cond",
        "rcond",
        "log_pdet",
        "restricted_logdet",
        "det_polynomial",
        "inertia",
        "sqrt_factor",
        "generalized_schur",
        "generalized_eigenpairs",
        "generalized_eigvals",
        "principal_angles",
        "krylov_projection",
        "phi_sum",
        "phi_actions",
        "chebyshev_action",
        "chebyshev_actions",
        "rational_action",
        "rational_residuals",
        "PartialFraction",
    ],
    "methods": [
        "CyclicReduction",
        "GraphProbing",
        "Nystrom",
        "PivotedCholesky",
        "BFGS",
        "LBFGS",
        "Method",
        "Auto",
        "CG",
        "MINRES",
        "GMRES",
        "BiCGSTAB",
        "LSMR",
        "Chebyshev",
        "FlexibleCG",
        "FlexibleGMRES",
        "BlockCG",
        "BlockGMRES",
        "ADI",
        "CirculantEmbedding",
        "QRCholesky",
        "IterativeRefinement",
        "Lanczos",
        "LOBPCG",
        "Arnoldi",
        "RandomizedSVD",
        "LanczosFunction",
        "ArnoldiFunction",
        "RationalKrylov",
        "TaylorExp",
        "Hutchinson",
        "HutchPP",
        "XTrace",
        "XDiag",
        "SLQ",
        "HagerHigham",
    ],
    "properties": [
        "Property",
        "positive_diagonal",
        "diagonally_dominant",
        "full_column_rank",
        "full_row_rank",
        "unitary",
        "isometric",
        "normal",
        "skew_hermitian",
        "symplectic",
    ],
    "interop.jax": ["PyTreeCoordinates", "pytree_coordinates", "linear"],
    "interop.equinox": ["ModuleCoordinates", "module_coordinates", "linear"],
    "interop.flax": ["ModuleCoordinates", "module_coordinates", "linear"],
    "interop.torch": ["ModuleCoordinates", "module_coordinates", "linear", "from_torch_sparse"],
    "interop.lineax": ["from_lineax", "to_lineax"],
    "interop.scipy": [
        "from_scipy_sparse",
        "to_scipy_sparse",
        "from_scipy_linear_operator",
        "to_scipy_linear_operator",
    ],
    "interop.lean": [
        "BoundObligation",
        "Budget",
        "Certificate",
        "CertificateGap",
        "CertificateStep",
        "Checked",
        "ColumnBounds",
        "ProductBound",
        "ProductObligation",
        "Composition",
        "Coverage",
        "Dyadic",
        "DyadicCertificate",
        "Enclosure",
        "Guarantee",
        "KernelReplay",
        "NormBounds",
        "NumericalSpec",
        "Obligation",
        "Premise",
        "Proof",
        "SolveErrors",
        "StabilityBounds",
        "TcbTier",
        "UnvalidatedStep",
        "Validation",
        "Verdict",
        "VerificationAttempt",
        "VerificationError",
        "VerificationReport",
        "VerifiedPlan",
        "VerifiedRun",
        "check",
        "plan",
        "prove",
        "theorems",
    ],
}

RETIRED = [
    "softmax_fisher",
    "promises",
    "structural_key",
    "num_restarts",
    "derivative_rtol",
    "homogeneous",
    "Axis",
    "TensorSpace",
    "Signature",
    "TensorNetwork",
    "as_operator",
    "sum",
    "mean",
    "multiply",
    "tensordot",
    "inner",
    "outer",
    "broadcast_to",
    "concatenate",
    "stack",
    "expand_dims",
    "squeeze",
    "moveaxis",
    "swapaxes",
    "reshape",
    "repeat",
    "tile",
    "flip",
    "roll",
    "pad",
    "diff",
    "cumsum",
    "ones",
    "ones_like",
    "zeros",
    "zeros_like",
    "partial_trace",
    "axis_permutation",
    "rowwise_kron",
    "cp_unfold",
    "tucker_unfold",
    "null_space",
    "orth_complement",
    "polar",
    "logm",
    "sqrtm",
    "inv_sqrtm",
    "fractional_matrix_power",
    "sinm",
    "cosm",
    "sinhm",
    "coshm",
    "tanhm",
    "matrix_function",
    "singular_value_function",
    "spectral_projector",
    "compatible_solve",
    "constrained_solve",
    "shifted_solves",
    "dense_entries",
    "entries",
    "cond",
    "rcond",
    "log_pdet",
    "restricted_logdet",
    "det_polynomial",
    "inertia",
    "sqrt_factor",
    "generalized_schur",
    "generalized_eigenpairs",
    "principal_angles",
    "krylov_projection",
    "phi_action",
    "chebyshev_action",
    "chebyshev_actions",
    "rational_action",
    "rational_residuals",
    "PartialFraction",
    "Method",
    "Auto",
    "CG",
    "MINRES",
    "GMRES",
    "BiCGSTAB",
    "LSMR",
    "Chebyshev",
    "FlexibleCG",
    "FlexibleGMRES",
    "BlockCG",
    "BlockGMRES",
    "ADI",
    "CirculantEmbedding",
    "QRCholesky",
    "IterativeRefinement",
    "Lanczos",
    "LOBPCG",
    "Arnoldi",
    "RandomizedSVD",
    "LanczosFunction",
    "ArnoldiFunction",
    "RationalKrylov",
    "TaylorExp",
    "Hutchinson",
    "HutchPP",
    "XTrace",
    "XDiag",
    "SLQ",
    "HagerHigham",
    "Property",
    "positive_diagonal",
    "diagonally_dominant",
    "full_column_rank",
    "full_row_rank",
    "unitary",
    "isometric",
    "normal",
    "skew_hermitian",
    "symplectic",
    "identity_like",
    "reversal",
    "cyclic_shift",
    "zero_padding",
    "finite_difference",
    "prefix_sum",
    "hankel",
    "tridiagonal_toeplitz",
    "reflective_tridiagonal",
    "symplectic_form",
    "dft",
    "dct",
    "dst",
    "wavelet",
    "multi_dot",
    "mapped_direct_sum",
    "Query",
    "record_plans",
    "suggest_structure",
    "calibrate_hardware",
    "default_rules",
    "default_library",
    "default_codecs",
    "Rules",
    "Library",
    "Provider",
    "isometry",
    "direct_sum",
    "pencil_eigenpairs",
    "Approx",
    "Batch",
    "CyclicReduction",
    "Factored",
    "Gaussian",
    "GraphProbing",
    "InspectionReport",
    "Nystrom",
    "OpenHypergraph",
    "PivotedCholesky",
    "Plan",
    "PositiveScalar",
    "Space",
    "StructureReport",
    "TargetProfile",
    "adaptive_nystrom",
    "analyze_sparse",
    "analyze_sparse_qr",
    "bccb",
    "bccb_preconditioner",
    "bilinear_step",
    "block_banded",
    "block_bidiagonal",
    "block_causal_ssm",
    "block_circulant",
    "block_jacobi_preconditioner",
    "block_schur_preconditioner",
    "block_toeplitz",
    "block_tridiagonal",
    "bordered_block_banded",
    "bttb",
    "calibrate_target",
    "cauchy_like",
    "causal_ssm",
    "chan_preconditioner",
    "chebyshev_poly",
    "chebyshev_polys",
    "compact_wy_transitions",
    "convolve",
    "cos",
    "cosh",
    "cosine",
    "cur_decomposition",
    "det_poly",
    "diagnose_structure",
    "diagonal_low_rank",
    "downdate_cholesky",
    "exp",
    "fourier",
    "hadamard",
    "hodlr",
    "hodlr_compress",
    "householder_transitions",
    "hss",
    "hss_compress",
    "ic0_preconditioner",
    "inspect",
    "interpolative_decomposition",
    "inv_sqrt",
    "inverse_blocks",
    "kronecker_nearest_preconditioner",
    "load_operator",
    "load_plan",
    "loewner",
    "log",
    "lti_ssm",
    "matrix",
    "nystrom_operator",
    "ok",
    "periodic_block_tridiagonal",
    "positive",
    "power",
    "product",
    "quad",
    "randomized_svd_operator",
    "register_kinds",
    "root",
    "save_operator",
    "save_plan",
    "scalar_function",
    "select",
    "selected_inverse_entries",
    "semiseparable",
    "semiseparable_triangular",
    "sin",
    "sine",
    "sinh",
    "sparse_cholesky_update",
    "sparse_inverse_block",
    "sparse_sketch",
    "sqrt",
    "state_response",
    "static_sparse",
    "status",
    "strang_preconditioner",
    "tanh",
    "tensor_train",
    "tensor_train_add",
    "tensor_train_matmul",
    "tensor_train_round",
    "tensor_train_vector",
    "tiled_kernel",
    "toeplitz_to_cauchy_like",
    "unwrap",
    "update_cholesky",
    "update_factor",
    "update_qr",
    "van_loan_step",
    "zoh_step",
]


def test_top_level_all_is_the_curated_list():
    assert len(TOP_LEVEL) == len(set(stx.__all__)) == len(stx.__all__)
    assert stx.__all__ == TOP_LEVEL
    assert {
        (a, b)
        for a in TOP_LEVEL
        for b in TOP_LEVEL
        if a != b and a.lower() == b.lower() and a.islower()
    } == set()


def test_root_exports_match_facade_and_definitions_in_a_clean_process():
    source = f"""
from importlib import import_module
import sys
import structax as stx

assert stx.__all__ == {TOP_LEVEL!r}
assert not stx._EXPORTS.keys() & stx._NAMESPACES.keys()
assert stx._EXPORTS.keys() | stx._NAMESPACES.keys() == set(stx.__all__)
exports = {{name: getattr(stx, name) for name in stx.__all__}}
assert "structax.facade" not in sys.modules
public = stx.facade
from structax import facade
assert facade.__all__ == stx.__all__
assert facade is public is import_module("structax.facade")
for name, obj in exports.items():
    assert obj is vars(stx)[name] is getattr(facade, name), name
    if name in {tuple(name for name in CURATED if "." not in name)!r}:
        assert obj is import_module("structax." + name), name
    else:
        owner = obj.__module__
        assert obj is getattr(import_module(owner), name), (owner, name)
"""
    subprocess.run([sys.executable, "-c", source], check=True)


def namespace(name):
    if name in {f"interop.{adapter}" for adapter in stx.interop.__all__ if adapter != "lean"}:
        pytest.importorskip(name.split(".")[-1])
    return importlib.import_module(f"structax.{name}")


@pytest.mark.parametrize("name", CURATED)
def test_each_public_namespace_lists_exactly_its_curated_names(name):
    assert namespace(name).__all__ == CURATED[name]


def test_public_namespaces_do_not_share_names():
    names = set(TOP_LEVEL)
    for name in CURATED:
        if not name.startswith("interop."):
            public = namespace(name).__all__
            shared = names.intersection(public)
            assert not shared
            names.update(public)


def test_extension_modules_do_not_list_documented_names():
    from structax.families.graph import manifest

    names = set(TOP_LEVEL).union(*(v for k, v in CURATED.items() if "." not in k))
    for name in (
        "operators",
        "operators.capabilities",
        "queries",
        "backends",
        "ir",
        "kernels",
        "functions",
        "functions.spectral",
        *("families." + family for family in manifest()["families"]),
    ):
        exported = set(getattr(namespace(name), "__all__", ()))
        if name == "functions":
            public_builders = {"expm"}
            assert {n for n in exported if n in names} == public_builders
            assert all(getattr(stx.functions, n) is getattr(stx, n) for n in public_builders)
            exported -= public_builders
        if name == "ir":
            assert stx.api.Diagram is stx.ir.Diagram
            exported.discard("Diagram")
        assert names.isdisjoint(exported), name


def test_dir_lists_exactly_the_public_names():
    assert dir(stx) == sorted([*TOP_LEVEL, "__version__"])
    assert dir(stx.tensor_ops) == sorted(CURATED["tensor_ops"])
    assert dir(stx.linalg) == sorted(CURATED["linalg"])
    assert dir(stx.structures) == sorted(CURATED["structures"])
    assert dir(stx.preconditioning) == sorted(CURATED["preconditioning"])


def test_import_structax_does_not_load_lazy_namespaces():
    lazy = tuple(name for name in CURATED if "." not in name)
    assert set(lazy) == set(stx._NAMESPACES)
    source = (
        "import sys, structax\n"
        f"assert not any('structax.'+name in sys.modules for name in {lazy!r})"
    )
    subprocess.run([sys.executable, "-c", source], check=True)


@pytest.mark.parametrize("name", ["", *CURATED])
def test_every_public_name_resolves(name):
    module = namespace(name) if name else stx
    for public in module.__all__:
        if name == "interop":
            namespace("interop." + public)
        assert getattr(module, public) is not None


@pytest.mark.parametrize("name", RETIRED)
def test_retired_names_raise_attribute_error(name):
    assert not hasattr(stx, name)
    with pytest.raises(AttributeError) as exc:
        getattr(stx, name)
    assert str(exc.value) == f"module 'structax' has no attribute {name!r}"
    assert not hasattr(stx.rules, "default_rules")


def test_public_names_do_not_shadow_stdlib_or_builtins():
    reserved = sys.stdlib_module_names | set(dir(builtins)) | set(keyword.kwlist)
    assert set(TOP_LEVEL) & reserved <= {"sum", "trace"}


OPTIONAL_MODULES = {
    "structax.backends.torch_capture": "torch",
    "structax.backends.torch": "torch",
    "structax.backends.torch_banded": "torch",
    "structax.backends.torch_closures": "torch",
    "structax.backends.torch_implicit": "torch",
    "structax.backends.torch_lapack": "torch",
    "structax.backends.torch_loops": "torch",
    "structax.backends.torch_scaling": "torch",
    "structax.backends.torch_sparse": "torch",
    "structax.interop.equinox": "equinox",
    "structax.interop.flax": "flax",
    "structax.interop.lineax": "lineax",
    "structax.interop.torch": "torch",
}


@pytest.mark.parametrize("dependency", [None, *sorted(set(OPTIONAL_MODULES.values()))])
def test_no_submodule_shares_a_name_with_its_package_attribute(dependency):
    if dependency:
        pytest.importorskip(dependency)
    checked = set()
    for item in pkgutil.walk_packages(stx.__path__, "structax."):
        if OPTIONAL_MODULES.get(item.name) != dependency:
            continue
        owner, name = item.name.rsplit(".", 1)
        package = importlib.import_module(owner)
        existing = vars(package).get(name)
        assert existing is None or isinstance(existing, ModuleType), item.name
        module = importlib.import_module(item.name)
        assert getattr(package, name) is module, item.name
        checked.add(item.name)
    assert checked
    if dependency:
        assert checked == {key for key, dep in OPTIONAL_MODULES.items() if dep == dependency}


def test_query_classes_do_not_reuse_operator_class_names():
    def names(module, base):
        return {
            cls.__name__
            for cls in vars(module).values()
            if inspect.isclass(cls) and issubclass(cls, base)
        }

    assert names(stx.operators, stx.Operator).isdisjoint(names(stx.queries, stx.api.Query))


# Compare identifiers, leaving mathematical prose (such as "Hadamard product") alone.
RETIRED_IDENTIFIERS = set(
    """
    cod dom cod_ports dom_ports split_cut repartition OpenHypergraph hypergraph HypergraphNode
    Spider spider FrobeniusWire Factor Box Space relational contains_contraction AtomNode
    atom_facts FactoredNode return_result n_or_a Approx Hadamard PartialTrace TuckerCore
    ProductExpression CPUnfold RowwiseKron AxisPermutation TargetProfile calibrate_target
    inspect_plans InspectionCall InspectionReport ComputedFunction StructureReport
    ExpectedQuad QuadForm RootFactor LtiSsm LinearGaussianSSM Matrix Diag Root Quad
    FactorQueryFactory DetPoly ChebyshevPolynomial
""".split()
)


def vocabulary_violations(source, path):
    tree = ast.parse(source)
    imports = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imports[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    def qualified(node):
        if isinstance(node, ast.Name):
            return imports.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f"{qualified(node.value)}.{node.attr}"
        return ""

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if (
                    node.module == "structax"
                    and alias.name in RETIRED
                    or node.module.startswith("structax.")
                    and alias.name in RETIRED_IDENTIFIERS
                ):
                    yield node.lineno, f"{node.module}.{alias.name}"
        if isinstance(node, ast.Attribute):
            owner = qualified(node.value)
            if (
                (owner in {"stx", "structax"} and node.attr in RETIRED)
                or owner.startswith(("structax.", "stx."))
                and node.attr in RETIRED_IDENTIFIERS
            ):
                yield node.lineno, qualified(node)
        if path.startswith("src/") and isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            for prefix, name in re.findall(r"`+(stx\.)?(\w+)`+", ast.get_docstring(node) or ""):
                if name in (
                    RETIRED if prefix else {"fourier", "sine", "cosine"} | RETIRED_IDENTIFIERS
                ):
                    yield getattr(node, "lineno", 1), name

        if isinstance(node, ast.Call):
            target = qualified(node.func)
            name = target.rsplit(".", 1)[-1]
            if target in {"unwrap", "structax.result.unwrap"}:
                yield node.lineno, target
            for kw in node.keywords:
                if (
                    kw.arg == "serve"
                    or (
                        kw.arg == "check"
                        and (
                            target.startswith(("structax.", "stx."))
                            or name in {"compute", "results", "plan", "factor", "cost", "explain"}
                        )
                    )
                    or (kw.arg == "count" and name == "sample")
                    or (
                        name == "Limits"
                        and kw.arg
                        in {"form", "memory", "flops", "column_loops", "budget", "target"}
                    )
                ):
                    yield kw.lineno, f"{target}({kw.arg}=...)"
            if target == "plan.result" or target in {"stx.result", "structax.result"}:
                yield node.lineno, target


@pytest.mark.parametrize(
    "expression",
    [
        "from structax import register_kinds",
        "import structax as sx\nsx.unwrap(q)",
        "plan.result(q)",
        "stx.compute(q, check=True)",
        "stx.Limits(form=4)",
        "stx.sample(op, key, count=2)",
        "from structax.algebra import FrobeniusWire",
    ],
    ids=[
        "retired-import",
        "module-alias",
        "execution-method",
        "residuals",
        "limits",
        "sample-count",
        "network-type",
    ],
)
def test_vocabulary_guard_recognizes_retired_api_usage(expression):
    assert list(vocabulary_violations(expression, "tests/example.py"))


def test_vocabulary_guard_accepts_current_methods_and_unrelated_keywords():
    source = """
from structax.backends import register_kinds
import subprocess
register_kinds()
result.unwrap()
subprocess.run(args, check=True)
Factor = 1
future.result()
helper(count=2, form="normal")
# Hadamard is the mathematical name of an entrywise product.
"""
    assert not list(vocabulary_violations(source, "tests/example.py"))


def test_banned_vocabulary_is_absent():
    root = Path(stx.__file__).resolve().parents[2]
    violations = [
        f"{path.relative_to(root)}:{line}: {name}"
        for folder in ("src", "tests")
        for path in sorted((root / folder).rglob("*.py"))
        for line, name in vocabulary_violations(path.read_text(), path.relative_to(root).as_posix())
    ]
    assert not violations, violations


def test_operator_has_no_capability_flags():
    flags = {
        "directly_solvable",
        "supports_principal_slice",
        "has_stored_frobenius_parts",
        "slice_principal",
    }
    pending = [stx.Operator]
    while pending:
        cls = pending.pop()
        assert flags.isdisjoint(vars(cls))
        pending.extend(cls.__subclasses__())


@pytest.mark.torch
def test_backends_keep_one_pytree_layout_per_backend():
    import jax

    torch = pytest.importorskip("torch")
    from structax.backends import by_name

    by_name("torch")
    data = np.arange(3.0)
    op = stx.diag(data)
    leaves, initial_tree = jax.tree.flatten(op)
    rebuilt = initial_tree.unflatten(leaves)
    assert rebuilt.tree_layout is not None
    assert rebuilt.values is data
    leaves, spec = torch.utils._pytree.tree_flatten(rebuilt)
    assert spec == torch.utils._pytree.tree_structure(op)
    rebuilt = spec.unflatten(leaves)
    assert rebuilt.values is data
    leaves, tree = jax.tree.flatten(rebuilt)
    assert tree == initial_tree
    rebuilt = tree.unflatten(leaves)
    assert rebuilt.values is data
    assert torch.utils._pytree.tree_structure(rebuilt) == spec
    assert set(vars(rebuilt)) == set(vars(op))
    assert not hasattr(rebuilt, "_pytree_layouts")
    assert {"_jax_literals", "_jax_tree", "_torch_literals", "_torch_tree", "_sharing"}.isdisjoint(
        vars(rebuilt)
    )


@pytest.mark.parametrize(
    ("array_function", "args", "size_builder"),
    [
        ("flip", (), "reversal"),
        ("roll", (1,), "cyclic_shift"),
        ("pad", (1,), "zero_padding"),
        ("diff", (), "finite_difference"),
        ("cumsum", (), "prefix_sum"),
    ],
)
def test_array_functions_direct_integer_sizes_to_the_size_builder(
    array_function, args, size_builder
):
    with pytest.raises(TypeError, match=size_builder):
        getattr(stx.tensor_ops, array_function)(4, *args)
    assert isinstance(getattr(stx.structures, size_builder)(4, *args), stx.Operator)


def test_multiply_broadcasts_tensor_operands_like_numpy():
    left, right = np.arange(2.0).reshape(2, 1), np.arange(3.0)
    with stx.use_backend("numpy"):
        np.testing.assert_equal(stx.compute(stx.tensor_ops.multiply(left, right)), left * right)


_COLD_CALLS = {
    "api": "ns.record_plans()",
    "rules": "ns.Provider('test.cold', 1)",
    "structures": "ns.prefix_sum(2).sum(axis=0)",
    "sparsity": "ns.static_sparse(x, (0, 1), (0, 1), (2, 2))",
    "state_space": "ns.zoh_step(stx.diag(-x),x,0.1)",
    "preconditioning": "ns.circulant_preconditioner(stx.toeplitz(x))",
    "randomized": "ns.sparse_sketch((3, 4), key=1)",
    "factor_updates": "ns.update_cholesky(stx.triangular(a, lower=True), x)",
    "serialization": "ns.Codecs()",
    "distributions": "ns.Gaussian.from_covariance(stx.diag(x))",
    "riccati": "ns.solve_lyapunov_factor(stx.dense(-a), a)",
    "curvature": "ns.empirical_fisher(a)",
    "implicit": "ns.find_root(lambda y: y, x)",
    "scaling": "ns.matrix_scaling(x, x, log_kernel=np.zeros_like(a))",
    "interop": "ns.jax.pytree_coordinates(x)",
    "tensor_ops": "ns.cumsum(x)",
    "linalg": "ns.sqrtm(stx.diag(x))",
    "methods": "ns.CG().describe()",
    "properties": "ns.Property('test')",
}


@pytest.mark.parametrize("name", [n for n in CURATED if "." not in n])
def test_public_namespace_first_call(name):
    source = f"""
import sys
import numpy as np
import structax as stx

assert "structax.{name}" not in sys.modules
ns = stx.{name}
assert ns is sys.modules["structax.{name}"]
x = np.array([1., 2.])
a = np.eye(2)
with stx.use_backend("numpy" if "{name}" == "scaling" else "jax"):
    assert {_COLD_CALLS[name]} is not None
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=120)


def test_direct_tensor_ops_import_registers_prefix_sum():
    source = """
from structax.tensor_ops import cumsum, TensorNetwork
import numpy as np

vector = TensorNetwork.from_array(np.array([1., 3., 7.]))
query = cumsum(vector)
import structax as stx
np.testing.assert_allclose(stx.compute(query), [1., 4., 11.], rtol=1e-6)
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=120)


def public_signatures(module):
    """Walk the curated surface, including constructors and inherited methods."""
    for name in module.__all__:
        # Each namespace has its own parametrized case. Resolving a submodule
        # here would eagerly import optional adapters in the parent case.
        if f"{module.__name__}.{name}".removeprefix("structax.") in CURATED:
            continue
        obj = getattr(module, name)
        targets = [(name, obj)]
        if inspect.isclass(obj):
            targets.extend(
                (f"{name}.{key}", value)
                for key, value in inspect.getmembers(obj)
                if (not key.startswith("_") or key == "__call__")
                and callable(value)
                and not inspect.isclass(value)
                and any(
                    key in vars(base) and base.__module__.startswith("structax.")
                    for base in obj.__mro__
                )
            )
        for path, target in targets:
            if not callable(target):
                continue
            try:
                sig = inspect.signature(target)
            except (ValueError, TypeError):
                if inspect.isfunction(target):
                    raise
                continue
            inherited = "self" in sig.parameters and "errors" in getattr(obj, "__annotations__", {})
            yield path, sig, inherited, target


_KEYWORD_PARAMETERS = {
    "certify": {"rtol", "atol", "max_work", "mode", "require"},
    "Gaussian.from_precision": {"linear", "mean"},
    "Gaussian.from_covariance": {"mean"},
    "Gaussian.from_low_rank": {"mean"},
    "StudentT.from_scale": {"loc"},
    "StudentT.from_inverse_scale": {"loc"},
    "cp_unfold": {"row_modes"},
    "tucker_unfold": {"row_modes"},
    "phi_actions": {"order", "times"},
    "prove": {"lean_root"},
    "plan": {"lean_root"},
    "check": {"lean_root"},
    "theorems": {"lean_root"},
}


@pytest.mark.parametrize("path", _KEYWORD_PARAMETERS)
def test_signature_rejects_positional_options(path):
    for name in _KEYWORD_PARAMETERS[path]:
        param = inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        assert f"keyword only {name}" in signature_violations(inspect.Signature([param]), path=path)


def test_signature_rejects_positional_method_tuning():
    param = inspect.Parameter("rtol", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None)
    issues = signature_violations(inspect.Signature([param]), target=stx.methods.CG)
    assert "keyword only rtol" in issues


_REMOVED_PARAMETERS = {
    "generalized_schur": {"metric"},
    "OnlineGaussian.condition": {"H"},
    "OnlineGaussian.predict": {"H"},
    "block_bidiagonal": {"upper"},
    "cp_unfold": {"mode"},
    "tucker_unfold": {"mode"},
    "krylov_projection": {"steps"},
    "phi_sum": {"steps", "k", "times"},
    "phi_actions": {"steps", "k"},
    "update_cholesky": {"sign", "U"},
    "update_qr": {"U", "V"},
    "update_factor": {"factored", "update_op"},
    "Lanczos": {"max_iterations"},
    "Arnoldi": {"subspace_dim"},
    "RationalKrylov": {"steps"},
    "BFGS": {"inner_method", "scale"},
    "LBFGS": {"inner_method", "scale"},
    "finite_horizon_lqr": {"x0"},
    "fixed_point": {"damping"},
    "ekfac": {"scale"},
    "bfgs_inverse": {"scale"},
    "CirculantEmbedding": {"order"},
    "theorems": {"root"},
    "from_scipy_sparse": {"asarray"},
    "from_scipy_linear_operator": {"asarray"},
    "hodlr_compress": {"op"},
    "hss_compress": {"op"},
}
_REMOVED_MEMBERS = {
    "Operator": {"promises"},
    "TensorNetwork": {"structural_key", "adjoint"},
    "Gaussian": {"status"},
    "factor_updates": {"downdate_cholesky"},
    "curvature": {"softmax_fisher"},
    "preconditioning": {
        "strang_preconditioner",
        "chan_preconditioner",
        "bccb_preconditioner",
        "Nystrom",
        "PivotedCholesky",
    },
    "linalg": {"phi_action"},
    "implicit": {"BFGS", "LBFGS"},
    "sparsity": {"GraphProbing"},
    "structures": {"CyclicReduction"},
    "state_space": {
        "semiseparable",
        "semiseparable_triangular",
        "causal_state_space",
        "block_causal_state_space",
        "diagonal_low_rank_transitions",
        "compact_wy_transitions",
        "householder_transitions",
        "lti_state_space",
    },
}


def retired_members(owner, obj):
    return {key for key in _REMOVED_MEMBERS.get(owner, ()) if hasattr(obj, key)}


@pytest.mark.parametrize("owner", _REMOVED_MEMBERS)
def test_no_retired_members(owner):
    obj = {
        "Operator": stx.Operator,
        "TensorNetwork": stx.tensor_ops.TensorNetwork,
        "Gaussian": stx.distributions.Gaussian,
    }.get(owner)
    assert not retired_members(owner, namespace(owner) if obj is None else obj)
    control = type("Control", (), dict.fromkeys(_REMOVED_MEMBERS[owner]))
    assert retired_members(owner, control) == _REMOVED_MEMBERS[owner]


@pytest.mark.parametrize("path", _REMOVED_PARAMETERS)
def test_removed_parameters_fail(path):
    for name in _REMOVED_PARAMETERS[path]:
        param = inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY)
        assert f"retired {name}" in signature_violations(inspect.Signature([param]), path=path)


@pytest.mark.parametrize("module", ["interop.equinox", "interop.torch"])
def test_linear_requires_extra_arguments(module):
    path = f"{module}.linear"
    assert "missing *args" in signature_violations(inspect.Signature(), path=path)


def signature_violations(sig, inherited=False, target=None, path=""):
    from typing import Literal

    from structax.api.entry import _OMITTED

    options = {
        "rules": (stx.rules.Rules | None, None),
        "limits": (stx.Limits | None, None),
        "verify_residuals": (bool, True),
        "errors": (Literal["nan", "raise", "warn"], "nan"),
    }
    if inherited:
        options["errors"] = (Literal["nan", "raise", "warn"] | None, None)
    if target is stx.api.ComputeFunction.with_options:
        options = {k: (a, _OMITTED) for k, (a, _) in options.items()}
    params = list(sig.parameters.values())
    if path in {"interop.equinox.linear", "interop.torch.linear"} and not any(
        p.kind == p.VAR_POSITIONAL and p.name == "args" for p in params
    ):
        yield "missing *args"
    for i, param in enumerate(params):
        if param.kind not in (param.KEYWORD_ONLY, param.VAR_KEYWORD):
            if param.name in _KEYWORD_PARAMETERS.get(path, ()):
                yield f"keyword only {param.name}"
            if (
                inspect.isclass(target)
                and issubclass(target, stx.methods.Method)
                and param.default is not param.empty
            ):
                yield f"keyword only {param.name}"
        if param.name in _REMOVED_PARAMETERS.get(path, ()) or param.name in {
            "derivative_rtol",
            "homogeneous",
            "num_restarts",
        }:
            yield f"retired {param.name}"
        if param.name == "properties" and param.kind == param.VAR_POSITIONAL:
            if any(p.default is not p.empty for p in params[:i]):
                yield "default before *properties"
        # Record fields are data, distinct from execution options.
        if (
            inspect.isclass(target)
            and param.name in getattr(target, "__dataclass_fields__", {})
            and (
                param.kind != param.KEYWORD_ONLY
                or target is stx.Limits
                and param.name == "working_dtype"
            )
        ):
            continue
        if param.name in {"checks", "library", "codecs", "working_dtype", "theorem"}:
            yield f"retired {param.name}"
        if param.name in options and (
            param.kind == param.KEYWORD_ONLY or param.default is not param.empty
        ):
            annotation, default = options[param.name]
            if param.default is not default and not (
                isinstance(default, str) and param.default == default
            ):
                yield f"default {param.name}"
            actual = param.annotation
            if isinstance(actual, str):
                actual = inspect.get_annotations(target, eval_str=True)[param.name]
            if actual != annotation:
                yield f"annotation {param.name}"


@pytest.mark.parametrize("name", ["", *CURATED])
def test_public_signature_hygiene(name):
    module = namespace(name) if name else stx
    issues = [
        (path, issue)
        for path, sig, inherited, target in public_signatures(module)
        for issue in signature_violations(
            sig, inherited, target, f"{name}.{path}" if path == "linear" else path
        )
    ]
    assert issues == []


@pytest.mark.parametrize(
    "key",
    [
        "checks",
        "library",
        "codecs",
        "working_dtype",
        "theorem",
        "derivative_rtol",
        "homogeneous",
        "num_restarts",
    ],
)
def test_signature_rejects_removed_option(key):
    param = inspect.Parameter(key, inspect.Parameter.KEYWORD_ONLY)
    assert list(signature_violations(inspect.Signature([param]))) == [f"retired {key}"]


@pytest.mark.parametrize("key", ["rules", "limits", "verify_residuals", "errors"])
def test_signature_rejects_inconsistent_policy(key):
    param = inspect.Parameter(key, inspect.Parameter.KEYWORD_ONLY, default=1, annotation=int)
    assert list(signature_violations(inspect.Signature([param]))) == [
        f"default {key}",
        f"annotation {key}",
    ]


def test_signature_rejects_positional_default():
    sig = inspect.signature(lambda x=None, *properties: None)
    assert list(signature_violations(sig)) == ["default before *properties"]


def test_retired_extension_spellings():
    for name in ("Library", "select", "derivative"):
        assert not hasattr(stx.rules, name)
    for name in ("default_library", "default_codecs"):
        assert not hasattr(stx.api, name)
    pullbacks = stx.api.default_rules.of_kind("pullback")
    assert pullbacks
    for rule in pullbacks:
        assert rule.kind == "pullback"
        assert rule in stx.api.default_rules.of_kind(rule.kind)
        assert hasattr(rule, "proof")
        assert not hasattr(rule, "theorem")
        assert not hasattr(rule, "category")


@pytest.mark.parametrize("builder", ["block_circulant", "bccb"])
def test_kernel_data_rejects_property(builder):
    with pytest.raises(TypeError, match="Property"):
        getattr(stx.structures, builder)(stx.hermitian)
