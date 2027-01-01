"""Lean theorem references and validation of selected rewrites."""

import ast
import json
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.api import default_rules
from structax.calculus import facts as structural_facts
from structax.families.tensor_network import tensor_network_rewrites
from structax.generic.closure_apply import (
    apply_product,
    apply_product_column,
)
from structax.generic.identities import (
    eliminate_block,
    factor_out_kronecker,
    factor_out_product,
    invert_unit_block,
    multiply_kronecker,
    woodbury,
)
from structax.operators import Block, BlockDiagonal, Dense, Inverse, Kronecker, Product, Sum
from structax.queries import Apply, DiagonalEntries, Norm
from structax.rules import Rules, reduction

LEAN = Path(__file__).resolve().parents[2] / "lean"

FIRST = {
    "Structax.Algebra.posSemidef_congruence",
    "Structax.Algebra.posSemidef_weighted_sum",
    "Structax.Algebra.posDef_weighted_sum",
    "Structax.Updates.woodbury",
    "Structax.Updates.matrix_determinant_lemma",
}

TIER_ONE = {
    "Structax.Algebra.mul_add",
    "Structax.Algebra.kron_add",
    "Structax.Algebra.kron_mul_kron",
    "Structax.Algebra.unitary_of_orthonormal_square",
    "Structax.Algebra.unitary_mul",
    "Structax.Algebra.invertible_mul",
    "Structax.Algebra.mul_conjTranspose_posSemidef",
    "Structax.Updates.inv_unit_block",
    "Structax.Updates.block_ldu",
    "Structax.Closure.kron_mulVec",
    "Structax.Closure.blockDiag_mulVec",
    "Structax.Closure.det_inv",
    "Structax.Closure.det_kron",
    "Structax.Closure.det_congr",
    "Structax.Closure.det_smul",
    "Structax.Closure.det_unit_block",
    "Structax.Closure.diagonal_weighted_sum",
    "Structax.Closure.diag_kron",
    "Structax.Closure.diag_sandwich",
    "Structax.Closure.trace_add",
    "Structax.Closure.trace_kron",
    "Structax.Closure.trace_mul_add",
    "Structax.Closure.trace_mul",
    "Structax.Closure.trace_diagonal_mul",
    "Structax.Closure.trace_mul_comm",
}

TIER_ONE_SLICE_TWO = {
    "Structax.Closure.diagonal_algebra",
    "Structax.Closure.selection_entry",
    "Structax.Closure.sparse_entry",
    "Structax.Closure.eigvals_direct_sum",
    "Structax.Closure.eigvals_inverse",
    "Structax.Closure.hadamard_mulVec",
    "Structax.Closure.logabsdet_leaf",
    "Structax.Closure.logabsdet_slogdet",
    "Structax.Closure.logabsdet_unitary",
    "Structax.Closure.logdet_blockDiag",
    "Structax.Closure.logdet_inverse",
    "Structax.Closure.logdet_kron",
    "Structax.Closure.root_direct_sum",
    "Structax.Closure.root_inverse",
    "Structax.Closure.slogdet_of_posdef",
    "Structax.Diagonal.root",
    "Structax.Kron.root",
    "Structax.Spectral.diagonal_hermitian",
    "Structax.Spectral.diagonal_normal",
    "Structax.Spectral.eigen_kron",
    "Structax.Spectral.isometric_kron",
}

TIER_TWO_SLICE_ONE = {
    "Structax.Closure.selected_kron_entry",
    "Structax.Closure.selected_principal_entry",
    "Structax.Closure.selected_kron_mulVec",
    "Structax.Dense.pencil",
    "Structax.Derivatives.apply",
    "Structax.Derivatives.selected_entries",
    "Structax.Derivatives.quad",
    "Structax.Derivatives.trace_curve",
    "Structax.Spectral.eigvals_gram",
    "Structax.Spectral.pinv_kron",
    "Structax.Spectral.svals_isometric",
    "Structax.Structured.apply_selection_contraction",
    "Structax.Structured.banded_lu_det",
    "Structax.Structured.banded_lu_solve",
    "Structax.Structured.banded_triangular_det",
    "Structax.Structured.blockwise",
    "Structax.Structured.combine_terms",
    "Structax.Structured.select_contraction",
    "Structax.Structured.through_combined_leaf",
}

TIER_TWO_SLICE_TWO = {
    "Structax.Dense.eigh",
    "Structax.Dense.hadamard",
    "Structax.Derivatives.logdet",
    "Structax.Derivatives.sample",
    "Structax.Derivatives.slogdet",
    "Structax.Functions.normal",
    "Structax.Functions.of_eigen",
    "Structax.Separable.separate_axes",
    "Structax.Separable.separate_one_axis",
    "Structax.Structured.circulant",
    "Structax.Structured.circulant_family",
    "Structax.Structured.circulant_normal",
    "Structax.Structured.fourier_unitary_symmetric",
    "Structax.Structured.sine",
    "Structax.Structured.sine_family",
    "Structax.Structured.sine_unitary_symmetric",
    "Structax.Structured.stack_form",
    "Structax.Structured.toeplitz_hermitian",
    "Structax.Updates.logdet_update",
    "Structax.Updates.sample_whitened",
    "Structax.Updates.sample_whitened_inverse",
}

TIER_TWO_AND_THREE = {
    "Structax.Closure.inertia",
    "Structax.Closure.sample_congruent",
    "Structax.Closure.sample_sum",
    "Structax.Dense.cholesky",
    "Structax.Dense.lq",
    "Structax.Dense.qr",
    "Structax.Dense.svd",
    "Structax.Derivatives.eigvals",
    "Structax.Derivatives.function",
    "Structax.Derivatives.lstsq",
    "Structax.Derivatives.null_projector",
    "Structax.Derivatives.svals",
    "Structax.Spectral.isometric_direct_sum",
    "Structax.Spectral.lstsq_isometric",
    "Structax.Spectral.null_projector",
    "Structax.Spectral.pinv_direct_sum",
    "Structax.Structured.banded_cholesky",
    "Structax.Structured.gohberg_semencul",
    "Structax.Structured.levinson",
    "Structax.Structured.selected_inversion",
    "Structax.Structured.stack_property",
    "Structax.Structured.toeplitz_logdet",
}

WAVES_TWO_TO_FOUR = {
    "Structax.BlockBanded.banded_lstsq",
    "Structax.BlockBanded.banded_qr",
    "Structax.BlockBanded.bidiagonal_det",
    "Structax.BlockBanded.bidiagonal_solve",
    "Structax.BlockBanded.cholesky",
    "Structax.BlockBanded.cyclic_reduction",
    "Structax.BlockBanded.lu",
    "Structax.BlockBanded.projected_qr",
    "Structax.BlockBanded.rotation_det",
    "Structax.BlockBanded.selected_inverse",
    "Structax.Derivatives.eigenpairs",
    "Structax.Derivatives.singular_triplets",
    "Structax.Functions.frechet_block",
    "Structax.Functions.lanczos_action",
    "Structax.Functions.lanczos_hermitian_domain",
    "Structax.Functions.lanczos_nonnegative_domain",
    "Structax.Functions.lanczos_nonzero_domain",
    "Structax.Functions.lanczos_positive_domain",
    "Structax.Functions.normal_schur",
    "Structax.Functions.schur_parlett",
    "Structax.Functions.slq_trace",
    "Structax.Krylov.cgJacobi",
    "Structax.Krylov.shared_action",
    "Structax.Preconditioning.adi_step",
    "Structax.Preconditioning.probe_inverse",
    "Structax.Preconditioning.probe_inverse_pullback",
    "Structax.Preconditioning.probe_sparse",
    "Structax.Schur.hessenberg",
    "Structax.Schur.schur",
    "Structax.Schur.solve_sylvester_hessenberg_schur",
    "Structax.Schur.solve_sylvester_schur",
    "Structax.Semiseparable.add_banded",
    "Structax.Semiseparable.cholesky",
    "Structax.Semiseparable.diagonal",
    "Structax.Semiseparable.empty_eq_identity",
    "Structax.Semiseparable.hermitian_of_mirrored",
    "Structax.Semiseparable.inverse_diagonal",
    "Structax.Semiseparable.trace",
    "Structax.Semiseparable.triangular_det",
    "Structax.Semiseparable.triangular_logdet",
    "Structax.Semiseparable.triangular_solve",
    "Structax.Sparse.cholesky",
    "Structax.Sparse.cholesky_update",
    "Structax.Sparse.diagonal",
    "Structax.Sparse.ldlt",
    "Structax.Sparse.ldlt_root",
    "Structax.Sparse.selected_inverse_derivative",
    "Structax.Sparse.selected_inverse_diagonal",
    "Structax.Sparse.selected_inverse_entries",
    "Structax.Sparse.triangular_det",
    "Structax.Sparse.triangular_solve",
    "Structax.Spectral.arnoldi_eigenpairs",
    "Structax.Spectral.eigenpairs_schur",
    "Structax.Spectral.lanczos_eigenpairs",
    "Structax.Spectral.lobpcg_eigenpairs",
    "Structax.Structured.banded_lu",
    "Structax.TensorTrain.diagonal",
    "Structax.TensorTrain.trace",
    "Structax.Tiled.diagonal_fourier_sandwich",
    "Structax.Tiled.diagonal_kernel",
    "Structax.Tiled.select_kernel",
    "Structax.Tiled.sparse_hadamard_kernel",
    "Structax.Tiled.trace_kernel",
}

WAVE_FIVE = {
    "Structax.Displacement.cauchy_entry",
    "Structax.Displacement.cauchy_trace",
    "Structax.Displacement.fourier_phase",
    "Structax.Displacement.generalized_schur",
    "Structax.Displacement.gko_det",
    "Structax.Displacement.gko_lu",
    "Structax.Displacement.gko_solve",
    "Structax.Displacement.heinig",
    "Structax.Hierarchical.diagonal",
    "Structax.Hierarchical.hodlr_cholesky",
    "Structax.Hierarchical.hodlr_root_det",
    "Structax.Hierarchical.hodlr_root_solve",
    "Structax.HierarchicalSelected.hss_root",
    "Structax.HierarchicalSelected.hss_root_det",
    "Structax.HierarchicalSelected.hss_root_solve",
    "Structax.HierarchicalSelected.nested_factor",
    "Structax.Hierarchical.trace",
}


def lean():
    from structax.interop import lean

    return lean


def woodbury_plan(rules=default_rules):
    rng = np.random.default_rng(2)
    u = jnp.asarray(rng.standard_normal((6, 2)))
    K = stx.diag(jnp.arange(1.0, 7.0)) + stx.low_rank(u)
    query = stx.solve(K, jnp.ones(6)), stx.slogdet(K)
    return stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=4))


def test_the_library_declares_core_algebra_theorems():
    assert FIRST <= lean().theorems(lean_root=LEAN)


def test_the_library_declares_spectral_and_factorization_theorems():
    assert TIER_ONE | TIER_ONE_SLICE_TWO <= lean().theorems(lean_root=LEAN)


def test_the_library_declares_structured_operator_theorems():
    assert TIER_TWO_SLICE_ONE | TIER_TWO_SLICE_TWO <= lean().theorems(lean_root=LEAN)


def test_the_library_declares_structured_calculus_theorems():
    assert TIER_TWO_AND_THREE <= lean().theorems(lean_root=LEAN)


def test_the_library_declares_extended_structured_theorems():
    assert WAVES_TWO_TO_FOUR <= lean().theorems(lean_root=LEAN)


KRON_BLOCK = {
    "Structax.KronBlock.diagonal_kron_blockwise",
    "Structax.KronBlock.permute_kron_diagonal_blockwise",
    "Structax.KronBlock.split_axis_lowrank",
}

SSM_WAVE = {
    "Structax.Semiseparable.affine_scan_assoc",
    "Structax.LTI.recurrence_toeplitz",
    "Structax.LTI.diagonal_transfer_fft",
    "Structax.LTI.dplr_resolvent_woodbury",
    "Structax.LTI.diagonal_constant",
    "Structax.LTI.trace_constant",
    "Structax.LTI.triangular_det",
}

WAVE_SIX = {
    "Structax.AlgebraExtra.unitary_cancel",
    "Structax.AlgebraExtra.unitary_shift",
    "Structax.KronMulti.exponential",
    "Structax.AlgebraExtra.subsample_circulant",
    "Structax.AlgebraExtra.periodic_fourier_blocks",
    "Structax.AlgebraExtra.lowrank_inverse_complement",
    "Structax.Schur.solve_stein_schur",
    "Structax.Schur.stein_coefficient_schur",
    "Structax.Sparse.assemble_sum",
    "Structax.Sparse.assemble_product",
    "Structax.Sparse.lu",
    "Structax.Sparse.selected_inverse_lu",
    "Structax.Sparse.inverse_contraction",
    "Structax.Sparse.block_from_columns",
    "Structax.Sparse.cholesky_multiple_update",
    "Structax.Sparse.spectral_determinant",
    "Structax.Sparse.inverse_contraction_derivative",
    "Structax.Derivatives.apply_variation",
    "Structax.Derivatives.trace_from_actions",
    "Structax.Derivatives.normal_function_chain",
    "Structax.Derivatives.trace_cyclic_function_product",
    "Structax.PolarWY.polar",
    "Structax.PolarWY.trace_sqrt_gram",
    "Structax.PolarWY.sylvester",
    "Structax.PolarWY.panel_entries",
    "Structax.PolarWY.panel_cross",
    "Structax.PolarWY.wy_append",
    "Structax.SamplingLsq.perturb_and_map",
    "Structax.SamplingLsq.lstsq_stack",
    "Structax.SamplingLsq.coupled_qr",
}

SPECTRAL_EXTRA = {
    "Structax.SpectralExtra.projection",
    "Structax.SpectralExtra.pencil",
    "Structax.SpectralExtra.shifted_projection",
    "Structax.SpectralExtra.chebyshev",
    "Structax.SpectralExtra.exp_action",
    "Structax.SpectralExtra.phi_power",
    "Structax.SpectralExtra.det_poly_constant",
    "Structax.SpectralExtra.det_poly_gram",
    "Structax.SpectralExtra.det_poly_spectrum",
    "Structax.SpectralExtra.det_poly_blocks",
    "Structax.SpectralExtra.cosine_isometry",
    "Structax.SpectralExtra.reflective_diagonalization",
    "Structax.SpectralExtra.det_poly_similarity",
    "Structax.SpectralExtra.least_squares_eigenbasis",
    "Structax.SpectralExtra.shifted_variation",
}


def test_the_library_declares_krylov_and_separable_theorems():
    assert WAVE_FIVE | KRON_BLOCK | SSM_WAVE | WAVE_SIX | SPECTRAL_EXTRA <= lean().theorems(
        lean_root=LEAN
    )
    assert {
        "Structax.Krylov.minres_rotation",
        "Structax.Estimators.control_variate",
        "Structax.Separable.separate_repeated",
        "Structax.Separable.root_congruence",
    } <= lean().theorems(lean_root=LEAN)


def test_default_rule_theorem_references_resolve():
    rules = tuple(default_rules)
    assert len(rules) >= 750
    for rule in rules:
        if rule.proof is not None:
            citation = lean().Obligation(rule, rule.proof)
            assert (citation.role == "delegation") == bool(citation.upstream), rule
    assert set(tensor_network_rewrites.rules) <= set(rules)
    placeholders = {"Matrix.ext_iff", "Matrix.ext", "Eq.refl", "rfl", "True.intro"}
    assert not [(r.name, r.proof) for r in rules if r.proof in placeholders]
    declared = lean().theorems(lean_root=LEAN) | lean()._MATHLIB_THEOREMS
    assert not [
        (rule.name, rule.proof)
        for rule in rules
        if (rule.proof is not None or not lean()._numerical(rule)) and rule.proof not in declared
    ]


def _hypergraph_cancellation_plans():
    with stx.use_backend("numpy"):
        q = stx.tensor_ops.TensorNetwork.from_array(
            stx.dense(np.eye(3, 2)),
            stx.properties.isometric,
        )
        u = stx.tensor_ops.TensorNetwork.from_array(
            stx.dense(np.array([[0.0, 1.0], [-1.0, 0.0]])),
            stx.properties.unitary,
        )
        return stx.plan(q.H @ q), stx.plan(u @ u.H)


def _lean_lemma_references():
    """Read declaration locations and resolved source references from Lean's index."""
    lemmas = set()
    dependencies = {}
    build = LEAN / ".lake" / "build" / "lib" / "lean"
    for path in sorted((LEAN / "Structax").rglob("*.lean")):
        index_path = build / path.relative_to(LEAN).with_suffix(".ilean")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        lines = path.read_text(encoding="utf-8").splitlines()
        for name, (start, _, _, _, line, column, _, _) in index["decls"].items():
            prefix = "\n".join([*lines[start:line], lines[line][:column]])
            if re.search(r"\blemma\s*$", prefix):
                lemmas.add(name)
        for ref, spans in index["references"].items():
            constant = json.loads(ref).get("c")
            if constant:
                for span in spans["usages"]:
                    if len(span) == 5:
                        dependencies.setdefault(span[-1], set()).add(constant["n"])
    return lemmas, dependencies


def _add_lean_proof_dependencies(dependencies, path):
    """Include implicit references made by elaboration and tactics."""
    source = r"""import Structax
open Lean

set_option maxHeartbeats 0 in
run_cmd do
  let env ← getEnv
  for (mod, data) in env.header.moduleNames.zip env.header.moduleData do
    if (`Structax).isPrefixOf mod then
      for decl in data.constants do
        for ref in decl.getUsedConstantsAsSet do
          if let some idx := env.getModuleIdxFor? ref then
            if (`Structax).isPrefixOf env.header.moduleNames[idx]! then
              IO.println s!"{decl.name}\t{ref}"
"""
    result = check_lean(lean().Proof((), (), source), path)
    assert result.returncode == 0, result.stdout + result.stderr
    for edge in result.stdout.splitlines():
        declaration, reference = edge.split("\t")
        dependencies.setdefault(declaration, set()).add(reference)


def test_every_lean_lemma_is_referenced(lean_library, tmp_path):
    lemmas, dependencies = _lean_lemma_references()
    _add_lean_proof_dependencies(dependencies, tmp_path / "LemmaReferences.lean")
    pending = list(lean().theorems(lean_root=LEAN))
    reachable = set(pending)
    while pending:
        references = dependencies.get(pending.pop(), set()) - reachable
        reachable.update(references)
        pending.extend(references)
    assert not (dead := sorted(lemmas - reachable)), f"Unreachable Lean lemmas: {dead}"


def _source_documentation(path):
    source = path.read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source, filename=str(path))):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if docstring := ast.get_docstring(node):
                yield docstring


def _source_theorem_citations(root, declared):
    """Find Lean names in algorithm docstrings."""
    names = re.compile(
        r"(?<![\w.])(?P<qualified>(?:[A-Za-z_]\w*\.)+[A-Za-z_]\w*)"
        r"(?:`*[ \t]+and[ \t]+`*(?P<sibling>[A-Za-z_]\w*)(?!\w|\.[A-Za-z_]))?"
    )
    citations = set()
    for path in root.rglob("*.py"):
        if path.relative_to(root).parts[0] == "interop":
            continue
        for documentation in _source_documentation(path):
            for match in names.finditer(documentation):
                name = "Structax." + match["qualified"].removeprefix("Structax.")
                if name in declared:
                    citations.add(name)
                    if match["sibling"]:
                        namespace = name.rsplit(".", 1)[0]
                        sibling = f"{namespace}.{match['sibling']}"
                        if sibling in declared:
                            citations.add(sibling)
    return citations


def test_the_library_has_no_orphaned_documentation_links():
    """A discoverability check only. Source notes do not contribute to rule coverage."""
    declared = lean().theorems(lean_root=LEAN)
    assert len(declared) >= 500
    rules = {rule.proof for rule in default_rules if rule.proof}
    rules.update(
        rule.proof
        for plan in _hypergraph_cancellation_plans()
        for rule in plan.rules_used
        if rule.proof
    )
    exported = (getattr(kernels, name) for name in kernels.__all__)
    kernel_proofs = {
        name
        for kernel in exported
        if hasattr(kernel, "regions")
        for name in re.findall(r"`(Structax(?:\.\w+){2,})`", kernel.__doc__ or "")
    }
    assert kernel_proofs <= declared
    source_proofs = _source_theorem_citations(LEAN.parent / "src" / "structax", declared)
    assert not (uncited := sorted(declared - rules - kernel_proofs - source_proofs)), uncited


def test_the_library_has_no_placeholders():
    pattern = re.compile(r"\b(sorry|sorryAx|admit|axiom)\b")
    for path in [LEAN / "Structax.lean", *LEAN.joinpath("Structax").rglob("*.lean")]:
        assert not pattern.search(path.read_text(encoding="utf-8")), path


def test_a_plan_lists_each_rule_it_uses_once():
    plan = woodbury_plan()
    names = [rule.name for rule in plan.rules_used]
    assert {"woodbury", "determinant_lemma"} <= set(names)
    listed = plan.explain().split("\nRules\n", 1)[1].splitlines()
    assert names == [line.split("  ")[0] for line in listed[: len(names)]]


def test_the_proof_of_a_plan_names_its_theorems_and_what_is_missing():
    plan = woodbury_plan()
    proof = lean().prove(plan, lean_root=LEAN)
    assert "Structax.Updates.woodbury" in proof.theorems
    assert set(proof.theorems) <= lean().theorems(lean_root=LEAN)
    used = {rule.name for rule in plan.rules_used}
    proved = {rule.name for rule in plan.rules_used if rule.proof in proof.theorems}
    assert set(proof.missing) == used - proved
    assert "import Structax" in proof.source
    for name in proof.theorems:
        assert f"#check @{name}" in proof.source
    (validation,) = proof.validations
    (step,) = plan.rewrite_steps
    assert validation.step is step
    assert step.rule is woodbury
    assert step.choice == 1
    assert step.label[0] == "update"
    assert step.result.weights == (1, -1)
    assert validation.contract == "Same problem"
    assert [premise.name for premise in validation.premises] == ["hA", "hcore"]
    assert all("runtime solve" in premise.runtime_evidence for premise in validation.premises)
    assert {item.rule.name for item in proof.unvalidated} == used - {"woodbury"}
    assert any("translation" in component for component in proof.trusted)
    assert proof.compositions == ()
    assert tuple(o.rule for o in proof.obligations) == plan.rules_used
    assert proof.numerical_specs == ()


def check_lean(proof, path):
    if re.search(r"\bset_option\s+(?:linter\.|warningAsError\b)", proof.source):
        raise ValueError("Generated proofs must preserve the checker warning policy")
    path.write_text(proof.source, encoding="utf-8")
    return subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(path)],
        cwd=LEAN,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize("option", ["linter.unusedVariables", "warningAsError"])
def test_generated_proofs_cannot_mute_a_diagnostic(tmp_path, option):
    source = f"import Structax\nset_option {option} false\nexample : True := trivial\n"
    with pytest.raises(ValueError, match="warning policy"):
        check_lean(lean().Proof((), (), source), tmp_path / "Muted.lean")


@pytest.mark.slow
def test_unused_premise_is_an_error(lean_library, tmp_path):
    source = "import Structax\ntheorem weakened (extra : False) : True := trivial\n"
    result = check_lean(lean().Proof((), (), source), tmp_path / "Unused.lean")
    assert result.returncode != 0
    assert "Variable name `extra` is not explicitly referenced" in result.stdout + result.stderr


REWRITE_CASES = (
    ("ProductLeft", factor_out_product),
    ("ProductRight", factor_out_product),
    ("KronAdd", factor_out_kronecker),
    ("KronMul", multiply_kronecker),
    ("MixedKronMul", multiply_kronecker),
    ("BlockUpper", invert_unit_block),
    ("BlockLower", invert_unit_block),
)


def rewrite_plan(case, rules=default_rules):
    def matrix(rows, columns):
        return stx.dense(np.arange(rows * columns, dtype=np.float32).reshape(rows, columns))

    def apply(operator):
        return stx.apply(operator, np.ones(operator.shape[1], dtype=np.float32))

    if case == "ProductLeft":
        a, b, c = matrix(5, 2), matrix(2, 7), matrix(2, 7)
        query = apply(0.5 * (a @ b) - 2 * (a @ c))
    elif case == "ProductRight":
        a, b, c = matrix(5, 2), matrix(5, 2), matrix(2, 7)
        query = apply(0.5 * (a @ c) - 2 * (b @ c))
    elif case == "KronAdd":
        a, b, c, d = matrix(4, 4), matrix(3, 3), matrix(3, 3), matrix(2, 2)
        query = apply(0.5 * stx.kron(a, b, d) - 2 * stx.kron(a, c, d))
    elif case in ("KronMul", "MixedKronMul"):
        a = stx.kron(matrix(4, 4), matrix(3, 3), matrix(2, 2))
        b = stx.kron(matrix(4, 4), matrix(3, 3), matrix(2, 2))
        if case == "KronMul":
            query = stx.trace(a @ b)
        else:
            outer = matrix(24, 24)
            query = stx.slogdet(outer @ a @ b @ outer)
    else:
        off_diagonal = matrix(4, 3)
        if case == "BlockUpper":
            off_diagonal = 0.5 * off_diagonal + (3 - 0.25j) * matrix(4, 3)
        upper = stx.block(((stx.identity(4), off_diagonal), (None, stx.identity(3))))
        query = apply(stx.inv(upper if case == "BlockUpper" else upper.T))
    return stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=30))


@pytest.mark.parametrize(("case", "rule"), REWRITE_CASES)
def test_the_proof_records_the_selected_algebraic_rewrite(case, rule):
    plan = rewrite_plan(case)
    (step,) = plan.rewrite_steps
    generated = lean().prove(plan, lean_root=LEAN)
    (validation,) = generated.validations
    assert validation.step is step
    assert step.rule is rule
    assert rule.proof in generated.theorems
    assert validation.contract == "Same problem"
    assert validation.premises == ()
    assert all(item.step is not step for item in generated.unvalidated)
    assert {item.rule for item in generated.unvalidated} == set(plan.rules_used) - {rule}


@pytest.mark.slow
@pytest.mark.parametrize("product", ["matmul", "kronecker"])
def test_factoring_past_an_unrelated_summand(lean_library, tmp_path, product):
    def matrix(m, n):
        return stx.dense(np.arange(m * n, dtype=float).reshape(m, n))

    with stx.use_backend("numpy"):
        if product == "matmul":
            a = matrix(5, 2)
            op = a @ matrix(2, 7) + matrix(5, 7) + a @ matrix(2, 7)
            expected = factor_out_product
        else:
            a = matrix(4, 4)
            op = stx.kron(a, matrix(3, 3)) + matrix(12, 12) + stx.kron(a, matrix(3, 3))
            expected = factor_out_kronecker
        proof = lean().prove(stx.plan(stx.apply(op, np.ones(op.shape[1]))), lean_root=LEAN)
    (validation,) = proof.validations
    assert validation.step.rule is expected
    checked = check_lean(proof, tmp_path / "NonAdjacent.lean")
    assert checked.returncode == 0, checked.stdout + checked.stderr


def test_a_rewrite_with_an_unsupported_operator_stays_unvalidated():
    a = stx.structures.dst(4)
    b = stx.dense(np.ones((3, 3), dtype=np.float32))
    c = stx.dense(np.full((3, 3), 2, dtype=np.float32))
    operator = stx.kron(a, b) + stx.kron(a, c)
    plan = stx.plan(stx.apply(operator, np.ones(12, dtype=np.float32)))
    (step,) = plan.rewrite_steps
    generated = lean().prove(plan, lean_root=LEAN)
    assert step.rule is factor_out_kronecker
    assert step.rule.proof in generated.theorems
    assert generated.validations == ()
    (application,) = (item for item in generated.unvalidated if item.step is step)
    assert application.reason == "no Lean interpretation for DST"


BLOCK_CASES = (
    ("UpperLeft", "hA"),
    ("LowerRight", "hD"),
    ("UpperTriangular", "hA"),
    ("LowerTriangular", "hA"),
    ("BlockDiagonal", None),
)


def block_query(case):
    m, n = (4, 2) if case == "UpperLeft" else (2, 4)
    a = stx.dense(np.eye(m, dtype=np.float32))
    d = (
        stx.diag(np.arange(1, n + 1, dtype=np.float32))
        if case == "UpperLeft"
        else stx.dense(np.eye(n, dtype=np.float32))
    )
    b = c = None
    if case not in ("LowerTriangular", "BlockDiagonal"):
        b = stx.dense(np.arange(m * n, dtype=np.float32).reshape(m, n) / 10)
    if case not in ("UpperTriangular", "BlockDiagonal"):
        c = stx.dense(np.arange(m * n, dtype=np.float32).reshape(n, m) / 10)
    return stx.slogdet(stx.block(((a, b), (c, d))))


@pytest.mark.parametrize(("case", "pivot"), BLOCK_CASES)
def test_the_proof_records_block_elimination(case, pivot):
    plan = stx.plan(block_query(case), limits=stx.Limits(max_dense_entries=4))
    (step,) = plan.rewrite_steps
    generated = lean().prove(plan, lean_root=LEAN)
    (validation,) = generated.validations
    assert step.rule is eliminate_block
    assert validation.step is step
    assert validation.contract == "Same problem"
    assert eliminate_block.proof in generated.theorems
    if pivot is None:
        assert validation.premises == ()
    else:
        (premise,) = validation.premises
        assert premise.name == pivot
        assert premise.statement.startswith("IsUnit ")
        assert "runtime solve" in premise.runtime_evidence
    assert generated.compositions == ()


@pytest.mark.slow
@pytest.mark.parametrize(("case", "pivot"), BLOCK_CASES)
def test_lean_checks_block_elimination(case, pivot, lean_library, tmp_path):
    plan = stx.plan(block_query(case), limits=stx.Limits(max_dense_entries=4))
    generated = lean().prove(plan, lean_root=LEAN)
    (validation,) = generated.validations
    assert [p.name for p in validation.premises] == ([] if pivot is None else [pivot])
    result = check_lean(generated, tmp_path / f"{case}.lean")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_lean_checks_rectangular_woodbury_with_smaller_left_inner_dim(lean_library, tmp_path):
    rng = np.random.default_rng(17)
    u = rng.normal(size=(6, 1)) + 1j * rng.normal(size=(6, 1))
    c = rng.normal(size=(1, 2)) + 1j * rng.normal(size=(1, 2))
    v = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
    d = np.arange(2.0, 8.0) + 0.2j
    weight = 0.5 - 0.25j
    b = rng.normal(size=6) + 1j * rng.normal(size=6)
    with jax.enable_x64():
        query = stx.solve(stx.diag(d) + weight * (stx.dense(u) @ stx.dense(c) @ stx.dense(v).H), b)
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
        actual = plan.results(query)
    generated = lean().prove(plan, lean_root=LEAN)
    (validation,) = generated.validations
    assert validation.step.rule is woodbury
    result = check_lean(generated, tmp_path / "RectWoodbury.lean")
    assert result.returncode == 0, result.stdout + result.stderr
    assert actual.ok
    expected = np.linalg.solve(np.diag(d) + weight * (u @ c @ v.conj().T), b)
    np.testing.assert_allclose(actual.value, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
def test_lean_rejects_block_elimination_with_the_wrong_schur_sign(lean_library, tmp_path):
    calls = []

    def add_correction(a: Block):
        calls.append(a)
        for result in eliminate_block.body(a):
            if not isinstance(result, Product) or len(result.factors) != 3:
                continue
            left, diagonal, right = result.factors
            assert isinstance(diagonal, BlockDiagonal)
            pivot, schur = diagonal.blocks
            if isinstance(schur, Sum):
                schur = replace(schur, weights=(1, 1))
                yield replace(
                    result, factors=(left, replace(diagonal, blocks=(pivot, schur)), right)
                )

    mutated = replace(eliminate_block, body=add_correction)
    rules = default_rules.without(mutated.name).extend(mutated)
    plan = stx.plan(block_query("UpperLeft"), rules=rules, limits=stx.Limits(max_dense_entries=4))
    assert calls
    count = len(calls)
    generated = lean().prove(plan, lean_root=LEAN)
    assert len(calls) == count
    (validation,) = generated.validations
    assert validation.step.rule.proof == eliminate_block.proof
    assert validation.step.result.factors[1].blocks[1].weights == (1, 1)
    result = check_lean(generated, tmp_path / "WrongSchur.lean")
    assert result.returncode != 0
    output = result.stdout + result.stderr
    equality_line = next(
        i for i, line in enumerate(generated.source.splitlines(), 1) if "exact hldu" in line
    )
    assert re.search(rf"WrongSchur\.lean:{equality_line}:\d+: error.*Type mismatch", output), output


def chain_query():
    a = stx.dense(np.eye(4, dtype=np.float32))
    b, c, d = (stx.dense(i * np.eye(3, dtype=np.float32)) for i in (1, 2, 3))
    operator = stx.kron(a, b) + stx.kron(a, c) + stx.kron(a, d)
    return stx.apply(operator, np.ones(12, dtype=np.float32))


def test_the_proof_records_a_composed_rewrite_chain():
    plan = stx.plan(chain_query())
    generated = lean().prove(plan, lean_root=LEAN)
    first, second = plan.rewrite_steps
    assert first.result is second.source
    assert [step.rule for step in (first, second)] == [factor_out_kronecker] * 2
    (composition,) = generated.compositions
    assert composition.validations == generated.validations
    assert composition.premises == ()
    assert f"theorem {composition.declaration}" in generated.source
    assert "calc\n" in generated.source


def test_composition_stays_within_a_single_goal():
    plan = stx.plan((chain_query(), chain_query()))
    generated = lean().prove(plan, lean_root=LEAN)
    first, second = generated.compositions
    assert first.validations == generated.validations[:2]
    assert second.validations == generated.validations[2:]


@pytest.mark.slow
def test_lean_checks_a_composed_rewrite_chain(lean_library, tmp_path):
    generated = lean().prove(stx.plan(chain_query()), lean_root=LEAN)
    (composition,) = generated.compositions
    source = generated.source + f"\n#check @{composition.declaration}\n"
    result = check_lean(replace(generated, source=source), tmp_path / "Chain.lean")
    assert result.returncode == 0, result.stdout + result.stderr
    assert composition.declaration in result.stdout


def inverse_chain_plan(rules=default_rules):
    selection = stx.selection(np.array([1, 0, 2, 3], dtype=np.int32), 4).H
    b, c, d = (stx.dense(i * np.eye(3, dtype=np.float32)) for i in (1, 2, 3))
    operator = 0.5 * stx.kron(selection, b) - 2 * stx.kron(selection, c) + stx.kron(selection, d)
    query = stx.solve(operator, np.ones(12, dtype=np.float32))
    return stx.plan(
        query, rules=rules.without(woodbury.name), limits=stx.Limits(max_dense_entries=16)
    )


def test_the_proof_records_rewrites_under_an_inverse():
    plan = inverse_chain_plan()
    generated = lean().prove(plan, lean_root=LEAN)
    first, second = plan.rewrite_steps
    assert first.result is second.source
    assert [step.rule for step in (first, second)] == [factor_out_kronecker] * 2
    (composition,) = generated.compositions
    assert composition.validations == composition.inverse_steps == generated.validations
    assert composition.premises == ()
    assert "congrArg (fun A : Matrix (Fin 12) (Fin 12) 𝕜 ↦ A⁻¹)" in generated.source
    assert "calc\n" in generated.source
    assert "(x0 : Fin 4 → Fin 4)" in generated.source
    assert "Matrix.conjTranspose (Structax.selectionMatrix (R := 𝕜) x0)" in generated.source


@pytest.mark.slow
def test_lean_checks_a_rewrite_chain_under_an_inverse(lean_library, tmp_path):
    generated = lean().prove(inverse_chain_plan(), lean_root=LEAN)
    (composition,) = generated.compositions
    source = generated.source + f"\n#check @{composition.declaration}\n"
    result = check_lean(replace(generated, source=source), tmp_path / "InverseChain.lean")
    assert result.returncode == 0, result.stdout + result.stderr
    assert composition.declaration in result.stdout


def woodbury_chain_plan():
    n = 6
    left = stx.diag(np.ones(n))
    right = stx.diag(np.arange(1.0, n + 1))
    rng = np.random.default_rng(2)
    u, v = (stx.dense(rng.standard_normal((n, 2))) for _ in range(2))
    operator = left @ right + u @ u.H + u @ v.H
    return stx.plan(stx.solve(operator, np.ones(n)), limits=stx.Limits(max_dense_entries=4))


def test_the_proof_composes_inverse_context_and_outer_woodbury_rewrites():
    generated = lean().prove(woodbury_chain_plan(), lean_root=LEAN)
    (composition,) = generated.compositions
    assert composition.validations == generated.validations
    assert tuple(validation.step.rule for validation in composition.validations) == (
        factor_out_product,
        woodbury,
        factor_out_product,
    )
    assert composition.inverse_steps == generated.validations[:1]
    assert len(composition.premises) == 2
    assert f"theorem {composition.declaration}" in generated.source


@pytest.mark.slow
def test_lean_checks_inverse_context_and_outer_woodbury_rewrites(lean_library, tmp_path):
    generated = lean().prove(woodbury_chain_plan(), lean_root=LEAN)
    result = check_lean(generated, tmp_path / "WoodburyChain.lean")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_lean_checks_inverse_normalization_after_kronecker_factoring(lean_library, tmp_path):
    a = stx.diag(np.ones(2))
    b, c = (stx.diag(np.arange(i, i + 3, dtype=np.float32)) for i in (1, 3))
    combined = stx.kron(a, b) + stx.kron(a, c)
    plan = stx.plan(stx.diagonal(stx.inv(combined)), limits=stx.Limits(max_dense_entries=4))
    generated = lean().prove(plan, lean_root=LEAN)
    (composition,) = generated.compositions
    (validation,) = composition.inverse_steps
    assert validation.step.rule is factor_out_kronecker
    assert "Matrix.inv_kronecker" in generated.source
    result = check_lean(generated, tmp_path / "InverseKronecker.lean")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_lean_checks_inverse_normalization_after_block_elimination(lean_library, tmp_path):
    operator = block_query("UpperLeft").operator
    plan = stx.plan(
        stx.solve(operator, np.ones(operator.shape[0])), limits=stx.Limits(max_dense_entries=4)
    )
    generated = lean().prove(plan, lean_root=LEAN)
    (composition,) = generated.compositions
    (block,) = composition.validations
    assert block.step.rule is eliminate_block
    assert composition.inverse_steps == (block,)
    assert len(composition.premises) == 2  # Both diagonal blocks of the LDU are invertible.
    assert "Matrix.inv_fromBlocks_zero₁₂_of_isUnit_iff" in generated.source
    result = check_lean(generated, tmp_path / "InverseBlockLDU.lean")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_lean_rejects_an_incorrect_rewrite_under_an_inverse(lean_library, tmp_path):
    def change_last_weight(a: Sum):
        for result in factor_out_kronecker.body(a):
            if isinstance(result, Kronecker):
                selection, combined = result.factors
                assert isinstance(combined, Sum)
                weights = (2 * combined.weights[0], combined.weights[1])
                result = replace(result, factors=(selection, replace(combined, weights=weights)))
            yield result

    mutated = replace(factor_out_kronecker, body=change_last_weight)
    rules = default_rules.without(mutated.name).extend(mutated)
    generated = lean().prove(inverse_chain_plan(rules), lean_root=LEAN)
    (composition,) = generated.compositions
    first, second = composition.inverse_steps
    assert first.step.result is second.step.source
    assert second.step.rule is mutated
    result = check_lean(generated, tmp_path / "WrongInverseWeight.lean")
    assert result.returncode != 0
    output = result.stdout + result.stderr
    second_goal_line = [
        i for i, line in enumerate(generated.source.splitlines(), 1) if ":= by" in line
    ][1]
    assert re.search(
        rf"WrongInverseWeight\.lean:{second_goal_line}:\d+: error: unsolved goals", output
    ), output


@pytest.mark.slow
@pytest.mark.parametrize(("case", "rule"), REWRITE_CASES)
def test_lean_checks_algebraic_rewrites(case, rule, lean_library, tmp_path):
    generated = lean().prove(rewrite_plan(case), lean_root=LEAN)
    (validation,) = generated.validations
    assert validation.step.rule is rule
    result = check_lean(generated, tmp_path / f"{case}.lean")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_lean_rejects_an_incorrect_factored_product(lean_library, tmp_path):
    calls = []

    def change_weight(a: Sum):
        calls.append(a)
        for result in factor_out_product.body(a):
            left, right = result.factors
            yield replace(result, factors=(left, replace(right, weights=(0.5, 2))))

    mutated = replace(factor_out_product, body=change_weight)
    plan = rewrite_plan("ProductLeft", default_rules.without(mutated.name).extend(mutated))
    assert calls
    count = len(calls)
    generated = lean().prove(plan, lean_root=LEAN)
    assert len(calls) == count
    (validation,) = generated.validations
    assert validation.step.rule.proof == factor_out_product.proof
    assert validation.step.result.factors[1].weights == (0.5, 2)
    result = check_lean(generated, tmp_path / "WrongWeight.lean")
    assert result.returncode != 0
    output = result.stdout + result.stderr
    goal_line = next(
        i for i, line in enumerate(generated.source.splitlines(), 1) if ":= by" in line
    )
    assert re.search(rf"WrongWeight\.lean:{goal_line}:\d+: error: unsolved goals", output), output


def test_library_and_rule_theorems_have_only_standard_axioms(lean_library, tmp_path):
    proofs = (
        lean().theorems(lean_root=LEAN)
        | lean()._MATHLIB_THEOREMS
        | {r.proof for r in default_rules if r.proof is not None}
    )
    proof_names = ",\n".join(f"``{proof}" for proof in sorted(proofs))
    paths = sorted((LEAN / "Structax").rglob("*.lean"))
    modules = ["Structax", *(".".join(p.relative_to(LEAN).with_suffix("").parts) for p in paths)]
    module_names = ", ".join(f"`{module}" for module in modules)
    source = f"""import Structax
open Lean

run_cmd do
  let env ← getEnv
  let mut names := #[{proof_names}]
  for mod in #[{module_names}] do
    let some idx := env.getModuleIdx? mod | throwError "Structax does not import {{mod}}"
    for decl in env.header.moduleData[idx]!.constants do
      if decl.isAxiom then throwError "custom axiom {{decl.name}}"
      if decl.isTheorem then names := names.push decl.name
  for name in names do
    unless (← getConstInfo name).isTheorem do throwError "{{name}} is not a theorem"
    for ax in ← collectAxioms name do
      unless #[``propext, ``Classical.choice, ``Quot.sound].contains ax do
        throwError "{{name}} depends on {{ax}}"
"""
    result = check_lean(lean().Proof((), (), source), tmp_path / "Axioms.lean")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_lean_checks_a_rank_deficient_rectangular_null_projector(lean_library, tmp_path):
    source = """import Structax
open scoped Matrix

example (w : Fin 3 → ℝ) :
    let A : Matrix (Fin 2) (Fin 3) ℝ := !![2, 0, 0; 0, 0, 0]
    let P : Matrix (Fin 3) (Fin 2) ℝ := !![1 / 2, 0; 0, 0; 0, 0]
    ((1 - P * A) *ᵥ w) = ![0, w 1, w 2] := by
  let U : Matrix (Fin 2) (Fin 2) ℝ := 1
  let V : Matrix (Fin 3) (Fin 2) ℝ := !![1, 0; 0, 1; 0, 0]
  let s : Fin 2 → ℝ := ![2, 0]
  have hU : Uᴴ * U = 1 := by simp [U]
  have hV : Vᴴ * V = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [V, Matrix.mul_apply, Fin.sum_univ_three]
  have h := (Structax.Spectral.null_projector U V s hU hV).2.2.1 w
  have hA : U * Matrix.diagonal s * Vᴴ = !![2, 0, 0; 0, 0, 0] := by
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [U, V, s, Matrix.mul_apply, Fin.sum_univ_two]
  have hP : V * Matrix.diagonal (fun i ↦ (s i)⁻¹) * Uᴴ = !![1 / 2, 0; 0, 0; 0, 0] := by
    simp only [U, Matrix.conjTranspose_one, Matrix.mul_one]
    ext i j
    norm_num [Matrix.mul_diagonal]
    fin_cases i <;> fin_cases j <;> norm_num [V, s]
  dsimp only at h ⊢
  rw [hA, hP] at h
  rw [h]
  funext i
  simp only [Pi.sub_apply, Matrix.mulVec, dotProduct, Matrix.conjTranspose_apply,
    Fin.sum_univ_two, Fin.sum_univ_three]
  fin_cases i <;>
    norm_num [V, s, Matrix.diagonal_apply]
"""
    generated = lean().Proof((), (), source)
    result = check_lean(generated, tmp_path / "NullProjector.lean")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_lean_checks_the_proof_of_a_plan(lean_library, tmp_path):
    factors = stx.tensor_ops.rowwise_kron(np.ones((5, 2)), np.ones((5, 3)))
    cases = (
        (
            "Woodbury.lean",
            woodbury_plan(),
            {"Structax.Updates.woodbury", "Structax.Updates.matrix_determinant_lemma"},
        ),
        (
            "Congruence.lean",
            congruence_plan(),
            {"Structax.Algebra.posDef_weighted_sum", "Structax.Algebra.posSemidef_congruence"},
        ),
        (
            "NetworkContract.lean",
            stx.plan(stx.einsum("ij,j->i", np.ones((2, 3)), np.ones(3))),
            {"Structax.Hypergraph.monoidal_interchange"},
        ),
        (
            "NetworkGram.lean",
            stx.plan(stx.diagonal(factors.H @ factors), limits=stx.Limits(max_dense_entries=0)),
            {"Structax.Hypergraph.network_wire_variance"},
        ),
    )
    for filename, plan, expected in cases:
        proof = lean().prove(plan, lean_root=LEAN)
        assert proof.missing == (), filename
        assert expected <= set(proof.theorems), filename
        result = check_lean(proof, tmp_path / filename)
        assert result.returncode == 0, result.stdout + result.stderr
        for name in proof.theorems:
            assert name in result.stdout, result.stdout


@pytest.mark.slow
def test_lean_rejects_a_woodbury_rewrite_with_the_wrong_sign(lean_library, tmp_path):
    calls = []

    def add_correction(a: Inverse, *, choice):
        calls.append(choice)
        for result in woodbury.body(a, choice=choice):
            yield replace(result, weights=(1, 1))

    mutated = replace(woodbury, body=add_correction)
    plan = woodbury_plan(default_rules.without(woodbury.name).extend(mutated))
    assert len(calls) > 0
    calls_after_planning = calls.copy()
    proof = lean().prove(plan, lean_root=LEAN)
    assert calls == calls_after_planning
    (validation,) = proof.validations
    (correct,) = lean().prove(woodbury_plan(), lean_root=LEAN).validations
    assert validation.premises == correct.premises
    assert validation.step.rule.proof == correct.step.rule.proof
    assert validation.step.result.weights == (1, 1)
    result = check_lean(proof, tmp_path / "WrongSign.lean")
    assert result.returncode != 0
    output = result.stdout + result.stderr
    equality_proof_line = next(
        i for i, line in enumerate(proof.source.splitlines(), 1) if "simpa only" in line
    )
    assert re.search(rf"WrongSign\.lean:{equality_proof_line}:\d+: error.*Type mismatch", output), (
        output
    )


@pytest.mark.slow
def test_lean_checks_woodbury_with_a_singular_complex_middle(lean_library, tmp_path):
    rng = np.random.default_rng(9)
    u = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
    v = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
    c = np.diag([1 + 0.4j, 0j])
    d = np.arange(2.0, 8.0) + 0.3j
    weight = 0.5 + 0.25j
    b = rng.normal(size=6) + 1j * rng.normal(size=6)
    A = np.diag(d)
    core = np.eye(2) + v.conj().T @ np.linalg.solve(A, u) @ (weight * c)
    assert np.linalg.matrix_rank(c) == 1
    assert np.linalg.matrix_rank(A) == 6
    assert np.linalg.matrix_rank(core) == 2

    with jax.enable_x64():
        update = stx.dense(u) @ stx.dense(c) @ stx.dense(v).H
        query = stx.solve(weight * update + stx.diag(d), b)
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
        actual = plan.results(query)
    proof = lean().prove(plan, lean_root=LEAN)
    (validation,) = proof.validations
    assert validation.step.rule is woodbury
    assert validation.step.choice == 0
    assert "Matrix.conjTranspose" in proof.source
    result = check_lean(proof, tmp_path / "SingularMiddle.lean")
    assert result.returncode == 0, result.stdout + result.stderr

    assert actual.ok
    expected = np.linalg.solve(A + weight * (u @ c @ v.conj().T), b)
    np.testing.assert_allclose(actual.value, expected, rtol=1e-12, atol=1e-12)


def congruence_plan(rules=default_rules):
    x = stx.dense(jnp.arange(6.0).reshape((3, 2)))
    d = stx.diag(jnp.array([1.0, 2.0]), stx.positive_semidefinite)
    matrix = x @ d @ x.H + stx.identity(3)
    return stx.plan(
        stx.solve(matrix, jnp.ones(3), method=stx.methods.CG(preconditioner=None)),
        limits=stx.Limits(max_dense_entries=0),
        rules=rules,
    )


@pytest.mark.parametrize("reverse_facts", [False, True])
def test_the_proof_includes_the_entire_relied_on_derivation(reverse_facts, monkeypatch):
    rules = default_rules
    facts = (
        structural_facts.identity_is_positive_definite,
        structural_facts.positive_semidefinite_congruence,
        structural_facts.positive_definite_sum,
    )
    if reverse_facts:
        rules = rules.without(*(fact.name for fact in facts)).extend(*reversed(facts))
        facts = tuple(reversed(facts))
    plan = congruence_plan(rules)
    assert tuple(rule for rule in plan.rules_used if rule.kind == "fact") == facts
    assert plan.rules_used[-3:] == facts
    legend = plan.explain().split("\nRules\n", 1)[1].splitlines()
    assert [line.split("  ")[0] for line in legend[: len(plan.rules_used)]] == [
        rule.name for rule in plan.rules_used
    ]

    def reject_inference(*args, **kwargs):
        pytest.fail("Lean export repeated fact inference")

    monkeypatch.setattr("structax.planner.report.infer", reject_inference)
    generated = lean().prove(plan, lean_root=LEAN)
    (cg,) = generated.numerical_specs
    assert cg.methods == (stx.methods.CG,)
    assert cg.rule.name == "conjugate_gradients"
    assert cg.supporting_theorem == cg.rule.proof
    assert cg.supporting_theorem not in generated.source
    assert generated.coverage.numerical == (cg,)
    assert generated.coverage.end_to_end == ()
    exact = tuple(rule for rule in plan.rules_used if rule is not cg.rule)
    assert tuple(o.rule for o in generated.obligations) == exact
    assert generated.theorems == tuple(dict.fromkeys(rule.proof for rule in exact))
    assert generated.theorems[-len(facts) :] == tuple(fact.proof for fact in facts)
    assert generated.missing == ()
    assert generated.referenced_theorems == generated.theorems
    assert facts[0] in {
        obligation.rule
        for obligation in (*generated.coverage.algebraic, *generated.coverage.definitional)
    }


def test_a_fused_estimator_retains_its_method_and_exact_dependencies():
    a = stx.dense(jnp.eye(5))
    options = dict(method=stx.methods.Hutchinson(4), key=jax.random.key(7))
    plan = stx.plan((stx.trace(a, **options), stx.diagonal(a, **options)))
    proof = lean().prove(plan, lean_root=LEAN)
    (spec,) = proof.numerical_specs
    assert spec.rule.name == "shared_probes"
    assert spec.methods == (stx.methods.Hutchinson,)
    assert spec.supporting_theorem == spec.rule.proof
    assert spec.supporting_theorem not in proof.source
    assert {o.rule for o in proof.obligations} == set(plan.rules_used) - {spec.rule}
    assert proof.missing == ()


def test_estimator_without_a_supporting_identity_exports_its_numerical_specification():
    original = next(r for r in default_rules if r.name == "trace_hutchinson")
    estimator = replace(original, proof=None)
    rules = default_rules.without(original.name).extend(estimator)
    query = stx.trace(
        stx.dense(jnp.eye(3)), method=stx.methods.Hutchinson(2), key=jax.random.key(0)
    )
    proof = lean().prove(stx.plan(query, rules=rules), lean_root=LEAN)
    (spec,) = proof.numerical_specs
    assert spec.rule is estimator
    assert spec.methods == (stx.methods.Hutchinson,)
    assert spec.supporting_theorem is None
    assert proof.missing == ()


def test_mixed_plan_exports_the_selected_structured_rewrite():
    a = np.arange(10.0).reshape(5, 2)
    b = np.arange(14.0).reshape(2, 7)
    left = stx.dense(a)
    product_sum = 0.5 * (left @ stx.dense(b)) - 2 * (left @ stx.dense(b + 2))
    query = stx.einsum("ij,j->i", a, np.ones(2)), stx.apply(product_sum, np.ones(7))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=30))
    proof = lean().prove(plan, lean_root=LEAN)
    (validation,) = proof.validations
    assert validation.step.rule is factor_out_product
    assert {item.rule for item in proof.obligations} == set(plan.rules_used)
    assert validation.declaration in proof.source
    assert all(item.rule is not factor_out_product for item in proof.unvalidated)


def test_network_solve_records_the_numerical_rule_selected_in_the_unified_plan():
    operator = stx.assume(stx.einsum("ij->ij", np.eye(7)), stx.positive_definite)
    query = stx.solve(operator, np.ones(7), method=stx.methods.CG(preconditioner=None))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    proof = lean().prove(plan, lean_root=LEAN)
    (spec,) = proof.numerical_specs
    assert spec.rule.name == "conjugate_gradients"
    assert spec.methods == (stx.methods.CG,)
    assert spec.supporting_theorem == spec.rule.proof
    assert "-- Numerical specification for conjugate_gradients" in proof.source
    assert proof.gaps[0].reason == "conjugate_gradients has a numerical specification"
    assert proof.missing == ()


def test_coloring_distinguishes_exact_entry_recovery_and_inverse_probing():
    a = stx.dense(np.eye(5), stx.positive_definite)
    coloring = stx.methods.GraphProbing(tuple(range(5)), tuple(range(5)))
    direct = lean().prove(stx.plan(stx.diagonal(a, method=coloring)), lean_root=LEAN)
    assert direct.numerical_specs == ()
    assert "Structax.Preconditioning.probe_sparse" in direct.theorems
    inverse = lean().prove(stx.plan(stx.diagonal(stx.inv(a), method=coloring)), lean_root=LEAN)
    (spec,) = inverse.numerical_specs
    assert spec.rule.name == "diagonal_inverse_graph"
    assert spec.methods == (type(coloring),)
    assert spec.supporting_theorem not in inverse.theorems
    assert inverse.missing == ()


@pytest.mark.parametrize("name", ["Matrix.diag_apply", "Matrix.ext_iff", "Eq.refl", "rfl", None])
def test_only_specific_known_references_resolve_for_custom_rules(name):
    @reduction(DiagonalEntries, proof=name)
    def read_diagonal(a: Dense):
        return kernels.diagonal(a.matrix)

    plan = stx.plan(stx.diagonal(stx.dense(np.eye(2))), rules=Rules((read_diagonal,)))
    generated = lean().prove(plan, lean_root=LEAN)
    (obligation,) = generated.obligations
    assert obligation.rule is read_diagonal
    assert generated.numerical_specs == ()
    if name == "Matrix.diag_apply":
        assert obligation.theorem == name
        assert generated.theorems == (name,)
        assert f"#check @{name}" in generated.source
        assert generated.missing == ()
    else:
        assert obligation.theorem is None
        assert not generated.full_plan
        assert generated.theorems == ()
        assert "#check" not in generated.source
        assert generated.missing == (read_diagonal.name,)


@pytest.mark.parametrize("keyword", ["theorem", "lemma"])
def test_only_library_declarations_count_and_shared_proof_names_appear_once(tmp_path, keyword):
    from structax import kernels
    from structax.operators import Diagonal
    from structax.queries import DiagonalEntries, Trace
    from structax.rules import ask

    name = "Structax.Algebra.traceDiagonal"

    @reduction(DiagonalEntries, proof=name)
    def read_diagonal(a: Diagonal):
        return a.values

    @reduction(Trace, proof=name)
    def sum_diagonal(a: Diagonal):
        return kernels.sum(ask(stx.diagonal(a)))

    (tmp_path / "Structax.lean").write_text("import Structax.Algebra\n", encoding="utf-8")
    modules = tmp_path / "Structax"
    modules.mkdir()
    (modules / "Algebra.lean").write_text(
        "/- /- nested -/\ntheorem Structax.Example.inComment : True := trivial\n-/\n"
        f"{keyword} {name} : True := trivial\n",
        encoding="utf-8",
    )
    outside = tmp_path / ".lake"
    outside.mkdir()
    (outside / "Dependency.lean").write_text(
        "theorem Structax.Other.unrelated : True := trivial\n", encoding="utf-8"
    )
    assert lean().theorems(lean_root=tmp_path) == ({name} if keyword == "theorem" else set())
    plan = stx.plan(stx.trace(stx.diag(np.ones(2))), rules=Rules((sum_diagonal, read_diagonal)))
    generated = lean().prove(plan, lean_root=tmp_path)
    assert plan.rules_used == (sum_diagonal, read_diagonal)
    if keyword == "lemma":
        assert generated.theorems == ()
        assert generated.missing == (sum_diagonal.name, read_diagonal.name)
        assert "#check" not in generated.source
        return
    assert generated.theorems == (name,)
    assert [(o.rule, o.theorem) for o in generated.obligations] == [
        (sum_diagonal, name),
        (read_diagonal, name),
    ]
    assert generated.missing == ()
    assert generated.source.count(f"#check @{name}") == 1
    assert "-- Algebraic obligation for sum_diagonal, read_diagonal" in generated.source


def test_applying_a_product_to_a_column_uses_the_product_theorem():
    assert apply_product_column.proof == apply_product.proof


@pytest.mark.slow
def test_erased_generators_leave_conditional_certificates_and_gaps(lean_library, tmp_path):
    theorems = ("Structax.Hypergraph.isometry_cancel", "Structax.Hypergraph.unitary_cancel")
    for plan, theorem in zip(_hypergraph_cancellation_plans(), theorems, strict=True):
        ((path, prop),) = plan.relied_on
        proof = lean().prove(plan, lean_root=LEAN)
        assert proof.missing == ()
        assert theorem in proof.referenced_theorems
        (certificate,) = proof.certificates
        (premise,) = certificate.premises
        assert premise.origin == f"{path} {prop.name}"
        assert (path, prop) in certificate.relied_on
        assert "cancelled0ᴴ * cancelled0 = 1" in premise.statement
        assert f"({premise.name} : {premise.statement})" in proof.source
        assert not proof.full_plan
        assert proof.coverage.end_to_end == ()
        assert any(path in gap.reason for gap in proof.gaps)
        result = check_lean(proof, tmp_path / f"{prop.name}.lean")
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_retained_rule_premise_binds_the_actual_matrix(lean_library, tmp_path):
    from structax.queries import Trace

    @reduction(Trace, when=stx.properties.unitary, proof="Structax.Closure.trace_from_diagonal")
    def promised_trace(a: Dense):
        return kernels.sum(kernels.diagonal(a.matrix))

    with stx.use_backend("numpy"):
        query = stx.trace(stx.dense(np.eye(2), stx.properties.unitary))
        plan = stx.plan(query, rules=Rules((promised_trace,)))
        proof = lean().prove(plan, lean_root=LEAN)
    assert plan.relied_on == (("K", stx.properties.unitary),)
    (certificate,) = proof.coverage.end_to_end
    (premise,) = certificate.premises
    assert premise.origin == "K unitary"
    assert "x0 0 1" in premise.statement
    assert f"({premise.name} : {premise.statement})" in proof.source
    assert proof.full_plan
    assert not replace(proof, missing=("missing_fact",)).full_plan
    assert proof.coverage.definitional == proof.obligations
    assert proof.coverage.algebraic == ()
    result = check_lean(proof, tmp_path / "RetainedPromise.lean")
    assert result.returncode == 0, result.stdout + result.stderr


def test_symbolic_matrix_keys_distinguish_storage_and_share_rebuilt_operators():
    from structax.interop.lean._symbolic import _SymbolicMatrices
    from structax.ir import Value
    from structax.operators import Triangular

    matrices = _SymbolicMatrices()
    storage = Value((2, 2), np.dtype("float64"))
    op = Triangular(storage, lower=True)
    assert matrices.read(op) == matrices.read(replace(op))
    assert matrices.read(op) != matrices.read(replace(op, lower=False))
    assert matrices.read(op) != matrices.read(Triangular(replace(storage), lower=True))


@pytest.mark.slow
def test_lean_interprets_elementary_symbolic_ssa(lean_library, tmp_path):
    from structax.queries import Trace

    @reduction(Trace, proof="Structax.Closure.trace_from_diagonal")
    def trace_ssa(a: Dense):
        eye = kernels.eye(n=int(a.shape[0]), dtype=a.matrix.dtype)
        two = kernels.constant(value=2.0, dtype=a.matrix.dtype)
        entries = -(-a.matrix.conj()).conj() * two / two + eye - eye
        return kernels.sum(kernels.diagonal(entries))

    with stx.use_backend("numpy"):
        query = stx.trace(stx.dense(np.eye(256, dtype=complex)))
        proof = lean().prove(stx.plan(query, rules=Rules((trace_ssa,))), lean_root=LEAN)
    (gap,) = proof.gaps
    assert gap.declaration
    witness = f"""
example (A : Matrix (Fin 256) (Fin 256) ℂ) : {gap.declaration} A := by
  simp [{gap.declaration}, Matrix.trace, Matrix.diag]
"""
    result = check_lean(replace(proof, source=proof.source + witness), tmp_path / "Elementary.lean")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
@pytest.mark.parametrize("mode", [None, "forward", "reverse"])
def test_unified_exact_certificates_follow_each_root_and_its_rewrites(mode, lean_library, tmp_path):
    a = np.arange(6.0).reshape(2, 3)
    b, w = np.arange(3.0), np.arange(2.0)
    with stx.use_backend("numpy"):
        queries = {
            "apply": stx.apply(stx.dense(a), b),
            "network": {
                "product": stx.einsum("ij,j->i", a, b),
                "diagonal": stx.tensor_ops.TensorNetwork.from_diagonal(w),
            },
        }
        pure = [stx.plan(queries["apply"]), stx.plan(queries["network"])]
        mixed = stx.plan(queries)
        for i, plan in enumerate((*pure, mixed)):
            proof = lean().prove(plan, lean_root=LEAN, derivative=mode)
            assert proof.full_plan, proof.gaps
            assert all(
                step.rule.proof in lean().theorems(lean_root=LEAN) | lean()._MATHLIB_THEOREMS
                for certificate in proof.certificates
                for step in certificate.steps
            )
            assert all(
                bool(c.derivative_declaration) is (mode is not None) for c in proof.certificates
            )
            assert all(any(step.derivative == mode for step in c.steps) for c in proof.certificates)
            assert "calc\n" in proof.source
            checked = check_lean(proof, tmp_path / f"Unified{i}.lean")
            assert checked.returncode == 0, checked.stdout + checked.stderr

    assert tuple(c.path for c in proof.certificates) == (
        "apply",
        "network.product",
        "network.diagonal",
    )
    (rewrite,) = tuple(step.rewrite for step in proof.certificates[2].steps if step.rewrite)
    assert rewrite is mixed.rewrite_steps[0]
    assert rewrite.rule is tensor_network_rewrites.expose_diagonal_wires
    assert "Structax.Hypergraph.weighted_spider_fuse" in proof.theorems


@pytest.mark.slow
def test_a_wrong_network_body_fails_the_exact_root_equality(lean_library, tmp_path):
    from structax.families.tensor_network.tensor_network import contract_network

    def doubled(a: stx.tensor_ops.TensorNetwork, choice):
        return 2 * contract_network.body(a, choice)

    changed = replace(contract_network, body=doubled)
    rules = default_rules.without(contract_network.name).extend(changed)
    a, b = np.arange(6.0).reshape(2, 3), np.arange(3.0)
    query = stx.einsum("ij,j->i", a, b)
    generated = lean().prove(stx.plan(query, rules=rules), lean_root=LEAN)
    assert generated.full_plan, generated.gaps
    result = check_lean(generated, tmp_path / "WrongContraction.lean")
    assert result.returncode != 0
    assert "unsolved goals" in result.stdout + result.stderr


@pytest.mark.slow
def test_lean_rejects_an_incorrect_exact_network_tangent(lean_library, tmp_path):
    from structax.families.tensor_network.tensor_network_ad import network_contract_tangent

    def doubled(query, value, d, *, original):
        return 2 * network_contract_tangent.body(query, value, d, original=original)

    changed = replace(network_contract_tangent, body=doubled)
    rules = default_rules.without(changed.name).extend(changed)
    a, b = np.arange(6.0).reshape(2, 3), np.arange(3.0)
    query = stx.einsum("ij,j->i", a, b)
    generated = lean().prove(stx.plan(query, rules=rules), lean_root=LEAN, derivative="forward")
    assert generated.full_plan, generated.gaps
    (certificate,) = generated.certificates
    assert any(step.rule is changed for step in certificate.steps)
    result = check_lean(generated, tmp_path / "WrongNetworkTangent.lean")
    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert "unsolved goals" in output, output


@pytest.mark.slow
def test_open_equalities_require_symbolic_semantics_for_both_sides(lean_library, tmp_path):
    a = stx.dense(np.eye(20))
    positive = stx.dense(np.array([[4.0, 1.0], [1.0, 3.0]]), stx.positive_definite)
    queries = {"action": stx.apply(a, np.ones(20)), "logdet": stx.logdet(positive)}
    with stx.use_backend("numpy"):
        generated = lean().prove(stx.plan(queries), lean_root=LEAN, derivative="forward")
    assert not generated.full_plan
    assert {(gap.path, gap.derivative) for gap in generated.gaps} == {
        ("action", None),
        ("action", "forward"),
        ("logdet", None),
        ("logdet", "forward"),
    }
    action, *opaque = generated.gaps
    assert f"def {action.declaration}" in generated.source
    assert all(gap.declaration is None for gap in opaque)
    assert "cholesky" in next(gap.reason for gap in opaque if gap.path == "logdet")
    assert "supplies SSA kernel" not in generated.source
    assert any(o.rule.kind == "tangent" for o in generated.obligations)
    witness = """
example (A : Matrix (Fin 20) (Fin 20) ℝ) (x : Fin 20 → ℝ) :
    plan_equality_obligation_0 A x := rfl
"""
    result = check_lean(
        replace(generated, source=generated.source + witness), tmp_path / "SymbolicObligations.lean"
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_lean_rejects_a_wrong_conjugated_constant_in_a_contraction(lean_library, tmp_path):
    from structax.families.tensor_network.tensor_network import contract_network

    def changed_body(a, choice):
        result = contract_network.body(a, choice)
        imaginary = kernels.constant(value=1j, dtype=result.dtype)
        return result + (imaginary - kernels.conj(imaginary))

    changed = replace(contract_network, body=changed_body)
    rules = default_rules.without(changed.name).extend(changed)
    a = np.array([1 + 2j, 3 - 4j])
    b = np.array([2 - 1j, 3 + 2j])
    with stx.use_backend("numpy"):
        query = stx.einsum("i,i->", a, b)
        proof = lean().prove(stx.plan(query, rules=rules), lean_root=LEAN)
    assert proof.full_plan, proof.gaps
    (certificate,) = proof.certificates
    assert any(step.rule is changed for step in certificate.steps)
    checked = check_lean(proof, tmp_path / "WrongConjugatedConstant.lean")
    assert checked.returncode != 0
    output = checked.stdout + checked.stderr
    assert "unsolved goals" in output, output


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["diagonal_inverse", "kronecker", "product"])
def test_lean_checks_the_reverse_certificate_for_a_real_scalar(kind, lean_library, tmp_path):
    with stx.use_backend("numpy"):
        a = stx.dense(np.array([[1.0, 2.0], [3.0, 4.0]]))
        b = stx.dense(np.array([[2.0, -1.0], [4.0, 3.0]]))
        if kind == "diagonal_inverse":
            matrix = stx.inv(stx.diag(np.array([2.0, 4.0])))
        else:
            matrix = stx.kron(a, b) if kind == "kronecker" else a @ b
        query = stx.trace(matrix)
        proof = lean().prove(stx.plan(query), lean_root=LEAN, derivative="reverse")
    assert proof.full_plan, proof.gaps
    (certificate,) = proof.certificates
    assert certificate.derivative_declaration == "plan_certificate_0_reverse"
    checked = check_lean(proof, tmp_path / "RealScalarReverse.lean")
    assert checked.returncode == 0, checked.stdout + checked.stderr


@pytest.mark.slow
def test_lean_checks_the_reverse_certificate_for_a_complex_scalar(lean_library, tmp_path):
    a = np.array([1 + 2j, 3 - 4j])
    b = np.array([2.0, 3.0])
    with stx.use_backend("numpy"):
        left = stx.tensor_ops.TensorNetwork.from_array(a).conj()
        query = (0.25 + 0.5j) * stx.einsum("i,i->", left, b)
        proof = lean().prove(stx.plan(query), lean_root=LEAN, derivative="reverse")
    assert proof.full_plan, proof.gaps
    (certificate,) = proof.certificates
    assert certificate.derivative_declaration == "plan_certificate_0_reverse"
    checked = check_lean(proof, tmp_path / "ComplexScalarReverse.lean")
    assert checked.returncode == 0, checked.stdout + checked.stderr


@pytest.mark.parametrize("mutation", ["threshold", "value", "premise", "fallback"])
def test_a_guarded_divisor_needs_the_original_nonzero_entry(mutation):
    from structax.generic.closure_apply import solve_diagonal

    def changed(a, vector):
        divisor = vector if mutation == "premise" else a.operand.values
        valid = kernels.isfinite(divisor) & kernels.ne(divisor, 1 if mutation == "threshold" else 0)
        selected = vector if mutation == "value" else divisor
        return vector / kernels.where(valid, selected, 2 if mutation == "fallback" else 1)

    rules = default_rules.without(solve_diagonal.name).extend(replace(solve_diagonal, body=changed))
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.array([2.0, 4.0])), np.ones(2))
        proof = lean().prove(stx.plan(query, rules=rules))
    assert not proof.full_plan and not proof.missing
    (gap,) = proof.gaps
    assert ("no nonzero premise" if mutation == "premise" else "isfinite") in gap.reason


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["forward", "reverse"])
@pytest.mark.parametrize("dtype, positive", [(float, False), (complex, False), (complex, True)])
def test_lean_checks_guarded_diagonal_solve(lean_library, tmp_path, mode, dtype, positive):
    properties = (stx.positive_definite,) if positive else ()
    with stx.use_backend("numpy"):
        matrix = stx.diag(np.array([2, 4], dtype=dtype), *properties)
        plan = stx.plan(stx.solve(matrix, np.ones(2, dtype=dtype)))
        proof = lean().prove(plan, lean_root=LEAN, derivative=mode)
    assert proof.full_plan, proof.gaps
    assert "if " in proof.source and "ite_eq_left" in proof.source
    assert ("real_diag_" in proof.source) == positive
    result = check_lean(proof, tmp_path / "Guarded.lean")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "warning:" not in result.stdout + result.stderr


@pytest.mark.slow
def test_caller_supplies_the_singleton_solve_condition(lean_library, tmp_path):
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.array([3.0])), np.ones(1))
        proof = lean().prove(stx.plan(query), lean_root=LEAN, derivative="forward")
    (certificate,) = proof.coverage.end_to_end
    assert certificate.derivative_declaration == "plan_certificate_0_forward"
    assert "ite_eq_left conditions.nonzero_0" in proof.source
    witness = """
example (d b : Fin 1 → ℝ) (h : d 0 ≠ 0) :
    (1 / d 0) * b 0 = b 0 / (if d 0 ≠ 0 then d 0 else 1) := by
  have equation := plan_certificate_0 (𝕜 := ℝ) d b ⟨by simpa using h⟩
  simpa using congrFun equation 0
"""
    checked = check_lean(replace(proof, source=proof.source + witness), tmp_path / "Singleton.lean")
    assert checked.returncode == 0, checked.stdout + checked.stderr


# State the rule contracts in terms of the advertised properties independently
# of the declaration names. Use rectangular matrices for both rank directions.
_CUT_PROPERTIES = {
    "hermitian": "{a}ᴴ = {a}",
    "skew_hermitian": "{a}ᴴ = -{a}",
    "symmetric": "{a}ᵀ = {a}",
    "normal": "{a}ᴴ * {a} = {a} * {a}ᴴ",
    "positive_definite": "{a}.PosDef",
    "positive_semidefinite": "{a}.PosSemidef",
    "positive_diagonal": "∀ i, 0 < {a} i i",
    "invertible": "IsUnit {a}",
    "isometric": "{a}ᴴ * {a} = 1",
    "unitary": "{a}ᴴ * {a} = 1 ∧ {a} * {a}ᴴ = 1",
    "diagonally_dominant": "∀ i, (∑ j ∈ Finset.univ.erase i, ‖{a} i j‖) < ‖{a} i i‖",
    "symplectic": "{a}ᵀ * Matrix.J n ℝ * {a} = Matrix.J n ℝ",
    "full_column_rank": "{a}.rank = Fintype.card {cols}",
    "full_row_rank": "{a}.rank = Fintype.card {rows}",
}


def _cut_goal(rule, operation, projection):
    before = rule.when.name
    (after,) = rule.implies
    rank = before in ("full_row_rank", "full_column_rank")
    rows, cols = ("m", "n") if rank or before == "isometric" else ("n", "n")
    matrix = f"Matrix {rows} {cols} K"
    if before == "symplectic":
        matrix = "Matrix (n ⊕ n) (n ⊕ n) ℝ"
    premise = _CUT_PROPERTIES[before].format(a="A", rows=rows, cols=cols)
    if operation != "(A.map star)":
        rows, cols = cols, rows
    goal = _CUT_PROPERTIES[after.name].format(a=operation, rows=rows, cols=cols)
    if rank:
        proof = f"(({rule.proof} A){projection}).trans h"
    elif before == "symplectic":
        member = f"({rule.proof} (SymplecticGroup.mem_iff'.mpr h)){projection}"
        proof = f"SymplecticGroup.mem_iff'.mp ({member})"
    elif before in ("isometric", "diagonally_dominant"):
        proof = f"{rule.proof} h"
    else:
        proof = f"({rule.proof} h){projection}"
    return f"example (A : {matrix}) (h : {premise}) : {goal} := {proof}"


def _check_cut_goals(goals, path):
    prelude = """import Structax
open scoped ComplexOrder Matrix
variable {K m n : Type} [RCLike K] [Fintype m] [Fintype n] [DecidableEq n]
"""
    return check_lean(lean().Proof((), (), prelude + "\n".join(goals)), path)


def test_tensor_cut_facts_follow_from_their_input_properties(lean_library, tmp_path):
    conjugated = structural_facts.tensor_conjugated_node_facts
    transposed = structural_facts.tensor_transposed_node_facts
    assert {r.when.name for r in conjugated} == set(_CUT_PROPERTIES)
    assert {r.when.name for r in transposed} == set(_CUT_PROPERTIES) - {
        "isometric",
        "diagonally_dominant",
    }
    assert set(conjugated + transposed) <= set(default_rules)
    goals = [_cut_goal(r, "(A.map star)", ".1") for r in conjugated]
    for rule in transposed:
        goals.extend((_cut_goal(rule, "Aᵀ", ".2.1"), _cut_goal(rule, "Aᴴ", ".2.2")))
    checked = _check_cut_goals(goals, tmp_path / "TensorCut.lean")
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert "warning:" not in checked.stdout + checked.stderr


def test_lean_rejects_a_different_property_or_the_wrong_rank_direction(lean_library, tmp_path):
    facts = {r.when.name: r for r in structural_facts.tensor_transposed_node_facts}
    wrong = (
        replace(facts["positive_definite"], proof=facts["hermitian"].proof),
        replace(facts["full_row_rank"], implies=(stx.properties.full_row_rank,)),
    )
    for i, rule in enumerate(wrong):
        goal = _cut_goal(rule, "Aᵀ", ".2.1")
        checked = _check_cut_goals([goal], tmp_path / f"WrongCut{i}.lean")
        assert checked.returncode != 0
        assert "mismatch" in checked.stdout.lower(), checked.stdout + checked.stderr


def test_transport_lemmas_are_not_algebraic_rule_evidence():
    transport = {
        "Structax.TensorCut.row_major_reshape",
        "Structax.Algebra.matrix_cut_property",
        "Structax.Algebra.factored_properties",
        "Structax.AxisPerm.retained_sandwich",
        "Structax.RandNLA.ic0_entry",
    }
    assert transport <= lean()._DEFINITIONAL
    obligations = tuple(
        lean().Obligation(r, r.proof) for r in default_rules if r.proof in transport
    )
    assert {o.rule.name for o in obligations if o.theorem.endswith("row_major_reshape")} == {
        "contract_operator",
        "dense_entries_from_network",
    }
    assert all(r.proof != "Structax.Algebra.matrix_cut_invariant" for r in default_rules)
    coverage = lean().Proof((), (), "", obligations=obligations).coverage
    assert coverage.definitional == obligations and not coverage.algebraic
    assert coverage.validations == ()
    assert coverage.certified_roots == coverage.roots == 0


def test_documentation_comments_are_not_rule_or_kernel_references(tmp_path):
    theorem = "Structax.Algebra.matrix_cut_property"
    (tmp_path / "model.py").write_text(f"# {theorem}\n")
    assert not _source_theorem_citations(tmp_path, {theorem})


def test_root_coverage_counts_partial_export_and_unvalidated_steps():
    with stx.use_backend("numpy"):
        a = stx.diag(np.arange(1.0, 4.0))
        queries = (
            stx.solve(a, np.ones(3)),
            stx.trace(a, method=stx.methods.Hutchinson(5), key=np.array(2)),
        )
        proof = lean().prove(stx.plan(queries))
    assert (proof.coverage.certified_roots, proof.coverage.roots) == (1, 2)
    assert proof.coverage.unvalidated == proof.unvalidated
    assert proof.coverage.validations == proof.validations
    assert proof.gaps and proof.numerical_specs and not proof.full_plan


@pytest.mark.parametrize("flip_mask,flip_test", [(False, True), (True, False), (True, True)])
def test_guarded_divisor_accepts_commutative_reorderings(flip_mask, flip_test):
    from structax.generic.closure_apply import solve_diagonal

    def changed(a, vector):
        d = a.operand.values
        finite = kernels.isfinite(d)
        nonzero = kernels.ne(0, d) if flip_test else kernels.ne(d, 0)
        valid = nonzero & finite if flip_mask else finite & nonzero
        return vector / kernels.where(valid, d, 1)

    rules = default_rules.without(solve_diagonal.name).extend(replace(solve_diagonal, body=changed))
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.array([2.0, 4.0])), np.ones(2))
        proof = lean().prove(stx.plan(query, rules=rules))
    assert proof.full_plan, proof.gaps


def test_ritz_projector_exports_only_numerical_support_for_the_retained_basis():
    a = stx.dense(np.diag([1.0, 3.0]), stx.hermitian)
    projector = stx.linalg.spectral_projector(
        a, rank=1, method=stx.methods.LOBPCG(), start=np.eye(2), separation=2.0
    )
    proof = lean().prove(stx.plan(stx.trace(projector)))
    assert {s.rule.name for s in proof.numerical_specs} == {
        "ritz_projector_query",
        "ritz_projector_basis",
        "ritz_evidence",
    }
    assert "Structax.Spectral.lobpcg_eigenpairs" not in proof.theorems
    assert not proof.full_plan


def test_stochastic_rule_without_a_method_is_numerical():
    @reduction(DiagonalEntries, guarantee="stochastic", proof="Matrix.diag_apply")
    def estimate(a: Dense):
        return kernels.diagonal(a.matrix)

    plan = stx.plan(stx.diagonal(stx.dense(np.eye(2))), rules=Rules((estimate,)))
    proof = lean().prove(plan)
    assert not proof.obligations and not proof.theorems
    assert proof.numerical_specs == (lean().NumericalSpec(estimate, (), estimate.proof),)
    assert not proof.full_plan


def test_custom_fusion_inherits_nested_numerical_producers():
    from structax.rules import fusion

    @fusion(lambda queries, identify: ())
    def grouped(a, queries):
        return ()

    assert not lean()._numerical(grouped)
    estimate = replace(grouped, guarantee="stochastic")
    nested = replace(grouped, producers=(replace(grouped, producers=(estimate,)),))
    assert lean()._numerical(nested)


@pytest.mark.parametrize("kind", ["pullback", "tangent"])
def test_chebyshev_differential_cannot_claim_the_forward_recurrence(kind):
    rule = next(r for r in default_rules if r.name == f"chebyshev_{kind}")
    recurrence = "Structax.SpectralExtra.chebyshev"
    assert rule.proof != recurrence
    citation = lean().Obligation(rule, rule.proof)
    assert citation.role == "delegation" and "Chebyshev" in citation.upstream
    opposite = "tangent" if kind == "pullback" else "pullback"
    other = next(r for r in default_rules if r.name == f"chebyshev_{opposite}")
    for theorem in (recurrence, other.proof):
        with pytest.raises(ValueError, match="differential"):
            lean().Obligation(replace(rule, proof=theorem), theorem)


@pytest.mark.parametrize(
    ("guarantee", "names"),
    [
        ("exact", ("diagonal_graph", "solve_cyclic_reduction")),
        ("exact", ("rational_by_solves", "metric_eigenvalues")),
        ("stochastic", ("shared_probes", "shared_lanczos")),
        ("numerical", ("shared_shifted_gmres", "shared_krylov")),
        ("numerical", ("iterative_kernel_solve", "iterative_constrained_solution")),
        ("numerical", ("shared_shifted_lanczos", "read_shifted_lanczos")),
        ("numerical", ("refinement_change", "refinement_pullback", "adi_pullback")),
        (
            "numerical",
            (
                "ritz_projector_basis",
                "ritz_basis",
                "ritz_evidence",
                "ritz_projector_query",
                "trace_ritz_product",
            ),
        ),
        (
            "numerical",
            tuple(
                f"{operation}_{kind}"
                for operation in (
                    "sketch_trace",
                    "sketch_diagonal",
                    "slq_quadrature",
                    "trace_log_slq",
                    "shifted_solve",
                    "arnoldi_function",
                    "lanczos_function",
                    "phi_action",
                    "inverse_graph",
                )
                for kind in ("pullback", "tangent")
            ),
        ),
    ],
)
def test_algorithm_guarantees(guarantee, names):
    rules = {r.name: r for r in default_rules}
    for name in names:
        assert rules[name].guarantee == guarantee, name
        assert lean()._numerical(rules[name]) == (guarantee != "exact"), name


def test_default_guarantees_cover_all_producers_and_preconditioners():
    for rule in default_rules:
        assert lean()._numerical(rule) == (rule.guarantee in ("numerical", "stochastic")), rule
    proposal = next(r for r in default_rules if r.kind == "preconditioner")
    assert lean()._numerical(replace(proposal, guarantee="exact"))


def test_custom_fusion_reports_the_method_selected_on_a_projection():
    original = next(r for r in default_rules if r.name == "shared_probes")
    custom = replace(original, name="pair", producers=(), guarantee="exact")
    rules = default_rules.without(original.name).extend(custom)
    a = stx.dense(jnp.eye(5))
    options = dict(method=stx.methods.Hutchinson(4), key=jax.random.key(7))
    plan = stx.plan((stx.trace(a, **options), stx.diagonal(a, **options)), rules=rules)
    (spec,) = lean().prove(plan).numerical_specs
    assert spec.rule is custom
    assert spec.methods == (stx.methods.Hutchinson,)


def test_reading_a_root_exposes_the_factorization_obligation():
    a = stx.diag(np.arange(1.0, 9.0), stx.positive_definite) + stx.low_rank(np.ones((8, 2)))
    query = stx.linalg.sqrt_factor(a, method=stx.methods.QRCholesky())
    proof = lean().prove(stx.plan(query, limits=stx.Limits(max_dense_entries=64)))
    read = next(o for o in proof.coverage.delegations if o.rule.name == "sqrt_factor_qr")
    assert read.role == "delegation"
    assert read.theorem == "Structax.SelectionLowRank.root_read"
    assert "A = S Sᴴ" in read.upstream and read.upstream in proof.source
    assert read not in proof.coverage.algebraic
    assert read not in proof.coverage.definitional


def test_a_differential_must_cite_its_own_query_domain():
    original = next(r for r in default_rules if r.name == "apply_pullback")
    assert lean().Obligation(original, original.proof).role == "identity"
    for theorem in ("Structax.Derivatives.logdet", "Matrix.mul_apply", "Structax.Updates.woodbury"):
        with pytest.raises(ValueError, match="differential"):
            lean().Obligation(replace(original, proof=theorem), theorem)


def test_methods_supply_defaults_and_producers_compose_with_exact_methods():
    from structax.rules import tangent

    def action(a, vector):
        return a.matvec(vector)

    forwarded = reduction(Apply, method=stx.methods.Method)(action)
    iterative = reduction(Apply, method=stx.methods.CG)(action)
    assert not lean()._numerical(forwarded)
    assert lean()._numerical(iterative)
    composed = tangent(Apply, method=stx.methods.QRCholesky, producers=(iterative,))(action)
    assert lean()._numerical(composed)
    assert lean()._numerical(replace(composed, guarantee="exact"))


def test_trace_from_diagonal_is_definitional():
    rule = next(r for r in default_rules if r.proof == "Structax.Closure.trace_from_diagonal")
    obligation = lean().Obligation(rule, rule.proof)
    assert obligation.role == "definitional"
    assert obligation.upstream is None


@pytest.mark.parametrize(("mode", "kind"), [("forward", "tangent"), ("reverse", "pullback")])
def test_ritz_differentials_report_the_numerical_sylvester_solve(mode, kind):
    from structax.interop.lean._provenance import _derivative_steps

    a = stx.dense(jnp.diag(jnp.array([1.0, 3.0])), stx.hermitian)
    p = stx.linalg.spectral_projector(
        a, rank=1, method=stx.methods.LOBPCG(), start=jnp.eye(2), separation=2.0
    )
    b = jnp.ones(2)
    queries = (p @ b, stx.trace(p @ a), stx.diagonal(p), stx.quadratic_form(p, b))
    names = (
        "ritz_projector",
        "trace_ritz_product",
        "ritz_projector_diagonal",
        "ritz_projector_quadratic_form",
    )
    plan = stx.plan(queries)
    proof = lean().prove(plan, derivative=mode)
    gaps = {g.root: g.reason for g in proof.gaps if g.derivative == mode}
    for i, (name, (goal, args)) in enumerate(zip(names, plan._assembled.graph.roots, strict=True)):
        rule = next(r for r in default_rules if r.name == f"{name}_{kind}")
        reason = f"{rule.name} has a numerical specification"
        assert rule.guarantee == "numerical"
        assert gaps[i] == reason
        assert all(o.rule is not rule for o in proof.obligations)
        with pytest.raises(stx.Unsupported, match=reason):
            tuple(_derivative_steps(plan, i, goal, args, mode, lean().theorems()))


@pytest.mark.parametrize(
    ("name", "extra", "premise"),
    [
        ("chebyshev_tangent", Apply, "Chebyshev"),
        ("trace_pullback", Norm, "rank"),
    ],
)
def test_multi_query_citations_retain_each_required_premise(name, extra, premise):
    original = next(r for r in default_rules if r.name == name)
    rule = replace(original, query=(*original.query_types, extra))
    citation = lean().Obligation(rule, rule.proof)
    assert citation.role == "delegation"
    assert premise in citation.upstream


def test_forward_power_identity_needs_a_delegated_differential():
    power = next(r for r in default_rules if r.name == "power_kronecker_tangent")
    assert lean().Obligation(power, power.proof).role == "delegation"
    tangent = next(r for r in default_rules if r.name == "apply_tangent")
    with pytest.raises(ValueError, match="differential"):
        lean().Obligation(replace(tangent, proof=power.proof), power.proof)


@pytest.mark.parametrize("kind", ["tangent", "pullback"])
def test_cyclic_trace_does_not_supply_the_projector_variation(kind):
    rule = next(r for r in default_rules if r.name == f"projected_product_trace_{kind}")
    citation = lean().Obligation(rule, rule.proof)
    assert citation.role == "delegation"
    assert "Structax.Derivatives.function" in citation.upstream


@pytest.mark.parametrize(("mode", "kind"), [("forward", "tangent"), ("reverse", "pullback")])
def test_out_of_tree_differential_without_a_reviewed_domain_is_a_gap(tmp_path, mode, kind):
    (tmp_path / "Structax").symlink_to(LEAN / "Structax", target_is_directory=True)
    original = next(r for r in default_rules if r.name == f"apply_{kind}")
    theorem = "Structax.Custom.action"
    (tmp_path / "Structax.lean").write_text(
        f"""import Structax.DiagonalDeriv
open ContinuousLinearMap
theorem {theorem} (d b : ℝ) :
    HasFDerivAt (fun p : ℝ × ℝ => p.1 * p.2)
      (d • snd ℝ ℝ ℝ + b • fst ℝ ℝ ℝ) (d, b) :=
  Structax.Diagonal.action_derivative d b
""",
        encoding="utf-8",
    )
    external = replace(original, proof=theorem)
    rules = default_rules.without(original.name).extend(external)
    query = stx.diag(jnp.array([1.0, 2.0])) @ jnp.ones(2)
    proof = lean().prove(stx.plan(query, rules=rules), lean_root=tmp_path, derivative=mode)
    (gap,) = proof.gaps
    assert gap.derivative == mode and theorem in gap.reason
    assert theorem not in proof.theorems
    assert not proof.full_plan and not proof.derivative.agreement
    assert proof.certificates[0].derivative_declaration is None


@pytest.mark.parametrize("name", ["adi_pullback", "network_apply_pullback"])
def test_action_pullbacks_require_the_adjoint_pairing(name):
    rule = next(r for r in default_rules if r.name == name)
    assert rule.proof == "Structax.Derivatives.apply_pullback"
    tangent = "Structax.Derivatives.apply"
    with pytest.raises(ValueError, match="differential"):
        lean().Obligation(replace(rule, proof=tangent), tangent)


@pytest.mark.parametrize("option", ["linter.unusedVariables", "warningAsError"])
def test_checked_source_cannot_mute_a_diagnostic(tmp_path, option, monkeypatch):
    from types import SimpleNamespace

    from structax.interop.lean import _checked

    monkeypatch.setattr(_checked, "_check", lambda *args: None)
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.array([3.0])), np.ones((1, 1)))
        checked = lean().check(stx.plan(query), lean_root=LEAN)
    assert "set_option" not in checked.source
    muted = checked.source + f"\nset_option {option} false\nexample : True := trivial\n"
    with pytest.raises(ValueError, match="warning policy"):
        check_lean(SimpleNamespace(source=muted), tmp_path / "Muted.lean")


@pytest.mark.parametrize("reverse_facts", [False, True])
def test_check_preserves_the_selected_fact_derivation(reverse_facts, monkeypatch):
    facts = (
        structural_facts.identity_is_positive_definite,
        structural_facts.positive_semidefinite_congruence,
        structural_facts.positive_definite_sum,
    )
    rules = default_rules
    if reverse_facts:
        facts = tuple(reversed(facts))
        rules = rules.without(*(fact.name for fact in facts)).extend(*facts)
    plan = congruence_plan(rules)
    assert tuple(rule for rule in plan.rules_used if rule.kind == "fact") == facts
    assert plan.rules_used[-3:] == facts
    legend = plan.explain().split("\nRules\n", 1)[1].splitlines()
    assert [line.split("  ")[0] for line in legend[: len(plan.rules_used)]] == [
        rule.name for rule in plan.rules_used
    ]
    assert all(fact.proof in lean().theorems() for fact in facts)
    assert "conjugate_gradients" in {rule.name for rule in plan.rules_used}

    def reject_inference(*args, **kwargs):
        pytest.fail("checking repeated fact inference")

    monkeypatch.setattr("structax.planner.report.infer", reject_inference)
    with pytest.raises(stx.Unsupported, match="No checker covers outputs"):
        lean().check(plan, lean_root=LEAN, require="exact")


@pytest.mark.parametrize("keyword", ["theorem", "lemma"])
def test_rule_lookup_is_local_to_the_selected_library(tmp_path, keyword):
    from structax.operators import Diagonal
    from structax.queries import Trace
    from structax.rules import ask

    name = "Structax.Algebra.traceDiagonal"

    @reduction(DiagonalEntries, proof=name)
    def read_diagonal(a: Diagonal):
        return a.values

    @reduction(Trace, proof=name)
    def sum_diagonal(a: Diagonal):
        return kernels.sum(ask(stx.diagonal(a)))

    (tmp_path / "Structax.lean").write_text("import Structax.Algebra\n")
    modules = tmp_path / "Structax"
    modules.mkdir()
    (modules / "Algebra.lean").write_text(
        "/- /- nested -/\ntheorem Structax.Example.inComment : True := trivial\n-/\n"
        f"{keyword} {name} : True := trivial\n"
    )
    outside = tmp_path / ".lake"
    outside.mkdir()
    (outside / "Dependency.lean").write_text("theorem Structax.Other.unrelated : True := trivial\n")
    installed = lean().theorems()
    assert "Structax.Closure.inv_diagonal" in installed
    assert installed == lean().theorems(lean_root=LEAN)
    assert lean().theorems(lean_root=tmp_path) == ({name} if keyword == "theorem" else set())
    with stx.use_backend("numpy"):
        plan = stx.plan(stx.trace(stx.diag(np.ones(2))), rules=Rules((sum_diagonal, read_diagonal)))
        assert plan.rules_used == (sum_diagonal, read_diagonal)
        assert {rule.proof for rule in plan.rules_used} == {name}
        with pytest.raises(stx.Unsupported, match="No checker covers outputs"):
            lean().check(plan, lean_root=tmp_path, require="exact")
    assert lean().theorems() == installed


def test_rule_citations_do_not_certify_a_fourier_program():
    from structax.families.toeplitz import block_circulant
    from structax.families.toeplitz.rules import square_blocks

    h = np.zeros((3, 2, 2))
    h[0] = [[5.0, 0.3], [0.3, 4.0]]
    h[1] = [[0.2, 0.1], [-0.1, 0.15]]
    h[2] = h[1].T
    with stx.use_backend("numpy"):
        a = block_circulant(h)
        plan = stx.plan(
            (stx.solve(a, np.ones(6)), stx.slogdet(a), stx.diagonal(stx.inv(a)), stx.eigvals(a)),
            limits=stx.Limits(max_dense_entries=0),
        )
        for rule in plan.rules_used:
            assert rule.law.domain is square_blocks
            assert rule.law.theorem == rule.proof
        assert (
            {rule.proof for rule in plan.rules_used}
            == {
                "Structax.BlockToeplitz.fourier_solve",
                "Structax.BlockToeplitz.fourier_det",
                "Structax.BlockToeplitz.fourier_inverse_diagonal",
                "Structax.BlockToeplitz.fourier_eigenvalues",
            }
            <= lean().theorems()
        )
        with pytest.raises(stx.Unsupported, match="No checker covers outputs"):
            lean().check(plan, lean_root=LEAN, require="exact")


def test_unsupported_trace_keeps_its_unitary_premise():
    from structax.queries import Trace

    @reduction(Trace, when=stx.properties.unitary, proof="Structax.Closure.trace_from_diagonal")
    def promised_trace(a: Dense):
        return kernels.sum(kernels.diagonal(a.matrix))

    with stx.use_backend("numpy"):
        query = stx.trace(stx.dense(np.eye(2), stx.properties.unitary))
        plan = stx.plan(query, rules=Rules((promised_trace,)))
        assert plan.relied_on == (("K", stx.properties.unitary),)
        with pytest.raises(stx.Unsupported, match="No checker covers outputs"):
            lean().check(plan, lean_root=LEAN, require="exact")


@pytest.mark.slow
def test_checked_action_does_not_certify_other_network_roots(lean_library):
    a, b, w = np.arange(6.0).reshape(2, 3), np.arange(3.0), np.arange(2.0)
    with stx.use_backend("numpy"):
        action = stx.apply(stx.dense(a), b)
        queries = {
            "apply": action,
            "network": {
                "product": stx.einsum("ij,j->i", a, b),
                "diagonal": stx.tensor_ops.TensorNetwork.from_diagonal(w),
            },
        }
        mixed = stx.plan(queries)
        (rewrite,) = mixed.rewrite_steps
        assert rewrite.rule is tensor_network_rewrites.expose_diagonal_wires
        assert rewrite.rule.proof == "Structax.Hypergraph.weighted_spider_fuse"
        checked = lean().check(stx.plan(action), lean_root=LEAN, require="exact")
        answer = mixed(queries)
        np.testing.assert_array_equal(checked.results(action).value, a @ b)
        np.testing.assert_array_equal(answer["apply"], a @ b)
        np.testing.assert_array_equal(answer["network"]["product"], a @ b)
        np.testing.assert_array_equal(answer["network"]["diagonal"], np.diag(w))
        with pytest.raises(stx.Unsupported, match="flat tuple"):
            lean().check(mixed, lean_root=LEAN, require="exact")
