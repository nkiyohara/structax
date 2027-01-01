"""Lean theorem references and checked program contracts."""

import ast
import json
import re
import subprocess
from dataclasses import replace
from pathlib import Path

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
from structax.operators import Dense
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
    result = check_lean(source, path)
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


def check_lean(source, path):
    if re.search(r"\bset_option\s+(?:linter\.|warningAsError\b)", source):
        raise ValueError("Generated proofs must preserve the checker warning policy")
    path.write_text(source, encoding="utf-8")
    return subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(path)],
        cwd=LEAN,
        capture_output=True,
        text=True,
        timeout=120,
    )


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
    result = check_lean(source, tmp_path / "Axioms.lean")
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
    result = check_lean(source, tmp_path / "NullProjector.lean")
    assert result.returncode == 0, result.stdout + result.stderr


def congruence_plan(rules=default_rules):
    x = stx.dense(jnp.arange(6.0).reshape((3, 2)))
    d = stx.diag(jnp.array([1.0, 2.0]), stx.positive_semidefinite)
    matrix = x @ d @ x.H + stx.identity(3)
    return stx.plan(
        stx.solve(matrix, jnp.ones(3), method=stx.methods.CG(preconditioner=None)),
        limits=stx.Limits(max_dense_entries=0),
        rules=rules,
    )


def test_applying_a_product_to_a_column_uses_the_product_theorem():
    assert apply_product_column.proof == apply_product.proof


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
    return check_lean(prelude + "\n".join(goals), path)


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
    assert all(o.role == "definitional" for o in obligations)
    assert all(o.upstream is None for o in obligations)
    assert not transport.difference(lean().theorems())
    # ic0_entry documents a numerical proposal without a rule citation.
    assert {o.theorem for o in obligations} == transport - {"Structax.RandNLA.ic0_entry"}


def test_documentation_comments_are_not_rule_or_kernel_references(tmp_path):
    theorem = "Structax.Algebra.matrix_cut_property"
    (tmp_path / "model.py").write_text(f"# {theorem}\n")
    assert not _source_theorem_citations(tmp_path, {theorem})


@pytest.mark.parametrize("mutation", ["threshold", "value", "premise", "fallback"])
def test_a_guarded_divisor_needs_the_original_nonzero_entry(mutation, monkeypatch):
    from structax.generic.closure_apply import solve_diagonal
    from structax.interop.lean import _checked
    from structax.ir import guard, require

    def changed(a, vector):
        divisor = vector[:, 0] if mutation == "premise" else a.operand.values
        valid = kernels.isfinite(divisor) & kernels.ne(divisor, 1 if mutation == "threshold" else 0)
        selected = vector[:, 0] if mutation == "value" else divisor
        safe = kernels.where(valid, selected, 2 if mutation == "fallback" else 1)
        return guard(vector / safe[:, None], require(kernels.all(valid)))

    rules = default_rules.without(solve_diagonal.name).extend(replace(solve_diagonal, body=changed))
    monkeypatch.setattr(
        _checked, "_check", lambda *args: pytest.fail("invalid divisor reached Lean")
    )
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.array([2.0, 4.0])), np.ones((2, 1)))
        plan = stx.plan(query, rules=rules)
        assert plan.rules_used[0].body is changed
        assert plan.rules_used[0].proof == solve_diagonal.proof
        with pytest.raises(stx.Unsupported, match="No checked row semantics for where"):
            lean().check(plan, lean_root=LEAN)


@pytest.mark.parametrize("flip_mask,flip_test", [(False, True), (True, False), (True, True)])
def test_guarded_divisor_accepts_commutative_reorderings(flip_mask, flip_test, lean_library):
    from structax.generic.closure_apply import solve_diagonal
    from structax.ir import guard, require
    from structax.ir.trace import checked_input

    def changed(a, vector):
        d = a.operand.values
        finite = kernels.isfinite(d)
        nonzero = kernels.ne(0, d) if flip_test else kernels.ne(d, 0)
        valid = nonzero & finite if flip_mask else finite & nonzero
        return guard(vector / checked_input(d, valid)[:, None], require(kernels.all(valid)))

    rules = default_rules.without(solve_diagonal.name).extend(replace(solve_diagonal, body=changed))
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.array([2.0, 4.0])), np.ones((2, 1)))
        plan = stx.plan(query, rules=rules)
        checked = lean().check(plan, lean_root=LEAN)
        assert checked.guarantees == (lean().Guarantee.BOUND,)
        np.testing.assert_array_equal(checked.results(query).value, [[0.5], [0.25]])


def test_stochastic_rule_without_a_method_is_numerical():
    @reduction(DiagonalEntries, guarantee="stochastic", proof="Matrix.diag_apply")
    def estimate(a: Dense):
        return kernels.diagonal(a.matrix)

    plan = stx.plan(stx.diagonal(stx.dense(np.eye(2))), rules=Rules((estimate,)))
    assert plan.rules_used == (estimate,)
    assert estimate.method is None
    assert lean()._numerical(estimate)
    with pytest.raises(stx.Unsupported, match="No checker covers outputs"):
        lean().check(plan, lean_root=LEAN, require="exact")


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


def test_reading_a_root_exposes_the_factorization_obligation():
    a = stx.diag(np.arange(1.0, 9.0), stx.positive_definite) + stx.low_rank(np.ones((8, 2)))
    query = stx.linalg.sqrt_factor(a, method=stx.methods.QRCholesky())
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=64))
    citations = {r.name: lean().Obligation(r, r.proof) for r in plan.rules_used}
    read = citations["sqrt_factor_qr"]
    assert read.role == "delegation"
    assert read.theorem == "Structax.SelectionLowRank.root_read"
    assert read.upstream == "the supplied factor S satisfies A = S Sᴴ"
    assert read.theorem in lean().theorems()
    producer = citations["qr_lowrank_sqrt_factor"]
    assert producer.theorem == "Structax.WhiteningQR.stacked_qr"
    assert producer.role == "identity"
    with pytest.raises(stx.Unsupported, match="No checker covers outputs"):
        lean().check(plan, lean_root=LEAN, require="exact")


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


@pytest.mark.parametrize("name", ["adi_pullback", "network_apply_pullback"])
def test_action_pullbacks_require_the_adjoint_pairing(name):
    rule = next(r for r in default_rules if r.name == name)
    assert rule.proof == "Structax.Derivatives.apply_pullback"
    tangent = "Structax.Derivatives.apply"
    with pytest.raises(ValueError, match="differential"):
        lean().Obligation(replace(rule, proof=tangent), tangent)


@pytest.mark.parametrize("option", ["linter.unusedVariables", "warningAsError"])
def test_checked_source_cannot_mute_a_diagnostic(tmp_path, option, monkeypatch):

    from structax.interop.lean import _checked

    monkeypatch.setattr(_checked, "_check", lambda *args: None)
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.array([3.0])), np.ones((1, 1)))
        checked = lean().check(stx.plan(query), lean_root=LEAN)
    assert "set_option" not in checked.source
    muted = checked.source + f"\nset_option {option} false\nexample : True := trivial\n"
    with pytest.raises(ValueError, match="warning policy"):
        check_lean(muted, tmp_path / "Muted.lean")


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
