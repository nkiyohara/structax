"""Require successful pytest reports for cases that can disappear during selection."""

import argparse
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

SSA = "tests.architecture.test_ssa_interpretation"
TYPED_IR = "tests.architecture.test_typed_ir"
WOODBURY = "tests.architecture.test_woodbury_ir"
DIAGONAL_DERIVATIVE = "tests.interop.test_diagonal_derivative_proof"
SELECTED = "tests.interop.test_verified_woodbury"
CERTIFIED = "tests.interop.test_woodbury_certificates"
PENCIL = "tests.interop.test_verified_kronecker_pencil"
MIXED = "tests.interop.test_verified_mixed_plans"
BLOCK = "tests.architecture.test_block_factorization_ir"
MBRIDGE = "tests.architecture.test_mbridge_diagonal_ir"
LEAN = "tests.architecture.test_lean"
UNIFIED = "tests.architecture.test_lean_check"
BOUNDARIES = "tests.architecture.test_lean_boundaries"
EVIDENCE = "tests.architecture.test_verification_evidence"
VERIFIED = "tests.architecture.test_verified_planning"
CHECKED = "tests.architecture.test_checked_solve"
BOUNDS = "tests.architecture.test_error_bounds"
DYADIC = "tests.interop.test_dyadic_checker"
DEFINITE = "tests.interop.test_shifted_cholesky_certificates"
PRODUCTS = "tests.architecture.test_product_bounds"
OPERATORS = "tests.architecture.test_operator_laws"
EXTENSIONS = "tests.architecture.test_out_of_tree_extensions"
PUBLIC = "tests.architecture.test_public_api"
JOINT = "tests.planner.test_joint_planning"
CAPTURE = "tests.backends.test_torch_compile_contracts"
RECIPES = "tests.backends.test_nn_recipes"
PYTREES = "tests.backends.test_pytree_vmap"


def public_cases(adapter):
    return {
        (PUBLIC, f"test_each_public_namespace_lists_exactly_its_curated_names[interop.{adapter}]"),
        (PUBLIC, f"test_every_public_name_resolves[interop.{adapter}]"),
        (PUBLIC, f"test_no_submodule_shares_a_name_with_its_package_attribute[{adapter}]"),
    }


# This minimum is independent of the pytest collection and the installed packages.
REQUIRED = {
    "extensions": {
        (OPERATORS, "test_minimal_non_self_adjoint_operator"),
        (OPERATORS, "test_conditional_solve_bounds_keep_column_failures"),
        (EXTENSIONS, "test_external_update_and_original_residual"),
        (EXTENSIONS, "test_external_joint_solve_and_selection[integrated]"),
        (EXTENSIONS, "test_external_joint_solve_and_selection[generic]"),
    },
    "rules": {
        ("tests.rules.test_fuzz", f"{name}[{seed}]")
        for name in (
            "test_every_answer_is_right_or_refused",
            "test_structured_queries_match_dense_references",
        )
        for seed in range(6)
    },
    "torch": {
        *public_cases("torch"),
        (JOINT, "test_traced_builder_tracks_aliases_and_many_to_one_edges[torch]"),
        *(
            (
                JOINT,
                f"test_scaled_solve_prices_theta_and_differentiates_both_inputs[torch-{compiled}]",
            )
            for compiled in (False, True)
        ),
        *(
            (
                JOINT,
                f"test_public_joint_product_keeps_unselected_matrix_gradients[torch-{compiled}-{tensor}]",
            )
            for compiled in (False, True)
            for tensor in (False, True)
        ),
        (PUBLIC, "test_backends_keep_one_pytree_layout_per_backend"),
        ("tests.core.test_backend_registration_contracts", "test_registered_lifecycle[torch]"),
        (CAPTURE, "test_independent_plan_compilation_budgets_are_enforced"),
        (
            "tests.core.test_pairwise_contracts",
            "test_torch_fullgraph_many_compute_functions_and_bound_methods",
        ),
        (CAPTURE, "test_parallel_compilation_of_one_builder_keeps_inputs_separate"),
        (CAPTURE, "test_argnums_excludes_the_bound_receiver_in_eager_and_compiled_calls"),
        (CAPTURE, "test_compiled_builder_rejects_untracked_or_cyclic_state_before_execution"),
        *(
            (CAPTURE, f"{name}[{compiler}]")
            for name in (
                "test_one_compiled_caller_switches_plans_with_the_same_signature",
                "test_each_compilation_owns_its_opaque_inputs",
                "test_compiled_builder_reads_changed_fields_inside_plain_records",
                "test_compiled_builder_reads_device_dtype_and_post_init_tensors",
                "test_compiled_builder_tracks_operator_literals_and_shared_storage",
                "test_compiled_joint_builder_reads_current_defaults",
            )
            for compiler in ("eager", "aot_eager")
        ),
        *(
            (DEFINITE, f"test_a_processor_that_flushes_changes_no_verdict[{kind}-{dtype}]")
            for kind in ("dense", "banded")
            for dtype in ("float32", "float64")
        ),
        (PYTREES, "test_registry_order_preserves_mapping_keys_and_independent_slots"),
        (PYTREES, "test_static_fields_stay_out_of_children_and_literal_keys_are_exact[torch]"),
        (PYTREES, "test_registry_translation_rejects_a_missing_foreign_node"),
        *(
            (PYTREES, f"test_shared_slots_survive_cross_registry_placeholder_roundtrips[{source}]")
            for source in ("jax", "torch")
        ),
        *(
            (
                "tests.architecture.test_kernel_tables",
                f"test_kernel_inventory_is_order_independent[torch-{first}]",
            )
            for first in (False, True)
        ),
        *(
            (
                "tests.architecture.test_out_of_tree_extensions",
                f"test_isolation_after_import_and_compilation[{order}-torch]",
            )
            for order in ("base-first", "extension-first")
        ),
    },
    "integrations": {
        (RECIPES, "test_flax_layer"),
        (RECIPES, "test_equinox_layer"),
        (RECIPES, "test_torch_layer[eager]"),
        (RECIPES, "test_torch_layer[fullgraph]"),
        (RECIPES, "test_kfac_ema[jax]"),
        (RECIPES, "test_kfac_ema[torch]"),
        (RECIPES, "test_kfac_ema[fullgraph]"),
        *public_cases("equinox"),
        *public_cases("flax"),
        *public_cases("lineax"),
        (PUBLIC, "test_every_public_name_resolves[interop]"),
        (
            "tests.backends.test_flax_interop",
            "test_space_round_trips_selected_state_and_complete_model",
        ),
    },
    "lean": {
        (DIAGONAL_DERIVATIVE, "test_audit_records_actual_inputs[forward]"),
        (DIAGONAL_DERIVATIVE, "test_audit_records_actual_inputs[reverse]"),
        (DIAGONAL_DERIVATIVE, "test_diagonal_derivative_rejects_wrong_tangent"),
        *(
            (SELECTED, f"test_default_request_is_refused_before_any_search[{order}]")
            for order in ("solve-logdet", "logdet-solve", "solve")
        ),
        (SELECTED, "test_every_contract_explains_an_unsupported_query"),
        (SELECTED, "test_selection_exhausts_the_default_library"),
        (SELECTED, "test_attempt_limit_counts_programs"),
        (SELECTED, "test_attempts_are_shared_only_between_the_same_programs"),
        *(
            (
                SELECTED,
                f"test_equal_literals_of_one_floating_dtype_are_the_same_constant[{dtype}-{rank}]",
            )
            for dtype in ("float32", "float64")
            for rank in (1, 4)
        ),
        (SELECTED, "test_literals_that_store_different_bits_stay_distinct"),
        (SELECTED, "test_costs_are_reported_apart"),
        (SELECTED, "test_both_objectives_obey_the_same_limits"),
        *(
            (SELECTED, f"test_each_failure_keeps_its_own_outcome[{case}]")
            for case in (
                "missing-unavailable-checker_unavailable",
                "silent-unavailable-checker_unavailable",
                "crashed-unavailable-checker_unavailable",
                "deadline-timeout-timeout",
                "resources-timeout-timeout",
                "kernel-timeout-timeout",
                "refused-rejected-exhausted",
                "untranslated-unsupported-exhausted",
            )
        ),
        (SELECTED, "test_a_confirming_process_is_the_positive_control"),
        (SELECTED, "test_disabled_verifier_issues_nothing"),
        (SELECTED, "test_only_lean_stops_a_cheaper_wrong_program"),
        (SELECTED, "test_timeout_on_a_cheaper_program_leaves_optimality_open"),
        (SELECTED, "test_a_subset_of_outputs_still_needs_the_whole_program"),
        (SELECTED, "test_ordinary_run_needs_no_lean"),
        *(
            (SELECTED, f"test_selection_matches_individually_checked_pairs[{objective}]")
            for objective in ("forward", "joint")
        ),
        (SELECTED, "test_checked_solve_cannot_certify_the_determinant"),
        (SELECTED, "test_no_verified_pair_is_an_explicit_refusal"),
        (SELECTED, "test_fused_outputs_keep_their_own_statuses"),
        (SELECTED, "test_valid_and_failed_columns_share_one_selected_run"),
        (SELECTED, "test_reload_rechecks_the_selected_program_and_false_claims"),
        (SELECTED, "test_selection_stays_apart_from_export_and_preselected_checks"),
        (SELECTED, "test_resource_limit_inside_lean_is_no_verdict"),
        (SELECTED, "test_verified_woodbury_example"),
        *(
            (CERTIFIED, f"test_lean_accepts_the_bound_of_the_selected_program[{transposed}]")
            for transposed in (False, True)
        ),
        (CERTIFIED, "test_lean_rejects_a_bound_without_the_gram"),
        (CERTIFIED, "test_the_documented_example_has_a_bound"),
        (CERTIFIED, "test_the_core_residual_does_not_stand_in_for_the_original"),
        (CERTIFIED, "test_the_updated_matrix_is_never_formed"),
        *(
            (CERTIFIED, f"test_a_diagonal_that_is_not_positive_certifies_nothing[{entry}]")
            for entry in (0.0, -0.5)
        ),
        *(
            (CERTIFIED, f"test_a_corrupted_column_is_caught_alone_despite_a_success_flag[{value}]")
            for value in (0.001, "inf", "nan")
        ),
        (PUBLIC, "test_lean_interop_declares_all"),
        (PUBLIC, "test_reject_unreviewed_lean_checker"),
        (BOUNDARIES, "test_execution_semantics"),
        (BOUNDARIES, "test_frozen_diff_rejects_one_line"),
        (BOUNDARIES, "test_shared_lowering"),
        (BOUNDARIES, "test_reviewed_emission_paths"),
        (BOUNDARIES, "test_certificate_separation"),
        (WOODBURY, "test_exchanged_failure_codes"),
        (EVIDENCE, "test_guarantee_axes"),
        (EVIDENCE, "test_guarantee_reporting"),
        (EVIDENCE, "test_per_output_evidence"),
        (EVIDENCE, "test_export_requires_one_declaration_per_root"),
        (EVIDENCE, "test_export_requires_theorem"),
        (EVIDENCE, "test_reversed_query_order"),
        (EVIDENCE, "test_validate_root_metadata"),
        (EVIDENCE, "test_diagonal_evidence_is_scoped_to_its_root"),
        (EVIDENCE, "test_require_measured_baseline"),
        *(
            (EVIDENCE, f"test_refuse_altered_evidence[{mutation}]")
            for mutation in (
                "missing",
                "duplicate",
                "reuse",
                "swap",
                "aggregate",
                "binding",
                "column",
                "bound",
                "assumption",
                "markdown",
            )
        ),
        (WOODBURY, "test_changed_residual_failure_code_is_rejected"),
        (WOODBURY, "test_lu_does_not_infer_positive_definiteness_from_determinant_sign"),
        *(
            (WOODBURY, f"test_pair_rebinds_factors_and_checks_aliases[{route}]")
            for route in ("lu", "cholesky")
        ),
        (WOODBURY, "test_joint_gram_example_and_independent_failures"),
        (WOODBURY, "test_joint_lu_parity_reversed_after_reload"),
        (WOODBURY, "test_lean_rejects_joint_arithmetic_and_status_mutations"),
        (WOODBURY, "test_logdet_requires_no_successful_solve"),
        *(
            (WOODBURY, f"test_malformed_pair_cannot_reach_checker[{fault}]")
            for fault in (
                "coefficient",
                "factor",
                "permutation",
                "sign_threshold",
                "safe_log",
                "positive_base",
                "finite_log",
                "finite_guard",
                "forward",
                "substitution",
                "pivot_axis",
                "adjoint",
            )
        ),
        (WOODBURY, "test_pivoted_example_and_column_failures"),
        (WOODBURY, "test_shared_transpose_after_reload"),
        (WOODBURY, "test_lean_refuses_well_typed_woodbury_mutations"),
        (WOODBURY, "test_kernel_contracts_imply_the_original_column_equation"),
        *(
            (WOODBURY, f"test_malformed_solve_cannot_reach_checker[{fault}]")
            for fault in (
                "permutation",
                "triangular",
                "diagonal",
                "diagnostic",
                "threshold",
                "sentinel",
                "finite",
                "pivot",
                "residual_input",
                "recomputed",
                "columns",
            )
        ),
        *(
            (BLOCK, f"test_lowering_names_the_eliminated_block[{case}]")
            for case in ("4-2-Lower", "3-3-Upper", "2-2-Upper")
        ),
        *(
            (BLOCK, f"test_block_solve_shares_two_factorizations[{case}]")
            for case in ("4-2", "3-3")
        ),
        (BLOCK, "test_lean_refuses_well_typed_block_mutations"),
        (BLOCK, "test_kernel_equations_imply_the_original_block_equation"),
        *(
            (BLOCK, f"test_woodbury_consumes_the_shared_factorization[{case}]")
            for case in ("solve", "pair")
        ),
        *(
            (BLOCK, f"test_malformed_block_solve_cannot_reach_checker[{fault}]")
            for fault in (
                "all_axis_float",
                "axis_bool",
                "axis_float",
                "eye_size",
                "max_axis_bool",
                "max_axis_float",
                "predicate_dtype",
                "guard_status",
                "recomputed",
                "record_status",
                "record_value",
                "slice_float",
                "stale",
                "swapped_factor",
                "wrong_rows",
                "zeros_shape",
            )
        ),
        *(
            (UNIFIED, name)
            for kind in (
                "diagonal",
                "diagonal pair",
                "actions",
                "update",
                "update pair",
                "block",
                "pencil",
                "pencil solve",
            )
            for name in (
                f"test_a_status_literal_keeps_its_type[{kind}-float]",
                f"test_a_status_literal_keeps_its_type[{kind}-bool]",
                f"test_an_instruction_without_a_result_is_refused[{kind}]",
            )
        ),
        *(
            (PENCIL, f"test_product_agrees_with_a_dense_reference[{name}]")
            for name in ("rectangular", "vector", "equal", "complex")
        ),
        *(
            (PENCIL, f"{test}[{name}]")
            for test in (
                "test_solve_agrees_with_a_dense_reference",
                "test_checked_solve_of_a_definite_pencil",
            )
            for name in ("unequal", "equal")
        ),
        *(
            (PENCIL, f"test_lean_accepts_other_products[{name}]")
            for name in ("vector", "equal", "complex")
        ),
        *(
            (PENCIL, f"test_lean_rejects_each_mutation_for_its_own_reason[{kind}]")
            for kind in ("product", "solve")
        ),
        *(
            (PENCIL, f"test_check_reports_the_failed_decision[{decision}]")
            for decision in ("casts", "arithmetic", "gates")
        ),
        *(
            (PENCIL, f"test_a_broken_kernel_chain_is_refused_before_lean[{name}]")
            for name in ("kernel_operand", "missing_guard")
        ),
        *(
            (PENCIL, f"test_static_arguments_of_another_type_are_refused[{kind}-{name}]")
            for kind in ("product", "solve")
            for name in (
                "float_axis",
                "bool_axis",
                "float_status",
                "bool_status",
                "complex_weight",
            )
        ),
        (PENCIL, "test_static_arguments_of_another_type_are_refused[product-float_shape]"),
        *(
            (PENCIL, f"test_leftover_instructions_are_refused[{name}-{kind}]")
            for name in (
                "reshape",
                "valid_reshape",
                "moveaxis",
                "transpose",
                "matmul",
                "constant",
                "no_result",
            )
            for kind in ("product", "solve")
        ),
        (PENCIL, "test_equal_axes_share_one_factorization"),
        (PENCIL, "test_neither_contract_has_a_bound"),
        (PENCIL, "test_lean_rejects_missing_premises_and_substituted_outputs"),
        (PENCIL, "test_coordinated_change_fails_the_independent_statement"),
        (PENCIL, "test_views_agree_with_numpy_moves"),
        (PENCIL, "test_casts_are_satisfiable_for_every_input"),
        (PENCIL, "test_checked_product_of_rectangular_factors"),
        (PENCIL, "test_selection_prices_and_proves_a_factored_plan"),
        *(
            (MIXED, f"{test}[{order}-{name}]")
            for test in (
                "test_both_outputs_agree_with_a_dense_reference",
                "test_bounds_enclose_the_exact_errors",
            )
            for order in ("contraction_first", "solve_first")
            for name in ("rectangular", "equal", "uneven", "single")
        ),
        *(
            (MIXED, f"test_other_combinations_are_refused_before_lean[{name}]")
            for name in (
                "contraction alone",
                "solve alone",
                "three outputs",
                "two contractions",
                "two solves",
                "other operand",
                "other factor",
                "blocks exchanged",
                "diagonal blocks",
                "promised block",
                "transposed factor",
                "vector operand",
                "complex operand",
                "stored right-hand side",
            )
        ),
        *(
            (MIXED, f"test_failed_kernel_leaves_the_contraction_bounded[{name}]")
            for name in ("diagonal", "block")
        ),
        *(
            (MIXED, f"test_static_arguments_of_another_type_are_refused[{name}]")
            for name in (
                "float_row",
                "bool_row",
                "float_axis",
                "bool_axis",
                "float_status",
                "bool_status",
                "bool_stack",
                "integer_flag",
                "float_code",
                "bool_exchange",
            )
        ),
        *(
            (MIXED, f"test_changed_reductions_and_registers_are_refused_before_lean[{name}]")
            for name in (
                "incompatible_zeros",
                "input_as_status",
                "input_as_prior",
                "input_as_region",
                "finite_test_over_columns",
                "pivot_scale_over_rows",
                "substituted_rows",
                "recomputed_register",
            )
        ),
        *(
            (MIXED, f"test_leftover_instructions_are_refused[{name}]")
            for name in (
                "reshape",
                "moveaxis",
                "matmul",
                "region",
                "constant",
                "zeros",
                "check",
                "no_result",
            )
        ),
        *(
            (MIXED, f"test_check_reports_the_failed_decision[{decision}]")
            for decision in ("casts", "arithmetic", "gates")
        ),
        *(
            (MIXED, f"test_checked_outputs_are_bounded[{name}]")
            for name in ("rectangular", "equal", "uneven", "single")
        ),
        *(
            (MIXED, f"test_selection_requires_a_bound_for_both_outputs[{order}]")
            for order in ("contraction_first", "solve_first")
        ),
        *(
            (MIXED, f"{test}[{dtype}]")
            for test in (
                "test_flushed_operand_has_a_nonzero_error_in_both_outputs",
                "test_flushed_diagonal_keeps_its_exact_stability",
            )
            for dtype in ("float32", "float64")
        ),
        (MIXED, "test_one_register_feeds_both_outputs"),
        (MIXED, "test_fresh_data_gives_fresh_results_and_bounds"),
        (MIXED, "test_stale_witness_is_refused"),
        (MIXED, "test_substituted_program_is_refused_at_run_time"),
        (MIXED, "test_missing_stability_premise_withholds_only_that_bound"),
        (MIXED, "test_failed_column_fails_alone_in_both_outputs"),
        (MIXED, "test_intermediate_evidence_never_certifies_the_solve"),
        (MIXED, "test_lean_rejects_each_mutation_for_its_own_reason"),
        (MIXED, "test_lean_rejects_missing_premises_and_substituted_outputs"),
        (MIXED, "test_coordinated_change_fails_the_independent_statement"),
        (MIXED, "test_premises_are_satisfiable_and_theorems_use_standard_axioms"),
        (MBRIDGE, "test_pinned_definitions_survive_the_shared_lowering"),
        (MBRIDGE, "test_each_output_derives_its_specification_through_both_paths"),
        (MBRIDGE, "test_bound_export_requires_the_bridge_theorem"),
        (MBRIDGE, "test_woodbury_sites_share_strict_static_matching"),
        (MBRIDGE, "test_ir_diagonal_solve_composes_with_the_rational_check"),
        (MBRIDGE, "test_checked_plan_derives_both_specifications"),
        (MBRIDGE, "test_swapped_product_observations_are_rejected"),
        *(
            (MBRIDGE, f"test_malformed_diagonal_status_cannot_reach_lean[{kind}]")
            for kind in (
                "otherwise_float",
                "otherwise_numpy",
                "zero_bool",
                "zero_float",
                "mask_zero_bool",
                "axis_float",
                "tolerance_numpy",
                "initial_int",
                "swapped_residual",
                "swapped_finite",
                "divisor_guard",
                "disconnected_status",
            )
        ),
        *(
            (MBRIDGE, f"test_lean_refuses_ir_diagonal_mutations[{fault}]")
            for fault in (
                "unsolved",
                "swapped_rhs",
                "status_register",
                "failure_code",
                "zero_divisor",
            )
        ),
        *(
            (MBRIDGE, f"test_bridge_cannot_derive_another_specification[{path}]")
            for path in ("product", "solve", "solve_without_kernel")
        ),
        (MBRIDGE, "test_bridges_route_through_shared_execution"),
        *(
            (MBRIDGE, f"test_loose_static_arguments_cannot_reach_lean[{kind}-{path}]")
            for kind in ("sentinel_dtype", "divisor_zero", "where_axis", "div_static")
            for path in ("solve", "product")
        ),
        *(
            (MBRIDGE, f"test_product_identity_slice_needs_exact_bounds[{stop}]")
            for stop in ("fraction", "float", "bool")
        ),
        (UNIFIED, "test_bound_is_the_default_of_both_entry_points"),
        (UNIFIED, "test_one_output_without_a_bound_refuses_the_whole_request"),
        (UNIFIED, "test_failed_column_gets_no_bound"),
        (UNIFIED, "test_unmet_promise_is_reported_where_it_is_used"),
        (UNIFIED, "test_earlier_entry_points_never_switch_to_another_checker"),
        (UNIFIED, "test_program_is_a_copy_of_the_bound_one"),
        (UNIFIED, "test_selected_outputs_are_part_of_the_binding"),
        (UNIFIED, "test_enclosure_keeps_values_apart_from_the_threshold"),
        (UNIFIED, "test_bounds_state_each_quantity_once"),
        (UNIFIED, "test_lean_rejects_a_wrong_program_in_the_unified_check"),
        (UNIFIED, "test_unified_check_example"),
        *(
            (UNIFIED, f"test_diagnostic_evidence_satisfies_no_requirement[{require}]")
            for require in ("bound", "exact")
        ),
        *(
            (UNIFIED, f"test_default_request_never_settles_for_exact_agreement[{kind}]")
            for kind in ("actions", "update", "update pair", "block", "pencil", "pencil solve")
        ),
        *(
            (UNIFIED, f"{name}[{kind}]")
            for name in (
                "test_one_call_covers_every_kind_of_query",
                "test_scope_is_always_displayed",
                "test_earlier_entry_points_delegate_with_their_guarantees",
            )
            for kind in ("diagonal", "diagonal pair", "actions", "update", "update pair", "block")
        ),
        *(
            (UNIFIED, f"{name}[{kind}]")
            for name in (
                "test_one_call_covers_every_kind_of_query",
                "test_scope_is_always_displayed",
            )
            for kind in ("pencil", "pencil solve", "tensor and solve")
        ),
        *(
            (UNIFIED, f"test_lean_accepts_the_unified_check[{kind}]")
            for kind in ("diagonal pair", "actions")
        ),
        (TYPED_IR, "test_dense_action_example"),
        (TYPED_IR, "test_reloaded_shared_program_preserves_column_failures"),
        (TYPED_IR, "test_complex_orientation_and_rounded_weight"),
        (TYPED_IR, "test_symbolic_size_needs_no_coordinate_expansion"),
        (TYPED_IR, "test_lean_decides_false_on_modified_final_programs"),
        (TYPED_IR, "test_wrong_output_order_cannot_issue_an_executable"),
        (TYPED_IR, "test_consume_agreement_as_matrix_and_column_equalities"),
        (TYPED_IR, "test_out_of_scope_and_wrong_rank_cannot_elaborate"),
        (TYPED_IR, "test_unsupported_input_contracts_have_no_fallback"),
        *(
            (TYPED_IR, f"test_malformed_boundary_is_rejected_before_lean[{mutation}]")
            for mutation in ("column", "nan", "guard", "constant", "dtype", "scope")
        ),
        (LEAN, "test_unused_premise_is_an_error"),
        (LEAN, "test_caller_supplies_the_singleton_solve_condition"),
        *(
            (LEAN, f"test_generated_proofs_cannot_mute_a_diagnostic[{option}]")
            for option in ("linter.unusedVariables", "warningAsError")
        ),
        *(
            (LEAN, f"test_factoring_past_an_unrelated_summand[{product}]")
            for product in ("matmul", "kronecker")
        ),
        (SSA, "test_compiled_renderings_agree_with_the_index_equation"),
        (SSA, "test_renderers_use_shared_decoder"),
        (SSA, "test_symbolic_ignored_axes_after_a_multiaxis_reduction"),
        (SSA, "test_literal_uses_recorded_float32_bits_and_no_entries_of_like"),
        (SSA, "test_finite_literal_that_overflows_its_storage_is_rejected"),
        (PRODUCTS, "test_product_example"),
        (PRODUCTS, "test_surrogate_residual_cannot_certify_the_original_solve"),
        (PRODUCTS, "test_mixed_outputs_share_observations_but_keep_every_edge"),
        (PRODUCTS, "test_cheaper_product_missing_a_factor_is_rejected"),
        (PRODUCTS, "test_missing_or_changed_observations_cannot_pass"),
        (PRODUCTS, "test_product_gaps_and_correlated_probes_stay_explicit"),
        *(
            (PRODUCTS, f"test_product_of_two_rounded_values_after_reload[{dtype}]")
            for dtype in ("float32", "float64")
        ),
        *(
            (PRODUCTS, f"test_lean_requires_original_product_and_observation_sites[{part}]")
            for part in ("operand", "witness", "premise")
        ),
        *(
            (PRODUCTS, f"test_unbound_product_is_refused_before_lean[{part}]")
            for part in ("slice", "mask", "finite", "unit")
        ),
        (BOUNDS, "test_bound_coverage_records_emission_and_per_root_gaps"),
        (BOUNDS, "test_solve_and_product_implications"),
        (BOUNDS, "test_error_algebra_examples"),
        (BOUNDS, "test_error_algebra_rejects_exchanged_or_missing_premises"),
        (BOUNDS, "test_error_algebra_uses_only_standard_axioms"),
        (BOUNDS, "test_shared_bounds_require_identical_operands_and_output"),
        (BOUNDS, "test_diagonal_product_keeps_multiplicity_in_the_original_system"),
        *(
            (BOUNDS, f"{test}[{dtype}]")
            for test in (
                "test_returned_bits_bound_the_actual_error_after_reload",
                "test_stored_words_give_exact_values_in_either_mode",
                "test_flushed_diagonal_solve_has_no_false_zero_residual",
            )
            for dtype in ("float32", "float64")
        ),
        *(
            (BOUNDS, f"test_lean_rejects_broken_term_or_implication[{case}]")
            for case in ("broadcast", "premise", "implication", "index")
        ),
        *(
            (BOUNDS, f"test_query_factors_and_guards_are_bound_independently[{case}]")
            for case in ("multiplicity", "guard", "order")
        ),
        *(
            (DYADIC, f"test_the_kernel_{case}[{kind}]")
            for case in ("replays_an_instance", "rejects_a_bound_one_unit_too_tight")
            for kind in ("residual", "diagonal_solve", "shifted_cholesky", "cholesky_solve")
        ),
        *(
            (DYADIC, f"test_only_a_kernel_proof_of_the_statement_is_accepted[{case}]")
            for case in ("native", "sorry", "statement", "operand", "infinity")
        ),
        (DYADIC, "test_the_kernel_replays_single_precision_and_subnormals"),
        (DYADIC, "test_decoding_and_soundness_examples"),
        (DYADIC, "test_the_dyadic_theorems_use_only_standard_axioms"),
        *(
            (DEFINITE, f"{test}[{kind}]")
            for kind in ("dense", "banded")
            for test in (
                "test_a_failed_column_is_not_upgraded_and_does_not_spread",
                "test_a_kernel_cannot_change_what_its_answer_is_compared_with",
                "test_a_success_flag_cannot_exchange_columns",
                "test_an_exact_answer_has_a_zero_error",
                "test_an_overstated_shift_never_raises_the_margin",
                "test_lean_accepts_the_bound_of_the_selected_program",
                "test_a_text_subclass_cannot_name_the_contract",
                "test_request_selects_a_bound_without_exact_agreement",
                "test_the_residual_of_the_shifted_system_is_no_substitute",
                "test_zeros_of_opposite_sign_are_symmetric",
            )
        ),
        *(
            (DEFINITE, f"{test}[{kind}-{case}]")
            for kind in ("dense", "banded")
            for test, cases in {
                "test_a_corrupted_column_is_caught_alone_despite_a_success_flag": (
                    0.001,
                    "inf",
                    "nan",
                ),
                "test_a_matrix_that_is_not_finite_fails_every_column": ("nan", "inf"),
                "test_a_wrong_factor_certifies_nothing_despite_a_success_flag": (
                    "zero factor",
                    "factor of the unshifted matrix",
                    "factor of another matrix",
                    "negative shift",
                ),
                "test_a_malformed_program_is_refused_before_lean": (
                    "no result",
                    "shared factor first",
                    "no diagnostics",
                    "no backward error",
                    "renamed diagnostic",
                    "diagnostic of another shape",
                    "tuple value",
                    "coefficient as value",
                    "diagnostic as status",
                    "unbound value",
                    "unbound status",
                    "extra input",
                    "exchanged inputs",
                ),
                "test_a_spoiled_record_is_refused_before_lean": (
                    "fractional size",
                    "text size",
                    "no size",
                    "no shape",
                    "fractional input size",
                    "diagnostic without dtype",
                    "value without dtype",
                    "input without dtype",
                    "diagnostic without value",
                    "diagnostics without pairs",
                    "no diagnostics record",
                    "list as value",
                ),
                "test_an_asymmetric_matrix_is_refused": (
                    "visible-float32",
                    "visible-float64",
                    "subnormal-float32",
                    "subnormal-float64",
                ),
                "test_both_sides_bracket_the_exact_error": (
                    "float32-0.5",
                    "float32-0.001",
                    "float64-0.5",
                    "float64-0.001",
                ),
                "test_each_call_measures_its_own_inputs": ("a", "b"),
                "test_extreme_scales_keep_a_positive_margin": (-1060, -400, 400, 1000),
                "test_no_shift_exists_for_a_matrix_that_is_not_definite": (
                    "singular",
                    "indefinite",
                    "negative",
                    "zero",
                    "hidden",
                ),
            }.items()
            for case in cases
        ),
        *(
            (DEFINITE, f"{test}[{case}]")
            for test, cases in {
                "test_a_malformed_layout_is_refused_before_lean": (
                    "bool offset",
                    "NumPy offset",
                    "offset outside",
                    "missing band",
                    "short band",
                    "matrix band",
                    "rectangular",
                    "text slot",
                    "bool slot",
                    "repeated slot",
                    "missing slot",
                    "negative slot",
                    "repeated right-hand side",
                    "band without dtype",
                    "right-hand side without dtype",
                ),
                "test_a_scale_that_claims_too_much_is_rejected": (
                    "column",
                    "norm_lower",
                    "answer lower",
                    "answer upper",
                    "rhs lower",
                    "rhs upper",
                    "lower",
                    "upper",
                ),
                "test_a_system_beyond_the_limit_has_diagnostic_evidence_only": (
                    "order",
                    "products",
                    "columns",
                ),
                "test_lean_rejects_a_statement_without_its_premise": (
                    "symmetry",
                    "margin",
                    "right-hand side",
                    "width",
                ),
                "test_other_queries_have_no_bound": (
                    "complex",
                    "mixed",
                    "no diagonal",
                    "one side",
                    "product",
                    "promise",
                    "vector",
                ),
                "test_repeated_offsets_are_refused_before_lean": ("int", "Loose"),
                "test_the_kernel_agrees_with_every_check_of_one_call": ("float32", "float64"),
            }.items()
            for case in cases
        ),
        *(
            (DEFINITE, test)
            for test in (
                "test_a_banded_system_is_never_formed",
                "test_a_changed_program_is_refused",
                "test_public_bands_have_plain_distinct_offsets",
                "test_saved_evidence_belongs_to_one_query",
                "test_the_documented_example_has_a_bound",
                "test_the_limit_is_exact",
                "test_the_statement_names_the_slots_of_the_query",
                "test_witnesses_are_bound_to_their_arrays",
            )
        ),
        (VERIFIED, "test_selection_matches_individually_checked_programs[forward]"),
        (VERIFIED, "test_selection_matches_individually_checked_programs[joint]"),
        (VERIFIED, "test_no_acceptable_program_cannot_fall_back"),
        (VERIFIED, "test_joint_rejects_all_unverified_forward_candidates"),
        (VERIFIED, "test_scope_is_bound_even_when_the_program_is_identical"),
        *(
            (VERIFIED, f"test_no_checker_or_timeout_never_executes[{failure}]")
            for failure in ("missing", "not_ready", "no_confirmation", "timeout")
        ),
        (VERIFIED, "test_equal_cost_distinct_obligations_survive"),
        (VERIFIED, "test_shared_execution_checks_each_output_once"),
        (VERIFIED, "test_selected_output_keeps_shared_rhs_in_its_original_slot"),
        (VERIFIED, "test_another_outputs_rhs_cannot_satisfy_the_equation"),
        (VERIFIED, "test_timeout_on_cheaper_policy_leaves_optimality_open"),
        (VERIFIED, "test_expired_global_deadline_cannot_issue_a_plan"),
        (VERIFIED, "test_joint_never_silently_drops_the_derivative_requirement"),
        (VERIFIED, "test_verified_planning_example"),
        (VERIFIED, "test_bound_operand_pricing_is_independent_of_the_forward_proof"),
        (CHECKED, "test_checked_theorem_may_not_add_premises"),
        (CHECKED, "test_checked_alternative_reciprocal_uses_original_equation"),
        (CHECKED, "test_example_with_a_built_lean_project"),
        (CHECKED, "test_checked_solve_runs_the_verified_program_after_loading"),
        (CHECKED, "test_doubled_solve_with_original_theorem_is_rejected"),
        (CHECKED, "test_checked_column_recomputes_error_from_returned_bits"),
        *(
            (CHECKED, f"test_checker_failure_cannot_issue_an_executable[{failure}]")
            for failure in ("missing", "timeout", "empty", "rejected")
        ),
    },
}
# CI also exercises the optional adapter. Publishing requires the same Lean
# cases without introducing a dependency on a particular integration.
REQUIRED["lineax"] = REQUIRED["lean"] | {
    ("tests.backends.test_lineax", "test_to_lineax_works_under_jit_and_grad")
}


def violations(report, required):
    outcomes = defaultdict(list)
    for case in ElementTree.parse(report).iter("testcase"):
        key = case.get("classname"), case.get("name")
        if key in required:
            status = next(
                (child.tag for child in case if child.tag in {"skipped", "failure", "error"}),
                "passed",
            )
            outcomes[key].append(status)
    for key in sorted(required):
        if outcomes[key] != ["passed"]:
            yield f"{'::'.join(key)}: {', '.join(outcomes[key]) or 'missing'}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=REQUIRED)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    problems = list(violations(args.report, REQUIRED[args.group]))
    if problems:
        raise SystemExit("Required tests must pass exactly once:\n" + "\n".join(problems))
