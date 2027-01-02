# Lean coverage inventory for #321

Baseline `9626a573`. I traced the imports, assertions and emission allowlist
separately from the prototype's examples. The old open-equality renderer
issued no certificate. Three test modules called it and one listed its
reader. No collected test is retired.

## What replaces the open-equality checks

The test names below are in `test_ssa_interpretation.py` unless qualified.
Both paths use `_operations.interpret`. The expanded path uses
`_ssa._program_terms`. The second uses `_ssa._ssa_reader` to bind the
decoder's finite entries once per live instruction and leaves reductions
as Lean sums. The independent oracles are the explicit equations and
literal bits, not agreement between two calls to the decoder.

| Baseline obligation | Replacement and control |
|---|---|
| Shape, arity, axes, offsets, reshapes and broadcasting | `test_both_renderers_reject_invalid_dimensions` still exercises all 18 malformed instructions on both paths, including repeated reduction axes and ambiguous inference. |
| Recorded field, cast direction, declared dtype, guard and transpose | `test_both_renderers_reject_invalid_fields` retains all six refusals through `_field`, `_unary_operation`, `interpret` and `_ssa_reader`. |
| One binary32 constant with exact rounded bits, no binders or definitions from its device operand | `test_literal_uses_recorded_float32_bits_and_no_entries_of_like` checks both texts against 13421773/134217728, the empty input set and the sole let. Making the log live must fail. `test_finite_literal_that_overflows_its_storage_is_rejected` checks both refusals at storage precision. |
| One binding per live instruction, including repeated operands | `test_compiled_renderings_agree_with_the_index_equation` counts seven lets. `test_shared_operand_has_one_definition_and_cannot_be_redefined` checks both reads and rejects a second producer. |
| Transpose, negative diagonal offset, inserted singleton, broadcast add, negative-axis keepdims sum, expansion and reuse | `test_compiled_renderings_agree_with_the_index_equation` compiles both renderings against the original six handwritten entry equations. |
| Surviving coordinate in a kept dimension | `test_checked_solve.py::test_symbolic_and_expanded_reductions_keep_the_same_surviving_index` checks `_operations._reduction` maps axis 1 to 1 with keepdims and to 0 without it, and still checks the exact sum at column 2. |
| Move two axes, ordered double sum, ones, squeeze and ignored broadcast axes | `test_symbolic_ignored_axes_after_a_multiaxis_reduction` compares all entries to the independent nested sum. Exchanging equal-size source axes must fail Lean reflexivity. |
| Both renderers use the shared decoder | `test_renderers_use_shared_decoder` checks identity, accepts a matrix product, then injects a refusal and requires it on both paths. |
| Rebuilt triangular operators share a key only with the same orientation and storage | `test_lean.py::test_symbolic_matrix_keys_distinguish_storage_and_share_rebuilt_operators` uses `planner.goals.operand` (layout and storage identity). Flipping lower or copying storage must change the key. |
| Exact reader and emission inventory | `test_lean_boundaries.py::test_reviewed_emission_paths` removes only the deleted reader's tuple. Exact set and multiplicity checks still reject an extra reader. |

The retired renderer also formatted unproved expressions for complex
promotion, arbitrary binders, opaque operators and tuples. No test relied
on these formats or its singleton-only reshape restriction. There is no
new proof of those cases. The finite decoder retains its own size limits.
The production diagonal path still uses `_successful_value` to recognize
the checked success mask.

## Independent comparison with the dispatched checkers

Compare `_dispatch._CHECKERS` with `_relational_goals` and the six bundles in
`test_typed_ir.py::test_relational_prototype_certifies_composed_queries`.
The latter start with explicit goals and hints. A trace that encodes
successfully is insufficient evidence of a proof.

| Active path | Relational evidence | Remaining gap |
|---|---|---|
| `_diagonal`, `_product` | `DiagHint` and `diag_solves` cover the guarded reciprocal solve. | No product observation graph, repeated-edge bound, frozen bridge or tight bound. |
| `_actions` | `FactorHint` covers a real pivoted dense **solve**. | No general dense action goal or complex action and orientation coverage. |
| `_woodbury`, `_gram`, `_logdet` | `WoodburyHint` composes base and core solves in Woodbury-on-block and Schur-by-Woodbury. | No joint logdet, LU sign or paired Cholesky contract, or Gram bound on returned bits. |
| `_block` | `SchurHint` proves a three-solve lower-pivot formula with direct multiplication for the correction. | Planner roles include repeated and back substitutions. Both pivot orientations, residual binding and all guards must survive. |
| `_kronecker` | `KronActionHint` checks a single product's three views. | No two-term pencil or definite pencil solve. |
| `_mixed` | `SharedSolveGoal` and `BlockDiagHint` consume an earlier contraction in the mixed example. A standalone block diagonal solve also replays. | No runtime transfer of error bounds. |
| `_shifted_cholesky`, `_dyadic` | No corresponding relational goal. | No returned-bit stability, diagnostic tier or per-instance dyadic replay. |

`Program.holds_iff`, `success_cone` and `SolveStep.check` connect the
prototype's values, port sites and conditional kernel equations. Python
still validates the SSA and its residual predicates. The prototype does
not replace checker selection, binding to an executable, reload checks
or per-call evidence. Its negative and premise controls live next to the
six bundles and in `tests/interop/test_relational_ir_prototype.py`.
