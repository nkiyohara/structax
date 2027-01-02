# Lean coverage inventory for #321

This inventory traces imports, assertions and the emission allowlist at
`9626a573` separately from the prototype's examples. The old open-equality renderer
issued no certificate. Three test modules called it and one listed its
reader. No collected test is retired.

## What replaces the open-equality checks

The test names below are in `test_ssa_interpretation.py` unless qualified.
Both paths use `_operations.interpret`. The expanded path uses
`_ssa._program_terms`. The second uses `_ssa._ssa_reader` to bind the
decoder's finite entries once per live instruction and leaves reductions
as Lean sums. The independent oracles are the explicit equations and
literal bits.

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

Mutation checks on Slurm dropped storage identity, changed the kept
dimension's index to zero and skipped binary32 rounding. Each corresponding
test passed unmodified and failed with the injected defect. The emission
scanner also detected an extra call to `_term_reader`.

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

## Five-role block decision for #144

**NO-GO for replacing the block checker.** Keep `_block` in dispatch.
Revisit parity before considering a v0.10.0 cutover. The trial on
`07371649` had a 15-minute limit. Neither orientation passed the valid
workloads. No pin, proof source, dispatch or cap changed.

The strict budget test in `test_relational_ir_prototype.py` counts
`Relational.lean` (409) and **all** `_relational*.py` files (390 + 326 +
152 + 32 + 189). The total is **1,498** with one line available below
1,500. The missing proof requires more than a new hint field. In
particular, the emitter must account for every use and the encoder must
preserve the intermediate views. Moving either check outside the counted
modules would invalidate the trial.

### Results and reproduction

Use NumPy, `support.lean_ir_controls.block_plan(p, q)` and three RHS
columns. Encode the unchanged program with its own layout. Read the
original four blocks in slot order and the RHS from slot 4 for the
`SolveGoal`. Each trace has two LU witnesses and five solves.

| Blocks | Pivot | Solve IDs in coupling, forward, interior, repeated, back order | Active proof | Relational certificates |
|---|---|---|---|---|
| 4 + 2 | Lower | 1, 0, 2, 3, 4 | 5.553 s | 0/60 |
| 3 + 3 | Upper | 2, 0, 3, 1, 4 | 5.532 s | 0/60 |
| 2 + 2 | Upper | 2, 0, 3, 1, 4 | 5.637 s | 0/60 |

On Slurm with four CPUs, Python 3.13.18 and Lean 4.36.0, compiling
`Structax/IR/Relational.lean` with cached dependencies and
`lean -DwarningAsError=true -o` took 6.891 s. The warning-free Lake
build also passed (7,716 jobs including cache hits). The table times are wall
times to check each `_block._source` file in the same Lake environment.
A separate file took 3.915 s for 30 kernel decisions. For every role,
instantiate `FactorStep` and `SolveStep` from the encoded shapes, factor
reference, sites, steps, substeps and guards, using a common scope of
trace registers. With the port's prior sites as the cone, `SolveStep.check`
returned true 15/15 times and false 15/15 after clearing the solve guard.
This checks local ordering and coverage only. **No relational block proof
reached replay**, so there is no end-to-end relational proof time.

For `out0`, use `SchurHint` with `split0`, `stack2`, registers
`(b, c, d, s2, sol4, s10)`, `schur_reg=s7` and `a_reg=a`. Take
`(a,b,c,d)` from input indices (0,1,2,3) for Lower or (3,2,1,0) for
Upper. Feed the first three role IDs above as `FactorHint` children,
requiring all columns for coupling. Then try every ordered choice of
three distinct solves from the five with the other fields fixed.
Per plan, 39 attempts failed step order, six failed prior-site equality
and 15 left uncovered entries. The intended mapping left the repeated
solve, `sol4`, `s8`, `eye0`, `stack0`, `stack1`, `split1` and `split2`.

Try the same mapping on the controls in `test_block_factorization_ir.py`.
Use 2 + 2 for static mutations and 3 + 3 for the rest. All **21/21**
were refused before replay. The encoder rejected all 16 Python and static
controls. Port checks caught `reported` and `mask`. For `schur_sign`,
`substituted` and `exchanged_block` the leftover error was identical to
the valid case. Only **18/21** refusals distinguished the mutation.

`SchurRule.check` subtracts the correction from the first forward result
and `back_direct` proves a multiplication. The planner subtracts a fresh
back solve from a repeated solve. A future proof must link those results
through the same regular pivot under success, prove the stack/slice and
identity relations and restore the original row order for Upper. See
`Block.Plan.arithmetic`, `Premises` and `eliminate`. Merely marking those
entries used would hide the three arithmetic failures.
