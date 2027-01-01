# Lean verification internals

This page states what each Lean checker proves, under which premises, and how the project
guards those statements. It is for readers who review the evidence or extend the
checkers. To use them, start with [Lean proofs](lean-proofs.md).

Every contract separates exact agreement of a frozen program from conditional error bounds
for returned numbers:

| Guarantee | Entry points | Established | Not established |
|---|---|---|---|
| Exact agreement of a frozen SSA program | `lean.check(plan, require="exact")`, and the exact part of `lean.check(plan)` and `lean.plan` | Before execution, Lean proves that the selected final program computes each requested output of the query in exact arithmetic, including its guard, status and failure mask. Each later call runs that frozen program. | Floating-point accuracy. The Woodbury, block, Kronecker pencil and mixed solves assume exact kernel equations for the factorizations and substitutions on successful columns. |
| Conditional runtime error bounds | `Checked.run`, after `lean.check(plan)` or `lean.plan(query)` | Lean proves an implication from numerical tests to an error bound before execution. Each call evaluates the tests in exact rational arithmetic on the actual inputs and outputs, and returns a bound for each successful column or product. | Bounds for other operations. A bound applies only to the call that produced it. |

Evidence belongs to one requested output on one path. For example, both
`lean.check` and [selection](lean-proofs.md#selecting-a-woodbury-solve-and-logdet) cover the
[two reference Woodbury pairs](https://github.com/nkiyohara/structax/blob/ca243bb/tests/architecture/test_woodbury_ir.py)
under `require="exact"`. Asking for a numerical bound on the pair still fails.

`checked.guarantees` and `checked.bound_available` say what the frozen program can establish
on any call. `run.bounds` and `run.bound_established` say what one call did establish. A
`Result` carries no mark of either.

The checked program is fixed for each execution. Save the ordinary plan, check it
again after loading and evaluate data-dependent conditions afresh. The
[release requirements](https://github.com/nkiyohara/structax/issues/41) track these
examples separately from extensions to other programs.

## Evidence for each output and path

The Lean CI job generates a table with one row for each requested public output and
each route, for the workloads pinned at `ca243bb`: the inputs used by Comparator, the
two reference Woodbury pairs and the pivoted Woodbury solve with one failed column.
It also covers a 4 + 2 block solve with three right-hand side columns, a product
and two solves with [Kronecker pencils](lean-proofs.md#checking-a-kronecker-pencil), and both outputs
of [a contraction and a solve of it](lean-proofs.md#checking-a-tensor-contraction-and-a-solve-of-it).

| Column | Meaning |
|---|---|
| Case, Root, Output | The workload, the zero-based position of the public output and its operation |
| Route | `lean.plan` (selection under the joint objective) or `checked` (`lean.check` on an existing plan) |
| Checker | The checker that produced the row |
| Generated, Accepted | Whether a complete proof was generated, and whether Lean accepted it |
| Bound SSA | Whether the accepted proof is bound to the frozen program that was executed |
| Status | The status of each column in that execution: 0 is `OK` and 2 is `UNRESOLVED` |
| Error evidence or gap | The exact arithmetic contract and any rational error bound, or the reason for a gap |
| `requested_guarantee` | The requirement set before checking. |
| `exact_accepted`, `execution_bound` | Whether Lean proved exact agreement and whether the program was bound to an execution. |
| `bound_available`, `bound_established` | Availability describes the checked program. Establishment requires a runtime bound for every column of that output in the sample. |
| `assumptions`, `tcb_tier`, `trust` | Caller promises and premises, the level of checking and the components trusted by the proof |
| `fp_profile`, `bound_direction`, `exactness`, `probability` | The backend and dtype, which sides of the error are bounded, the arithmetic used and any probability claim |

The job publishes the table in its summary and uploads `verification.json` and
`verification.md` in the `verification-evidence` artifact. The JSON also records
citations, premises, caller assumptions, diagnostics and trust assumptions for each
row. Its `gaps` field separates what Lean proves in exact arithmetic from the
theorems that bound returned numbers, from the numerical witnesses it assumes and from
the trusted lowering. Each `checked` row also records the size of the Lean source with
the instructions, distinct operations, factorizations and substitutions of the program
it covers. For its own output it adds the instructions that this output needs, how many
of them another output needs too, the most uses of one shared matrix, and how many
numbers each call reads again in exact arithmetic. To reproduce the table from the
repository root with the pinned Lean project built, run both commands in the same
environment.

```sh
uv run --locked python scripts/verification_evidence.py build/evidence
uv run --locked python scripts/verification_evidence.py build/evidence --check
```

The second command reruns every request and compares both files byte for byte. All
proofs cover the forward computation only. An unsupported tuple request records its
refusal on each requested root.

Only rows with a frozen execution report a status and
observations. Exact fractions are strings in the JSON. Residual diagnostics can vary
with the numerical environment. A column can fail even when Lean accepted the program.
JUnit tracks execution of the required tests separately.

## Interpreting rule references

| Question | Evidence | Scope |
|---|---|---|
| Does a reference resolve? | The [counts](lean-proofs.md#rule-citations) of rules that cite a declaration | A name check only. Source comments never enter this count. |
| Does a theorem prove the specific rule under its advertised premises? | Review the statement and premises for that rule | No verified library-wide count is available. |
| Which outputs are covered? | `checked.outputs` and `checked.guarantees` | The indices and guarantees are in query order. |
| What did Lean accept? | Check the statement, hypotheses and permitted axioms in the selected Lean environment. | A caller promise such as positive definiteness of the full LU example remains a premise. |
| Which computation ran? | Bind the accepted program, inputs, aliases, kernels, results, guards and masks. | Report each requested public output separately. Internal factors can serve several outputs. |
| What numerical bound holds? | Inspect the conditional theorem and evidence for this execution and column. | A successful status alone gives no general rounding guarantee. |
| Which derivatives were checked? | Record the differentiated program, active slots, mode and assumptions. | `joint` prices a reverse pass. A forward certificate leaves the derivative unproved. |

For one tensor generator, 26 rules use 13 [matrix laws](rules-and-theorems.md)
in `Structax.TensorCut`. Each law states the effect of conjugation and, where
valid, transpose and adjoint on a specific property. For example, rank is
unchanged, so a transposed full-row-rank generator has full column rank.
The tests ask Lean to apply the cited law to each rule's input property and
derive its advertised output. They assume the planner has correctly identified
a single generator with distinct ports, no contractions and no extra weights.
They do not establish the soundness of that Python match.

Two further rules reshape between the tensor and matrix coordinates.
`Structax.TensorCut.row_major_reshape` proves the flat and paired indices round
trip. `Obligation.role` classifies this as a coordinate definition. A recurrence
identity such as `Structax.RandNLA.ic0_entry` alone cannot establish the accuracy
of incomplete Cholesky.

The theorems in `Structax.MatrixPencils` cover the spectrum of a pencil $(A, B)$ with a
general $B$. `singular_pencil` proves that some triangular pair
$(S_{ii}, T_{ii})$ is $(0, 0)$ exactly when every $c S - d T$ is singular. So one
nonsingular member shows that every eigenvalue is a valid pair, and
`homogeneous_eigenpairs` then gives each pair a nonzero eigenvector, also when
$T_{ii} = 0$. `homogeneous_velocity` and `metric_velocity` derive the first derivatives
from the linearized eigenvalue equations. They assume an exact decomposition. Whether a
computed $c S - d T$ is far enough from singular, and whether two computed eigenvalues are
separated, are floating-point tests that no theorem covers.

## Exact agreement contracts

### Dense actions

`lean.check` with `require="exact"` checks a NumPy plan against the original query using
the [typed SSA semantics](https://github.com/nkiyohara/structax/blob/47b1191/lean/Structax/IR.lean).

The query uses only the original input slots. The final program binds each
arithmetic instruction once. A register can refer only to an input or an
earlier result of the required shape. A vector and a one-column matrix have
distinct types. The checker compares the normalized query to the expression
for each output in order. It pushes a right operand through products, sums
and real scalar multiples. For instance, it accepts `(A B) x` and `A (B x)`
as equal without expanding any coordinates.

`Structax.IR.sound` proves that acceptance implies both of the following
for every input and every pattern of per-column finite-result observations.

* Each unmasked result equals its query in exact arithmetic.
* The guard, status and failure mask use the observation of that result.
  A passing column has code 0 and carries its value. A failing column has
  code 2 and no usable value. The NumPy execution masks it with NaNs.

The checker is conservative. It accepts plain dense actions, including
transposes and conjugates, in this grammar. Use nonempty vectors or matrices
with one common float32, float64, complex64 or complex128 dtype. Static real
weights denote their exact values after storage rounding. Construction checks
the complete program for one query or a flat tuple and runs Lean. Unsupported
instructions and failed proofs stop construction. Reuse `results` with new
arrays of the same layout and sharing pattern. The result shape follows the query.

The Python lowering, binding of kernels, and the actual numerical observations
remain trusted. No floating-point accuracy bound follows from equality in
exact arithmetic. The separate [diagonal contracts](#diagonal-solves) can provide such
bounds after checking the returned values.

### Woodbury solves

The [kernel contract](https://github.com/nkiyohara/structax/blob/43b30cd/lean/Structax/IR/Kernel.lean)
uses a bijection $P$ of the rows. For $C = I + W D^{-1} U$ and
$R = W D^{-1} B$, it assumes $L T = P C$ and, on a successful column $j$,
$L y_j = P R_j$ and $T z_j = y_j$. Lean derives $C z_j = R_j$.
The [composition proof](https://github.com/nkiyohara/structax/blob/43b30cd/lean/Structax/IR/Woodbury.lean)
uses the nonzero diagonal and these equations to prove

$$
(D + U W) x_j = b_j, \qquad x_j = D^{-1} b_j - D^{-1} U z_j.
$$

It also checks the original coefficient action used by the residual.
The first region prepares the two operands of the core solve. The second
can read the core solution and reuse earlier registers. The program does not
need a dense diagonal matrix for either action.

For all 32 patterns of the five tests, Lean checks the guard, status and
mask. An invalid diagonal, nonfinite LU or unresolved pivot fails every
column. A failed residual or nonfinite result fails the affected column.
A failed column requires no exact triangular equations.

The update can share a factor, as in `stx.low_rank(u)`. A different realization, including
a solve of a fully formed coefficient, can be rejected.

Python binds the observations to the final SSA, including the pivot gather,
norm calculation and failure sentinel. This translation and the numerical
kernels remain trusted. Floating-point LU and substitution need not satisfy
the exact equations. A successful runtime check gives the plan's ordinary
diagnostics. It does not establish the exact premises, uniqueness or a
floating-point error bound.

### Woodbury solve and logdet pairs

For $D = \operatorname{diag}(d)$, the
[determinant proof](https://github.com/nkiyohara/structax/blob/43b30cd/lean/Structax/IR/LogDet.lean)
derives $\det(D + U W) = (\prod_i d_i)\det C$ from the actual core $C$
prepared by the solve. Two routes are supported.

* With $d_i > 0$ and $W = U^\mathsf{T}$, Lean proves that the full matrix is
  positive definite. For the shared $C = L L^\mathsf{T}$, the answer is
  $\sum_i \log d_i + 2 \sum_k \log |L_{kk}|$.
* With `stx.assume(stx.diag(d) + stx.dense(u) @ stx.dense(w), stx.positive_definite)`,
  positive definiteness of the full sum is a caller premise. For nonzero $d_i$
  and $P C = L T$ with unit lower $L$ and upper $T$, the answer is
  $\sum_i \log |d_i| + \sum_k \log |T_{kk}|$. The proof also derives the
  sign from the base, the same permutation used for the RHS, and the upper
  diagonal. A positive sign alone cannot establish positive definiteness.

The [joint guarantee](https://github.com/nkiyohara/structax/blob/43b30cd/lean/Structax/IR/Joint.lean)
uses one witness for the factors. It checks the prior status, value guard,
reported status and failure mask of each result. A failed RHS column needs
no substitution equations. Even if every column fails, the log determinant
can still succeed. A failed log determinant needs no positivity premise to
establish a successful column's equation.

The same real NumPy storage and matrix RHS restrictions apply as for one Woodbury solve.
Lean checks exact arithmetic under the local factorization and substitution
contracts. Python binds the reductions and numerical predicates to the frozen
SSA. A runtime success does not certify floating-point accuracy or prove a
caller promise. This is an opt-in check of a selected program.

The Python checker matches the residual to the returned register and its
original operands. It uses the same `checks.backward_error_metrics` and
`checks.solve_tolerance` helpers as execution. The agreement checks the wiring.
A mistake in a shared helper could affect both paths. The numerical
definitions and their floating-point evaluation remain trusted.

### Block solves

With `max_dense_entries` below the size of a 2 × 2 block system, a plan
eliminates one diagonal block, the pivot, and factors the Schur complement of
the other. `lean.check(plan, lean_root="lean", require="exact")` checks that program
for a real NumPy solve of four plain dense blocks with a matrix RHS. Two LU
factorizations serve five substitutions: the coupling block, the pivot rows
twice, the remaining rows through the Schur complement and the back
substitution. Lean receives each factorization as one witness, the rows and
two triangular factors, apart from every substitution through it. The Schur
complement and the final elimination are checked against the original block
equation, by `Structax.IR.Block.Lower.sound` when the lower-right block is the
pivot and by `Structax.IR.Block.Upper.sound` otherwise.

On a successful column the premises are the two factorizations, nonzero pivots
of the pivot factor and the triangular equations of each substitution. The
row blocks of the RHS, the zero padding and the identity enter as start
registers with their exact values as hypotheses. Python binds each
substitution to the guarded copy and the row map of its own LU, requires every
guard to read the checks of the factors it depends on and matches the residual
to slices of the returned register. The existing Woodbury solve and both pairs
consume the same factorization contract through `Structax.IR.Woodbury.shared`
and `Structax.IR.Woodbury.Joint.shared`.

### Kronecker pencils

A sum of two Kronecker products acts on a vector of length $np$ by reshaping it to an
$n \times p$ grid, multiplying along one axis, exchanging the axes and multiplying along
the other.

Each reshape or exchange of axes becomes a start register with a view, the rule that
says which entry every index reads. Lean compares the view with the one its place in
the calculation needs. The comparison covers the order of the entries and not only the
shape: with two axes of equal size a reshape and an exchange give arrays of the same
shape, and only one of them is correct. Lean then checks the arithmetic
between the casts and, for a solve, that every answer reads the checks of the factors
it depends on. These are three theorems, `casts_accepted`, `arithmetic_accepted` and
`gates_accepted`, so a rejected program names the one that failed.

A solve divides by sums of two eigenvalues, one from each axis. It is `UNRESOLVED` if one
of these sums cancels to the rounding of its terms, or, for a pencil that is not
definite, if one of its rows does. The second check multiplies each factor by three
vectors. Lean reads the first check together with the test for a zero divisor, and the
second together with the residual. Before Lean runs, the checker matches both checks
exactly and requires that every guard and status that reads one check of a pair also
reads the other.

`Structax.IR.KroneckerPencil.Action.sound` and
`Structax.IR.KroneckerPencil.Solve.sound` relate the accepted program to the original
pencil. The generated source states that relation a second time with Mathlib's
`Matrix.kroneckerMap` and `finProdFinEquiv`, from the query and without the definitions
of the module. Changing the generated query and the program together therefore still
fails.

The plan forms no array of the size of the pencil when `max_dense_entries` is below
it. With axes of 2 and 3 rows and two right-hand sides, the solve factors one matrix
for each axis and its largest array has 18 entries, where the pencil has 36. When both
axes have the same pair of factors, one factorization serves both. The
[evidence file](#evidence-for-each-output-and-path) records the size of the proof
source, the instructions, the factorizations and substitutions, and the largest array
of each case. It records no times, so that a second run can be compared with it.

| Case | Factorizations, substitutions | Largest array | Pencil | Ordinary call | Checked call |
|---|---|---|---|---|---|
| Product, 2 × 3 and 4 × 5 factors | 0, 0 | 30 | 120 | 0.3 ms | 1.1 ms |
| Solve, axes of 2 and 3 rows | 2, 4 | 18 | 36 | 2.7 ms | 8.4 ms |
| Solve, two axes of 3 rows with the same factors | 1, 3 | 27 | 81 | 2.0 ms | 6.3 ms |

The times are medians of 300 calls on one Slurm CPU node, with two right-hand sides.
Lean accepted each program once, before these calls. That took 12 to 17 seconds with
Mathlib in the file cache and about 80 seconds when its files came from a network disk.

Every other form raises `Unsupported` before Lean runs: one term or more than two,
more than two factors in a term, identity, diagonal or other structured factors, complex
weights, complex solves, a vector right-hand side in a solve, a definite promise
missing on an axis, log determinants, and several outputs. Derivatives and rounding
have no proof. A small residual is a runtime check and says nothing about the kernel
equations, so the contract has no error bound and the default `require="bound"`
refuses it.

### Tensor contraction and solve

The plan contracts $X$ with $A$ and $B$ once. It returns the contraction
$Y=(A\otimes B)X$, solves the rows of $Y$ that belong to the diagonal block $D$ by
division, and the other rows through one LU factorization of $T$.

The query alone fixes which rows each block owns, the row-major order of both axes and
which output is which. Lean compares the final program with it after sharing, fusion
and rewrites, in three theorems. `casts_accepted` compares every reshape, exchange,
row region and stacked answer. `arithmetic_accepted` checks both products and the
division. `gates_accepted` checks that each output reads its own finite test, and that
the solve also reads the tests of the divisor, the factors and the pivots. The public
value, its finite test and both regions are four uses of one register, and each is
linked to its place in the query. A program with an instruction that no output needs is
refused.

`Structax.IR.MixedTensorPlan.Plan.sound` relates an accepted program to both queries.
The contraction has no kernel premise. On a successful column the solve assumes exact LU
factors, exact triangular equations and exact reciprocals. The generated source states
both queries a second time with Mathlib's `Matrix.kroneckerMap`, `finProdFinEquiv` and
`Matrix.fromBlocks`, without the definitions of the module.

The error bounds need none of those kernel premises.
`Structax.IR.MixedTensorPlan.Query.transfer` is about any returned array $\hat Z$. Each
call evaluates its premises in exact rational arithmetic on the original $A$, $B$, $X$,
$D$ and $T$ and on the returned arrays, and never reads the shared register:

| Output | Evidence of one call | Bound for each successful column |
|---|---|---|
| Contraction | The exact product $(A\otimes B)x_j$ | `Enclosure` of $\|\hat y_j-y_j\|_2$ |
| Solve | The exact residual, $\min_i\lvert d_i\rvert$ and a Gershgorin bound for $T$, combined by the [rules for composite matrices](#evidence-for-composite-matrices) | `SolveErrors`: the residual, the forward error and the backward error |

The exact product serves both outputs of a call, but a bound on $\hat Y$ is no bound on
$\hat Z$. If Gershgorin discs do not show that $T$ is nonsingular, or if $D$ has a zero,
the solve has no bound. Its status then is `UNRESOLVED` and its values are NaN, even when
the ordinary plan returns an answer. The contraction keeps its own status and bound. A
failed column has no bound and leaves the other columns unchanged.

The plan forms neither $A\otimes B$ nor the block diagonal matrix. The
[evidence file](#evidence-for-each-output-and-path) records for each output the uses of
the shared register, the instructions shared with the other output, the factorizations,
the largest array and the numbers that each call reads again.

| Factors of the contraction, blocks | Largest array | $A\otimes B$ | Numbers read again | Ordinary call | Checked call |
|---|---|---|---|---|---|
| 2 × 3 and 4 × 5, blocks of 4 and 4 rows | 30 | 120 | 108 | 0.7 ms | 5.4 ms |
| 3 × 2 and 3 × 4, blocks of 7 and 2 rows | 36 | 72 | 107 | 0.7 ms | 4.9 ms |
| 4 × 4 and 5 × 5, blocks of 12 and 8 rows | 64 | 400 | 237 | 0.7 ms | 9.3 ms |

The times are medians of 300 calls on one Slurm CPU node, with three right-hand sides in
the second row and two in the others. Most of a checked call is exact rational
arithmetic. Lean accepted each program once, before these calls, in 12 to 13 seconds
with Mathlib in the file cache.

Every other form raises `Unsupported` before Lean runs, under `require="exact"` as well:
one of the outputs alone, a third output, another operand or factor in the solve, a
transposed or promised factor, more than two blocks, the blocks in the other order,
two diagonal blocks, a vector operand and complex numbers. The two outputs can come in
either order. `outputs=` narrows the report to one of them, and the proof still covers
both. Derivatives have no proof.

## Saved evidence records

The experimental `structax.lean.evidence` version 1 record binds the frozen SSA and input
layout, kernel contracts, proof source and witnesses to the full Lean toolchain,
Lean version, Mathlib revision and permitted axioms (`propext`,
`Classical.choice`, `Quot.sound`). Keep the file byte-for-byte intact.
The checker compares it with a fresh record and rejects any difference.
It still runs Lean, audits the proof dependencies and checks the Mathlib Git
checkout against `lake-manifest.json`. The project and build artifacts must
be trusted. The record is unsigned.

Ordinary plan schema 3 stays unchanged. Loading a plan alone confers no
checked status. Omit `evidence=` for an independent new verification, including
when migrating a plan without a record. Rebuild incompatible ordinary plans
from their queries. Selection with `lean.plan` still requires a new search.
No array values, success flags or runtime bounds are saved in the record.
Each call checks the new values and preserves independent column failures.

## Conditional error bound contracts

### Diagonal solves

Lean checks a typed expression for each selected output.
A protected vector
must be expanded to a column before it can broadcast over the RHS. Input
indices carry range proofs. The ordered factor list comes from the query.
For `stx.solve(d @ e @ d, b)` the program may reuse the same check for `d`.
The coefficient still contains `d` twice.

The independent specification in `Structax.CheckedSolve.Solves` requires each
successful column to satisfy $d_i x_{ij} = b_{ij}$ over the reals, where
$d_i$ is the product of all factor entries at row $i$. It also
requires success exactly when the diagonal is nonsingular and the two
numerical checks pass. The latter checks enter the theorem as arbitrary
Boolean inputs. The translator reads the actual row expression, protected
divisor, status joins, guards and failure mask from the final program.
It refuses unsupported kernels and index changes. A modified arithmetic
expression must prove the same equation. The theorem must use only standard
Lean axioms. A missing checker, timeout or failed proof prevents construction.

`checked.source` shows the proof. `checked.results` runs the same frozen program
on each new input of the checked layout. A fingerprint covers the program,
kernel contracts, proof text and verification environment. Local kernel identities are
also rechecked. Save the original plan and check it again after loading.
Treat the project, Lean toolchain, Python translator, SSA interpreter,
NumPy primitives and Python rational arithmetic as trusted. This contract covers the forward computation.
Floating-point rounding, numerical diagnostics and derivatives remain outside
the theorem.

For each successful column, the checked path also converts the original
floating-point inputs and returned solution to exact rational numbers.
It independently tests $\lVert D x-b\rVert_2 \leq
\tau(\lVert D\rVert_2 \lVert x\rVert_2 + \lVert b\rVert_2)$ with the ordinary
solve tolerance. A failed check returns `UNRESOLVED` and masks that column
with NaNs. This extra runtime work and the offline Lean invocation are opt-in.
Ordinary planning does not run a Lean process.

For a returned column $y$, let $r=b-Dy$, and let $x$ denote the exact solution.
`Structax.CheckedSolve.bounds_of_solve` combines the exact program equation
with the independent test on $y$. Lean checks the implication before execution.
Python evaluates the premises on every call. It multiplies the original binary
factors as rationals, preserving repeated uses. With `a` equal to
$\|D\|_2^2 \|y\|_2^2$ and `b2` equal to $\|b\|_2^2$, the test accepts when
$t=\|r\|_2^2-\tau^2(a+\mathrm{b2})$ is nonpositive or
$t^2\leq 4\tau^4 a\,\mathrm{b2}$. Lean proves this squared test equivalent
to the norm inequality above, including when both sides vanish.

With `joint_backward` equal to $\tau$, there exist perturbations with
$(D+\Delta D)y=b+\Delta b$, $\|\Delta D\|_2\leq\tau\|D\|_2$ and
$\|\Delta b\|_2\leq\tau\|b\|_2$. The matrix perturbation may be unstructured and may differ
between columns. `forward_squared` bounds $\|y-x\|_2^2$ by $\|D^{-1}\|_2^2\|r\|_2^2$.

The fields `row_errors`, `forward_squared_exact` and `componentwise_backward` are row-wise
values proved in `Structax.TightDiagonalBounds`, with no threshold: $y_i-x_i=-r_i/d_i$,
$\|y-x\|_2^2=\sum_i r_i^2/d_i^2$ and $\eta=\max_i |r_i|/(|d_i||y_i|+|b_i|)$.
`forward_le` and `forward_gap` enclose the bound:
`forward_squared_exact` never exceeds `forward_squared`, which in turn is at most
$\kappa_2(D)^2$ times larger. It is that much larger when the whole residual sits in
the row with the largest $|d_i|$. The exact sum has a common denominator of all rows,
so it is formed only on access.

`componentwise_iff` shows that $\eta$ is optimal. The returned column solves
$(d_i+\delta_i)y_i=b_i+\beta_i$ with $|\delta_i|\leq\varepsilon|d_i|$ and
$|\beta_i|\leq\varepsilon|b_i|$ exactly when $\eta\leq\varepsilon$. Unlike the
perturbation behind `joint_backward`, this one is diagonal and respects the scale of
each row. It perturbs the composed coefficient, not its factors. If every factor
moves by at most $\varepsilon$ relatively, a coefficient with $k$ factors moves by up
to $(1+\varepsilon)^k-1$ (`composed_of_factorwise`), counting each use of a repeated
factor. `factorwise_alone` gives a square for which $\eta$ exceeds $\varepsilon$.
Each column also has its own perturbation. `column_alone` gives two columns with
$\eta\leq 1/2$ that no single diagonal within $1/2$ explains.

`Structax.IR.MBridge.solve_bounds` derives the same frozen statement from a
separate query boundary. `compose` joins two independent facts on one
column. Exact agreement on success relates the coefficient and the RHS of the
original inputs to the exact entries of the returned register. The rational
test on the returned bits supplies the rest. Neither fact implies the other.
`accepted_alone` shows that the test without agreement cannot bound the
distance to an exact value. Every checked solve and product proves its frozen
bound both directly and through the bridge, so both paths share one
independent specification. `Structax.IR.MBridge.Solve` instantiates the
boundary with a program in `Structax.IR`. The reciprocal kernel in
`Structax.IR.DiagonalKernel` is bound ahead of the inputs, and its exact
equation is a premise only when the divisor check passes. The guarded kernel
discharges that premise itself. `guarantees_of_check` therefore needs only the
decided program check, the status and the rational test.

The bridge runs at every size through one plan of `Structax.IR`: the kernel
register times the RHS, accepted by `Structax.IR.sound`. It takes only the
status half of the frozen contract (`Solve.Accepts.of_solves`) and the
emitted `kernel` theorem. That theorem says that the executed value is the
reciprocal of the coefficient times the RHS on rows that pass the divisor
test. The solving equation itself comes from `Program.run`, `IR.Agrees` and
the kernel contract.

The general real and complex perturbation theorems also cover RHS-only
and matrix-only changes. A relative RHS tolerance of $1/8$ can require
a relative matrix change of $1/7$ for $A=b=1$ and $y=7/8$.

### Products of rounded factors

`Structax.CheckedProduct.bounds_of_product` proves an implication for
arbitrary vector lengths and arbitrary observed arithmetic results.
The scope is the main diagonal of a product of two or more plain real NumPy diagonals or
their inverses, and the final program must use elementwise multiplication and, for inverses,
guarded reciprocals. It must use the query's input slots, inverse flags and multiplicities.
Its success condition must check the required nonzero diagonals and finiteness.
The translator tracks full slices, the status joins, value guards and the
failure mask. Lean checks the arithmetic tree with its instruction indices,
including repeated edges. The interpreter observes those instructions during
the same execution. Each reciprocal is compared to the exact inverse of its
original binary input. For a multiply with observed inputs $\widehat A$,
$\widehat B$ and output $C$, `local_error` is
$\delta=\lVert C-\widehat A\widehat B\rVert_2$. All three are diagonal matrices,
so this norm is the largest absolute entry of the difference.

`Structax.ErrorBounds.product` supplies the propagation step. Given upper
bounds $U_A,U_B$ on the exact factors and absolute error bounds $e_A,e_B$,
the new `norm_upper` is $U_A U_B$ and `error` satisfies

$$
\lVert C-AB\rVert_2 \leq \delta + e_A U_B + U_A e_B + e_A e_B.
$$

A shared square uses the same observation twice in this formula.

The products $e_A U_B$ and $U_A e_B$ combine maxima that can come from different rows,
so `error` can be far larger than the actual error of the output. An output also has
`direct_error`, the exact value of $\max_i |y_i-\prod_j d_{ji}|$ over the returned
vector, with the reciprocal of each inverted factor.
`Structax.TightDiagonalBounds.of_product` proves that it equals the 2-norm of the error
and never exceeds `error`. Use `direct_error` to judge the returned vector. Use
`local_error`, `error` and `operands` to attribute the error to instructions. The value
is `None` for an operand.

`Structax.IR.MBridge.product_bounds` derives the frozen product statement
through `compose_product`. The observed transfer holds for any status, and
`transfer_alone` shows that it says nothing about the query value without
exact agreement on success. That agreement comes from the term lowered into
`Structax.IR`, with one multiplication per product node. The diagonal and
reciprocal kernel registers of each slot are its inputs. `Structax.IR.sound`
accepts the lowered term against the factor list of the query. The bridge
does not use `CheckedProduct.Term.exact_eq_target`.
The execution checks the returned vector against the observed root.
Missing or nonfinite evidence invalidates every dependent result. An upper
bound may be large even when the status is `OK`. The product contract sets
no accuracy threshold. As for solves, the Python translation, interpreter,
NumPy kernels and rational checks are trusted. General matrix products,
arbitrary compressed systems and stochastic confidence statements remain
outside this contract.

### Positive diagonal plus a Gram

With $\alpha=\min_i d_i>0$, $A-\alpha I$ is positive semidefinite for every $U$. The call
evaluates the residual $Dy+U(U^\mathsf T y)-b$ of the original arrays and returned bits
in exact arithmetic, encloses its norm in $[\rho_-,\rho_+]$, and reports

$$
\frac{\rho_-}{\max_i d_i+\nu^2}\leq\lVert y-x\rVert_2\leq\frac{\rho_+}{\alpha},
\qquad \lVert U\rVert_2\leq\nu.
$$

`Structax.ErrorBounds.WoodburyCertificate.of_query` proves both sides for the coefficient
of the checked query, together with the existence of a unique solution $x$. The generated
source instantiates it as `bounded`, beside the exact agreement of the program. The bound
assumes nothing about how $y$ was computed. The exact factorization and substitutions of
the small system remain premises of the exact agreement alone, and `checked.explain()`
lists them as such.

Neither the proof nor the call forms an entry of $UU^\mathsf T$. The exact check reads the
$n$ entries of $D$, the $nr$ entries of $U$ and one column at a time, so the smallest dense
limit that admits the $r\times r$ core is enough.

A column gets no bound, the status `UNRESOLVED` and NaN values if an entry of $D$ is zero
or negative, if a number is not finite, or if its backward error certainly exceeds the
tolerance of the status check. The success flag of the floating-point solver changes none
of this, and a status that already failed keeps its code. The other columns are unaffected.
The residual is that of $A$ and never that of the core $I+U^\mathsf TD^{-1}U$, which can be
small while the error is large
(`Structax.ErrorBounds.WoodburyCertificate.core_residual_alone`).

The upper side can exceed the error by the condition number of $A$, since $\alpha$ bounds
the smallest eigenvalue from below. Use `forward.decide(tolerance)` to separate a
certified pass or failure from an open question.

The scope is narrow. A general update `stx.dense(u) @ stx.dense(w)` has no coercivity to
carry over, even when `w` holds the values of `u.T` today, and keeps exact agreement only.
Complex systems, a solve with a promised base and a solve with its log determinant have no
bound either. [Definite solves](#definite-solves) with a dense or
banded matrix have a bound of their own.

### Definite solves

Each call chooses a shift $\sigma$ and a rounded factor $L$, and bounds the largest absolute
row sum of $A-\sigma I-LL^\top$ by $\delta$. Then $A\succeq(\sigma-\delta)I$, and one positive
margin $\sigma-\delta$ serves every column. With the residual norm enclosed in
$[\rho_-,\rho_+]$ and $\|A\|_2\leq\nu$, the returned column $y$ satisfies

$$
\frac{\rho_-}{\nu}\leq\|y-x\|_2\leq\frac{\rho_+}{\sigma-\delta}.
$$

A bound is a [`SolveErrors`](../reference/interop.md#structax.interop.lean.SolveErrors),
which also encloses the residual and the backward error. Before execution Lean proves
`checked` for every set of input and output bits: if the checks of a column hold, the
original system has exactly one solution and the three enclosures contain the true values.
The call evaluates those checks in integer arithmetic on the stored bits, so no processor
mode that flushes subnormal numbers can change a verdict.

The bound concerns the returned numbers, whatever computed them. Lean does not prove that
the program computes the solution, so `require="exact"` is refused and `checked.explain()`
says that there is no exact agreement. The factor, the shift and the success flag of a
factorization are proposals that only the margin can confirm.
`ShiftedCholesky.margin_nonpos` shows that a singular or indefinite matrix never has a
positive margin. The residual is that of $A$. A small residual for $A-\sigma I$ bounds
nothing (`ShiftedCholesky.shifted_residual_alone`).

| Found in a call | Effect |
|---|---|
| A nonfinite entry of $A$, two triangles that differ, or no positive margin | No column has a bound |
| A nonfinite entry in a column of $B$ or $Y$, or a backward error that certainly exceeds the tolerance of the status check | That column has no bound |

A column without a bound has the value NaN and the entry None in `run.bounds`. Its status
becomes `UNRESOLVED`, unless it had already failed. The comparison of the triangles is
exact and includes subnormal entries.

The margin must be found in float64, so a condition number near $10^{16}$ or above leaves
every column without a bound. The upper side can exceed the error by the condition number.

Let $w$ be the band width, with $w=n-1$ for a dense matrix, and let $B$ have $m$ columns. One
call takes

$$
\tfrac12 n(w+1)(w+2)+mn(2w+1)
$$

products of Python integers. The checks cover $n\leq4096$ with at most $2^{21}$ products,
such as a dense system of order 128 or a band of width 20 at $n=4096$, each with a few
columns. The limit bounds the number of products and not the time, which also depends on
$n$, $m$ and the size of the integers. A banded matrix is never expanded to $n\times n$. A
larger system has only the tier `Diagnostic`. `lean.check` and `lean.plan`
then raise `Unsupported` before Lean runs and name the limit. An ordinary plan still solves
it and reports its status.

## Evidence for composite matrices

[`lean.Budget`](../reference/interop.md#structax.interop.lean.Budget) derives evidence
for a structured matrix from the evidence of its parts. Start from
`Budget.diagonal` or `Budget.dense` and combine budgets as the matrix is combined. Each
rule evaluates a law proved in `Structax.ErrorBounds` on exact fractions and never forms
an entry of the composite. This is a library for checkers, and the
[Woodbury bound](#positive-diagonal-plus-a-gram) uses it. A budget that you build
runs no Lean process, binds no program and satisfies no request of `lean.check` or
`lean.plan`.

```python
import numpy as np
from fractions import Fraction
from structax.interop import lean

d = np.array([2.0, 3.0, 4.0])
u = np.array([[1.0], [0.0], [2.0]])
budget = lean.Budget.diagonal(d).low_rank(lean.Budget.dense(u))
assert budget.stability.coercivity == 2

rhs = np.array([1.0, 1.0, 1.0])
answer = np.linalg.solve(np.diag(d) + u @ u.T, rhs)
(good,) = budget.solve_errors((d, u), rhs, answer)
(bad,) = budget.solve_errors((d, u), rhs, answer + 0.25)
tolerance = Fraction(1, 10**12)
assert good.forward.decide(tolerance) is lean.Verdict.PASS
assert bad.forward.decide(tolerance) is lean.Verdict.FAIL
assert bad.forward.decide(Fraction(1, 2)) is lean.Verdict.UNRESOLVED
```

Two kinds of evidence have separate types.

* `NormBounds` encloses $\|A\|_2$ from both sides.
* `StabilityBounds` holds a lower bound on the smallest singular value, or a coercivity
  constant $\alpha$ with $A\succeq\alpha I$ for the symmetric part of $A$, or both. Only
  this type has `inverse_upper`, a bound on $\|A^{-1}\|_2$.

A lower bound on the norm is no evidence for the inverse, and
`Stability.norm_lower_alone` gives a singular matrix of norm one. The converse holds, so
some rules use stability as a lower norm bound.

| Rule | Norm | Stability |
|---|---|---|
| `Budget.diagonal` | exact | exact |
| `Budget.dense` | largest column norm, and the smaller of the Frobenius norm and the Schur test | Gershgorin discs with optional positive weights |
| `a @ b` | upper bounds multiply | smallest singular values multiply |
| `a.low_rank(u)`, $A+UU^\top$ | $\|A\|+\|U\|^2$ | the coercivity of $A$ |
| `Budget.block_diagonal` | largest | smallest |
| `a.kronecker(b)` | both sides multiply | singular values multiply, as do nonnegative coercivity constants of symmetric factors |
| `a.kronecker_sum(b)`, $A\otimes I+I\otimes B$ | upper bounds add | coercivity constants add, including a negative one |

A budget has no constructor, and `dataclasses.replace` raises a `TypeError`. Each method also
derives the evidence of its operands again and raises a `ValueError` if a budget stores
anything else. Evidence of one matrix therefore cannot be attached to another. A long chain
of compositions repeats this work at each step.

A premise that does not survive a rule is dropped. An indefinite matrix can have a
positive smallest singular value and become singular after a low-rank update
(`Stability.lowrank_stable_alone`), so that rule ignores `min_singular`. The result then
has no bound on its inverse. The names of the laws are in `Structax.ErrorBounds.Stability`.

`error` encloses the 2-norm distance between the exact matrix and an observed
approximation. `observe` adds the measured error of one operation to the errors of its
operands. It takes the caller's enclosure as given, and refuses one that is only a
diagnostic, has no upper side or has a negative side. `Composition.comp_extends_product`
proves that for a product this gives the `norm_upper` and `error` of the
[product contract](#products-of-rounded-factors). The lower side is the part of the larger
error that the other cannot cancel.

`solve_errors` evaluates the residual $r=b-Ay$ exactly, through the actions of the
original operands. It refuses an operand that differs from the array measured for the
budget. With $M\geq\|A\|_2$ and $N\geq\|A^{-1}\|_2$ it encloses the two errors of each
column.

$$
\frac{\|r\|_2}{M}\leq\|y-x\|_2\leq N\|r\|_2,
\qquad
\frac{\|r\|_2}{M\|y\|_2+\|b\|_2}\leq\eta\leq\frac{\|r\|_2}{m\|y\|_2+\|b\|_2}.
$$

Here $0\leq m\leq\|A\|_2$, and $\eta=\|r\|_2/(\|A\|_2\|y\|_2+\|b\|_2)$ is the joint normwise
backward error. `TwoSided.backward_isLeast` proves that no smaller tolerance admits
perturbations with $(A+\Delta A)y=b+\Delta b$, $\|\Delta A\|_2\leq\eta\|A\|_2$ and
$\|\Delta b\|_2\leq\eta\|b\|_2$. The matrix perturbation may be unstructured. Norms of
vectors are enclosed by rational square roots, within a relative $2^{-63}$.

`Enclosure.decide` returns `PASS` when the upper side is within the tolerance and `FAIL`
when the lower side exceeds it. Otherwise it returns `UNRESOLVED`, and
`TwoSided.unresolved_iff` shows that the enclosure then contains values of both kinds. A
failure certified this way holds for the returned numbers, whatever computed them.

## Checks on the stored bits

[`lean.DyadicCertificate`](../reference/interop.md#structax.interop.lean.DyadicCertificate)
encloses residuals and solution errors in integer arithmetic. A finite float32 or float64
number is $m\cdot 2^e$ with integers $m$ and $e$. Sums, products and comparisons of such
numbers shift an integer, so they avoid the greatest common divisors of `Fraction`.
`Structax.ErrorBounds.Dyadic` defines each check as a Boolean function of the bit patterns
and a witness, and proves that the value `true` implies the bounds. Infinities, NaN and
patterns of the wrong length are refused.

```python
import numpy as np
from fractions import Fraction
from structax.interop import lean

# Lower band storage of a tridiagonal matrix, with one unused entry.
band = np.array([[4.0, 4.0, 4.0], [1.0, 1.0, 0.0]])
a = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
shift = 2.0
lower = np.linalg.cholesky(a - shift * np.eye(3))
factor = np.array([np.diag(lower), [*np.diag(lower, -1), 0.0]])
certificate = lean.DyadicCertificate.shifted_cholesky(band, factor, shift, banded=True)
assert certificate.stability.coercivity > Fraction(19, 10)

rhs = np.array([1.0, 2.0, 3.0])
answer = np.linalg.solve(a, rhs)
(column,) = certificate.solve_errors(rhs, answer)
residual, forward = column.enclosures
assert forward.decide(Fraction(1, 10**14)) is lean.Verdict.PASS
assert column.tcb_tier is lean.TcbTier.INDEPENDENTLY_CHECKED
column.verify(band, rhs, answer)
```

| Method | Established |
|---|---|
| `residual(a, b, y)` | $\|b-Ay\|_2$ for each column and a matrix of any shape |
| `diagonal_solve(d, b, y)` | the residual and $\|y-x\|_2$, from a separate error bound for each row |
| `shifted_cholesky(a, l, shift)` | $\|A-\sigma I-LL^\top\|_2\leq\delta$, and therefore $A\succeq(\sigma-\delta)I$ |
| `certificate.solve_errors(b, y)` | the residual and $\|y-x\|_2$ of each column, through the same $\sigma-\delta$ |

The bound $\delta$ is the largest absolute row sum of the defect. For a band of width $w$
this takes $O(nw^2)$ products. `shifted_coercive` needs no property of $L$, so $L$ may come
from a rounded factorization and a success flag proves nothing. Pass `defect=` to have a
bound of your own checked. One that is too small raises a `ValueError`.

Quotients such as $|r_i|/|d_i|$ and $\|r\|_2/(\sigma-\delta)$ are rarely of the form
$m\cdot 2^e$. The code that proposes a bound rounds them outward to 64 bits. The check does
not divide. It multiplies the proposal by the denominator and compares. For
`diagonal_solve` this happens in each row, so the enclosure does not grow with the condition
number.

A certificate keeps the bit patterns and its witness. `verify` compares arrays with them, and
each method that uses a certificate evaluates the check again. The `trusted` property lists
what remains: Python integers, the Python copy of the check and the view of array memory as
bits. `column.replay("lean")` removes the first two for a small instance. It writes the check
on the literal bit patterns to a Lean file and proves it with `decide +kernel`, so that the
Lean kernel reduces it to `true`. The returned
[`KernelReplay`](../reference/interop.md#structax.interop.lean.KernelReplay) has the tier
`KernelReplayed`. An audit admits only `propext`, `Classical.choice` and `Quot.sound`, which
excludes `native_decide`. A replay usually takes 10 to 20 seconds, most of it to load Mathlib, and covers at most 256
stored numbers.

A certificate that you build binds no program and satisfies no request of `lean.check` or
`lean.plan`. The contract for [definite solves](#definite-solves) describes the
requests that use one. Its enclosures can enter a `Budget` through `observe`. The `Fraction` arithmetic of `Budget` and
of the diagonal checker stays separate, and the tests compare the two.

## Selection with a proof requirement

The shared program runs once. Under the default requirement, every selected output
must meet one of the [contracts with a bound](#conditional-error-bound-contracts). Other outputs retain their ordinary
checks. The full program must use the supported core array operations.
For each selected output the proof follows all live instructions for its
value, guards, status and diagnostics. Using a different RHS slot fails
even when the arrays have equal values. The fingerprint binds the complete
program, input layout including aliases, and output selection. Changing
the proof request starts a fresh search. Ordinary `stx.plan` and
`stx.compute` keep their existing caches and work without Lean.

The search enumerates feasible policies within `limits.search_budget` and
prices the final instructions after sharing and fusion. The default forward
order uses action calls, FLOPs, stored entries and instruction count.
A hardware cost model replaces the first criterion with estimated seconds.
For `optimize="joint", wrt=(b,)` the cost includes one reverse pass for
the bound right-hand side `b`. Omit `wrt` to price every differentiable input.
As in [ordinary planning](../guide/planning-and-limits.md#choosing-the-optimization-objective),
the joint objective uses combined FLOPs or the sum of estimated times under
a hardware profile. Both objectives require the same forward proof.
The certificate makes no claim about the reverse pass.

All programs pay for their own numerical checks. Each eligible program also
reports `selected.rational_entries` as the total number of solution entries
and distinct product elements to check. For a product this counts each input
and arithmetic result once, even across multiple outputs. The final comparison
to the returned vector is an additional pass. Identical outputs share the pass only when their
coefficient slots, RHS, value, status and diagnostics agree. Each distinct
coefficient also requires a pass over its factors. This count is reported separately
because arbitrary precision time depends on the bits of the data.
`selected.report.check_seconds` measures offline checking, including translation.
It enters no price. The costs of each attempt are recorded apart:

| Field of an attempt | What it counts |
|---|---|
| `forward_flops` | Forward work of the final shared program, including its numerical checks |
| `check_flops` | The part of `forward_flops` that each run spends on numerical checks |
| `reused_flops` | Forward work that separate programs for the outputs would repeat |
| `reverse_flops` | One reverse pass, zero for `optimize="forward"` |
| `check_seconds` | Offline time spent on translation and Lean |

Different policies can assemble the same final program. They share one attempt, and
`report.programs` counts the distinct programs among the `report.priced` policies.
`max_attempts` (default 16) bounds the number of final programs submitted to
the verifier, including unsupported translations. `timeout` (120 seconds)
bounds search and checking together. Expansion and assembly check the deadline
between stages and candidates. A large tuple can exhaust the deadline while
ranking alternatives, before Lean starts. If a suitable program already
exists, `lean.check` verifies it without enumerating alternatives.
Each Lean process receives the remaining time,
also capped by `attempt_timeout` when supplied. These budgets are independent
of the planner's resource and exploration limits.

Inspect `selected.report.attempts` for each price, outcome and reason.
For example, in the four-rule regression a division without a guard costs
259 FLOPs and fails translation. A guarded multiplication costs 273 FLOPs
and Lean rejects its equation. The reciprocal implementation costs 275 FLOPs
and passes. The 285 FLOP alternative needs no checker call. An earlier timeout
leaves `report.optimal` false even if a later policy succeeds, and `report.undecided`
lists the attempts without a verdict. An optimality
claim covers the generated policies under the chosen checker and objective.

An unsupported query raises `Unsupported` before search. A
`lean.VerificationError` carries a report and a `reason` of
`checker_unavailable`, `timeout`, `attempt_limit`, `no_joint_policy` or
`exhausted`. Exhaustion means all attempted policies failed, leaving open
whether some other implementation could work. Within the report,
`unsupported` means translation failed, `rejected` means Lean rejected
the candidate, `timeout` means that no verdict came within the time or resource
limits and `unavailable` means that the checker did not run or broke its protocol.
A rejected program can still be mathematically correct, since each contract covers
fixed forms of the calculation. Ordinary planning and search budget errors remain distinct.
Every failure leaves the request without an executable.

The same request also selects among programs for a
[Kronecker pencil](lean-proofs.md#checking-a-kronecker-pencil). For the product and the solve in
the evidence table, the factored program is the cheapest one and is accepted first,
with or without a limit on dense storage. The default request does the same for a
[contraction and a solve of it](lean-proofs.md#checking-a-tensor-contraction-and-a-solve-of-it).

For a Woodbury solve and logdet, the proof covers the pair as one program.
It follows both values, their statuses and
every use of the shared factor after fusion. A checked solve therefore cannot certify
the determinant beside it, and `outputs=(0,)` narrows the report without exempting
the determinant from the proof. The promises in the query are part of the fingerprint.
`selected.explain()` lists each promise that no call can establish, such as positive
definiteness of a full matrix that the program never factors.

The contract assumes exact kernel equations for the factorization and substitutions,
as in [checking an existing solve and logdet pair](#woodbury-solve-and-logdet-pairs).
It makes no claim about rounding or about the reverse pass, even when
`optimize="joint"` includes that pass in the price.

## Statement comparison with Comparator

A proof can still typecheck if a generator weakens the claim. Structax uses
[Lean Comparator](https://github.com/leanprover/comparator#deprecation)
to compare seventeen declarations against a fixed reference. The reference project
loads the diagonal models and error bounds from commit `d950540`, the typed
IR from `47b1191` and the Woodbury, kernel and logdet modules from
`43b30cd`. The candidate
uses the current library and the source emitted for the same queries. Lake
compares the elaborated statements and follows definitions they depend on.
Proof scripts may differ. The default Lean kernel replays the candidate proof
with only `propext`, `Classical.choice` and `Quot.sound` permitted.

| Example | What the comparison covers |
|---|---|
| Real diagonal solve with two right-hand sides | The selected equation, column status and conditional bound |
| Diagonal of an inverse product sharing one input with the solve | Ordered factors, observed intermediates, status and conditional bound |
| Product of two 2 by 2 matrices applied to a vector | Equality of the two contraction orders from the checked program |
| Matrix of size 20 by 20 applied to a vector | Equality of the final register and the matrix applied to the input |
| Both actions in one program | The general soundness theorem and the typed query, instructions and output checks for the selected plan |
| Rank-two update with three RHS columns | The row permutation contract, composition across the core solve, the selected SSA and conditional premises |
| Pivoted LU shared by solve and logdet | The two input factors, parity, log magnitudes and separate status paths |
| Cholesky shared by solve and logdet | The transpose pair, two substitutions, doubled log diagonal and conditional promises |

The first two examples contribute two declarations each. The general solve
and product bound theorems and the two matrix action checks bring
the total to eight. The shared actions add `Structax.IR.sound` and `Typed.checked`.
The update adds `Structax.IR.PivotedSolve.solve`, `Structax.IR.Woodbury.sound`
and `Update.checked`. The two joint cases add
`Structax.IR.Woodbury.Joint.logdet`, `Structax.IR.Woodbury.Joint.sound`,
`LUPair.checked` and `GramPair.checked`.
Both action theorems follow from `Typed.checked` for the same two-output program.
The Python translator, input binding and floating-point kernel implementations
still need separate validation.

To reproduce the check, use a full Git checkout containing all reference commits
and a Linux system with `elan` and a working `bubblewrap` sandbox. From the
repository root run

```bash
(cd lean && lake exe cache get && lake --wfail build)
uv run --locked python -I scripts/comparator/check.py
```

The check requires six distinct rejections. One candidate adds a premise,
one changes the failure code while preserving the success equivalence, and one
uses a forbidden axiom. The fourth reverses the order of the matrices in both
the query and the program. Those two still agree with each other, so the
independent statement matters. The fifth changes the Woodbury theorem to
require exact triangular solves even on failed columns. This excludes failures
from its guarantee and must be rejected even though its proof still compiles.
The sixth requires a valid factorization even for a failed Gram logdet.
A build failure or missing sandbox fails the check.
CI runs the comparator in a separate job that receives Lean source from the
Python job. CI pins the Python emitter separately from the comparator so that
an API migration can preserve the emitted source byte for byte. Review the [challenge](https://github.com/nkiyohara/structax/blob/c021b5c/scripts/comparator/Challenge.lean)
and the reference definitions before changing the pinned revision.
