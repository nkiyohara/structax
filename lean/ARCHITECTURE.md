# Lean verification architecture

These contracts bind every change to `structax.interop.lean`, the library in `lean/`, its
checkers and its pins. They extend the [Core Charter](../ARCHITECTURE.md#core-charter) with
equal force. What each checker proves for users is in
[Lean verification internals](../docs/concepts/lean-verification.md), and how to use one is
in [Lean proofs](../docs/concepts/lean-proofs.md).

| You want to | Read |
|---|---|
| Move code across the Lean boundary | [Import boundary and shared core](#import-boundary-and-shared-core) |
| Change what a guarantee or a tier means | [Guarantees and evidence](#guarantees-and-evidence) |
| Change a checker or add one | [Selection with a checker](#selection-with-a-checker) and the section of its query |
| Change a bound | [Error bounds and numerical evidence](#error-bounds-and-numerical-evidence) |
| Prepare a release | [Verification requirements](#verification-requirements) |
| Touch `COMPARATOR`, `COMPARATOR_EMITTER` or `LEAN_BASELINE` | [Protecting the Lean checks](#protecting-the-lean-checks) |

The independent `COMPARATOR` pin stays fixed until the reviewed re-pin in
[#144](https://github.com/nkiyohara/structax/issues/144).

## Lean verification boundaries

### Import boundary and shared core

* **One-way dependency.** No module outside `interop.lean` may import it or
  name it. This includes the other interop adapters, imports inside functions,
  type-only imports, attributes and strings such as `getattr(interop, "lean")`.
  The only reference is the lazy entry in `interop/__init__.py`. An
  import-linter contract rejects the static imports and `test_layers.py` rejects
  every form, so the package can move to its own distribution without changes to
  core modules.
* **Structax.IR** is the sole shared execution-verification core. Put new
  execution syntax and interpreters in `lean/Structax/IR.lean` or
  `lean/Structax/IR/`. Connect them to the shared program semantics in a
  soundness statement. Derive query specifications from the original layout
  independently of the SSA. Use the shared operation decoder, register
  emitter and status templates. Review changes to internal checker entry
  points and to `structax.interop.lean.__all__` with the code owner.
* **One status lowering.** `interop.lean._status` lowers the initial status,
  pointwise joins and scalar reduction for the diagonal and Woodbury
  checkers. Each checker names only its observation sites. Static arguments
  are compared by type and value.

### Frozen diagonal specifications

* **CheckedSolve.lean and CheckedProduct.lean** are frozen diagonal
  specifications. The gate follows imports from the Comparator challenge
  at the pinned revision, using Lean's header parser on that revision.
  Every reachable Structax file must pass `git diff --exit-code` against
  that pin. Only this immutable closure can supply existing specifications
  outside the core. The gate enumerates elaborated declarations, checks
  evaluator types and follows statement dependencies through definitions.
  There is no exception ledger. `Structax.IR.MBridge` derives both frozen
  bounds through a query boundary in the core. Each checked diagonal output
  proves its frozen bound directly and through that bridge. The bridge runs
  through `Structax.IR.sound`, `Program.run` and the reciprocal kernel. The
  solve uses only the status of the frozen contract and an emitted kernel
  identification. The product lowers its term into the IR. A test follows
  each bridge's dependencies to the shared core, with the frozen derivations
  as its failing control.
* **TightDiagonalBounds.lean** adds consequences of the two frozen contracts
  and changes neither. Put sharper numerical statements about a checked
  diagonal output here. The module defines no interpreter. A product term
  enters through its frozen `read` and `budget`. Each checked output emits and
  audits its `tight` theorem beside `bounded`. State whether a perturbation
  applies to the composed coefficient or to one of its shared factors.

### Error bounds and numerical evidence

* **Error algebra.** `ErrorBounds.Stability`, `ErrorBounds.TwoSided` and
  `ErrorBounds.Composition` add to the frozen `ErrorBounds` modules and change none of
  them. Keep `NormBounds` apart from `MinSingular` and `Coercivity`, and from
  `StabilityBounds` in Python. A lower norm bound may enter only the denominator of a
  backward error or another norm bound. A rule of `certification.budgets` evaluates one of
  these laws on the evidence of its operands. It reads no entry of the composite, and it
  returns no stability evidence when a premise is missing. Add a Lean counterexample for each
  premise that a rule refuses to drop. Rules are structures and definitions, since a new
  syntax tree would need an interpreter outside `Structax.IR`. A budget binds no program. A
  checker that uses one still has to establish the program, its operands and its status.
* **ErrorBounds** proves implications under explicit numerical assumptions.
  Check the premises again for each call and column. A threshold such as
  `solve_tolerance` or a multiple of dimension times machine epsilon can
  guide acceptance. Reporting a bound requires a separate proof and
  observations of the returned bits. Keep probabilistic evidence outside
  deterministic certificates and runs.
* **Dyadic checker.** `ErrorBounds.Dyadic` defines Boolean checks on bit patterns and proves
  that `true` implies bounds on real norms. `interop.lean._dyadic` evaluates the same
  conditions on Python integers. Keep the two in step, and keep every witness untrusted:
  code that proposes one may round, and the check alone decides. Never divide in a check.
  Multiply a proposed quotient by its denominator, as `truncated_reciprocal_alone` shows
  why a rounded reciprocal is no substitute. `_bounds` and `certification.budgets` stay on `Fraction` as
  the independent reference for differential tests, so do not route them through this
  module. `KernelReplayed` is issued in one place, after the Lean kernel has reduced the
  check on the literal bits with `decide +kernel` and the axiom audit has passed.
  `native_decide`, compiled Lean and an external program remain `IndependentlyChecked`.

### Gram updates and definite solves

* **Positive diagonal plus a Gram.** `interop.lean._gram` reuses the program proof of the
  low-rank solve and adds `ErrorBounds.WoodburyCertificate.of_query`, audited as `bounded`.
  Admit it only when both factors of the update read one input slot. Evaluate the residual
  of the original system on the returned bits through a `Budget`. Never use the residual of
  the core, the success flag or an entry of the Gram as evidence. Keep the premises of exact
  kernels with the exact agreement, since the bound does not need them.
* **Definite solves.** `interop.lean._shifted_cholesky` applies the dyadic checks to a dense
  or banded solve. `ErrorBounds.ShiftedCholesky.certifies` is proved for every set of bits
  before execution, and each call evaluates its checks. The contract covers the returned
  numbers and not the program, so the checker sets `_agreement = False` and an exact
  request is refused. Only a positive margin of the shifted defect is evidence of
  definiteness. Compare both stored triangles by their words, and take the residual from
  the original matrix, never the shifted one. Beyond `MAX_ORDER` or `MAX_PRODUCTS` a
  separate checker of tier `Diagnostic` admits the query, so that every request refuses it.

### Guarantees and evidence

Each checked object's `guarantees` tuple follows its selected roots in query
order. `Guarantee.EXACT` covers forward algebra and status wiring under the
stated assumptions. `Guarantee.BOUND` adds a conditional bound for successful
results. A checker with `_agreement = False` has the bound alone. A bound request cannot silently accept exact agreement alone.
`explain()` and `repr` show the assumptions and trust per output. Floating-point
rounding inside the computation and derivatives remain outside these contracts.

`lean.check` checks an existing plan. `lean.plan` searches for a plan under the
same proof requirement. Both default to `require="bound"` and return the
`Checked` interface. Before lowering or running Lean, `_dispatch` chooses
a checker from the query and compares its guarantee and trust tier with the
request. When several checkers admit the query, prefer the requested guarantee.

Register new checkers in `_dispatch._CHECKERS`. State the guarantee, tier and
unmet premises. Add a checker to `_planning._SELECTABLE` when selection supports
it. Keep per-query classes internal. The Gram checker must consume the same
exact agreement theorem as the general Woodbury solve and separately check
uniqueness and both sides of the forward and backward errors.

Keep capability apart from establishment. `guarantees` and `bound_available`
describe the program. `VerifiedRun.bounds` and `bound_established` describe one
call and are computed again each time. A failed column has no bound, and no flag
is attached to `Result`. An `Enclosure` holds an exact value, a lower bound and
an upper bound apart from the threshold of a test. `ProbabilisticCertificate` is
reserved for stochastic evidence. Define it together with its first use.

Report the request, exact acceptance, SSA binding, availability of a bound
obligation and establishment on the observed call separately. Record the
floating-point profile, bound direction, exactness, probability, assumptions
and trust. Use `Diagnostic` for unverified evidence, `IndependentlyChecked` for
independently checked obligations with explicit trust in the runtime checker,
and reserve `KernelReplayed` for replay of an individual instance in the Lean
kernel. The per-call rational checks of a `Checked` program run in Python. Only
`DyadicCertificate.replay` issues `KernelReplayed`. Diagnostic evidence
satisfies no request.


## Checkers

### Selection with a checker

* `planner.verification` takes a checker callback. Only an explicit request
  in `interop.lean` binds the diagonal solve, product, Woodbury, Kronecker pencil
  or mixed tensor obligations. Choose the contract from the query and the requested
  guarantee, before any program exists, and prove a Woodbury solve and logdet together.
  Keep every policy
  through final assembly, including equal-price alternatives, and apply
  resource limits before checking. Rank the shared program with its checks
  and optionally price the selected reverse work. Attempt each distinct final
  program once. Report runtime checks, work saved by sharing and offline checking
  apart from the price. A rejection advances within the budget. An earlier timeout precludes an optimality claim.
  Bind evidence to the program, input layout and selected outputs. Keep
  ordinary compilation and caches independent of the verifier.
* Bind each observed product intermediate to its instruction in the final
  shared program. Check its operands and order against the query. Observe
  selected arithmetic once per execution before last-use release. Account for
  repeated operand edges separately, including the product of both error
  bounds and the local multiplication error. Missing observations invalidate
  dependent outputs. An emitted theorem alone cannot discharge a runtime check.

### Checkers for diagonal and dense action programs

* Decode the shared Lean SSA fragment in `interop.lean._operations`. Check the
  result type and axes before choosing a representation. Keep query semantics
  independent. A symbolic equation without a proof remains a gap. The checked
  diagonal contracts also require evidence about status and observation sites.
* `Structax.IR.DiagonalKernel` binds a reciprocal kernel's result as a
  diagonal register ahead of the inputs. `Expr` gains no pointwise division.
  The kernel equation is a premise only when the divisor check passes, and
  the guarded kernel discharges it. `Structax.IR.MBridge.compose` joins exact
  agreement on a successful column with the rational test on the returned
  bits. It never takes the test alone as sufficient: the exact entries come
  from `Program.run` on the returned register through `IR.Agrees`, and the
  coefficient and RHS from the original inputs.
* The dense action checker lowers the input layout and the frozen final program
  independently. `Structax.IR` owns the dense operator laws, register types,
  normalization and soundness proof. Keep the tested arithmetic register
  explicit on every guard, status and output mask. The checker quantifies over
  the column observations. Python still validates their SSA encoding, the
  NaN sentinel, the common dtype and core kernel identity. Only a successful
  kernel check can issue an executable. Recheck the binding before every run.

### Checkers for Woodbury and block solves

* The Woodbury solve checker reuses the same scoped registers in two regions.
  The first computes the small system and its projected RHS. One pivoted
  solve binds the additional result available to the second. Require a
  single packed LU, the same row map for the RHS and two linked triangular
  solves. The Lean proof derives the original equation per successful
  column under those kernel contracts and a nonzero diagonal. No exact
  kernel premise is required on failure. Bind each residual term to the
  returned register and match the numerical predicates and their SSA inputs
  before interpreting the status joins. A numerical success code alone cannot
  certify exact kernel equations or a floating-point bound.
* The joint Woodbury checker binds a solve and logdet to the same coefficient,
  including the identities of its input slots. One factorization witness
  interprets both regions and the scalar reductions. Bind the permutation
  sign to the actual LU gather. For Cholesky require a positive diagonal,
  a transpose pair and the same lower factor in both substitutions. Validate
  the prior checks, guards, reported statuses and masks for both outputs.
  Logdet never depends on a successful substitution. Keep a whole-matrix
  positive-definite promise explicit on the LU route, since determinant
  sign alone cannot prove it. Comparator pins both joint queries and the
  conditional scope of their premises.
* `Structax.IR.Factor` separates a factorization witness, the row map and
  two triangular factors, from each substitution that reads it. The frozen
  `PivotedSolve` splits definitionally into one of each, so the Woodbury
  solve and both pairs consume the shared contract unchanged.
* The block checker lowers a 2 × 2 block solve into one frozen program over
  a start scope. The scope holds the five substitution results, the RHS row
  blocks, zero padding and the identity. Bind each substitution to the guarded
  copy and row map of its own LU, recover concatenated blocks only through
  exact slices, and require residual terms to read slices of the returned
  register. `Structax.IR.Block` keeps the Schur complement and elimination
  identities with the plan. It checks both orientations against the original
  block equation and checks that each use reads the checks of its factors.
  A regular pivot factor is a premise. The Schur factor is only used for its
  substitution.

### Checkers for Kronecker pencils and mixed tensor plans

* `Structax.IR.KroneckerPencil` binds each array cast of a two-term Kronecker
  pencil as a start register. A `View` states which entry every index reads.
  The checker compares it with the one that its role fixes: the grid of the
  operand, the exchange of both axes or the flattened term. A reshape in place
  of an exchange has the same shape when both axes have equal size, so compare
  the view and never the shape alone. Decide the views, the arithmetic and the
  checks in three separate theorems, so that a rejection names its reason.
  Lower a product and a solve by kind of query inside `lean.check` and
  `lean.plan`, with no public checker of their own. Read the terms, factors and
  orientations from the query. State the contract with Mathlib's
  `Matrix.kroneckerMap` and `finProdFinEquiv`, independently of the module. A
  product has no kernel premise. A solve assumes the factorizations, the
  triangular equations and the reciprocal on a successful column. That NumPy
  moves entries as a view states remains trusted.
* `Structax.IR.MixedTensorPlan` relates one register to two public outputs, a
  Kronecker contraction and a block diagonal solve of it. Read the workload, the
  row regions and the output order from the query before any instruction. Link
  every use of the shared register, every region and every status edge to its
  role, and refuse an instruction that no output needs. Keep exact agreement
  (`Plan.sound`), which assumes exact kernels, apart from error transfer
  (`Query.transfer`), which holds for any returned array. The bound of a call
  evaluates the laws of `lean.Budget` on the original operands and the returned
  arrays. Never read the shared register for it: `intermediate_alone` shows that
  evidence about the contraction says nothing about the solve. A solve without
  stability evidence has no bound and reports `UNRESOLVED`.

## Verification requirements

Use the [ca243bb workloads](https://github.com/nkiyohara/structax/tree/ca243bb/tests/architecture)
as the baseline for [release review](https://github.com/nkiyohara/structax/issues/41).
Ordinary planning and execution must work without Lean. An explicit verification
request succeeds only if every requested output meets every requested condition.
Distinguish an unsupported translation, a rejected proof, a missing checker,
a timeout and exhausted candidates. Never fall back to ordinary execution.

| Path | Required evidence |
|---|---|
| Selection with `lean.plan` | Real NumPy diagonal solves and products, and a tensor contraction with a structured solve of it. Compare against independent enumeration, reject a cheaper invalid program and refuse an empty feasible set under both objectives. A solve with a positive diagonal plus a Gram also needs both sides of each error to bracket the exact one, and the refusal of every column whose premises fail. Under `require="exact"`, apply the same requirements to the Woodbury solve, the shared solve/logdet pairs and the product and solve of a two-term Kronecker pencil. |
| Checking a chosen program | Typed dense actions, a pivoted Woodbury solve, both shared solve/logdet pairs, a 2 × 2 block solve through two shared factorizations, and the product and definite solve of a two-term Kronecker pencil, and a contraction shared by its own output and a block diagonal solve. Bind the exact final program, including status, guard and mask for each output. |
| Conditional numerical bounds | Preserve the solve implications and observed product transfer. Keep repeated uses, cross terms, returned precision, original-system checks and failure isolation. Evidence for an intermediate never certifies a final output. For a definite solve, compare both sides with the exact error in both dtypes and storage formats, and refuse an asymmetric, singular or indefinite matrix, the residual of the shifted matrix and a system beyond the size limit. |

Record one entry per requested public output and verification path. Keep
internal values separate. Report references, generated source, Lean
acceptance, executable binding, caller premises, runtime evidence, arithmetic,
error bounds and derivative scope independently. Publish unsupported cases
with reasons. Preserve the successful
checks and record future improvements on the path that made them.

Track the original query independently of lowering. Preserve input aliases,
types, constants, kernels, shared factor definitions and uses, and dependencies
of each status. An unchecked saved value needs an explicit premise before it
can support a conclusion. Recheck restored programs against the verification
environment, including Lean, Mathlib and the permitted axioms. Re-evaluate
value-dependent conditions on every call. Never persist an execution's
success as evidence for new data. The IR, checked execution interfaces and
evidence formats remain experimental. A checked execution freezes its own
program. Future derivative programs can choose different methods or recompute
values without inheriting forward proofs.

The fixed examples use reference statements written from the queries
independently of the Python translator and register emitter. Review changes to
these statements and their dependencies. Keep the comparison and rejection
checks automatic. The Woodbury verifier matches residuals using the same
`checks.backward_error_metrics` and `checks.solve_tolerance` as the execution
path. Their numerical correctness remains a trust assumption.

General
derivative and rounding proofs have no target release. The AD requirements
and the five extension checks stay in force.

## Protecting the Lean checks

When the comparison base predates the verification cases, CI also compares
test obligations against `LEAN_BASELINE`. The Lean job runs the emitter pinned by Git blob
in `COMPARATOR_EMITTER`. When migrating the Python API, compare its output
byte for byte with the previous emitter on its original library. Keep the
independent `COMPARATOR` revision fixed. A fresh `comparator` runner checks the JUnit results with the case
list at `LEAN_BASELINE`. It uses the reviewed driver, challenges and Lake
configuration. Publication checks the current
mandatory Lean cases in its own report before building. Keep all eight
selection and Woodbury checks and the twelve malformed pairs, including their
inputs and expected outcomes. Reject a wrong factor of the same shape, a
residual on a recomputed copy, swapped columns or outputs, exchanged failure
codes 2 and 3, stale bindings and a disabled verifier. Accept valid new values
with fresh checks. The number of executed cases alone cannot establish this.

The comparator builds the candidate under bubblewrap and compares the
elaborated statements and their definitions against an independent export.
Require kernel replay and all six
negative controls, including a coordinated change to the dense action query
and its implementation and unconditional kernel premises on a failed solve
or log determinant.
Review changes to the reference, inputs, targets and permitted
axioms before advancing the workflow pin. The generator and the correspondence
between the selected Python execution and its Lean encoding remain trusted.
