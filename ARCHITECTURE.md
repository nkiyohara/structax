# Architecture and review

## Core Charter

### Keep strict (core identity)

- Respect formation `Limits` throughout planning and execution, including
  `max_dense_entries`, `max_flops` and `working_dtype`. Preserve operand identity
  and share factorizations when the same work serves multiple outputs.
- Preserve `Status` codes, meanings, masks and per-column failure isolation.
  Never add hidden jitter or report success for a silently modified problem.
  Keep `verify_residuals=True` by default for single solves.
- Sanitize failed branches of `stx.recover` before differentiation. Their gradient
  contribution must be zero and no `NaN` may leak into a selected branch.
- Keep `stx.certify` opt-in and Lean-free. Evidence at `TcbTier.DIAGNOSTIC`
  satisfies no verification request.
- Enforce layering with `lint-imports` and `test_layers.py` with zero exceptions.
  Keep the independent `COMPARATOR` pin fixed until the reviewed re-pin in #144.

### Practical-range AD policy

Require accurate JVPs and VJPs for supported differentiable problems with
nonzero magnitudes in `1e-100..1e100` for float64 and `1e-15..1e15` for float32,
subject to conditioning and representability. Outside these ranges fail closed
when a derivative cannot be supported. Surface the failure and preserve isolation
of unaffected columns. Universal accuracy across mixed columns at `2*tiny` and
`0.375*fmax` is outside this guarantee. Retain existing extreme regression tests
and enforce value-path underflow checks at every scale.

## Import boundaries

The foundation in `errors`, `fields`, `limits` and `result` owns value records and
contracts. It can load without importing the planner, families, JAX or PyTorch.
The backend package supplies array operations and result handling. Kernels
describe shapes, work and region arguments. A caller provides a context-local
`ProgramBuilder` to emit symbolic instructions. IR and search build on that
interface. New structure-specific decisions belong in rules or providers.

`tests/architecture/test_layers.py` checks imports inside functions, package
initializers, type-only imports, private names and runtime cycles. The same
graph resolves literal dynamic imports. Computed loaders, cross-package
private imports and runtime cycles fail the check. Framework imports belong in
the backend and interop packages, including compiler capture. Imports from
the foundation cannot reach a native framework even through intermediaries.
A consumer may call adapter operations. Native framework imports in any
consumer and selection by backend name fail the architecture checks. The planner,
e-graph and IR must have no import path to a concrete provider. Provider-owned
rules supply structure-specific behavior through the selected library. The numerical domains use backend operations and
capabilities. Kernel binding may record a backend name for identity and
diagnostics. Each backend declares its own native capabilities. Each violation is
reported with its module and site. There is no exception ledger.

Each current family declares direct prerequisites once in
`src/structax/families/families.toml`. Include empty lists. Derive the order
by topological sorting and validate actual direct imports even for dependencies
already reachable through another node. The same graph drives isolated import,
execution, differentiation and checkpoint tests. Integrations declare qualified
direct prerequisites in their own section of the manifest.

The three knowledge packages `families/`, `generic/` and `functions/`
are independent, including indirect imports. Put shared form witnesses,
differentials and numerical helpers in `calculus/` only if multiple providers
need them. Importing that package cannot activate a provider catalog.
Each family's implementation lives below its declared package. The public
catalog in `structures.py` imports its builders directly from the providers. Extension code should use
`structax.families.<name>` for family types and rules. For example, replace
`structax.structures.sparse_direct` with `structax.families.sparse.direct`.
The catalog is a leaf of the import graph and has no implementation submodules.

## Public API before 1.0

Before 1.0, reviewed releases may change root exports, public namespace
`__all__` lists and function or constructor signatures to improve consistency,
correctness or usability. For every public API change, assess compatibility,
update the current release's inventory in `tests/architecture/test_public_api.py`,
add migration guidance in `docs/guide/migration.md` and include regression tests.

Changing any of the following numerical contracts requires a separate design
and review.

- The integer codes, meanings and masking behavior of `Status`, including
  per-column failure isolation.
- The semantics of `stx.recover`. A single checked record can recover individual
  columns. A composite carry accepts a batch lane only if every stored check in
  that lane succeeds. The fallback must match the candidate's structure,
  metadata, shapes, dtypes, backends and devices.
- The `PyTreeDef` of an `OnlineGaussian` stays invariant for its lifetime after
  initialization, including across updates.
- Plans must respect formation limits, including `Limits.max_dense_entries`.

Plan selection, cost estimates, `explain()` wording, saved plan formats and
the internal leaf layout of `OnlineGaussian` may change between releases.
Rebuild saved plans from their queries when upgrading. The experimental APIs
in `stx.interop.lean` and `stx.api.experimental` and the `__all__` lists of
extension modules such as `structax.operators`, `structax.queries` and
`structax.functions` carry no compatibility guarantee.

The [v0.6.0 migration table](docs/guide/migration.md) lists all 138 moves. The leaf
catalogs in `structures.py`, `tensor_ops.py` and `linalg.py` re-export the
original definitions. Keep dispatch registration available on direct imports.

## Search state

A fusion proposal owns an independent expansion, including the equality graph,
rewrite budget, retained forms and varied inputs. Commit that expansion only
when the proposal succeeds and its search finishes. Active goals collect
refusals locally. Completed goals expose immutable tuples. When projecting a
group, bind the published goals to the accepted graph and saved input slots.

Only the original search may resume a suspended saturation iterator. A
derivative uses a separate lookup index with the same storage identities and
proof witnesses. Interning a derivative view cannot change the cached plan.

## Transform state

A compute boundary owns the builder and its binding and execution functions.
Dynamo reads argument fields and captures as graph inputs. Never store an
argument table or a compiled trace on the boundary. Keep error propagation
local to a compilation. A compiled query builder must be pure. Move opaque
state into explicit tensors, ordinary records or registered PyTrees.

Each transformed `PyTreeNode` has one declared slot for its reconstruction
layout. Static fields belong in native metadata. A dynamic field can contain
both arrays and literals. Preserve its original literal paths, including when
a transform substitutes zero or `None` for an array. For structures that
preserve sharing, translate slots between native registries using a distinct
marker per occurrence. Reject a translation that loses or duplicates a slot.
Copy only declared fields when editing structure so a new alias pattern can
be inferred. Keep arrays out of layout metadata.

## Execution and extension

### Kernels and backends

* Each backend publishes a sealed table of native routines. Each provider
  lists its declarations in `KERNELS = Kernels(...)`. A decorator creates
  the declaration. Only explicit composition adds it to a library.
  `api/defaults.py` assembles the installed library. The combined table
  belongs to a particular library, backend and requested mode.
* Use `promote_inexact` for arrays whose declaration uses `inexact`. This
  keeps integer inputs from widening a float32 computation at execution.
  For a kernel with a differentiable linearization, `apply_jvp` accepts
  inexact array inputs and a tangent function of inputs, directions and
  outputs. Return one direction per output and `None` for exact statuses.
  The backend transposes the same map in reverse mode. Apply storage
  projections such as the active triangle of R before this boundary.
  The separate `implicit` contract handles solver-specific pullbacks.
* Recursive numerical functions use `@k.subprogram`. Pass arrays positionally
  and hashable options by keyword. Share bodies of equal static signature,
  charge the work on every invocation and preserve status propagation.

### Operators, factored forms and equivalences

* `Operator` exposes traversal and optional numerical capabilities. New
  composites implement `action` and `action_variation` through the supplied
  operand callbacks. A missing cost can be derived by tracing an implementation.
  Missing numerical evidence stays unknown. Test each new operator with a
  representative in `tests/support/operator_cases.py`.
* A `FactoredForm` identifies a representation. Use `@recognition` to read
  existing parts, `@factorization` to compute them and `Plan.factorizations`
  to inspect selected witnesses. Providers in `families/` export
  their builders, kinds and immutable `RULES`, `KERNELS` and `CODECS` collections.
* Keep structural equivalences free of numerical work. Forming a shared
  product belongs in the candidate graph. Check the assembled program
  including residuals, verification and individual output statuses. The
  explicit `select_dag` interface reports bounded incumbents separately
  from optimality over the generated set.

### Limits, objectives and plan selection

* A rule may use `ir.trace.checked_input` before division or a logarithm
  only when a separate check rejects every substituted entry. Candidate
  ranking then follows the original operand, as it does for a status guard.
  Ordinary `where` branches still contribute to the numerical score. The
  assembled program charges the entire mask and its dependencies against
  limits and includes them in its cost report.
* Default to `optimize="forward"` and skip dependency tracing. For `joint`,
  bind zero-based `argnums` to the public signature before a builder runs.
  Exclude a bound receiver. Use `wrt` for operand identities on direct queries.
  Backend adapters propagate array dependencies.
  Record every source path before merging aliases. Distinguish a constant
  from an opaque dependency, widen a nonempty selection conservatively and
  keep the known paths. Only the experimental API accepts explicit edges.
* Keep feasible contraction orders through joint and verified selection
  within the search budget. Charge shared forward work and one selected
  reverse pass under the same model and resource limits. Keep the actual
  derivative independent of the selection. Key plans by the effective slots, with
  distinct keys for forward and empty joint. Keep immutable request metadata
  separate from the shared assembly and validate it on reload.

### Extension fixtures and detectors

* The independent package in `tests/fixtures/foreign_scale` demonstrates
  candidate ordering, a tight formation budget, a dense reference, a plan
  checkpoint and concurrent environments. Removing its provider must make
  the corresponding plan fail. The companion package in
  `tests/fixtures/foreign_update` includes a residual-only portable kernel,
  nested differentiation and explicit codecs for cross-process restoration.
* Check root exports and their order against the current release's inventory
  in `test_public_api.py`. Every detector needs an allowed
  example and a mutation it rejects. Keep old failures distinct from features
  that do not exist yet.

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

### Numerical certification

`certification/` sits above `api` and below the domains. It owns the exact
rational reference, dyadic arithmetic, enclosures and stability budgets.
The root `certify` entry point reads the query AST and concrete result
through backend host transfers. It must work with no plan or proof process.
Keep replay and kernel evidence issuance in the verification adapter.

Read original array words, including subnormals, and use exact dyadic
actions to compute the residual of each returned column. Track the norm
upper bound separately from positive stability. Propagate both through
structure without forming composite entries. A status, declared promise,
solver diagnostic or rounded tolerance never supplies stability. Check
outward proposals by multiplication and compare squared residuals exactly.
Refuse unsupported structure, exhausted work, invalid storage and failed
columns. A numerical bound makes no claim about the producing program.

### Lean verification boundaries

#### Import boundary and shared core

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

#### Frozen diagonal specifications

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

#### Error bounds and numerical evidence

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

#### Gram updates and definite solves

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

#### Offline audit

* **`lean.prove(plan)`** exports source for offline coverage and gap auditing
  by root. [#138](https://github.com/nkiyohara/structax/issues/138) tracks
  retirement in v0.8.0. `Proof.check(lean_root)` compiles trusted source and returns
  accepted theorem names by root. A successful audit neither binds an
  executable nor establishes a numerical bound.

#### Guarantees and evidence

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

### Verification requirements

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
internal values separate. Report references, exported obligations, Lean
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

### Adding a portable kernel

Give every operation a stable, namespaced ID and a positive integer version.
Declare its result shapes and dtypes, work, temporary space where needed,
regions, primitive dependencies and supported modes. Bump its version when
the contract changes, including changes to helpers outside its body.

```python
import numpy as np
import structax as stx
from structax import kernels as k
from structax.backends import by_name


@k.composite_kernel(
    kernel_id="example.double",
    version=1,
    result=lambda x: (x.shape, x.dtype),
    flops=lambda x: x.shape[0],
    requires=("mul",),
    modes=("eager",),
)
def double(x):
    return 2 * x


KERNELS = k.Kernels(double)
library = k.Kernels.compose(stx.api.default_rules.kernels, KERNELS)
rules = stx.api.default_rules.with_kernels(library)
binding = rules.bind(by_name("numpy"))
with stx.use_backend("numpy"), binding.use():
    x = np.array([3.0])
    assert binding.supports("double")
    assert int(binding.describe("double", x)[1].flops) == 1
    np.testing.assert_equal(double(x), [6.0])
```

Pass the same rules to planning and checkpoint loading. The kernel fingerprint
is part of the plan policy. An unsupported mode returns `False`, and an
unverified capability returns `None`. Require a positive answer for a requested
mode. A symbolic derivative cost can still be inspected on an eager backend.
This does not enable execution of the derivative there.

## Provider contracts

A reduction may supply `linearize(varied, fixed)` for a nested operator.
Every reduction for that class must agree on the callback. The selected
rule set validates this at composition time. A rule records the promise it
actually checks with `verify_promise`. Remove stale `verifies=` declarations.
Use the active library explicitly when building an operator e-graph.

Version 3 of the preconditioning provider declares its direct dependencies on
the generic rules, block banded, sparse and Toeplitz providers in
`families/families.toml`. The architecture check compares every provider's
direct imports with its declaration. Library composition requires the pinned
versions before enabling automatic proposals. Use `@preconditioner` for one approximation or
supply `choices=` for structural alternatives. Each accepted candidate must
prove the method's requirements and compile an exact inverse. Price the
factory and invariant instructions once, then charge the RHS-dependent
instructions at the requested iteration budget. This estimates work for a
fixed budget, without predicting convergence. Use a named factory to insist on
a specific approximation. Stored plans must be rebuilt for the new provider.

## Extension contracts

Subsequent shared interface changes need explicit review, a general use case,
a migration note and regression tests. Keep provider
selection explicit in every execution environment.

1. Import the declarations from `structax.rules`. Use `@recognition` for
   existing parts and `@factorization` for paid work. Readers must neither
   emit instructions nor introduce array leaves. A rule owns its numerical
   identity, proof or numerical guarantee, checks and derivative.
2. Publish an immutable `Provider(id, version, rules, kernels, codecs, requires)`.
   Each prerequisite is a pair of qualified provider ID and exact version.
   `Rules.compose` rejects duplicates, missing dependencies, conflicting
   versions and cycles. The CPU and accelerator implementations share the
   declared kernels and price the same operations.
3. Pass `rules=` to planning, execution and checkpoint loading. A saved plan
   uses its own selection. Compose a codec-only provider to authorize external records.
4. Keep numeric arrays in the input tree. Declare instance-dependent constants
   in the kernel's immutable `config` tuple. Portable plan identity includes
   configuration, provider contracts, resolved dependency versions and codecs.
   Bump the version for changes to external helpers. Use `portable=False` for
   an opaque binding that cannot give a stable contract. It remains executable
   in memory. Disk caching and explicit plan persistence refuse it.
5. An explicit ordered mode tuple requests that whole transformation.
   Every dependency must certify the combination. An unknown combination
   is ineligible. Structax sees the requested target and its own plan stages.
   Callers composing external JAX transforms must declare those requirements
   before planning. The cost objective and its input hints do not grant execution support.
   A method's `required_dtypes` adds precision requirements independently of
   the final query dtype.

### Ownership

- Universal query identities live in `generic/`. Structural representations
  provide read-only views used by the expression language and search. An absent
  view supplies no evidence. Older nominal leaf definitions and builder
  entry points remain importable from `operators/`. Provider implementations
  are under `families/<name>/`, where `<name>` is the manifest key. Avoid
  dispatch on concrete leaf classes in the shared layers.
- The fixed-pattern Jacobi contractions live with sparse selected inversion.
  A pencil expressed in terms of general queries belongs in `functions/`.
  Hierarchical updates using only that provider's data belong with the family.
  Selection through a diagonal uses both concrete providers. Its optional rule
  belongs in `integrations/selected_diagonal.py`. Only the default assembly
  and explicit integration requests enable it.
- Only the chosen codecs authorize record constructors. Adding a class to a
  module or importing it cannot authorize checkpoint loading.

### Interfaces for extension code

The development version uses a single representation for each extension contract.

* Derive traversal records from `structax.fields.PyTreeNode`. Expose status
  inputs through `stored_statuses` or `status_field`. Use `operator.oriented(by)`
  for an operator transform and `leaf.in_orientation(array)` for stored data.
* Read `generators`, `star_incidence()`, `gram_factor()` and `tucker_modes` on a
  tensor network. Import contraction search from `structax.planner.contraction`.
* Derivative and tangent rules hold forms fixed by default. Choose
  `differentiates_forms=True` for a rule that recomputes the varied form.
* Domains use `sample_key` and `stop_gradient` from `_domain`. The backend
  supplies `polygamma` on native arrays and `accumulation_dtype` for guarded
  sums. Use `selection(indices, n, like=x)` to place coordinates with a
  reference array. `place_indices` preserves identity when placement matches
  and leaves host coordinates intact for backends that check bounds on binding.
* Flatten solver states with the native tree registry. Store the tree
  definition and shared-leaf indices to reconstruct a saved operator after
  differentiation. Keep per-call status and device placement through
  `map_leading`. The PyTorch implementation executes independent lanes
  sequentially when their stopping conditions can differ.
* A cost model implements `price(cost)`, taking one `ExecutionCost` record.
  Every planning pass rejects negative, nonnumeric and nonfinite prices.

## Running and protecting the checks

The base checker compares tests across the same revisions it uses for commit
messages. For an intentional whole-test deletion, request CODEOWNERS review
and include a standalone line such as `Retires-Test: tests/test_old.py::test_old #138`
in the commit message. Push the declaration and deletion together so incremental
checks see both. Preserve the line when squashing. It applies only to
that deletion. No declaration can relax a surviving check. A one-to-one move
with unchanged obligations to a collected test needs no declaration.

During edits, run `uv run --inexact python scripts/run_tests.py smoke` and the
tests for the changed behavior. Run `python3 scripts/check_architecture.py` for
the local gate. It also rejects a project version before `0.4.0.dev0`,
the retired ledger and staged code. Publication runs the gate before building
and checks the metadata, catalog and theorem index in both archives.
Run `uv run --inexact pytest -n auto --dist worksteal -q` for the default
suite. The optional local edit hook reads the literal paths in CODEOWNERS.
The CI workflow compares the merged PR to the base revision and runs the
architecture suite in `layers`. The required `architecture` job checks the
producers and validates their JUnit reports on a separate runner with the
base case list. These checks still rely on the workflow definition and the
accuracy of the producers' reports. Review changes to both.

When the comparison base predates the verification cases, CI also compares
test obligations against `ca243bb`. The Lean job runs the emitter pinned by Git blob
in `COMPARATOR_EMITTER`. When migrating the Python API, compare its output
byte for byte with the previous emitter on its original library. Keep the
independent `COMPARATOR` revision fixed. A fresh `comparator` runner checks the JUnit results with the case
list at `ca243bb`. It uses the reviewed driver, challenges and Lake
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

Require the `architecture` job of the CI workflow on the default branch together
with the Python, Torch, docs and Lean jobs. Configure code owner review in
the repository ruleset. Policy changes need independent review or explicit
maintainer review in a solo-maintainer repository. CODEOWNERS records review
ownership. GitHub branch protection is administered separately.

## Historical notes

These notes record decisions and migrations of earlier releases. The sections above
state the contracts in force.

### v0.3.3: approval of the extension contracts

The maintainer approved the selection, persistence and transform contracts
at `a2186a8` on 2026-12-12. See [#14](https://github.com/nkiyohara/structax/issues/14).

### v0.3.3: scope of the five examples

`structax.api.experimental.rules` adds the three experimental query and
method examples. `log_pdet` has moved to the default library, and is public
as `stx.linalg.log_pdet`. The chain family is independent. These examples exercise
interfaces for the five open feature issues.

| Example | Verified contract | Remaining scope |
|---|---|---|
| #5 | `log_pdet(B, rank=r)` describes B Bᴴ and is available as `stx.linalg.log_pdet` with default rules. One thin SVD serves the pseudoinverse and the support projector too. The fixed-rank variation allows repeated positive singular values. `Gaussian.from_low_rank` uses it for densities, conditioning and divergences on an affine support. | Second derivatives, and distances between laws on different supports |
| #16 | The lazy Hermitian projector selects every eigenvalue in [lo, hi), including complete multiplicities. Its rank is the dimension of the selected subspace. | `stx.linalg.spectral_projector` adds rank selection, gap checks and first derivatives. Second derivatives remain. |
| #7 | Real dense SPD refinement retains one Cholesky factor. Corrections use at least the requested residual precision and preserve the query output dtype. | General solver policy and precision reports |
| #12 | `exp_action` returns unweighted exp(t A)b for each time in input order. Compatible requests share one priced Lanczos basis and projected eigensystem. Each time has its own status. A nonzero time requires a resolved invariant subspace. | General approximation bounds, φ-functions and non-Hermitian actions |
| #19 | A triangle supplies signed incidence data with an exact zero boundary composition and adjoint actions. | Weighted complexes, Hodge projectors and proofs |

Continue the independently scheduled work on higher derivatives (#4), precision
and execution targets (#7), mapping (#10), numerical evidence (#31) and domain
isolation (#41). The ordinary objective is forward.

### v0.4.0: migration

- Replace imports of the former internal registry and rule bundles with
  `structax.api.default_rules`. Rebuild executable plans made against an older
  implementation.
- Write `Gaussian.from_low_rank(B, mean=mu, rank=r)`. The factor comes first and
  the mean is a keyword. v0.4.0 took `(mean, factor)`. Both can be 2-D arrays of
  matching height, so a second positional argument raises `TypeError` and is
  never reinterpreted. `log_prob` of such a law is now the density on its
  affine support, where it raised `ValueError` before.
- Regenerate older saved plans from the original queries. Plan schema 3
  records objective, source paths, effective slots and prices. Operators
  keep schema 2. Sparse ordering uses the provider's qualified name.
  Tensor networks must explicitly record their scalar storage.

### v0.4.0: verification baseline and follow-up

At the baseline each Woodbury pair passed its dedicated check
for both outputs. The generic exporter emitted zero complete certificates for
each pair and the selector did not support the query. The selector now supports
both pairs under `require="exact"`.

Track shared factorization contracts and block elimination in
[#50](https://github.com/nkiyohara/structax/issues/50), Woodbury selection in
[#51](https://github.com/nkiyohara/structax/issues/51), Kronecker pencils in
[#52](https://github.com/nkiyohara/structax/issues/52) and mixed tensor plans in
[#53](https://github.com/nkiyohara/structax/issues/53) after v0.4.0.
