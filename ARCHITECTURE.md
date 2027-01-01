# Architecture and review

Structax turns a query about a structured matrix into a plan of shared, checked numerical
work. Operators and queries describe the problem, providers contribute rules and kernels,
the planner chooses among them, and a backend runs the program. This file is the
constitution of that design: the contracts that every change must keep.

| You want to | Read |
|---|---|
| Know what may never change | [Core Charter](#core-charter) |
| Add or move a module | [Import boundaries](#import-boundaries) |
| Change a public name | [Public API before 1.0](#public-api-before-10) |
| Change planning, compilation or kernels | [Search state](#search-state), [transform state](#transform-state) and [execution](#execution-and-extension) |
| Write a provider outside the core | [Provider contracts](#provider-contracts) and [extension contracts](#extension-contracts) |
| Change a Lean checker, its evidence or its pins | [Lean verification architecture](lean/ARCHITECTURE.md), which is as binding as this file |
| Change the gates | [Running and protecting the checks](#running-and-protecting-the-checks) |
| Learn why a contract exists | [Architecture history](ARCHITECTURE-HISTORY.md), which is not normative |

Users find the same design in [how it works](docs/concepts/how-it-works.md), and the setup
and daily commands are in [CONTRIBUTING.md](CONTRIBUTING.md).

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
add migration guidance to the page of the next release in `docs/guide/migration/` and include regression tests.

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

The [v0.6.0 migration table](docs/guide/migration/v0.6.0.md#migration-table) lists all 138 moves. The leaf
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

The Lean and comparator gates and their pins are in
[protecting the Lean checks](lean/ARCHITECTURE.md#protecting-the-lean-checks).

Require the `architecture` job of the CI workflow on the default branch together
with the Python, Torch, docs and Lean jobs. Configure code owner review in
the repository ruleset. Policy changes need independent review or explicit
maintainer review in a solo-maintainer repository. CODEOWNERS records review
ownership. GitHub branch protection is administered separately.
