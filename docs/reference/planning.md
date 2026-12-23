# Planning and execution

`stx.compute` answers queries. The other names on this page keep, inspect, limit or
extend the plan it makes. A plan depends on the shapes, dtypes, structure and promises
of the queries and not on the array values, so under `jax.jit` it is made once, while
JAX traces, and the compiled program runs the chosen factorizations, the evaluation of
each query and the checks.

Guide → [Planning and limits](../guide/planning-and-limits.md) ·
[Results and failures](../guide/results-and-failures.md) ·
[Extending Structax](../guide/extending.md)

## Summary

| Symbol | Role |
|---|---|
| [`compute`](#structax.compute) | Answer queries together, sharing every common factorization; or decorate a query builder |
| [`results`](#structax.results), [`values`](#structax.values) | Answers with their status and diagnostics; the values of such a tree |
| [`recover`](#structax.recover) | Keep successful columns or batch lanes and take failed ones from a matching fallback |
| [`stop_gradient`](#structax.stop_gradient) | Hold an array, operator, handle or tree constant in every derivative |
| [`batch`](#structax.batch) | Independent queries over leading array axes, with one scalar plan |
| [`plan`](#structax.plan), [`api.Plan`](#structax.api.Plan), [`api.CompiledPlan`](#structax.api.CompiledPlan) | A reusable plan made without reading values; the same, compiled once |
| [`factor`](#structax.factor) | An operator factored once, reusable across later queries and expressions |
| [`to_dense`](#structax.to_dense) | The checked matrix of an operator, within a formation limit |
| [`explain`](#structax.explain), [`cost`](#structax.cost), [`api.Diagram`](#structax.api.Diagram) | The rule tree a plan chose; its flops, storage and depth; a drawing of its program |
| [`Plan.program`](#structax.api.Plan.program), [`ProgramText`](#structax.ir.ProgramText) | The program as experimental, display-only SSA text |
| [`api.record_plans`](#structax.api.record_plans) | Every plan run inside a block, with repeated factorizations flagged |
| [`api.suggest_structure`](#structax.api.suggest_structure) | Builders and promises that fit a concrete dense array |
| [`Result`](#structax.Result), [`Status`](#structax.Status), [`Diagnostics`](#structax.Diagnostics) | One answer; `OK` < `NOT_CONVERGED` < `UNRESOLVED` < `VIOLATED`; what was measured |
| [`Limits`](#structax.Limits) | Caps on formed entries, storage, flops, column loops and search |
| [`api.CostModel`](#structax.api.CostModel), [`api.HardwareProfile`](#structax.api.HardwareProfile), [`api.calibrate_hardware`](#structax.api.calibrate_hardware) | Rank plans by estimated seconds on a measured device |
| [`use_backend`](#structax.use_backend) | Select the JAX, PyTorch or NumPy backend for a block |
| [`StructaxError`](#structax.StructaxError), [`PlanningError`](#structax.PlanningError), [`NumericalError`](#structax.NumericalError) | Errors: no plan within the limits; a failed answer you asked to raise |
| [`rules.Rules`](#structax.rules.Rules), [`api.default_rules`](#structax.api.default_rules), [`rules.rewrite`](#structax.rules.rewrite), [`rules.factorization`](#structax.rules.factorization), [`rules.reduction`](#structax.rules.reduction) | Rule sets and the decorators that declare a rule |
| [`save_plan`](#structax.serialization.save_plan), [`load_plan`](#structax.serialization.load_plan) | A plan on disk, restored without searching again |

## Optimization objective

`compute`, `results`, `plan`, `cost` and `explain` default to
`optimize="forward"`. For `optimize="joint"`, select the reverse work to
price with `argnums=0` or `argnums=(0, 2)` on a decorated builder. Use
`wrt=(K,)` for bound operands on a query. The [planning guide](../guide/planning-and-limits.md#choosing-the-optimization-objective)
covers aliases, opaque dependencies and limits. A joint plan does not price the
derivative of an input that the builder stops with `stx.stop_gradient`,
`jax.lax.stop_gradient` or `Tensor.detach`. `explain` lists it as `constant`.

`Plan.objective` records the request and selected slots. For joint plans,
`Plan.joint_cost` and `Plan.cost().joint` report forward, reverse and total
work plus estimated seconds when a hardware profile is supplied. For forward
plans both are `None`. Supply `derivative` independently to inspect the
derivative program.

## Answering queries

`stx.compute` takes a query, a tuple, list or dict of queries, or a function that
builds them. Stack it under the framework's compiler: `@jax.jit` or `@eqx.filter_jit`
over `@stx.compute` in JAX, `@torch.compile` over it in PyTorch, and `@stx.compute`
alone on NumPy.

By default a failed floating-point answer is NaN and a failed integer or boolean
answer raises. `errors="raise"` raises `NumericalError` for any failure; `errors="nan"`
asks for NaN everywhere and refuses queries whose integer or boolean values cannot
hold it. Every inexact answer marked `OK` is finite.
`errors="warn"` preserves the default handling and emits a `RuntimeWarning` for
concrete failures. Traced inexact answers use callback-free NaN masking.
See [check levels](../guide/results-and-failures.md#what-a-solve-checks) for
`checks="full"`, `checks="fast"` and `fn.with_checks(...)`.

::: structax.compute
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.results
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.values
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.recover
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.stop_gradient
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.batch
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.to_dense
    options:
      heading_level: 3
      show_root_full_path: false

## Plans

::: structax.api
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.plan
    options:
      heading_level: 3
      show_root_full_path: false

Use the advanced `for_queries` argument to `stx.factor` when the retained
factorization must serve a particular set of queries.

::: structax.factor
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.Plan
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.CompiledPlan
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.ComputeFunction
    options:
      heading_level: 3
      show_root_full_path: false
      inherited_members: true
      members:
        - results
        - plan
        - explain
        - cost
        - diagram
        - program

::: structax.api.DomainFunction
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.Batch
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.clear_plan_caches
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.QueryFactory
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.SupportsFactorQuery
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.QueryTree
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.ResultTree
    options:
      heading_level: 3
      show_root_full_path: false

## Inspecting a plan

`stx.explain` prints the rules a plan chose, each with the operator it applies to and
the queries that share it; every rule name is a row of
[Rules and theorems](../concepts/rules-and-theorems.md). `stx.cost` prices the same plan
per stage, and `Plan.diagram()` or `ComputeFunction.diagram(...)` draws its kernels.
`Plan.program()` or `ComputeFunction.program(...)` prints the same program as
experimental, display-only SSA text; `ProgramText` below states what it promises.

::: structax.explain
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.cost
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.Cost
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.Diagram
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.ir.ProgramText
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.record_plans
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.PlanRecording
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.RecordedCall
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.DuplicateFactorization
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.suggest_structure
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.StructureSuggestion
    options:
      heading_level: 3
      show_root_full_path: false

## Results

A failed answer carries a status that says why. Under the default policy its value is
NaN, and so are its derivatives. The worst status in a tree wins.

::: structax.Result
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.Status
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.Diagnostics
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.worst_status
    options:
      heading_level: 3
      show_root_full_path: false

## Limits and cost models

::: structax.Limits
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.CostModel
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.HardwareProfile
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.calibrate_hardware
    options:
      heading_level: 3
      show_root_full_path: false

## Backends

::: structax.use_backend
    options:
      heading_level: 3
      show_root_full_path: false

## Errors

`PlanningError` is raised before anything runs and lists the promises, methods or
limits that would give a plan. `NumericalError` is raised only when you ask for it,
with `errors="raise"` or `Result.unwrap()`, or for a failed integer or boolean answer.

::: structax.StructaxError
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.PlanningError
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.SearchBudgetExceeded
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.NumericalError
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.Unsupported
    options:
      heading_level: 3
      show_root_full_path: false

## Rules

::: structax.rules
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.rules.Rules
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.default_rules
    options:
      heading_level: 3
      show_root_full_path: false

Use `structax.api.default_rules` for the installed selection. [Compose a
library](../guide/extending.md) to bind a smaller set of rules, kernels
and codecs together.

::: structax.api.default_library
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.api.default_codecs
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.Library
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.Provider
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.Rule
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.Pullback
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.rewrite
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.equivalence
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.factorization
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.reduction
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.fusion
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.fact
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.derivative
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.tangent
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.infer
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.properties_of
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.ask
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.require
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.verify_promise
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.guard
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.measure
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rules.norm_witness
    options:
      heading_level: 3
      show_root_full_path: false

## Persistence

Version 0.4 uses format 2 for both operators and plans. Recreate older
checkpoints from the original inputs. The loader rejects unsupported format
versions before reconstructing records. Extension records require the same
explicit provider library or codec selection used at save time.

::: structax.serialization
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.serialization.save_operator
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.serialization.load_operator
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.serialization.save_plan
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.serialization.load_plan
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.serialization.plan_summary
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.serialization.save_plan_metadata
    options:
      heading_level: 3
      show_root_full_path: false
