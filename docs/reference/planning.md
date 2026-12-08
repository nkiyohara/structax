# Planning and execution

Entry points that plan queries, run them and report what they chose, with the result
type, limits, errors, persistence and the rule decorators. A plan depends on the
structure of the queries and the promises on their operators, never on array values.

Guide → [Planning and limits](../guide/planning-and-limits.md) ·
[Results and failures](../guide/results-and-failures.md) ·
[Extending Structax](../guide/extending.md)

## Summary

| Symbol | Role |
|---|---|
| [`compute`](#structax.api.compute) | Plan and run queries together, sharing every common factorization |
| [`plan`](#structax.api.entry.plan) | Build a reusable `Plan` without reading values; `tune=True` measures candidates |
| [`batch`](#structax.api.batch) | Independent queries over leading array axes, with one scalar structure |
| [`factor`](#structax.api.factor.factor) | An operator factored once for the kinds of query in `serve` |
| [`unwrap`](#structax.api.unwrap) | The values of a tree of results, or `NumericalError` for a non-`OK` status |
| [`to_dense`](#structax.api.to_dense) | The checked matrix of an operator, within a formation limit |
| [`explain`](#structax.api.explain) | The rule tree, rule statements, sources and promises of a plan |
| [`cost`](#structax.api.cost) | Flops, stored entries and depth per stage, as numbers or formulas |
| [`inspect`](#structax.api.inspect) | Record every plan run in a block in an `InspectionReport` |
| [`calibrate_target`](#structax.api.calibrate_target) | Measure a device's kernel rates as a `TargetProfile` |
| [`diagnose_structure`](#structax.diagnostics.diagnose_structure) | Suggest builders and promises for a concrete dense array |
| [`use_backend`](#structax.backends.use_backend) | Select the NumPy, JAX or PyTorch backend in a context |
| [`save_operator`](#structax.serialization.save_operator), [`load_operator`](#structax.serialization.load_operator) | An operator as a NumPy archive with a versioned manifest |
| [`save_plan`](#structax.serialization.save_plan), [`load_plan`](#structax.serialization.load_plan) | A plan and its selected policy as versioned JSON, restored without search |
| [`plan_summary`](#structax.serialization.plan_summary), [`save_plan_metadata`](#structax.serialization.save_plan_metadata) | A value-independent JSON description of a plan |
| [`Result`](#structax.answers.Result) | `value`, `status` and `diagnostics` of one query |
| [`Status`](#structax.answers.Status) | `OK` < `NOT_CONVERGED` < `UNRESOLVED` < `VIOLATED` |
| [`status`](#structax.answers.status), [`ok`](#structax.answers.ok) | The worst status of a tree of results; whether it is `OK` |
| [`Limits`](#structax.limits.Limits) | Caps on formed entries, flops, memory, search and column loops |
| [`TargetProfile`](#structax.limits.TargetProfile) | Rank plans by estimated seconds on a device |
| [`StructaxError`](#structax.errors.StructaxError) | Base class of every planning and numerical error |
| [`default_rules`](#structax.api.registry.default_rules), [`Rules`](#structax.rules.core.Rules) | The built-in rule set, and an immutable set to extend |
| [`rewrite`](#structax.rules.rewrite), [`factorization`](#structax.rules.factorization), [`reduction`](#structax.rules.reduction), [`fusion`](#structax.rules.fusion), [`fact`](#structax.rules.fact), [`derivative`](#structax.rules.derivative), [`tangent`](#structax.rules.tangent) | Decorators that declare a rule of each kind |

## Planning and running

::: structax.api
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [compute, batch, unwrap, to_dense, explain, cost, inspect, calibrate_target, Plan, Batch, InspectionReport]

::: structax.api.entry
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [plan]

::: structax.api.factor
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [factor, FactorQueryFactory, QueryFactory]

## Diagnostics and backends

::: structax.diagnostics
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [diagnose_structure, StructureReport]

::: structax.backends
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [use_backend]

## Persistence

`save_operator` and `save_plan` take `(object, path)`. A loaded plan is checked against
the installed rules and schema and is never searched again.

::: structax.serialization
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [save_operator, load_operator, save_plan, load_plan, plan_summary, save_plan_metadata]

## Results

A failed answer has a NaN value (zero for integers, false for booleans) and a status that
says why; its derivatives are NaN too.

::: structax.answers
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Result, Status, Diagnostics, status, ok]

## Limits

::: structax.limits
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Limits, TargetProfile]

## Errors

`PlanningError` is raised before anything runs and lists the options that would give a
plan; `NumericalError` is raised only by `unwrap`.

::: structax.errors
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [StructaxError, NumericalError, PlanningError, SearchBudgetExceeded, Unsupported]

## Rules

The knowledge the planner uses. Pass `rules=stx.default_rules.extend(my_rule)` to plan
with a rule of your own; [Rules and theorems](../concepts/rules-and-theorems.md) lists
every built-in one.

::: structax.rules.core
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Rules]

`default_rules` is the `Rules` instance that `compute`, `plan` and `factor` use when no
`rules=` is given.

::: structax.api.registry
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      show_if_no_docstring: true
      show_attribute_values: false
      members: [default_rules]

::: structax.rules
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [rewrite, factorization, reduction, fusion, fact, derivative, tangent]
