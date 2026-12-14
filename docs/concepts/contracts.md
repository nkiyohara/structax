# Contracts

Structax keeps seven promises to you, across planning, running and differentiation.
Each is one line here. Open **Details** for the precise statement, and follow the link
for examples.

1. **It solves the problem you wrote.** No jitter, truncation, symmetrization or silent
   switch to an approximation.

    ??? info "Details"

        Structax never changes the mathematical problem unless you wrote the change into
        the expression or named the method. Iterative and randomized methods (`CG`,
        `MINRES`, `GMRES`, `Lanczos`, `Hutchinson`, `HutchPP`, `XTrace`, `XDiag`, `SLQ`)
        run only when you select them or allow them with an explicit `stx.Auto()`. Damping in
        `structax.curvature` is added only when you pass `damping`.

2. **Properties are your promises.** Plans depend on structure and promises, never on the
   numbers in your arrays.

    ??? info "Details"

        A property such as `stx.positive_definite` is a promise the planner takes on
        trust. A plan checks a promise when its own work makes that free (a Cholesky
        factorization confirms definiteness), reports a false one as `VIOLATED`, and
        lists the promises it relied on unchecked in `plan.relied_on`. See
        [promises](../guide/results-and-failures.md#promises).

3. **Every answer has a status.** `OK` means the answer passed its checks and is
   finite. A value that is not `OK` is NaN, zero for an integer, or false for a boolean,
   or it raises with `errors="raise"`.

    ??? info "Details"

        `stx.compute` returns values with failures masked; `stx.results` returns each
        value with its status and diagnostics. `errors="raise"` raises
        `NumericalError` on the first failure instead; an explicit `errors="nan"` is
        refused at planning time for integer and boolean outputs, which cannot hold NaN.

        A checked direct solve (`verify_residuals=True`, the default) is `OK` only when its
        normwise backward error
        $\lVert b - Kx \rVert / (\lVert K \rVert \lVert x \rVert + \lVert b \rVert)$ is at
        the level of rounding, with $K$ applied as you wrote it and $\lVert K \rVert$
        bounded from its structure. If the planner cannot check the residual against the
        original operator, it refuses the checked solve. With `verify_residuals=False`, `OK` reports
        the retained kernel checks and does not certify the backward error. A named
        iteration is held to its own stopping tolerance on the same operator. Probe
        estimators report sampling diagnostics such as `standard_error`, and the error of
        SLQ also includes finite quadrature error. See
        [results and failures](../guide/results-and-failures.md).

4. **Memory is bounded, and cost is known first.** No matrix is formed beyond your
   limits, and a plan over a limit is refused before it runs.

    ??? info "Details"

        By default a plan may form no matrix with more entries than the largest input
        array, and forms one through its shorter side. This limit does not bound every
        output or workspace array; `Limits.max_stored_entries` caps the plan's stored
        entries. `stx.cost` gives the cost of a plan before anything runs, and a plan over
        `stx.Limits(max_dense_entries=..., max_stored_entries=..., max_flops=...)` is
        refused, never replaced; the error
        lists options that would work. Explicit `stx.to_dense(a)` allows up to 1,000,000
        formed entries by default (8 MB in float64), and an explicit `limits` is honored
        unchanged. See [planning and limits](../guide/planning-and-limits.md).

5. **Derivatives are derivatives of the mathematics.** No factorization and no iteration
   is differentiated, except the chosen square-root factor of a sample.

    ??? info "Details"

        The derivative of a query is the derivative of the quantity it names, stated as
        further queries: the derivative of a solve is another solve with the same
        factors. The one exception is `sample`, whose value is defined by the square root
        the plan chose, so its derivative differentiates that factorization. Linear
        estimators such as `Hutchinson` differentiate their own draw from the same key.
        `HutchPP`, `XTrace` and `XDiag` hold their random orthonormal sketch bases fixed,
        never differentiating QR; their derivatives are unbiased estimates of the
        mathematical derivative on the same key and basis. An `SLQ` log determinant
        differentiates the finite Gauss quadrature for its probes; with
        `derivative="logdet"`, `inner_method=None` uses Jacobi's formula exactly and
        `inner_method=method` estimates it on the same probes. A direction that breaks a promise
        is outside the contract, but forward and reverse mode remain transposes on every
        direction. See [derivatives](../guide/derivatives.md).

6. **It explains itself.** A plan names its rules and their sources, and a failure to plan
   says what is missing and what would work.

    ??? info "Details"

        `stx.explain` prints the rule tree, each rule's statement, its published source
        and its Lean theorem, and the promises verified and relied on. `Plan.diagram()`
        draws the program with each instruction's cost and checks. A
        `PlanningError` lists the missing pieces and options that the planner has tried.
        See [how it works](how-it-works.md).

7. **It is deterministic.** The same structure, rules and limits give the same plan, and
   randomness comes only from keys you pass.

    ??? info "Details"

        Plans are cached by structure, so a plan is built once and reused for new values,
        under `jax.jit` and in loops. Every randomized method and `sample` takes an
        explicit key, and the same key gives the same draws. This is the default
        `tune=False` contract. Explicit `stx.plan(..., tune=True)` benchmarks concrete
        inputs and records its measurements; it does not change static planning or
        its cache. Tune outside compiled or differentiated functions.

The [rule inventory](rules-and-theorems.md) distinguishes theorem references
from numerical proposals. [Verification paths](lean-proofs.md#verification-paths)
explain which outputs can be checked against their executed programs and
which assumptions remain.

## Consequences in the API

- **Estimates are named.** `stx.cond(A)` is the exact 2-norm condition number, from
  singular values;
  `cond(A, method=stx.HagerHigham())` asks for a deterministic 1-norm estimate, named in
  the plan. Exact 1-norm condition numbers exist for supported structures, and other
  structures are refused with the estimator among the options.
- **Errors have one root.** `stx.values(results, errors="raise")` checks every nested
  `Result` of a tree and returns the values; `Result.unwrap()` checks only that result.
  A failure raises `NumericalError` with its `status` and `diagnostics`, and every
  planning and numerical error derives from `StructaxError`.
- **Callbacks see shapes only.** `stx.mapped_direct_sum(fn, *arrays)` builds one operator from
  blocks along a leading axis, and `stx.batch(fn, *arrays, ndims=1)` builds independent
  batches of queries. Both callbacks receive shape-only slices and must arrange them
  without reading or computing their values.
- **Persistence is uniform.** `stx.serialization.save_operator` and
  `stx.serialization.save_plan` take `(object, path)`, and
  a loaded plan is never searched again. See the
  [planning reference](../reference/planning.md#persistence).
