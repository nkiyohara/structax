# Contracts

This page states the guarantees Structax makes about planning, execution and
differentiation, and the conditions under which each holds. The guides referenced
in each section give examples.

## 1. The problem as written

Structax does not change the mathematical problem unless the change is part of the
expression or of a named method. It adds no jitter, truncation or symmetrization.
Iterative and randomized methods (`CG`, `MINRES`, `GMRES`, `Lanczos`, `Hutchinson`,
`HutchPP`, `XTrace`, `XDiag`, `SLQ`) run only when a query names one or permits one
with an explicit `stx.methods.Auto()`. Damping in `structax.curvature` is added only when
`damping` is passed.

### Scalar queries

Write `0.5 * (stx.logdet(K) + stx.quadratic_form(stx.inv(K), y))` to plan
a Gaussian loss with a shared factor of K. Each query must have one result
of shape `()`. Use a vector for y. Even one column of a matrix gives shape
`(1,)`. Use `stx.batch` for independent leading axes. Each lane has its own
status. A tuple or dictionary still requests separate results.

Use addition, subtraction, unary minus and multiplication or division by
finite real constants. Division requires a nonzero divisor. Query products,
arrays and broadcasting are outside this syntax. Constants take the working
dtype of the query. Nonzero constants must lie in the finite normal range
of that dtype. Combining queries promotes their inexact dtypes and
preserves complex components. Integer inputs alone use working precision.

Each expression joins its operands' guards. Ordinary zeros are valid.
A nonzero residual at the rounding floor of two query results can produce
`UNRESOLVED` and NaN. For A = B + U Uᴴ, direct differences of the two
exact queries `stx.logdet(A) - stx.logdet(B)` and `stx.logdet(B) - stx.logdet(A)`
also check for a lost update. A nonzero U must increase the log determinant
by a resolvable amount. This check applies to direct subtraction, so keep
the two queries together before scaling or adding other terms.

Named estimators retain their own keys. With multiple
terms, measured diagnostics such as `standard_error` list the original
measurements in leaf order, with NaN for missing measurements. No combined
uncertainty is inferred.

For `stx.logdet(B + U @ U.H) - stx.logdet(B)` with a positive definite
dense or diagonal B and a thin dense U, the planner can solve for
W = L⁻¹ U with B = L Lᴴ and factor I + Wᴴ W. Both log determinants must
be exact and use the same base storage. The planner compares the assembled
work of this route with separate evaluation, including checks and shared
factors. For a single unconstrained ratio, joint pricing compares a shared
forward plan for each route with its requested reverse work. This comparison
does not establish global optimality. The theorem reference covers the
determinant identity. It supplies no floating-point error certificate.

## 2. Properties as promises

A property such as `stx.positive_definite` is a promise that the planner accepts
without reading the arrays. Plans depend on structure and promises, not on array
values. A plan checks a promise when its own work makes the check free, as a Cholesky
factorization does for definiteness, and reports a false promise as `VIOLATED`.
`plan.relied_on` lists the promises used without a check. See
[promises](../guide/results-and-failures.md#promises).

## 3. Status of each answer

Every answer carries a status. `OK` means that the answer passed the checks of its
plan and is finite. `stx.compute` masks a failed floating-point or complex answer
with NaN. A failed integer or boolean answer raises `NumericalError`, since it
cannot hold NaN. Successful counts are returned unchanged under `errors="nan"`.
`stx.results` returns each value with its status and diagnostics,
and `errors="raise"` raises `NumericalError` on the first failure.

With the default `verify_residuals=True`, a direct square solve applies K as written to
the returned $x$, independently of the factors the plan used, and computes for each
right-hand-side column

$$
\eta = \frac{\lVert b - Kx \rVert_2}{M \lVert x \rVert_2 + \lVert b \rVert_2},
\qquad 0 \leq M \leq \lVert K \rVert_2 .
$$

$M$ is derived from the structure and stored entries of $K$, for example as the larger
of the largest stored entry and $\lVert A \rVert_F / \sqrt{\min(m, n)}$ for a stored
matrix. In exact arithmetic, and under the structural promises of $K$, these formulas
are lower bounds on $\lVert K \rVert_2$, so $\eta$ is an upper bound on the normwise
joint backward error of the computed $x$. The values of $M$ and $\eta$ are themselves
evaluated in floating point and carry rounding errors, so this relation is not a
rigorous bound on the computed quantities. When no lower bound is known,
$\lVert Kx \rVert_2$ replaces $M \lVert x \rVert_2$. The residual condition

$$
\eta \leq \tau(n, \mathrm{dtype}) = \frac{8 n \epsilon}{1 + 8 n \sqrt{\epsilon}},
$$

where $n$ is the larger matrix dimension and $\epsilon$ the machine epsilon of the
returned dtype, is necessary for `OK` but not sufficient. A column is `OK` only when
it also passes the factorization checks and promise checks of the plan and its value is
finite. For example, `stx.diag(jnp.array([-1.0, 2.0]), stx.positive_definite)` gives a
solve with zero backward error whose status is `VIOLATED`. The tolerance increases
monotonically with $n$, is close to $8 n \epsilon$ for small $n$ and stays below
$\sqrt{\epsilon}$. If the planner cannot check the residual against the original
operator, it refuses the checked solve.

This is a backward-error test, and `OK` does not bound the forward error
$\lVert x - K^{-1} b \rVert$. Perturbation theory relates the two through the
condition number of $K$: for an ill-conditioned $K$, a backward error at the level of
rounding can correspond to a forward error that is larger by a factor that grows with
the condition number. With `verify_residuals=False` the residual checks are skipped,
and `OK` reports the retained kernel checks, detected promise violations and finiteness
without certifying the backward error. A named iteration is held to its own stopping
tolerance on the same operator. Probe estimators report sampling diagnostics such as
`standard_error`, and the error of SLQ also includes the error of finite quadrature.
See [results and failures](../guide/results-and-failures.md#what-a-solve-checks).

## 4. Memory and cost limits

By default (`Limits(max_dense_entries=None)`), a plan forms no matrix with more entries
than the largest input array or the longest vector dimension of the queried operators,
whichever is larger, and forms one through its shorter side. A requested contraction or
dense readout such as `stx.linalg.dense_entries(K)` also allows space for its output,
and an explicit `stx.to_dense(a)` allows up to 1,000,000 formed entries by default
(8 MB in float64). An explicit `max_dense_entries` replaces all of these allowances
(`0` forbids forming any new dense matrix). This limit does not bound every output or
workspace array; `Limits.max_stored_entries` caps the stored entries of the plan.
`stx.cost` reports the cost of a plan before it runs. A plan over
`stx.Limits(max_dense_entries=..., max_stored_entries=..., max_flops=...)` is refused,
not replaced, and the error lists options that would fit. See
[planning and limits](../guide/planning-and-limits.md).

The planner checks the array operations recorded in each rule and in the assembled
program, including outlined subprograms and declared map and scan bodies.
The static check follows documented SSA provenance patterns and may miss other
ways of encoding a matrix. The planner can inspect the inputs and outputs of
an opaque external kernel, but it cannot see allocations inside the kernel.
Kernel authors must enforce the formation limit there and account for temporary
storage in the kernel declaration.

## 5. Derivatives

The derivative of a query is the derivative of the quantity it names, stated as
further queries: the derivative of a solve is another solve with the same factors. No
factorization or iteration is differentiated, with one exception. The value of
`sample` is defined by the square root the plan chose, so its derivative
differentiates that factorization.

The derivative of a named estimator is one of three quantities, and
`Plan.derivative_semantics` and `Plan.explain()` report which one for each output. An
`"approximation"` is the derivative of the returned estimate with the key fixed:
`Hutchinson` differentiates its own draw, and an `SLQ` log determinant differentiates
the finite Gauss quadrature for its probes. A `"target"` is the derivative of the
estimated quantity rather than of the estimate: `SLQ(derivative="logdet")` with
`inner_method=None` uses Jacobi's formula exactly, a deterministic exact target, and
`HutchPP`, `XTrace` and `XDiag` hold their random orthonormal sketch bases fixed and do
not differentiate QR, giving unbiased estimates of the mathematical derivative on the
same key and basis. A `"surrogate"` is that target only up to inner solver tolerance,
for an iterative `inner_method`, for `SLQ(derivative="logdet", inner_method=method)`,
which estimates Jacobi's trace on the same probes, and for iterative solves. A target or
surrogate derivative composed with a nonlinear function, such as
`0.5 * stx.compute(stx.logdet(K, method=stx.methods.SLQ(..., derivative="logdet"), key=key)) ** 2`,
can give a nonconservative gradient field; it is unbiased only for an affine consumer.
Second derivatives are refused for every output whose derivative is not exact. A
direction that breaks a promise is outside the contract, but forward and reverse mode
remain transposes on every direction. See [derivatives](../guide/derivatives.md).

## 6. Explanations and planning errors

`stx.explain` prints the rule tree, the statement of each rule, its published source
and its Lean theorem, and the promises verified and relied on. `Plan.diagram()` draws
the program with the cost and checks of each instruction. A `PlanningError` states
where planning stopped, what was missing and the options the planner tried. See
[how it works](how-it-works.md).

## 7. Determinism

The same structure, rules and limits give the same plan, and randomness comes only
from keys passed by the caller. Plans are cached by structure, so a plan is built once
and reused for new values, under `jax.jit` and in loops. Every randomized method and
`sample` takes an explicit key, and the same key gives the same draws. This is the
default `tune=None` contract. An explicit `stx.plan(..., tune=stx.api.Tuning())` benchmarks
concrete inputs and records its measurements; it does not change static planning or
its cache. Tune outside compiled or differentiated functions.

## Proof references and verification

The [rule inventory](rules-and-theorems.md) distinguishes theorem references from
numerical proposals. [Lean proofs](lean-proofs.md#verification-paths) describes which
outputs can be checked against their executed programs and which assumptions remain.

## Consequences in the API

`stx.linalg.cond(A)` is the exact 2-norm condition number, computed from singular values.
`cond(A, method=stx.methods.HagerHigham())` requests a deterministic 1-norm estimate, which the
plan names. Exact 1-norm condition numbers exist for supported structures; other
structures are refused with the estimator among the options.

`stx.values(results, errors="raise")` checks every nested `Result` of a tree and
returns the values; `Result.unwrap()` checks only that result. A failure raises
`NumericalError` with its `status` and `diagnostics`, and every planning and numerical
error derives from `StructaxError`.

`stx.structures.mapped_direct_sum(fn, *arrays)` builds one operator from blocks along a leading
axis, and `stx.batch(fn, *arrays, ndims=1)` builds independent batches of queries. Both
callbacks receive shape-only slices and must arrange them without reading or computing
their values.

`stx.serialization.save_operator` and `stx.serialization.save_plan` take
`(object, path)`, and a loaded plan is not searched again. See the
[planning reference](../reference/planning.md#persistence).
