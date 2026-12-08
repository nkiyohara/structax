# Planning and limits

A plan is chosen from the structure of the queries and the promises on their operators,
before any number is read. This page shows how to read a plan, what it will cost, how
limits refuse one, what to do when there is no plan, and how to find work that runs
twice. [How it works](../concepts/how-it-works.md) explains how the planner searches.

## Structure, not values

Two operators with the same structure and promises get the same plan, whatever their
entries. A different promise is a different structure. The plan is cached, so
[`stx.compute`][structax.compute] inside `jax.jit` or a loop plans once.

```python
import jax.numpy as jnp
import numpy as np

import structax as stx

n = 100


def gram(seed, *properties):
    G = np.random.default_rng(seed).standard_normal((n, n))
    return stx.dense(G @ G.T + n * np.eye(n), *properties)


y = jnp.ones(n)
first = stx.plan(stx.solve(gram(1, stx.positive_definite), y))
second = stx.plan(stx.solve(gram(2, stx.positive_definite), y))
unpromised = stx.plan(stx.solve(gram(1), y))
print(first is second, first is unpromised)
print(first.explain(brief=True))
print(unpromised.explain(brief=True))
```

```text
True False
solve(K, y)
  through_a_form  (K)
    cholesky  (K)
    apply_product  (K)
      solve_triangular  (the root of K)
      solve_triangular  (the root of K, adjoint)
solve(K, y)
  through_a_form  (K)
    lu  (K)
    apply_product  (the factorization of K)
      apply_leaf  (factor 0 of the factorization of K, adjoint)
      solve_triangular  (factor 1 of the factorization of K)
      solve_triangular  (factor 2 of the factorization of K)
```

Without the promise, the planner cannot use a Cholesky factorization and chooses LU.
It never inspects the matrix to find out that it is positive definite.

### Starting from an array

The planner never reads entries, so it cannot discover structure in a matrix you
already have. [`stx.diagnose_structure(array)`][structax.diagnose_structure] can: it inspects a concrete 2D array once,
reports the properties it observes, and suggests builders and promises. It is a hint for
you to check, not an input to the planner.

```python
import numpy as np

import structax as stx

n = 6
a = 4 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
print(stx.diagnose_structure(a))
```

```text
StructureReport(shape=(6, 6), dtype=float64, density=44.4%, bandwidth=(1, 1))
Observed: symmetric, hermitian, positive_definite
Suggestions (check before promising):
  stx.toeplitz(..., stx.positive_definite)
  stx.banded(..., ..., stx.positive_definite)
  stx.dense(..., stx.positive_definite)
```

Comparisons are relative to the largest entry (`rtol=1e-8` by default), and
[`positive_definite`][structax.positive_definite] is tested only for nonempty Hermitian inputs of order at most 512;
otherwise it is `None`. The [`StructureReport`](../reference/planning.md#structax.diagnostics.StructureReport) fields hold each
observation.

## Derivative plans and column loops

Pass `derivative="reverse"` or `derivative="forward"` to [`stx.explain`][structax.explain], [`stx.cost`][structax.cost],
[`Plan.explain`][structax.api.Plan.explain], or [`Plan.cost`][structax.api.Plan.cost] to compile and inspect derivative work before running
any arrays. Reports separate primal and derivative work and identify retained factors
and contractions. Reverse arithmetic uses a conservative three-times estimate for
the scalar contraction regions differentiated by the backend, matching the convention
used for forward directional regions; backend fusion can reduce that work.

[`Limits(column_loops=0)`][structax.Limits] excludes plans that traverse matrix columns in maps, including
derivative column maps. The default, `None`, leaves the count unrestricted. A selected
column loop is reported by `explain` and [`InspectionReport.warnings`][structax.api.InspectionReport.warnings]: column-by-column
actions can require quadratic work or more. Ordinary batch maps do not count.

Automatic preconditioning orders sum terms by structure and keeps structurally tied
terms together. Reordering a sum therefore does not change which subset is chosen.

## Reading `explain`

[`plan.explain()`][structax.api.Plan.explain] prints the rule tree, then each rule's statement and source, then the
promises: those the plan verifies as a side effect of its own work, and those it relies
on unverified. The cost table comes last. [`stx.explain(queries, names={...})`][structax.explain] labels
operands by your names instead of their paths.

```python
import jax.numpy as jnp
import numpy as np

import structax as stx

n = 100
G = np.random.default_rng(0).standard_normal((n, n))
K = stx.dense(G @ G.T + n * np.eye(n), stx.positive_definite)
y = jnp.ones(n)
print(stx.explain((stx.solve(K, y), stx.logdet(K)), names={K: "K"}))
```

```text
solve(K, y)
  through_a_form  (K)
    cholesky  (K)  [shared by solve(K, y), logdet(K)]
    apply_product  (K)
      solve_triangular  (the root of K)
      solve_triangular  (the root of K, adjoint)
logdet(K)
  through_a_form  (K)
    cholesky  (K)  [shared]
    logdet_congruent  (K)
      logabsdet_leaf  (the root of K)

Rules
through_a_form  A query on A is the same query on any operator equal to A. For a product with an operator that has no action of its own (an inverse or a matrix function), a determinant or a diagonal, this asks for A in a form that can be solved with or that shows its spectrum, and answers on that. A real query answered through a complex form takes the real part, which is exact. A log determinant is answered on the form only by a rule that shows the form's definiteness.  [Structax.Closure.through_a_form]
cholesky  A = L Lᴴ with L lower triangular. A breakdown refutes positive definiteness, given that A is Hermitian: only its lower triangle is read.  [Golub & Van Loan, Matrix Computations, 4th ed., §4.2 · Structax.Dense.cholesky]
apply_product  (A B) x = A (B x).  [Structax.Closure.mul_mulVec]
solve_triangular  T⁻¹ x by substitution, in the orientation of T. A diagonal entry that is zero relative to its row is reported as `UNRESOLVED`.  [Golub & Van Loan, §3.1 · Structax.Closure.solve_triangular]
logdet_congruent  log det(X M Xᴴ) = log det M + 2 log |det X| for square invertible X, where M is a real diagonal (a congruence) or a direct sum of blocks (blockwise); with a diagonal M it also verifies definiteness, by Sylvester's law of inertia.  [Structax.Closure.inertia]
logabsdet_leaf  The log |det| of a diagonal or triangular matrix is the sum of the logs of the magnitudes of its diagonal; that of a permutation is zero.  [Structax.Closure.logabsdet_leaf]
verified  K positive_definite
relied on  K hermitian
stage | flops | stored entries | depth
factor | 353334 | 20002 | 4
solve(K, y) | 51304 | 21607 | 24
logdet(K) | 506 | 310 | 12
checks | 42260 | 11580 | 86
```

Each line of the tree is a rule and, in parentheses, the part of the expression it
applies to. `[shared by ...]` marks a node that several queries use and that runs once.
The Cholesky factorization verifies positive definiteness, since a breakdown would
refute it; the plan reads only the lower triangle, so Hermitian symmetry is relied on.
`brief=True` prints the tree alone.

## Cost before it runs

[`stx.cost`][structax.cost] evaluates the plan's program symbolically. Name the sizes of stored operands
to get a formula in those names; [`plan.cost()`][structax.api.Plan.cost] gives the same table in numbers.

```python
import jax.numpy as jnp
import numpy as np

import structax as stx

rng = np.random.default_rng(0)
m, n = 40, 64
G = rng.standard_normal((m, m))
A = stx.dense(G @ G.T + m * np.eye(m), stx.positive_definite)
c = np.zeros(n)
c[[0, 1, -1]] = 3.0, -1.0, -1.0
C = stx.circulant(c, stx.positive_definite)
K = stx.kron(A, C)
queries = (stx.solve(K, jnp.ones(m * n)), stx.logdet(K))
print(stx.cost(queries, names={A: "m", C: "n"}))
print(stx.plan(queries).cost())
```

```text
stage | flops | stored entries | depth
factor | 1/3 m^3 + 2 m^2 + n log₂(n) + 4 n + 322 | 2 m^2 + 4 n + 327 | 21
solve(K, y) | 2 m n log₂(n) + 2 m^2 n + 2 m n + 3 m^2 + 13 m + 4 n + 7 | 6 m n + 2 m^2 + 14 m + 3 n + 14 | 35
logdet(K) | 5 m + 8 n + 23 | 3 m + 6 n + 35 | 40
checks | 2 m n log₂(n) + m^2 n + 22 m n + 3 m^2 + 2 m + n + 62 | 17 m n + m^2 + 2 m + 81 | 93
m = 40, n = 64
stage | flops | stored entries | depth
factor | 25495 | 3783 | 21
solve(K, y) | 246223 | 19326 | 35
logdet(K) | 735 | 539 | 40
checks | 194446 | 45281 | 93
```

The formula is $O(m^3 + m^2 n + m n \log n)$: a Cholesky factorization of $A$, an FFT
of $C$, and their application along each axis of $y$. The `checks` row includes the
backward-error measurement of the solve and finiteness checks on both answers.
`plan.cost().dominant` returns the `(stage, Work)`
pair with the highest flop count (breaking ties by stored entries), or `None` for an
empty plan.

Some convenience builders compute their representation when you call them, before
any plan exists: [`stx.convolve`][structax.convolve], for example, transforms its kernel once. That work is
not part of the plan's cost.

### Ranking by estimated time

Among the plans within the limits, the planner chooses the cheapest. By default,
cheapest means the fewest coefficient-operator passes when shared and independent
iterations compete, then the fewest flops, then the fewest stored entries, then the
fewest instructions. Work shared between queries is counted once.

A [`TargetProfile`][structax.TargetProfile] replaces that order with one objective: estimated seconds on a target.
The estimate adds arithmetic time, the time to read and write each operand, and an
optional latency per instruction and sequential step. `Work.depth` adds across
sequential instructions, grows linearly for scans and logarithmically for associative
scans, and preserves the body depth for independent maps and batches. Empty work and
views have zero depth. Arithmetic is partitioned into immutable `kernel_flops` pairs;
`TargetProfile.kernel_rates` supplies rates for GEMM, GEMV, FFT, TRSM and elementwise
work, falling back to `flops_per_second` for other classes.

[`stx.calibrate_target(device="cpu")`][structax.calibrate_target] measures deterministic GEMM, GEMV, FFT, triangular
solve, memory-copy and dispatch workloads. It warms up and synchronizes each operation
and returns immutable device/dtype metadata. An omitted device uses the backend's
active default. PyTorch also accepts `"cuda:0"` or `torch.device(...)`; JAX accepts a
device object or platform string. NumPy accepts `"cpu"`. Calibration is explicit and
never changes the backend, its device, or a global planner setting.

```python
import jax.numpy as jnp

import structax as stx

K = stx.diag(jnp.arange(1.0, 9.0, dtype=jnp.float32), stx.positive_definite)
query = stx.solve(K, jnp.ones(8, dtype=jnp.float32))

measured = stx.plan(query, limits=stx.Limits(target=stx.calibrate_target()))
target = stx.TargetProfile("gpu", flops_per_second=1e13, bytes_per_second=1e12)
plan = stx.plan(query, limits=stx.Limits(target=target))
print([line for line in plan.explain().splitlines() if line.startswith("objective")])
```

```text
['objective  gpu: estimated 9.68e-11 s for numerical work before assembly']
```

The estimate counts logical reads and writes, so backend fusion and cache hits can make
the real time lower. The limits on formed matrices, flops and stored entries apply as
before. To rank with a cost model of your own, see
[a custom target](extending.md#a-custom-target).

### Explicit measurement-based tuning

[`stx.plan(query, tune=True)`][structax.api.entry.plan] measures the top feasible candidate policies on the input
arrays' active backend and device, then selects the smallest synchronized median.
`tune_candidates` bounds the number of policies tried (default 5), and `tune_repeats`
controls repetitions after warmup (default 5). Every candidate must satisfy [`Limits`][structax.Limits]
before it executes. Candidates returning a failure status are excluded; if none return
`OK`, tuning raises an error. Tuning with no target first calibrates one on that device.

Tuning reads values and clocks, so use it outside `jax.jit` and differentiation. The
returned plan can be reused inside JAX transformations. Measurements describe eager
execution and can rank differently from a fused, compiled application. With
`tune=False`, planning remains static, deterministic and cached by structure.

`plan.tuning` records immutable candidate times, predictions, the selected index,
profile, device and dtype. [`plan.telemetry`][structax.api.Plan.telemetry] reports work for factorization, each query
and checking. Tuned plans additionally report planning/tuning wall time and median
whole-program execution time; individual stage timings are left unspecified rather
than inferred from the whole-program measurement. Neither record retains input arrays.

## Limits

[`stx.Limits`][structax.Limits] caps what a plan may use.

| Field | Meaning |
|---|---|
| `form` | The largest matrix, in entries, that a plan may form from an operator that does not store one. The default is the largest input array ([`stx.to_dense`][structax.to_dense] defaults to 1,000,000 entries when `limits` is omitted). |
| `flops` | The plan's flop count, evaluated at the input sizes |
| `memory` | The plan's stored entries, evaluated at the input sizes |
| `budget` | Maximum count in each search stage: expanded goals, proposed fusions, extraction assignments and candidate policies checked against work limits |
| `target` | Optional cost model for ranking candidates that meet the limits |
| `column_loops` | The number of matrix-column maps a plan may use, derivative maps included; `0` forbids them, `None` leaves them unrestricted |
| `working_dtype` | A wider precision for intermediate work, such as `"float64"`; query values and input derivatives keep their own dtypes |

A plan over a limit is refused before it runs. It is never replaced by a cheaper
approximation; the error states the limit that was exceeded and the limit that would
admit the plan.

```python
import jax.numpy as jnp
import numpy as np

import structax as stx

n = 100
G = np.random.default_rng(0).standard_normal((n, n))
K = stx.dense(G @ G.T + n * np.eye(n), stx.positive_definite)
queries = (stx.solve(K, jnp.ones(n)), stx.logdet(K))
try:
    stx.plan(queries, limits=stx.Limits(flops=100_000), names={K: "K"})
except stx.PlanningError as error:
    print(error)
```

```text
cannot answer  solve(K, y), logdet(K)
  at       K
  missing  flops requires 1/3 input[0].shape[0]^3 + 9 input[0].shape[0] input[0].shape[1] + 2 input[0].shape[0]^2 + 20 input[0].shape[0] + 3 input[0].shape[1] + 17 input[1].shape[0] + 71 = 447404.3333333333, limit 100000
  options  limits=stx.Limits(flops=447405)
```

The `missing` line gives the cost as a formula and its value. `input[i]` is the `i`-th
array the queries read, in order of appearance: here `input[0]` is the matrix of `K` and
`input[1]` is the right-hand side. [`stx.cost`][structax.cost] with `names=` gives the same formula in your
own names.

## When there is no plan

A coordinate-sparse matrix with no promises can be applied, but not factored without
forming it, and forming it exceeds the default `form` limit. Structax does not form it
anyway. It lists what is missing and the changes that would give a plan, and each
option it lists has been tried.

```python
import jax.numpy as jnp
import numpy as np

import structax as stx

m = 20
T = 2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)
L = np.kron(T, np.eye(m)) + np.kron(np.eye(m), T)
rows, cols = np.nonzero(L)
A = stx.sparse(L[rows, cols], rows, cols, L.shape)
b = jnp.asarray(np.random.default_rng(0).standard_normal(m * m))
try:
    stx.plan(stx.solve(A, b), names={A: "A"})
except stx.PlanningError as error:
    print(error)
```

```text
cannot answer  solve(A, y)
  at       A
  missing  lu: forming the matrix needs 160000 entries; the limit is 1920
  options  limits=stx.Limits(form=160000)
           stx.solve(A, y, method=stx.BiCGSTAB())
           stx.assume(A, stx.positive_definite) with method=stx.Chebyshev()
           stx.assume(A, stx.positive_definite) with method=stx.FlexibleCG()
           stx.solve(A, y, method=stx.FlexibleGMRES())
           stx.assume(A, stx.positive_definite) with method=stx.BlockCG()
           stx.solve(A, y, method=stx.BlockGMRES())
           stx.assume(A, stx.positive_definite) with method=stx.CG()
           stx.assume(A, stx.hermitian) with method=stx.MINRES()
           stx.solve(A, y, method=stx.GMRES())
```

The second option promises that $A$ is positive definite, which a graph Laplacian plus
a Dirichlet boundary is, and names conjugate gradients.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
m = 20
T = 2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)
L = np.kron(T, np.eye(m)) + np.kron(np.eye(m), T)
rows, cols = np.nonzero(L)
A = stx.assume(stx.sparse(L[rows, cols], rows, cols, L.shape), stx.positive_definite)
b = jnp.asarray(np.random.default_rng(0).standard_normal(m * m))
x = stx.compute(stx.solve(A, b, method=stx.CG(rtol=1e-10)))

np.testing.assert_allclose(x.value, np.linalg.solve(L, b), rtol=1e-7)
print(x.status_name)
```

```text
OK
```

For a fixed sparsity pattern, [`stx.static_sparse`][structax.static_sparse] gives a sparse Cholesky factorization
instead; see the [sparse matrices example](../examples/sparse-matrices.md) and
[SciPy sparse matrices](frameworks-and-backends.md#scipy-sparse-matrices).

## Finding and reusing repeated work

A plan shares work only among the queries passed to one [`stx.compute`][structax.compute]. Queries made
later on the same values factor again unless you keep the factorization. Two tools
help:

- [`with stx.inspect() as report:`][structax.inspect] records every plan that runs inside the block.
  [`report.duplicate_factorizations`][structax.api.InspectionReport.duplicate_factorizations] lists the factorizations of the same arrays that ran
  more than once, each with a remedy, and `print(report)` lists every call with its
  location, its cost and the promises it relied on.
- [`stx.factor(K, serve=...)`][structax.api.factor.factor] factors once and returns an operator that holds the factors.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n = 200
G = rng.standard_normal((n, n))
K = stx.dense(G @ G.T + n * np.eye(n), stx.positive_definite)
y1, y2 = jnp.asarray(rng.standard_normal((2, n)))

with stx.inspect() as report:
    stx.compute(stx.solve(K, y1))
    stx.compute(stx.solve(K, y2))
for repeat in report.duplicate_factorizations:
    print(repeat.form, len(repeat.locations), repeat.remedy)

F = stx.factor(K, serve=(stx.solve, stx.logdet))
with stx.inspect() as report:
    x1 = stx.compute(stx.solve(F, y1))
    x2, logdet = stx.compute((stx.solve(F, y2), stx.logdet(F)))
print(len(report.duplicate_factorizations))
print(stx.plan(stx.solve(F, y1)).explain(brief=True))
```

```text
root 2 Combine in one stx.compute((q1, q2)) or reuse F = stx.factor(K, serve=...).
0
solve(K, y)
  apply_product  (K)
    solve_triangular  (within K)
    solve_triangular  (within K)
```

`F` is an operator like any other. `F + stx.low_rank(U)` is solved by the Woodbury
identity around the kept factor, and solves on `F` still measure their backward error
against `K` as written.

## Choosing a CG budget from spectral bounds

If every eigenvalue of a positive definite operator lies in a known interval, CG has an a
priori bound on its relative residual. [`CG.from_spectrum`][structax.methods.CG.from_spectrum] turns that bound into a maximum
iteration count. The bound holds in exact arithmetic; the run still checks convergence
on the operator as written.

```python
import jax
import jax.numpy as jnp

import structax as stx

d = jnp.linspace(2.0, 3.0, 64)
K = stx.diag(d, stx.positive_definite)
b = jnp.ones_like(d)
cg = stx.CG.from_spectrum(K, (2.0, 3.0), rtol=1e-5)
queries = (
    stx.solve(K, b, method=cg),
    stx.logdet(K, method=stx.SLQ(probes=8, steps=12), key=jax.random.key(0)),
)
solution, logdet = stx.compute(queries, limits=stx.Limits(form=0))
residual = jnp.linalg.norm(b - d * solution.value) / jnp.linalg.norm(b)
print(solution.status_name, logdet.status_name, bool(residual <= cg.rtol))
```

```text
OK OK True
```

CG solves and SLQ estimates on the same operator in one [`stx.compute`][structax.compute] share their products
with the operator. Each keeps its own preconditioner, stopping test and probes, and when
their budgets differ the longer recurrence finishes on its own. Sharing stores several
Lanczos bases at once; a `memory` limit makes the planner choose independent calls that
stream one probe at a time instead. The solve meets its tolerance; the log determinant
reports the standard error across probes, and finite Lanczos quadrature can add error
even when every probe agrees.

Rule authors can declare their own shared computations and offer methods to
[`stx.Approx`][structax.Approx]; see [Extending Structax](extending.md).
