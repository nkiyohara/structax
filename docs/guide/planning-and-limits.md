# Planning and limits

A plan is chosen from the structure of the queries and the promises on their operators,
before any number is read. This page covers what a plan guarantees about memory, when
planning happens, how to read a plan and its cost, how to tighten the limits, and how
to find work that runs twice. [How it works](../concepts/how-it-works.md) explains how
the planner searches.

With JAX, you can use concrete `jax.ShapeDtypeStruct` inputs for `plan`,
`explain` and `cost`, including those methods on an `@stx.compute` builder.
For example, plan `stx.solve(stx.diag(spec_d, stx.positive_definite), spec_b)`
with two distinct specifications, then call `plan(d, b)` with matching real
arrays in input slot order. You can also pass the original query structure
with real arrays. Execution, factorization, tuning and `plan.compile()`
require concrete data.

## The default formation limit

With the default [`stx.Limits()`](../reference/planning.md), a plan forms no matrix with
more entries than the largest input array or the longest vector dimension of the queried
operators, whichever is larger; requesting a contraction or dense readout also allows
space for that output. It does not fall back to a dense factorization
when a structured route is missing, and it does not switch to an iterative method that
the query did not name or permit. A query that has no plan within the limits is refused before anything runs,
with a list of changes that would give one.

A coordinate-sparse matrix with no promises can be applied, but not factored without
forming it, and forming this one needs 160,000 entries against an input of 1,920:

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
  missing  lu: forming the matrix needs 160,000 entries; Limits.max_dense_entries is 1,920
  options  stx.solve(A, y, method=stx.methods.Auto())
           limits=stx.Limits(max_dense_entries=160000)
           stx.solve(A, y, method=stx.methods.GMRES()) (also BiCGSTAB, FlexibleGMRES)
           stx.assume(A, stx.positive_definite) with method=stx.methods.CG()
  note     Remedy search truncated after 10 trials.
```

The planner tries up to ten distinct changes and lists those that work. The note means
other changes may work too. The fourth option promises that $A$ is positive
definite, which a graph Laplacian with a Dirichlet boundary is, and names conjugate
gradients:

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
x = stx.results(stx.solve(A, b, method=stx.methods.CG(rtol=1e-10)))
print(x.status_name, int(x.diagnostics.iterations))
```

```text
OK 73
```

??? success "Checked against a dense solve"

    ```python
    np.testing.assert_allclose(x.value, np.linalg.solve(L, b), rtol=1e-7)
    ```

`method=stx.methods.Auto()` would let the planner choose an exact rule where one fits and an
iterative method otherwise. For a fixed sparsity pattern,
[`stx.sparsity.static_sparse`](../reference/structures.md) gives a sparse Cholesky
factorization instead; see the [sparse matrices example](../examples/sparse-matrices.md)
and [SciPy sparse matrices](frameworks-and-backends.md#scipy-sparse-matrices).

`stx.Limits(max_dense_entries=0)` is stricter than the default: it forbids forming any
matrix, even a small core such as the $k \times k$ capacitance matrix of a Woodbury
solve. Use it to insist on a matrix-free plan.

## Promises and plan selection

Two operators with the same structure and promises receive the same plan, whatever
their entries. A different promise counts as a different structure.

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
      solve_triangular  (the square-root factor of K)
      solve_triangular  (the square-root factor of K, adjoint)
solve(K, y)
  through_a_form  (K)
    lu  (K)
    apply_product  (the factorization of K)
      apply_leaf  (factor 0 of the factorization of K, adjoint)
      solve_triangular  (factor 1 of the factorization of K)
      solve_triangular  (factor 2 of the factorization of K)
```

Without the promise, the planner cannot use a Cholesky factorization and chooses LU.
It does not inspect the matrix to determine whether it is positive definite.

## Planning happens at trace time

A plan can be reused when the query and operator structure, shared input slots,
shapes, dtypes, promises, method options, backend, rules, verification policy
and limits match. Array values can change without a new search. Replacing a
shared array by two independent arrays changes the input layout. A cached plan
still evaluates its numerical factors on the supplied arrays.
Under `jax.jit` planning runs while JAX traces the function. The compiled program
contains only the array operations of the chosen factorizations, query evaluation and
checks, so a warm call runs neither Python code nor the planner.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)


@jax.jit
@stx.compute
def gaussian_terms(K, y):
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K)


rng = np.random.default_rng(0)
n, k = 1000, 10
with stx.api.record_plans() as recording:
    for step in range(5):
        d = jnp.asarray(rng.uniform(1.0, 2.0, n))
        U = jnp.asarray(rng.standard_normal((n, k)))
        K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
        x, logdet = gaussian_terms(K, jnp.ones(n))
print(len(recording.plans), len(recording.calls))
```

```text
1 1
```

Five calls made one plan, and only the first, which traced the function, reached
Python. The same holds for `@torch.compile` over `@stx.compute`, and for
[`Plan.compile()`](../reference/planning.md), which returns a plan whose numerical
calls run through `jax.jit` or `torch.compile`. Operators pass through the `jax.jit`
boundary like any pytree, so a function can take `K` as an argument, as above, or build
it inside from arrays.

## Choosing the optimization objective

By default, `optimize="forward"` chooses a plan for evaluating your function.
Structax plans derivatives on demand and can reuse the chosen factors. This
keeps ordinary inference free of derivative planning and dependency tracing.

If you expect a backward pass, `optimize="joint"` prices evaluation plus one
reverse pass. A plan that forms a shared product once can cost more to
evaluate and save work across several right-hand sides in reverse.

| Request | Reverse work included in plan selection |
|---|---|
| `optimize="forward"` | None |
| `optimize="joint"` | All differentiable inputs |
| `optimize="joint", argnums=0` on a builder | Inputs that depend on its first parameter |
| `optimize="joint", argnums=(0, 2)` on a builder | Inputs that depend on the first or third parameter |
| `optimize="joint", wrt=(b,)` on a query | The bound array `b` |
| `optimize="joint"` and an empty tuple for the selector | None, with a separate joint cache entry |

`argnums` counts parameters from zero in the declared signature. A single
integer and a one-element tuple have the same meaning. Passing keywords in
a different order keeps their positions. A bound method starts at the first
parameter after its receiver. Each variadic parameter counts as one container.

Here the first parameter is `theta`. The diagonal depends on it through an
exponential. The plan prices its reverse work, and the derivative with
respect to `b` is still available.

```python
import jax
import jax.numpy as jnp
import structax as stx


@stx.compute(optimize="joint", argnums=0)
def solve_scaled(theta, b):
    return stx.solve(stx.diag(jnp.exp(theta)), b)


theta = jnp.log(jnp.array([2.0, 4.0]))
b = jnp.array([6.0, 8.0])
plan = solve_scaled.plan(theta, b)
assert plan.objective.argnums == (0,)
assert plan.objective.selected == (0,)
db = jax.grad(lambda rhs: solve_scaled(theta, rhs).sum())(b)
assert jnp.allclose(db, jnp.array([0.5, 0.25]))

K = stx.diag(jnp.exp(theta))
rhs_plan = stx.plan(stx.solve(K, b), optimize="joint", wrt=(b,))
assert rhs_plan.joint_cost.selected == (1,)
```

For a query, pass an operator such as `K` or its bound array leaves.
A constructed query has no builder signature, so `wrt` matches operands by
identity. An equal copy or an earlier input like `theta` has no link to the
already constructed diagonal. Invalid positions, selectors with no
differentiable arrays and selectors on the forward objective raise
`ValueError`. Keys, indices and statuses are excluded.

Keep builders pure. Structax traces JAX equations and observes PyTorch
tensor operations, retaining all paths to shared arrays in nested arguments.
A derived slot can depend on several parameters. For opaque calculations,
including derived NumPy arrays, a nonempty request expands to include
potentially affected slots. Inspect `plan.explain()` for the request, paths,
widening and effective slots. A JAX builder that needs concrete host values
may run again in eager mode. For compiled code, use traceable array operations.

The joint score uses combined FLOPs or estimated seconds with a hardware
profile. It counts shared work once and charges the selected reverse work
against FLOP, storage and column-loop limits. The derivative estimate covers
the Structax program beginning at its input slots. Outer operations like
`exp` remain in the framework. A request for a derivative report, such as
`plan.cost(derivative="forward")` for a JVP, is independent of this score.
The hint does not prevent a supported gradient. An unselected derivative may
need more resources than the selected one.

Selection compares generated feasible programs. For up to ten tensor operands
the joint search retains feasible contraction orders within the search budget.
Larger networks use greedy contraction. Exhausting the budget raises
`SearchBudgetExceeded`. If no generated plan can serve the selected reverse
pass within limits, planning fails. Measured tuning (`tune=stx.api.Tuning()`) is available
only for the forward objective.

Plans with the same effective slots can share a compiled program while
retaining their own explanations. Saved plans use schema 3. Recreate older
plan files from the original queries. Saved operators still use schema 2.

## Reading `explain`

Use `stx.cost(queries).compute` for the shared factorization and all queries.
The `total` property adds the checks. Both preserve symbolic sizes.
The final line of a full explanation compares flops at the given sizes.
If checks dominate, try `verify_residuals=False` to see what skipping residuals saves.

[`plan.explain()`](../reference/planning.md) prints the rule tree, then each rule's
statement and source, then the promises: those the plan verifies as a side effect of
its own work, and those it relies on unverified. The cost table follows.
`stx.explain(queries, names={...})` labels operands by your names instead of their
paths.

```python
import jax.numpy as jnp
import numpy as np

import structax as stx

n = 100
G = np.random.default_rng(0).standard_normal((n, n))
K = stx.dense(G @ G.T + n * np.eye(n), stx.positive_definite)
y = jnp.ones(n)
report, summary = stx.explain((stx.solve(K, y), stx.logdet(K)), names={K: "K"}).rsplit("\n", 1)
print(report)
```

```text
solve(K, y)
  through_a_form  (K)
    cholesky  (K)  [shared by solve(K, y), logdet(K)]
    apply_product  (K)
      solve_triangular  (the square-root factor of K)
      solve_triangular  (the square-root factor of K, adjoint)
logdet(K)
  through_a_form  (K)
    cholesky  (K)  [shared]
    logdet_congruent  (K)
      logabsdet_leaf  (the square-root factor of K)

Rules
through_a_form  A query on A is the same query on any operator equal to A. For a product with an operator that has no action of its own (an inverse or a matrix function), a determinant or a diagonal, this asks for A in a form that can be solved with or that shows its spectrum, and answers on that. A real query answered through a complex form takes the real part, which is exact. A log determinant is answered on the form only by a rule that shows the form's definiteness.  [Structax.Closure.through_a_form]
cholesky  A = L Lᴴ with L lower triangular. For finite input, a breakdown refutes positive definiteness given that A is Hermitian. The factorization uses the lower triangle.  [Golub & Van Loan, Matrix Computations, 4th ed., §4.2 · Structax.Dense.cholesky]
apply_product  (A B) x = A (B x).  [Structax.Closure.mul_mulVec]
solve_triangular  T⁻¹ x by substitution, in the orientation of T. A diagonal entry that is zero relative to its row is reported as `UNRESOLVED`.  [Golub & Van Loan, §3.1 · Structax.Closure.solve_triangular]
logdet_congruent  log det(X M Xᴴ) = log det M + 2 log |det X| for square invertible X, where M is a real diagonal (a congruence) or a direct sum of blocks (blockwise); with a diagonal M it also verifies definiteness, by Sylvester's law of inertia.  [Structax.Closure.inertia]
logabsdet_leaf  The log |det| of a diagonal or triangular matrix is the sum of the logs of the magnitudes of its diagonal; that of a permutation is zero.  [Structax.Closure.logabsdet_leaf]
verified  K hermitian, K positive_definite
stage       |  flops | stored entries | depth
factor      | 463539 |         110311 |    23
solve(K, y) |  51204 |          21506 |    23
logdet(K)   |   1210 |            916 |    22
checks      |  50932 |          20543 |    42
```

The final line, stored separately in `summary`, reports full checks and compares
515953 compute flops with 50932 check flops.

Each line of the tree is a rule and, in parentheses, the part of the expression it
applies to. `[shared by ...]` marks a node that several queries use and that runs once.
The Cholesky factorization reads the lower triangle. For a stored dense matrix,
the plan also compares conjugate pairs across both triangles. The factor stage
includes this quadratic work even with `verify_residuals=False`. The log determinant
reuses the symmetry check and compares squared Cholesky pivots with the
original diagonal in linear time.
`brief=True` prints the tree alone. For a picture of the same plan, see
[diagrams](#diagrams).

## Diagrams

`Plan.diagram()` draws the plan's program as a data-flow graph, and a function
decorated with `@stx.compute` has a `.diagram(...)` method that names the inputs after
its arguments. The result renders to Mermaid or Graphviz DOT, and to SVG, PNG or PDF
when Graphviz is installed. The hottest instructions are highlighted, and the checks
each instruction carries are shown as `!` badges.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)


@stx.compute
def gaussian_terms(K, y):
    return stx.inv(K) @ y, stx.logdet(K)


G = np.random.default_rng(0).standard_normal((4, 4))
K = stx.dense(G @ G.T + 4 * np.eye(4), stx.positive_definite)
print(gaussian_terms.diagram(K, jnp.ones(4)).to_mermaid())
```

```text
flowchart LR
  v0["K: f64[n, n]"]
  v1["y: f64[n]"]
  v2["cholesky<br/>1/3·n³ FLOPs<br/>! positive_definite<br/>! finite<br/>! hermitian"]:::hot
  v3["solve_triangular<br/>n² FLOPs<br/>! unresolved"]
  v4["diagonal<br/>! finite"]
  v5["solve_triangular<br/>n² FLOPs<br/>! positive_definite<br/>! finite<br/>! hermitian<br/>! unresolved<br/>! residual"]
  v6["constant<br/>2"]
  v7["abs<br/>n FLOPs"]
  v8["log<br/>n FLOPs"]
  v9["sum<br/>n FLOPs"]
  v10["mul<br/>1 FLOP<br/>! positive_definite<br/>! finite<br/>! hermitian<br/>! unresolved"]
  v11["output 0"]
  v12["output 1"]
  v0 --> v2
  v2 --> v3
  v1 --> v3
  v2 --> v4
  v2 --> v5
  v3 --> v5
  v4 --> v7
  v7 --> v8
  v8 --> v9
  v6 --> v10
  v9 --> v10
  v5 --> v11
  v10 --> v12
  classDef hot fill:#ffdfac,stroke:#a45a00,stroke-width:2px
```

The same diagram, rendered:

```mermaid
flowchart LR
  v0["K: f64[n, n]"]
  v1["y: f64[n]"]
  v2["cholesky<br/>1/3·n³ FLOPs<br/>! positive_definite<br/>! finite<br/>! hermitian"]:::hot
  v3["solve_triangular<br/>n² FLOPs<br/>! unresolved"]
  v4["diagonal<br/>! finite"]
  v5["solve_triangular<br/>n² FLOPs<br/>! positive_definite<br/>! finite<br/>! hermitian<br/>! unresolved<br/>! residual"]
  v6["constant<br/>2"]
  v7["abs<br/>n FLOPs"]
  v8["log<br/>n FLOPs"]
  v9["sum<br/>n FLOPs"]
  v10["mul<br/>1 FLOP<br/>! positive_definite<br/>! finite<br/>! hermitian<br/>! unresolved"]
  v11["output 0"]
  v12["output 1"]
  v0 --> v2
  v2 --> v3
  v1 --> v3
  v2 --> v4
  v2 --> v5
  v3 --> v5
  v4 --> v7
  v7 --> v8
  v8 --> v9
  v6 --> v10
  v9 --> v10
  v5 --> v11
  v10 --> v12
  classDef hot fill:#ffdfac,stroke:#a45a00,stroke-width:2px
```

One Cholesky factorization, highlighted as the most expensive instruction, feeds both
outputs: the two triangular solves of `inv(K) @ y` and the log-diagonal sum of
`logdet(K)`. The badges name the checks each instruction carries, such as the
positive-definiteness verified by the factorization and the residual of the solve.

`diagram.to_dot()` gives the Graphviz source, and `diagram.save("plan.svg")` writes a
file in the format its suffix names. `Plan.diagram(derivative="reverse")` draws the
reverse-mode program instead, and `show_checks=True` expands every check into its own
instruction. [How it works](../concepts/how-it-works.md#4-program-assembly) shows the
diagram of a larger plan.

## The program as text

`Plan.program()` prints the same program as SSA text without executing it, and a
function decorated with `@stx.compute` has a `.program(...)` method that names the
inputs after its arguments. Each line assigns one kernel call to a register `%k`. The
comment after `#` gives its flops as a formula in the input sizes, whose values are
listed on the first line of the program, and the list after `!` names the checks that
guard the value.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)


@stx.compute
def gaussian_terms(K, y):
    return stx.inv(K) @ y, stx.logdet(K)


G = np.random.default_rng(0).standard_normal((4, 4))
K = stx.dense(G @ G.T + 4 * np.eye(4), stx.positive_definite)
print(gaussian_terms.program(K, jnp.ones(4)))

plan = gaussian_terms.plan(K, jnp.ones(4))
full = plan.program(show_checks=True, output_names=["x", "logdet"])
print(len(full.source.splitlines()), "lines")
print(full.source.splitlines()[-2].strip())
```

```text
// checks omitted: use show_checks=True
program(K: f64[n, n], y: f64[n]) {  # n=4
  %0 = cholesky(K)  ! positive_definite, finite, hermitian  # 1/3·n³
  %1 = solve_triangular(%0, y, lower=True, orientation='plain', unit=False)  ! unresolved  # n²
  %2 = diagonal(%0)  ! finite
  %3 = solve_triangular(%0, %1, lower=True, orientation='adjoint', unit=False)  ! positive_definite, finite, hermitian, unresolved, residual  # n²
  %4 = constant(dtype=f64, value=2)
  %5 = abs(%2)  # n
  %6 = log(%5)  # n
  %7 = sum(%6)  # n
  %8 = mul(%4, %7)  ! positive_definite, finite, hermitian, unresolved  # 1
  return (%3, %8)
}
139 lines
return (x=output(%127, status=%124, backward_error=%105, residual_norm=%106, rhs_norm=%107), logdet=output(%137, status=%135))
```

With the default `show_checks=False` the check instructions are left out, and the first
line says so. `show_checks=True` includes every check, diagnostic and status; the full
program of this plan has 139 lines and returns each output with its status, and the
solve with its backward error and the norms it is computed from. The options are those
of `diagram` without `format`: `derivative="reverse"` or `"forward"` shows a derivative
program, and `input_names` and `output_names` label the inputs and outputs.

`str(text)` and `text.source` give the text, and notebooks show it as preformatted
text. `text.save(path)` writes it to a file after two comment lines that name the
Structax version and the plan fingerprint. The text is an experimental display: its
syntax may change, it has no parser, and a hash of it is not a verification
fingerprint. The checked executables of [Lean proofs](../concepts/lean-proofs.md)
compute their own fingerprints from the program, the kernels and the toolchain.

## Cost estimates

[`stx.cost`](../reference/planning.md) evaluates the plan's program symbolically. Name
the sizes of stored operands to get a formula in those names; `plan.cost()` gives the
same table in numbers.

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
stage       |                                                    flops |                  stored entries | depth
factor      |           1/3 m^3 + 13 m^2 + n log₂(n) + 2 m + 4 n + 264 |        11 m^2 + 3 m + 4 n + 273 |    39
solve(K, y) | 2 m n log₂(n) + 2 m^2 n + 2 m n + 3 m^2 + 12 m + 5 n + 7 | 6 m n + 2 m^2 + 13 m + 4 n + 13 |    35
logdet(K)   |                                          12 m + 6 n + 32 |                  9 m + 3 n + 45 |    50
checks      |                      2 m n log₂(n) + m^2 n + 10 m n + 20 |                      8 m n + 24 |    29
m = 40, n = 64
stage       |  flops | stored entries | depth
factor      |  43117 |          18249 |    39
solve(K, y) | 246247 |          19349 |    35
logdet(K)   |    896 |            597 |    50
checks      | 158740 |          20504 |    29
```

The formula is $O(m^3 + m^2 n + m n \log n)$: a Cholesky factorization of $A$, an FFT
of $C$, and their application along each axis of $y$. The dense equivalent would
factor an $mn \times mn$ matrix at $\tfrac13 (mn)^3$ flops. The `checks` row includes
the backward-error measurement of the solve and finiteness checks on both answers.
`plan.cost().dominant` returns the `(stage, Work)` pair with the highest flop count.

Some builders compute their representation when you call them, before any plan exists:
`stx.structures.convolution`, for example, transforms its kernel once. That work is
not part of the plan's cost.

## Limits

[`stx.Limits`](../reference/planning.md) caps the resources of a plan. The three
main fields are:

| Field | Meaning |
|---|---|
| `max_dense_entries` | The largest matrix, in entries, that a plan may form from an operator that does not store one. `None`, the default, allows the larger of the largest input array and the longest vector dimension of the queried operators (plus output space for a requested contraction or dense readout); `0` forbids forming any. `stx.to_dense` allows 1,000,000 entries when `limits` is omitted. |
| `max_flops` | The plan's flop count, evaluated at the input sizes |
| `max_stored_entries` | The plan's stored entries, evaluated at the input sizes |

On PyTorch, `max_stored_entries` also counts the level schedule of a sparse direct plan:
its packed index tables and the dense fronts in use at one time. The tables take about
four integers per factor entry. A plan over the limit is refused before they are
allocated.

A plan over a limit is refused before it runs. It is not replaced by a cheaper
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
    stx.plan(queries, limits=stx.Limits(max_flops=100_000), names={K: "K"})
except stx.PlanningError as error:
    print(error)
```

```text
cannot answer  solve(K, y), logdet(K)
  at       K
  missing  the plan needs 1/3·n³ + 23·n² + 35·n + 52 = 566,885 flops (n = 100); Limits.max_flops is 100,000
  options  limits=stx.Limits(max_flops=566886)
```

??? note "Advanced limits"

    | Field | Meaning |
    |---|---|
    | `max_column_loops` | The number of matrix-column maps a plan may use, derivative maps included; `0` forbids them, `None` leaves them unrestricted |
    | `working_dtype` | A wider precision for intermediate work, such as `"float64"`; query values and input derivatives keep their own dtypes |
    | `cost_model` | An explicit cost model for ranking the plans that meet the limits; see [ranking by estimated time](#ranking-by-estimated-time) |
    | `search_budget` | The maximum count in each search stage: saturation, goal expansion, fusion proposals, extraction and candidate policies. Exhaustion raises `SearchBudgetExceeded`. |

### Precision and search limits

For a poorly conditioned float32 solve, pass
`limits=stx.Limits(working_dtype="float64")` to `stx.plan` or `@stx.compute`.
The plan widens intermediate work and casts the answer back to its query dtype.
With verification enabled, the residual and backward error describe the rounded
answer. The plan evaluates the residual of the original equation in working
precision and compares the backward-error estimate with
$\tau(n, \mathrm{dtype})$ for the answer dtype, as described in
[what a solve checks](results-and-failures.md#what-a-solve-checks). The rounding of
the final cast can therefore make one column `UNRESOLVED` while the other columns
remain usable. Widening reduces the rounding error committed inside the
computation. The forward error of the returned answer still grows with the condition
number, in units of the working precision, and includes the rounding of the final
cast.
Input derivatives retain their input dtypes. Widening cannot recover information
lost before the call. Enable `jax_enable_x64` before planning on JAX. A request
for unsupported double precision raises a planning error.

For a real dense positive-definite matrix, you can choose the precision of the
factor separately. The experimental import still names the same method.
The default library now includes it.

```python
import numpy as np

import structax as stx

A = np.array([[2.0, 0.25], [0.25, 3.0]], dtype=np.float32)
b = np.ones(2, dtype=np.float32)
method = stx.methods.IterativeRefinement(factor_dtype="float32", residual_dtype="float64")
query = stx.solve(stx.dense(A, stx.positive_definite), b, method=method)
with stx.use_backend("numpy"):
    plan = stx.plan(query)
    (entry,) = plan.precision
    x = plan(query)
```

Each call computes one float32 Cholesky factor for the initial solve and all
corrections. The residual precision is at least the requested precision and
the working precision of this solve. Wider inputs or a wider `working_dtype`
take precedence. The returned array keeps the ordinary solve dtype.
The derivative solves $A\,dx = db - dA\,x$ using the retained factor.

`plan.precision` lists the factor, working, residual and output dtypes for each
query in order. `entry.original_operator_checked` records whether the plan
checks the returned answer against the original operator. With
`verify_residuals=False`, refinement still checks internal convergence.
A low-precision factor alone gives no bound on the final answer. Inspect
`plan.results(query)` for the status of each right-hand side.

`search_budget` limits each search stage independently. Exhaustion raises
`stx.SearchBudgetExceeded` even if a candidate has been seen. Inspect the
reported stage and raise the budget or narrow the set of candidate methods.
A larger search budget leaves formation limits and solver iteration limits intact.

### Automatic preconditioning

`stx.methods.CG()` defaults to `preconditioner="auto"`. The planner considers candidates
whose setup and application fit the structure, promises and limits. Jacobi
uses a structured diagonal query, which can be cheap for `diag + low_rank`,
a stored $J^\mathsf{T}J+\lambda I$, banded matrices and block diagonals.
A matrix-free Jacobian may lack an affordable diagonal. Other candidates include
block Jacobi and Chan's circulant approximation for Toeplitz matrices. For a
Kronecker or Toeplitz matrix plus a varying diagonal, one candidate replaces the
diagonal by its mean, which keeps the structure and gives a cheap exact inverse.
For each feasible inverse, the planner prices preparation once and variable
work per iteration with the selected cost model. All candidates use the same
iteration budget. A cheaper step can still take more iterations to converge.
Inspect `plan.explain()` to see which candidate was selected.
`stx.methods.CG(preconditioner=None)` disables automatic preconditioning.

For a timing comparison, hold the operator, tolerance, precision, initial
guess and preconditioner fixed. Report the iteration count, independent residual
checks and preconditioner setup cost. Compare automatic preconditioning separately.
The script `benchmarks/compare_cg.py` warms up each compiled function and waits
for each device result before stopping the timer. Record the device with the
numbers. A speedup measured on one GPU is specific to that configuration.

### Reproducing the CG comparison

The measurements below used the JAX 0.12.1 implementation and the Structax 0.3.3
development wheel on a shared NVIDIA RTX 6000 Ada. Both solvers used a zero initial guess,
a limit of 512 steps, the highest JAX matrix multiplication precision and
the same preconditioner. Each run used 15 synchronized solves after warmup.
The automatic choice was Jacobi in both problems. Its construction is part
of each solve. The table gives Structax iteration counts and the largest
independently recomputed relative residual across both solvers and both
settings of Structax's additional verification action.

| Problem, order 1,024 | Dtype | Relative tolerance | No preconditioner | Jacobi | Residual upper bound |
| --- | --- | ---: | ---: | ---: | ---: |
| Gauss–Newton | float64 | 1e-9 | 33 | 33 | 6.10e-10 |
| Diagonal plus rank 16 | float64 | 1e-9 | 105 | 7 | 9.03e-10 |
| Gauss–Newton | float32 | 1e-5 | 19 | 19 | 7.49e-6 |
| Diagonal plus rank 16 | float32 | 1e-5 | 60 | 4 | 9.87e-6 |

The GPU was shared, so these runs support a comparison of iterations and
residuals only. To repeat the float64 run, use the following command with
and without `--verify`. For float32 set `--dtype float32 --rtol 1e-5`.

```sh
JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest \
  python benchmarks/compare_cg.py --size 1024 --steps 512 --repeats 15 \
  --dtype float64 --rtol 1e-9 --verify
```

## Finding and reusing repeated work

A plan shares work only among the queries passed to one `stx.compute`. Later queries
on the same values factor again unless the factorization is kept.
`with stx.api.record_plans() as recording:` records every plan that runs inside the
block. `recording.duplicate_factorizations` lists the factorizations of the same
arrays that ran more than once, each with a remedy, and `print(recording)` lists
every call with its location, its cost and the promises it relied on.
[`stx.factor(K, for_queries=...)`](../reference/planning.md) factors once and returns
an operator that holds the factors.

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

with stx.api.record_plans() as recording:
    stx.compute(stx.inv(K) @ y1)
    stx.compute(stx.inv(K) @ y2)
for repeat in recording.duplicate_factorizations:
    print(repeat.remedy)

F = stx.factor(K, for_queries=(stx.solve, stx.logdet))
with stx.api.record_plans() as recording:
    x1 = stx.compute(stx.inv(F) @ y1)
    x2, logdet = stx.compute((stx.inv(F) @ y2, stx.logdet(F)))
print(len(recording.duplicate_factorizations))
```

```text
Combine in one stx.compute((q1, q2)) or reuse F = stx.factor(K, for_queries=...).
0
```

`F` is an operator like any other. `F + stx.low_rank(U)` is solved by the Woodbury
identity around the kept factor, and solves on `F` still measure their backward error
against `K` as written.

### Reusing a symbolic analysis across values

A sparse factorization first chooses an ordering and finds the filled pattern, which
depend on the sparsity pattern alone.
[`stx.sparsity.sparse_factor_closure`](../reference/structures.md) runs that analysis
once. Each call to `closure.factor` then factors new numbers on the same pattern and
keeps none of the earlier ones. For a likelihood fit through one closure, see
[one sparse analysis for many matrices](updating-factors.md#one-sparse-analysis-for-many-matrices).

The matrix here is $sI + L$ for the Laplacian $L$ of a path with $n$ nodes and three
shifts $s > 0$. It is strictly diagonally dominant with a positive diagonal, so it is
positive definite for every shift:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
n = 50
i = np.arange(n - 1)
rows = np.concatenate([np.arange(n), i, i + 1])  # the diagonal, then both off-diagonals
cols = np.concatenate([np.arange(n), i + 1, i])
degree = np.full(n, 2.0)
degree[[0, -1]] = 1.0


def values(shift):
    return jnp.asarray(np.concatenate([shift + degree, -np.ones(2 * (n - 1))]))


template = stx.sparsity.static_sparse(values(1.0), rows, cols, (n, n), stx.positive_definite)
closure = stx.sparsity.sparse_factor_closure(template)  # the symbolic analysis
b = jnp.ones(n)
for shift in (0.5, 1.0, 2.0):
    F = closure.factor(values(shift))  # the numerical factorization
    x, logdet = stx.compute((stx.solve(F, b), stx.logdet(F)))
    dense = np.zeros((n, n))
    dense[rows, cols] = values(shift)
    np.testing.assert_allclose(x, np.linalg.solve(dense, b), rtol=1e-10)
    np.testing.assert_allclose(logdet, np.linalg.slogdet(dense)[1], rtol=1e-12)
    print(shift, stx.Status(int(F.status)).name)
print(closure.kind, closure.factor_nnz)
```

```text
0.5 OK
1.0 OK
2.0 OK
cholesky 99
```

`closure.factor` also accepts a `static_sparse` matrix, and raises `ValueError` if its
pattern or ordering differs from the template's. A matrix that is not positive definite
gives a factor with the status `VIOLATED`.

## Choosing a CG budget from spectral bounds

If every eigenvalue of a positive definite operator lies in a known interval, CG has an
a priori bound on its relative residual. `stx.methods.CG.from_spectrum` turns that bound into a
maximum iteration count. The bound holds in exact arithmetic; the run still checks
convergence on the operator as written.

```python
import jax
import jax.numpy as jnp

import structax as stx

d = jnp.linspace(2.0, 3.0, 64)
K = stx.diag(d, stx.positive_definite)
b = jnp.ones_like(d)
cg = stx.methods.CG.from_spectrum(K, (2.0, 3.0), rtol=1e-5)
queries = (
    stx.solve(K, b, method=cg),
    stx.logdet(K, method=stx.methods.SLQ(num_probes=8, num_steps=12), key=jax.random.key(0)),
)
solution, logdet = stx.results(queries, limits=stx.Limits(max_dense_entries=0))
residual = jnp.linalg.norm(b - d * solution.value) / jnp.linalg.norm(b)
print(solution.status_name, logdet.status_name, bool(residual <= cg.rtol))
```

```text
OK OK True
```

CG solves and SLQ estimates on the same operator in one `stx.compute` share their
products with the operator. Each keeps its own preconditioner, stopping test and
probes, and when their budgets differ the longer recurrence finishes on its own.
Sharing stores several Lanczos bases at once; a `max_stored_entries` limit makes the
planner choose independent calls that stream one probe at a time instead. The solve
meets its tolerance; the log determinant reports the standard error across probes.

## Derivative plans and column loops

Pass `derivative="reverse"` or `derivative="forward"` to `stx.explain`, `stx.cost`,
`Plan.explain`, `Plan.cost` or `Plan.diagram` to compile and inspect derivative work
before running any arrays. Reports separate primal and derivative work and list the
factors reused from the primal plan. Reverse arithmetic uses a conservative
three-times estimate for the scalar regions differentiated by the backend.

`stx.Limits(max_column_loops=0)` excludes plans that traverse matrix columns in maps,
including derivative column maps. A selected column loop is reported by `explain` and
by `recording.warnings`, since column-by-column actions can require quadratic work.
Ordinary batch maps do not count.

## Ranking by estimated time

Among the plans within the limits, the planner chooses the cheapest. By default,
cheapest means the fewest coefficient-operator passes when shared and independent
iterations compete, then the fewest flops, then the fewest stored entries, then the
fewest instructions. Work shared between queries is counted once.

A `stx.api.HardwareProfile` passed as `Limits(cost_model=...)` replaces that order with
one objective: estimated seconds on a device. The estimate adds arithmetic time, the
time to read and write each operand, and an optional latency per instruction and
sequential step. `stx.api.calibrate_hardware()` measures GEMM, GEMV, FFT, triangular
solve, memory-copy and dispatch rates on the active device and returns a profile.
Calibration is explicit and does not change a global setting.

```python
import jax.numpy as jnp

import structax as stx

K = stx.diag(jnp.arange(1.0, 9.0, dtype=jnp.float32), stx.positive_definite)
query = stx.solve(K, jnp.ones(8, dtype=jnp.float32))
profile = stx.api.HardwareProfile("gpu", flops_per_second=1e13, bytes_per_second=1e12)
plan = stx.plan(query, limits=stx.Limits(cost_model=profile))
print([line for line in plan.explain().splitlines() if line.startswith("objective")])
```

```text
['objective  gpu: estimated 9.68e-11 s for numerical work before assembly']
```

The estimate counts logical reads and writes, so backend fusion and cache hits can make
the real time lower. To rank with a cost model of your own, see
[a custom cost model](extending.md#a-custom-cost-model).

`stx.plan(query, tune=stx.api.Tuning())` measures the top feasible candidate policies on the input
arrays' backend and device, then selects the smallest synchronized median.
`Tuning.candidates` bounds the number of policies tried (default 5), and `Tuning.repeats`
the repetitions after warmup (default 5). Every candidate must satisfy the limits
before it executes, and candidates returning a failure status are excluded. Tuning
reads values and clocks, so use it outside `jax.jit` and differentiation; the returned
plan can then be closed over by compiled functions. `plan.tuning` records the
candidate times, and `plan.telemetry` the work of each stage.

## Starting from an array

The planner does not read entries, so it cannot discover structure in an existing
matrix. [`stx.api.suggest_structure(array)`](../reference/planning.md) inspects a concrete
2D array once, reports the properties it observes and suggests builders and promises.
Its output is a suggestion for the user to check; the planner does not use it.

```python
import numpy as np

import structax as stx

n = 6
a = 4 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
print(stx.api.suggest_structure(a))
```

```text
StructureSuggestion(shape=(6, 6), dtype=float64, density=44.4%, bandwidth=(1, 1))
Observed: symmetric, hermitian, positive_definite
Suggestions (check before promising):
  stx.toeplitz(..., stx.positive_definite)
  stx.banded(..., ..., stx.positive_definite)
  stx.dense(..., stx.positive_definite)
```

Comparisons are relative to the largest entry (`rtol=1e-8` by default), and
`positive_definite` is tested only for nonempty Hermitian inputs of order at most 512.

Rule authors can declare their own shared computations and offer methods to
`stx.methods.Auto`; see [Extending Structax](extending.md).
