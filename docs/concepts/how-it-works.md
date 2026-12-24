# How it works

Structax turns an expression and a set of queries into one program in five stages.

| Stage | Input | Output |
|---|---|---|
| 1. Expression and queries | Operators and the quantities requested of them | Goals, one per query |
| 2. Candidate rules | Goals | A graph of goals and the rules that could meet them |
| 3. Rule selection | The goal graph and the limits | The cheapest feasible set of rules, with shared work counted once |
| 4. Program assembly | The selected rules | One program of numerical kernels |
| 5. Execution and checks | The program and the arrays | Values with a status for each answer |

The first four stages read only the structure of the expression: the operators it is
built from, their shapes and the promised properties. They do not read array values.
A plan can therefore be shown, costed and refused before it runs, and the same plan is
reused when the values change.

The page follows one example through the stages: a diagonal plus a low-rank term, with
a solve and a log determinant. The figure shows the goals, the candidate rules, the
selected rules and the work they share.

![The planner's goals, the rules that could meet them, the ones chosen and the work they share](../figures/goal-graph-light.svg#only-light)
![The planner's goals, the rules that could meet them, the ones chosen and the work they share](../figures/goal-graph-dark.svg#only-dark)

## 1. Expression and queries

An operator is an expression for a matrix, and a query names a quantity of an operator.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
print(K)
print(stx.inv(K) @ jnp.ones(200))
```

```text
(Diagonal(200×200, float64, positive_definite) + (Dense(200×5, float64) @ Dense(5×200, float64, adjoint))) [200×200, float64]
Apply(inv((Diagonal(200×200, float64, positive_definite) + (Dense(200×5, float64) @ Dense(5×200, float64, adjoint)))) [200×200, float64], vector=(200,) float64)
```

`K` is a sum of a diagonal and a product of a 200 × 5 matrix with its adjoint.
`stx.inv(K) @ y` is a query: the product of `inv(K)` with a vector, which Structax
answers by a solve without forming the inverse. The diagonal carries the
promise `positive_definite`, which Structax accepts without checking the values.

Expressions use a common normal form for simplifications that always apply: nested
products are flattened, weights sit on sum terms, and adjoints move to leaves. Other
equal expressions remain choices for rewrite rules.

## 2. Candidate rules

A rule is one fact of numerical linear algebra, written as a function. The default
rule set has more than 900; [rules and theorems](rules-and-theorems.md) lists them.
This is the rule for solving with a diagonal:

```py
@reduction(
    Apply, batchable=True, where=_inverse_of(Diagonal), proof="Structax.Closure.inv_diagonal"
)
def solve_diagonal(a: Inverse, vector: Array) -> Array:
    """diag(d)⁻¹ x = x / d. A zero entry is reported as `UNRESOLVED`."""
    ...
```

The decorator and the signature say when it applies: to the product of an inverse with
a vector, when what is inverted is a diagonal. The docstring states the mathematics,
and `proof` names the Lean theorem for it.

This is the Woodbury identity
([Hager, *Updating the Inverse of a Matrix*, SIAM Review 1989](https://doi.org/10.1137/1031049)
surveys its history, from Woodbury's 1950 report onwards):

```py
@rewrite(
    where=lambda a: isinstance(a.operand, Sum),
    choices=lambda a: lowrank_choices(a.operand),
    proof="Structax.Updates.woodbury",
    reference="M. A. Woodbury, Inverting modified matrices, 1950",
)
def woodbury(a: Inverse, *, choice: LowRankChoice) -> Iterator[Operator]:
    """For A + w X Y, the inverse is A⁻¹ − w A⁻¹ X (I + w Y A⁻¹ X)⁻¹ Y A⁻¹."""
    base, left, middle, right, weight = weighted_lowrank_parts(a.operand, choice)
    ...
    yield solve - correction
```

It applies to the inverse of a sum, once for each term that could be the low-rank
update, and returns another expression for the same matrix. It does not compute
anything. The new expression contains `inv(base)` and the inverse of a small matrix,
and other rules answer those.

The default rules are of eight kinds.

| Kind | What it does | Example |
|---|---|---|
| `rewrite` | Offers an equal expression | Woodbury, block elimination |
| `preconditioner` | Proposes an approximation whose inverse must have an exact plan | Jacobi, Chan's circulant approximation |
| `factorization` | Computes an equal operator of a named form | Cholesky, LU, eigendecomposition |
| `reduction` | Answers a query from smaller queries | `(A B) x = A (B x)`, `diag(d)⁻¹ x = x / d` |
| `fact` | Infers a property | `X Xᴴ` is positive semidefinite |
| `equivalence` | States an equality between tensor-network representations | `(A ⊗ B)⁻¹ = A⁻¹ ⊗ B⁻¹` |
| `derivative` | Gives the cotangent of a query | The adjoint solve for a solve |
| `tangent` | Gives the tangent of a query | `d log det K = tr(K⁻¹ dK)` |

The planner starts from two goals, one per query: answer `solve` on K, and answer
`logdet` on K. For each goal it collects every rule whose conditions hold. A rule that
applies usually needs something else: Woodbury needs a solve with the diagonal and a
solve with the small matrix; a solve with the small matrix needs it factored. Each need
is a new goal of one of two kinds:

- answer this query on this operator, or
- give this operator in this form, such as a Cholesky factorization.

The search continues until every goal has been expanded, and records the result as a
graph of goals and the rules that could meet them. Equal expressions share one goal:
the planner keeps them in an e-graph, where each class holds every form of one operator
that a rewrite or an equivalence has produced, so a query asked of one form can be
answered through any other. A Kronecker product, the same product written with
`stx.einsum`, and a tensor network with the same cut are one class; see
[Tensors and networks](../guide/tensors-and-networks.md). `Limits.search_budget` bounds
the search; an expression with too many alternatives is refused with
`SearchBudgetExceeded` instead of receiving an arbitrary plan.

## 3. Rule selection

Most goals can be met in more than one way. K itself could be formed as a 200 × 200
matrix and factored, or solved through Woodbury. The work of a rule is the numerical
routines its body calls, and each routine declares its cost, so every way has a cost in
flops and memory that is known from the shapes alone.

The planner minimizes the declared candidate cost, counting explicit shared work once.
When shared and independent iterations compete, coefficient-action calls come first;
ties use FLOPs, stored entries and instruction count. A `stx.api.HardwareProfile` passed
through `Limits(cost_model=...)` instead ranks by estimated seconds. Because a factorization shared
by several goals is counted once, the solve and log determinant below share the same
5 × 5 Cholesky factorization, where planning each query alone could have chosen
differently. Choosing a program by searching over rewrites and kernels with a cost
follows [Barthels, Psarras and Bientinesi, *Linnea: Automatic Generation of Efficient
Linear Algebra Programs*, ACM TOMS 2021](https://doi.org/10.1145/3446632).

Two rules can also compute the same intermediate without requesting an explicit
factorization. For example, a trace and a diagonal can both use the entrywise
product of a matrix and a transposed factor. The planner follows the original
array identities through the instructions of each root and proposes a common
implementation for the users of each repeated expression. It compares the
assembled programs, including checks, and keeps the original choice on a tie.
This local search can miss savings that require several simultaneous changes.
The internal `select_dag` search can certify the optimum over all generated
policies when it finishes within its budget.

`stx.explain` prints the choice as a tree. Each line is a rule and, in parentheses, the
part of the expression it applies to.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
D = stx.diag(d, stx.positive_definite)
K = D + stx.low_rank(U)
queries = (stx.inv(K) @ jnp.ones(200), stx.logdet(K))
print(stx.explain(queries, names={K: "K", D: "D"}, brief=True))
```

```text
solve(K, y)
  woodbury  (K)  [update: K.terms[1]]
    apply_sum  (K)
      solve_diagonal  (D)
      apply_product  (intermediate of K)
        apply_leaf  (K.terms[1].factors[1])
        through_a_form  (intermediate of K)
          cholesky  (intermediate of K)  [shared by solve(K, y), logdet(K)]
            materialize_dense  (intermediate of K)  [shared by solve(K, y), logdet(K)]
              apply_product  (intermediate of K)
                solve_diagonal  (D)
                apply_leaf  (K.terms[1].factors[1])
          apply_product  (intermediate of K)
            solve_triangular  (intermediate of K)
            solve_triangular  (intermediate of K)
        apply_leaf  (K.terms[1].factors[0])
logdet(K)
  logdet_lowrank_update  (K)  [update: K.terms[1]]
    logdet_congruent  (D)
      logabsdet_unitary  (the basis of D)
    through_a_form  (intermediate of K)
      cholesky  (intermediate of K)  [shared]
      logdet_congruent  (intermediate of K)
        logabsdet_leaf  (intermediate of K)
```

Read the first tree from the top: `solve(K, y)` is answered by `woodbury`, which turns
the inverse into a sum (`apply_sum`) of a diagonal solve and a correction. The
correction is a product (`apply_product`) that contains the inverse of the small
matrix, and that inverse is answered through a Cholesky factorization. The line marked
`[shared]` in the second tree is the same factorization.

These names recur in every plan:

`through_a_form`
:   Answer a query on an operator by first putting it in a form that can be solved with
    or that shows its spectrum, such as a Cholesky factor or an eigendecomposition.

`apply_sum`, `apply_product`, `apply_leaf`
:   $(A + B)x = Ax + Bx$, $(AB)x = A(Bx)$, and a product with a stored matrix.

`materialize_dense`
:   Form a small matrix from its action, within `Limits.max_dense_entries`.

`(intermediate of K)`, `(K.terms[1])`, `(the square-root factor of K)`
:   Where in the expression a rule applies: inside an intermediate expression, a term of
    a sum, or the square-root factor a factorization produced.

`[shared by ...]`, `[shared]`
:   Work that several queries use and that runs once.

The [rules and theorems](rules-and-theorems.md) table lists each default rule,
its statement and any supporting Lean reference.

When no choice answers a query, planning fails with what is missing and what would
work. [Planning and limits](../guide/planning-and-limits.md) shows these messages.

## 4. Program assembly

A rule body is ordinary Python written with the kernels in `structax.kernels`: `matmul`,
`cholesky`, `solve_triangular`, `fft` and about a hundred others. The planner runs each
chosen body once, on symbolic values that have a shape and a dtype and no numbers, and
records the kernel calls. The recorded calls of all the chosen rules, joined and with
duplicates merged, are the program.

The reports and checks of a plan are derived from this program.

| Use | What it reads |
|---|---|
| Running | The program is executed with the kernels of the backend: JAX, NumPy or PyTorch |
| `stx.cost` | The sum of the costs the kernels declare, as a formula in the input sizes |
| `stx.explain` | The rules whose calls are in the program |
| `Plan.diagram()` | The instructions of the program, their costs and their checks |
| `Plan.program()` | The same instructions as SSA text, for display |
| Limits | A program that forms a matrix over `Limits.max_dense_entries`, or costs more than `Limits.max_flops`, is refused |
| `interop.lean.prove` | Lean source for supported steps and the remaining proof obligations |
| `interop.lean.plan` | Opt-in [verified selection](lean-proofs.md#verification-paths) for supported diagonal and Woodbury outputs (experimental) |

A plan depends only on the structure of the queries, so it is cached. Calling
`stx.compute` again with new numbers, or inside `jax.jit` and `jax.grad`, reuses it.

`plan.diagram()` draws the program. Here it is for the running example, with the inputs
and outputs named:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
plan = stx.plan((stx.inv(K) @ jnp.ones(200), stx.logdet(K)))
diagram = plan.diagram(input_names=("d", "U", "y"), output_names=("solve", "logdet"))
print(diagram.to_mermaid())
```

```text
flowchart LR
  v0["d: f64[n]"]
  v1["U: f64[n, m]"]
  v2["y: f64[n]"]
  v3["isfinite<br/>n FLOPs"]
  v4["constant<br/>0"]
  v5["ne<br/>n FLOPs"]
  v6["logical_and<br/>n FLOPs"]
  v7["constant<br/>1"]
  v8["where<br/>n FLOPs"]
  v9["div<br/>n FLOPs<br/>! unresolved<br/>! positive_definite"]
  v10["gt<br/>n FLOPs"]
  v11["constant<br/>-1"]
  v12["transpose"]
  v13["matmul<br/>m·n FLOPs"]
  v14["eye"]
  v15["getitem"]
  v16["div<br/>m·n FLOPs<br/>! unresolved<br/>! positive_definite"]
  v17["matmul<br/>m²·n FLOPs"]:::hot
  v18["add<br/>m² FLOPs"]
  v19["cholesky<br/>1/3·m³ FLOPs<br/>! positive_definite<br/>! finite"]
  v20["solve_triangular<br/>m² FLOPs<br/>! unresolved"]
  v21["diagonal<br/>! finite"]
  v22["solve_triangular<br/>m² FLOPs<br/>! unresolved"]
  v23["matmul<br/>m·n FLOPs"]
  v24["div<br/>n FLOPs"]
  v25["mul<br/>n FLOPs"]
  v26["add<br/>n FLOPs<br/>! unresolved<br/>! positive_definite<br/>! finite<br/>! residual"]
  v27["constant<br/>2"]
  v28["constant<br/>0"]
  v29["where<br/>n FLOPs"]
  v30["log<br/>n FLOPs"]
  v31["sum<br/>n FLOPs"]
  v32["add<br/>1 FLOP<br/>! positive_definite<br/>! unresolved"]
  v33["abs<br/>m FLOPs"]
  v34["log<br/>m FLOPs"]
  v35["sum<br/>m FLOPs"]
  v36["mul<br/>1 FLOP<br/>! positive_definite<br/>! unresolved"]
  v37["add<br/>1 FLOP<br/>! positive_definite<br/>! unresolved<br/>! finite"]
  v38["solve"]
  v39["logdet"]
  v0 --> v3
  v0 --> v5
  v4 --> v5
  v3 --> v6
  v5 --> v6
  v6 --> v8
  v0 --> v8
  v7 --> v8
  v2 --> v9
  v8 --> v9
  v0 --> v10
  v4 --> v10
  v1 --> v12
  v12 --> v13
  v9 --> v13
  v8 --> v15
  v1 --> v16
  v15 --> v16
  v12 --> v17
  v16 --> v17
  v14 --> v18
  v17 --> v18
  v18 --> v19
  v19 --> v20
  v13 --> v20
  v19 --> v21
  v19 --> v22
  v20 --> v22
  v1 --> v23
  v22 --> v23
  v23 --> v24
  v8 --> v24
  v11 --> v25
  v24 --> v25
  v9 --> v26
  v25 --> v26
  v10 --> v29
  v0 --> v29
  v7 --> v29
  v29 --> v30
  v30 --> v31
  v28 --> v32
  v31 --> v32
  v21 --> v33
  v33 --> v34
  v34 --> v35
  v27 --> v36
  v35 --> v36
  v32 --> v37
  v36 --> v37
  v26 --> v38
  v37 --> v39
  classDef hot fill:#ffdfac,stroke:#a45a00,stroke-width:2px
```

Rendered:

```mermaid
flowchart LR
  v0["d: f64[n]"]
  v1["U: f64[n, m]"]
  v2["y: f64[n]"]
  v3["isfinite<br/>n FLOPs"]
  v4["constant<br/>0"]
  v5["ne<br/>n FLOPs"]
  v6["logical_and<br/>n FLOPs"]
  v7["constant<br/>1"]
  v8["where<br/>n FLOPs"]
  v9["div<br/>n FLOPs<br/>! unresolved<br/>! positive_definite"]
  v10["gt<br/>n FLOPs"]
  v11["constant<br/>-1"]
  v12["transpose"]
  v13["matmul<br/>m·n FLOPs"]
  v14["eye"]
  v15["getitem"]
  v16["div<br/>m·n FLOPs<br/>! unresolved<br/>! positive_definite"]
  v17["matmul<br/>m²·n FLOPs"]:::hot
  v18["add<br/>m² FLOPs"]
  v19["cholesky<br/>1/3·m³ FLOPs<br/>! positive_definite<br/>! finite"]
  v20["solve_triangular<br/>m² FLOPs<br/>! unresolved"]
  v21["diagonal<br/>! finite"]
  v22["solve_triangular<br/>m² FLOPs<br/>! unresolved"]
  v23["matmul<br/>m·n FLOPs"]
  v24["div<br/>n FLOPs"]
  v25["mul<br/>n FLOPs"]
  v26["add<br/>n FLOPs<br/>! unresolved<br/>! positive_definite<br/>! finite<br/>! residual"]
  v27["constant<br/>2"]
  v28["constant<br/>0"]
  v29["where<br/>n FLOPs"]
  v30["log<br/>n FLOPs"]
  v31["sum<br/>n FLOPs"]
  v32["add<br/>1 FLOP<br/>! positive_definite<br/>! unresolved"]
  v33["abs<br/>m FLOPs"]
  v34["log<br/>m FLOPs"]
  v35["sum<br/>m FLOPs"]
  v36["mul<br/>1 FLOP<br/>! positive_definite<br/>! unresolved"]
  v37["add<br/>1 FLOP<br/>! positive_definite<br/>! unresolved<br/>! finite"]
  v38["solve"]
  v39["logdet"]
  v0 --> v3
  v0 --> v5
  v4 --> v5
  v3 --> v6
  v5 --> v6
  v6 --> v8
  v0 --> v8
  v7 --> v8
  v2 --> v9
  v8 --> v9
  v0 --> v10
  v4 --> v10
  v1 --> v12
  v12 --> v13
  v9 --> v13
  v8 --> v15
  v1 --> v16
  v15 --> v16
  v12 --> v17
  v16 --> v17
  v14 --> v18
  v17 --> v18
  v18 --> v19
  v19 --> v20
  v13 --> v20
  v19 --> v21
  v19 --> v22
  v20 --> v22
  v1 --> v23
  v22 --> v23
  v23 --> v24
  v8 --> v24
  v11 --> v25
  v24 --> v25
  v9 --> v26
  v25 --> v26
  v10 --> v29
  v0 --> v29
  v7 --> v29
  v29 --> v30
  v30 --> v31
  v28 --> v32
  v31 --> v32
  v21 --> v33
  v33 --> v34
  v34 --> v35
  v27 --> v36
  v35 --> v36
  v32 --> v37
  v36 --> v37
  v26 --> v38
  v37 --> v39
  classDef hot fill:#ffdfac,stroke:#a45a00,stroke-width:2px
```

No instruction in the program forms a 200 × 200 matrix. The most expensive
instruction, highlighted, is the $m^2 n$ product that forms the 5 × 5 core
$I + U^{\mathsf T} D^{-1} U$; one Cholesky factorization of the core feeds both
outputs. Each `!` badge is a check that instruction carries: `positive_definite` from
the factorization that verifies the promise, `unresolved` for a zero pivot, and
`residual` for the backward error of the solve against K as written. The two `where`
nodes protect division and the logarithm. Their costs count toward the plan's limits,
and the checks still reject invalid inputs.

`plan.program()` prints the same program as SSA text, one instruction per line, with
its cost as a comment and its checks after `!`:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
plan = stx.plan((stx.inv(K) @ jnp.ones(200), stx.logdet(K)))
print(plan.program(input_names=("d", "U", "y"), output_names=("solve", "logdet")))
```

```text
// checks omitted: use show_checks=True
program(d: f64[n], U: f64[n, m], y: f64[n]) {  # n=200, m=5
  %0 = isfinite(d)  # n
  %1 = constant(dtype=f64, value=0)
  %2 = ne(d, %1)  # n
  %3 = logical_and(%0, %2)  # n
  %4 = constant(dtype=f64, value=1)
  %5 = where(%3, d, %4)  # n
  %6 = div(y, %5)  ! unresolved, positive_definite  # n
  %7 = gt(d, %1)  # n
  %8 = constant(dtype=f64, value=-1)
  %9 = transpose(U)
  %10 = matmul(%9, %6)  # m·n
  %11 = eye(dtype=f64, n=m)
  %12 = %5[:, None]
  %13 = div(U, %12)  ! unresolved, positive_definite  # m·n
  %14 = matmul(%9, %13)  # m²·n
  %15 = add(%11, %14)  # m²
  %16 = cholesky(%15)  ! positive_definite, finite  # 1/3·m³
  %17 = solve_triangular(%16, %10, lower=True, orientation='plain', unit=False)  ! unresolved  # m²
  %18 = diagonal(%16)  ! finite
  %19 = solve_triangular(%16, %17, lower=True, orientation='adjoint', unit=False)  ! unresolved  # m²
  %20 = matmul(U, %19)  # m·n
  %21 = div(%20, %5)  # n
  %22 = mul(%8, %21)  # n
  %23 = add(%6, %22)  ! unresolved, positive_definite, finite, residual  # n
  %24 = constant(dtype=f64, value=2)
  %25 = constant(dtype=f64, value=0)
  %26 = where(%7, d, %4)  # n
  %27 = log(%26)  # n
  %28 = sum(%27)  # n
  %29 = add(%25, %28)  ! positive_definite, unresolved  # 1
  %30 = abs(%18)  # m
  %31 = log(%30)  # m
  %32 = sum(%31)  # m
  %33 = mul(%24, %32)  ! positive_definite, unresolved  # 1
  %34 = add(%29, %33)  ! positive_definite, unresolved, finite  # 1
  return (solve=%23, logdet=%34)
}
```

Register `%14` is the product that forms the core, `%16` its Cholesky factorization,
and `%23` and `%34` the two outputs. The first line records that the check
instructions are omitted, as they are by default; `plan.program(show_checks=True)`
includes them. [Planning and limits](../guide/planning-and-limits.md#the-program-as-text)
describes the options and the scope of this experimental display.

## 5. Execution and checks

By default, a direct solve applies the original K to the answer and compares the
product with the right-hand side. The solve is `OK` only when the resulting
backward-error estimate is at most the tolerance $\tau(n, \mathrm{dtype})$ described in
[contracts](contracts.md#3-status-of-each-answer). With `verify_residuals=False`, the
independent residual check is skipped. A Cholesky factorization that breaks down
still returns `VIOLATED`. `stx.compute` returns NaN for failed floating-point and
complex values and raises `NumericalError` for failed integer and boolean values.
[Results and failures](../guide/results-and-failures.md) shows how to read and handle
each status.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
y = jnp.ones(200)

K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
x = stx.results(stx.inv(K) @ y)
print(x.status_name, bool(x.diagnostics.backward_error < 1e-13))

broken = stx.diag(-d, stx.positive_definite) + stx.low_rank(U)  # the promise is false
x = stx.results(stx.inv(broken) @ y)
print(x.status_name, bool(jnp.all(jnp.isnan(x.value))))
```

```text
OK True
VIOLATED True
```

## Derivatives

Derivatives are rules too. The derivative of a query is written as further queries on
the same operator: the cotangent of `solve(K, b)` is a solve with the adjoint of K, and
the tangent of `logdet(K)` is `trace(inv(K) @ dK)`. These queries are planned like any
others and reuse the factorizations the plan already holds, so `jax.grad` does not
differentiate through a Cholesky factorization or the iterations of CG. The exception
is `sample`, whose derivative differentiates the square-root factor the plan chose.
[Derivatives](../guide/derivatives.md) has examples.

## User-defined rules

A user-defined rule enters the search in the same way as the built-in rules.
[Extending Structax](../guide/extending.md) shows how.
