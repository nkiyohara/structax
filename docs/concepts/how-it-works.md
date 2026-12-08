# How it works

Structax turns an expression and a set of queries into one program, in five steps:

1. **An expression and queries.** You write the matrix and the quantities you want.
2. **Rules that could apply.** The planner collects every rule that could meet each goal.
3. **One rule per goal.** It chooses, for the plan as a whole, the cheapest set of rules
   that fits your limits, counting shared work once.
4. **One program.** The chosen rules are recorded as one program of numerical kernels.
5. **Run and check.** The program runs on your arrays, and each answer is checked.

The first four steps read only the structure of the expression: which operators it is
built from, their shapes, and the properties you promised. They never look at the
numbers in the arrays. That is why a plan can be shown, costed and refused before it
runs, and why the same plan is reused when the numbers change.

The page follows one example through the steps: a diagonal plus a low-rank term, with a
solve and a log determinant. This picture is the whole story.

![The planner's goals, the rules that could meet them, the ones chosen and the work they share](../figures/goal-graph-light.svg#only-light)
![The planner's goals, the rules that could meet them, the ones chosen and the work they share](../figures/goal-graph-dark.svg#only-dark)

## 1. An expression and queries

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
print(stx.solve(K, jnp.ones(200)))
```

```text
(Diagonal(200×200, float64, positive_definite) + (Dense(200×5, float64) @ Dense(5×200, float64, adjoint))) [200×200, float64]
Apply(inv((Diagonal(200×200, float64, positive_definite) + (Dense(200×5, float64) @ Dense(5×200, float64, adjoint)))) [200×200, float64], vector=(200,) float64)
```

`K` is a sum of a diagonal and a product of a 200 × 5 matrix with its adjoint.
[`solve(K, y)`][structax.solve] is the product of [`inv(K)`][structax.inv] with a vector. The diagonal carries the
promise [`positive_definite`][structax.positive_definite], which you made and Structax takes on trust.

Expressions use a common normal form for simplifications that always apply: nested
products are flattened, weights sit on sum terms, and adjoints move to leaves. Other
equal expressions remain choices for rewrite rules.

## 2. Rules that could apply

A rule is one fact of numerical linear algebra, written as a function. There are 797
of them. This is the rule for solving with a diagonal:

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
anything. The new expression contains [`inv(base)`][structax.inv] and the inverse of a small matrix,
and other rules answer those.

Rules come in six kinds.

| Kind | What it does | Example |
|---|---|---|
| [`rewrite`][structax.rules.rewrite] | Offers an equal expression | Woodbury, block elimination |
| [`factorization`][structax.rules.factorization] | Computes an equal operator of a named form | Cholesky, LU, eigendecomposition |
| [`reduction`][structax.rules.reduction] | Answers a query from smaller queries | `(A B) x = A (B x)`, `diag(d)⁻¹ x = x / d` |
| [`fact`][structax.rules.fact] | Infers a property | `X Xᴴ` is positive semidefinite |
| [`derivative`][structax.rules.derivative] | Gives the cotangent of a query | The adjoint solve for a solve |
| [`tangent`][structax.rules.tangent] | Gives the tangent of a query | `d log det K = tr(K⁻¹ dK)` |

The planner starts from two goals, one per query: answer [`solve`][structax.solve] on K, and answer
[`logdet`][structax.logdet] on K. For each goal it collects every rule whose conditions hold. A rule that
applies usually needs something else: Woodbury needs a solve with the diagonal and a
solve with the small matrix; a solve with the small matrix needs it factored. Each need
is a new goal of one of two kinds:

- answer this query on this operator, or
- give this operator in this form, such as a Cholesky factorization.

The search continues until every goal has been expanded, and records the result as a
graph of goals and the rules that could meet them. `Limits.budget` bounds its size; an
expression with too many alternatives is refused with [`SearchBudgetExceeded`][structax.SearchBudgetExceeded] and is
never silently given a worse plan.

## 3. One rule per goal

Most goals can be met in more than one way. K itself could be formed as a 200 × 200
matrix and factored, or solved through Woodbury. The work of a rule is the numerical
routines its body calls, and each routine declares its cost, so every way has a cost in
flops and memory that is known from the shapes alone.

The planner minimizes the declared candidate cost, counting explicit shared work once.
When shared and independent iterations compete, coefficient-action calls come first;
ties use FLOPs, stored entries and instruction count. A [`TargetProfile`][structax.TargetProfile] passed through
[`Limits(target=...)`][structax.Limits] instead ranks by estimated seconds. Because a factorization shared
by several goals is counted once, the solve and log determinant below share the same
5 × 5 Cholesky factorization, where planning each query alone could have chosen
differently. Choosing a program by searching over rewrites and kernels with a cost
follows [Barthels, Psarras and Bientinesi, *Linnea: Automatic Generation of Efficient
Linear Algebra Programs*, ACM TOMS 2021](https://doi.org/10.1145/3446632).

[`stx.explain`][structax.explain] prints the choice as a tree. Each line is a rule and, in parentheses, the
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
queries = (stx.solve(K, jnp.ones(200)), stx.logdet(K))
print(stx.explain(queries, names={K: "K", D: "D"}, brief=True))
```

```text
solve(K, y)
  woodbury  (K)  [update K.terms[1]]
    apply_sum  (K)
      solve_diagonal  (D)
      apply_product  (within K)
        apply_leaf  (K.terms[1].factors[1])
        through_a_form  (within K)
          cholesky  (within K)  [shared by solve(K, y), logdet(K)]
            form_matrix  (within K)  [shared by solve(K, y), logdet(K)]
              apply_sum  (within K)
                apply_leaf  (within K)
                apply_product  (within K)
                  apply_leaf  (K.terms[1].factors[0])
                  solve_diagonal  (D)
                  apply_leaf  (K.terms[1].factors[1])
          apply_product  (within K)
            solve_triangular  (within K)
            solve_triangular  (within K)
        apply_leaf  (K.terms[1].factors[0])
logdet(K)
  logdet_lowrank_update  (K)  [update K.terms[1]]
    logdet_congruent  (D)
      logabsdet_unitary  (the basis of D)
    through_a_form  (within K)
      cholesky  (within K)  [shared]
      logdet_congruent  (within K)
        logabsdet_leaf  (within K)
```

Read the first tree from the top: [`solve(K, y)`][structax.solve] is answered by `woodbury`, which turns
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

`form_matrix`
:   Form a small matrix from its action, within `Limits.form`.

`(within K)`, `(K.terms[1])`, `(the root of K)`
:   Where in the expression a rule applies: inside an intermediate expression, a term of
    a sum, or the square root a factorization produced.

`[shared by ...]`, `[shared]`
:   Work that several queries use and that runs once.

Every rule name is a row of the [rules and theorems](rules-and-theorems.md) table, with
its statement and its Lean theorem.

When no choice answers a query, planning fails with what is missing and what would
work. [Planning and limits](../guide/planning-and-limits.md) shows these messages.

## 4. One program

A rule body is ordinary Python written with the kernels in `structax.kernels`: `matmul`,
`cholesky`, `solve_triangular`, `fft` and about a hundred others. The planner runs each
chosen body once, on symbolic values that have a shape and a dtype and no numbers, and
records the kernel calls. The recorded calls of all the chosen rules, joined and with
duplicates merged, are the program.

Everything Structax reports is read from this program.

| Use | What it reads |
|---|---|
| Running | The program is executed with the kernels of the backend: JAX, NumPy or PyTorch |
| [`stx.cost`][structax.cost] | The sum of the costs the kernels declare, as a formula in the input sizes |
| [`stx.explain`][structax.explain] | The rules whose calls are in the program |
| Limits | A program that forms a matrix over `Limits.form`, or costs more than `Limits.flops`, is refused |
| Lean export | The identities of the rewrites in the program, stated for its shapes |

A plan depends only on the structure of the queries, so it is cached. Calling
[`stx.compute`][structax.compute] again with new numbers, or inside `jax.jit` and `jax.grad`, reuses it.

## 5. Run and check

By default, a direct solve applies the original K to the answer and compares the
product with the right-hand side. The solve is `OK` only when this backward error
is at the level of rounding. With `check=False`, the independent residual check
is skipped. A Cholesky factorization that breaks down still returns `VIOLATED`.
Failed floating-point and complex values are NaN. Failed integers are zero and
failed booleans are false. [Results and failures](../guide/results-and-failures.md)
shows how to read and handle each status.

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
x = stx.compute(stx.solve(K, y))
print(x.status_name, bool(x.diagnostics.backward_error < 1e-15))

broken = stx.diag(-d, stx.positive_definite) + stx.low_rank(U)  # the promise is false
x = stx.compute(stx.solve(broken, y))
print(x.status_name, bool(jnp.all(jnp.isnan(x.value))))
```

```text
OK True
VIOLATED True
```

## Derivatives

Derivatives are rules too. The derivative of a query is written as further queries on
the same operator: the cotangent of [`solve(K, b)`][structax.solve] is a solve with the adjoint of K, and
the tangent of [`logdet(K)`][structax.logdet] is [`trace(inv(K) @ dK)`][structax.trace]. These queries are planned like any
others and reuse the factorizations the plan already holds, so `jax.grad` never
differentiates through a Cholesky factorization or the iterations of CG. The one
exception is [`sample`][structax.sample], whose derivative differentiates the root the plan chose.
[Derivatives](../guide/derivatives.md) has examples.

## Your own rules

A rule you write joins the search like the built-in ones.
[Extending Structax](../guide/extending.md) shows how.
