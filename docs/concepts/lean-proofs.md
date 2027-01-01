# Lean proofs

Structax can check a NumPy plan with [Lean 4](https://lean-lang.org) before it runs. Lean
proves that the program computes your query in exact arithmetic, that the returned
numbers are within a bound that each call evaluates, or both. Ordinary planning and
execution do not require Lean, and most users need none of this page: to bound the error
of a computed answer, call [`stx.certify`](../reference/certification.md).

!!! warning "Experimental interfaces"

    `lean.check`, `lean.plan`, `Checked`, `VerifiedPlan`, `Enclosure`, `Budget`, `Dyadic`,
    `DyadicCertificate` and `KernelReplay` are experimental. Their interfaces,
    the typed SSA representation and the `structax.lean.evidence` record format
    may change in later releases.

## Choosing a check

| | `stx.certify` | `lean.check` | `lean.plan` |
|---|---|---|---|
| Question | How far is this answer from the exact one? | Does this plan compute the query, and how far can its answers be off? | Which plan for the query passes the check? |
| You pass | A query and its `Result` | A plan | A query |
| Arrays | JAX, PyTorch or NumPy | NumPy | NumPy |
| Needs a Lean installation | No | A built project | A built project |
| Work | After each call | Lean once for the plan, then exact tests on each call | A search that runs Lean on candidates, then the same tests |
| Covers | One solve or action, as returned | The supported [queries](#verification-paths) below | The same, except dense actions and block solves |
| Says nothing about | The program that produced the answer | Rounding inside the program, and derivatives | The same |

All three leave an ordinary plan unchanged. Use `stx.certify` unless you need a statement
about the program itself. The
[verification internals](lean-verification.md) state each contract in full.

To use `lean.check` or `lean.plan`, build the Lean project in `lean/` once and pass its
path as `lean_root`. The project and its build artifacts must be trusted.

```sh
cd lean
lake exe cache get
lake --wfail build
```

## Verification paths

A check can answer two separate questions about an output.

- (P) Algorithmic and structural correctness. Does the frozen program implement
  the query in exact arithmetic under the stated premises, including its guards,
  status and failure mask? This is exact agreement, requested with `require="exact"`.
- (N) Numerical error bounds. How far can the returned floating-point value be
  from the exact answer on this call? This is a bound, the default request
  `require="bound"`. It applies only to columns or products whose numerical checks pass.

| NumPy query | Entry points | Request |
|---|---|---|
| Real diagonal solves with matrix right-hand sides and diagonals of products of diagonals | `lean.check` and `lean.plan` | Default for agreement and a conditional bound |
| [Positive diagonal plus a Gram](#bounding-the-errors-of-a-woodbury-solve) | `lean.check` and `lean.plan` | Default for both sides of the errors, or `require="exact"` for agreement alone |
| [Tensor contraction and a structured solve of it](#checking-a-tensor-contraction-and-a-solve-of-it) | `lean.check` and `lean.plan` | Default for bounds on both outputs |
| Dense or banded [positive definite solves](#bounding-the-errors-of-a-definite-solve) within the size limits | `lean.check` and `lean.plan` | Default for a bound without exact agreement |
| General [Woodbury solves](#checking-a-woodbury-solve) and [solve/logdet pairs](#checking-a-woodbury-solve-and-logdet-together) | `lean.check` and `lean.plan` | `require="exact"` |
| Products and solves with [Kronecker pencils](#checking-a-kronecker-pencil) | `lean.check` and `lean.plan` | `require="exact"` |
| [Dense actions](#checking-dense-actions-before-execution) and [2 × 2 block solves](#checking-a-block-solve) | `lean.check` | `require="exact"` |

For diagonal solves and dense or banded positive definite solves, both `lean.check`
and `lean.plan` require a two-dimensional right-hand side of shape `(n, m)`.
For a single vector `b` of shape `(n,)`, build the query with
`stx.solve(a, b[:, None])` so the one column has shape `(n, 1)`.

An explicit verification request succeeds only if every requested output meets every
requested condition. Otherwise it raises, and never falls back to an ordinary plan. The
result of a check is tied to its program: save the ordinary plan, and
[check it again](#rechecking-a-saved-plan) after loading.

### Trust assumptions

Every path relies on components outside the Lean proof.

| Component | Role |
|---|---|
| Lean toolchain, Mathlib revision and the permitted axioms `propext`, `Classical.choice` and `Quot.sound` | Check the proofs |
| The built Lean project and its build artifacts | Supply the compiled library; they must be trusted |
| Python translation from operators and the final program to Lean, and the SSA interpreter | Connect the proved statement to the executed program |
| NumPy kernels and their binding to SSA instructions | Produce the observed values |
| Python rational arithmetic | Evaluates runtime premises and bounds exactly |
| `checks.backward_error_metrics` and `checks.solve_tolerance` | Define the residual tests shared by execution and the Woodbury, block, Kronecker pencil and mixed checkers |
| Caller promises, such as positive definiteness of the full matrix on the LU route | Remain premises of the theorem |

[Statement comparison](lean-verification.md#statement-comparison-with-comparator) guards the generated
statements against weakening, but not the correspondence between the Python execution and
its Lean encoding.

## Checking an existing plan

`lean.check(plan, lean_root="lean")` reads the query, chooses the checker that covers
it and returns a [`Checked`](../reference/interop.md#structax.interop.lean.Checked)
program. Lean runs once, when the program is constructed.

```py
import numpy as np
import structax as stx
from structax.errors import Unsupported
from structax.interop import lean

with stx.use_backend("numpy"):
    b = np.array([[6.0, 2.0], [4.0, 8.0]])
    solve = stx.solve(stx.diag(np.array([2.0, -4.0])), b)
    checked = lean.check(stx.plan(solve), lean_root="lean")
    assert checked.guarantees == (lean.Guarantee.BOUND,)

    b[0, 1] = np.nan
    run = checked.run(solve)
    np.testing.assert_array_equal(run.results[0].status, [0, 2])
    assert run.bound_established == ((True, False),)
    assert run.bounds[0][1] is None

    action = stx.apply(stx.dense(np.eye(2)), np.ones(2))
    try:
        lean.check(stx.plan(action), lean_root="lean")
    except Unsupported:
        pass
    agreed = lean.check(stx.plan(action), lean_root="lean", require="exact")
    assert agreed.guarantees == (lean.Guarantee.EXACT,)
```

By default every requested output needs a conditional error bound, and the request raises
`Unsupported` before Lean runs if any output has none. Only an explicit `require="exact"`
accepts exact agreement alone.

| Read | To learn |
|---|---|
| `checked.guarantees`, `checked.bound_available` | What the program can establish on any call, per output |
| `checked.explain()` | The assumptions, the trust, and the premises that neither Lean nor a runtime test discharges |
| `checked.results(query)` | The results of a call: one `Result`, or a tuple in query order |
| `checked.run(query)` | The results with the bounds of the same call |
| `run.bounds`, `run.bound_established` | What this call established for each output and column. A failed column has no bound. |
| `checked.source` | The generated Lean source |

Each piece of evidence has a trust tier.

| Tier | Evidence | Satisfies a request |
|---|---|---|
| `Diagnostic` | Unverified, such as a residual compared to a tolerance | Never |
| `IndependentlyChecked` | Obligations checked apart from the computation. The runtime checker is trusted. Every checker behind `lean.check` has this tier. | Yes |
| `KernelReplayed` | An individual instance evaluated by the Lean kernel. Only [`DyadicCertificate.replay`](lean-verification.md#checks-on-the-stored-bits) issues it. Compiled code, including `native_decide`, never does. | Yes |

Each bound also lists its content as [`Enclosure`](../reference/interop.md#structax.interop.lean.Enclosure)
records, one per quantity. An enclosure keeps an exact value, a lower bound and an upper
bound apart from the threshold of the test that was passed. A threshold alone is not an
enclosure.

## Conditional runtime error bounds

For these queries Lean proves, before execution, that certain numerical tests imply an
error bound. Each call evaluates the tests in exact arithmetic on the actual inputs and
outputs. A column that fails a test gets the status `UNRESOLVED`, NaN values and no bound.
The other columns are unaffected.

### Checking a solve before execution

A diagonal solve has both exact agreement and a bound. The coefficient is a diagonal or a
product of plain diagonals of shape `(n,)`, and the right-hand side has shape `(n, m)`.
All arrays have the same real float32 or float64 dtype and nonempty dimensions, and
residual checking is enabled.

```py
import numpy as np
import structax as stx
from structax.interop import lean

with stx.use_backend("numpy"):
    d = np.array([2.0, -4.0])
    b = np.array([[6.0, 2.0], [4.0, 8.0]])
    query = stx.solve(stx.diag(d), b)
    checked = lean.check(stx.plan(query), lean_root="lean")
    run = checked.run(query)
    (result,) = run.results
    (columns,) = run.bounds
    assert all(column.forward_squared == 0 for column in columns)
    np.testing.assert_array_equal(result.status, [0, 0])
    np.testing.assert_array_equal(result.value, [[3.0, 1.0], [-1.0, -2.0]])

    # Reuse the plan with a new diagonal. The first column contains -4/3.
    from fractions import Fraction

    updated = checked.run(stx.solve(stx.diag(np.array([3.0, -3.0])), b))
    y = Fraction(float(updated.results[0].value[1, 0]))
    bound = updated.bounds[0][0]
    assert 0 < (y - Fraction(-4, 3)) ** 2 == bound.forward_squared
```

Each successful column satisfies $d_i x_{ij} = b_{ij}$ in exact arithmetic, and its
returned values pass a residual test that Lean proves sufficient for the bounds below.
The [contract](lean-verification.md#diagonal-solves) covers repeated factors, the status
and the mask.

### Reading the bounds

`run.results` and `run.bounds` are tuples in output order, even for a single
query. An unselected output has `None` in `run.bounds`. Each selected solve
has one entry per RHS column. A failed column has `None`. A successful column
records the original input slots, the column number and exact fractions.
The array values at the time of the call determine these numbers.

For a returned column $y$, let $r=b-Dy$, and let $x$ denote the exact solution.

| Field | Value |
|---|---|
| `joint_backward` | The accepted tolerance $\tau$: $y$ solves a system perturbed by at most $\tau$ relative to $\|D\|_2$ and $\|b\|_2$ |
| `residual_squared` | $\|r\|_2^2$ |
| `inverse_norm` | $\max_i \lvert 1/d_i\rvert$ |
| `forward_squared` | The bound $\|D^{-1}\|_2^2\|r\|_2^2$ on $\|y-x\|_2^2$ |
| `forward_squared_exact` | $\|y-x\|_2^2$ itself, formed on access |
| `row_errors` | The exact signed error $y_i-x_i$ of each row |
| `componentwise_backward` | $\max_i \lvert r_i\rvert/(\lvert d_i\rvert\lvert y_i\rvert+\lvert b_i\rvert)$, where $0/0$ counts as $0$ |

Squared values avoid rounding a square root. Converting these fractions to floats can lose
that property. `forward_squared` can exceed the exact value by up to the squared condition
number of $D$:

```py
import numpy as np
import structax as stx
from fractions import Fraction
from structax.interop import lean

with stx.use_backend("numpy"):
    d = np.array([3.0, 2.0**-20])
    query = stx.solve(stx.diag(d), np.array([[1.0], [1.0]]))
    run = lean.check(stx.plan(query), lean_root="lean").run(query)
    (bound,) = run.bounds[0]
    assert bound.row_errors[0] == Fraction(float(1 / 3.0)) - Fraction(1, 3)
    assert bound.row_errors[1] == 0
    assert bound.forward_squared == (3 * 2**20) ** 2 * bound.forward_squared_exact
    assert 0 < bound.componentwise_backward < Fraction(1, 2**53)
```

### Products of rounded factors

The main diagonal of a product of two or more plain real NumPy diagonals or their inverses
has a bound as well. The vectors must have the same nonempty shape and float32 or float64
dtype. `lean.check` accepts such a product alone or in a tuple with solves.

```py
from fractions import Fraction
import numpy as np
import structax as stx
from structax.interop import lean

with stx.use_backend("numpy"):
    d = stx.diag(np.array([3.0, 7.0]))
    e = stx.diag(np.array([5.0, 9.0]))
    query = stx.diagonal(stx.inv(d @ e))
    checked = lean.check(stx.plan(query), lean_root="lean")
    run = checked.run(query)
    (bound,) = run.bounds[0]
    assert bound is not None
    a, b = bound.operands
    assert a.error > 0 and b.error > 0 and bound.local_error > 0
    y = Fraction(float(run.results[0].value[0]))
    assert abs(y - Fraction(1, 15)) <= bound.error
```

A product has a single status for the vector. A failed result has `(None,)` as its bound
and NaNs in its value. Use `direct_error`, the largest absolute error of the returned vector, to judge the
answer. Use `local_error`, `error` and `operands` to attribute the error to instructions:
`error` [propagates](lean-verification.md#products-of-rounded-factors) through the
factors and can be far larger. An upper bound may be large even when the status is `OK`.

### Bounding the errors of a Woodbury solve

A solve with $A=D+UU^\mathsf T$, a positive diagonal $D$ and one real factor $U$ has a
bound as well. Write the update as `stx.low_rank(u)`. The right-hand side is a matrix, and
the query makes no promise about the diagonal, since each call reads its entries.

```py
import numpy as np
import structax as stx
from fractions import Fraction
from structax.interop import lean

with stx.use_backend("numpy"):
    d = np.arange(1.0, 9.0)
    u = (np.arange(16.0).reshape(8, 2) % 7) / 8
    b = np.arange(16.0).reshape(8, 2)
    query = stx.solve(stx.diag(d) + stx.low_rank(u), b)
    checked = lean.plan(query, lean_root="lean", limits=stx.Limits(max_dense_entries=4))
    assert checked.guarantees == (lean.Guarantee.BOUND,)
    run = checked.run(query)
    for errors in run.bounds[0]:
        assert errors.forward.decide(Fraction(1, 10**9)) is lean.Verdict.PASS
```

Each successful column has a [`SolveErrors`](../reference/interop.md#structax.interop.lean.SolveErrors),
which encloses the residual, the forward error and the backward error from both sides. Use
`forward.decide(tolerance)` to separate a certified pass or failure from an open question.
The upper side can exceed the error by the condition number of $A$. The
[bound](lean-verification.md#positive-diagonal-plus-a-gram) assumes nothing about how $y$
was computed and forms no entry of $UU^\mathsf T$.

A column gets no bound if an entry of $D$ is zero or negative, if a number is not finite,
or if its backward error certainly exceeds the tolerance of the status check. Complex
systems, general updates $UW$, a promised base and a solve with its log determinant have
no bound.

### Bounding the errors of a definite solve

A solve with a dense or banded positive definite matrix has a bound that `lean.check` and
`lean.plan` accept. The matrix is real and carries the promise `stx.positive_definite`, and
the right-hand side is a matrix of the same dtype, float32 or float64.

```py
import numpy as np
import structax as stx
from fractions import Fraction
from structax.interop import lean

with stx.use_backend("numpy"):
    n = 8
    side = -np.ones(n - 1)
    a = stx.banded((np.full(n, 3.0), side, side.copy()), (0, -1, 1), stx.positive_definite)
    b = np.arange(2.0 * n).reshape(n, 2)
    query = stx.solve(a, b)
    checked = lean.plan(query, lean_root="lean")
    assert checked.guarantees == (lean.Guarantee.BOUND,)
    run = checked.run(query)
    for errors in run.bounds[0]:
        assert errors.forward.decide(Fraction(1, 10**12)) is lean.Verdict.PASS
```

The bound is a [`SolveErrors`](../reference/interop.md#structax.interop.lean.SolveErrors)
and concerns the returned numbers, whatever computed them. Lean does not prove that the
program computes the solution, so `require="exact"` is refused.

No column has a bound if $A$ has a nonfinite entry, if its two triangles differ, or if no
positive margin is found, which happens for a singular or indefinite matrix and for a
condition number near $10^{16}$ or above. The checks cover $n\leq4096$ within a
[limit on the work](lean-verification.md#definite-solves), such as a dense system of order
128 or a band of width 20 at $n=4096$. A larger system raises `Unsupported` before Lean
runs.

## Exact agreement of a frozen program

With `require="exact"`, Lean checks that the selected final program computes the requested
outputs in exact arithmetic, including the guard, status and failure mask of each output.
Later calls run the same frozen program on new arrays of the same layout. Floating-point
accuracy does not follow. The solves below assume exact kernel equations for the
factorizations and substitutions on successful columns.

### Checking dense actions before execution

Products of plain dense matrices, their sums, real scalar multiples, transposes and
conjugates, applied to a nonempty vector or matrix with one common float32, float64,
complex64 or complex128 dtype. Here the second output reuses the intermediate `B x` of the
first.

```py
import numpy as np
import structax as stx
from structax.interop import lean

with stx.use_backend("numpy"):
    a = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
    b = np.array([[2.0, 1.0], [3.0, 4.0], [5.0, 7.0]])
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    A, B = stx.dense(a), stx.dense(b)
    queries = stx.apply(A @ B, x), stx.apply(B, x)
    checked = lean.check(stx.plan(queries), lean_root="lean", require="exact")
    first, second = checked.results(queries)
    np.testing.assert_array_equal(first.value, (a @ b) @ x)
    np.testing.assert_array_equal(second.value, b @ x)
    np.testing.assert_array_equal(first.status, [0, 0])
```

Lean accepts `(A B) x` and `A (B x)` as equal without expanding any coordinates. The
[contract](lean-verification.md#dense-actions) lists what acceptance implies.

### Checking a Woodbury solve

A NumPy solve with coefficient $D + U W$, where $D$ is diagonal, a nonempty matrix
right-hand side and plain inputs of one real float32 or float64 dtype. The following
rank-two example has a zero first pivot in the small system, so its LU decomposition must
exchange rows. The dense reference in the last assertion is outside the plan.

```py
import numpy as np
import structax as stx
from structax.interop import lean

with stx.use_backend("numpy"):
    d = np.ones(6)
    u = np.eye(6, 2)
    w = np.array([[-1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    b = np.arange(18.0).reshape(6, 3)
    q = stx.solve(stx.diag(d) + stx.dense(u) @ stx.dense(w), b)
    plan = stx.plan(q, limits=stx.Limits(max_dense_entries=4))
    checked = lean.check(plan, lean_root="lean", require="exact")
    answer = checked.results(q)
    np.testing.assert_array_equal(answer.status, [0, 0, 0])
    np.testing.assert_array_equal(answer.value, np.linalg.solve(np.diag(d) + u @ w, b))
```

The selected program must use a protected diagonal division, pivoted LU of the small core,
two triangular solves and a residual check. A different realization can be rejected. The
proof [assumes](lean-verification.md#woodbury-solves) exact triangular equations on each
successful column.

### Checking a Woodbury solve and logdet together

Pass both queries in either order. They must have the same coefficient, including its
array identities and promises. With a positive diagonal and a Gram update, the two results
share one small Cholesky factor.

```py
import numpy as np
import structax as stx
from structax.interop import lean

with stx.use_backend("numpy"):
    d = np.arange(1.0, 9.0)
    u = (np.arange(16.0).reshape(8, 2) % 7) / 8
    b = np.arange(24.0).reshape(8, 3)
    a = stx.assume(stx.diag(d), stx.positive_definite) + stx.low_rank(u)
    queries = stx.solve(a, b), stx.logdet(a)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=4))
    checked = lean.check(plan, lean_root="lean", require="exact")
    solution, logdet = checked.results(queries)
    assert solution.ok and logdet.ok
    reference = np.diag(d) + u @ u.T
    np.testing.assert_allclose(reference @ solution.value, b, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(logdet.value, np.linalg.slogdet(reference)[1], rtol=1e-12)
```

A general update $D+UW$ works as well if the full sum is promised positive definite with
`stx.assume`. That promise [stays a premise](lean-verification.md#woodbury-solve-and-logdet-pairs)
of the theorem. The two results fail independently.

### Checking a block solve

With `max_dense_entries` below the size of a 2 × 2 block system, a plan eliminates one
diagonal block and factors the Schur complement of the other. `lean.check` with
`require="exact"` checks that program for a real NumPy solve of four plain dense blocks
with a matrix right-hand side. See its
[contract](lean-verification.md#block-solves).

### Checking a Kronecker pencil

A sum of two Kronecker products $\alpha\,A_1 \otimes B_1 + \beta\,A_2 \otimes B_2$ can be
checked as one NumPy product, or as one real solve that the same reduction makes diagonal.

```py
import numpy as np
import structax as stx
from structax.interop import lean

with stx.use_backend("numpy"):
    k = stx.assume(stx.dense(np.array([[2.0, -1.0], [-1.0, 2.0]])), stx.hermitian)
    m = stx.assume(stx.dense(np.array([[2.0, 1.0], [1.0, 2.0]])), stx.positive_definite)
    b = np.arange(8.0).reshape(4, 2)
    query = stx.solve(stx.kron(k, m) + stx.kron(m, k), b)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
    checked = lean.check(plan, lean_root="lean", require="exact")
    (solution,) = checked.results(query)
    stiffness, mass = k.matrix, m.matrix
    reference = np.kron(stiffness, mass) + np.kron(mass, stiffness)
    np.testing.assert_allclose(reference @ solution.value, b, atol=1e-12)
```

| Query | Supported | Premises |
|---|---|---|
| Product | Two terms of two stored dense factors each, rectangular or square, in any orientation, with real weights. Real or complex, with a vector or matrix operand | None beyond the array casts |
| Solve | Two terms of two square factors, real, with a matrix right-hand side. On each axis one factor is promised positive definite and the other symmetric or positive definite | On a successful column: the Cholesky factor of the definite factor and an orthogonal eigendecomposition on each axis, every triangular equation, and the reciprocal of the divisor |

Every other form raises `Unsupported` before Lean runs, including a pencil with other than
two terms, structured factors, complex solves, a vector right-hand side in a solve and log
determinants. The [contract](lean-verification.md#kronecker-pencils) explains the
comparison of the reshapes and reports the measured cost of a checked call.

### Checking a tensor contraction and a solve of it

This program computes a value once and uses it in two outputs. It has exact agreement and,
by default, an error bound for both:

$$
Y=(A\otimes B)X,\qquad
\begin{pmatrix}D&0\\0&T\end{pmatrix}Z=Y,
$$

where $D$ is diagonal and $T$ is dense. The plan contracts $X$ with $A$ and $B$ once. It
returns the contraction, solves its first rows by division and its other rows through
one LU factorization of $T$.

```py
import numpy as np
import structax as stx
from structax.interop import lean

with stx.use_backend("numpy"):
    a, b = np.arange(6.0).reshape(2, 3) / 4, np.arange(4.0).reshape(2, 2) / 2
    x = np.arange(12.0).reshape(6, 2) / 8
    d, t = np.array([2.0, -4.0]), np.array([[4.0, 1.0], [0.5, 3.0]])
    contraction = stx.kron(stx.dense(a), stx.dense(b))
    system = stx.block_diag(stx.diag(d), stx.dense(t))
    queries = (stx.apply(contraction, x), stx.apply(stx.inv(system) @ contraction, x))
    checked = lean.check(stx.plan(queries), lean_root="lean")
    run = checked.run(queries)
    y, z = run.results
    np.testing.assert_allclose(y.value, np.kron(a, b) @ x)
    np.testing.assert_allclose(d[:, None] * z.value[:2], y.value[:2])
    np.testing.assert_allclose(t @ z.value[2:], y.value[2:])
    assert run.bounds[0][0].upper < 1e-14
    assert run.bounds[1][0].forward.upper < 1e-14
```

A bound on the contraction is no bound on the solve. If Gershgorin discs do not show that
$T$ is nonsingular, or if $D$ has a zero, the solve is `UNRESOLVED` even when the ordinary
plan returns an answer. The contraction keeps its own status and bound. Other forms,
including one of the outputs alone, raise `Unsupported`. See the
[contract](lean-verification.md#tensor-contraction-and-solve).

## Selecting a plan with a proof requirement

Use [`lean.plan`](../reference/interop.md#structax.interop.lean.plan) to
consider other implementations when a cheaper one fails verification.
The default requires a proof for every output, with an error bound as in
[`lean.check`](#checking-an-existing-plan).
A nonempty `outputs` tuple selects zero-based positions in a
flat tuple of queries. In this example only the second output needs a proof.

```py
import numpy as np
import structax as stx
from structax.interop import lean

with stx.use_backend("numpy"):
    d = np.array([2.0, -4.0])
    b = np.array([[6.0, 2.0], [4.0, 8.0]])
    a = stx.diag(d)
    queries = (a @ b, stx.solve(a, b))
    selected = lean.plan(queries, outputs=(1,), lean_root="lean")
    run = selected.run(queries)
    product, solution = run.results
    assert run.bounds[0] is None
    assert run.bounds[1][0].residual_squared == 0
    np.testing.assert_array_equal(product.value, d[:, None] * b)
    np.testing.assert_array_equal(solution.value, b / d[:, None])
    print(selected.explain())
```

The shared program runs once. Every selected output must meet one of the contracts above,
and other outputs retain their ordinary checks. The search runs within
`limits.search_budget` and prices each program with its numerical checks. With
`optimize="joint"`, the price includes one reverse pass, and the proof still covers the
forward computation alone.

| Option | Default | Limits |
|---|---|---|
| `max_attempts` | 16 | Final programs submitted to the verifier |
| `timeout` | 120 seconds | Search and checking together |
| `attempt_timeout` | None | Each Lean process |

An unsupported query raises `Unsupported` before search. Otherwise a failure raises
`lean.VerificationError` with a report and a `reason`: `checker_unavailable`, `timeout`,
`attempt_limit`, `no_joint_policy` or `exhausted`. Inspect `selected.report.attempts` for
the price, outcome and reason of each program. See
[how selection works](lean-verification.md#selection-with-a-proof-requirement) for the
prices and the outcomes.

### Selecting a Woodbury solve and logdet

Pass `require="exact"` to select a program for a supported Woodbury solve, or for a
solve and a log determinant of the same coefficient. These contracts supply no error
bound, so the default requirement refuses them before any search. The exception is a
single solve with a [positive diagonal plus a Gram](#bounding-the-errors-of-a-woodbury-solve),
which the default requirement accepts. This example uses
the positive diagonal and Gram update from above, with a single column in the update.

```py
import numpy as np
import structax as stx
from structax.interop import lean

with stx.use_backend("numpy"):
    d = np.arange(1.0, 9.0)
    u = (np.arange(8.0) % 7)[:, None] / 8
    b = np.arange(8.0)[:, None]
    a = stx.assume(stx.diag(d), stx.positive_definite) + stx.low_rank(u)
    queries = (stx.solve(a, b), stx.logdet(a))
    selected = lean.plan(
        queries, lean_root="lean", require="exact", limits=stx.Limits(max_dense_entries=1)
    )
    solution, logdet = selected.results(queries)
    reference = np.diag(d) + u @ u.T
    np.testing.assert_allclose(reference @ solution.value, b, atol=1e-12)
    np.testing.assert_allclose(logdet.value, np.linalg.slogdet(reference)[1])
    print(selected.explain())
```

Two cheaper programs factor the small matrix by LU or by an eigendecomposition. The
contract for this query expects a Cholesky factor, so their translation fails and the
third program is selected.

The proof covers the pair as one program, so a checked solve cannot certify the determinant
beside it. `selected.explain()` lists each promise that no call can establish, such as
positive definiteness of a full matrix that the program never factors.

## Rechecking a saved plan

Save the ordinary plan and its verification record separately. For example,
given a NumPy diagonal solve plan and a trusted, built Lean project, use
the same checker before and after loading.

```py
checked = lean.check(plan, lean_root="lean")
stx.serialization.save_plan(plan, "plan.json")
checked.save_evidence("evidence.json")

restored = stx.serialization.load_plan("plan.json")
fresh = lean.check(restored, lean_root="lean", evidence="evidence.json")
answer = fresh.results(query)
```

Use the same `outputs` and `require` on both calls to `lean.check`. With `evidence=`, the
checker compares the saved record with a fresh one and rejects any difference. It still
runs Lean. Omit `evidence=` for an independent new verification. Loading a plan alone
confers no checked status, and no array values or runtime bounds are saved. The
[record](lean-verification.md#saved-evidence-records) is unsigned.

## Rule citations

Most planner rules also cite a theorem. A citation is a reference for the reader. It can be
a conditional lemma, including one that assumes a transformation preserves a property, and
it does not verify a plan.

Of the 1072 default rules, 1065 cite a Lean 4 theorem. Of these, 1057 cite one of the
868 theorems in `lean/`, and 8 cite Mathlib directly. The other 7 rules propose
numerical preconditioners and cite no theorem. The counts measure references only and do
not establish that a selected program is correct.

The library in `lean/` is built on Mathlib, covers real and complex matrices, contains no
`sorry` or `admit`, and declares no axioms of its own, so its proofs rest only on the
standard axioms that Mathlib uses. CI builds the library and checks for `sorry`, `admit`
and `axiom` on every change.

- Leonardo de Moura and Sebastian Ullrich, *The Lean 4 Theorem Prover and Programming
  Language*, CADE 2021. [doi:10.1007/978-3-030-79876-5_37](https://doi.org/10.1007/978-3-030-79876-5_37)
- The mathlib Community, *The Lean Mathematical Library*, CPP 2020.
  [doi:10.1145/3372885.3373824](https://doi.org/10.1145/3372885.3373824)

### The theorem library

`structax.interop.lean.theorems()` reads the index bundled in the wheel.
It works offline without Lean or Lake. Each name is checked against the
elaborated library during the build. The index records the Lean toolchain,
the Mathlib revision and a digest of the sources and build configuration.

To inspect a separate checkout, pass its Lean directory to
`lean.theorems(lean_root=root)`. This reads the local declarations without
checking a program.

```python
from structax.interop import lean

print(len(lean.theorems()))
```

```text
868
```

### Theorems cited by a plan

`plan.rules_used` gives each rule of a plan with its theorem and its published source.
`plan.explain()` prints the same names under the rule tree, and the
[rules and theorems](rules-and-theorems.md) page lists every rule.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(2)
a = rng.standard_normal((4, 4))
K = stx.dense(jnp.asarray(a @ a.T + np.eye(4)), stx.positive_definite)

plan = stx.plan((stx.inv(K) @ jnp.ones(4), stx.logdet(K)))
for rule in plan.rules_used:
    print(f"{rule.name:18} {rule.proof:34} {rule.reference or ''}".rstrip())
```

```text
through_a_form     Structax.Closure.through_a_form
cholesky           Structax.Dense.cholesky            Golub & Van Loan, Matrix Computations, 4th ed., §4.2
apply_product      Structax.Closure.mul_mulVec
solve_triangular   Structax.Closure.solve_triangular  Golub & Van Loan, §3.1
logdet_congruent   Structax.Closure.inertia
logabsdet_leaf     Structax.Closure.logabsdet_leaf
```

[Interpreting rule references](lean-verification.md#interpreting-rule-references) explains
what a citation does and does not show.
