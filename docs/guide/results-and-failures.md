# Results and failures

Every answer carries a status. With the default `verify_residuals=True`, a direct
solve is accepted only when its backward-error estimate is at most the tolerance
$\tau(n, \mathrm{dtype})$ defined [below](#what-a-solve-checks), and a named iteration
only when it meets its own stopping tolerance. By default a failed floating-point or
complex answer is returned as NaN. [`stx.results`](../reference/planning.md) returns
the status and diagnostics, such as the backward error of a solve or the iteration
count of a named method. An accepted solve has a small backward error. Its forward
error can still be large when the matrix is ill conditioned. To bound it, pass the query
and its result to [`stx.certify`](../reference/certification.md), which is called outside
JIT.

## Values and results

`stx.compute` returns the arrays, shaped like the queries you passed: a tuple for a
tuple, a dict for a dict. `stx.results` takes the same queries and returns a
[`Result`](../reference/planning.md) for each, holding the `value`, the `status` and
the `diagnostics`.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
K_inv = stx.inv(K)
y = jnp.asarray(rng.standard_normal(200))

x, logdet = stx.compute((K_inv @ y, stx.logdet(K)))
print(x.shape, logdet.shape)

x, logdet = stx.results((K_inv @ y, stx.logdet(K)))
print(x.status_name, x.ok, bool(x.diagnostics.backward_error < 1e-13))
print(bool(x.diagnostics.residual_norm < 1e-12), f"{x.diagnostics.rhs_norm:.3g}")
```

```text
(200,) ()
OK True True
True 15.1
```

`result.ok` is true when every entry of the status is `OK`, and `result.status_name`
gives the name of a concrete scalar status. `result.unwrap()` returns the value, or
raises `stx.NumericalError` with the status, the diagnostics and a remedy.
`stx.values(results)` turns a tree of results into the tree of arrays that
`stx.compute` would have returned.

### Keeping the last successful step

Use `stx.recover(candidate, fallback)` to keep a proposed step wherever its
stored status is `OK`. A failed proposal returns the corresponding fallback
value, status and diagnostics. If the fallback also failed, its failure and
any NaNs remain visible. Recovery reads stored checks, including those on
factored and guarded operators. It rejects computed status properties and
laws with unevaluated checks, including `Gaussian` and `StudentT`, even
inside a larger carry. Use a checked result such as `g.mean.results()`
or carry an `OnlineGaussian` with its stored status.

For a single result with a final `"column"` role in `status_axes`, recovery
selects each right-hand side independently. Every dynamic leaf, including
each measured diagnostic, must have the same leading batch dimensions and
a final column dimension. To accept or reject all columns together, wrap
the result in a tuple. For example, `stx.recover((trial, x), (old, x_old))`
also rolls the position back when any column fails. For a composite carry
all stored checks must pass in a batch lane before **any** array in that
lane changes. Every array must start with the same batch dimensions.
Use `vmap` over individual steps if the batch axes need rearranging.

Both arguments must have the same PyTree definition, static metadata,
sharing pattern, shapes, dtypes, backend and device. In a `jax.lax.scan`,
initialize the carry with the **same producer** as the step and use array
statuses. The Python literals in a hand-built `stx.Diagnostics()` are static.
They give a different PyTree definition from a solve's array diagnostics,
even when both display NaN.

```python
import jax
import jax.numpy as jnp
import structax as stx


def solve(scale):
    matrix = stx.diag(scale[None], stx.positive_definite)
    return stx.results(stx.solve(matrix, jnp.ones(1)))


def step(previous, scale):
    trial = solve(scale)
    saved = stx.recover(trial, previous)
    return saved, (saved.value[0], trial.status)


initial = solve(jnp.array(1.0))
last, (values, codes) = jax.lax.scan(step, initial, jnp.array([2.0, -1.0, 4.0]))
print(values.tolist(), (codes != 0).tolist())
```

```text
[0.5, 0.5, 0.25] [False, True, False]
```

### What a solve checks

For an ordinary square solve, verification applies the original operator once
more to the computed $x$. The independent residual is $r=b-Ax$. A direct
solve reports the per-column diagnostic

$$
\eta = \frac{\|r\|_2}{M\|x\|_2 + \|b\|_2},
\qquad 0 \leq M \leq \|A\|_2 .
$$

A lower bound $M$ makes this an upper estimate of joint backward error.

For a stored $m \times n$ matrix the check uses
$M=\max(\max_{ij}|a_{ij}|,\|A\|_F/\sqrt{\min(m,n)})$. Each entry is a component of
$A e_j$, and the sum of squared singular values is at most $\min(m,n)\|A\|_2^2$.

The check scales entries before squaring and keeps the largest entry magnitude if it is
subnormal or if the stronger endpoint would overflow. Rounding a subnormal norm to the
nearest representable value can substantially overstate the lower bound.

The same estimates apply to disjoint subsets of stored entries, including the main
diagonal blocks of a block-banded matrix. Direct sums take the largest available block
bound and Kronecker products multiply factor bounds when all the necessary endpoints are
known.

Products of independent factors combine binary exponents before rescaling. If the final
product exceeds the finite range, the largest finite value is still a valid lower bound.
The corresponding upper bound is positive infinity.

If the lower endpoint is unknown the check reuses $\|Ax\|_2$ in place of $M\|x\|_2$.
These implications assume exact arithmetic and the stated structural promises. A loose
upper bound cannot justify acceptance. A zero numerator and denominator give zero.

The default direct check measures the returned solution in working
precision. Let $n$ be the larger matrix dimension and $\epsilon$ the machine
epsilon of the returned dtype. For $n>0$ the acceptance policy is

$$
\frac{\eta}{8n\epsilon}+\frac{\eta}{\sqrt{\epsilon}}\leq 1
\quad\Longleftrightarrow\quad
\eta \leq \tau(n, \mathrm{dtype}) = \frac{8n\epsilon}{1+8n\sqrt{\epsilon}}.
$$

The first term allows for roundoff accumulating with dimension. The second asks for
about half the significand bits of relative accuracy in the measured residual.

At this scale $\eta^2\leq\epsilon$. Adding the two fractions enforces both requirements
and avoids switching policies at a particular dimension. The cutoff increases
monotonically with $n$. It is close to $8n\epsilon$ when $8n\sqrt{\epsilon}\ll1$ and
increases smoothly toward $\sqrt{\epsilon}$. At $n=0$ it is zero.

Execution and the program check use the same cutoff rounded to the real
component dtype. Adjacent dimensions can share a cutoff. The limit stays
well below one, so a zero solution for a nonzero right-hand side fails
with $\eta=1$. This is an acceptance policy. It neither bounds the
roundoff of every solver nor predicts the forward error. A loose lower
norm estimate or cancellation may still leave a column unresolved.

Direct least squares uses the same dimensionless cutoff for stationarity.
It compares $\|B r\|_2/(M\|x\|_2+\|b\|_2)$ to the cutoff. Ordinarily
$B=A^\mathsf{H}/M$ with $M$ the operator norm estimate. With a singular
value cutoff, $B=U_\mathrm{kept}^\mathsf{H}$ and $M=\sigma_\mathrm{max}$.
Both tests measure the part of the residual relevant to the fit, in
residual units. They can vanish for a nonzero residual and do not give
the square solve's joint backward-error bound.

For CG the independent check requires
$\|r\|_2 \leq \mathrm{rtol}\,\|b\|_2+\mathrm{atol}$.
The absolute term matters for a small or zero right-hand side. Least squares
can additionally apply $A^\mathsf{H}$ to test stationarity.

Use `verify_residuals=True` (the default) or `verify_residuals=False` on `compute`, `results`,
`plan`, `explain` and `cost`. For a decorated
builder, `fast = fn.with_options(verify_residuals=False)` leaves `fn.verify_residuals` unchanged. Compile
each variant separately with `jax.jit`. Checked execution with Lean requires
full checks.

`verify_residuals=False` on `stx.compute`, `stx.results` or `stx.plan` skips the
independent verification actions and their measurements. The solver still
checks its own stopping condition. Factorization failures, detected promise
violations and nonfinite output checks still contribute to the status.
A passing floating-point check records runtime acceptance. It gives no general
forward-error guarantee for an ill-conditioned matrix. Exact-arithmetic
implications and bounds for rounded arithmetic require separate proofs.

`result.status_axes` labels independent batch axes and a possible final
`"column"` axis. For a batched solve with $k$ right-hand sides the status
has shape `(*batch_shape, k)`. With `errors="nan"` a failed column masks
that column in its batch item. A scalar failure applies to the whole answer.
For accuracy-sensitive float32 inputs, see
[working precision](planning-and-limits.md#precision-and-search-limits).

### Small multipliers and subnormal inputs

Pivoted band LU divides each entry below the pivot by the pivot after
the row swap. If a nonzero entry would give a multiplier smaller in
magnitude than the smallest normal number of the working precision,
the factor and answers that use it report `UNRESOLVED`. This check also
applies to entries created during elimination. For example, in float32
the ratio $2^{-120}/2^{40}$ rounds to zero even though both inputs are
normal. An exact zero entry and a multiplier of $2^{-126}$ both pass
this check. The default failure value and its active derivatives are NaN.

On CPUs, flush-to-zero (FTZ) discards subnormal results and
denormals-are-zero (DAZ) treats subnormal inputs as zero. JAX on XLA CPU
and PyTorch with `torch.set_flush_denormal(True)` can therefore read a
subnormal tangent or cotangent as zero before arithmetic. The band
inverse sweep cannot recover a direction already lost on input. Scale
the direction into the normal range before passing it to the backend,
then undo the scale on the derivative.

## Status

[`stx.Status`](../reference/planning.md) has four values, ordered by severity. An
answer built from several parts takes the worst status of its parts.

| Status | Meaning | What to do |
|---|---|---|
| `OK` | Computed, finite, and passed its checks | |
| `NOT_CONVERGED` | A method you named missed its tolerance | Iterate longer, precondition, or check the precision of your inputs |
| `UNRESOLVED` | Not confirmable in this precision: near-singular, cancelled or non-finite | More precision, or reformulate |
| `VIOLATED` | A promise, or a requirement of the query, is false for these values | Fix the model or the promise |

## Masking and raising

`errors=` chooses what `stx.compute` does with a failed answer.

| `errors=` | A failed floating-point or complex answer | A failed integer or boolean answer |
|---|---|---|
| not given | NaN | Raises `stx.NumericalError` |
| `"nan"` | NaN | Raises `stx.NumericalError` |
| `"raise"` | Raises `stx.NumericalError` | Raises `stx.NumericalError` |
| `"warn"` | NaN with a warning for concrete failures | Warns on concrete failure and raises `stx.NumericalError` |

Domain functions such as `Gaussian.log_prob` accept all three policies.

Use `errors="warn"` on `stx.compute`, decorated builders, plans, compiled plans
or `stx.values` to get a `RuntimeWarning` for each concrete failed result.
A plan can report the solve tolerance alongside a finite backward error.
Standalone `stx.values` lacks that information. During tracing, floating and
complex outputs use NaN masking without callbacks. Integer and boolean
outputs keep their runtime failure checks. Derivatives of a NaN answer are NaN.

```python
import jax
import jax.numpy as jnp

import structax as stx

jax.config.update("jax_enable_x64", True)
D = stx.diag(jnp.array([1.0, 0.0, 2.0]))
print(stx.compute(stx.inv(D) @ jnp.ones(3)))
try:
    stx.compute(stx.inv(D) @ jnp.ones(3), errors="raise")
except stx.NumericalError as error:
    print(error)

H = stx.dense(jnp.array([[2.0, 0.0], [0.0, -1.0]]), stx.hermitian)
print(stx.compute(stx.linalg.inertia(H), errors="nan"))
```

```text
[nan nan nan]
Structax result failed at output with UNRESOLVED, backward_error=0.211325 > tol=5.32907e-15, residual_norm=1, rhs_norm=1.73. Use higher precision or reformulate the operator.
[1 1 0]
```

The diagonal solve substitutes one for the zero divisor so it can finish
the checks. The residual and backward error describe that trial vector
against the original matrix. The zero still makes the solve `UNRESOLVED`,
so the returned value is NaN even if the residual happens to be zero.

`stx.linalg.inertia` counts eigenvalues, so its answer is integral. An explicit
`errors="nan"` returns the counts on success and raises on failure.

## Inside `jit`, `vmap` and `grad`

Inside `jax.jit` a status is an array. Return it from the compiled function, or decide
on the device. With `errors="raise"`, the check runs when the compiled program
executes, and a failure surfaces as a runtime error from JAX. Under `vmap`, each lane
keeps its own status.

```python
import jax
import jax.numpy as jnp

import structax as stx


@jax.jit
def solve(d, b):
    x = stx.results(stx.inv(stx.diag(d)) @ b)
    return x.value, x.status


value, status = solve(jnp.array([1.0, 0.0, 2.0]), jnp.ones(3))
print(stx.Status(int(status)).name, bool(jnp.isnan(value).all()))
```

```text
UNRESOLVED True
```

`result.unwrap(mode="checkify")` works with `jax.experimental.checkify`, and
`mode="assert"` uses PyTorch assertions or a JAX debug callback. PyTorch's eager
`torch.func.grad` and `torch.func.jvp` also check the status.

## Examples of each failure status

### VIOLATED

A false promise does not change the plan; it is caught by the work the plan does
anyway. Here the matrix is promised positive definite but has eigenvalues 3 and −1. The
Cholesky factorization the plan chose breaks down, so the answer is `VIOLATED` and NaN.

```python
import jax.numpy as jnp

import structax as stx

K = stx.dense(jnp.array([[1.0, 2.0], [2.0, 1.0]]), stx.positive_definite)
x = stx.results(stx.inv(K) @ jnp.ones(2))
print(x.status_name, x.value)
```

```text
VIOLATED [nan nan]
```

### UNRESOLVED

A singular diagonal breaks no promise, since none was made, but dividing by its zero
entry gives a value that is not finite, and a solve that is not finite cannot be
confirmed.

```python
import jax.numpy as jnp

import structax as stx

D = stx.diag(jnp.array([1.0, 0.0, 2.0]))
x = stx.results(stx.inv(D) @ jnp.ones(3))
print(x.status_name, x.value)
```

```text
UNRESOLVED [nan nan nan]
```

### NOT_CONVERGED

A named iteration is held to its own tolerance on the operator as written. One step of
conjugate gradients on a 20 × 20 system does not reach the default tolerance.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
a = rng.standard_normal((20, 20))
A = stx.dense(jnp.asarray(a @ a.T + np.eye(20)), stx.positive_definite)

x = stx.results(stx.solve(A, jnp.ones(20), method=stx.methods.CG(max_iterations=1)))
print(x.status_name, int(x.diagnostics.iterations))
```

```text
NOT_CONVERGED 1
```

The residual norm, `rtol` times the norm of the right-hand side and `atol` are compared
at their own scales, so a small row cannot disappear beside a large one. With a
right-hand side of $(10^{25}, 10^{-22})$ in float32, `rtol=0` and `atol=1e-24`, a solution that
leaves the second row unsolved is `NOT_CONVERGED`. The recurrences of CG, MINRES,
GMRES and LSMR divide each right-hand side by its largest entry. A row more than the
range of the dtype below it is lost there, and further iterations cannot recover it. Use
a wider dtype or scale the equations.

Least squares applies $A^H$ to the large and the small rows of the residual separately,
each at its own scale. If a product could still leave the range of the dtype, the solve is
`NOT_CONVERGED` unless its tolerances cover the possible loss. This can reject an exact
minimizer when $A$ has entries near the limits of the dtype.

In a training loop, the status lets the caller skip a step instead of applying NaN
or a partially converged update to the weights.

## Promises

A property such as `stx.positive_definite` is a promise about values the planner does not
read. Pass it when you build a leaf, as in `stx.dense(M, stx.positive_definite)`, or
add it to any expression with `stx.assume(K, ...)`. A plan reports which promises it
checks and which it uses unchecked: `plan.verified` and `plan.relied_on` are tuples of
`(path, property)` pairs.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
a = rng.standard_normal((5, 5))
K = stx.assume(stx.dense(jnp.asarray(a @ a.T + np.eye(5))), stx.positive_definite)

plan = stx.plan(stx.inv(K) @ jnp.ones(5))
print(plan.explain(brief=True))
print("verified ", plan.verified)
print("relied on", plan.relied_on)
```

```text
solve(K, y)
  through_a_form  (K)
    cholesky  (K)
    apply_product  (K)
      solve_triangular  (the square-root factor of K)
      solve_triangular  (the square-root factor of K, adjoint)
verified  (('K', hermitian), ('K', positive_definite))
relied on ()
```

The stored dense Cholesky plan checks Hermitian symmetry and positive definiteness
at both check levels. `stx.explain` lists the verified promises below the rule
tree, and `stx.api.record_plans()` collects `relied_on`
across every plan run inside its block.

If subtraction or inversion leaves a real covariance `K` slightly asymmetric
due to roundoff (for example, after `P - K @ H @ P`), symmetrize it with
`(K + K.T) / 2` before passing it as `positive_definite`.

The properties are `hermitian`, `skew_hermitian`, `symmetric`, `normal`, `invertible`,
`diagonally_dominant`, `positive_diagonal`, `full_column_rank`, `full_row_rank`,
`isometric`, `unitary`, `symplectic`, `positive_semidefinite` and `positive_definite`;
the [properties reference](../reference/properties.md) states each one and what it
implies.

A promise belongs to the operator it is attached to. A weight that is a traced array,
as in `s * stx.identity(n)` inside `jax.grad`, carries no sign, so the sum it sits in
is not known to be positive definite. Write such a term as
`stx.positive_scalar(s) * stx.identity(n)`, or as
`stx.diag(jnp.full(n, s), stx.positive_definite)`, to promise it.
[Differentiable damping](curvature.md#differentiable-damping) shows the refusal
this avoids.

To find which structure and promises fit an existing dense array,
`stx.api.suggest_structure(array)` inspects its entries and suggests builders to check;
see [starting from an array](planning-and-limits.md#starting-from-an-array).
The planner itself does not inspect entries.

## Types

### Static result types

`stx.results` and `Plan.results` are typed by the shape of the queries, so a type
checker knows how many results come back and in what container:

| Queries | Result type |
|---|---|
| One query | `Result` |
| A tuple of up to four queries | A tuple of the same length |
| A longer or variable-length tuple | `tuple[Result, ...]` |
| A list | A list of results |
| A mapping | A `dict` with the same key type |
| Other nested containers | A tree of results, sequences and mappings |

Each result is `Result[Any]`: the array backend and dtype are known only at run time.

```python
from typing import Any, assert_type

import jax.numpy as jnp

import structax as stx

K = stx.diag(jnp.array([2.0, 3.0]), stx.positive_definite)
b = jnp.ones(2)
x, logdet = stx.results((stx.inv(K) @ b, stx.logdet(K)))
assert_type(x, stx.Result[Any])
named = stx.results({"x": stx.inv(K) @ b, "logdet": stx.logdet(K)})
assert_type(named, dict[str, stx.Result[Any]])
```

`assert_type` does nothing at run time; mypy and pyright check it. A misspelled
attribute such as `x.stauts` is reported by the checker before the code runs.

### Shapes at run time

An operator has a `shape` and a `dtype`, so `jaxtyping` annotations such as
`Shaped[stx.Operator, "n n"]` describe it as they describe an array. Inside a function
decorated with `jaxtyped`, dimension names are bound once per call, and `isinstance`
tests check them. See the
[jaxtyping documentation](https://docs.kidger.site/jaxtyping/api/runtime-type-checking/).

```python
import jax.numpy as jnp
from jax import Array
from jaxtyping import Float, Shaped, jaxtyped

import structax as stx


@jaxtyped(typechecker=None)
def posterior_mean(K: Shaped[stx.Operator, "n n"], y: Float[Array, "n"]) -> Float[Array, "n"]:
    if not isinstance(K, Shaped[stx.Operator, "n n"]):
        raise TypeError("K must be square")
    if not isinstance(y, Float[Array, "n"]):
        raise TypeError("y must be a float vector as long as K")
    return stx.compute(stx.inv(K) @ y, errors="raise")


A = stx.dense(2 * jnp.eye(3), stx.positive_definite)
print(posterior_mean(stx.kron(A, A), jnp.ones(9)).shape)
for K, y in ((stx.dense(jnp.ones((9, 4))), jnp.ones(9)), (stx.kron(A, A), jnp.ones(8))):
    try:
        posterior_mean(K, y)
    except TypeError as error:
        print(error)
```

```text
(9,)
K must be square
y must be a float vector as long as K
```

See [contracts](../concepts/contracts.md) for the precise statement of what a status
guarantees.
