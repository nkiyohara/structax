# Results and failures

Every query returns a [`Result`][structax.Result]: the `value`, a `status`, and `diagnostics` such as the
backward error of a solve or the iteration count of a named method. A failure never
raises inside a computation and never returns a plausible wrong number: its value is
NaN, and its status says what went wrong.

## Status

[`stx.Status`][structax.Status] has four values, ordered by severity. An answer built from several parts
takes the worst status of its parts.

| Status | Meaning | What to do |
|---|---|---|
| `OK` | Computed, and passed its checks | |
| `NOT_CONVERGED` | A method you named missed its tolerance | Iterate longer, precondition, or check the precision of your inputs |
| `UNRESOLVED` | Not confirmable in this precision: near-singular, cancelled or non-finite | More precision, or reformulate |
| `VIOLATED` | A promise, or a requirement of the query, is false for these values | Fix the model or the promise |

A value that is not `OK` is NaN for floating-point and complex results, zero for
integers and false for booleans. The same holds for its derivatives.

## Reading a result

[`result.ok`][structax.answers.Result.ok] is true when every entry of the status is `OK`, and [`result.status_name`][structax.answers.Result.status_name]
gives the name of a scalar status. [`result.unwrap()`][structax.answers.Result.unwrap] returns the value, or raises with
the status, the diagnostics and a remedy. [`stx.unwrap`][structax.unwrap] does the same for a tuple, list or
mapping of results.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
y = jnp.asarray(rng.standard_normal(200))

x, logdet = stx.compute((stx.solve(K, y), stx.logdet(K)))
print(x.status_name, x.ok, bool(x.diagnostics.backward_error < 1e-15))
x_value, logdet_value = stx.unwrap((x, logdet))
print(x_value.shape, float(logdet_value) == float(logdet.value))
```

```text
OK True True
(200,) True
```

By default a direct solve checks that its backward error
$\lVert b - K x \rVert / (\lVert K \rVert \lVert x \rVert + \lVert b \rVert)$ is at the
level of rounding, with $K$ applied as you wrote it. Pass `check=False` to [`stx.compute`][structax.compute]
or [`stx.plan`][structax.api.entry.plan] to skip that independent check; the status then reports the checks the
kernels make anyway, such as a Cholesky breakdown.

## Inside `jit`, `vmap` and `grad`

Inside `jax.jit` the status is an array, so read `result.status` and `result.value` and
decide on the device, or return both. [`unwrap()`][structax.answers.Result.unwrap] still works under JAX transformations:
the check runs when the program executes. Under `vmap` over a `lax.cond`, carry the
result through the conditional and call `unwrap()` on the batch, so JAX checks only the
lanes that ran. PyTorch's eager `torch.func.grad` and `torch.func.jvp` also check the
status.

```python
import jax
import jax.numpy as jnp

import structax as stx


@jax.jit
def solve(d, b):
    x = stx.compute(stx.solve(stx.diag(d), b))
    return x.value, x.status


value, status = solve(jnp.array([1.0, 0.0, 2.0]), jnp.ones(3))
print(int(status) == stx.Status.UNRESOLVED, bool(jnp.isnan(value).all()))
```

```text
True True
```

## Each failure in one example

### VIOLATED

A false promise does not change the plan; it is caught by the work the plan does
anyway. Here the matrix is promised positive definite but has eigenvalues 3 and −1. The
Cholesky factorization the plan chose breaks down, so the answer is `VIOLATED` and NaN.

```python
import jax.numpy as jnp

import structax as stx

K = stx.dense(jnp.array([[1.0, 2.0], [2.0, 1.0]]), stx.positive_definite)
x = stx.compute(stx.solve(K, jnp.ones(2)))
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
x = stx.compute(stx.solve(D, jnp.ones(3)))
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

x = stx.compute(stx.solve(A, jnp.ones(20), method=stx.CG(max_iterations=1)))
print(x.status_name, int(x.diagnostics.iterations))
```

```text
NOT_CONVERGED 1
```

## Promises

A property such as [`stx.positive_definite`][structax.positive_definite] is a promise about values the planner never
reads. Pass it when you build a leaf, as in [`stx.dense(M, stx.positive_definite)`][structax.dense], or add
it to any expression with [`stx.assume(K, ...)`][structax.assume]. A plan reports which promises it checks
and which it uses unchecked: [`plan.verified`][structax.api.Plan.verified] and [`plan.relied_on`][structax.api.Plan.relied_on] are tuples of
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

plan = stx.plan(stx.solve(K, jnp.ones(5)))
print(plan.explain(brief=True))
print("verified ", plan.verified)
print("relied on", plan.relied_on)
```

```text
solve(K, y)
  through_a_form  (K)
    cholesky  (K)
    apply_product  (K)
      solve_triangular  (the root of K)
      solve_triangular  (the root of K, adjoint)
verified  (('K', positive_definite),)
relied on (('K', hermitian),)
```

The Cholesky factorization confirms definiteness given that the matrix is Hermitian, so
`positive_definite` is verified and [`hermitian`][structax.hermitian] stays relied on. [`stx.explain`][structax.explain] prints the
same two lists below the rule tree, and [`stx.inspect()`][structax.inspect] collects [`relied_on`][structax.api.InspectionReport.relied_on] across every
plan run inside its block.

The properties are `hermitian`, [`skew_hermitian`][structax.skew_hermitian], [`symmetric`][structax.symmetric], [`normal`][structax.normal], [`invertible`][structax.invertible],
[`diagonally_dominant`][structax.diagonally_dominant], [`positive_diagonal`][structax.positive_diagonal], [`full_column_rank`][structax.full_column_rank], [`full_row_rank`][structax.full_row_rank],
[`isometry`][structax.isometry], [`unitary`][structax.unitary], [`symplectic`][structax.symplectic], [`positive_semidefinite`][structax.positive_semidefinite] and `positive_definite`;
the [properties reference](../reference/properties.md) states each one and what it
implies.

A promise belongs to the operator it is attached to. A weight that is a traced array,
as in `s * stx.identity(n)` inside `jax.grad`, carries no sign, so the sum it sits in is
not known to be positive definite. Write such a term as
[`stx.diag(jnp.full(n, s), stx.positive_definite)`][structax.diag] to promise it.
[Damping you differentiate](curvature.md#damping-you-differentiate) shows the refusal
this avoids.

If you start from a concrete dense array and want to know which structure and promises
fit it, [`stx.diagnose_structure(array)`][structax.diagnose_structure] inspects its entries and suggests builders for you
to check; see [starting from an array](planning-and-limits.md#starting-from-an-array).
The planner itself never inspects entries.

## Types

### Static result types

[`stx.compute`][structax.compute] and `Plan.__call__` are typed by the shape of the queries, so a type
checker knows how many results come back and in what container:

| Queries | Result type |
|---|---|
| One query | [`Result`][structax.Result] |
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
x, logdet = stx.compute((stx.solve(K, b), stx.logdet(K)))
assert_type(x, stx.Result[Any])
named = stx.compute({"x": stx.solve(K, b), "logdet": stx.logdet(K)})
assert_type(named, dict[str, stx.Result[Any]])
plan = stx.plan(stx.solve(K, b))
assert_type(plan(stx.solve(K, b)), stx.Result[Any])
```

`assert_type` does nothing at run time; mypy and pyright check it. A misspelled
attribute such as `x.stauts` is reported by the checker before the code runs.

### Shapes at run time

An operator has a [`shape`][structax.operators.Operator.shape] and a [`dtype`][structax.operators.Operator.dtype], so `jaxtyping` annotations such as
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
    return stx.compute(stx.solve(K, y)).unwrap()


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
