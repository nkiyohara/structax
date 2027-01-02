# Get started

This page answers a few queries directly, then computes the terms of a Gaussian
log-likelihood for three structured covariance matrices, differentiates the result with
respect to a parameter, and inspects the plan that Structax chose.

## Install

Structax needs Python 3.11 or later. The base install includes JAX, NumPy 2.0
or later, SciPy 1.15 or later and `array-api-compat`.

```sh
pip install structax
```

On an NVIDIA GPU, install a CUDA-enabled JAX build alongside Structax. Structax requires
`jax` without an accelerator extra, so pip keeps an existing GPU or TPU build of JAX
that satisfies the version requirement:

```sh
pip install "jax[cuda12]" structax
```

Optional integrations are extras: `structax[torch]` for PyTorch, and `structax[flax]`,
`structax[equinox]` and `structax[lineax]` for those JAX libraries. The examples on
this page enable 64-bit JAX, which float64 and complex128 inputs need.

## Direct calls

Build an operator, write the quantity you want as a query, and pass it to `stx.compute`.
It returns the answer to the query: an array for a solve, or a `(sign, logabsdet)` pair
for `stx.slogdet(K)`. A tuple, list or dict of queries is planned together and returns its
answers in the same container, so you can choose the queries at run time:

```python
import numpy as np

import structax as stx

rng = np.random.default_rng(0)
n = 1_000
y = rng.standard_normal(n)
K = stx.diag(rng.uniform(1, 2, n), stx.positive_definite) + stx.low_rank(
    rng.standard_normal((n, 10))
)
K_inv = stx.inv(K)

alpha = stx.compute(K_inv @ y)
alpha, logdet = stx.compute((K_inv @ y, stx.logdet(K)))
print(alpha.shape, f"{logdet:.4f}")

want_variances = True
queries = {"alpha": K_inv @ y, "logdet": stx.logdet(K)}
if want_variances:
    queries["precision_diag"] = stx.diagonal(K_inv)
answers = stx.compute(queries)
print({name: np.shape(answer) for name, answer in answers.items()})
```

```text
(1000,) 439.1376
{'alpha': (1000,), 'logdet': (), 'precision_diag': (1000,)}
```

Queries share factors only within one call. The first call above factors a 10 × 10
matrix for the solve, and the second factors it again for the solve and the log
determinant together. To keep a factorization across calls, use
[`stx.factor`](guide/planning-and-limits.md#finding-and-reusing-repeated-work).

The same function also works as a decorator, which the rest of this page mostly uses:

- Call `stx.compute(query)` or `stx.compute((q1, q2))` for one-off queries, in a notebook,
  or when the set of queries depends on a condition.
- Decorate with `@stx.compute` when a function of arrays is called repeatedly, for example
  a loss in a training loop. You can set options such as `limits=` once, inspect its plan
  with `.explain(...)` for given arguments, and compile it with `jax.jit`. The function
  that `jax.jit` returns has no `.explain` or `.plan`, so call them on the decorated
  function itself.

Both styles choose the same plans, reuse a cached plan for queries of the same structure,
and work inside `jax.jit` and `jax.grad`.

## A Gaussian likelihood

A Gaussian model $y \sim \mathcal N(0, K)$ needs $K^{-1} y$ and $\log\det K$ for its
likelihood, and the precision diagonal $\operatorname{diag}(K^{-1})$ for its
leave-one-out predictive variances, $1 / (K^{-1})_{ii}$. The operator and the queries
go inside `@stx.compute`, which takes and returns ordinary arrays. `stx.inv(K)` is an
expression, not a computed inverse: `K_inv @ y` asks for a solve, and
`stx.diagonal(K_inv)` for the diagonal of the inverse.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)


@stx.compute
def gp_terms(d, U, y):
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)  # diag(d) + U Uᵀ
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


rng = np.random.default_rng(0)
n = 1_000
d = jnp.asarray(rng.uniform(1, 2, n))
U = jnp.asarray(rng.standard_normal((n, 10)))
y = jnp.asarray(rng.standard_normal(n))

alpha, logdet, precision_diag = gp_terms(d, U, y)
value = 0.5 * (y @ alpha + logdet + n * np.log(2 * np.pi))
print(f"{value:.6f}", precision_diag.shape)
```

```text
1488.345227 (1000,)
```

??? success "Checked against a dense computation"

    ```python
    dense = np.diag(d) + U @ U.T
    _, dense_logdet = np.linalg.slogdet(dense)
    reference = 0.5 * (y @ np.linalg.solve(dense, y) + dense_logdet + n * np.log(2 * np.pi))
    np.testing.assert_allclose(value, reference, rtol=1e-10)
    np.testing.assert_allclose(precision_diag, np.diag(np.linalg.inv(dense)), rtol=1e-9)
    ```

`stx.positive_definite` is a promise: Structax takes it on trust, uses it to choose
algorithms, and reports a false one when the plan's work checks it. The 1,000 × 1,000
matrix is not formed. The plan applies the Woodbury identity and the matrix
determinant lemma, and factors only the 10 × 10 matrix $I + U^{\mathsf T} D^{-1} U$,
which all three queries share.

## Swap the structure

The model code does not mention the structure of $K$. Pass it a Kronecker product or a
block-tridiagonal matrix and Structax plans a different algorithm for each, with the
same three queries:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)


@stx.compute
def gaussian_terms(K, y):
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


def negative_log_likelihood(K, y):
    alpha, logdet, precision_diag = gaussian_terms(K, y)
    return 0.5 * (y @ alpha + logdet + y.size * np.log(2 * np.pi)), precision_diag


rng = np.random.default_rng(0)


def spd(n):
    g = rng.standard_normal((n, n))
    return g @ g.T / n + np.eye(n)


A, B = spd(40), spd(50)
blocks = rng.standard_normal((500, 4, 4))
diagonal = blocks @ blocks.transpose(0, 2, 1) + 4 * np.eye(4)
lower = 0.5 * rng.standard_normal((499, 4, 4))

structures = {
    "kron": stx.kron(stx.dense(A, stx.positive_definite), stx.dense(B, stx.positive_definite)),
    "block tridiagonal": stx.structures.block_tridiagonal(diagonal, lower, stx.positive_definite),
}
for name, K in structures.items():
    y = jnp.asarray(rng.standard_normal(K.shape[0]))
    value, precision_diag = negative_log_likelihood(K, y)
    print(f"{name:18} {K.shape[0]:>5}  {value:.6f}")
```

```text
kron                2000  3364.017417
block tridiagonal   2000  3930.244130
```

For the Kronecker product $A \otimes B$, the plan factors the 40 × 40 and 50 × 50
factors and does not form the 2,000 × 2,000 product. For the block-tridiagonal matrix,
it runs one block Cholesky factorization and reads the diagonal of the inverse by
selected inversion. The [operators guide](guide/operators-and-queries.md) lists the
structures, and [tensors and networks](guide/tensors-and-networks.md) shows how to
write your own as a contraction.

## Differentiate it

`jax.grad` goes through the model. The derivative of a solve is another solve with the
same factors, and the derivative of $\log\det K$ is $\operatorname{tr}(K^{-1} \mathrm{d}K)$;
Structax plans those queries and reuses the factorization, rather than differentiating
the factorization itself. Here the noise level $\sigma^2 = e^{s}$ is a parameter:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)


@stx.compute
def marginal_terms(log_noise, U, y):
    K = stx.positive_scalar(jnp.exp(log_noise)) * stx.identity(y.shape[0]) + stx.low_rank(U)
    return stx.inv(K) @ y, stx.logdet(K)


rng = np.random.default_rng(0)
n = 1_000
U = jnp.asarray(rng.standard_normal((n, 10)))
y = jnp.asarray(rng.standard_normal(n))


def negative_log_likelihood(log_noise):
    alpha, logdet = marginal_terms(log_noise, U, y)
    return 0.5 * (y @ alpha + logdet)


value, gradient = jax.value_and_grad(negative_log_likelihood)(0.0)
print(f"{value:.6f} {gradient:.6f}")
```

```text
535.309736 -5.806751
```

??? success "Checked against the dense derivative"

    ```python
    dense = np.eye(n) + U @ U.T
    alpha = np.linalg.solve(dense, y)
    expected = 0.5 * (np.trace(np.linalg.solve(dense, np.eye(n))) - alpha @ alpha)
    np.testing.assert_allclose(gradient, expected, rtol=1e-9)
    ```

`stx.positive_scalar` promises that the traced noise level is positive, so the damped
matrix keeps the positive definite base that the determinant lemma needs.
[Derivatives](guide/derivatives.md) covers forward mode, PyTorch and the derivative
plans.

## Planning happens once, at trace time

A plan depends on the structure of the queries, the shapes and dtypes of the arrays,
the promises and the limits. It does not depend on the array values. Under `jax.jit`,
Structax plans while JAX traces the function, and later calls with new numbers run only
the compiled program. `stx.api.record_plans()` counts the plans made inside its block:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)


@jax.jit
@stx.compute
def gp_terms(d, U, y):
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


rng = np.random.default_rng(0)
n = 2_000
with stx.api.record_plans() as recording:
    for step in range(10):
        d = jnp.asarray(rng.uniform(1, 2, n))
        U = jnp.asarray(rng.standard_normal((n, 10)))
        alpha, logdet, precision_diag = gp_terms(d, U, jnp.ones(n))
print(len(recording.plans), "plan for 10 calls")
```

```text
1 plan for 10 calls
```

The compiled program contains the factorizations, the evaluation of each query and the
run-time checks, which appear as the `checks` stage in the next section. Planning runs
once per trace, so a training loop with fixed shapes and dtypes plans once. The same
holds for `@torch.compile` over `@stx.compute`; see
[frameworks and backends](guide/frameworks-and-backends.md).

## See what it did

A function decorated with `@stx.compute` can show its plan without running it, and so
can `stx.plan(queries)` for queries built directly.
`.explain(...)` prints the rule chosen for each query and marks the work that queries
share; `.cost(...)` gives the work of each stage, counted from the shapes:

```python
import jax.numpy as jnp
import numpy as np

import structax as stx


@stx.compute
def gaussian_terms(K, y):
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


rng = np.random.default_rng(0)
n = 2_000
K = stx.diag(rng.uniform(1, 2, n), stx.positive_definite) + stx.low_rank(
    rng.standard_normal((n, 10))
)
y = jnp.ones(n)
explanation = gaussian_terms.explain(K, y)
print(*[line for line in explanation.splitlines() if "shared by" in line], sep="\n")
print(gaussian_terms.cost(K, y))
```

```text
          cholesky  (intermediate of K)  [shared by solve(K, y), logdet(K), diagonal(inv(K))]
            materialize_dense  (intermediate of K)  [shared by solve(K, y), logdet(K), diagonal(inv(K))]
stage            |  flops | stored entries | depth
factor           | 242839 |          38613 |    26
solve(K, y)      |  48624 |          10369 |    29
logdet(K)        |  10074 |           4063 |    34
diagonal(inv(K)) | 452000 |          74000 |    10
checks           | 144054 |          30066 |    59
```

One Cholesky factorization of the 10 × 10 core serves the solve, the log determinant
and the precision diagonal. A dense Cholesky factorization of $K$ alone would take
$n^3 / 3 \approx 2.7 \times 10^9$ flops. Most of the `checks` stage is the residual check
of the solve, which the default `verify_residuals=True` enables and
[results and failures](guide/results-and-failures.md#what-a-solve-checks) defines.
`.diagram(...)` draws the program as a graph of kernels, and `.program(...)` prints it
as SSA text, one kernel instruction per line, with the check instructions omitted;
`gaussian_terms.plan(K, y).program(show_checks=True)` includes them.
[Planning and limits](guide/planning-and-limits.md#the-program-as-text) shows an
example and states the scope of this experimental display, and
[how it works](concepts/how-it-works.md) explains how the plan is chosen.

## When there is no cheap plan

By default a plan may form no matrix with more entries than the largest input array or
the longest vector dimension of the query; requesting a dense result also allows space
for that result.
When no plan fits, Structax refuses before running anything and lists what would work.
A sparse matrix with no promises can be applied, but not factored without forming it:

```python
import jax.numpy as jnp
import numpy as np

import structax as stx

m = 20
T = 2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)
L = np.kron(T, np.eye(m)) + np.kron(np.eye(m), T)  # a 400 × 400 grid Laplacian
rows, cols = np.nonzero(L)
A = stx.sparse(L[rows, cols], rows, cols, L.shape)
try:
    stx.plan(stx.inv(A) @ jnp.ones(m * m), names={A: "A"})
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

The planner has tried each listed option. It does not switch to an iterative method,
add jitter or form the matrix unless the call requests it.
[Planning and limits](guide/planning-and-limits.md) follows the fourth option.

## Statuses of failed answers

`stx.compute` returns NaN for a floating-point answer that fails its checks. `stx.results`
returns each value with a status that says why it failed, and `errors="raise"` raises
`stx.NumericalError` instead. Here the promise of a positive definite diagonal is
false, and the factorization that would rely on it detects that:

```python
import jax.numpy as jnp
import numpy as np

import structax as stx

rng = np.random.default_rng(0)
n = 2_000
U = jnp.asarray(rng.standard_normal((n, 10)))
K = stx.diag(-jnp.ones(n), stx.positive_definite) + stx.low_rank(U)  # a false promise
queries = stx.inv(K) @ jnp.ones(n), stx.logdet(K)

print([answer.status_name for answer in stx.results(queries)])
try:
    stx.compute(queries, errors="raise")
except stx.NumericalError as error:
    print(error.status.name)
```

```text
['VIOLATED', 'VIOLATED']
VIOLATED
```

[Results and failures](guide/results-and-failures.md) lists the statuses and how to
handle each one, including inside `jax.jit`.

## Starting from a dense array

Structax does not find structure in a dense array; you write it. If you already have an
array, `stx.api.suggest_structure` inspects its entries and suggests builders and promises
for you to check before you use them.

```python
import numpy as np

import structax as stx

n = 6
T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
print(stx.api.suggest_structure(T))
```

```text
StructureSuggestion(shape=(6, 6), dtype=float64, density=44.4%, bandwidth=(1, 1))
Observed: symmetric, hermitian, positive_definite
Suggestions (check before promising):
  stx.toeplitz(..., stx.positive_definite)
  stx.banded(..., ..., stx.positive_definite)
  stx.dense(..., stx.positive_definite)
```

## Next

- [Examples](examples/index.md): worked problems, from Gaussian processes to PDEs, with
  JAX, Flax, Equinox and PyTorch.
- [Guides](guide/operators-and-queries.md): operators and queries, tensor networks,
  limits, derivatives, and the other libraries.
- [How it works](concepts/how-it-works.md): how a plan is chosen, from the expression
  to the program that runs.
