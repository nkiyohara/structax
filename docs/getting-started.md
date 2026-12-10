# Get started

This page writes a Gaussian model once, runs it on three structured covariance
matrices, differentiates it, and reads what Structax did. It takes about fifteen
minutes.

## Install

Structax needs Python 3.11 or later and JAX.

```sh
pip install structax
```

On an NVIDIA GPU, install a CUDA-enabled JAX build alongside Structax. Structax depends
only on `jax`, so an existing GPU or TPU installation is never overwritten:

```sh
pip install "jax[cuda12]" structax
```

Optional integrations are extras: `structax[torch]` for PyTorch, and `structax[flax]`,
`structax[equinox]` and `structax[lineax]` for those JAX libraries. Every example here
enables 64-bit JAX, which float64 and complex128 inputs need.

## Write the model once

A Gaussian model $y \sim \mathcal N(0, K)$ needs $K^{-1} y$ and $\log\det K$ for its
likelihood, and $\operatorname{diag}(K^{-1})$ for its posterior variances. Write them as
you would on paper. `stx.inv(K)` is an expression, not a computed inverse: `K_inv @ y`
asks for a solve, and `stx.diagonal(K_inv)` for the diagonal of the inverse.
`@stx.compute` plans the three queries together and returns their values.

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
    alpha, logdet, variances = gaussian_terms(K, y)
    return 0.5 * (y @ alpha + logdet + y.size * np.log(2 * np.pi)), variances


rng = np.random.default_rng(0)
n = 1_000
d, U = rng.uniform(1, 2, n), rng.standard_normal((n, 10))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)  # diag(d) + U Uᵀ
y = jnp.asarray(rng.standard_normal(n))

value, variances = negative_log_likelihood(K, y)
print(f"{value:.6f}", variances.shape)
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
    np.testing.assert_allclose(variances, np.diag(np.linalg.inv(dense)), rtol=1e-9)
    ```

`stx.positive_definite` is a promise: Structax takes it on trust, uses it to choose
algorithms, and reports a false one when the plan's work checks it. The 1,000 × 1,000
matrix is never formed. The plan applies the Woodbury identity and the matrix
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
    alpha, logdet, variances = gaussian_terms(K, y)
    return 0.5 * (y @ alpha + logdet + y.size * np.log(2 * np.pi)), variances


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
    "block tridiagonal": stx.structures.block_tridiagonal(
        diagonal, lower, None, stx.positive_definite
    ),
}
for name, K in structures.items():
    y = jnp.asarray(rng.standard_normal(K.shape[0]))
    value, variances = negative_log_likelihood(K, y)
    print(f"{name:18} {K.shape[0]:>5}  {value:.6f}")
```

```text
kron                2000  3364.017417
block tridiagonal   2000  3930.244130
```

For the Kronecker product $A \otimes B$, the plan factors the 40 × 40 and 50 × 50
factors and never the 2,000 × 2,000 product. For the block-tridiagonal matrix, it runs
one block Cholesky factorization and reads the variances by selected inversion. The
[operators guide](guide/operators-and-queries.md) lists every structure, and
[tensors and networks](guide/tensors-and-networks.md) shows how to write your own as a
contraction.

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
def gaussian_terms(K, y):
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K)


rng = np.random.default_rng(0)
n = 1_000
U = jnp.asarray(rng.standard_normal((n, 10)))
y = jnp.asarray(rng.standard_normal(n))


def negative_log_likelihood(log_noise):
    K = stx.positive_scalar(jnp.exp(log_noise)) * stx.identity(n) + stx.low_rank(U)
    alpha, logdet = gaussian_terms(K, y)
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

A plan depends only on the structure of the queries and the promises, never on the
numbers. Under `jax.jit`, Structax plans while JAX traces the function, and later calls
with new numbers run only the compiled program. `stx.record_plans()` counts the plans
made inside its block:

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
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


rng = np.random.default_rng(0)
n = 2_000
with stx.record_plans() as recording:
    for step in range(10):
        d = jnp.asarray(rng.uniform(1, 2, n))
        U = jnp.asarray(rng.standard_normal((n, 10)))
        K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
        alpha, logdet, variances = gaussian_terms(K, jnp.ones(n))
print(len(recording.plans), "plan for 10 calls")
```

```text
1 plan for 10 calls
```

The compiled program contains the factorizations and nothing else, so a training loop
pays for planning once. The same holds for `@torch.compile` over `@stx.compute`; see
[frameworks and backends](guide/frameworks-and-backends.md).

## See what it did

A function decorated with `@stx.compute` can show its plan without running it.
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
factor           | 240839 |          36612 |    25
solve(K, y)      |  48624 |          10370 |    29
logdet(K)        |  10074 |           4063 |    34
diagonal(inv(K)) | 452000 |          74000 |    10
checks           | 164084 |          64115 |   112
```

One Cholesky factorization of the 10 × 10 core serves the solve, the log determinant
and the variances. A dense Cholesky factorization of $K$ alone would take
$n^3 / 3 \approx 2.7 \times 10^9$ flops. `.diagram(...)` draws the program, and
[how it works](concepts/how-it-works.md) explains how the plan is chosen.

## When there is no cheap plan

By default a plan may form no matrix larger than your largest input array. When no plan
fits, Structax refuses before running anything and lists what would work. A sparse
matrix with no promises can be applied, but not factored without forming it:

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
  options  stx.solve(A, y, method=stx.Auto())
           limits=stx.Limits(max_dense_entries=160000)
           stx.solve(A, y, method=stx.GMRES()) (also BiCGSTAB, FlexibleGMRES, BlockGMRES)
           stx.assume(A, stx.positive_definite) with method=stx.CG() (also Chebyshev, FlexibleCG, BlockCG)
           stx.assume(A, stx.hermitian) with method=stx.MINRES()
```

Each option has been tried by the planner. Structax never switches to an iterative
method, adds jitter or forms the matrix on its own; you choose.
[Planning and limits](guide/planning-and-limits.md) follows the fourth option.

## Answers that fail loudly

`stx.compute` returns values, and a failed answer is NaN, never a plausible wrong
number. `stx.results` returns each value with a status that says why it failed, and
`errors="raise"` raises instead. Here the promise of a positive definite diagonal is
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

[Results and failures](guide/results-and-failures.md) lists every status and how to
handle each one, including inside `jax.jit`.

## Starting from a dense array

Structax does not find structure in a dense array; you write it. If you already have an
array, `stx.suggest_structure` inspects its entries and suggests builders and promises
for you to check before you use them.

```python
import numpy as np

import structax as stx

n = 6
T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
print(stx.suggest_structure(T))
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

<div class="grid cards" markdown>

-   **[Examples](examples/index.md)**

    Worked problems, from Gaussian processes to PDEs, with JAX, Flax, Equinox and
    PyTorch.

-   **[Guides](guide/operators-and-queries.md)**

    Every operator and query, tensor networks, limits, derivatives, and the other
    libraries.

-   **[How it works](concepts/how-it-works.md)**

    How a plan is chosen, from the expression to the program that runs.

</div>
