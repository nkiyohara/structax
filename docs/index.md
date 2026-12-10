# ![](assets/icon-light.svg#only-light){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" }![](assets/icon-dark.svg#only-dark){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" } Structax

**Write the matrix you mean. Get its solves, log determinants, variances and gradients
at the cost its structure allows, planned once at trace time and never by a silent
dense fallback.**

- **One model, any structure.** Your likelihood code stays the same when the covariance
  changes from a diagonal plus low rank to a Kronecker product to a block-tridiagonal
  matrix; Structax chooses the algorithm for each.
- **No planning cost in the loop.** Under `jax.jit` or `torch.compile`, the plan is made
  once while the function is traced. The compiled program holds the factorizations,
  shared by every quantity you asked for, and nothing else.
- **Gradients you would otherwise derive by hand**, and answers that report a failure
  instead of returning a plausible wrong number.

Structax runs on JAX, PyTorch, and NumPy.

```sh
pip install structax
```

Structax is in pre-1.0 development: APIs may change between minor versions.

## One model, three structures

The function below asks for $K^{-1} y$, $\log\det K$ and the variances
$\operatorname{diag}(K^{-1})$ of a Gaussian model, written as you would write them on
paper. The same function then runs on three covariance matrices that would each take
tens of gigabytes to store.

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


def negative_log_likelihood(K, y):
    alpha, logdet, variances = gaussian_terms(K, y)
    return 0.5 * (y @ alpha + logdet + y.size * np.log(2 * np.pi)), variances


rng = np.random.default_rng(0)


def spd(n):
    g = rng.standard_normal((n, n))
    return stx.dense(g @ g.T / n + np.eye(n), stx.positive_definite)


n = 100_000
low_rank = stx.diag(rng.uniform(1, 2, n), stx.positive_definite) + stx.low_rank(
    rng.standard_normal((n, 20))
)  # diag(d) + U Uᵀ
kronecker = stx.kron(spd(300), spd(400))  # A ⊗ B on a 300 × 400 grid
blocks = rng.standard_normal((10_000, 4, 4))
markov = stx.structures.block_tridiagonal(
    blocks @ blocks.transpose(0, 2, 1) + 4 * np.eye(4),
    0.5 * rng.standard_normal((9_999, 4, 4)),
    None,  # upper blocks: the transposes of the lower ones
    stx.positive_definite,
)  # 10,000 time steps of a 4-dimensional state

structures = {"diag + rank 20": low_rank, "300 ⊗ 400": kronecker, "block tridiagonal": markov}
for name, K in structures.items():
    n = K.shape[0]
    y = jnp.asarray(rng.standard_normal(n))
    value, variances = negative_log_likelihood(K, y)
    print(f"{name:18} n = {n:>7,}   dense K = {8e-9 * n**2:>3.0f} GB   nll = {value:.6g}")
```

```text
diag + rank 20     n = 100,000   dense K =  80 GB   nll = 145921
300 ⊗ 400          n = 120,000   dense K = 115 GB   nll = 202735
block tridiagonal  n =  40,000   dense K =  13 GB   nll = 78582.6
```

None of the three matrices is formed. For the diagonal plus low rank, Structax applies
the Woodbury identity and the matrix determinant lemma around one 20 × 20 Cholesky
factor; for the Kronecker product, it factors the 300 × 300 and 400 × 400 factors; for
the block-tridiagonal matrix, it runs one block Cholesky and reads the variances by
selected inversion. The three answers share each factorization, and every solve is
checked against $K$ as written.

| | By hand | With Structax |
|---|---|---|
| Diagonal plus low rank | Woodbury, the determinant lemma, and a separate formula for $\operatorname{diag}(K^{-1})$ | `negative_log_likelihood(K, y)` |
| Kronecker product | An eigendecomposition per factor, and diagonals in the Kronecker basis | The same function |
| Block tridiagonal | A block Cholesky factorization and the selected-inversion recurrence | The same function |
| `jax.grad` | A derivative per structure, derived and tested by hand | `jax.grad`, which reuses the factorizations and never differentiates them |
| A failure | NaN, or a plausible wrong number | A status that says what failed |

`jax.jit` traces `gaussian_terms` once per structure, and Structax plans during the
trace. Later calls with new numbers run only the compiled program; see
[planning and limits](guide/planning-and-limits.md#planning-happens-at-trace-time).
The same decorators stack under `torch.compile` for PyTorch tensors, as
[frameworks and backends](guide/frameworks-and-backends.md) shows.

![Two queries on one expression, the rule chosen for each, and the work they share](figures/plan-light.svg#only-light)
![Two queries on one expression, the rule chosen for each, and the work they share](figures/plan-dark.svg#only-dark)

## How far it scales

On one NVIDIA RTX 6000 Ada (48 GB) in float64, after compilation, with every check
included:

| Problem | Size | Structax | Without structure |
|---|---|---|---|
| Diagonal + rank-50 solve and log determinant | $n = 10^6$ | 36 ms | Out of memory: the dense matrix needs 8 TB |
| 2D five-point Laplacian solve | $n = 10^6$ | 3.5 ms, exact, by sine transforms | 141 ms by matrix-free CG |
| Kalman filter, 4 states, `parallel=True` | $T = 32{,}768$ | 9.0 ms | 3.9 s by a sequential scan |

On one CPU core, from $n = 10^3$ to $10^6$:

![Time per call against matrix size for Structax and dense JAX](figures/scaling-light.svg#only-light)
![Time per call against matrix size for Structax and dense JAX](figures/scaling-dark.svg#only-dark)

## When it pays off

| Structax helps when | Plain `jnp.linalg` is enough when |
|---|---|
| $n$ is large enough that an $n \times n$ matrix hurts, and you know its structure | the matrix is dense and unstructured, or small |
| you need several quantities of one matrix: solves, log determinants, variances, draws | you need one solve, once |
| you differentiate through log determinants or solves | you never differentiate it |
| the structure changes between experiments | the structure is fixed and you have a tuned routine for it |
| a silent dense fallback or a NaN in a training loop is expensive | an occasional NaN is acceptable |

Structax does not find structure in a dense array; you write it.
[`stx.suggest_structure`](getting-started.md#starting-from-a-dense-array) can suggest
some for an array you already have.

## What you get

<div class="grid cards" markdown>

-   **One model, any structure**

    Diagonal, low-rank, Kronecker, banded, sparse, Toeplitz, hierarchical, state-space,
    tensor-train and tensor-network operators, and their sums, products, blocks and
    inverses. [Operators and queries](guide/operators-and-queries.md) ·
    [Tensors and networks](guide/tensors-and-networks.md)

-   **Planned once, shown first**

    `plan.explain()` prints the rules chosen, `plan.cost` their work and
    `plan.diagram()` the program, before anything runs.
    [Planning and limits](guide/planning-and-limits.md)

-   **Never a silent dense fallback**

    No matrix larger than your inputs is formed unless you allow it. A plan over your
    limits is refused, with the options that would work.
    [Contracts](concepts/contracts.md)

-   **Gradients and checked answers**

    `jax.grad`, `jax.jvp`, `jax.vmap` and `torch.autograd` get the derivative of the
    mathematics, and every answer carries a status.
    [Derivatives](guide/derivatives.md) · [Results and failures](guide/results-and-failures.md)

-   **More**

    Gaussian and Student-t models, curvature for second-order training, state-space
    models and Riccati equations, adapters for Flax, Equinox, SciPy and Lineax, and a
    Lean 4 theorem behind every rule.
    [Distributions](guide/distributions.md) ·
    [State space and control](guide/state-space-and-control.md) ·
    [Lean proofs](concepts/lean-proofs.md)

</div>

## Where to start

<div class="grid cards" markdown>

-   **[Get started](getting-started.md)**

    Write a model once, swap its structure, differentiate it, and read what Structax
    did.

-   **[Examples](examples/index.md)**

    Worked problems: Gaussian processes, Kalman smoothing, PDEs, graphs, second-order
    training.

-   **[How it works](concepts/how-it-works.md)**

    From the expression to the program that runs, in five steps.

-   **[API reference](reference/index.md)**

    Every public name, page by page.

</div>
