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

## Write the matrix you mean

Put the matrix structure and the quantities you need inside `@stx.compute`. Regular
arrays go in, regular arrays come out, and every `stx.*` expression stays inside one
traced boundary:

```python
import jax
import structax as stx

jax.config.update("jax_enable_x64", True)


@jax.jit
@stx.compute
def gp_terms(d, U, y):
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)  # diag(d) + U Uᵀ
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


n = 100_000  # dense K would take 80 GB
key = jax.random.key(0)
d = jax.random.uniform(key, (n,), minval=1.0, maxval=2.0)
U = jax.random.normal(jax.random.fold_in(key, 1), (n, 20))
y = jax.random.normal(jax.random.fold_in(key, 2), (n,))

alpha, logdet, variances = gp_terms(d, U, y)
print(f"n = {n:,}  yᵀK⁻¹y = {float(y @ alpha):.2f}  log|K| = {float(logdet):.2f}")


def nll(d, U):
    alpha, logdet, _ = gp_terms(d, U, y)
    return 0.5 * (y @ alpha + logdet)


grad_d, grad_U = jax.grad(nll, argnums=(0, 1))(d, U)
print("grad shapes:", grad_d.shape, grad_U.shape)
```

```text
n = 100,000  yᵀK⁻¹y = 69464.82  log|K| = 38688.98
grad shapes: (100000,) (100000, 20)
```

The 100,000 × 100,000 matrix is never formed. During `jax.jit` tracing, Structax plans
the Woodbury identity, the matrix determinant lemma and $\operatorname{diag}(K^{-1})$
around a single 20 × 20 Cholesky factor, shared across all three outputs and reused by
`jax.grad`. Every solve is checked against $K$ as written.

Change `K = ...` inside `@stx.compute` — or pass a structured operator `K` when one
function serves several structures — and Structax re-plans automatically:

| Structure | By hand | With Structax |
|---|---|---|
| `diag(d) + low_rank(U)` | Woodbury, determinant lemma, separate $\operatorname{diag}(K^{-1})$ | One `@stx.compute` function |
| `kron(A, B)` | Eigendecompositions per factor, diagonals in the Kronecker basis | Swap `K = ...` |
| `structures.block_tridiagonal(...)` | Block Cholesky and selected-inversion recurrence | Swap `K = ...` |
| `jax.grad` | Hand-derived reverse rules per structure | `jax.grad` reuses the factors |
| A failure | NaN, or a plausible wrong number | `stx.results` reports the status |

Later calls with new arrays run only the compiled program; see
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
    models and Riccati equations, adapters for Flax, Equinox, SciPy and Lineax,
    and optional Lean 4 verification for supported plans.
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
