# ![](assets/icon-light.svg#only-light){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" }![](assets/icon-dark.svg#only-dark){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" } Structax

Structax plans and executes solves, log determinants, diagonals of inverses, samples and
exact derivatives for structured linear operators in JAX, PyTorch and NumPy. Operators
compose from diagonal, low-rank, Kronecker, banded, block-tridiagonal, sparse, Toeplitz,
hierarchical, state-space and tensor-network parts, and from sums, products, blocks and
inverses of these. A planner chooses shared factorizations and query-level derivatives
from that structure at trace time under `jax.jit` or `torch.compile`. For
$K = \operatorname{diag}(d) + U U^{\mathsf T}$ with $U$ of size $n \times k$, a solve,
$\log\det K$ and $\operatorname{diag}(K^{-1})$ together take $O(n k^2 + k^3)$ operations
and $O(n k)$ storage rather than dense $O(n^3)$ / $O(n^2)$.

By default a plan forms no matrix with more entries than the largest input array or the
longest vector dimension of the query; requesting a dense result also allows space for
that result. A query with no plan within the limits raises `stx.PlanningError` before
any computation and lists options that fit.

```sh
pip install structax
```

Structax is in pre-1.0 development. APIs may change between minor versions.

## Example

The operator and queries live inside `@stx.compute`, which takes and returns ordinary
arrays:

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

The $100{,}000 \times 100{,}000$ matrix is never formed. During `jax.jit` tracing,
Structax plans Woodbury, the matrix determinant lemma and $\operatorname{diag}(K^{-1})$
around one $20 \times 20$ Cholesky factor shared by all three outputs and `jax.grad`.
With the default `verify_residuals=True`, the solve is checked by applying $K$ as
written, as defined in
[residual checks](guide/results-and-failures.md#what-a-solve-checks). The diagram below
illustrates how a solve and a log determinant share that core factorization.

![Solve and log determinant sharing one core factorization](figures/plan-light.svg#only-light)
![Solve and log determinant sharing one core factorization](figures/plan-dark.svg#only-dark)

Use [`stx.certify`](reference/certification.md) to check a returned solve or
action with exact dyadic or vectorized floating-point bounds.

A different structure for $K$ gives a different plan for the same queries;
[Get started](getting-started.md#swap-the-structure) shows a Kronecker product and a
block-tridiagonal matrix. Plans can be inspected before execution with `plan.explain()`,
`plan.cost()`, `plan.diagram()` and `plan.program()`, as described in
[planning and limits](guide/planning-and-limits.md#the-program-as-text). The same
decorators work under `torch.compile` for PyTorch tensors, as
[frameworks and backends](guide/frameworks-and-backends.md) shows.

## Performance

On one CPU core, a diagonal plus rank-50 solve and log determinant took 1.4 s at
$n = 1{,}000{,}000$, compared with 22 s for dense JAX at $n = 16{,}000$ (Structax 0.1.0,
float64, post-compilation median of five calls, two for dense JAX;
`uv run python -m benchmarks.scaling`).

![Time per call against matrix size for Structax and dense JAX](figures/scaling-light.svg#only-light)
![Time per call against matrix size for Structax and dense JAX](figures/scaling-dark.svg#only-dark)

Warm timings below were measured on an NVIDIA GeForce RTX 3090 (24 GB) under
`jax.jit` (JAX 0.12.1 CUDA 12, float64, checkout `783f5729`, Structax 0.6.0, default
`verify_residuals=True`): median of five fresh process medians (15 warm calls each).
JAX LOC gives Structax / hand-written baseline.

| Workload | Structax default (ms) | Same method by hand (ms) | General alternative (ms) | JAX LOC |
|---|---:|---:|---:|---:|
| Kronecker product + noise + rank 16, order 16,384 | 13.101 | 12.985 (Woodbury) | 25.645 (PCG + SLQ) | 3 / 12 |
| Kronecker sum, order 16,384 | 12.382 | 12.325 (Two eigh) | not timed | 2 / 6 |
| Four-state Kalman filter (means, covs, log-lik), 16,384 steps | 11.994 | 3.420 (Parallel scan) | 507.880 (Sequential scan) | 3 / 39 |
| Online Gaussian, 128 updates in 256 dimensions | 12.533 | 5.034 (Potter update) | 46.935 (Full rebuild) | 6 / 11 |
| Diagonal + rank-20 GP NLL + `jax.grad`, order 100,000 | 3.922 | 2.085 (Woodbury + AD) | OOM (80 GB dense) | 9 / 11 |

On the two Kronecker workloads, Structax took 0.5–0.9% longer than hand-written exact
implementations with default residual checks (`verify_residuals=True`), and 2.2–2.3%
longer with `verify_residuals=False` (within process variation on the shared server,
while the hand-written baselines omit residual checks, status tracking and custom AD).
Against general alternatives, Structax was 2.0× faster than PCG + SLQ on the Kronecker
product with an exact log determinant (vs 0.0394% SLQ error), 42.3× faster than a
sequential scan on the full-output Kalman filter, and 3.7× faster than full rebuild on
online updates. On the order-100,000 diagonal plus rank-20 GP log-likelihood and
gradient, where a dense float64 matrix would take 80 GB, Structax ran in 3.922 ms
default (3.623 ms with `verify_residuals=False`, 274 MiB peak) vs 2.085 ms for an
unchecked hand-written Woodbury + AD baseline.

Hand-written unchecked code remained faster on warm parallel filter calls (11.994 ms
checked / 8.749 ms unchecked vs 3.420 ms for a 39-line full-output associative scan,
because Structax retains per-step solve, status and symmetry checks inside the blocked
scan) and on warm online Gaussian updates (12.533 ms checked / 12.542 ms unchecked vs
5.034 ms, ~2.5× due to launch-bound per-step checks and `lax.cond` overhead).

Median default first-call latency (tracing, planning, compilation, initialization and
first run) was 1.5–4.3 s on the four other workloads and 4.7 s on the 16,384-step
filter (2.3 s with `verify_residuals=False`, down ~28.7× from 133.7 s in 0.5.0 and
faster to compile than the 5.6 s hand-written parallel baseline). On CPU PyTorch
2.15/2.16, `torch.compile(fullgraph=True, backend="inductor")` runs 73×–85× faster
than baseline eager on `OnlineGaussian` and `LinearGaussianStateSpace.filter`; because
PyTorch >= 2.15 CUDA wheels require CUDA 13.2 and this RTX 3090 host runs driver 535
(CUDA 12.2), the guide reports legacy eager PyTorch 2.14.1+cu126 separately. See
[RTX 3090 benchmarks](guide/frameworks-and-backends.md#rtx-3090-benchmarks)
for the full JAX and PyTorch tables, checked vs unchecked ratios, peak memory, and
reproduction commands.

## Scope

Structax is intended for matrices too large to form densely whose structure is known,
for computing several quantities of one matrix (solves, log determinants, variances,
draws), and for differentiating through them. For a small or unstructured dense matrix,
or a single solve, `jnp.linalg` or `numpy.linalg` is usually sufficient.

Structax does not detect structure in a dense array.
[`stx.api.suggest_structure`](getting-started.md#starting-from-a-dense-array) inspects an
existing array and suggests builders and promises to check.

## Documentation

- [Get started](getting-started.md): the terms of a Gaussian likelihood for three
  structured covariance matrices, their derivatives, and the plan Structax chose.
- [Examples](examples/index.md): Gaussian processes, Kalman smoothing, PDEs, graphs and
  second-order training.
- [Operators and queries](guide/operators-and-queries.md) and
  [tensors and networks](guide/tensors-and-networks.md): the builders, queries and
  contractions.
- [Planning and limits](guide/planning-and-limits.md): `plan.explain()`,
  `plan.cost()`, `plan.diagram()`, `plan.program()` and the limits on formed matrices
  and work.
- [Derivatives](guide/derivatives.md) and
  [results and failures](guide/results-and-failures.md): derivative plans, statuses and
  the residual checks.
- [Distributions](guide/distributions.md) and
  [state space and control](guide/state-space-and-control.md): Gaussian and Student-t
  models, state-space models and Riccati equations.
- [Contracts](concepts/contracts.md), [how it works](concepts/how-it-works.md) and
  [Lean proofs](concepts/lean-proofs.md): the guarantees, the planner, and the
  experimental Lean 4 verification of supported programs.
- [API reference](reference/index.md): the public names, page by page.
- [llms.txt](llms.txt): a plain-text summary of this version for coding agents.
