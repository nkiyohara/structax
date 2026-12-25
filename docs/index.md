# ![](assets/icon-light.svg#only-light){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" }![](assets/icon-dark.svg#only-dark){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" } Structax

Structax computes solves, log determinants, diagonals of inverses, samples and their
derivatives for structured linear operators in JAX, PyTorch, and NumPy. An operator is
built from diagonal, low-rank, Kronecker, banded, block-tridiagonal, sparse, Toeplitz,
hierarchical, state-space and tensor-network parts, and from sums, products, blocks and
inverses of these. A planner chooses the algorithm from that structure. For
$K = \operatorname{diag}(d) + U U^{\mathsf T}$ with $U$ of size $n \times k$, a solve,
$\log\det K$ and $\operatorname{diag}(K^{-1})$ together take $O(n k^2 + k^3)$ operations
and $O(n k)$ storage. A dense Cholesky factorization takes $O(n^3)$ operations and
$O(n^2)$ storage.

Under `jax.jit` or `torch.compile` the plan is made while the function is traced. Later
calls with arrays of the same shapes and dtypes run the compiled program, which contains
the factorizations, the evaluation of each query and the run-time checks. By default a
plan forms no matrix with more entries than the largest input array. A query that has
no plan within the limits raises `stx.PlanningError` before any computation, and the
error lists options that fit.

```sh
pip install structax
```

Structax is in pre-1.0 development. APIs may change between minor versions.

## Example

The operator and the queries go inside `@stx.compute`. The function takes and returns
ordinary arrays, and the `stx.*` expressions stay inside one traced boundary:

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

The $100{,}000 \times 100{,}000$ matrix is not formed. During `jax.jit` tracing,
Structax plans the Woodbury identity, the matrix determinant lemma and
$\operatorname{diag}(K^{-1})$ around one $20 \times 20$ Cholesky factor, which the three
outputs and `jax.grad` share. With the default `verify_residuals=True`, the solve is
checked by applying $K$ as written to the returned solution. The
[residual check](guide/results-and-failures.md#what-a-solve-checks) defines the
measured backward error and its tolerance.

A different structure for $K$, written in the function or passed in as a structured
operator, gives a different plan for the same three queries;
[Get started](getting-started.md#swap-the-structure) shows a Kronecker product and a
block-tridiagonal matrix. Later calls with new arrays run only the compiled program,
as [planning and limits](guide/planning-and-limits.md#planning-happens-at-trace-time)
describes. The same decorators work under `torch.compile` for PyTorch tensors, as
[frameworks and backends](guide/frameworks-and-backends.md) shows.

![Two queries on one expression, the rule chosen for each, and the work they share](figures/plan-light.svg#only-light)
![Two queries on one expression, the rule chosen for each, and the work they share](figures/plan-dark.svg#only-dark)

A plan can be inspected before it runs. `plan.explain()` prints the rule chosen for
each query, `plan.cost()` the work of each stage, `plan.diagram()` draws the program as
a graph of kernels, and `plan.program()` prints it as experimental, display-only SSA
text, as described in
[planning and limits](guide/planning-and-limits.md#the-program-as-text).

## Performance

On one NVIDIA GeForce RTX 3090 (24 GB), each timing gives **Structax default / Structax
with residual verification off / hand-written baseline** in milliseconds
(median of 15 synchronized warm calls, float64). LOC gives Structax / baseline.
Both Kronecker cases solve and compute a log determinant without forming the full matrix.

| Problem | Hand-written baseline | JAX CUDA (JIT) | PyTorch CUDA (eager) | JAX LOC |
|---|---|---:|---:|---:|
| Kronecker product + noise + rank 16, order 16,384 | Exact Woodbury | 15.242 / 12.056 / 13.180 | 23.897 / 20.584 / 13.097 | 3 / 12 |
| Kronecker sum, order 16,384 | Two eigendecompositions | 13.650 / 12.707 / 12.331 | 19.809 / 16.036 / 12.055 | 2 / 6 |
| Four-state Kalman filter, 16,384 steps | Parallel scan | 20.398 / 19.286 / 9.827 | 790.196 / 253.038 / 49.250 | 2 / 32 |
| Online Gaussian, 128 updates in 256 dimensions | Potter root update | 15.650 / 14.275 / 4.885 | 642.026 / 635.439 / 21.250 | 6 / 11 |

**All four hand-written baselines above beat default Structax on both backends.**
With `verify_residuals=False`, the JAX product edged ahead of Woodbury.
Both product plans beat PCG plus stochastic log determinant estimation.
Both Structax settings beat sequential scanning but lost to the hand-written parallel scan.
The default JAX filter took 131.6 seconds on its first call.
The default online update beat full rebuild on JAX (15.65 vs 60.28 ms)
and lost on eager PyTorch (642.03 vs 48.81 ms).

`verify_residuals=True` checks direct solves by applying the original operator.
Turning it off keeps factorization and convergence checks. The largest measured
speedup was 3.12× for the PyTorch filter. See [checks and speedups](guide/frameworks-and-backends.md#what-residual-verification-checks).

Driver 535.183.01 reports CUDA 12.2, so we used PyTorch 2.14.1+cu126.
Full-graph capture failed on all four calls here. On PyTorch 2.15 and 2.16
CPU, both Kronecker cases compile in one graph. The filter and online calls
[still fail](https://github.com/nkiyohara/structax/issues/220).
See the [full tables](guide/frameworks-and-backends.md#rtx-3090-benchmarks),
[Inductor command](guide/frameworks-and-backends.md#reproduce-the-measurements)
and [benchmark code](https://github.com/nkiyohara/structax/blob/main/benchmarks/gpu_strong_baselines.py).

The figure below was generated for Structax 0.1.0 by
`uv run python -m benchmarks.scaling`. It shows the solve and log determinant of a
diagonal plus rank-50 matrix on one CPU core in float64, from $n = 10^3$ to $10^6$, as
the median of five calls after compilation (two for dense JAX).

![Time per call against matrix size for Structax and dense JAX](figures/scaling-light.svg#only-light)
![Time per call against matrix size for Structax and dense JAX](figures/scaling-dark.svg#only-dark)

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
