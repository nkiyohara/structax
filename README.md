<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/assets/logo-dark.svg">
  <img alt="Structax" height="56" src="https://nkiyohara.github.io/structax/latest/assets/logo-light.svg">
</picture>

[![CI](https://github.com/nkiyohara/structax/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nkiyohara/structax/actions/workflows/ci.yml)
[![Docs](https://github.com/nkiyohara/structax/actions/workflows/docs.yml/badge.svg?branch=main)](https://nkiyohara.github.io/structax/)
[![PyPI](https://img.shields.io/pypi/v/structax)](https://pypi.org/project/structax/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-257de0)](https://pypi.org/project/structax/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-257de0)](https://github.com/nkiyohara/structax/blob/main/LICENSE)

[Documentation](https://nkiyohara.github.io/structax/) ·
[Get started](https://nkiyohara.github.io/structax/latest/getting-started/) ·
[Examples](https://nkiyohara.github.io/structax/latest/examples/) ·
[API reference](https://nkiyohara.github.io/structax/latest/reference/)

</div>

Structax computes solves, log determinants, diagonals of inverses, samples and their
derivatives for structured linear operators in JAX, PyTorch, and NumPy. An operator is
built from diagonal, low-rank, Kronecker, banded, block-tridiagonal, sparse, Toeplitz,
hierarchical, state-space and tensor-network parts, and from sums, products, blocks and
inverses of these. A planner chooses the algorithm from that structure. For
K = diag(d) + U Uᵀ with U of size n × k, a solve, log det K and diag(K⁻¹) together take
O(n k² + k³) operations and O(n k) storage. A dense Cholesky factorization takes O(n³)
operations and O(n²) storage.

Under `jax.jit` or `torch.compile` the plan is made while the function is traced. Later
calls with arrays of the same shapes and dtypes run the compiled program, which contains
the factorizations, the evaluation of each query and the run-time checks. By default a
plan forms no matrix with more entries than the largest input array. A query that has
no plan within the limits raises `stx.PlanningError` before any computation, and the
error lists options that fit.

```sh
pip install structax
# For NVIDIA GPUs, install CUDA-enabled JAX alongside Structax:
pip install "jax[cuda12]" structax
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

The 100,000 × 100,000 matrix is not formed. During `jax.jit` tracing, Structax plans
the Woodbury identity, the matrix determinant lemma and `diag(K⁻¹)` around one
20 × 20 Cholesky factor, which the three outputs and `jax.grad` share. With the default
`verify_residuals=True`, the solve is checked by applying K as written to the returned
solution, as described under [Correctness](#correctness).

A different structure for K, written in the function or passed in as a structured
operator, gives a different plan for the same three queries. The
[Structures](#structures) table lists the plans for the main builders. The same
decorators work under `torch.compile` for PyTorch tensors, and `@stx.compute` without
`jax.jit` runs eagerly on NumPy arrays.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/plan-dark.svg">
  <img alt="Two queries on one expression, the rule chosen for each, and the work they share" src="https://nkiyohara.github.io/structax/latest/figures/plan-light.svg">
</picture>

## Performance

Measured with Structax 0.2.0 (commit `dacbd63`) on one NVIDIA RTX 6000 Ada (48 GB),
JAX with CUDA, in float64. Each time is the median of 15 calls after compilation, with
the residual checks of that version enabled. Version 0.4 adds work to the residual
checks, and these times have not been remeasured.

| Problem | Size | Structax | Baseline |
|---|---|---|---|
| Diagonal + rank-50 solve and log determinant | n = 1,000,000 | 36 ms | Dense JAX: out of memory, the matrix needs 8 TB |
| Sum of two Kronecker products, solve and log determinant | n = 16,384 | 11 ms | Dense JAX: 1,351 ms |
| 2D five-point Laplacian solve, by sine transforms | n = 1,000,000 | 3.5 ms | Matrix-free CG: 141 ms |
| Kalman filter, 4 states, `parallel=True` | T = 32,768 | 9.0 ms | Sequential scan: 3,891 ms |

The figure below was generated for Structax 0.1.0 by
`uv run python -m benchmarks.scaling`. It shows the solve and log determinant of a
diagonal plus rank-50 matrix on one CPU core in float64, as the median of five calls
after compilation (two for dense JAX).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/scaling-dark.svg">
  <img alt="Time per call against matrix size for Structax and dense JAX" src="https://nkiyohara.github.io/structax/latest/figures/scaling-light.svg">
</picture>

## Scope

Structax is intended for matrices too large to form densely whose structure is known,
for computing several quantities of one matrix (solves, log determinants, variances,
draws), and for differentiating through them. For a small or unstructured dense matrix,
or a single solve, `jnp.linalg` or `numpy.linalg` is usually sufficient.

Structax does not detect structure in a dense array. `stx.suggest_structure` inspects
an existing array and suggests builders and promises to check.

## Structures

| Expression | Plan | Example |
|---|---|---|
| `diag(d) + low_rank(U)` | Woodbury and the determinant lemma on one small Cholesky factor | [Get started](https://nkiyohara.github.io/structax/latest/getting-started/) |
| `kron(A, B) + low_rank(u)` | Woodbury around a Kronecker product, factoring only the factors and the core | [Gaussian processes](https://nkiyohara.github.io/structax/latest/examples/gaussian-processes/) |
| `structures.block_tridiagonal(diagonal, lower)` | One block Cholesky factorization for the mean, variances, log determinant and a draw | [Kalman smoothing](https://nkiyohara.github.io/structax/latest/examples/kalman-smoothing/) |
| `einsum("ij,kl->ik\|jl", A, B)` and other contractions | The plans of the corresponding structured builders, through one e-graph | [Tensors and networks](https://nkiyohara.github.io/structax/latest/guide/tensors-and-networks/) |
| `sparsity.static_sparse(...)`, `toeplitz(c)`, `structures.hodlr(...)` | Sparse Cholesky, superfast Toeplitz and hierarchical factorizations | [Operators and queries](https://nkiyohara.github.io/structax/latest/guide/operators-and-queries/) |
| `state_space.lti_state_space(...)`, `structures.tensor_train(cores)` | Scans and FFTs for state-space layers, and core-by-core tensor-train products | [State-space layers](https://nkiyohara.github.io/structax/latest/examples/state-space-layers/) |

Sums, products, Kronecker products, blocks and inverses of operators are operators. The
[operators guide](https://nkiyohara.github.io/structax/latest/guide/operators-and-queries/)
lists the builders and queries.

## Supported libraries

| Library | Support | Tested |
|---|---|---|
| JAX | The main backend | `jit`, `vmap`, `jvp`, `grad`; float32, float64, complex64, complex128 |
| Flax NNX, Flax Linen, Equinox | Parameter coordinates, Jacobians and Hessians of models as operators | `nnx.jit`, `nnx.value_and_grad`, `jax.jit` over Linen `apply`, `eqx.filter_jit` |
| PyTorch | Tensors, modules and sparse tensors, with derivatives through `torch.autograd` | Eager, autograd, `torch.func.jvp`, `torch.compile` over `@stx.compute` and `Plan.compile()` |
| NumPy / SciPy | An eager NumPy backend, and SciPy sparse matrices in and out | Eager |
| Lineax | Lineax operators in and out, so a Lineax solver can use a Structax plan | `jax.grad` |

CI runs the tests for each backend on CPU. CUDA has been tested on GPU for JAX and
PyTorch. JAX has no CUDA lowering for `schur` and `hessenberg`, so matrix functions of
non-Hermitian operators and Bartels–Stewart Sylvester and Lyapunov solves run on CPU
under JAX. TPU is untested. Integrations are installed as extras, as in
`pip install "structax[torch]"`. The extras are `torch`, `flax`, `equinox` and `lineax`.
See [frameworks and backends](https://nkiyohara.github.io/structax/latest/guide/frameworks-and-backends/).

## Domains

| Package | Contents |
|---|---|
| [`stx.distributions`](https://nkiyohara.github.io/structax/latest/guide/distributions/) | Gaussian and Student-t laws on structured covariances or precisions: densities, draws, conditioning, marginals, KL divergences and Bures–Wasserstein distances |
| [`stx.state_space`](https://nkiyohara.github.io/structax/latest/guide/state-space-and-control/) | Linear-Gaussian state-space models: filtering by a sequential or parallel scan, smoothing, bridges, likelihoods and draws |
| [`stx.riccati`](https://nkiyohara.github.io/structax/latest/guide/state-space-and-control/) | Algebraic Riccati equations, Lyapunov factors and finite-horizon LQR |
| [`stx.curvature`](https://nkiyohara.github.io/structax/latest/guide/curvature/) | K-FAC, EK-FAC, Gauss–Newton, Fisher and BFGS curvature as structured operators |
| [`stx.implicit`](https://nkiyohara.github.io/structax/latest/guide/derivatives/) | Roots, minima and fixed points, differentiated by the implicit function theorem |

## Correctness

### Plans

A plan is assembled from rules. A rule states one identity or algorithm, such as
`(A ⊗ B)⁻¹ = A⁻¹ ⊗ B⁻¹`, Woodbury's identity or a Cholesky factorization, together with
the checks it needs. Before anything runs, `plan.explain()` prints the selected rules,
`plan.cost()` the operation and storage counts of each stage, `plan.diagram()` draws the
program as a graph of kernels, and `plan.program()` prints it as SSA text. The SSA text
omits the check instructions unless `checks="full"` is given, and `.save(path)` writes
it to a file. It is an experimental display: it has no parser, and a hash of it is not
a verification fingerprint. The planner does not add jitter, truncate or switch to an
iterative or randomized method unless the expression or the chosen method asks for it.

### Statuses and residual checks

Each result has a status. `stx.compute` returns a floating-point value whose status is
not `OK` as NaN, and `errors="raise"` raises `stx.NumericalError` instead.
`stx.results` returns each value with its status and diagnostics. Properties such as
`stx.positive_definite` are promises made by the caller. A false promise is reported as
`VIOLATED` when a step of the plan checks it, for example a Cholesky factorization, and
`plan.relied_on` lists the promises used without a check.

With the default `verify_residuals=True`, a direct square solve applies K as written to
the returned x and computes for each column

```text
η = ‖b − K x‖₂ / (M ‖x‖₂ + ‖b‖₂),    0 ≤ M ≤ ‖K‖₂.
```

M is a lower bound on the 2-norm obtained from the structure. For a stored p × q block
A it is the larger of the largest entry magnitude and ‖A‖_F / √min(p, q). Direct sums
take the largest block bound, and Kronecker products multiply the factor bounds. Since M
does not exceed ‖K‖₂, η is an upper estimate of the joint normwise backward error in K
and b. When no lower bound is available, ‖K x‖₂ replaces M ‖x‖₂. The residual condition

```text
η ≤ τ(n) = 8nε / (1 + 8n√ε),
```

where n is the larger dimension of K and ε is the machine epsilon of the returned dtype,
is necessary for `OK` but not sufficient. A column is `OK` only when it also passes the
factorization checks and promise checks of the plan and its value is finite. For
example, `stx.diag(jnp.array([-1.0, 2.0]), stx.positive_definite)` gives a solve with
zero backward error whose status is `VIOLATED`. τ does not decrease as n grows. It is
close to 8nε when 8n√ε is small and approaches √ε for large n. The test accepts or
rejects the measured residual. It does not bound the forward error of an
ill-conditioned system. With `verify_residuals=False` the residual checks are skipped,
and `OK` reports the factorization checks, detected promise violations and finiteness.
An iterative method is held to its own stopping tolerance.

### Memory and derivatives

By default a plan forms no matrix with more entries than the largest input array. A
plan over the limits in `stx.Limits` (formed entries, stored entries or flops) is
refused before it runs, with the options that would fit. Derivatives are taken of the
quantity each query names: the derivative of a solve is another solve with the same
factors. No factorization or iteration is differentiated, except the square-root
factor chosen for a sample.

### Lean 4

Of the 1066 default rules, 1059 cite a Lean 4 theorem. Of these, 1051 cite one of
the 843 theorems in `lean/`, and 8 cite Mathlib directly. The other 7 rules propose
numerical preconditioners and cite no theorem. A citation can be a conditional lemma,
including one that assumes a transformation preserves a property. The counts measure
references only and do not establish that a selected program is correct. The library
in `lean/` contains no `sorry` and declares no axioms of its own, and CI checks both.
`interop.lean.prove(plan, root)` exports Lean source and lists open obligations.
Checking the source requires a separate Lean run.

The checked-execution interfaces below are experimental, as are the IR and the
evidence format. They require a built Lean project. Ordinary planning and execution do
not require Lean.

| Request | What it checks | Scope in v0.4.0 |
|---|---|---|
| `lean.check(plan, ...)` | The frozen program of an existing plan against its query, requiring an error bound unless `require="exact"` | Every row below |
| `lean.plan(query, ...)` | Candidates in cost order, and the selected frozen program on request | Real NumPy diagonal solves with matrix right-hand sides, diagonal products, and a tensor contraction with a structured solve of it. One solve with a positive diagonal plus `low_rank(U)`, with both sides of its error. With `require="exact"`, also the Woodbury queries and Kronecker pencils below |
| `lean.CheckedActions(plan, ...)` | The selected dense actions against the original queries | Supported NumPy actions, including shared intermediate values |
| `lean.CheckedWoodburySolve`, `lean.CheckedWoodburyPair` | A pivoted solve, or a solve and log determinant sharing one factorization, under explicit kernel equations | Real NumPy diagonal bases with supported low-rank updates |
| `lean.CheckedBlockSolve` | A block solve whose five substitutions share two factorizations, under explicit kernel equations | Real NumPy 2 × 2 blocks of plain dense matrices |
| `lean.check(plan)` alone | One contraction shared by two outputs, returned and also solved with a block diagonal matrix, with an error bound for each | Real NumPy products with a Kronecker product of two dense factors; one diagonal and one dense block |
| `lean.check(plan, require="exact")` alone | The reshapes, axis exchanges and one-axis products of a sum of two Kronecker products against the original sum | NumPy products with dense factors; real solves with a definite and a symmetric factor on each axis, under explicit kernel equations |
| `lean.check(plan)` and `lean.plan(query)` alone | Both sides of each column's error, from a shifted factor and the original residual in integer arithmetic, with no exact agreement | Real NumPy solves with a dense or banded positive definite matrix, up to a fixed size |

An explicit verification request fails unless every requested output meets every
requested condition, and it does not fall back to ordinary execution. The proofs cover
the forward computation only. The Lean CI job records one row per requested output and
verification path in `verification.json` and `verification.md`, produced and replayed
by `scripts/verification_evidence.py`. For the two reference Woodbury pairs, the
dedicated checker accepts both outputs of each pair. The generic exporter emits no
complete certificate for either pair. `lean.plan` selects a program for such a pair
only under `require="exact"`, since no error bound is proved for them.

The [contracts](https://nkiyohara.github.io/structax/latest/concepts/contracts/) state
these guarantees precisely, and
[Lean proofs](https://nkiyohara.github.io/structax/latest/concepts/lean-proofs/) states
what is proved and what is not.

## Related work

- [Lineax](https://github.com/patrick-kidger/lineax): Jason Rader, Terry Lyons and
  Patrick Kidger, *Lineax: unified linear solves and linear least-squares in JAX and
  Equinox*, 2023. [arXiv:2311.17283](https://arxiv.org/abs/2311.17283). Promises and
  statuses in Structax follow it.
- [CoLA](https://github.com/wilson-labs/cola): Andres Potapczynski, Marc Finzi, Geoff
  Pleiss and Andrew Gordon Wilson, *CoLA: Exploiting Compositional Structure for
  Automatic and Efficient Numerical Linear Algebra*, NeurIPS 2023.
  [arXiv:2309.03060](https://arxiv.org/abs/2309.03060)
- [GPyTorch](https://gpytorch.ai): Jacob Gardner, Geoff Pleiss, David Bindel, Kilian
  Weinberger and Andrew Gordon Wilson, *GPyTorch: Blackbox Matrix-Matrix Gaussian Process
  Inference with GPU Acceleration*, NeurIPS 2018.
  [arXiv:1809.11165](https://arxiv.org/abs/1809.11165)
- [Linnea](https://github.com/HPAC/linnea): Henrik Barthels, Christos Psarras and Paolo
  Bientinesi, *Linnea: Automatic Generation of Efficient Linear Algebra Programs*, ACM
  TOMS 2021. [doi:10.1145/3446632](https://doi.org/10.1145/3446632)

Rules that implement a published method cite it, and `plan.explain()` prints the
sources of the rules in a plan.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/nkiyohara/structax/blob/main/CONTRIBUTING.md).

## License

Apache-2.0.
