<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/assets/logo-dark.svg">
  <img alt="Structax" height="56" src="https://nkiyohara.github.io/structax/latest/assets/logo-light.svg">
</picture>

**Structured linear algebra for JAX, planned from the structure of the problem.**

[![CI](https://github.com/nkiyohara/structax/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nkiyohara/structax/actions/workflows/ci.yml)
[![Docs](https://github.com/nkiyohara/structax/actions/workflows/docs.yml/badge.svg?branch=main)](https://nkiyohara.github.io/structax/)
[![PyPI](https://img.shields.io/pypi/v/structax)](https://pypi.org/project/structax/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-257de0)](https://pypi.org/project/structax/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-257de0)](https://github.com/nkiyohara/structax/blob/main/LICENSE)
[![Lean 4: 797/797 rules, 529 theorems](https://img.shields.io/badge/Lean%204-797%2F797%20rules%2C%20529%20theorems-257de0)](https://nkiyohara.github.io/structax/latest/concepts/lean-proofs/)

**[Documentation](https://nkiyohara.github.io/structax/)** ·
[Get started](https://nkiyohara.github.io/structax/latest/getting-started/) ·
[Examples](https://nkiyohara.github.io/structax/latest/examples/) ·
[API reference](https://nkiyohara.github.io/structax/latest/reference/)

</div>

Structax is in active pre-1.0 development. APIs may change cleanly between minor versions.


Write a matrix the way you think of it, as a diagonal plus a low-rank term, a Kronecker
product, a sparse pattern or a state-space layer, and ask for what you need: solves, log
determinants, variances, samples. Structax chooses the algorithm from the structure,
shares work between the quantities you ask for together, checks every answer, and
differentiates the mathematics rather than the factorization.

```sh
pip install structax
# For NVIDIA GPUs, install CUDA-enabled JAX alongside Structax:
pip install "jax[cuda12]" structax
```

## A first example

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, k = 100_000, 50
d = rng.uniform(1, 2, n)
U = rng.standard_normal((n, k))
y = jnp.asarray(rng.standard_normal(n))


@jax.jit
def solve_and_logdet(d, U, y):
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)  # diag(d) + U Uᵀ
    return stx.compute((stx.solve(K, y), stx.logdet(K)))


x, logdet = solve_and_logdet(d, U, y)
print(x.status_name, logdet.status_name)
```

```text
OK OK
```

<details>
<summary>The same by hand, with the Woodbury identity and the matrix determinant lemma</summary>

```python
W = U / d[:, None]
L = np.linalg.cholesky(np.eye(k) + U.T @ W)
z = np.linalg.solve(L.T, np.linalg.solve(L, W.T @ y))
np.testing.assert_allclose(x.value, y / d - W @ z, rtol=1e-10, atol=1e-12)
np.testing.assert_allclose(logdet.value, np.log(d).sum() + 2 * np.log(np.diag(L)).sum())
```

</details>

K is 100,000 × 100,000 and would take 80 GB stored densely. Structax plans once when
`jax.jit` traces `solve_and_logdet`, applies the Woodbury identity and the matrix
determinant lemma, factors one 50 × 50 matrix that both answers share, and checks the
solve against K as written. Change the expression for K, and Structax chooses different
rules while the `stx.compute` call stays the same.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/plan-dark.svg">
  <img alt="Two queries on one expression, the rule chosen for each, and the work they share" src="https://nkiyohara.github.io/structax/latest/figures/plan-light.svg">
</picture>

## Why Structax

- **Plans from structure.** A plan is assembled from 797 small rules, such as
  `(A ⊗ B)⁻¹ = A⁻¹ ⊗ B⁻¹`, Woodbury's identity and a Cholesky
  factorization. `stx.explain` prints the plan and `stx.cost` its work before anything runs.
- **Shared work.** Quantities asked for together share their factorizations.
- **Checked answers.** Every result has a status. A failure is NaN with a reason, never a
  plausible wrong number.
- **Bounded memory.** No matrix is formed beyond your limits. A plan over a limit is
  refused before it runs, with the options that would work.
- **Real derivatives.** `stx.compute` works inside `jax.jit`, `jax.grad`, `jax.jvp` and
  `jax.vmap`, and the derivative of a solve is another solve with the same factors.
- **Proved identities.** All 797 default rules cite a Lean 4 theorem: 782 cite one of
  the 529 theorems in `lean/`, and 15 cite Mathlib directly.

## Works with

| Library | What you get | Tested |
|---|---|---|
| JAX | The main backend | `jit`, `vmap`, `jvp`, `grad`; float32, float64, complex64, complex128 |
| Flax NNX, Flax Linen, Equinox | Parameter spaces, Jacobians and Hessians of models as operators | `nnx.jit`, `nnx.value_and_grad`, `jax.jit` over Linen `apply`, `eqx.filter_jit` |
| PyTorch | Tensors, modules and sparse tensors, with derivatives through `torch.autograd` | Eager, autograd, `torch.func.jvp`, selected plans under `torch.compile` |
| NumPy / SciPy | An eager NumPy backend, and SciPy sparse matrices in and out | Eager |
| Lineax | Lineax operators in and out, so a Lineax solver can use a Structax plan | `jax.grad` |

CI tests every backend on CPU. CUDA has been verified on GPU for JAX and PyTorch,
including solves, log determinants, Krylov methods, sketches, sparse and batched
operators, sampling and derivatives, except where JAX has no CUDA lowering for `schur`
and `hessenberg`: matrix functions of non-Hermitian operators and Bartels–Stewart
Sylvester and Lyapunov solves. TPU is untested. Install an integration as an extra, as
in `pip install "structax[torch]"`; the extras are `torch`, `flax`, `equinox` and
`lineax`.

## Structures

| You write | The plan | Example |
|---|---|---|
| `diag(d) + low_rank(U)` | Woodbury and the matrix determinant lemma on one small Cholesky | [Get started](https://nkiyohara.github.io/structax/latest/getting-started/) |
| `kron(A, B) + low_rank(u)` | Woodbury around a Kronecker product, factoring only the factors and the core | [Gaussian processes](https://nkiyohara.github.io/structax/latest/examples/gaussian-processes/) |
| `block_tridiagonal(diagonal, lower)` | One block Cholesky for the mean, variances, log determinant and a draw | [Kalman smoothing](https://nkiyohara.github.io/structax/latest/examples/kalman-smoothing/) |
| `lti_ssm(...)`, `causal_ssm(a, b, c, d)` | Scans and FFTs for a state-space layer and its inverse | [State-space layers](https://nkiyohara.github.io/structax/latest/examples/state-space-layers/) |
| `kron_sum(A, A)` | Bartels–Stewart on one Schur form of A, or ADI | [Lyapunov equations](https://nkiyohara.github.io/structax/latest/examples/lyapunov/) |
| `kron_sum(T, T)`, `static_sparse(...)` | A sine transform, or sparse Cholesky after a fill-reducing ordering | [Poisson equation](https://nkiyohara.github.io/structax/latest/examples/poisson/) |
| `convolve(kernel, shape)` | FFTs around a diagonal solve, or CG preconditioned by the periodic problem | [Deblurring](https://nkiyohara.github.io/structax/latest/examples/deblurring/) |
| `sparse(...)`, `static_sparse(...)` | Lanczos for exp(−tL) b, selected inversion, inertia from LDLᴴ | [Graphs](https://nkiyohara.github.io/structax/latest/examples/graphs/) |
| `toeplitz(c)`, `tiled_kernel(k, X, X)`, `hodlr(...)` | Superfast Toeplitz, batched actions for CG and SLQ, hierarchical Cholesky | [Gaussian processes](https://nkiyohara.github.io/structax/latest/examples/gaussian-processes/) |
| `tensor_train(cores)` | Core-by-core products, CG, exact products of trains | [Tensor trains](https://nkiyohara.github.io/structax/latest/examples/tensor-trains/) |
| `cp_unfold(...)`, `tucker_unfold(...)`, `rowwise_kron(A, B)` | Products with tensor unfoldings through their factors, never forming the tensor | [Operators](https://nkiyohara.github.io/structax/latest/reference/operators/) |
| `partial_trace(K, shape=..., axes=...)` | Partial traces that keep Kronecker, block-diagonal and tensor-train structure | [Operators](https://nkiyohara.github.io/structax/latest/reference/operators/) |
| `wavelet(n)`, `sparse_sketch(shape, key=...)` | Orthogonal Haar and Daubechies transforms, and sparse sign embeddings | [Operators](https://nkiyohara.github.io/structax/latest/reference/operators/) |

Expressions nest: sums, products, Kronecker products, blocks and inverses of these are
operators too. The queries are `solve`, `lstsq`, `logdet`, `quad`, `diagonal`, `trace`,
`sample`, eigenvalues and singular values. Matrix functions such as `sqrt(K)` and
`exp(K)`, the polar factor `polar(A)` and maps of singular values
`singular_value_function(A, f)` return operators you can query in turn. Beyond these,
`singular_triplets` takes weighted inner products, `generalized_schur` and
`pencil_eigenpairs` handle pencils, `principal_angles` compares subspaces,
`compatible_solve` solves a singular Hermitian system with a known kernel, and
`symplectic_form(m)` and the `symplectic` promise express symplectic structure.

## Domains

The domain packages are built on the public API, so their answers carry a status like
any other. Each is imported on first use.

| Package | What it answers |
|---|---|
| [`stx.distributions`](https://nkiyohara.github.io/structax/latest/reference/distributions/) | Gaussian and Student-t laws on structured covariances or precisions: densities, draws, exact conditioning with or without noise, marginals, KL divergences and Bures–Wasserstein distances |
| [`stx.state_space`](https://nkiyohara.github.io/structax/latest/reference/state_space/) | Linear Gaussian state-space models, discrete or sampled exactly from a linear SDE: filtering by a sequential or parallel scan, smoothing, bridges, likelihoods and draws, in time linear in the length |
| [`stx.riccati`](https://nkiyohara.github.io/structax/latest/reference/riccati/) | Continuous and discrete algebraic Riccati equations, Lyapunov factors, low-rank for structured inputs, and finite-horizon LQR |
| [`stx.scaling`](https://nkiyohara.github.io/structax/latest/reference/scaling/) | Sinkhorn scaling of a positive kernel to given row and column sums, for stored, structured or implicit kernels |
| [`stx.curvature`](https://nkiyohara.github.io/structax/latest/reference/curvature/) | K-FAC, EK-FAC, Gauss–Newton, Fisher and BFGS curvature as structured operators |
| [`stx.implicit`](https://nkiyohara.github.io/structax/latest/reference/implicit/) | Roots, minima and fixed points, differentiated by the implicit function theorem |

## Performance

On one CPU core in float64, after compilation, measured by
`uv run python -m benchmarks.run`:

| Problem | Structax, n = 2,000 | Dense JAX, n = 2,000 | Structax, n = 10,000 |
|---|---|---|---|
| Solve and log determinant of a sum of two Kronecker products | 1.0 ms | 102 ms | 3.3 ms |
| Solve and log determinant of two circulant ⊗ tridiagonal terms | 0.45 ms | 100 ms | 2.8 ms |
| Solve and log determinant of a damped weighted Gram matrix with a rank-8 update | 0.42 ms | 124 ms | 2.2 ms |
| One Gaussian draw with a diagonal plus rank-8 covariance | 0.11 ms | 134 ms | 0.27 ms |
| Conjugate gradients on a sparse five-point Laplacian plus the identity | 0.80 ms | 129 ms | 4.2 ms |

Dense JAX forms the n × n matrix and factors it; the benchmark does not run it at
n = 10,000. The backward-error check of every direct solve is included in these times.
Planning and compiling happen on the first call and take from a second to a few seconds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/scaling-dark.svg">
  <img alt="Time per call against matrix size for Structax and dense JAX" src="https://nkiyohara.github.io/structax/latest/figures/scaling-light.svg">
</picture>

On one NVIDIA RTX 6000 Ada (48 GB) in float64, after JIT compilation (median of 15 calls, with backward-error checks enabled):

| Problem | Size | Structax | Baseline on GPU |
|---|---|---|---|
| Diagonal + rank-50 solve and log determinant | n = 16,384 | 1.1 ms | 1,482 ms (dense JAX, 2.1 GB) |
| Diagonal + rank-50 solve and log determinant | n = 100,000 | 2.1 ms | OOM (dense needs 80 GB) |
| Diagonal + rank-50 solve and log determinant | n = 1,000,000 | 36 ms | OOM (dense needs 8 TB) |
| Sum of two Kronecker products, solve and logdet | n = 16,384 (128²) | 11 ms | 1,351 ms (dense JAX, 2.1 GB) |
| Sum of two Kronecker products, solve and logdet | n = 65,536 (256²) | 32 ms | 34 GB dense matrix |
| 2D 5-point Laplacian solve (`Limits(form=0)`) | n = 1,000,000 (1000²) | 3.5 ms (exact DST) | 141 ms (matrix-free CG) |
| `LinearGaussianSSM.filter` (d = 4, `parallel=True`) | T = 32,768 | 9.0 ms | 3,891 ms (sequential scan, 430×) |

## What a plan guarantees

- It solves the problem you wrote: no jitter, truncation or silent approximation.
- Properties such as `stx.positive_definite` are your promises; a false one is reported
  when the plan's work checks it.
- Every answer has a status, and a direct solve is checked against K as written.
- No matrix is formed beyond your limits, and the cost is known before the plan runs.
- Derivatives are those of the mathematics; no factorization or iteration is
  differentiated, except the chosen root of a sample.

The [contracts](https://nkiyohara.github.io/structax/latest/concepts/contracts/) state these
precisely.

## Inspired by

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

Each rule that implements a published method cites it, and `stx.explain` prints the
sources of the rules in a plan.

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](https://github.com/nkiyohara/structax/blob/main/CONTRIBUTING.md).

## License

Apache-2.0.
