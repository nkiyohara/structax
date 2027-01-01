# API reference

A typical program builds an operator that keeps its structure, states queries about
it and answers them together with `stx.compute`. Queries answered together share the
factorizations they have in common.

```python
import jax
import jax.numpy as jnp
import structax as stx

jax.config.update("jax_enable_x64", True)


@jax.jit
@stx.compute
def gp(d, U, y):
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


n, r = 100_000, 20
d = jnp.linspace(1.0, 2.0, n)
U = jax.random.normal(jax.random.key(0), (n, r)) / jnp.sqrt(r)
alpha, logdet, precision_diag = gp(d, U, jnp.ones(n))
print(alpha.shape, precision_diag.shape)
```

```text
(100000,) (100000,)
```

The three answers share one 20 × 20 Cholesky factor. The dense `K` would hold 10¹⁰
entries, 80 GB in float64, and the plan does not form it.

Structax exports 89 names at the root, including 19 lazy namespaces. Use
`stx.diag` and `stx.solve` directly. Choose a solver with `stx.methods.CG()`
or a matrix function with `stx.linalg.sqrtm`.

To upgrade, read the page of each release you pass through:
[v0.8.0](../guide/migration/v0.8.0.md), [v0.7.0](../guide/migration/v0.7.0.md) and
[v0.6.0](../guide/migration/v0.6.0.md), whose
[migration table](../guide/migration/v0.6.0.md#migration-table) lists the renamed
functions. The [migration index](../guide/migration.md) also states the
[pre-1.0 API policy](../guide/migration.md#public-api-before-10).

## Core

| Page | Contents |
|---|---|
| [Planning and execution](planning.md) | `compute`, `results`, `plan`, `factor`, `explain`, `cost`; `Result`, `Status`, `Limits`, errors, rules and persistence. Namespaces `stx.api`, `stx.rules`, `stx.serialization`. |
| [Numerical certification](certification.md) | Check a concrete solve or action using `certify`, `Certification` and `CertificationLevel`. |
| [Operators](operators.md) | `dense`, `diag`, `low_rank`, `kron`, `block`, `inv`, transforms, maps known by their action, and the tensor algebra of `einsum`. |
| [Tensor operations](tensor_ops.md) | `stx.tensor_ops` provides tensor spaces, reshaping, reductions and unfoldings. |
| [Linear algebra](linalg.md) | `stx.linalg` groups matrix functions, specialized solves and spectral queries. |
| [Structured families](structures.md) | Block-banded, multilevel Toeplitz, displacement, hierarchical, tiled kernels, tensor trains and static sparse patterns. Namespaces `stx.structures`, `stx.sparsity`. |
| [Matrix functions](functions.md) | `expm`, `logm`, `sqrtm` and other $f(A)$; functions of singular values; Chebyshev and $\varphi$-function actions. |
| [Queries](queries.md) | `solve`, `logdet`, `diagonal`, `sample`, spectra, pencils and subspaces; updates of saved factors. Namespace `stx.factor_updates`. |
| [Methods and preconditioners](methods.md) | Named Krylov solvers, eigensolvers and estimators; preconditioners and randomized approximations. Namespaces `stx.preconditioning`, `stx.randomized`. |
| [Properties](properties.md) | `positive_definite`, `hermitian`, `unitary` and the other promises a plan relies on. |

## Domain modules

| Namespace | Contents |
|---|---|
| [`stx.distributions`](distributions.md) | `Gaussian` and `StudentT` with any operator as covariance, precision or scale |
| [`stx.state_space`](state_space.md) | Linear-Gaussian state-space models, discretization and terminal states |
| [`stx.curvature`](curvature.md) | K-FAC, EK-FAC, Gauss–Newton, empirical Fisher, BFGS and layer Jacobians as operators |
| [`stx.implicit`](implicit.md) | `find_root`, `minimize` and `fixed_point` with implicit derivatives |
| [`stx.riccati`](riccati.md) | Lyapunov factors, algebraic Riccati equations and finite-horizon LQR |
| [`stx.scaling`](scaling.md) | `matrix_scaling`: Sinkhorn balancing of a structured positive kernel |
| [`stx.interop`](interop.md) | JAX PyTrees, Flax, Equinox, PyTorch, SciPy, Lineax and Lean 4; the Lean checkers are experimental |

The domain namespaces load on first access; `import structax` does not import them.

## Reading a reference page

Each page opens with a summary table that links to the full entries below it. An entry
shows the signature, the mathematical statement and the conditions under which it
holds. Builders return operators whose concrete classes live in their defining
modules; these classes are needed only to match on types, as a
[rule](../guide/extending.md) does.

The examples in an entry assume `import numpy as np` and `import structax as stx`. NumPy
inputs run on JAX by default, in 32-bit precision unless `jax_enable_x64` is set, which
is why most printed results are float32. The test suite runs every example and compares
what it prints.
