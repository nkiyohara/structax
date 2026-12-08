# API reference

Every public name of Structax, grouped by what it does. The examples use
`import structax as stx`: builders, queries, properties, methods and entry points are
top-level names such as `stx.dense`, `stx.solve` and `stx.CG`. The domain modules,
`structax.distributions` and the others below, are imported on their own, and core
Structax never imports them.

## Core

<div class="grid cards" markdown>

-   **[Planning and execution](planning.md)**

    `compute`, `plan`, `factor`, `explain`, `cost`, `inspect`; `Result`, `Status`,
    `Limits`, errors, persistence and the rule decorators.

-   **[Operators](operators.md)**

    `dense`, `diag`, `low_rank`, `kron`, `block`, `inv`, `pinv`, transforms, tensor
    unfoldings, and maps known by their action.

-   **[Structured families](structures.md)**

    Block-banded, static sparse, semiseparable and state-space, hierarchical,
    displacement, multilevel Toeplitz, tiled kernels, tensor trains.

-   **[Matrix functions](functions.md)**

    $f(A)$ for `exp`, `log`, `sqrt` and others; functions of singular values;
    Chebyshev and $\varphi$-function actions.

-   **[Queries](queries.md)**

    `solve`, `logdet`, `diagonal`, `sample`, eigen- and singular decompositions,
    pencils, selected inverses and factor updates.

-   **[Methods and preconditioners](methods.md)**

    Krylov solvers, eigensolvers, randomized estimators, preconditioners and randomized
    low-rank approximations.

-   **[Properties](properties.md)**

    `positive_definite`, `hermitian`, `unitary` and the other promises a plan relies
    on.

</div>

## Domain modules

| Module | Contents |
|---|---|
| [`structax.distributions`](distributions.md) | `Gaussian` and `StudentT` with any operator as covariance, precision or scale |
| [`structax.curvature`](curvature.md) | K-FAC, EK-FAC, Gauss–Newton, empirical Fisher, BFGS and layer Jacobians as operators |
| [`structax.implicit`](implicit.md) | `find_root`, `minimize` and `fixed_point` with implicit derivatives |
| [`structax.state_space`](state_space.md) | `LinearGaussianSSM`: filtering, smoothing, sampling and bridges |
| [`structax.riccati`](riccati.md) | Lyapunov factors, `care`, `dare` and finite-horizon LQR |
| [`structax.scaling`](scaling.md) | `matrix_scaling`: Sinkhorn balancing of a structured positive kernel |
| [`structax.interop`](interop.md) | Adapters for JAX PyTrees, Flax, Equinox, PyTorch, SciPy, Lineax and Lean |

## Reading a reference page

Each page opens with a summary table that links to the full entries below it. An entry
shows the signature, the mathematical statement and the conditions under which it
holds. The concrete classes a builder returns, such as `structax.operators.Dense`, live
in their defining modules; you need them only to match on types, as a
[rule](../guide/extending.md) does. Selected classes are documented beside their
builders.
