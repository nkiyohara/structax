<!-- generated-from: notebooks/tensor_trains.py -->

# A Laplacian on a million grid points as a tensor train

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/tensor_trains.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/tensor_trains.ipynb){ .md-button .notebook-download download="tensor_trains.ipynb" }

</div>

A function of $d$ variables sampled on a grid with $n$ points per axis has $n^d$
values. For $n = 4$ and $d = 10$ that is a million; for $d = 50$ it is $10^{30}$,
more numbers than any computer will ever store. Quantum many-body states,
high-dimensional Fokker–Planck equations and parametric PDEs all meet this wall.

Many of the operators that act on such functions are nevertheless simple. The
discrete Laplacian is the Kronecker sum of the one-dimensional second difference $T$
over the $d$ axes,

$$
L = \sum_{k=1}^{d} I \otimes \cdots \otimes \underbrace{T}_{k\text{-th}}
\otimes \cdots \otimes I ,
$$

a sum of $d$ terms, each of which differentiates along one axis and leaves the
others alone. Each term is a **tensor train** (a matrix product operator) of bond
rank 1: a chain of $d$ small cores, one per axis. Their sum is again a train, and
it compresses to bond rank 2. Read the compressed chain from left to right as a
two-state machine: state 1 means "the $T$ has not been placed yet", state 2 means
"it has". Each core either stays in state 1 and applies $I$, moves to state 2 and
applies $T$, or stays in state 2 and applies $I$:

$$
L = \begin{bmatrix} T & I \end{bmatrix}
\begin{bmatrix} I & 0 \\ T & I \end{bmatrix}
\cdots
\begin{bmatrix} I & 0 \\ T & I \end{bmatrix}
\begin{bmatrix} I \\ T \end{bmatrix},
$$

where the products of the $n \times n$ blocks are Kronecker products. Every path
through the chain places exactly one $T$, so the chain sums the $d$ terms, in
$O(d n^2)$ stored numbers.

In Structax a train is an operator like any other. `A + B` and `A @ B` of trains
are ordinary expressions; the planner contracts them core by core when that is
cheaper, and `tensor_train_round` turns an expression of trains back into one
compressed train. This notebook applies and inverts the train on a million grid
points, then evaluates and differentiates a quadratic form on $10^{30}$.

**Hardware:** CPU. A GPU is optional, for larger grids or higher dimensions.

**You'll use:** `tensor_train` and `tensor_train_round` from `stx.structures`
([Structures](../reference/structures.md)), `stx.CG`
([Methods](../reference/methods.md)), `stx.solve` and `stx.trace`
([Queries](../reference/queries.md)), and the `@stx.compute` decorator with its
`cost`, `explain` and `results` ([Planning](../reference/planning.md)).

```python
from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.structures import tensor_train, tensor_train_round

jax.config.update("jax_enable_x64", True)
NO_FORM = stx.Limits(max_dense_entries=0)
rng = np.random.default_rng(0)

n = 4
t = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
i, zero = np.eye(n), np.zeros((n, n))


def axis_term(d, k):
    """I ⊗ ⋯ ⊗ T ⊗ ⋯ ⊗ I, with T on axis k, as a train of bond rank 1."""
    return tensor_train([(t if j == k else i)[None, :, :, None] for j in range(d)])


def laplacian(d, *properties):
    """The d-dimensional Laplacian as a train of cores (left bond, row, column, right bond)."""
    first = np.stack([t, i], axis=-1)[None]
    middle = np.stack([np.stack([i, zero], axis=-1), np.stack([t, i], axis=-1)])
    last = np.stack([i, t])[..., None]
    return tensor_train([first] + [middle] * (d - 2) + [last], *properties)


print("cores at d = 4:", [core.shape for core in laplacian(4).cores])
```

```text
cores at d = 4: [(1, 4, 4, 2), (2, 4, 4, 2), (2, 4, 4, 2), (2, 4, 4, 1)]
```

## Train arithmetic and rounding

Written as the mathematics reads, $L$ is the sum of the `axis_term(d, k)`.
That expression is a `Sum` of $d$ trains, not yet a train. `tensor_train_round`
merges the terms exactly, stacking their bonds into one train of bond rank $d$, and
then truncates each bond by an SVD sweep, keeping the singular values above `rtol`
relative to the Frobenius norm. For the Laplacian it finds the rank-2 chain above.

```python
d = 8
terms = [axis_term(d, k) for k in range(d)]
written = sum(terms[1:], start=terms[0])
rounded = tensor_train_round(written, rtol=1e-12)
print(type(written).__name__, "of", len(written.terms), "trains")
print("bond ranks after rounding:", [core.shape[3] for core in rounded.cores[:-1]])
```

```text
Sum of 8 trains
bond ranks after rounding: [2, 2, 2, 2, 2, 2, 2]
```

??? success "Checked against the hand-built train and a dense matrix at d = 3"

    ```python
    x8 = jnp.asarray(rng.normal(size=n**d))
    by_sum, by_round, by_hand = stx.compute(
        (written @ x8, rounded @ x8, laplacian(d) @ x8), limits=NO_FORM
    )
    print("Σ terms, rounded and hand-built trains agree:", bool(np.allclose(by_sum, by_round)))
    print("rounded train equals the hand-built one:", bool(np.allclose(by_round, by_hand)))

    dense = sum(reduce(np.kron, [t if j == k else i for j in range(3)]) for k in range(3))
    small = tensor_train_round(axis_term(3, 0) + axis_term(3, 1) + axis_term(3, 2))
    print("d = 3 matches the dense Kronecker sum:", bool(np.allclose(stx.to_dense(small), dense)))
    ```

    ```text
    Σ terms, rounded and hand-built trains agree: True
    rounded train equals the hand-built one: True
    d = 3 matches the dense Kronecker sum: True
    ```

Rounding happens once, outside any solve. Its result is an ordinary train that every
later section reuses: the bond rank, not the number of terms, sets the cost of each
product with $L$.

## Apply it in ten dimensions

With $d = 10$, $L$ acts on vectors of length $4^{10} = 1{,}048{,}576$. The vector
here is dense, so the product still touches all its entries: it contracts the vector
with the ten cores in turn, each contraction a small tensor product over one axis, at
$O(d r^2 n^{d+1})$ work for bond rank $r$. A function decorated with `@stx.compute`
returns the arrays its queries ask for; the same function also reports the plan's
cost before anything runs.

```python
d = 10
L = laplacian(d)


@stx.compute(limits=NO_FORM)
def apply_laplacian(x):
    return L @ x


x = jnp.asarray(rng.normal(size=n**d))
print(L.shape)
print(apply_laplacian.cost(x))
Lx = jax.jit(apply_laplacian)(x)
```

```text
(1048576, 1048576)
stage       |     flops | stored entries | depth
apply(K, x) | 150994944 |       19922945 |    10
checks      |   3145734 |        2097161 |     9
```

**What Structax did.** The contraction takes about $1.5 \times 10^8$ flops and the
plan stores no matrix: `Limits(max_dense_entries=0)` would have refused one. Stored
densely, $L$ would have $10^{12}$ entries; its train has 576.

??? success "Checked against the definition, axis by axis"

    ```python
    grid = np.asarray(x).reshape((n,) * d)
    expected = sum(np.moveaxis(np.tensordot(t, grid, axes=(1, k)), 0, k) for k in range(d))
    print("matches the Kronecker sum axis by axis:", np.allclose(Lx, expected.ravel(), atol=1e-12))
    ```

    ```text
    matches the Kronecker sum axis by axis: True
    ```

## Solve with conjugate gradients

$L$ is positive definite. Its eigenvalues are the sums
$\mu_{k_1} + \cdots + \mu_{k_d}$ of eigenvalues of $T$, so the smallest is
$d\mu_{\min}$, the largest $d\mu_{\max}$, and the condition number
$\kappa = \mu_{\max}/\mu_{\min} \approx 9.5$ does not depend on $d$. Conjugate
gradients therefore needs a number of iterations that stops growing with $d$, each
one a product with the train. The promise `stx.positive_definite` lets the plan use
CG, which never starts by itself: the method is named in the query. The solver
reports its iteration count, so these cells call `.results`, which returns the
checked answer with its status and diagnostics instead of the bare array.

```python
def cg_solver(d):
    L = laplacian(d, stx.positive_definite)

    @stx.compute(limits=NO_FORM)
    def solve(b):
        return stx.solve(L, b, method=stx.CG(rtol=1e-10))

    return jax.jit(solve.results)


b = rng.normal(size=n**10)
u = cg_solver(10)(jnp.asarray(b))
print(f"d = 10: {u.status_name}, in fewer than 40 iterations:", int(u.diagnostics.iterations) < 40)
```

```text
d = 10: OK, in fewer than 40 iterations: True
```

??? success "Checked by the residual of the definition"

    ```python
    grid = np.asarray(u.value).reshape((n,) * 10)
    residual = sum(np.moveaxis(np.tensordot(t, grid, axes=(1, k)), 0, k) for k in range(10))
    print(
        "‖L u − b‖ ≤ 1e-9 ‖b‖:", bool(np.linalg.norm(residual.ravel() - b) <= 1e-9 * np.linalg.norm(b))
    )
    ```

    ```text
    ‖L u − b‖ ≤ 1e-9 ‖b‖: True
    ```

**What Structax did.** Each CG iteration is one product with the train, so the
solve, a few dozen iterations, costs a few billion flops in all, with the train's
576 numbers and a handful of vectors in memory. A dense Cholesky factor of $L$ would
need $10^{12}$ entries.

How many iterations does each dimension need? In exact arithmetic, CG finishes in at
most as many steps as the matrix has distinct eigenvalues; in finite precision, it
is also bounded by the condition number, through
$2\sqrt{\kappa}\,\bigl((\sqrt{\kappa}-1)/(\sqrt{\kappa}+1)\bigr)^k \le 10^{-10}$.
`stx.CG.from_spectrum` evaluates that bound.

```python
mu = np.linalg.eigvalsh(t)
dimensions = list(range(2, 11))
iterations, distinct = [], []
for d in dimensions:
    rhs = jnp.asarray(rng.normal(size=n**d))
    iterations.append(int(cg_solver(d)(rhs).diagnostics.iterations))
    sums = reduce(lambda s, _: np.unique(np.round(s[:, None] + mu, 9)), range(d - 1), mu)
    distinct.append(sums.size)
bound = stx.CG.from_spectrum(
    laplacian(10), (10 * float(mu[0]), 10 * float(mu[-1])), rtol=1e-10
).max_iterations
print(f"κ = {mu[-1] / mu[0]:.2f} at every d; the bound allows {bound} iterations")
print("d:                 ", " ".join(f"{d:>3}" for d in dimensions))
print("distinct eigenvalues", " ".join(f"{c:>3}" for c in distinct))
print(
    "CG never needs more steps than distinct eigenvalues:",
    all(map(int.__le__, iterations, distinct)),
)
print("CG stays within the condition-number bound:", max(iterations) <= bound)
print("iterations level off, within 2 of each other for d = 8, 9, 10:", end=" ")
print(max(iterations[-3:]) - min(iterations[-3:]) <= 2)
```

```text
κ = 9.47 at every d; the bound allows 37 iterations
d:                    2   3   4   5   6   7   8   9  10
distinct eigenvalues   9  24  45  72 105 144 189 240 297
CG never needs more steps than distinct eigenvalues: True
CG stays within the condition-number bound: True
iterations level off, within 2 of each other for d = 8, 9, 10: True
```

At $d = 2$ the 16 eigenvalues of $L$ take only 9 distinct values, and CG stops after
9 steps. The count of distinct values grows quickly with $d$, but the iteration count
levels off below the condition-number bound: from $d = 8$ on, a million unknowns
cost about as many iterations as sixty-five thousand.

![Conjugate gradients on the d-dimensional Laplacian](../figures/examples/tensor-trains-cg-light.svg#only-light)
![Conjugate gradients on the d-dimensional Laplacian](../figures/examples/tensor-trains-cg-dark.svg#only-dark)

## Stay in train form at $d = 50$

A dense vector has $n^d$ entries, so the last section stopped at $d = 10$. When the
vector is itself a train, the whole computation stays in train form. A rank-one
$x = x_1 \otimes \cdots \otimes x_d$ is a train of $n \times 1$ cores, and the
quadratic form $x^\top L x$ is written exactly so: `stx.trace(x.T @ L @ x)`. The
planner sees a product of trains with matching modes, multiplies them core by core
into one train of $1 \times 1$ cores and bond rank 2, and takes its trace as a
product of $d$ small matrices. Here $d = 50$ and $4^{50} \approx 10^{30}$.

```python
d = 50
L = laplacian(d)


@stx.compute(limits=NO_FORM)
def quadratic_form(xs):
    x = tensor_train([xk[None, :, None, None] for xk in xs])
    return stx.trace(x.T @ L @ x)


xs = jnp.asarray(0.9 * rng.normal(size=(d, n)))
print(quadratic_form.plan(xs).explain(brief=True))
value = jax.jit(quadratic_form)(xs)
print(f"\nxᵀ L x ≈ {float(value):.4e}")
```

```text
trace(K)
  trace_from_diagonal  (K)
    diagonal_by_columns  (K)
      through_tensor_train_closure  (K)
        multiply_tensor_train_terms  (K)
        apply_leaf  (the combination of K)
Warning: 1 column loop(s): basis-column actions can require O(n^2) work

xᵀ L x ≈ 2.0707e+24
```

??? success "The same by hand, from the Kronecker structure"

    ```python
    # For a rank-one x, xᵀ L x = Σₖ (xₖᵀ T xₖ) Πⱼ≠ₖ ‖xⱼ‖².
    norms = np.sum(np.asarray(xs) ** 2, axis=1)
    forms = np.einsum("ki,ij,kj->k", xs, t, xs)
    expected = sum(forms[k] * np.prod(np.delete(norms, k)) for k in range(d))
    print("matches to 1e-12:", bool(abs(float(value) - expected) <= 1e-12 * abs(expected)))
    ```

    ```text
    matches to 1e-12: True
    ```

**What Structax did.** `multiply_tensor_train_terms` multiplied the three trains
core by core, and the trace became a product of 50 $2 \times 2$ matrices. Stored
densely, $x$ would have $10^{30}$ entries; its train has 200. The plan reads the
diagonal of the product one column at a time, and its warning about a column loop is
the general caution for that rule: here the product is $1 \times 1$, and the loop
runs once.

## Derivatives in train form

`jax.grad` differentiates through the plan. The derivative of a trace is planned
like the primal: Structax pulls the cotangent back through the same core-by-core
contraction, so the gradient with respect to the 200 numbers of $x$ costs about as
much as the value. The closed form for a rank-one $x$ checks it,

$$
\frac{\partial\, x^\top L x}{\partial x_k}
= 2\, T x_k \prod_{j \ne k} \lVert x_j \rVert^2
+ 2\, x_k \sum_{m \ne k} \bigl(x_m^\top T x_m\bigr) \prod_{j \ne k, m} \lVert x_j \rVert^2 .
$$

```python
value, gradient = jax.jit(jax.value_and_grad(quadratic_form))(xs)
total = np.prod(norms)
closed_form = np.stack(
    [
        2 * (t @ xs[k]) * total / norms[k]
        + 2
        * np.asarray(xs[k])
        * sum(forms[m] * total / (norms[m] * norms[k]) for m in range(d) if m != k)
        for k in range(d)
    ]
)
print("gradient shape:", gradient.shape)
error = np.abs(gradient - closed_form).max() / np.abs(closed_form).max()
print("gradient matches the closed form to 1e-12:", bool(error < 1e-12))
print(quadratic_form.plan(xs).cost(derivative="reverse"))
```

```text
gradient shape: (50, 4)
gradient matches the closed form to 1e-12: True
stage                         | flops | stored entries | depth
factor                        |  3920 |            981 |   100
primal: trace(K)              |   199 |            106 |    55
reverse derivative (estimate) | 12360 |           2175 |   311
checks                        |     9 |             11 |     9
```

By the plan's own estimate the reverse stage costs about twelve thousand flops, a
small multiple of the primal, and no array in it is longer than a core. The storage
gap is the
whole point of the format: a dense $L$ grows like $n^{2d}$, a dense vector like
$n^d$, and the trains of both grow linearly in $d$.

![Numbers stored for the Laplacian and a vector on an nᵈ grid](../figures/examples/tensor-trains-storage-light.svg#only-light)
![Numbers stored for the Laplacian and a vector on an nᵈ grid](../figures/examples/tensor-trains-storage-dark.svg#only-dark)

The dashed lines mark $d = 10$, where the dense vector still fits in memory and
the CG solve above ran, and $d = 50$, where only trains remain.

## References

- I. V. Oseledets, *Tensor-train decomposition*, SIAM J. Sci. Comput. 33 (2011).
  [doi:10.1137/090752286](https://doi.org/10.1137/090752286)
- S. R. White, *Density matrix formulation for quantum renormalization groups*,
  Phys. Rev. Lett. 69 (1992).
- F. Verstraete, J. J. García-Ripoll and J. I. Cirac, *Matrix product density
  operators: simulation of finite-temperature and dissipative systems*, Phys. Rev.
  Lett. 93 (2004).
- V. A. Kazeev and B. N. Khoromskij, *Low-rank explicit QTT representation of the
  Laplace operator and its inverse*, SIAM J. Matrix Anal. Appl. 33 (2012).
  [doi:10.1137/100820479](https://doi.org/10.1137/100820479)
- M. R. Hestenes and E. Stiefel, *Methods of conjugate gradients for solving linear
  systems*, J. Res. Natl. Bur. Stand. 49 (1952).
- L. Grasedyck, D. Kressner and C. Tobler, *A literature survey of low-rank tensor
  approximation techniques*, GAMM-Mitt. 36 (2013).
  [doi:10.1002/gamm.201310004](https://doi.org/10.1002/gamm.201310004)

## Next

- [Poisson equation](poisson.md): the same Laplacian in two dimensions, with fast
  sine transforms and sparse Cholesky.
- [Tensor contractions](tensor-contractions.md): `stx.einsum` with matrix cuts,
  partial traces and tensor unfoldings.
- [Lyapunov and Gramians](lyapunov.md): Kronecker sums as matrix equations.
