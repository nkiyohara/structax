# A Laplacian on a million grid points as a tensor train

The discrete Laplacian on a grid of $n^d$ points is the Kronecker sum of the
one-dimensional second difference $T$ over the $d$ axes:

$$
L = \sum_{k=1}^{d} I \otimes \cdots \otimes \underbrace{T}_{k\text{-th}} \otimes \cdots \otimes I.
$$

As a tensor train (a matrix product operator) it has bond rank 2: the first core is
$[T,\ I]$, each middle core is $\begin{bmatrix} I & 0 \\ T & I \end{bmatrix}$, and the
last is $[I,\ T]^\top$. Storing the train takes $O(dn^2)$ entries, linear in $d$, and
the $n^d \times n^d$ matrix is never formed. Applying it to a dense vector still touches
all $n^d$ entries of that vector, at $O(d r^2 n^{d+1})$ work for bond rank $r$; keeping
the vector in train form too, as in the third section with $d = 50$, avoids the
exponential size altogether.

**You'll use:** `stx.tensor_train`, `stx.tensor_train_add` and `stx.tensor_train_matmul`,
`stx.CG` ([Operators and queries](../guide/operators-and-queries.md)), and `plan.forms`
and `stx.cost` ([Planning and limits](../guide/planning-and-limits.md)).

## Apply it in ten dimensions

With $n = 4$ and $d = 10$, $L$ acts on vectors of length $4^{10} = 1{,}048{,}576$.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, d = 4, 10
t = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
i, zero = np.eye(n), np.zeros((n, n))


def laplacian(d):
    first = np.stack([t, i], axis=-1)[None]
    middle = np.stack([np.stack([i, zero], axis=-1), np.stack([t, i], axis=-1)])
    last = np.stack([i, t])[..., None]
    return stx.tensor_train([first] + [middle] * (d - 2) + [last])


a = laplacian(d)
x = rng.normal(size=n**d)
query = stx.apply(a, x)
plan = stx.plan(query, limits=stx.Limits(form=0))
ax = plan(query)
print(a.shape, "formed:", plan.forms)
print(plan.cost())
```

```text
(1048576, 1048576) formed: {}
stage | flops | stored entries | depth
factor | 0 | 0 | 0
apply(K, y) | 150994944 | 19922945 | 10
checks | 3145734 | 2097161 | 9
```

**What Structax did.** It contracted the vector with the ten cores in turn, each
contraction a small tensor product over one axis, for about $1.5 \times 10^8$ flops.
`plan.forms` is empty: nothing was formed. Stored densely, $L$ would have $10^{12}$
entries.

??? success "Checked against the definition, and against a dense matrix at d = 3"

    The definition applied axis by axis at $d = 10$. At $d = 3$, the rank-2 train, the
    exact sum `stx.tensor_train_add` builds from the three Kronecker terms (with larger
    bond ranks), and the dense Kronecker sum all agree.

    ```python
    from functools import reduce

    grid = x.reshape((n,) * d)
    expected = sum(np.moveaxis(np.tensordot(t, grid, axes=(1, k)), 0, k) for k in range(d))
    assert ax.ok
    np.testing.assert_allclose(ax.value, expected.ravel(), atol=1e-12)

    terms = [
        stx.tensor_train([(t if j == k else i)[None, :, :, None] for j in range(3)]) for k in range(3)
    ]
    dense = sum(reduce(np.kron, [t if j == k else i for j in range(3)]) for k in range(3))
    x3 = rng.normal(size=n**3)
    for train in (laplacian(3), reduce(stx.tensor_train_add, terms)):
        print([core.shape[3] for core in train.cores])
        np.testing.assert_allclose(stx.compute(train @ x3).value, dense @ x3, atol=1e-12)
    ```

    ```text
    [2, 2, 1]
    [3, 3, 1]
    ```

## Solve with conjugate gradients

$L$ is positive definite, and the condition number of this Kronecker sum is that of $T$,
independent of $d$. So conjugate gradients solves $Lu = b$ in a few dozen products with
the train, even with a million unknowns.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
n, d = 4, 10
t = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
i, zero = np.eye(n), np.zeros((n, n))
first = np.stack([t, i], axis=-1)[None]
middle = np.stack([np.stack([i, zero], axis=-1), np.stack([t, i], axis=-1)])
last = np.stack([i, t])[..., None]
a = stx.tensor_train([first] + [middle] * (d - 2) + [last], stx.positive_definite)
b = rng.normal(size=n**d)

u = stx.compute(stx.solve(a, b, method=stx.CG(rtol=1e-10)), limits=stx.Limits(form=0))
print(u.status_name, int(u.diagnostics.iterations))
```

```text
OK 28
```

**What Structax did.** Each CG iteration is one product with the train, so the 28
iterations cost about $4 \times 10^9$ flops in all, with the train's $O(dn^2)$
entries and a handful of vectors in memory. A dense Cholesky factor of $L$ would need
$10^{12}$ entries.

??? success "Checked by the residual of the definition"

    ```python
    grid = u.value.reshape((n,) * d)
    residual = sum(np.moveaxis(np.tensordot(t, grid, axes=(1, k)), 0, k) for k in range(d))
    assert np.linalg.norm(residual.ravel() - b) <= 1e-9 * np.linalg.norm(b)
    ```

## Stay in train form at $d = 50$

When the vector is itself a train, the whole computation stays in train form.
`stx.tensor_train_matmul` forms exact products of trains, so the quadratic form
$x^\top L x$ of a rank-one $x = x_1 \otimes \cdots \otimes x_d$ is a $1 \times 1$ train,
here with $d = 50$ and $4^{50} \approx 10^{30}$ grid points.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(2)
n, d = 4, 50
t = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
i, zero = np.eye(n), np.zeros((n, n))
first = np.stack([t, i], axis=-1)[None]
middle = np.stack([np.stack([i, zero], axis=-1), np.stack([t, i], axis=-1)])
last = np.stack([i, t])[..., None]
a = stx.tensor_train([first] + [middle] * (d - 2) + [last])
xs = rng.normal(size=(d, n))
x = stx.tensor_train([xk[None, :, None, None] for xk in xs])

quadratic = stx.compute(
    stx.trace(stx.tensor_train_matmul(x.T, stx.tensor_train_matmul(a, x))),
    limits=stx.Limits(form=0),
)
print(x.shape)
```

```text
(1267650600228229401496703205376, 1)
```

**What Structax did.** It multiplied the trains core by core, so the product
$x^\top L x$ is a train of $1 \times 1$ cores with bond rank 2, and its trace is a
product of 50 small matrices. Stored densely, $x$ would have $10^{30}$ entries; its
train has 200.

??? success "The same by hand, from the Kronecker structure"

    For a rank-one $x$, $x^\top L x = \sum_k (x_k^\top T x_k) \prod_{j \ne k} \lVert x_j\rVert^2$.

    ```python
    norms = np.sum(xs**2, axis=1)
    forms = np.einsum("ki,ij,kj->k", xs, t, xs)
    expected = sum(forms[k] * np.prod(np.delete(norms, k)) for k in range(d))
    assert quadratic.ok
    np.testing.assert_allclose(quadratic.value, expected, rtol=1e-12)
    ```

## References

- I. V. Oseledets, *Tensor-train decomposition*, SIAM Journal on Scientific Computing
  2011. [doi:10.1137/090752286](https://doi.org/10.1137/090752286)
- V. A. Kazeev and B. N. Khoromskij, *Low-rank explicit QTT representation of the
  Laplace operator and its inverse*, SIAM Journal on Matrix Analysis and Applications
  2012. [doi:10.1137/100820479](https://doi.org/10.1137/100820479)

## Next

- [Poisson equation](poisson.md): the same Laplacian in two dimensions, with fast sine
  transforms and sparse Cholesky.
- [Lyapunov and Gramians](lyapunov.md): Kronecker sums as matrix equations.
- [Planning and limits](../guide/planning-and-limits.md): `plan.forms`, `stx.cost` and
  what `Limits(form=0)` forbids.
