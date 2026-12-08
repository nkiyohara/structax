# Lyapunov equations and Gramians without the n² × n² system

The controllability Gramian $X$ of a stable linear system $\dot x = Ax + Bu$ measures
how much each direction of the state can be excited by the input. It solves the
Lyapunov equation

$$
AX + XA^\top + BB^\top = 0
\quad\Longleftrightarrow\quad
(A \otimes I + I \otimes A)\,\operatorname{vec}(X) = -\operatorname{vec}(BB^\top),
$$

a linear system with the Kronecker sum $A \oplus A$, of size $n^2 \times n^2$. Write it
that way and Structax solves it without forming that matrix: by Bartels–Stewart on one
Schur form of $A$ when $A$ is dense, or by ADI with banded solves when $A$ is banded.
Over a finite horizon, the Gramian is an integral of matrix exponentials, which Van
Loan's block construction turns into a single exponential.

**You'll use:** `stx.kron_sum`, `stx.dense`, `stx.banded`, `stx.block`, `stx.exp` and
`stx.ADI` ([Operators and queries](../guide/operators-and-queries.md)), and `stx.explain`
and `stx.cost` ([Planning and limits](../guide/planning-and-limits.md)).

## A dense system: Bartels–Stewart

With $n = 200$ states, $A \oplus A$ has $4 \times 10^4$ rows and would have
$1.6 \times 10^9$ entries.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, m = 200, 2
A = rng.standard_normal((n, n)) / np.sqrt(n) - 2 * np.eye(n)
B = rng.standard_normal((n, m))

a = stx.dense(A)
K = stx.kron_sum(a, a)
query = stx.solve(K, jnp.asarray(-B @ B.T).reshape(-1))
result = stx.compute(query, limits=stx.Limits(form=0))
X = result.unwrap().reshape(n, n)
print(stx.explain(query, limits=stx.Limits(form=0), brief=True))
print(stx.cost(query, limits=stx.Limits(form=0)))
```

```text
solve(K, y)
  solve_sylvester_schur  (K)
    schur_factorization  (K.terms[0].factors[0])
    schur_factorization  (K.terms[0].factors[0])  [shared]
stage | flops | stored entries | depth
factor | 120000000 | 240001 | 1
solve(K, y) | 56644001 | 721603 | 12
checks | 16960459 | 640479 | 87
```

**What Structax did.** It recognized the Kronecker sum as a Sylvester operator,
computed one real Schur form $A = UTU^\top$ (shared by both terms), and solved the
triangular Sylvester equation in the Schur basis: $O(n^3)$, about $1.8 \times 10^8$
flops in all. A dense solve with $A \oplus A$ would take $O(n^6)$, about
$2 \times 10^{13}$ flops.

??? success "Checked against SciPy's Bartels–Stewart solver"

    ```python
    import scipy.linalg

    assert result.ok
    expected = scipy.linalg.solve_continuous_lyapunov(A, -B @ B.T)
    np.testing.assert_allclose(X, expected, rtol=1e-10, atol=1e-12)
    ```

## A banded system: ADI

When $A$ is banded with known spectral bounds, the alternating-direction implicit (ADI)
iteration solves the same equation with shifted banded solves along each axis. Its
shifts come from the bounds, and it runs until the residual meets the tolerance you
give. Here $A$ is tridiagonal with $n = 1000$, so $X$ has $10^6$ entries and
$A \oplus A$ would have $10^{12}$.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
n = 1000
main, off = np.full(n, -4.0), np.full(n - 1, 1.0)  # eigenvalues in (-6, -2)
B = rng.standard_normal((n, 2))

a = stx.banded((off, main, off), (-1, 0, 1))
K = stx.kron_sum(a, a)
spectrum = (-6.0, -2.0)
adi = stx.ADI(bounds=(spectrum, spectrum), rtol=1e-10)


@jax.jit
def gramian(c):
    return stx.compute(stx.solve(K, c, method=adi), limits=stx.Limits(form=0))


result = gramian(jnp.asarray(-B @ B.T).reshape(-1))
print(result.status_name, int(result.diagnostics.iterations))
```

```text
OK 8
```

**What Structax did.** Eight ADI steps, each a pair of shifted tridiagonal solves along
the rows and columns of $X$, $O(n^2)$ work per step. The shifts came from the spectral
bounds you gave, and the iteration stopped once the residual met `rtol`. The whole
solve compiles under `jax.jit`.

??? success "Checked by the residual of the Lyapunov equation"

    $AX + XA^\top + BB^\top$, with the tridiagonal $A$ applied by shifting rows.

    ```python
    X = np.asarray(result.value).reshape(n, n)
    AX = main[:, None] * X + np.r_[X[1:], np.zeros((1, n))] + np.r_[np.zeros((1, n)), X[:-1]]
    residual = AX + AX.T + B @ B.T
    assert result.ok
    assert np.linalg.norm(residual) <= 1e-9 * np.linalg.norm(B @ B.T)
    ```

## A finite horizon: Van Loan's block exponential

Over a horizon $t$, the controllability Gramian is an integral,

$$
W(t) = \int_0^t e^{sA} Q\, e^{sA^\top}\, \mathrm{d}s, \qquad Q = BB^\top,
$$

and it needs no stability. Van Loan's construction reads it off one matrix
exponential: with $M = \begin{bmatrix} A & Q \\ 0 & -A^\top \end{bmatrix}$ and
$E = e^{tM}$, $W(t) = E_{12}\, e^{tA^\top}$. Here the system is a damped mass on a
spring, pushed by a force, over $t = 2$.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
stiffness, damping, t = 4.0, 0.5, 2.0
A = np.array([[0.0, 1.0], [-stiffness, -damping]])  # state: position, velocity
B = np.array([[0.0], [1.0]])  # the force moves the velocity
Q = B @ B.T

a, q = stx.dense(A), stx.dense(Q)
M = stx.block([[a, q], [None, -a.H]])
top, bottom = stx.select(np.arange(2), 4), stx.select(np.arange(2, 4), 4)
query = top @ stx.exp(t * M) @ bottom.H @ stx.exp(t * a.H) @ np.eye(2)
W = stx.compute(query, limits=stx.Limits(form=16)).unwrap()
print(np.round(W, 6))
```

```text
[[0.144902 0.0253  ]
 [0.0253   0.671983]]
```

**What Structax did.** `Limits(form=16)` allowed the $4 \times 4$ block matrix $M$ to
be formed; the plan took its Schur form, evaluated the exponential there, and applied
the selections and the second exponential as products. No quadrature is involved.

??? success "The same by hand, through the Lyapunov identity"

    Differentiating $e^{sA} Q e^{sA^\top}$ and integrating from $0$ to $t$ gives
    $AW + WA^\top = e^{tA} Q e^{tA^\top} - Q$, which $W$ must satisfy exactly.

    ```python
    from scipy.linalg import expm

    E = expm(t * A)
    np.testing.assert_allclose(A @ W + W @ A.T, E @ Q @ E.T - Q, atol=1e-12)
    ```

## References

- R. H. Bartels and G. W. Stewart, *Solution of the matrix equation AX + XB = C*
  (Algorithm 432), Communications of the ACM 1972.
  [doi:10.1145/361573.361582](https://doi.org/10.1145/361573.361582)
- E. L. Wachspress, *Iterative solution of the Lyapunov matrix equation*, Applied
  Mathematics Letters 1988.
  [doi:10.1016/0893-9659(88)90183-8](https://doi.org/10.1016/0893-9659%2888%2990183-8)
- C. F. Van Loan, *Computing integrals involving the matrix exponential*, IEEE
  Transactions on Automatic Control 1978.
  [doi:10.1109/TAC.1978.1101743](https://doi.org/10.1109/TAC.1978.1101743)
- V. Simoncini, *Computational methods for linear matrix equations*, SIAM Review 2016.
  [doi:10.1137/130912839](https://doi.org/10.1137/130912839)

## Next

- [Kalman smoothing](kalman-smoothing.md): linear-Gaussian state-space models as one
  block-tridiagonal precision.
- [Poisson equation](poisson.md): another Kronecker sum, solved with fast transforms.
- [Tensor trains](tensor-trains.md): Kronecker sums in many dimensions.
