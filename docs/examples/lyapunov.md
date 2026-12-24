<!-- generated-from: notebooks/lyapunov.py -->

# Lyapunov equations and Gramians without the n² × n² system

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/lyapunov.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/lyapunov.ipynb){ .md-button .notebook-download download="lyapunov.ipynb" }

</div>

A stable linear system $\dot x = Ax + Bu$ is driven by a few inputs $u(t)$. Some
directions of the state respond strongly to them, others hardly at all. The
controllability Gramian

$$
X = \int_0^\infty e^{sA} B B^\top e^{sA^\top}\, \mathrm{d}s
$$

makes this precise: the least input energy $\int \|u\|^2\,\mathrm{d}t$ that steers
the state from rest to $x$ is $x^\top X^{-1} x$. Eigenvectors of $X$ with large
eigenvalues are directions the inputs reach cheaply; those with tiny eigenvalues
are practically unreachable. Balanced truncation, sensor placement and
minimum-energy control all start from $X$.

Differentiating under the integral shows that $X$ solves the Lyapunov equation

$$
AX + XA^\top + BB^\top = 0
\quad\Longleftrightarrow\quad
(A \otimes I + I \otimes A)\,\operatorname{vec}(X) = -\operatorname{vec}(BB^\top),
$$

a linear system with the Kronecker sum $A \oplus A$ of size $n^2 \times n^2$. Write
it that way and Structax solves it without forming that matrix: by Bartels–Stewart
on one Schur form of $A$ when $A$ is dense, or by alternating-direction implicit
(ADI) iteration with banded solves when $A$ is banded. Over a finite horizon the
Gramian is an integral of matrix exponentials, which Van Loan's block construction
turns into a single exponential.

The notebook runs on a CPU. A GPU is optional, for larger problem sizes: JAX runs the
Bartels–Stewart Schur step on the CPU, while ADI's banded solves run on the GPU.

It uses `stx.kron_sum`, `stx.dense`, `stx.banded`, `stx.block`,
`stx.selection`, `stx.expm`, `stx.methods.ADI`, `stx.state_space.van_loan_step`,
`stx.explain`, `stx.cost` and `stx.results` ([Operators](../reference/operators.md),
[Structures](../reference/structures.md), [Methods](../reference/methods.md),
[Riccati equations and control](../reference/riccati.md),
[Planning](../reference/planning.md)).

```python
import functools

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

import structax as stx

jax.config.update("jax_enable_x64", True)
```

## A dense system: Bartels–Stewart

Take $n = 200$ states driven by $m = 2$ inputs, with a random $A$ shifted to be
stable. $A \oplus A$ has $4 \times 10^4$ rows and would have $1.6 \times 10^9$
entries.

```python
rng = np.random.default_rng(0)
n, m = 200, 2
A = rng.standard_normal((n, n)) / np.sqrt(n) - 2 * np.eye(n)
B = rng.standard_normal((n, m))


no_dense = stx.Limits(max_dense_entries=0)  # never form the n² × n² Kronecker sum


def lyapunov(a, B):
    """vec(X) with A X + X Aᵀ + B Bᵀ = 0, for an operator a = A: (A ⊕ A)⁻¹ vec(−BBᵀ)."""
    return stx.inv(stx.kron_sum(a, a)) @ (-B @ B.T).reshape(-1)


query = lyapunov(stx.dense(A), B)
print(stx.explain(query, limits=no_dense, brief=True))
print(stx.cost(query, limits=no_dense))


@jax.jit
@stx.compute(limits=no_dense)
def dense_gramian(A, B):
    return lyapunov(stx.dense(A), B)


X = np.asarray(dense_gramian(jnp.asarray(A), jnp.asarray(B))).reshape(n, n)
```

```text
solve(K, y)
  solve_sylvester_schur  (K)
    schur_factorization  (K.terms[0].factors[0])
    schur_factorization  (K.terms[0].factors[0])  [shared]
stage       |     flops | stored entries | depth
factor      | 120000000 |         240001 |     1
solve(K, y) |  56604001 |         681603 |    11
checks      |  16760034 |         560050 |    55
```

The planner recognized the Kronecker sum as a Sylvester operator,
computed one real Schur form $A = UTU^\top$ (shared by both terms), and solved the
triangular Sylvester equation in the Schur basis: $O(n^3)$, about
$1.8 \times 10^8$ flops in all. A dense solve with $A \oplus A$ would take $O(n^6)$,
about $2 \times 10^{13}$ flops. Under `jax.jit` the whole solve compiles once; a new
$A$ or $B$ of the same shape reuses it.

??? success "Checked against SciPy's Bartels–Stewart solver"

    ```python
    expected = scipy.linalg.solve_continuous_lyapunov(A, -B @ B.T)
    np.testing.assert_allclose(X, expected, rtol=1e-10, atol=1e-12)
    print("X matches scipy.linalg.solve_continuous_lyapunov: True")
    ```

    ```text
    X matches scipy.linalg.solve_continuous_lyapunov: True
    ```

The Gramian answers the energy question directly. Its eigenvalues
$\lambda_1 \ge \lambda_2 \ge \cdots$ are the reachability of its eigenvectors: the
energy to reach the unit vector along the $k$-th eigenvector is $1/\lambda_k$.

```python
reach = np.linalg.eigvalsh(X)[::-1]
print(f"energy to reach the easiest direction: {1 / reach[0]:.2f}")
print("the 10th easiest costs over 10⁴ times as much:", bool(reach[0] / reach[9] > 1e4))
print("the 20th easiest costs over 10⁸ times as much:", bool(reach[0] / reach[19] > 1e8))
```

```text
energy to reach the easiest direction: 0.02
the 10th easiest costs over 10⁴ times as much: True
the 20th easiest costs over 10⁸ times as much: True
```

Two inputs cannot push 200 states around evenly. Most of the state space is
reachable only at enormous cost, which is what the last section of this notebook
exploits.

## A banded system: ADI

When $A$ is banded with known spectral bounds, ADI solves the same equation with
shifted banded solves along each axis:

$$
(A + p_k I)\,X_{k+1/2} = -BB^\top - X_k(A^\top - p_k I), \qquad
X_{k+1}(A^\top + p_k I) = -BB^\top - (A - p_k I)X_{k+1/2}.
$$

Each step multiplies the error by a rational function of the eigenvalues of $A$,
which the shifts $p_k$ make small over the whole spectrum. Structax picks the shifts
from the bounds you give, and runs until the residual meets the tolerance. Here $A$
is tridiagonal with $n = 1000$, so $X$ has $10^6$ entries and $A \oplus A$ would
have $10^{12}$.

```python
rng = np.random.default_rng(1)
n_banded = 1000
main, off = np.full(n_banded, -4.0), np.full(n_banded - 1, 1.0)  # eigenvalues in (-6, -2)
B_banded = rng.standard_normal((n_banded, 2))
a_banded = stx.banded((off, main, off), (-1, 0, 1))
rhs = jnp.asarray(-B_banded @ B_banded.T).reshape(-1)


@functools.partial(jax.jit, static_argnames=("bounds", "rtol"))
def banded_gramian(c, bounds=(-6.0, -2.0), rtol=1e-10):
    """The ADI solve with its status and diagnostics, which this section reads."""
    from scipy.special import ellipj, ellipk

    # Symmetric intervals [−b, −a] and [a, b] give opposite elliptic shifts.
    b, a = -bounds[0], -bounds[1]
    ratio = (a + b) ** 2 / (4 * a * b)
    count = int(np.ceil(np.log(16 * ratio) * np.log(4 * b / (a * rtol)) / np.pi**2))
    parameter = 1 - (a / b) ** 2
    nodes = (np.arange(count) + 0.5) * ellipk(parameter) / count
    shifts = b * ellipj(nodes, parameter)[2]
    adi = stx.methods.ADI(shifts=((-shifts).tolist(), shifts.tolist()))
    K = stx.kron_sum(a_banded, a_banded)
    return stx.results(stx.solve(K, c, method=adi), limits=no_dense)


result_banded = banded_gramian(rhs)
X_banded = np.asarray(result_banded.value).reshape(n_banded, n_banded)
print(result_banded.status_name, int(result_banded.diagnostics.iterations))
```

```text
OK 8
```

The solve took eight ADI steps, each a pair of shifted tridiagonal solves along the rows
and columns of $X$, with $O(n^2)$ work per step. The shifts came from the spectral
bounds and requested accuracy. The whole solve compiles
under `jax.jit`.

??? success "Checked by the residual of the Lyapunov equation"

    ```python
    def lyapunov_residual(X):
        """‖A X + X Aᵀ + B Bᵀ‖ / ‖B Bᵀ‖, with the tridiagonal A applied by shifting rows."""
        shifted = np.r_[X[1:], np.zeros((1, n_banded))] + np.r_[np.zeros((1, n_banded)), X[:-1]]
        AX = main[:, None] * X + shifted
        forcing = B_banded @ B_banded.T
        return np.linalg.norm(AX + AX.T + forcing) / np.linalg.norm(forcing)


    assert result_banded.ok
    assert lyapunov_residual(X_banded) <= 1e-9
    print("relative residual below 1e-9: True")
    ```

    ```text
    relative residual below 1e-9: True
    ```

### How the spectral bounds set the pace

The bounds are a promise about where the eigenvalues of $A$ lie, here in
$(-6, -2)$. Looser bounds are still correct, but the shifts must then cover a wider
interval, and each step reduces the error less. Run ADI to a range of tolerances
with three choices of bounds and measure the residual independently. Each
combination is a static setting, compiled once.

```python
tolerances = [1e-8, 1e-9, 1e-10, 1e-11, 1e-12]
choices = {
    "(−6, −2), tight": (-6.0, -2.0),
    "(−20, −0.5)": (-20.0, -0.5),
    "(−200, −0.05)": (-200.0, -0.05),
}
adi_runs = {}
for label, bounds in choices.items():
    runs = []
    for rtol in tolerances:
        solution = banded_gramian(rhs, bounds=bounds, rtol=rtol)
        assert solution.ok
        residual = lyapunov_residual(np.asarray(solution.value).reshape(n_banded, n_banded))
        runs.append((int(solution.diagnostics.iterations), residual))
    adi_runs[label] = runs

steps_to_1e10 = {label: runs[2][0] for label, runs in adi_runs.items()}
print(
    "every run met its tolerance:",
    all(r <= t for runs in adi_runs.values() for (_, r), t in zip(runs, tolerances)),
)
print("looser bounds need more steps:", bool(np.all(np.diff(list(steps_to_1e10.values())) > 0)))
```

```text
every run met its tolerance: True
looser bounds need more steps: True
```

![ADI converges geometrically, faster with tighter spectral bounds](../figures/examples/lyapunov-adi-light.svg#only-light)
![ADI converges geometrically, faster with tighter spectral bounds](../figures/examples/lyapunov-adi-dark.svg#only-dark)

Each curve is close to a straight line: ADI removes a fixed fraction of the error per
step, set by how well a rational function with the chosen shifts can be small on
the promised interval. That depends only on the ratio of its ends, $3$ for the
tight bounds and $4000$ for the loosest, and the number of steps grows only like
the logarithm of that ratio: an interval over a thousand times wider costs about
four times as many steps. The steps themselves are banded solves, so even the
slowest run here does $O(n^2)$ work per step on a matrix with $10^{12}$ entries.

## Why a few columns suffice: eigenvalue decay

The right-hand side $BB^\top$ has rank 2, and each ADI step applies a rational
function of $A$ to it. So after $k$ steps the iterate has rank at most $2k$, and its
accuracy is the accuracy of the best rank-$2k$ approximation that ADI can find. For
that to work at all, the eigenvalues of $X$ must fall fast, and they do.

```python
reach_banded = np.linalg.eigvalsh(X_banded)[::-1]
decay = {
    "dense A, n = 200": reach / reach[0],
    "tridiagonal A, n = 1000": reach_banded / reach_banded[0],
}
for label, values in decay.items():
    print(f"{label}: eigenvalues above 1e-12 λ₁ fewer than 30:", bool(np.sum(values > 1e-12) < 30))
```

```text
dense A, n = 200: eigenvalues above 1e-12 λ₁ fewer than 30: True
tridiagonal A, n = 1000: eigenvalues above 1e-12 λ₁ fewer than 30: True
```

![The Gramian&#x27;s eigenvalues fall geometrically](../figures/examples/lyapunov-decay-light.svg#only-light)
![The Gramian&#x27;s eigenvalues fall geometrically](../figures/examples/lyapunov-decay-dark.svg#only-dark)

Both Gramians lose one to two decades per pair of eigenvalues and reach machine
precision within the first 17 to 27 of their 200 or 1000 eigenvalues. A factor $Z$
with a few dozen columns, $X \approx ZZ^\top$, therefore holds $X$ to full accuracy,
which is what low-rank ADI and `stx.riccati.solve_lyapunov_factor` compute for large
structured $A$ without ever storing the $n \times n$ matrix. The eigenvalues come in
pairs, most clearly for the tridiagonal $A$, because $B$ has two columns: each pair is
one more step of the same rational approximation.

## A finite horizon: Van Loan's block exponential

Over a horizon $t$, the controllability Gramian is a finite integral,

$$
W(t) = \int_0^t e^{sA} Q\, e^{sA^\top}\, \mathrm{d}s, \qquad Q = BB^\top,
$$

and it needs no stability. Van Loan's construction reads it off one matrix
exponential: with $M = \begin{bmatrix} A & Q \\ 0 & -A^\top \end{bmatrix}$ and
$E = e^{tM}$, $W(t) = E_{12}\, e^{tA^\top}$. Here the system is a damped mass on a
spring, pushed by a force, over $t = 2$.

```python
stiffness, damping, t = 4.0, 0.5, 2.0
A_spring = np.array([[0.0, 1.0], [-stiffness, -damping]])  # state: position, velocity
B_spring = np.array([[0.0], [1.0]])  # the force moves the velocity
Q = B_spring @ B_spring.T

a, q = stx.dense(A_spring), stx.dense(Q)
M = stx.block([[a, q], [None, -a.H]])
top, bottom = stx.selection(np.arange(2), 4), stx.selection(np.arange(2, 4), 4)
query = top @ stx.expm(t * M) @ bottom.H @ stx.expm(t * a.H) @ np.eye(2)
W = stx.compute(query, limits=stx.Limits(max_dense_entries=16))
print(np.round(W, 6))
```

```text
[[0.144902 0.0253  ]
 [0.0253   0.671983]]
```

`Limits(max_dense_entries=16)` allowed the $4 \times 4$ block
matrix $M$ to be formed; the plan took its Schur form, evaluated the exponential
there, and applied the selections and the second exponential as products. No
quadrature is involved. Pushing the velocity directly makes the velocity variance
$W_{22} \approx 0.67$ far larger than the position variance $W_{11} \approx 0.14$.

`stx.state_space.van_loan_step` packages the same construction for stochastic
differential equations: it returns the transition $e^{tA}$ and the covariance $W(t)$
for one or many intervals at once. Its `.results` form keeps a status for each
interval, which is read here.
Over longer horizons $W(t)$ grows towards the infinite-horizon Gramian $X$, which
solves the Lyapunov equation of the first section.

```python
horizons = jnp.array([2.0, 5.0, 10.0, 40.0])
van_loan_step = jax.jit(stx.state_space.van_loan_step.results)
steps = van_loan_step(jnp.asarray(A_spring), jnp.asarray(Q), horizons)
transitions, covariances = steps.value
X_spring = scipy.linalg.solve_continuous_lyapunov(A_spring, -Q)
print("van_loan_step status for every horizon:", [stx.Status(int(s)).name for s in steps.status])
print(
    "its W(2) matches the block exponential to 1e-12:",
    bool(np.abs(covariances[0] - W).max() < 1e-12),
)
for horizon, covariance in zip(horizons, covariances):
    print(f"t = {float(horizon):4.0f}: ‖W(t) − X‖ = {np.abs(covariance - X_spring).max():.1e}")
```

```text
van_loan_step status for every horizon: ['OK', 'OK', 'OK', 'OK']
its W(2) matches the block exponential to 1e-12: True
t =    2: ‖W(t) − X‖ = 3.3e-01
t =    5: ‖W(t) − X‖ = 7.4e-02
t =   10: ‖W(t) − X‖ = 6.1e-03
t =   40: ‖W(t) − X‖ = 1.8e-09
```

??? success "The same by hand, through the Lyapunov identity"

    ```python
    # Differentiating e^{sA} Q e^{sAᵀ} and integrating from 0 to t gives
    # A W + W Aᵀ = e^{tA} Q e^{tAᵀ} − Q, which W must satisfy exactly.
    E = scipy.linalg.expm(t * A_spring)
    np.testing.assert_allclose(A_spring @ W + W @ A_spring.T, E @ Q @ E.T - Q, atol=1e-12)
    np.testing.assert_allclose(transitions[0], E, atol=1e-12)
    print("W(2) satisfies A W + W Aᵀ = e^{tA} Q e^{tAᵀ} − Q: True")
    ```

    ```text
    W(2) satisfies A W + W Aᵀ = e^{tA} Q e^{tAᵀ} − Q: True
    ```

## References

- R. H. Bartels and G. W. Stewart, *Solution of the matrix equation AX + XB = C*
  (Algorithm 432), Commun. ACM 15 (1972).
  [doi:10.1145/361573.361582](https://doi.org/10.1145/361573.361582)
- E. L. Wachspress, *Iterative solution of the Lyapunov matrix equation*, Appl. Math.
  Lett. 1 (1988).
  [doi:10.1016/0893-9659(88)90183-8](https://doi.org/10.1016/0893-9659%2888%2990183-8)
- T. Penzl, *A cyclic low-rank Smith method for large sparse Lyapunov equations*,
  SIAM J. Sci. Comput. 21 (1999).
  [doi:10.1137/S1064827598347666](https://doi.org/10.1137/S1064827598347666)
- C. F. Van Loan, *Computing integrals involving the matrix exponential*, IEEE Trans.
  Automat. Control 23 (1978).
  [doi:10.1109/TAC.1978.1101743](https://doi.org/10.1109/TAC.1978.1101743)
- B. C. Moore, *Principal component analysis in linear systems: controllability,
  observability, and model reduction*, IEEE Trans. Automat. Control 26 (1981).
  [doi:10.1109/TAC.1981.1102568](https://doi.org/10.1109/TAC.1981.1102568)
- V. Simoncini, *Computational methods for linear matrix equations*, SIAM Rev. 58
  (2016). [doi:10.1137/130912839](https://doi.org/10.1137/130912839)

## Next

- [Kalman smoothing](kalman-smoothing.md): linear-Gaussian state-space models as one
  block-tridiagonal precision.
- [Generalized pencils and differentiable LQR](dynamical-systems-lqr.md): Gramian
  factors and Hankel singular values.
- [Poisson's equation](poisson.md): another Kronecker sum, solved with fast
  transforms.
