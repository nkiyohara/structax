<!-- generated-from: notebooks/stiff_pdes.py -->

# Stiff PDEs and exponential integrators

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/stiff_pdes.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/stiff_pdes.ipynb){ .md-button .notebook-download download="stiff_pdes.ipynb" }

</div>

A parabolic PDE discretized in space becomes a large system of ODEs
$u' = Au + N(u)$. The linear part $A$ carries the diffusion and is stiff: its
eigenvalues grow like $h^{-2}$ with the mesh width, so an explicit method must take
steps of order $h^2$. An exponential integrator treats $A$ exactly, through the
matrix exponential and the related functions

$$
\varphi_0(z) = e^z, \qquad
\varphi_1(z) = \frac{e^z - 1}{z}, \qquad
\varphi_2(z) = \frac{e^z - 1 - z}{z^2},
$$

and is free to choose its step for accuracy alone. None of these matrices is ever
formed: each step needs only their action on a few vectors. This notebook builds the
operator of an advection–diffusion–reaction problem on the unit square, evaluates
those actions, and checks the results against dense SciPy computations.

The notebook uses `stx.structures.tridiagonal_toeplitz`, `stx.banded`, `stx.kron_sum`,
`stx.expm`, `stx.inv`, `stx.linalg.phi_sum` with `stx.methods.TaylorExp`, and
`stx.methods.LanczosFunction` and `stx.methods.ArnoldiFunction`.

The problem sizes are chosen to run in seconds on a CPU. A GPU is optional: on a
Colab GPU runtime (*Runtime → Change runtime type*), raise `n` below and every
matrix-free cell scales with it; the dense SciPy checks are the part to switch off.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

import structax as stx

jax.config.update("jax_enable_x64", True)
```

## The operator as a Kronecker sum

Take $u_t = \nu \Delta u - \mathbf{b} \cdot \nabla u$ on $(0, 1)^2$ with zero
boundary values, on an $n \times n$ grid of interior points with spacing
$h = 1/(n+1)$. Each axis contributes a tridiagonal matrix: the second difference
for diffusion, and an upwind first difference for advection with speed $b > 0$,

$$
L(\nu, b) = \frac{\nu}{h^2} \operatorname{tridiag}(1, -2, 1)
- \frac{b}{h} \operatorname{tridiag}(-1, 1, 0),
$$

where $\operatorname{tridiag}(l, d, u)$ has $l$, $d$ and $u$ on its sub-, main and
superdiagonal. On the row-major grid the two-dimensional operator is the Kronecker sum
$A = L_x \oplus L_y = L_x \otimes I + I \otimes L_y$. `stx.kron_sum` stores the two
$n \times n$ factors, not the $n^2 \times n^2$ matrix. The pure diffusion operator
$D = T \oplus T$, with $T = L(\nu, 0)$, is the same construction with a symmetric
`stx.structures.tridiagonal_toeplitz` factor.

```python
n = 24
h = 1.0 / (n + 1)
nu, bx, by = 0.005, 1.0, 0.5


def upwind(nu, b, xp=jnp):
    """The one-dimensional advection–diffusion stencil, as a banded operator."""
    lower = xp.full(n - 1, nu / h**2 + b / h)
    main = xp.full(n, -2 * nu / h**2 - b / h)
    upper = xp.full(n - 1, nu / h**2)
    return stx.banded([lower, main, upper], [-1, 0, 1])


def advection_diffusion(nu, bx, by, xp=jnp):
    return stx.kron_sum(upwind(nu, bx, xp), upwind(nu, by, xp))


A = advection_diffusion(nu, bx, by)
D = stx.kron_sum(
    *2 * [stx.structures.tridiagonal_toeplitz(n, diagonal=-2 * nu / h**2, off_diagonal=nu / h**2)]
)


def dense_upwind(nu, b):
    return (
        np.diag(np.full(n - 1, nu / h**2 + b / h), -1)
        + np.diag(np.full(n, -2 * nu / h**2 - b / h))
        + np.diag(np.full(n - 1, nu / h**2), 1)
    )


eye = np.eye(n)
A_dense = np.kron(dense_upwind(nu, bx), eye) + np.kron(eye, dense_upwind(nu, by))
D_dense = np.kron(dense_upwind(nu, 0.0), eye) + np.kron(eye, dense_upwind(nu, 0.0))

x = np.arange(1, n + 1) * h
X, Y = np.meshgrid(x, x, indexing="ij")
u0 = jnp.asarray(np.exp(-((X - 0.3) ** 2 + (Y - 0.3) ** 2) / 0.01).ravel())

print("unknowns:", A.shape[0])
print("cell Péclet number b h / (2ν):", bx * h / (2 * nu))
for name, op, dense in [("A", A, A_dense), ("D", D, D_dense)]:
    product = stx.compute(op @ u0)
    print(f"{name} u0 matches the dense matrix:", bool(np.allclose(product, dense @ u0)))
```

```text
unknowns: 576
cell Péclet number b h / (2ν): 4.0
A u0 matches the dense matrix: True
D u0 matches the dense matrix: True
```

A cell Péclet number above one is why the advection term is differenced upwind: a
centred difference would oscillate. The price is a strongly non-normal matrix. The
eigenvalues of $L_x$ are real, but its subdiagonal is nine times its superdiagonal,
so the diagonal similarity that symmetrizes it has entries spanning
$3^{n-1} \approx 10^{11}$, and its eigenvectors are nearly parallel. Stiffness is
read off the spectral radius: explicit Euler on $u' = Au$ is stable only for steps
below about $2 / \rho(A)$.

```python
eigenvalues, vectors = np.linalg.eig(dense_upwind(nu, bx))
# Exact spectral radius of L(nu, b) from its tridiagonal Toeplitz eigenvalues (avoids
# dense eigvals on the 576 × 576 non-normal sum, whose eigenvector cond exceeds 10^19).
rho = sum(
    2 * nu / h**2 + b / h + 2 * np.sqrt((nu / h**2) * (nu / h**2 + b / h)) * np.cos(np.pi / (n + 1))
    for b in (bx, by)
)
print("eigenvalues of L_x are real:", bool(np.abs(eigenvalues.imag).max() < 1e-8))
print("eigenvector condition number of L_x > 1e8:", bool(np.linalg.cond(vectors) > 1e8))
print(f"explicit Euler step limit 2 / ρ(A) = {2 / rho:.4f}")
```

```text
eigenvalues of L_x are real: True
eigenvector condition number of L_x > 1e8: True
explicit Euler step limit 2 / ρ(A) = 0.0243
```

## Exact diffusion through the sine basis

For the symmetric operator $D$ no approximation is needed. Both factors are
diagonalized by the discrete sine transform, so $e^{tD}$ is a transform, a scaling
by $e^{t(\lambda_i + \lambda_j)}$ and an inverse transform. The plan states it.

```python
t = 0.2
print(stx.explain(stx.expm(t * D) @ u0, brief=True))


@jax.jit
@stx.compute
def diffuse(u):
    return stx.expm(t * D) @ u


diffused = diffuse(u0)
reference = expm(t * D_dense) @ np.asarray(u0)
error = np.abs(diffused - reference).max() / np.abs(reference).max()
print("e^{tD} u0 matches SciPy expm to 1e-12:", bool(error < 1e-12))
```

```text
apply(K, y)
  through_a_form  (K)
    matrix_function_of_eigen  (K)
      separate_eigen_axes  (K.operand)
        separate_with_identity  (K.operand.terms[0].factors[1], K.operand.terms[0].factors[0])
          diagonalize_tridiagonal_toeplitz  (K.operand.terms[0].factors[0])
        separate_with_identity  (K.operand.terms[0].factors[1], K.operand.terms[0].factors[0])  [shared]
      diagonal_stored  (the eigenvalues of K.operand)
    apply_product  (K)
      apply_kron  (the eigenvectors of K)
        apply_leaf  (the common basis of K.operand.terms[0].factors[1] and K.operand.terms[0].factors[0])
      apply_leaf  (the eigenvalues of K)
e^{tD} u0 matches SciPy expm to 1e-12: True
```

The inverse of the flow is $e^{-tD}$, the backward heat equation. `stx.inv` keeps it
as the inverse of an exponential, and the planner solves with it in the same
eigenbasis, dividing by $e^{t(\lambda_i + \lambda_j)}$ instead of multiplying. The
forward data here are exact, so the original bump comes back. With noisy data the
division by factors as small as $e^{-8\nu t / h^2}$ is what makes the backward
problem ill-posed. The plan still checks the answer: it applies $e^{tD}$ to the
result and compares with the data it was given.

```python
@jax.jit
@stx.compute
def undiffuse(u):
    return stx.inv(stx.expm(t * D)) @ u


backward = undiffuse(diffused)
print("e^{-tD} e^{tD} u0 recovers u0 to 1e-10:", bool(np.abs(backward - u0).max() < 1e-10))
print(f"amplification of the backward flow below e^(8νt/h²) ≈ {np.exp(8 * nu * t / h**2):.0f}")
```

```text
e^{-tD} e^{tD} u0 recovers u0 to 1e-10: True
amplification of the backward flow below e^(8νt/h²) ≈ 148
```

## The non-normal flow from Taylor actions

The advection–diffusion operator $A$ has no fast eigenbasis, and its eigenvectors
are too ill-conditioned to use. `stx.linalg.phi_sum` evaluates
$\varphi_0(M)B_0 + \varphi_1(M)B_1 + \cdots + \varphi_p(M)B_p$ by a scaled Taylor
series that touches $M$ only through products with vectors. With a single right-hand
side it is the exponential action $e^{tA}u_0$.

```python
taylor = stx.methods.TaylorExp(rtol=1e-12, max_terms=40, num_substeps=16)


@jax.jit
@stx.compute
def advect(u):
    return stx.linalg.phi_sum(t * A, u, method=taylor)


advected = advect(u0)
reference = expm(t * A_dense) @ np.asarray(u0)
error = np.abs(advected - reference).max() / np.abs(reference).max()
print("e^{tA} u0 matches SciPy expm to 1e-12:", bool(error < 1e-12))
```

```text
e^{tA} u0 matches SciPy expm to 1e-12: True
```

## Krylov actions: Lanczos and Arnoldi

A Krylov method projects onto $\mathcal{K}_m = \operatorname{span}\{b, Mb, \ldots,
M^{m-1}b\}$ and returns $\|b\|\, Q_m f(H_m) e_1$, where $H_m = Q_m^* M Q_m$ is small.
For the symmetric $D$, $H_m$ is tridiagonal and `stx.methods.LanczosFunction` builds it by a
three-term recurrence; for the non-normal $A$, `stx.methods.ArnoldiFunction` orthogonalizes
against the whole basis and $H_m$ is upper Hessenberg.

Run each with a fixed number of steps $m$ and compare with the dense exponential.
The default tolerance would report the early, unconverged values as `NOT_CONVERGED`,
with a NaN value; a loose `rtol` accepts them, which is what a convergence study
needs. The sweep runs on the NumPy backend, where each new $m$ is a new plan but no
new compilation; a new $t$, passed as an array, is not even a new plan. Advection
makes $\|A\|$ four times $\|D\|$, so Arnoldi is run twice: at the same $t$, and at
the $t$ that gives $tA$ the norm of $tD$.

```python
steps = list(range(2, 17, 2))
start = np.asarray(u0)
with stx.use_backend("numpy"):
    D_np = stx.kron_sum(
        *2
        * [stx.structures.tridiagonal_toeplitz(n, diagonal=-2 * nu / h**2, off_diagonal=nu / h**2)]
    )
    A_np = advection_diffusion(nu, bx, by, np)
    runs = {
        "Lanczos, t D": (D_np, D_dense, np.asarray(t), stx.methods.LanczosFunction),
        "Arnoldi, t A": (A_np, A_dense, np.asarray(t), stx.methods.ArnoldiFunction),
        "Arnoldi, (t/4) A": (A_np, A_dense, np.asarray(t / 4), stx.methods.ArnoldiFunction),
    }
    krylov = {}
    for label, (op, dense, span, Method) in runs.items():
        exact = expm(span * dense) @ start
        krylov[label] = [
            np.linalg.norm(
                stx.compute(
                    stx.apply(stx.expm(span * op), start, method=Method(num_steps=m, rtol=1e3))
                )
                - exact
            )
            / np.linalg.norm(exact)
            for m in steps
        ]
        print(f"{label:>16}: ‖tM‖₂ = {np.linalg.norm(span * dense, 2):4.1f}", end=", ")
        print(f"error at m = {steps[-1]} below 1e-10: {bool(krylov[label][-1] < 1e-10)}")
```

```text
    Lanczos, t D: ‖tM‖₂ =  5.0, error at m = 16 below 1e-10: True
    Arnoldi, t A: ‖tM‖₂ = 19.9, error at m = 16 below 1e-10: False
Arnoldi, (t/4) A: ‖tM‖₂ =  5.0, error at m = 16 below 1e-10: True
```

![Krylov approximations of the exponential action against the subspace dimension](../figures/examples/stiff-pdes-krylov-light.svg#only-light)
![Krylov approximations of the exponential action against the subspace dimension](../figures/examples/stiff-pdes-krylov-dark.svg#only-dark)

Krylov errors for $e^{tM}b$ decay superlinearly once $m$ passes a threshold set by
the size of $tM$: roughly $\|tM\|$ for a general matrix, and roughly
$\sqrt{\|tM\|}$ for a symmetric negative semidefinite one. At equal norm, Arnoldi on
the non-normal $tA/4$ trails Lanczos on $tD$ by about four steps; at the full step
$t$ it needs many more, mostly because $\|tA\|$ is four times larger. What
non-normality rules out is the eigenvector route: with an eigenvector condition
number beyond $10^8$, $V e^{t\Lambda} V^{-1} b$ would lose most of its digits. Long
horizons are therefore split into steps short enough for a modest $m$, which is what
an exponential integrator does anyway.

## Exponential time differencing for a reaction–diffusion system

Add a logistic reaction, $u_t = \nu\Delta u - \mathbf{b}\cdot\nabla u + r\,u(1-u)$,
so that $u' = Au + N(u)$ with $N(u) = r\,u(1-u)$. Variation of constants gives the
exact step
$u(t_{k+1}) = e^{\tau A}u(t_k) + \int_0^\tau e^{(\tau - s)A} N(u(t_k + s))\,ds$,
and interpolating $N$ in the integral gives the exponential time differencing
schemes:

$$
\begin{aligned}
\text{ETD1:}\quad u_{k+1} &= \varphi_0(\tau A)\,u_k + \tau\,\varphi_1(\tau A)\,N_k, \\
\text{ETD2:}\quad u_{k+1} &= \varphi_0(\tau A)\,u_k + \tau\,\varphi_1(\tau A)\,N_k
  + \tau\,\varphi_2(\tau A)\,(N_k - N_{k-1}).
\end{aligned}
$$

Each step is one call to `stx.linalg.phi_sum` with two or three right-hand sides; the
three $\varphi$ functions share one Taylor recurrence. ETD2 is a two-step method,
started here with one ETD1 step.

```python
rate, final = 10.0, 0.4
stepper = stx.methods.TaylorExp(rtol=1e-12, max_terms=30, num_substeps=8)


def etd(op, rate, u, count, order):
    """`count` steps of ETD1 or ETD2 for u' = op u + rate u (1 - u) up to `final`."""
    tau = final / count
    M = tau * op

    def reaction(u):
        return rate * u * (1 - u)

    def step(_, carry):
        u, previous = carry
        now = reaction(u)
        sides = (u, tau * now) if order == 1 else (u, tau * now, tau * (now - previous))
        return stx.compute(stx.linalg.phi_sum(M, *sides, method=stepper)), now

    previous = reaction(u)
    if order == 2:  # one ETD1 step supplies N_{k-1}
        u = stx.compute(stx.linalg.phi_sum(M, u, tau * previous, method=stepper))
    return jax.lax.fori_loop(order - 1, count, step, (u, previous))[0]


def explicit_euler(u, count):
    tau = final / count
    for _ in range(count):
        u = u + tau * (A_dense @ u + rate * u * (1 - u))
    return u


integrate = jax.jit(etd, static_argnums=4)
truth = integrate(A, rate, u0, 1024, 2)
counts = [4, 8, 16, 32, 64, 128]
errors = {"explicit Euler": [], "ETD1": [], "ETD2": []}
for count in counts:
    for name, u in [
        ("ETD1", integrate(A, rate, u0, count, 1)),
        ("ETD2", integrate(A, rate, u0, count, 2)),
        ("explicit Euler", explicit_euler(np.asarray(u0), count)),
    ]:
        errors[name].append(float(np.linalg.norm(u - truth) / np.linalg.norm(truth)))

for name in ("ETD1", "ETD2"):
    slope = np.polyfit(np.log(counts[-3:]), np.log(errors[name][-3:]), 1)[0]
    print(f"{name}: observed order {-slope:.2f}")
euler, first, second = (np.array(errors[k]) for k in errors)
print("explicit Euler error > 1 for τ ≥ 0.05:", bool(np.all(euler[:2] > 1)))
print("ETD1 more accurate than explicit Euler at every τ:", bool(np.all(first < euler)))
print("ETD2 more accurate than ETD1 at every τ:", bool(np.all(second < first)))
```

```text
ETD1: observed order 0.98
ETD2: observed order 1.96
explicit Euler error > 1 for τ ≥ 0.05: True
ETD1 more accurate than explicit Euler at every τ: True
ETD2 more accurate than ETD1 at every τ: True
```

![Advection–diffusion–reaction to t = 0.4: error against step size](../figures/examples/stiff-pdes-etd-light.svg#only-light)
![Advection–diffusion–reaction to t = 0.4: error against step size](../figures/examples/stiff-pdes-etd-dark.svg#only-dark)

## Sensitivities of the flow

The φ actions are differentiable in both the operator and the right-hand sides.
Their derivative is a larger φ action, through the block identity

$$
\exp\!\begin{bmatrix} M & E \\ 0 & M \end{bmatrix}
= \begin{bmatrix} e^{M} & L_{\exp}(M, E) \\ 0 & e^{M} \end{bmatrix},
$$

so the Fréchet derivative $L_{\exp}(M, E)$ costs operator products and nothing
dense. Fit the transport parameters of the linear flow: given a field observed at
time $t$, the misfit $\tfrac12\|e^{tA(\nu, b_x, b_y)}u_0 - u_{\text{obs}}\|^2$ has a
gradient in $(\nu, b_x, b_y)$, here from `jax.grad`, checked against central
differences of SciPy's dense `expm`.

```python
observed = expm(t * A_dense) @ np.asarray(u0)
guess = jnp.array([0.008, 0.8, 0.7])


def misfit(params):
    op = advection_diffusion(*params)
    u = stx.compute(stx.linalg.phi_sum(t * op, u0, method=taylor))
    return 0.5 * jnp.sum((u - observed) ** 2)


def dense_misfit(params):
    nu, bx, by = params
    op = np.kron(dense_upwind(nu, bx), eye) + np.kron(eye, dense_upwind(nu, by))
    return 0.5 * np.sum((expm(t * op) @ np.asarray(u0) - observed) ** 2)


gradient = jax.grad(misfit)(guess)
central = np.array(
    [(dense_misfit(guess + d) - dense_misfit(guess - d)) / (2 * 1e-6) for d in 1e-6 * np.eye(3)]
)
error = np.abs(np.asarray(gradient) - central).max() / np.abs(central).max()
print("gradient matches central differences of dense expm to 1e-6:", bool(error < 1e-6))
```

```text
gradient matches central differences of dense expm to 1e-6: True
```

The same derivatives flow through a whole integrator. The total mass of the
reaction–diffusion solution after eight ETD2 steps is a function of the diffusivity
and the reaction rate; `jax.grad` differentiates through the loop of φ actions,
and central differences of the same integrator agree.

```python
def mass(params):
    nu, rate = params
    return jnp.sum(etd(advection_diffusion(nu, bx, by), rate, u0, 8, 2)) * h**2


params = jnp.array([nu, rate])
gradient = jax.jit(jax.grad(mass))(params)
mass_jit = jax.jit(mass)
central = np.array(
    [(mass_jit(params + d) - mass_jit(params - d)) / (2 * 1e-6) for d in 1e-6 * np.eye(2)]
)
error = np.abs(np.asarray(gradient) - central).max() / np.abs(central).max()
print("ETD2 gradient matches central differences to 1e-6:", bool(error < 1e-6))
```

```text
ETD2 gradient matches central differences to 1e-6: True
```

## References

- S. M. Cox and P. C. Matthews, *Exponential time differencing for stiff systems*,
  J. Comput. Phys. 176 (2002).
- A.-K. Kassam and L. N. Trefethen, *Fourth-order time-stepping for stiff PDEs*,
  SIAM J. Sci. Comput. 26 (2005).
- M. Hochbruck and A. Ostermann, *Exponential integrators*, Acta Numer. 19 (2010).
- A. H. Al-Mohy and N. J. Higham, *Computing the action of the matrix exponential,
  with an application to exponential integrators*, SIAM J. Sci. Comput. 33 (2011).
- Y. Saad, *Analysis of some Krylov subspace approximations to the matrix exponential
  operator*, SIAM J. Numer. Anal. 29 (1992).
- M. Hochbruck and C. Lubich, *On Krylov subspace approximations to the matrix
  exponential operator*, SIAM J. Numer. Anal. 34 (1997).
- L. N. Trefethen and M. Embree, *Spectra and Pseudospectra: The Behavior of
  Nonnormal Matrices and Operators*, Princeton University Press (2005).

API reference: [functions](../reference/functions.md),
[methods](../reference/methods.md), [operators](../reference/operators.md).
