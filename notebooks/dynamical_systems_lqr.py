# ---
# title: Generalized pencils, symplectic flows and differentiable LQR
# description: >-
#   Compute the damped modes of a mass–spring chain from its generalized eigenvalue
#   pencil, compare modal subspaces by principal angles, certify the symplectic
#   structure of its undamped flow, factor its Gramians, and tune the weights of a
#   finite-horizon LQR design by differentiating through the Riccati recursion.
# category: Science and engineering
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# A chain of masses joined by springs and dashpots is a small model with the main
# features of a linear mechanical system: oscillatory modes, damping that couples
# them, a conserved energy when the damping is removed, and an input that can drive
# some directions of the state much more easily than others. This notebook follows one
# such chain from its modes to an optimal controller. Each step is a structured
# computation, and each is checked against SciPy or against a finite difference.
#
# The notebook runs on a CPU. A GPU is optional: JAX runs the QZ and Schur steps on the
# CPU in any case, and the LQR rollout and weight tuning on the GPU when one is
# available.
#
# It uses `stx.linalg.generalized_eigenpairs`, `stx.linalg.generalized_schur`,
# `stx.linalg.principal_angles`, `stx.structures.symplectic_form`,
# the `stx.properties.symplectic` property,
# `stx.riccati.solve_lyapunov_factor` and `stx.riccati.finite_horizon_lqr`
# ([Riccati equations and control](../reference/riccati.md),
# [Queries](../reference/queries.md), [Properties](../reference/properties.md)).

# %%
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

import structax as stx

jax.config.update("jax_enable_x64", True)

# %% [markdown]
# ## A damped chain as a generalized pencil
#
# Six masses $m_i$ sit in a line, each joined to the next by a spring of stiffness
# $k$, the first also to a wall. With displacements $q \in \mathbb{R}^6$ the equations
# of motion are $M\ddot q + C\dot q + Kq = 0$, with $M$ diagonal and $K$ tridiagonal.
# The damping is light and proportional to $K$, except for one dashpot that ties the
# third mass to the ground; that local term makes $C$ non-proportional, so the modes
# are complex and the damping couples them.
#
# In the state $x = (q, \dot q)$ the equations become first order, $E\dot x = Ax$,
# with
#
# $$
# A = \begin{bmatrix} 0 & I \\ -K & -C \end{bmatrix},
# \qquad
# E = \begin{bmatrix} I & 0 \\ 0 & M \end{bmatrix}.
# $$
#
# The modes are the eigenpairs of the pencil $(A, E)$: $\beta A v = \alpha E v$ with
# $\lambda = \alpha/\beta$. `stx.linalg.generalized_eigenpairs` returns the homogeneous pairs
# $(\alpha, \beta)$ and the right eigenvectors without inverting $E$.

# %%
n = 6
masses = np.linspace(1.0, 2.0, n)
M = np.diag(masses)


def stiffness(springs):
    """The tridiagonal stiffness of a chain fixed at its first mass."""
    inner = np.r_[springs[:-1] + springs[1:], springs[-1]]
    return np.diag(inner) - np.diag(springs[1:], 1) - np.diag(springs[1:], -1)


def pencil(K, C):
    eye, zero = np.eye(n), np.zeros((n, n))
    return np.block([[zero, eye], [-K, -C]]), np.block([[eye, zero], [zero, M]])


springs = np.full(n, 40.0)
K = stiffness(springs)
C = 0.01 * K
C[2, 2] += 1.5
A, E = pencil(K, C)


@jax.jit
@stx.compute
def modes(A, E):
    return stx.linalg.generalized_eigenpairs(stx.dense(A), stx.dense(E))


alpha_beta, V = (np.asarray(x) for x in modes(A, E))
lam = alpha_beta[0] / alpha_beta[1]

reference = scipy.linalg.eig(A, E, right=False)
distance = max(np.abs(reference - value).min() for value in lam)
residual = np.abs(A @ V * alpha_beta[1] - E @ V * alpha_beta[0]).max()
print("eigenvalues match scipy.linalg.eig to 1e-10:", bool(distance < 1e-10))
print("max |β A v - α E v| < 1e-12:", bool(residual < 1e-12))

order = np.argsort(np.abs(lam))[::2]
for i, value in enumerate(lam[order], start=1):
    frequency, ratio = abs(value), -value.real / abs(value)
    print(f"mode {i}: ω = {frequency:6.3f} rad/s, ζ = {ratio:.3f}")

# %% [markdown]
# The eigenvalues come in conjugate pairs, one pair per mode; the listing keeps one of
# each. The dashpot on the third mass damps each mode by how much that mass moves in it;
# the third mode has a near node there and is the least damped.
#
# The eigenvalues are the diagonal ratios of a generalized Schur form.
# `stx.linalg.generalized_schur`
# returns the complex QZ decomposition $A = QSZ^\mathsf{H}$, $E = QTZ^\mathsf{H}$ with
# $S, T$ upper triangular and $Q, Z$ unitary, and checks both reconstructions before it
# answers. Both pencil queries run through LAPACK on the CPU. The eigenvalues and
# eigenvectors are differentiable where the eigenvalues are separated. The Schur factors
# are not unique and have no derivative rules.


# %%
@jax.jit
@stx.compute
def schur(A, E):
    return stx.linalg.generalized_schur(stx.dense(A), stx.dense(E))


S, T, Q, Z = (np.asarray(x) for x in schur(A, E))

print("A = Q S Zᴴ to 1e-12:", bool(np.abs(Q @ S @ Z.conj().T - A).max() < 1e-12))
print("E = Q T Zᴴ to 1e-12:", bool(np.abs(Q @ T @ Z.conj().T - E).max() < 1e-12))
print("S, T upper triangular:", bool(not np.tril(S, -1).any() and not np.tril(T, -1).any()))
ratios = np.diag(S) / np.diag(T)
print(
    "diag(S) / diag(T) are the eigenvalues:",
    bool(max(np.abs(lam - r).min() for r in ratios) < 1e-10),
)

# %% [markdown]
# ## Slow modal subspaces and principal angles
#
# The two slowest modes span a four-dimensional real subspace of the state space,
# the right deflating subspace of their four eigenvalues. A reduced model that keeps
# only these modes lives there, so it matters how far that subspace moves when the
# structure changes. The principal angles $0 \le \theta_1 \le \dots \le \theta_p \le \pi/2$
# between two subspaces with orthonormal bases $U$ and $W$ have cosines equal to the
# singular values of $U^\mathsf{H} W$ (Björck and Golub, 1973).
#
# First a consistency check. An orthonormal basis of the complex eigenvectors from
# Structax and the real basis that `scipy.linalg.ordqz` returns after reordering the
# slow eigenvalues to the top of its real Schur form span the same subspace, so every
# angle between them vanishes.


# %%
def slow_frame(lam, V, count=4):
    """An orthonormal basis of the eigenvectors of the `count` slowest eigenvalues."""
    return np.linalg.qr(V[:, np.argsort(np.abs(lam))[:count]])[0]


threshold = np.sort(np.abs(lam))[3:5].mean()
*_, ordered = scipy.linalg.ordqz(A, E, sort=lambda a, b: np.abs(a) < threshold * np.abs(b))
frame = slow_frame(lam, V)

principal_angles = jax.jit(stx.compute(stx.linalg.principal_angles))
angles = principal_angles(frame, ordered[:, :4])
print("angles to the ordqz basis < 1e-10:", bool(np.max(angles) < 1e-10))

# %% [markdown]
# Now stiffen the fourth spring by 30 percent. The slow eigenvalues move only slightly,
# but the subspace turns: two of its directions by a fraction of a degree and two by
# several degrees.

# %%
stiffer = springs.copy()
stiffer[3] *= 1.3
A2, E2 = pencil(stiffness(stiffer), C)
alpha_beta2, V2 = (np.asarray(x) for x in modes(A2, E2))
lam2 = alpha_beta2[0] / alpha_beta2[1]
frame2 = slow_frame(lam2, V2)

angles = np.asarray(principal_angles(frame, frame2))
check = np.sort(scipy.linalg.subspace_angles(frame, frame2))
print("principal angles (degrees):", np.round(np.degrees(angles), 2))
print("match scipy.linalg.subspace_angles to 1e-10:", bool(np.abs(angles - check).max() < 1e-10))

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

figure = Figure(
    "dynamical-pencil-spectrum",
    title="Eigenvalues of the damped chain's pencil (A, E)",
    subtitle="Stiffening the fourth spring by 30% shifts every generalized eigenvalue",
)
panel = figure.panel(
    xlabel="Re λ (1/s)", ylabel="Im λ (rad/s)", xlim=(-0.8, 0.0), legend="upper right"
)
panel.reference(x=0.0)
panel.scatter(lam.real, lam.imag, color="blue", label="nominal chain", size=4.5)
panel.scatter(lam2.real, lam2.imag, color="orange", label="stiffer fourth spring", size=3.0)
show(figure)

# %% [markdown]
# ## Symplectic structure of the undamped flow
#
# Without damping the chain conserves its energy
# $H(q, p) = \tfrac12 q^\top K q + \tfrac12 p^\top M^{-1} p$, with momenta $p = M\dot q$.
# In $z = (q, p)$ the motion is Hamiltonian, $\dot z = J \nabla H = J H_z z$, with
# $H_z = \operatorname{diag}(K, M^{-1})$ and the canonical form
# $J = \left[\begin{smallmatrix} 0 & I \\ -I & 0 \end{smallmatrix}\right]$ from
# `stx.structures.symplectic_form`. A matrix $\Phi$ is symplectic when $\Phi^\top J \Phi = J$; it
# then has determinant one and preserves phase-space volume.
#
# The exact flow $\Phi_t = e^{tJH_z}$ is symplectic. Structax answers
# $\log\lvert\det \Phi_t\rvert$ without forming $\Phi_t$: it reduces
# $\log\lvert\det e^{X}\rvert$ to $\operatorname{Re} \operatorname{tr} X$, and
# $\operatorname{tr}(JH_z) = 0$ for symmetric $H_z$. SciPy's `expm` forms $\Phi_t$
# independently to confirm the defining identity.

# %%
J = stx.structures.symplectic_form(n)
H = scipy.linalg.block_diag(K, np.diag(1 / masses))
flow = stx.expm(0.5 * (J @ stx.dense(jnp.asarray(H), stx.hermitian)))
print("log|det Φ| =", float(stx.compute(stx.logabsdet(flow))))

Jm = np.asarray(stx.to_dense(J))
Phi = scipy.linalg.expm(0.5 * Jm @ H)
print("SciPy's Φ satisfies Φᵀ J Φ = J to 1e-12:", bool(np.abs(Phi.T @ Jm @ Phi - Jm).max() < 1e-12))

# %% [markdown]
# A symplectic integrator inherits the structure step by step. The Störmer–Verlet step
# of length $h$ is a half kick, a drift and a half kick, each a shear with a symmetric
# block and so each symplectic. Promise `stx.properties.symplectic` on the three factors: their
# product is symplectic by a rule of Structax, and `logabsdet` of a symplectic operator
# is exactly zero, with no factorization. Structax verifies each promise on the stored
# entries when the query runs.

# %%
h = 0.05
eye, zero = np.eye(n), np.zeros((n, n))
kick = np.block([[eye, zero], [-0.5 * h * K, eye]])
drift = np.block([[eye, h * np.diag(1 / masses)], [zero, eye]])
k_, d_ = (stx.dense(jnp.asarray(x), stx.properties.symplectic) for x in (kick, drift))
verlet = k_ @ d_ @ k_

query = stx.logabsdet(verlet)
print(stx.explain(query, brief=True))
print("log|det S| =", float(stx.compute(query)))
step = kick @ drift @ kick
print("Sᵀ J S = J to 1e-12:", bool(np.abs(step.T @ Jm @ step - Jm).max() < 1e-12))

# %% [markdown]
# Two contrasts. The explicit Euler step $I + hJH_z$ is not symplectic: its determinant
# exceeds one, so it inflates phase-space volume and the energy drifts upward. And a
# promise that the entries do not keep is reported: perturb one entry of the kick by
# $10^{-3}$ and the answer is `VIOLATED`.

# %%
euler = np.eye(2 * n) + h * Jm @ H
print("explicit Euler: log|det| > 0:", bool(stx.compute(stx.logabsdet(stx.dense(euler))) > 0))

broken = kick.copy()
broken[0, 0] += 1e-3
# The status is the answer here, so ask for the checked result rather than the value.
answer = stx.results(stx.logabsdet(stx.dense(jnp.asarray(broken), stx.properties.symplectic)))
print("broken promise:", answer.status_name)

# %% [markdown]
# Damping is what breaks the structure in the physical system. By Liouville's formula
# the damped flow $e^{tE^{-1}A}$ contracts volume at the rate
# $\operatorname{tr}(E^{-1}A) = -\operatorname{tr}(M^{-1}C)$, and Structax returns that
# trace without forming the exponential.

# %%
Es = np.linalg.solve(E, A)
damped = stx.compute(stx.logabsdet(stx.expm(0.5 * stx.dense(jnp.asarray(Es)))))
expected = -0.5 * np.trace(np.diag(1 / masses) @ C)
print("log|det e^{tA}| = -t tr(M⁻¹C) to 1e-12:", bool(abs(damped - expected) < 1e-12))

# %% [markdown]
# ## Gramians from Cholesky factors
#
# Drive the chain with a force $u$ on the first mass and measure the displacement $y$
# of the last. In state-space form $\dot x = A_s x + B u$, $y = c^\top x$, with
# $A_s = E^{-1}A$. The controllability Gramian $P$ and the observability Gramian $Q_o$
# solve
#
# $$
# A_s P + P A_s^\top + BB^\top = 0,
# \qquad
# A_s^\top Q_o + Q_o A_s + cc^\top = 0 .
# $$
#
# `stx.riccati.solve_lyapunov_factor` returns a factor $L$ with $P = LL^\top$ without
# forming $P$. For a stored dense $A_s$ it uses a Schur-based square-root (Hammarling)
# solve; `method=stx.methods.ADI()` selects low-rank ADI instead, which pays off for large
# structured operators whose Gramians have rapidly decaying spectra. The Hankel singular
# values, the singular values of $L_o^\top L_c$, measure how strongly each direction of
# a balanced realization couples input to output; balanced truncation keeps the largest.

# %%
B = np.r_[np.zeros(n), 1 / masses[0], np.zeros(n - 1)][:, None]
c = np.zeros((2 * n, 1))
c[n - 1] = 1.0

factor = jax.jit(lambda a, b: stx.riccati.solve_lyapunov_factor(stx.dense(a), b))
Lc = np.asarray(factor(Es, B))
Lo = np.asarray(factor(Es.T, c))

P = scipy.linalg.solve_continuous_lyapunov(Es, -B @ B.T)
Qo = scipy.linalg.solve_continuous_lyapunov(Es.T, -c @ c.T)
print("Lc Lcᵀ = P to 1e-10:", bool(np.abs(Lc @ Lc.T - P).max() < 1e-10 * np.abs(P).max()))
print("Lo Loᵀ = Qo to 1e-10:", bool(np.abs(Lo @ Lo.T - Qo).max() < 1e-10 * np.abs(Qo).max()))

hankel = np.linalg.svd(Lo.T @ Lc, compute_uv=False)
check = np.sqrt(np.sort(np.linalg.eigvals(P @ Qo).real)[::-1])
print("Hankel singular values match √eig(P Qo) to 1e-8:", bool(np.abs(hankel - check).max() < 1e-8))
print("Hankel singular values:", np.array2string(hankel[:6], precision=4))

# %% [markdown]
# ## Differentiable finite-horizon LQR
#
# Sample the chain every $\Delta t = 0.1$ s with a zero-order hold, $x_{t+1} = A_d x_t
# + B_d u_t$, and regulate it over $T = 100$ steps. `stx.riccati.finite_horizon_lqr`
# solves
#
# $$
# \min_{u}\; \sum_{t=0}^{T-1} \bigl(x_t^\top Q x_t + u_t^\top R u_t\bigr) + x_T^\top Q x_T
# $$
#
# by the backward Riccati recursion and returns a frozen `FiniteHorizonLQR`: the value
# matrices $P_t$, the gains $K_t$ of the policy $u_t = -K_t x_t$, and, given $x_0$, the
# optimal trajectory and cost. Check the recursion against a few lines of NumPy.

# %%
dt, horizon = 0.1, 100
block = scipy.linalg.expm(np.block([[Es, B], [np.zeros((1, 2 * n + 1))]]) * dt)
Ad, Bd = jnp.asarray(block[: 2 * n, : 2 * n]), jnp.asarray(block[: 2 * n, 2 * n :])

solve_lqr = jax.jit(lambda q, r: stx.riccati.finite_horizon_lqr(Ad, Bd, q, r, horizon=horizon))
lqr = solve_lqr(jnp.eye(2 * n), jnp.eye(1))

Pt, Ad_, Bd_ = np.eye(2 * n), np.asarray(Ad), np.asarray(Bd)
for _ in range(horizon):
    gain = np.linalg.solve(np.eye(1) + Bd_.T @ Pt @ Bd_, Bd_.T @ Pt @ Ad_)
    Pt = np.eye(2 * n) + Ad_.T @ Pt @ (Ad_ - Bd_ @ gain)
print(
    "P[0] matches the NumPy recursion to 1e-10:",
    bool(np.abs(lqr.value_matrices[0] - Pt).max() < 1e-10 * np.abs(Pt).max()),
)
print(
    "K[0] matches the NumPy recursion to 1e-10:",
    bool(np.abs(lqr.gains[0] - gain).max() < 1e-10 * np.abs(gain).max()),
)

# %% [markdown]
# The weights $Q$ and $R$ are design parameters; the goal is stated separately.
# Suppose the specification is the output energy plus a small control penalty,
# $\ell = \sum_t y_t^2 + \rho\, u_t^2$ with $\rho = 0.1$, averaged over the six initial
# states that displace one mass by one unit. Design with a diagonal
# $Q = \operatorname{diag}(e^{\theta})$ and $R = 1$, starting from $\theta = 0$. The
# specification depends on $\theta$ only through the gains $K_t(\theta)$, and `jax.grad`
# differentiates through every step of the Riccati recursion that produces them.

# %%
rho = 0.1
starts = jnp.asarray(np.r_[np.eye(n), np.zeros((n, n))])
output = jnp.asarray(c[:, 0])


def gains(theta):
    return solve_lqr(jnp.diag(jnp.exp(theta)), jnp.eye(1)).gains


def rollout(gains):
    def step(x, gain):
        u = -gain @ x
        return Ad @ x + Bd @ u, (output @ x, u[0])

    final, (y, u) = jax.lax.scan(step, starts, gains)
    return y, u, output @ final


def specification(theta):
    y, u, y_final = rollout(gains(theta))
    return (jnp.sum(y**2) + rho * jnp.sum(u**2) + jnp.sum(y_final**2)) / n


value_and_grad = jax.jit(jax.value_and_grad(specification))
theta = jnp.zeros(2 * n)
value, gradient = value_and_grad(theta)

direction = jnp.asarray(np.random.default_rng(0).standard_normal(2 * n))
evaluate, delta = jax.jit(specification), 1e-5
central = (evaluate(theta + delta * direction) - evaluate(theta - delta * direction)) / (2 * delta)
error = abs(float(gradient @ direction - central)) / abs(float(central))
print("directional derivative matches a central difference to 1e-7:", bool(error < 1e-7))

# %% [markdown]
# No policy can do better than the LQR design whose weights are the specification
# itself, $Q = cc^\top$ and $R = \rho$, because the specification is then its cost. That
# design is outside the diagonal family, so its cost is a lower bound for the tuning.
# Normalized gradient steps on $\theta$ close nearly all of the gap to it.

# %%
best = solve_lqr(output[:, None] * output, rho * jnp.eye(1))
bound = float(jnp.trace(starts.T @ best.value_matrices[0] @ starts)) / n

history = []
for k in range(60):
    value, gradient = value_and_grad(theta)
    history.append(float(value))
    theta = theta - 0.5 * 0.95**k * gradient / jnp.linalg.norm(gradient)
history.append(float(evaluate(theta)))

closed = (history[0] - history[-1]) / (history[0] - bound)
print(f"specification: {history[0]:.3f} at θ = 0, {history[-1]:.3f} tuned, {bound:.3f} bound")
print("tuning closes more than 95% of the gap:", bool(closed > 0.95))
print(
    "largest weights on the last two positions:",
    bool(set(np.argsort(theta)[-2:].tolist()) == {n - 2, n - 1}),
)

# %% tags=["figure"]
tip_response = jax.jit(lambda g: rollout(g)[0][:, n - 1])
responses = {
    "identity weights, θ = 0": tip_response(lqr.gains),
    "tuned weights": tip_response(gains(theta)),
    "bound: Q = c cᵀ, R = ρ": tip_response(best.gains),
}
figure = Figure(
    "lqr-weight-tuning",
    title="Tuning LQR weights by differentiating the Riccati recursion",
    subtitle=f"Six-mass chain, T = {horizon} steps of {dt} s, ρ = {rho}; gradients from jax.grad "
    "through stx.riccati.finite_horizon_lqr",
)
left = figure.panel(xlabel="gradient step", ylabel="specification ℓ", legend="upper right")
left.line(np.arange(len(history)), history, color="blue", label="tuned diagonal Q")
left.reference(y=bound, label="lower bound")
right = figure.panel(
    xlabel="time (s)", ylabel="displacement of the last mass", legend="upper right"
)
time = np.arange(horizon) * dt
for (label, y), color in zip(responses.items(), ("muted", "blue", "orange")):
    right.line(time, y, color=color, label=label, dashed=color == "orange", thin=color == "muted")
show(figure)

# %% [markdown]
# The tuned design moves weight onto the positions near the measured mass and away from
# the velocities, which is what the specification asks for, and its response from a
# unit displacement of the last mass is almost that of the bound.
#
# The sizes here keep the notebook quick on a CPU. On a Colab GPU runtime the Riccati
# recursion, the rollouts and their gradients run on the accelerator, so `n` and
# `horizon` can be raised there with no other change; the pencil queries always run
# through LAPACK on the CPU.
#
# ## References
#
# - C. B. Moler and G. W. Stewart, *An algorithm for generalized matrix eigenvalue
#   problems*, SIAM J. Numer. Anal. 10 (1973).
# - Å. Björck and G. H. Golub, *Numerical methods for computing angles between linear
#   subspaces*, Math. Comp. 27 (1973).
# - S. J. Hammarling, *Numerical solution of the stable, non-negative definite Lyapunov
#   equation*, IMA J. Numer. Anal. 2 (1982).
# - B. C. Moore, *Principal component analysis in linear systems: controllability,
#   observability, and model reduction*, IEEE Trans. Automat. Control 26 (1981).
# - E. Hairer, C. Lubich and G. Wanner, *Geometric Numerical Integration*, 2nd ed.,
#   Springer (2006).
# - B. D. O. Anderson and J. B. Moore, *Optimal Control: Linear Quadratic Methods*,
#   Prentice Hall (1990).
