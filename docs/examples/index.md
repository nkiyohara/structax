# Examples

Every example is a complete, runnable notebook with figures drawn from its own results
and numerical checks against an independent computation. Each page opens in Google Colab
in one click or downloads as a `.ipynb` notebook; the page and the notebook come from
one source. Examples that use PyTorch, Flax, Equinox or Lineax need the matching extra,
as in `pip install "structax[torch]"`.

## Gaussian processes and state-space models

<div class="grid cards" markdown>

-   **[Continuous-time Gaussian processes as state-space models](state-space-gp.md)**

    A Matérn-3/2 process on irregular times as an SDE: exact discretization, sequential
    and parallel filters, a smoother that skips missing data, linear-time hyperparameter
    gradients and conditional bridges.

-   **[Gaussian processes at scale without a dense Cholesky](gaussian-processes.md)**

    Toeplitz, exact HODLR, tiled-kernel and Kronecker-plus-low-rank covariances from one
    shared factor, reading off posterior means and variances and comparing scaling with
    [`stx.cost`][structax.cost].

-   **[Gaussian models: mean, variances, draws and evidence](gaussian-models.md)**

    A banded smoothing spline across a data gap and a Laplace approximation for binary
    outcomes; the mean, selected-inversion variances, draws and log evidence all come
    from one sparse Cholesky factor.

-   **[Kalman smoothing as one block-tridiagonal precision](kalman-smoothing.md)**

    The full trajectory's precision as one block-tridiagonal matrix: one factor gives
    RTS means, variances and draws (including unobserved coordinates), plus a
    differentiable marginal likelihood.

</div>

## Differential equations and dynamical systems

<div class="grid cards" markdown>

-   **[Stiff PDEs and exponential integrators](stiff-pdes.md)**

    Exponential and $\varphi$-function time stepping for a 2D advection–diffusion–reaction
    equation, non-normal Arnoldi vs Lanczos Krylov actions, exact sine-basis flows and
    parameter gradients.

-   **[Poisson's equation with fast sine transforms](poisson.md)**

    A 65,025-unknown heated plate solved by a few sine transforms, second-order grid
    convergence, conjugate gradients slowing as the grid is refined, and banded or
    sparse storage of the same operator.

-   **[Generalized pencils, symplectic flows and differentiable LQR](dynamical-systems-lqr.md)**

    Damped modes of a mass–spring chain from its generalized pencil, modal subspace
    principal angles, certified symplectic flows, Gramian factors and LQR weight tuning
    with `jax.grad`.

-   **[Lyapunov equations and Gramians](lyapunov.md)**

    Controllability Gramians by Bartels–Stewart and banded ADI, how spectral bounds set
    ADI's pace, rapid Gramian eigenvalue decay, and finite-horizon Gramians by Van Loan's
    block exponential.

-   **[Diffusion, resistances and spectral counts on a graph](graphs.md)**

    Heat spreading over a small-world graph by matrix-free Lanczos, effective
    resistances by selected inversion, and Laplacian eigenvalue counts and spectral gaps
    from sparse inertia.

</div>

## Optimization, transport and machine learning

<div class="grid cards" markdown>

-   **[Polar steps, Kronecker curvature and streamed recurrences](structured-optimization.md)**

    Orthogonalized updates through the exact polar factor and its derivative,
    natural-gradient steps with row-wise Kronecker vs Kronecker-factored Fisher
    preconditioners, and chunk-streamed recurrences.

-   **[Optimal transport and Bures–Wasserstein geometry](optimal-transport-bures.md)**

    Sinkhorn scaling with a Kronecker Gibbs kernel that is never formed, implicit
    derivatives of the entropic cost, Bures–Wasserstein geodesics and exact noiseless
    conditioning on marginals.

-   **[Structured layers and determinants](structured-layers.md)**

    Score and sample diverse subsets with a Kronecker DPP, apply LoRA, Monarch,
    Walsh–Hadamard and RoPE layers without forming them, and take normalizing-flow log
    determinants in linear time.

-   **[Implicit differentiation](implicit-differentiation.md)**

    Tune a regularizer by differentiating through an optimum, and differentiate an
    entropic transport plan through its marginal equations, with one structured solve
    each in JAX and PyTorch.

</div>

## Signals, tensors and randomized methods

<div class="grid cards" markdown>

-   **[Image deblurring](deblurring.md)**

    Undo a Gaussian blur with one Fourier-domain division, sweep regularization with
    `jax.vmap`, and precondition zero-boundary conjugate gradients with the periodic
    problem.

-   **[Nonuniform signals and Hankel maps](signals.md)**

    Recover a profile from irregular Fourier samples through a superfast Toeplitz solve,
    and extract hidden frequencies from a Hankel matrix's leading singular vectors.

-   **[Wavelets, sparse sketches and randomized trace estimation](wavelets-and-sketching.md)**

    Wavelet-domain Besov denoising tuned by Stein's unbiased risk estimate, sketched
    least squares through a sparse embedding, and Hutchinson, Hutch++ and XTrace on a
    GMRF covariance trace.

-   **[Partial traces and tensor unfoldings](tensor-contractions.md)**

    Reduce a 40-site spin-chain density operator (order $3^{40}$) with
    [`stx.partial_trace`][structax.partial_trace] to read off spectra and entropy, then fit, solve and
    differentiate matrix-free CP and Tucker unfoldings.

-   **[Tensor trains](tensor-trains.md)**

    The $d$-dimensional Laplacian as a rank-2 tensor train: matrix-free conjugate
    gradients on a million unknowns, and an exact quadratic form on $10^{30}$ grid
    points.

</div>

## Framework integrations

Each of these notebooks solves one task across several frameworks in linked tabs. Pick
your framework once and every page follows it.

<div class="grid cards" markdown>

-   **[GP hyperparameters](gp-hyperparameters.md)**

    Fit the length scale, amplitude and noise of a random-feature Gaussian process on
    10,000 points by L-BFGS on a $64 \times 64$ core, in JAX, PyTorch or NumPy / SciPy.

-   **[Second-order training](second-order-training.md)**

    Train a network with matrix-free Gauss–Newton CG steps on $J^{\mathsf T} J + \lambda I$
    under [`stx.Limits(form=0)`][structax.Limits] in JAX, Flax, Equinox and PyTorch, compared against Adam.

-   **[Laplace uncertainty](laplace-uncertainty.md)**

    Tune the prior precision by MacKay's evidence fixed point, then compute weight
    variances and predictive error bars that widen away from the data, without forming
    the $p \times p$ precision.

-   **[State-space layers](state-space-layers.md)**

    Train a 16-state diagonal SSM layer on 4,096-step sequences in JAX, Flax, Equinox or
    PyTorch, recover its input with a scan, and stream it in chunks with [`state_response`][structax.state_response].

-   **[Sparse matrices](sparse-matrices.md)**

    Factor a sparse GMRF precision once for its mean, log determinant and every marginal
    variance, then switch to conjugate gradients when the Cholesky factor fills in.

-   **[Lineax](lineax.md)**

    Pass a Kronecker covariance to Lineax's CG with [`to_lineax`][structax.interop.lineax.to_lineax], compare it with
    Structax's direct solve, and bring a Lineax tridiagonal operator back for a log
    determinant and variances.

</div>

| Framework | Pages with a tab for it |
|---|---|
| JAX | All six above, plus [Implicit differentiation](implicit-differentiation.md) |
| Flax NNX, Flax Linen, Equinox | [Second-order training](second-order-training.md), [Laplace uncertainty](laplace-uncertainty.md), [State-space layers](state-space-layers.md) |
| PyTorch | [GP hyperparameters](gp-hyperparameters.md), [Second-order training](second-order-training.md), [Laplace uncertainty](laplace-uncertainty.md), [Implicit differentiation](implicit-differentiation.md), [State-space layers](state-space-layers.md) |
| NumPy / SciPy | [GP hyperparameters](gp-hyperparameters.md), [Sparse matrices](sparse-matrices.md) |
| Lineax | [Lineax](lineax.md) |
