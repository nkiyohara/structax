# Examples

Each example is a complete notebook that solves one problem, checks the answer against
an independent computation, and draws its figures from its own results. Every page opens
in Google Colab or downloads as a `.ipynb`; the page and the notebook come from one
source. Pages with JAX, Flax, Equinox and PyTorch tabs remember the framework you pick.

## Start here

Four problems, four different reasons to reach for Structax.

<div class="grid cards" markdown>

-   **[Gaussian processes without a dense Cholesky](gaussian-processes.md)**

    Toeplitz, hierarchical, tiled-kernel and Kronecker-plus-low-rank covariances, each
    giving posterior means, variances and gradients from one shared factor instead of
    a dense Cholesky.

-   **[Laplace uncertainty for a trained network](laplace-uncertainty.md)**

    Error bars for a trained network from weight variances and predictive solves that
    share one factorization, without forming the $p \times p$ precision.

-   **[Kalman smoothing as one block-tridiagonal precision](kalman-smoothing.md)**

    Means, variances, draws and a differentiable marginal likelihood for a whole
    trajectory, all from one block-tridiagonal factor.

-   **[Poisson's equation with fast sine transforms](poisson.md)**

    A 65,025-unknown heated plate solved exactly by a few sine transforms, where
    conjugate gradients slow down as the grid is refined.

</div>

## Statistics and Gaussian processes

<div class="grid cards" markdown>

-   **[Continuous-time Gaussian processes as state-space models](state-space-gp.md)**

    A Matérn process on irregular times in linear time: exact discretization,
    sequential and parallel filters, smoothing across missing data, and bridges.

-   **[Fit Gaussian-process hyperparameters on 10,000 points](gp-hyperparameters.md)**

    Length scale, amplitude and noise by L-BFGS, with every step costing a $64 \times 64$
    core instead of a $10{,}000 \times 10{,}000$ matrix. JAX, PyTorch and NumPy / SciPy.

-   **[Gaussian models: mean, variances, draws and evidence](gaussian-models.md)**

    A smoothing spline and a Laplace approximation where the mean, selected-inversion
    variances, draws and log evidence all come from one sparse Cholesky factor.

-   **[Solves, log determinants and variances of a sparse matrix](sparse-matrices.md)**

    The mean, log determinant and every marginal variance of a sparse precision from
    one factor, and conjugate gradients when that factor fills in.

</div>

## Differential equations and control

<div class="grid cards" markdown>

-   **[Stiff PDEs and exponential integrators](stiff-pdes.md)**

    Exponential time steps for a stiff 2D advection–diffusion–reaction equation, from
    Krylov actions that never form $e^{tA}$, with parameter gradients.

-   **[Lyapunov equations and Gramians](lyapunov.md)**

    Controllability Gramians by Bartels–Stewart and low-rank ADI, without the
    $n^2 \times n^2$ system.

-   **[Generalized pencils, symplectic flows and differentiable LQR](dynamical-systems-lqr.md)**

    Damped modes from a generalized eigenproblem, structure-preserving flows, and LQR
    weights tuned with `jax.grad`.

-   **[Diffusion, resistances and spectral counts on a graph](graphs.md)**

    Heat diffusion by matrix-free Lanczos, effective resistances by selected inversion,
    and eigenvalue counts from sparse inertia.

</div>

## Machine learning and optimization

<div class="grid cards" markdown>

-   **[Train a network with matrix-free Gauss–Newton steps](second-order-training.md)**

    Conjugate-gradient steps on $J^{\mathsf T} J + \lambda I$ that never form the
    curvature matrix, in JAX, Flax, Equinox and PyTorch.

-   **[Train a state-space layer on long sequences](state-space-layers.md)**

    A diagonal state-space layer on 4,096-step sequences, trained through a scan and
    streamed in chunks.

-   **[Structured layers and determinants](structured-layers.md)**

    Kronecker DPPs, LoRA, Monarch, Walsh–Hadamard and RoPE layers applied without being
    formed, and normalizing-flow log determinants in linear time.

-   **[Tune a regularizer by differentiating through the optimum](implicit-differentiation.md)**

    Gradients through an optimum and through an entropic transport plan, each one
    structured solve rather than a backward pass through the iterations.

-   **[Polar steps, Kronecker curvature and streamed recurrences](structured-optimization.md)**

    Orthogonalized updates through the exact polar factor, and natural-gradient steps
    with Kronecker-factored curvature.

-   **[Optimal transport and Bures–Wasserstein geometry](optimal-transport-bures.md)**

    Sinkhorn scaling with a Kronecker Gibbs kernel that is never formed, and implicit
    derivatives of the transport cost.

</div>

## Signals and tensors

<div class="grid cards" markdown>

-   **[Partial traces and tensor unfoldings](tensor-contractions.md)**

    Spectra and entropy of a 40-site spin chain, an operator of order $3^{40}$, from
    its partial traces.

-   **[A Laplacian on a million grid points as a tensor train](tensor-trains.md)**

    Conjugate gradients on a million unknowns, and an exact quadratic form on $10^{30}$
    grid points.

-   **[Deblur an image with Tikhonov regularization](deblurring.md)**

    One Fourier-domain division per regularization strength, swept with `jax.vmap`.

-   **[Nonuniform signals and Hankel maps](signals.md)**

    Irregular Fourier samples inverted by a superfast Toeplitz solve, and hidden
    frequencies from a Hankel matrix's singular vectors.

-   **[Wavelets, sparse sketches and randomized trace estimation](wavelets-and-sketching.md)**

    Wavelet denoising tuned by Stein's unbiased risk estimate, sketched least squares,
    and Hutchinson, Hutch++ and XTrace estimates of a covariance trace.

-   **[Use Structax operators with Lineax solvers](lineax.md)**

    A Kronecker covariance handed to Lineax's CG, and a Lineax operator brought back
    for a log determinant and variances.

</div>

Examples that use PyTorch, Flax, Equinox or Lineax need the matching extra, as in
`pip install "structax[torch]"`.
