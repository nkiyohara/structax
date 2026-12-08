# Examples

Each example is a complete problem, solved with Structax and checked against an
independent computation. Every code block runs as written; the examples that use
PyTorch, Flax, Equinox or Lineax need the matching extra, as in
`pip install "structax[torch]"`.

## Notebooks

Each notebook is a longer worked problem whose code blocks run in order, as cells do,
each result checked against an independent computation and each figure drawn from
the notebook's own results. Every notebook opens in Google Colab in one click or
downloads as a Jupyter notebook; the page and the notebook come from one source.

<div class="grid cards" markdown>

-   **[Continuous-time Gaussian processes as state-space models](state-space-gp.md)**

    *Statistics.* A Matérn-3/2 process on irregular times as an SDE: exact
    discretization, sequential and parallel filters, a smoother that skips missing
    data, linear-time hyperparameter gradients and bridges.

-   **[Polar steps, Kronecker curvature and streamed recurrences](structured-optimization.md)**

    *Optimization.* Orthogonalized updates through the exact polar factor and its
    derivative, natural-gradient steps with a row-wise Kronecker Fisher against a
    Kronecker-factored one, and a long recurrence streamed in chunks.

-   **[Stiff PDEs and exponential integrators](stiff-pdes.md)**

    *Numerical PDEs.* Exponential and $\varphi$-function steps for a 2D
    advection–diffusion–reaction equation, non-normal Arnoldi vs Lanczos Krylov
    actions, exact sine-basis flows and parameter gradients.

-   **[Optimal transport and Bures–Wasserstein geometry](optimal-transport-bures.md)**

    *Applied probability.* Sinkhorn scaling with a Kronecker Gibbs kernel that is never
    formed, implicit derivatives of the entropic cost, Bures–Wasserstein geodesics and
    exact noiseless conditioning on marginals.

-   **[Dynamical systems, generalized pencils and differentiable LQR](dynamical-systems-lqr.md)**

    *Control and mechanics.* Damped modes of a mass–spring chain from its generalized
    pencil, modal subspace principal angles, certified symplectic flows, Gramian factors
    and LQR weight tuning with `jax.grad`.

-   **[Wavelets, sparse sketches and randomized trace estimation](wavelets-and-sketching.md)**

    *Signal processing and RandNLA.* Wavelet-domain Besov denoising tuned by Stein's
    unbiased risk estimate, sketched least squares through a sparse embedding, and
    Hutchinson, Hutch++ and XTrace on a GMRF covariance trace.

-   **[Partial traces and tensor unfoldings](tensor-contractions.md)**

    *Multilinear algebra and physics.* Reduced density operators of a 40-site spin chain
    (order $3^{40}$) via `stx.partial_trace`, entanglement spectra and entropy, plus
    matrix-free CP and Tucker unfoldings with `jax.grad` and `stx.batch`.

</div>

## With your framework

Each of these pages solves one task in several frameworks, in tabs. Pick your framework
once and every page follows it.

<div class="grid cards" markdown>

-   **[GP hyperparameters](gp-hyperparameters.md)**

    Fit a Gaussian process on 10,000 points through a low-rank covariance, with
    L-BFGS from SciPy or PyTorch.

-   **[Second-order training](second-order-training.md)**

    Matrix-free Gauss–Newton steps from the Jacobian of a network in its parameter
    coordinates, solved by conjugate gradients.

-   **[Laplace uncertainty](laplace-uncertainty.md)**

    Prior precision by MacKay's evidence fixed point, weight variances and predictive
    error bars for a trained network.

-   **[Implicit differentiation](implicit-differentiation.md)**

    Tune a regularizer by differentiating through the optimum, and differentiate
    entropic optimal transport through its optimality conditions.

-   **[State-space layers](state-space-layers.md)**

    Train a state-space layer on sequences of 4,096 steps, recover its input, and go
    beyond diagonal transitions.

-   **[Sparse matrices](sparse-matrices.md)**

    One sparse Cholesky for a solve, a log determinant and marginal variances, and
    conjugate gradients when the factor is too large.

-   **[Lineax](lineax.md)**

    Let a Lineax solver multiply by a Kronecker covariance, and get a log determinant
    from a Lineax operator.

</div>

| Framework | Pages with a tab for it |
|---|---|
| JAX | All seven |
| Flax NNX, Flax Linen, Equinox | [Second-order training](second-order-training.md), [Laplace uncertainty](laplace-uncertainty.md), [State-space layers](state-space-layers.md) |
| PyTorch | [GP hyperparameters](gp-hyperparameters.md), [Second-order training](second-order-training.md), [Laplace uncertainty](laplace-uncertainty.md), [Implicit differentiation](implicit-differentiation.md), [State-space layers](state-space-layers.md) |
| NumPy / SciPy | [GP hyperparameters](gp-hyperparameters.md), [Sparse matrices](sparse-matrices.md) |
| Lineax | [Lineax](lineax.md) |

## Statistics and machine learning

<div class="grid cards" markdown>

-   **[Gaussian processes](gaussian-processes.md)**

    Marginal likelihoods with Toeplitz, tiled-kernel, hierarchical and Kronecker
    covariances.

-   **[Gaussian models](gaussian-models.md)**

    A solve and a draw from one factor, and a Laplace approximation with Bernoulli
    observations.

-   **[Kalman smoothing](kalman-smoothing.md)**

    A linear-Gaussian state-space posterior as one block tridiagonal precision.

-   **[Structured layers and determinants](structured-layers.md)**

    Determinantal point processes, LoRA, butterfly, Hadamard and RoPE layers, and
    log-determinants of normalizing flows.

</div>

## Science and engineering

<div class="grid cards" markdown>

-   **[Poisson equation](poisson.md)**

    A sine transform, sparse Cholesky and conjugate gradients on one PDE.

-   **[Deblurring](deblurring.md)**

    Tikhonov-regularized deconvolution with FFTs and a preconditioned CG.

-   **[Graphs](graphs.md)**

    Heat diffusion, effective resistances and spectral counts on a sparse graph.

-   **[Signals](signals.md)**

    Nonuniform Fourier Gram matrices and Hankel maps through Toeplitz actions.

-   **[Tensor trains](tensor-trains.md)**

    The d-dimensional Laplacian in train form, at up to 10³⁰ grid points.

-   **[Lyapunov and Gramians](lyapunov.md)**

    Controllability Gramians by Bartels–Stewart and ADI, and Van Loan's block
    exponential.

</div>
