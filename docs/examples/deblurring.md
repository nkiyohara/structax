# Deblur an image with Tikhonov regularization in the Fourier basis

Recover an image $x$ from a blurred, noisy observation $y = Hx + e$, where $H$ is a
two-dimensional convolution. Tikhonov regularization trades fidelity against the size
of $x$ and leads to the normal equations

$$
(H^\mathsf{H} H + \lambda I)\, x = H^\mathsf{H} y.
$$

With periodic boundaries every term is diagonal in the two-dimensional Fourier basis,
so the solve costs a few FFTs. With zero-padded boundaries it is not, and conjugate
gradients with the periodic problem as a preconditioner takes over. In both cases you
write the normal operator as it appears above.

**You'll use:** `stx.convolve` with periodic and `"same"` boundaries, operator algebra
(`H.H @ H + lam * stx.identity(...)`), and `stx.CG` with a structured preconditioner
([Operators and queries](../guide/operators-and-queries.md)).

## Periodic boundaries: one division in the Fourier basis

A $256 \times 256$ test image, blurred by a $15 \times 15$ Gaussian kernel with periodic
wrap-around and corrupted by noise. $H^\mathsf{H} H + \lambda I$ has $65{,}536$ rows.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

import structax as stx

jax.config.update("jax_enable_x64", True)
n, lam = 256, 1e-3
i, j = np.mgrid[:n, :n] / n
image = ((abs(i - 0.35) < 0.15) & (abs(j - 0.4) < 0.2)) + np.exp(
    -((i - 0.7) ** 2 + (j - 0.65) ** 2) / 0.01
)
g = np.exp(-(np.arange(-7, 8) ** 2) / 8)
kernel = np.outer(g, g) / np.outer(g, g).sum()
noise = 1e-3 * np.random.default_rng(0).standard_normal((n, n))
y = ndimage.convolve(image, kernel, mode="wrap") + noise

H = stx.convolve(jnp.asarray(kernel), (n, n))
A = H.H @ H + lam * stx.identity(n * n)
b = stx.compute(H.H @ jnp.asarray(y.ravel())).unwrap()
query = stx.solve(A, b)
x = stx.compute(query, limits=stx.Limits(form=0))
print(stx.explain(query, limits=stx.Limits(form=0), brief=True))
```

```text
solve(K, y)
  through_a_form  (K)
    factor_shared_unitary_basis  (K)
      merge_diagonals  (within K)
        merge_diagonals  (within K)
    apply_product  (K)
      apply_kron  (K.terms[0].factors[2])
        apply_leaf  (K.terms[0].factors[2].factors[0])
      solve_diagonal  (the eigenvalues of K)
      apply_kron  (K.terms[0].factors[0])
        apply_leaf  (K.terms[0].factors[0].factors[0])
```

**What Structax did.** `factor_shared_unitary_basis` found that $H^\mathsf{H}$, $H$ and
$\lambda I$ share the 2-D Fourier basis $F$, so it merged their eigenvalues into one
diagonal: $A = F^\mathsf{H} (\lvert\hat h\rvert^2 + \lambda) F$. The solve is a
forward FFT, a division and an inverse FFT, $O(N \log N)$ for $N = n^2$ pixels, and
nothing of size $N \times N$ is formed.

??? success "The same by hand, with NumPy's FFT"

    The textbook Tikhonov filter: embed the kernel in an $n \times n$ array centered at
    the origin, then divide by $\lvert\hat h\rvert^2 + \lambda$ in Fourier space.

    ```python
    padded = np.zeros((n, n))
    padded[:15, :15] = kernel
    h_hat = np.fft.fft2(np.roll(padded, (-7, -7), axis=(0, 1)))
    expected = np.fft.ifft2(np.conj(h_hat) * np.fft.fft2(y) / (abs(h_hat) ** 2 + lam)).real
    assert x.ok
    np.testing.assert_allclose(x.value, expected.ravel(), atol=1e-10)
    ```

## Zero boundaries: conjugate gradients, preconditioned by the periodic problem

With `boundary="same"`, the blur pads the image with zeros and keeps the central
$n \times n$ part, as `scipy.signal.convolve(..., mode="same")` does. The normal operator
is no longer diagonal in the Fourier basis, but it differs from the periodic one only
near the edges, which makes the periodic operator a good preconditioner for CG.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy import signal

import structax as stx

jax.config.update("jax_enable_x64", True)
n, lam = 256, 1e-3
i, j = np.mgrid[:n, :n] / n
image = ((abs(i - 0.35) < 0.15) & (abs(j - 0.4) < 0.2)) + np.exp(
    -((i - 0.7) ** 2 + (j - 0.65) ** 2) / 0.01
)
g = np.exp(-(np.arange(-7, 8) ** 2) / 8)
kernel = np.outer(g, g) / np.outer(g, g).sum()
noise = 1e-3 * np.random.default_rng(0).standard_normal((n, n))
y = signal.convolve(image, kernel, mode="same") + noise

H = stx.convolve(jnp.asarray(kernel), (n, n), boundary="same")
A = H.H @ H + lam * stx.identity(n * n)
b = stx.compute(H.H @ jnp.asarray(y.ravel())).unwrap()

periodic = stx.convolve(jnp.asarray(kernel), (n, n))
preconditioner = stx.assume(
    periodic.H @ periodic + lam * stx.identity(n * n), stx.positive_definite
)
plain = stx.CG(rtol=1e-10, max_iterations=1000)
preconditioned = stx.CG(rtol=1e-10, max_iterations=1000, preconditioner=preconditioner)
iterations = []
for label, method in (("plain", plain), ("preconditioned", preconditioned)):
    x = stx.compute(stx.solve(A, b, method=method), limits=stx.Limits(form=0))
    iterations.append(int(x.diagnostics.iterations))
    print(label, x.status_name)
```

```text
plain OK
preconditioned OK
```

**What Structax did.** Each CG iteration applies $A$ as written: two zero-padded
convolutions and a scaled identity, all by FFT. The preconditioner is solved with the
periodic plan from the first section, one division in Fourier space per iteration, and
it cuts the iteration count by more than half. The plan never forms $A$; under
`Limits(form=0)` it could not.

??? success "Checked with SciPy's convolution"

    The residual of the normal equations, with $H$ applied by `scipy.signal`. The
    Gaussian kernel is symmetric, so here $H^\mathsf{H} = H$.

    ```python
    def blur(image):
        return signal.convolve(image, kernel, mode="same")


    solution = np.asarray(x.value).reshape(n, n)
    residual = blur(blur(solution)) + lam * solution - blur(y)
    np.testing.assert_allclose(b, blur(y).ravel(), atol=1e-12)
    assert np.linalg.norm(residual) <= 1e-9 * np.linalg.norm(blur(y))
    # Exact iteration counts vary with floating-point rounding across platforms.
    assert iterations[1] < iterations[0] / 2
    ```

## References

- P. C. Hansen, J. G. Nagy and D. P. O'Leary, *Deblurring Images: Matrices, Spectra, and
  Filtering*, SIAM 2006. [doi:10.1137/1.9780898718874](https://doi.org/10.1137/1.9780898718874)
- T. F. Chan, *An optimal circulant preconditioner for Toeplitz systems*, SIAM Journal
  on Scientific and Statistical Computing 1988.
  [doi:10.1137/0909051](https://doi.org/10.1137/0909051)

## Next

- [Signals](signals.md): Toeplitz and Hankel operators from Fourier sums.
- [Poisson equation](poisson.md): another operator diagonalized by a fast transform.
- [Planning and limits](../guide/planning-and-limits.md): named methods such as `stx.CG`,
  and what `Limits(form=0)` forbids.
