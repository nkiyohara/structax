# Signals: nonuniform Fourier reconstruction and Hankel spectral analysis

Two classic structures in signal processing come from sums of complex exponentials.
Fourier samples at nonuniform frequencies give a normal matrix that is Toeplitz, so a
regularized reconstruction is a Toeplitz solve. A signal made of a few damped
oscillations gives a Hankel matrix of low rank, whose leading singular triplets
separate signal from noise. Structax works with both from their generators, at the cost
of FFTs, without forming either matrix.

**You'll use:** `stx.toeplitz`, `stx.permutation` and `stx.select` to build Toeplitz and
Hankel operators, `stx.singular_triplets` with `stx.RandomizedSVD`
([Operators and queries](../guide/operators-and-queries.md)), and `stx.explain`
([Planning and limits](../guide/planning-and-limits.md)).

## Reconstruction from nonuniform Fourier samples

Let $F_{sj} = e^{-i\omega_s j} / \sqrt{S}$ sample a signal $c$ of length $n$ at $S$ real
frequencies $\omega_s$, with weights $w_s$. Weighted, regularized least squares,

$$
\min_c\ \lVert W^{1/2}(Fc - s)\rVert^2 + \lambda \lVert c\rVert^2
\quad\Longleftrightarrow\quad
(F^\mathsf{H} W F + \lambda I)\, c = F^\mathsf{H} W s,
$$

has a Toeplitz normal matrix: entry $(j, k)$ of $F^\mathsf{H} W F$ is the moment
$c_{j-k} = \sum_s w_s e^{i\omega_s (j-k)} / S$. Here $S = 3000$ and $n = 1024$. The
moments and the right-hand side are computed directly in $O(Sn)$; in practice a
nonuniform FFT does that step.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
S, n, lam = 3000, 1024, 1e-3
omega = np.sort(rng.uniform(-np.pi, np.pi, S))
weights = rng.uniform(0.5, 1.5, S)
j = np.arange(n)
signal = rng.normal(size=n) + 1j * rng.normal(size=n)
samples = np.exp(-1j * np.outer(omega, j)) @ signal / np.sqrt(S)

moments = np.exp(1j * np.outer(j, omega)) @ weights / S
rhs = np.exp(1j * np.outer(j, omega)) @ (weights * samples) / np.sqrt(S)
gram = stx.toeplitz(moments, stx.positive_semidefinite, row=moments.conj())
A = stx.assume(gram + lam * stx.identity(n), stx.positive_definite)
query = stx.solve(A, rhs)
c = stx.compute(query, limits=stx.Limits(form=0))
print(stx.explain(query, limits=stx.Limits(form=0), brief=True))
```

```text
solve(K, y)
  through_a_form  (K)
    through_combined_leaf  (K)
      combine_terms  (K)
      superfast_toeplitz  (the combination of K)
    solve_toeplitz  (the factorization of K)
```

**What Structax did.** It combined the Toeplitz Gram and $\lambda I$ into a single
Toeplitz matrix (`combine_terms`) and factored that by the superfast Schur algorithm,
then solved with the factor: $O(n \log^2 n)$ after the moments, instead of $O(n^3)$
for a dense solve or $O(n^2)$ per iteration for CG with a dense Gram.

??? success "Checked against a dense computation"

    At $n = 1024$ the dense Gram is cheap.

    ```python
    F = np.exp(-1j * np.outer(omega, j)) / np.sqrt(S)
    dense = F.conj().T @ (weights[:, None] * F) + lam * np.eye(n)
    assert c.ok
    np.testing.assert_allclose(c.value, np.linalg.solve(dense, F.conj().T @ (weights * samples)))
    ```

## Low-rank structure in a Hankel matrix

A Hankel matrix $H_{ij} = h_{i+j}$ of a signal that is a sum of $r$ damped complex
exponentials has rank $r$; with noise, the top $r$ singular triplets carry the signal.
This is the first step of singular spectrum analysis and of subspace methods such as
ESPRIT. Reversing the columns of a Toeplitz matrix gives a Hankel matrix, and selecting
rows and columns gives the rectangle. Here the rectangle is $1200 \times 800$ and the
signal has two modes.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(68)
m, n = 1200, 800
p = max(m, n)
k = np.arange(2 * p - 1)
h = (0.999 * np.exp(0.37j)) ** k + (0.5 + 0.4j) * (0.998 * np.exp(-1.2j)) ** k
h += 1e-3 * (rng.normal(size=k.size) + 1j * rng.normal(size=k.size))

reverse = stx.permutation(np.arange(p - 1, -1, -1))
square = stx.toeplitz(h[p - 1 :], row=h[p - 1 :: -1]) @ reverse  # entries h[i + j]
H = stx.select(np.arange(m), p) @ square @ stx.select(np.arange(n), p).H
svd = stx.singular_triplets(H, k=2, method=stx.RandomizedSVD(oversampling=8), key=jax.random.key(2))
left, values, right = stx.compute(svd, limits=stx.Limits(form=0)).unwrap()
print(np.round(values, 6))
```

```text
[426.238579 156.281778]
```

**What Structax did.** The randomized SVD sketches the range of $H$ with ten random
vectors and two power iterations. Each product with $H$ or $H^\mathsf{H}$ is a Toeplitz
product by FFT, $O(p \log p)$, through the reversal and the two selections; the
$1200 \times 800$ matrix is never formed. The third singular value is at the noise
level, three orders of magnitude below the second, so two triplets capture the signal.

??? success "Checked against a dense SVD"

    ```python
    dense = h[np.arange(m)[:, None] + np.arange(n)]
    singular_values = np.linalg.svd(dense, compute_uv=False)
    np.testing.assert_allclose(values, singular_values[:2], rtol=1e-8)
    np.testing.assert_allclose(dense @ right, left * values, atol=1e-8)
    np.testing.assert_allclose(dense.conj().T @ left, right * values, atol=1e-8)
    assert singular_values[2] < 1e-3 * singular_values[1]
    ```

## References

- J. A. Fessler, S. Lee, V. T. Olafsson, H. R. Shi and D. C. Noll, *Toeplitz-based
  iterative image reconstruction for MRI with correction for magnetic field
  inhomogeneity*, IEEE Transactions on Signal Processing 2005.
  [doi:10.1109/TSP.2005.853152](https://doi.org/10.1109/TSP.2005.853152)
- T. Strohmer, *A Levinson–Galerkin algorithm for regularized trigonometric
  approximation*, SIAM Journal on Scientific Computing 2000.
  [doi:10.1137/S1064827597329254](https://doi.org/10.1137/S1064827597329254)
- N. Halko, P.-G. Martinsson and J. A. Tropp, *Finding structure with randomness:
  Probabilistic algorithms for constructing approximate matrix decompositions*, SIAM
  Review 2011. [doi:10.1137/090771806](https://doi.org/10.1137/090771806)
- A. Korobeynikov, *Computation- and space-efficient implementation of SSA*, Statistics
  and Its Interface 2010. [arXiv:0911.4498](https://arxiv.org/abs/0911.4498)

## Next

- [Deblurring](deblurring.md): two-dimensional convolutions diagonalized by the FFT.
- [Gaussian processes](gaussian-processes.md): Toeplitz covariances and the superfast
  factor in a likelihood.
- [Structured layers](structured-layers.md): Hadamard, Monarch and other fast transforms
  inside a model.
