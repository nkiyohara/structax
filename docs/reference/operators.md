# Operators

Builders for linear maps and the combinators that compose them. Every builder returns an
`Operator`: an expression that keeps its structure, takes properties as trailing
arguments, and is computed only when a query asks.

Guide → [Operators and queries](../guide/operators-and-queries.md) ·
[Derivatives](../guide/derivatives.md)

Every operator has `shape`, `dtype`, `A.H` (adjoint), `A.T` (transpose), `A.conj()`,
`A.real`, `A.imag` and `A[rows, cols]`, and composes with `+`, `-`, `@` and scalar `*`.
The concrete classes a builder returns live in their defining modules, such as
`structax.operators.Dense`; a [rule](../guide/extending.md) matches on them.

## Summary

| Symbol | Matrix |
|---|---|
| [`dense`](#structax.operators.dense)`(M)` | A stored array |
| [`diag`](#structax.operators.diag)`(d)` | $\operatorname{diag}(d)$ |
| [`identity`](#structax.operators.identity)`(n)`, [`identity_like`](#structax.operators.identity_like)`(A)` | $I_n$; the identity matching a square operator |
| [`triangular`](#structax.operators.triangular)`(M, lower=True)` | One triangle of $M$ |
| [`orthonormal`](#structax.operators.orthonormal)`(Q)` | $Q$ with $Q^{\mathsf H} Q = I$ promised |
| [`permutation`](#structax.operators.permutation)`(p)` | $x \mapsto x[p]$ |
| [`axis_permutation`](#structax.operators.axis_permutation)`(shape, axes)` | Transposition of tensor axes in row-major order |
| [`select`](#structax.operators.select)`(indices, n)` | $x \mapsto x[\text{indices}]$, a $k \times n$ selection |
| [`sparse`](#structax.operators.sparse)`(values, rows, cols, shape)` | Coordinate sparse; repeated coordinates add |
| [`low_rank`](#structax.operators.low_rank)`(U, V=None)` | $U V^{\mathsf H}$, or $U U^{\mathsf H}$ |
| [`banded`](#structax.operators.banded)`(bands, offsets)` | Square banded |
| [`toeplitz`](#structax.operators.toeplitz)`(c, row=None)`, [`circulant`](#structax.operators.circulant)`(c)`, [`hankel`](#structax.operators.builders.hankel)`(c, r)` | $T_{ij} = t_{i-j}$; $C_{ij} = c_{(i-j) \bmod n}$; $H_{ij} = h_{i+j}$ |
| [`tridiagonal_toeplitz`](#structax.operators.tridiagonal_toeplitz)`(n, d, off)` | Symmetric tridiagonal stencil with scalar coefficients |
| [`reflective_tridiagonal`](#structax.operators.reflective_tridiagonal) | Tridiagonal stencil with cell-centered reflecting boundaries, diagonalized by the DCT-II |
| [`fourier`](#structax.operators.fourier)`(n)`, [`sine`](#structax.operators.sine)`(n)`, [`cosine`](#structax.operators.cosine)`(n)` | Unitary DFT, DST-I and DCT-II |
| [`wavelet`](#structax.structures.wavelet.wavelet)`(n, family=...)` | Orthogonal periodic Haar, Daubechies-2 or Daubechies-4 analysis |
| [`sparse_sketch`](#structax.structures.sketch.sparse_sketch)`(shape, key=...)` | A sparse sign embedding with `sparsity` nonzeros per column |
| [`symplectic_form`](#structax.operators.symplectic_form)`(m)` | $J = \begin{bmatrix} 0 & I_m \\ -I_m & 0 \end{bmatrix}$ |
| [`product`](#structax.operators.product)`(A, B, ...)` | $A B \cdots$ |
| [`kron`](#structax.operators.kron)`(A, B, ...)` | $A \otimes B \otimes \cdots$ on row-major flattened arrays |
| [`kron_sum`](#structax.operators.kron_sum)`(A, B, ...)` | $A \oplus B = A \otimes I + I \otimes B$ |
| [`rowwise_kron`](#structax.operators.rowwise_kron.rowwise_kron)`(L, R)` | Row $i$ is $L_{i,:} \otimes R_{i,:}$ (the face-splitting product) |
| [`block`](#structax.operators.block)`(rows)`, [`block_diag`](#structax.operators.block_diag)`(A, B, ...)` | A block matrix (`None` is zero); a direct sum |
| [`direct_sum`](#structax.operators.direct_sum)`(f, *arrays)` | $\bigoplus_i f(a_0[i], a_1[i], \ldots)$ with one structure |
| [`hadamard`](#structax.operators.hadamard)`(A, B)` | $A \circ B$, entrywise |
| [`inv`](#structax.operators.inv)`(A)`, [`pinv`](#structax.operators.pinv)`(A)` | $A^{-1}$; $A^{+}$ |
| [`null_space`](#structax.operators.null_space)`(A)`, [`orth_complement`](#structax.operators.orth_complement)`(A)` | Orthogonal projectors onto $\ker A$ and $(\operatorname{ran} A)^{\perp}$ |
| [`polar`](#structax.operators.polar)`(A)` | $U_r V_r^{\mathsf H}$ from the resolved singular subspace |
| [`positive`](#structax.operators.positive.positive)`(s)` | A scalar promised real, finite and strictly positive |
| [`partial_trace`](#structax.structures.tensor_ops.partial_trace)`(A, shape=, axes=)` | $\operatorname{tr}_{\text{axes}} A$ over square subsystems |
| [`cp_unfold`](#structax.structures.tensor_ops.cp_unfold)`(factors, row_modes=)` | A matricized CP tensor $\sum_r \lambda_r\, a_r^{(1)} \otimes \cdots$ |
| [`tucker_unfold`](#structax.structures.tensor_ops.tucker_unfold)`(core, factors, row_modes=)` | A matricized Tucker tensor $\mathcal G \times_1 U_1 \cdots \times_d U_d$ |
| [`linear`](#structax.operators.linear)`(f, shape, dtype)` | A map known only by its action |
| [`jacobian`](#structax.operators.jacobian)`(f, x)`, [`hessian`](#structax.operators.hessian)`(f, x)` | $\partial f(x)$ and $\nabla^2 f(x)$, by forward and reverse mode |

Matrix functions such as `exp` and `sqrt` are on the [functions page](functions.md);
structured families such as `block_tridiagonal` and `hodlr` on the
[structures page](structures.md).

## Base types

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Operator, Factored, Pseudoinverse, NullSpace]

::: structax.operators.positive
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [positive, PositiveScalar]

## Stored and selection matrices

`select(indices, n, distinct=True)` promises distinct indices; each execution checks the
promise and reports duplicates or out-of-range indices as `VIOLATED`. A `slice` or
`range` gives a static contiguous selection, which keeps banded, Toeplitz,
semiseparable and aligned block-banded storage under principal slicing.
`axis_permutation` stores only the dimensions and the axis order, and applies by reshape
and transpose.

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [dense, diag, identity, identity_like, triangular, orthonormal, permutation, axis_permutation, select, sparse, low_rank]

## Banded, Toeplitz and transforms

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [banded, circulant, toeplitz, tridiagonal_toeplitz, fourier, sine, cosine, Cosine, reflective_tridiagonal, ReflectiveTridiagonal, symplectic_form, SymplecticForm]

::: structax.operators.builders
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [hankel]

::: structax.structures.wavelet
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [wavelet]

::: structax.structures.sketch
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [sparse_sketch]

## Composition

`kron` acts on row-major flattened arrays: for stored $a$ and $b$,
`kron(dense(a), dense(b)) @ X.ravel()` is `(a @ X @ b.T).ravel()`. `rowwise_kron` stores
its two factors and applies them, and Gram products such as $R^{\mathsf H} W R$ with
diagonal $W$, without forming the score matrix.

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [product, kron, kron_sum, block, block_diag, direct_sum, hadamard]

::: structax.operators.rowwise_kron
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [rowwise_kron, RowwiseKron]

## Inverses, projectors and polar factors

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [inv, pinv, null_space, orth_complement, polar]

## Tensor contractions and unfoldings

`row_modes` names the tensor modes that index the rows of an unfolding; the remaining
modes index the columns, in row-major order.

::: structax.structures.tensor_ops
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [partial_trace, PartialTrace, cp_unfold, CPUnfold, tucker_unfold, TuckerCore]

## Maps known by their action

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [linear, jacobian, hessian]
