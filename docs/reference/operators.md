# Operators

Builders for linear maps and the combinators that compose them. Every builder returns an
`Operator`: an expression that keeps its structure, takes promises as trailing
arguments, and computes nothing until a query asks. Composition keeps the structure, so
a solve with `stx.diag(d) + stx.low_rank(U)` uses Woodbury's identity and a solve with
`stx.kron(A, B)` factors only `A` and `B`.

Guide → [Operators and queries](../guide/operators-and-queries.md) ·
[Derivatives](../guide/derivatives.md)

Every operator has `shape`, `dtype`, `A.H` (adjoint), `A.T` (transpose), `A.conj()`,
`A.real`, `A.imag` and `A[rows, cols]`, and composes with `+`, `-`, `@` and scalar `*`.
`A @ x` with an array `x` is the query `stx.apply(A, x)`, and `stx.inv(A) @ x` is
`stx.solve(A, x)`.

## Summary

| Symbol | Matrix |
|---|---|
| [`dense`](#structax.dense)`(M)` | A stored array |
| [`diag`](#structax.diag)`(d)` | $\operatorname{diag}(d)$ |
| [`identity`](#structax.identity)`(n)`, [`identity_like`](#structax.identity_like)`(A)` | $I_n$; the identity matching a square operator |
| [`triangular`](#structax.triangular)`(M, lower=True)` | One triangle of $M$ |
| [`orthonormal`](#structax.orthonormal)`(Q)` | $Q$ with $Q^{\mathsf H} Q = I$ promised |
| [`permutation`](#structax.permutation)`(p)`, [`selection`](#structax.selection)`(indices, n)` | $x \mapsto x[p]$; a $k \times n$ selection of entries |
| [`sparse`](#structax.sparse)`(values, rows, cols, shape)` | Coordinate sparse; repeated coordinates add |
| [`low_rank`](#structax.low_rank)`(U, V=None)` | $U V^{\mathsf H}$, or $U U^{\mathsf H}$ |
| [`positive_scalar`](#structax.positive_scalar)`(s)` | A scalar promised real, finite and strictly positive |
| [`reversal`](#structax.reversal), [`cyclic_shift`](#structax.cyclic_shift), [`zero_padding`](#structax.zero_padding), [`finite_difference`](#structax.finite_difference), [`prefix_sum`](#structax.prefix_sum) | Index maps and stencils on $n$ coordinates |
| [`banded`](#structax.banded)`(bands, offsets)` | Square banded |
| [`toeplitz`](#structax.toeplitz)`(c, row=None)`, [`circulant`](#structax.circulant)`(c)`, [`hankel`](#structax.hankel)`(c, row=)` | $T_{ij} = t_{i-j}$; $C_{ij} = c_{(i-j) \bmod n}$; $H_{ij} = h_{i+j}$ |
| [`tridiagonal_toeplitz`](#structax.tridiagonal_toeplitz)`(n, d, off)`, [`reflective_tridiagonal`](#structax.reflective_tridiagonal) | Tridiagonal stencils, diagonalized by the DST-I and the DCT-II |
| [`dft`](#structax.dft)`(n)`, [`dst`](#structax.dst)`(n)`, [`dct`](#structax.dct)`(n)`, [`wavelet`](#structax.wavelet)`(n)` | Unitary DFT, DST-I, DCT-II and periodic discrete wavelet transforms |
| [`symplectic_form`](#structax.symplectic_form)`(m)` | $J = \begin{bmatrix} 0 & I_m \\ -I_m & 0 \end{bmatrix}$ |
| [`kron`](#structax.kron)`(A, B, ...)`, [`kron_sum`](#structax.kron_sum)`(A, B, ...)` | $A \otimes B \otimes \cdots$; $A \oplus B = A \otimes I + I \otimes B$ |
| [`multi_dot`](#structax.multi_dot)`((A, B, ...))` | $A B \cdots$ |
| [`block`](#structax.block)`(rows)`, [`block_diag`](#structax.block_diag)`(A, B, ...)` | A block matrix (`None` is zero); a direct sum |
| [`mapped_direct_sum`](#structax.mapped_direct_sum)`(f, *arrays)` | $\bigoplus_i f(a_0[i], a_1[i], \ldots)$ with one block structure |
| [`rowwise_kron`](#structax.rowwise_kron)`(L, R)` | Row $i$ is $L_{i,:} \otimes R_{i,:}$ (the face-splitting product) |
| [`inv`](#structax.inv)`(A)`, [`pinv`](#structax.pinv)`(A)` | $A^{-1}$; $A^{+}$ |
| [`null_space`](#structax.null_space)`(A)`, [`orth_complement`](#structax.orth_complement)`(A)` | Orthogonal projectors onto $\ker A$ and $(\operatorname{ran} A)^{\perp}$ |
| [`polar`](#structax.polar)`(A)` | $U_r V_r^{\mathsf H}$ from the resolved singular subspace |
| [`linear`](#structax.linear)`(f, shape, dtype)` | A map known only by its action |
| [`jacobian`](#structax.jacobian)`(f, x)`, [`hessian`](#structax.hessian)`(f, x)` | $\partial f(x)$ and $\nabla^2 f(x)$, by forward and reverse mode |
| [`einsum`](#structax.einsum)`(subscripts, *operands)` | A tensor contraction, kept as a network until a query asks |
| [`partial_trace`](#structax.partial_trace), [`cp_unfold`](#structax.cp_unfold), [`tucker_unfold`](#structax.tucker_unfold), [`axis_permutation`](#structax.axis_permutation) | Partial traces, CP and Tucker unfoldings, and axis transpositions |

Matrix functions such as `stx.expm` are on the [functions page](functions.md);
structured families such as `stx.structures.block_tridiagonal` on the
[structures page](structures.md).

## Base type

::: structax.Operator
    options:
      heading_level: 3
      show_root_full_path: false

## Stored and selection matrices

`selection(indices, n, distinct=True)` promises distinct indices; each execution
checks the promise and reports duplicates or out-of-range indices as `VIOLATED`. A
`slice` or `range` gives a static contiguous selection, which keeps banded, Toeplitz,
semiseparable and block-banded storage under principal slicing. With a step above one it
keeps banded and Toeplitz storage.

::: structax.dense
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.diag
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.identity
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.identity_like
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.triangular
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.orthonormal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.permutation
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.selection
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparse
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.low_rank
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.positive_scalar
    options:
      heading_level: 3
      show_root_full_path: false

## Index maps and stencils

::: structax.reversal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.cyclic_shift
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.zero_padding
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.finite_difference
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.prefix_sum
    options:
      heading_level: 3
      show_root_full_path: false

## Banded, Toeplitz and transforms

::: structax.banded
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.toeplitz
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.circulant
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.hankel
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tridiagonal_toeplitz
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.reflective_tridiagonal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.symplectic_form
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.dft
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.dct
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.dst
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.wavelet
    options:
      heading_level: 3
      show_root_full_path: false

## Composition

`kron` acts on row-major flattened arrays: for stored $a$ and $b$,
`kron(dense(a), dense(b))` applied to `X.ravel()` is `(a @ X @ b.T).ravel()`.
`rowwise_kron` stores its two factors and applies them, and Gram products such as
$R^{\mathsf H} W R$ with diagonal $W$, without forming the score matrix.

::: structax.kron
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.kron_sum
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.multi_dot
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.block
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.block_diag
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.mapped_direct_sum
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rowwise_kron
    options:
      heading_level: 3
      show_root_full_path: false

## Inverses, projectors and polar factors

::: structax.inv
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.pinv
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.null_space
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.orth_complement
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.polar
    options:
      heading_level: 3
      show_root_full_path: false

## Maps known by their action

::: structax.linear
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.jacobian
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.hessian
    options:
      heading_level: 3
      show_root_full_path: false

## Tensor algebra

`stx.einsum` and the NumPy-style functions below build a `TensorNetwork`: a
contraction that keeps its factors, so a query on it contracts in the cheapest order
the plan finds and forms the dense tensor only when a query asks for it. A network is
an operator once its axes are split into outputs and inputs, with `|` in the
subscripts or with `as_operator`.

::: structax.einsum
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.as_operator
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.TensorNetwork
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.Axis
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.TensorSpace
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.Signature
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sum
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.mean
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.multiply
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensordot
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.inner
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.outer
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.broadcast_to
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.concatenate
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.stack
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.expand_dims
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.squeeze
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.moveaxis
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.swapaxes
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.reshape
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.repeat
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tile
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.flip
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.roll
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.pad
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.diff
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.cumsum
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.ones
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.ones_like
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.zeros
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.zeros_like
    options:
      heading_level: 3
      show_root_full_path: false

## Tensor contractions and unfoldings

`row_modes` names the tensor modes that index the rows of an unfolding; the remaining
modes index the columns, in row-major order.

::: structax.axis_permutation
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.partial_trace
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.cp_unfold
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tucker_unfold
    options:
      heading_level: 3
      show_root_full_path: false
