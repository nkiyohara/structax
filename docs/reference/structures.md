# Structured families

Operators with factorizations of their own: block-banded, static sparse, semiseparable
and state-space, hierarchical, displacement-structured, multilevel Toeplitz, tiled
kernels and tensor trains. Each builder returns an ordinary operator, so every query and
combinator applies.

Guide → [Operators and queries](../guide/operators-and-queries.md) ·
[State space and control](../guide/state-space-and-control.md)

## Summary

| Symbol | Structure |
|---|---|
| [`block_banded`](#structax.structures.block_bands.block_banded), [`block_tridiagonal`](#structax.structures.block_bands.block_tridiagonal) | Block diagonals at fixed offsets, with block Cholesky, LU and cyclic reduction |
| [`block_bidiagonal`](#structax.structures.block_bands.block_bidiagonal) | Two block diagonals, from 3D arrays or from structured blocks |
| [`bordered_block_banded`](#structax.structures.block_bands.bordered_block_banded) | A square block-banded core with a dense border |
| [`periodic_block_tridiagonal`](#structax.structures.block_bands.periodic_block_tridiagonal) | Block tridiagonal with periodic corner blocks, as a low-rank update |
| [`inverse_blocks`](#structax.structures.block_bands.inverse_blocks) | A query for blocks of $A^{-1}$ inside the band, without the full inverse |
| [`static_sparse`](#structax.structures.sparse_direct.static_sparse) | COO with a fixed pattern: sparse Cholesky, $LDL^{\mathsf H}$, sparse QR, selected inversion |
| [`analyze_sparse`](#structax.structures.sparse_direct.analyze_sparse), [`analyze_sparse_qr`](#structax.structures.sparse_direct.analyze_sparse_qr) | A fill-reducing ordering and factor pattern, computed once per pattern |
| [`semiseparable`](#structax.structures.semiseparable.semiseparable), [`semiseparable_triangular`](#structax.structures.semiseparable.semiseparable_triangular) | Rank-$r$ generators for each strict triangle |
| [`causal_ssm`](#structax.structures.semiseparable.causal_ssm), [`block_causal_ssm`](#structax.structures.semiseparable.block_causal_ssm) | $h_{t+1} = A_t h_t + B_t u_t$, $y_t = C_t h_{t+1} + D_t u_t$, scalar or vector state |
| [`diagonal_low_rank`](#structax.structures.semiseparable.diagonal_low_rank), [`compact_wy_transitions`](#structax.structures.semiseparable.compact_wy_transitions), [`householder_transitions`](#structax.structures.semiseparable.householder_transitions) | Structured transitions $A_t$ for `block_causal_ssm` |
| [`state_response`](#structax.structures.semiseparable.state_response) | A query for the outputs and the terminal state, from one scan |
| [`lti_ssm`](#structax.structures.lti_state_space.lti_ssm) | A time-invariant causal convolution of length $L$ |
| [`bilinear_step`](#structax.structures.lti_state_space.bilinear_step), [`zoh_step`](#structax.structures.lti_state_space.zoh_step) | Discretizations of $\dot h = A h + B u$ |
| [`van_loan_step`](#structax.structures.lti_state_space.van_loan_step) | Exact transition and diffusion covariance of a linear SDE |
| [`hodlr`](#structax.structures.hierarchical.hodlr), [`hss`](#structax.structures.hierarchical.hss) | Hierarchical low-rank off-diagonal blocks, with hierarchical Cholesky and ULV |
| [`hodlr_compress`](#structax.structures.hierarchical.hodlr_compress), [`hss_compress`](#structax.structures.hierarchical.hss_compress) | Randomized compression from operator actions |
| [`cauchy_like`](#structax.structures.displacement.cauchy_like), [`loewner`](#structax.structures.displacement.loewner) | $(U V^{\mathsf H})_{ij} / (\omega_i - \lambda_j)$, factored by pivoted GKO |
| [`toeplitz_to_cauchy_like`](#structax.structures.displacement.toeplitz_to_cauchy_like) | $F T D_0^{-1} F^{\mathsf H}$, a Toeplitz matrix in Cauchy-like form |
| [`block_toeplitz`](#structax.structures.toeplitz.block_toeplitz), [`block_circulant`](#structax.structures.toeplitz.block_circulant) | Toeplitz or circulant in blocks |
| [`bttb`](#structax.structures.toeplitz.bttb), [`bccb`](#structax.structures.toeplitz.bccb) | Multilevel Toeplitz; multilevel circulant, diagonalized by the multidimensional FFT |
| [`bccb_preconditioner`](#structax.structures.toeplitz.bccb_preconditioner) | The Chan or Strang BCCB approximation of a BTTB matrix |
| [`tiled_kernel`](#structax.structures.tiled.tiled_kernel) | $K_{ij} = k(x_i, y_j)$, evaluated tile by tile and never stored |
| [`convolve`](#structax.structures.tiled.convolve) | Multidimensional convolution with a boundary rule |
| [`tensor_train`](#structax.structures.tensor_trains.tensor_train), [`tensor_train_vector`](#structax.structures.tensor_trains.tensor_train_vector) | A matrix product operator; a tensor-train vector |
| [`tensor_train_add`](#structax.structures.tensor_trains.tensor_train_add), [`tensor_train_matmul`](#structax.structures.tensor_trains.tensor_train_matmul) | Exact sum and product, adding or multiplying bond ranks |
| [`tensor_train_round`](#structax.structures.tensor_trains.tensor_train_round) | Explicit TT-SVD compression, never applied as an equality |

`stx.CirculantEmbedding`, the method that solves a Toeplitz or BTTB system through a
circulant of twice the order, is on the [methods page](methods.md).

## Block-banded

::: structax.structures.block_bands
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [block_banded, block_tridiagonal, block_bidiagonal, bordered_block_banded, periodic_block_tridiagonal, BlockBanded, BlockBidiagonal, InverseBlocks, inverse_blocks]

## Static sparse

::: structax.structures.sparse_direct
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [static_sparse, analyze_sparse, analyze_sparse_qr, StaticSparse, SparseTriangular, SparseQR, SparseAnalysis, SparseOrdering, SparseQRAnalysis]

## Semiseparable and causal state space

Every causal builder updates the state, then reads it:
$h_{t+1} = A_t h_t + B_t u_t$ and $y_t = C_t h_{t+1} + D_t u_t$, from $h_0 = 0$.
`state_response` returns `(outputs, terminal_state)` from one scan, so a long sequence can be streamed in
chunks; see [streaming a recurrence](../guide/state-space-and-control.md#streaming-a-recurrence-in-chunks).

::: structax.structures.semiseparable
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [semiseparable, semiseparable_triangular, causal_ssm, block_causal_ssm, diagonal_low_rank, compact_wy_transitions, householder_transitions, Semiseparable, SemiseparableTriangular, BlockSemiseparable, SemiseparableQR, state_response, StateResponse]

## Time-invariant state space

`van_loan_step(drift, diffusion, dt)` returns a `Result` holding `(F, Qd)`: the exact
transition $e^{A\,\Delta t}$ and the integrated diffusion covariance
$\int_0^{\Delta t} e^{A s} Q e^{A^{\mathsf H} s}\,\mathrm{d}s$. The linear-Gaussian model
built on it is on the [state-space page](state_space.md).

::: structax.structures.lti_state_space
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [lti_ssm, bilinear_step, zoh_step, van_loan_step, LTIStateSpace]

## Hierarchical

::: structax.structures.hierarchical
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [hodlr, hss, hodlr_compress, hss_compress, HODLR, HSS, HODLRFactor, HSSULV, HSSRoot]

## Displacement structure

::: structax.structures.displacement
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [cauchy_like, loewner, toeplitz_to_cauchy_like, CauchyLike, GKOFactor]

## Multilevel Toeplitz and circulant

::: structax.structures.toeplitz
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [block_toeplitz, block_circulant, bccb, bttb, BlockToeplitz, BlockCirculant, BCCB, BTTB, bccb_preconditioner]

## Tiled kernels and convolution

::: structax.structures.tiled
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [tiled_kernel, convolve, TiledKernel]

## Tensor trains

::: structax.structures.tensor_trains
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [tensor_train, tensor_train_vector, tensor_train_add, tensor_train_matmul, tensor_train_round, TensorTrain]
