# Tensor operations

Use `stx.einsum` for a contraction and `stx.tensor_ops` to transform its inputs
or output. For example, `stx.tensor_ops.sum(stx.einsum("ij->ij", A), axis=0)`
keeps the reduction in the network until execution.

See [Tensors and networks](../guide/tensors-and-networks.md) for axis notation
and [Operators](operators.md#tensor-algebra) for `stx.einsum`.

::: structax.tensor_ops
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

| Task | Names in `stx.tensor_ops` |
|---|---|
| Describe a network | [`Axis`](#structax.tensor_ops.Axis), [`TensorSpace`](#structax.tensor_ops.TensorSpace), [`Signature`](#structax.tensor_ops.Signature), [`TensorNetwork`](#structax.tensor_ops.TensorNetwork), [`as_operator`](#structax.tensor_ops.as_operator) |
| Reduce or combine | [`sum`](#structax.tensor_ops.sum), [`mean`](#structax.tensor_ops.mean), [`multiply`](#structax.tensor_ops.multiply), [`tensordot`](#structax.tensor_ops.tensordot), [`inner`](#structax.tensor_ops.inner), [`outer`](#structax.tensor_ops.outer) |
| Transform axes | [`broadcast_to`](#structax.tensor_ops.broadcast_to), [`concatenate`](#structax.tensor_ops.concatenate), [`stack`](#structax.tensor_ops.stack), [`expand_dims`](#structax.tensor_ops.expand_dims), [`squeeze`](#structax.tensor_ops.squeeze), [`moveaxis`](#structax.tensor_ops.moveaxis), [`swapaxes`](#structax.tensor_ops.swapaxes), [`reshape`](#structax.tensor_ops.reshape), [`repeat`](#structax.tensor_ops.repeat), [`tile`](#structax.tensor_ops.tile), [`flip`](#structax.tensor_ops.flip), [`roll`](#structax.tensor_ops.roll), [`pad`](#structax.tensor_ops.pad), [`diff`](#structax.tensor_ops.diff), [`cumsum`](#structax.tensor_ops.cumsum) |
| Create arrays | [`ones`](#structax.tensor_ops.ones), [`ones_like`](#structax.tensor_ops.ones_like), [`zeros`](#structax.tensor_ops.zeros), [`zeros_like`](#structax.tensor_ops.zeros_like) |
| Contract or unfold | [`partial_trace`](#structax.tensor_ops.partial_trace), [`axis_permutation`](#structax.tensor_ops.axis_permutation), [`rowwise_kron`](#structax.tensor_ops.rowwise_kron), [`cp_unfold`](#structax.tensor_ops.cp_unfold), [`tucker_unfold`](#structax.tensor_ops.tucker_unfold) |

## Networks and axes

::: structax.tensor_ops.as_operator
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.TensorNetwork
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.Axis
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.TensorSpace
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.Signature
    options:
      heading_level: 3
      show_root_full_path: false

## Array operations

::: structax.tensor_ops.sum
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.mean
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.multiply
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.tensordot
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.inner
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.outer
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.broadcast_to
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.concatenate
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.stack
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.expand_dims
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.squeeze
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.moveaxis
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.swapaxes
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.reshape
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.repeat
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.tile
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.flip
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.roll
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.pad
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.diff
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.cumsum
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.ones
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.ones_like
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.zeros
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.zeros_like
    options:
      heading_level: 3
      show_root_full_path: false

## Tensor contractions and unfoldings

`row_modes` names the tensor modes that index the rows of an unfolding; the remaining
modes index the columns, in row-major order.

::: structax.tensor_ops.axis_permutation
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.partial_trace
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.cp_unfold
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.tucker_unfold
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tensor_ops.rowwise_kron
    options:
      heading_level: 3
      show_root_full_path: false
