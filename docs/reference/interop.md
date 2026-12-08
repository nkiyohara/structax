# Interop

Adapters to other libraries. Core Structax never imports them, and each needs only its
own library: `structax.interop.jax`, `scipy` and `lean` need nothing extra; `flax`,
`equinox`, `torch` and `lineax` need the extra of the same name, as in
`pip install structax[torch]`.

Guide → [Frameworks and backends](../guide/frameworks-and-backends.md)

## Summary

| Module | Symbol | Role |
|---|---|---|
| `jax` | [`space`](#structax.interop.jax.space)`(tree)`, [`Space`](#structax.interop.jax.Space) | Flat coordinates for the inexact leaves of a PyTree, with Jacobians and Hessians as operators |
| `jax` | [`linear`](#structax.interop.jax.linear)`(fn, x, *args)` | A linear PyTree map, with its adjoint from `jax.linear_transpose` |
| `flax` | [`space`](#structax.interop.flax.space)`(model)`, [`linear`](#structax.interop.flax.linear)`(module, x)` | The same for Flax NNX modules; `Space.state(v)` for `nnx.update` |
| `equinox` | [`space`](#structax.interop.equinox.space)`(model, filter_spec)`, [`linear`](#structax.interop.equinox.linear)`(module, x)` | The same for Equinox modules |
| `torch` | [`space`](#structax.interop.torch.space)`(model)`, [`linear`](#structax.interop.torch.linear)`(module, x)` | The same for `nn.Module`, with `torch.autograd` |
| `torch` | [`from_torch_sparse`](#structax.interop.torch.from_torch_sparse)`(t)` | A COO, CSR or CSC tensor as an operator |
| `scipy` | [`from_scipy`](#structax.interop.scipy.from_scipy)`(m)`, [`to_scipy`](#structax.interop.scipy.to_scipy)`(A)` | SciPy sparse arrays to and from operators, never dense |
| `scipy` | [`from_scipy_linear_operator`](#structax.interop.scipy.from_scipy_linear_operator), [`to_scipy_linear_operator`](#structax.interop.scipy.to_scipy_linear_operator) | `scipy.sparse.linalg.LinearOperator` to and from operators |
| `lineax` | [`from_lineax`](#structax.interop.lineax.from_lineax), [`to_lineax`](#structax.interop.lineax.to_lineax) | Lineax operators to and from operators, with tags as promises |
| `lean` | [`theorems`](#structax.interop.lean.theorems)`(root)`, [`proof`](#structax.interop.lean.proof)`(plan, root)` | The Lean library's theorems; a plan's identities as Lean source |

## JAX PyTrees

Flat coordinates and linear maps for any JAX PyTree, including Flax Linen parameters.
Needs only JAX.

::: structax.interop.jax
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

## Flax NNX

Flat coordinates and linear maps for Flax NNX modules. Install `structax[flax]`.

::: structax.interop.flax
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

## Equinox

Flat coordinates and linear maps for Equinox modules. Install `structax[equinox]`.

::: structax.interop.equinox
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

## PyTorch

Parameter coordinates, linear modules and sparse tensors. Install `structax[torch]`.

::: structax.interop.torch
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

## SciPy

SciPy sparse matrices to and from Structax operators.

::: structax.interop.scipy
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

## Lineax

Lineax operators to and from Structax operators. Install `structax[lineax]`.

::: structax.interop.lineax
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

## Lean

Lean 4 source for the theorems a plan relies on. See
[Lean proofs](../concepts/lean-proofs.md).

::: structax.interop.lean
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
