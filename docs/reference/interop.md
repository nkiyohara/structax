# Interop

Adapters to other libraries. Core Structax never imports them, and each one needs only
its own library.

Guide → [Frameworks and backends](../guide/frameworks-and-backends.md)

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
