"""A linear map with a given transpose, as a JAX primitive.

A plan's derivatives are its tangent program and its pullback program, never JAX's
differentiation of the plan itself. `jax.custom_jvp` takes the tangent; this primitive
carries it, linear in the tangents, together with its transpose, the pullback, so that
`jax.grad` transposes it into the pullback instead of differentiating a loop or a
factorization. Batching maps both programs. Only public JAX API is used.

It is `jax.custom_derivatives.linear_call` with a batching rule, which that primitive
lacks; the design is from the review of this slice.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from ..errors import Unsupported

Array = Any


_linear = Primitive("structax_linear")
_linear.multiple_results = True


def _evaluate(*arguments, residual_count, tangent, transpose, results):
    return tangent(arguments[:residual_count], arguments[residual_count:])


def _transpose(cotangents, *arguments, residual_count, tangent, transpose, results):
    residuals = arguments[:residual_count]
    # After transposition an outer derivative sees the pullback itself.
    pullback = jax.custom_jvp(transpose)
    rule = getattr(transpose, "linearize_pullback", False)
    if callable(rule):
        pullback.defjvp(rule)
    elif rule:
        pullback.defjvp(lambda primals, directions: jax.jvp(transpose, primals, directions))
    else:
        pullback.defjvp(_second_derivative)
    seeds = tuple(None if isinstance(c, ad.Zero) else c for c in cotangents)
    bars = pullback(residuals, seeds)
    return (None,) * residual_count + tuple(
        bar if ad.is_undefined_primal(arg) else None
        for arg, bar in zip(arguments[residual_count:], bars, strict=True)
    )


def _batch(arguments, axes, *, residual_count, tangent, transpose, results):
    size = next(x.shape[d] for x, d in zip(arguments, axes, strict=True) if d is not None)
    residual_axes, tangent_axes = tuple(axes[:residual_count]), tuple(axes[residual_count:])
    batched_tangent = jax.vmap(tangent, in_axes=(residual_axes, tangent_axes), axis_size=size)
    batched_tangent.refusal = getattr(tangent, "refusal", None)
    mapped_transpose = jax.vmap(transpose, in_axes=(residual_axes, 0), axis_size=size)

    def batched_transpose(residuals, cotangents):
        bars = mapped_transpose(residuals, cotangents)
        # A broadcast tangent has one cotangent, summed across all its uses.
        restored = []
        for bar, axis in zip(bars, tangent_axes, strict=True):
            if bar is not None:
                bar = jnp.sum(bar, axis=0) if axis is None else jnp.moveaxis(bar, 0, axis)
            restored.append(bar)
        return tuple(restored)

    if getattr(transpose, "linearize_pullback", False):
        # Map the equation rule before reducing broadcast cotangents.
        single = jax.custom_jvp(transpose)
        rule = transpose.linearize_pullback
        single.defjvp(rule if callable(rule) else lambda p, t: jax.jvp(transpose, p, t))
        mapped_transpose = jax.vmap(single, in_axes=(residual_axes, 0), axis_size=size)
        batched_transpose.linearize_pullback = True

    outputs = linear(
        arguments[:residual_count],
        arguments[residual_count:],
        tangent=batched_tangent,
        transpose=batched_transpose,
        results=tuple(ShapedArray((size, *a.shape), a.dtype, a.weak_type) for a in results),
    )
    return outputs, (0,) * len(results)


def _linear_jvp(primals, directions, *, residual_count, tangent, transpose, results):
    """For a scalar tangent contract its mixed gradient with the inner direction."""
    # Which outputs an outer transform of a tangent differentiates is unknown here. A
    # plan refuses by name only when its refusal holds for every output.
    refusal = getattr(tangent, "refusal", None)
    if refusal is not None and (error := refusal()) is not None:
        raise error
    rule = getattr(tangent, "mixed", None)
    if rule is None or len(results) != 1 or results[0].shape or results[0].dtype.kind != "f":
        raise Unsupported("second derivatives of a plan require a scalar mixed variation")
    residuals, inner = primals[:residual_count], primals[residual_count:]
    changes = tuple(map(ad.instantiate_zeros, directions))
    outer, cross = changes[:residual_count], changes[residual_count:]
    weights = rule(residuals, outer, (jnp.ones((), results[0].dtype),))
    mixed = sum(jnp.real(jnp.sum(w * v)) for w, v in zip(weights, inner, strict=True))
    return tangent(residuals, inner), (mixed + tangent(residuals, cross)[0],)


def _second_derivative(*args, **options):
    raise Unsupported("second derivatives of a plan require a supported forward-over-reverse rule")


_linear.def_impl(_evaluate)
_linear.def_abstract_eval(lambda *args, results, **options: results)
mlir.register_lowering(_linear, mlir.lower_fun(_evaluate, multiple_results=True))
ad.primitive_transposes[_linear] = _transpose
ad.primitive_jvps[_linear] = _linear_jvp
batching.primitive_batchers[_linear] = _batch


def linear(
    residuals: tuple[Array, ...],
    tangents: tuple[Array, ...],
    *,
    tangent: Callable[[tuple, tuple], tuple],
    transpose: Callable[[tuple, tuple], tuple],
    results: tuple[Any, ...],
) -> tuple[Array, ...]:
    """`tangent(residuals, tangents)`, linear in `tangents`, whose transpose with respect
    to them is `transpose(residuals, cotangents)`. `results` are the abstract values of
    the outputs. Symbolic zero input tangents are passed as zeros. The transpose
    receives None for unseeded outputs."""
    return tuple(
        _linear.bind(
            *residuals,
            *(ad.instantiate_zeros(t) for t in tangents),
            residual_count=len(residuals),
            tangent=tangent,
            transpose=transpose,
            results=results,
        )
    )
