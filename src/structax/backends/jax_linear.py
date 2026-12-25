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
import numpy as np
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
    mapped_tangent = jax.vmap(tangent, in_axes=(residual_axes, tangent_axes), axis_size=size)
    mapped = _mapped_outputs(
        tangent, (residual_axes, tangent_axes), size, arguments, residual_count, len(results)
    )
    if size == 0 and not all(mapped):
        return _empty_batch(arguments, axes, residual_count, tangent, transpose, results, mapped)

    def batched_tangent(residuals, tangents):
        # A fresh function: jax.vmap copies the attributes of the map it wraps,
        # and the curvature of one lane is no curvature of the mapped map.
        return _shared(mapped_tangent(residuals, tangents), mapped)

    batched_tangent.refusal = getattr(tangent, "refusal", None)
    batched_tangent.estimated = getattr(tangent, "estimated", False)
    # An outer derivative of the mapped map differentiates each lane.
    batched_tangent.lanes = (tangent, results, mapped, residual_axes, tangent_axes, size)
    mapped_transpose = jax.vmap(transpose, in_axes=(residual_axes, 0), axis_size=size)

    def batched_transpose(residuals, cotangents):
        bars = mapped_transpose(residuals, _one_lane(cotangents, mapped, size))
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
        results=tuple(
            ShapedArray((size, *a.shape), a.dtype, a.weak_type) if m else a
            for a, m in zip(results, mapped, strict=True)
        ),
    )
    return outputs, tuple(0 if m else None for m in mapped)


_probe = Primitive("structax_probe")
_probe.multiple_results = True
_probe.def_abstract_eval(lambda *arguments, record: arguments)


def _probe_batch(arguments, axes, *, record):
    record(tuple(d is not None for d in axes))
    return list(arguments), axes


batching.primitive_batchers[_probe] = _probe_batch


def _mapped_outputs(tangent, in_axes, size, arguments, residual_count, count):
    """Which outputs of a tangent map depend on a mapped input.

    The value of any other output has no batch axis, so its tangent must have none. A scan in
    JAX 0.10 and 0.12 otherwise gives that output an extra axis.
    """
    seen = []

    def record(axes):
        # JAX needs hashable parameters, which a list is not.
        seen.append(axes)

    def probed(residuals, tangents):
        return tuple(_probe.bind(*tangent(residuals, tangents), record=record))

    if not count:
        return ()
    shapes = tuple(ShapedArray(jnp.shape(x), jnp.result_type(x)) for x in arguments)
    jax.eval_shape(
        jax.vmap(probed, in_axes=in_axes, axis_size=size),
        shapes[:residual_count],
        shapes[residual_count:],
    )
    return seen[0] if seen else (False,) * count


def _empty_batch(arguments, axes, residual_count, tangent, transpose, results, mapped):
    """The outputs that do not depend on the mapped inputs, without any lane to take them from.

    Zeros stand in for a lane of the mapped inputs. The other outputs are empty.
    """
    kept = tuple(i for i, m in enumerate(mapped) if not m)
    lane = tuple(
        x if d is None else jnp.zeros(np.delete(x.shape, d), x.dtype)
        for x, d in zip(arguments, axes, strict=True)
    )

    def partial_tangent(residuals, tangents):
        outputs = tangent(residuals, tangents)
        return tuple(outputs[i] for i in kept)

    partial_tangent.refusal = getattr(tangent, "refusal", None)
    partial_tangent.estimated = getattr(tangent, "estimated", False)
    partial_tangent.part = tangent, results, kept
    rule = getattr(transpose, "linearize_pullback", False)
    pullback = transpose
    if rule:
        pullback = jax.custom_jvp(transpose)
        pullback.defjvp(rule if callable(rule) else lambda p, t: jax.jvp(transpose, p, t))

    def partial_transpose(residuals, cotangents):
        seeds = dict(zip(kept, cotangents, strict=True))
        return pullback(residuals, tuple(seeds.get(i) for i in range(len(results))))

    partial_transpose.linearize_pullback = bool(rule)
    found = linear(
        lane[:residual_count],
        lane[residual_count:],
        tangent=partial_tangent,
        transpose=partial_transpose,
        results=tuple(results[i] for i in kept),
    )
    outputs = dict(zip(kept, found, strict=True))
    return (
        tuple(
            jnp.zeros((0, *a.shape), a.dtype) if m else outputs[i]
            for i, (a, m) in enumerate(zip(results, mapped, strict=True))
        ),
        tuple(0 if m else None for m in mapped),
    )


def _shared(outputs, mapped):
    """One lane stands for all of them where they are equal."""
    return tuple(x if m else x[0] for x, m in zip(outputs, mapped, strict=True))


def _one_lane(cotangents, mapped, size):
    """Give the cotangent of a shared output to one lane, so the sum over lanes counts it once."""
    return tuple(
        c if m or c is None else jnp.zeros((size, *c.shape), c.dtype).at[0].set(c)
        for c, m in zip(cotangents, mapped, strict=True)
    )


def _linear_jvp(primals, directions, *, residual_count, tangent, transpose, results):
    """Vary the residuals of a tangent map T(r) t as well as its tangents.

    The change is T'(r)[dr] t + T(r) dt. The first term is a linear map of dr with
    transpose ȳ ↦ H(ȳ) t, where H(ȳ) dr = (T'(r)[dr])ᵀ ȳ is the curvature a plan
    supplies. It is symmetric, so reverse-over-forward needs one curvature sweep per
    cotangent, for outputs of any shape.
    """
    # Which outputs an outer transform of a tangent differentiates is unknown here. A
    # plan refuses by name only when its refusal holds for every output.
    refusal = getattr(tangent, "refusal", None)
    if refusal is not None and (error := refusal()) is not None:
        raise error
    if getattr(tangent, "estimated", False):
        # Its exact outputs keep second derivatives through forward over reverse.
        raise Unsupported(
            "second derivatives of a plan with an estimated output require a scalar mixed "
            "variation. Use jax.jvp over jax.grad for its exact outputs"
        )
    changes = tuple(None if isinstance(d, ad.Zero) else d for d in directions)
    return _vary_lanes(primals, changes, residual_count, tangent, results)


def _vary_lanes(primals, changes, residual_count, tangent, results):
    """The JVP of a tangent map, mapped over each of its nested lanes."""
    if (lanes := getattr(tangent, "lanes", None)) is not None:
        return _mapped_jvp(primals, changes, residual_count, *lanes)
    if (part := getattr(tangent, "part", None)) is not None:
        whole, every, kept = part
        value, change = _vary_lanes(primals, changes, residual_count, whole, every)
        return tuple(value[i] for i in kept), tuple(change[i] for i in kept)
    return _vary(primals, changes, residual_count, tangent, results)


def _vary(primals, changes, residual_count, tangent, results):
    """The JVP of one unmapped tangent map. None marks a zero change."""
    curvature = getattr(tangent, "curvature", None)
    if curvature is None:
        raise Unsupported("second derivatives of a plan require a mixed variation")
    residuals, inner = primals[:residual_count], primals[residual_count:]
    outer, cross = changes[:residual_count], changes[residual_count:]
    moving = tuple(outer[p] for p in tangent.positions)
    value = tangent(residuals, inner)
    if all(d is None for d in cross):
        change = tuple(jnp.zeros(a.shape, a.dtype) for a in results)
    else:
        zero = tuple(jnp.zeros_like(t) if d is None else d for d, t in zip(cross, inner))
        change = tangent(residuals, zero)
    if all(d is None for d in moving):
        return value, change

    def forward(fixed, dr):
        # Only a forward outer transform evaluates this map: one curvature
        # sweep per output entry pairs each basis cotangent with t.
        residuals, inner = fixed[:residual_count], fixed[residual_count:]
        return tuple(
            _entries(
                lambda seed, i=i: _seeded(curvature, (residuals, dr, inner), i, seed, len(results)),
                aval,
            )
            for i, aval in enumerate(results)
        )

    def backward(fixed, seeds):
        if all(seed is None for seed in seeds):
            return (None,) * len(moving)
        residuals, inner = fixed[:residual_count], fixed[residual_count:]
        return curvature(residuals, inner, seeds)

    points = tuple(residuals[p] for p in tangent.positions)
    mixed = linear(
        (*residuals, *inner),
        tuple(jnp.zeros_like(x) if d is None else d for d, x in zip(moving, points, strict=True)),
        tangent=forward,
        transpose=backward,
        results=results,
    )
    return value, tuple(a + b for a, b in zip(mixed, change, strict=True))


def _seeded(curvature, point, index, seed, count):
    residuals, direction, inner = point
    seeds = tuple(seed if i == index else None for i in range(count))
    bars = curvature(residuals, direction, seeds)
    return sum(jnp.real(jnp.sum(w * v)) for w, v in zip(bars, inner, strict=True) if w is not None)


def _entries(pairing, aval):
    """The entries y of an output from Re⟨ȳ, y⟩ at unit real and imaginary ȳ."""
    size = int(np.prod(aval.shape))
    if not size:
        return jnp.zeros(aval.shape, aval.dtype)
    basis = jnp.eye(size, dtype=aval.dtype)
    entries = jax.vmap(lambda e: pairing(e.reshape(aval.shape)))(basis)
    if jnp.issubdtype(aval.dtype, jnp.complexfloating):
        entries = entries - 1j * jax.vmap(lambda e: pairing(1j * e.reshape(aval.shape)))(basis)
    return entries.reshape(aval.shape).astype(aval.dtype)


def _mapped_jvp(primals, changes, residual_count, tangent, results, mapped, *mapping):
    """Differentiate each lane of a mapped tangent map, so each keeps its curvature."""
    residual_axes, tangent_axes, size = mapping
    axes = (*residual_axes, *tangent_axes)
    present = tuple(i for i, d in enumerate(changes) if d is not None)

    def lane(values, active):
        found = dict(zip(present, active, strict=True))
        lane_changes = tuple(found.get(i) for i in range(len(values)))
        return _vary_lanes(values, lane_changes, residual_count, tangent, results)

    in_axes = (axes, tuple(axes[i] for i in present))
    active = tuple(changes[i] for i in present)
    values, change = jax.vmap(lane, in_axes=in_axes, out_axes=0, axis_size=size)(primals, active)
    return _shared(values, mapped), _shared(change, mapped)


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
