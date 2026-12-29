import threading
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.compiler import is_dynamo_compiling
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from .torch_closures import defer_capture_checks
from .torch_scaling import accuracy


def scan(step, state, inputs, *, reverse=False):
    leaves, structure = tree_flatten(inputs)
    n = leaves[0].shape[0]
    order = range(n - 1, -1, -1) if reverse else range(n)
    outputs = []
    for i in order:
        args = tree_unflatten([leaf[i] for leaf in leaves], structure)
        state, item = step(state, args)
        outputs.append(item)
    if reverse:
        outputs.reverse()
    return state, tree_map(lambda *items: torch.stack(items), *outputs)


def associative_scan(combine, inputs, *, reverse=False):
    """Inclusive prefixes of an associative, batch-preserving PyTree operation.

    Hillis–Steele doubling takes ceil(log2(n)) calls and O(n log n) work,
    without padding or identities. Like other parallel scans, floating-point
    reassociation can change rounding; range-sensitive callers must validate
    the result against their original recurrence.
    """
    leaves, _ = tree_flatten(inputs)
    if not leaves or any(not leaf.ndim for leaf in leaves):
        raise ValueError("associative_scan needs leaves with a leading sequence axis")
    n = leaves[0].shape[0]
    if any(leaf.shape[0] != n for leaf in leaves):
        raise ValueError("associative_scan leaves must have the same sequence length")
    result = tree_map(lambda x: x.flip((0,)), inputs) if reverse else inputs
    stride = 1
    while stride < n:
        left = tree_map(lambda x: x[:-stride], result)
        right = tree_map(lambda x: x[stride:], result)
        combined = combine(left, right)
        result = tree_map(lambda x, y: torch.cat((x[:stride], y)), result, combined)
        stride *= 2
    return tree_map(lambda x: x.flip((0,)), result) if reverse else result


def affine_scan(sequential, step, state, *arrays, block_sources=False, dense_transfers=False):
    """Parallel affine prefixes with a detached range/residual acceptance check.

    The sequential recurrence remains the reference when reassociation leaves
    the normal floating-point range. Never differentiate a rejected trial.
    """
    n = arrays[0].shape[0]
    if n < 64 or not (state.is_floating_point() or state.is_complex()):
        return sequential(step, state, *arrays)

    def magnitude(x):
        return torch.maximum(x.real.abs(), x.imag.abs()) if x.is_complex() else x.abs()

    def in_range(x):
        precision = torch.finfo(x.dtype)
        low = (4 * precision.tiny) ** 0.5
        high = precision.max**0.5 / (4 * max(state.shape[0], 1))
        return torch.all(
            torch.isfinite(x) & ((x == 0) | ((magnitude(x) >= low) & (magnitude(x) <= high))),
            dim=(-2, -1),
        )

    def transport(a, b):
        return a @ b if dense_transfers else a * b

    def prefix(initial, *rows):
        if block_sources:
            source, *transfers = rows
        else:
            _, v, rhs, *transfers = rows
            source = v[:, :, None] * rhs[:, None, :]
        if not transfers:
            ends = associative_scan(torch.add, source) + initial
            return ends, source, source, None, in_range(ends).all()
        transfer = transfers[0] if dense_transfers else transfers[0][:, :, None]
        injection = source if block_sources else transfer * source

        def compose(left, right):
            p, q, good_left = left
            a, b, good_right = right
            product, value = transport(a, p), transport(a, q) + b
            # Diagonal prefix products may harmlessly decay to zero in a
            # contractive recurrence. Still check every source intermediate
            # and the original rows below; dense products additionally need
            # range checks before cancellation can hide a bad intermediate.
            product_safe = (
                in_range(product) if dense_transfers else torch.isfinite(product).all(dim=(-2, -1))
            )
            good = good_left & good_right & product_safe & in_range(value)
            return product, value, good

        products, ends, safe = associative_scan(
            compose, (transfer, injection, in_range(transfer) & in_range(injection))
        )
        ends = transport(products, initial) + ends
        return ends, source, injection, transfer, safe.all()

    def starts(ends, initial):
        return torch.cat((initial[None], ends[:-1]))

    def valid(initial, *rows):
        ends, source, injection, transfer, safe = prefix(initial, *rows)
        incoming = starts(ends, initial)
        transported = incoming if transfer is None else transport(transfer, incoming)
        expected = (
            transfer * (incoming + source)
            if transfer is not None and not block_sources
            else transported + injection
        )
        scale = torch.maximum(magnitude(transported), magnitude(injection))
        scale = torch.maximum(scale, magnitude(expected))
        return safe & torch.all(
            torch.isfinite(ends)
            & torch.isfinite(scale)
            & (magnitude(ends - expected) <= (32 * torch.finfo(ends.dtype).eps) * scale)
        )

    def parallel():
        ends, *_ = prefix(state, *arrays)
        incoming = starts(ends, state)
        outputs = incoming if block_sources else (arrays[0][:, None, :] @ incoming)[:, 0, :]
        return ends[-1], outputs, ends.new_zeros((n,), dtype=torch.int32)

    safe = valid(*(x.detach() for x in (state, *arrays)))
    return conditional(safe, parallel, lambda: sequential(step, state, *arrays))


def _unit(x):
    return torch.where(x == 0, 1, x)


def conjugate_gradient(action, b, precondition=None, *, rtol, atol, max_iterations, x0=None):
    """Independent CG recurrences batched over vector-valued action regions.

    Each RHS keeps its own scaling, convergence, iteration count and status.
    Inactive columns receive zero directions and cannot contribute statuses;
    convergence is decided only by a fresh application of the original action
    to the unscaled equation, since scaling can drop rows far below the largest.
    """
    if min(rtol, atol, max_iterations) < 0:
        raise ValueError("Tolerances and the iteration limit must be nonnegative")
    if b.ndim not in (1, 2) or not (b.is_floating_point() or b.is_complex()):
        raise ValueError("CG needs a real or complex vector, or a matrix of right-hand sides")

    if x0 is not None and (x0.shape != b.shape or x0.dtype != b.dtype):
        raise ValueError("x0 must have the RHS shape and dtype")

    vector = b.ndim == 1
    rhs = b[:, None] if vector else b
    guess = None if x0 is None else (x0[:, None] if vector else x0)
    columns = rhs.shape[1]
    zero = rhs.new_zeros((columns,), dtype=torch.int32)
    if columns == 0:
        return rhs.clone(), zero.bool(), zero, zero

    def apply(function, values):
        # Regions take vectors, even when the outer solve has several RHS.
        # vmap preserves that contract while batching every tensor operation.
        if vector:
            image, status = function(values[:, 0])
            return image[:, None], status.expand(columns)
        return torch.func.vmap(function, in_dims=1, out_dims=(1, 0))(values)

    def magnitude(values):
        return values.abs().amax(dim=0) if values.shape[0] else values.real.new_zeros((columns,))

    def norm(values):
        scale = _unit(magnitude(values))
        return scale * torch.linalg.vector_norm(values / scale, dim=0)

    scale = _unit(magnitude(rhs))
    residual = rhs / scale
    threshold = rtol * norm(residual) + atol / scale
    x = torch.zeros_like(rhs) if guess is None else guess / scale
    status = zero
    if guess is not None:
        image, status = apply(action, guess)
        residual = (rhs - image) / scale
    initial = (
        zero,
        status,
        x,
        residual,
        torch.zeros_like(x),
        scale.new_zeros((columns,)),
        scale.new_ones((columns,)),
        norm(residual) > threshold,
    )

    def active(state):
        count, status, _, _, _, _, _, ready = state
        return ((count < max_iterations) & (status == 0) & ready).any()

    def step(state):
        count, status, x, residual, previous, rho, m_scale, ready = state
        live = (count < max_iterations) & (status == 0) & ready
        masked = torch.where(live, residual, 0)
        z, m_status = apply(precondition, masked) if precondition else (masked, zero)
        status = torch.maximum(status, torch.where(live, m_status, 0))
        first = count == 0
        m_scale = torch.where(live & first, _unit(magnitude(z)), m_scale)
        z = torch.where(live, z / m_scale, 0)
        next_rho = (residual.conj() * z).sum(dim=0).real
        usable = live & (status == 0) & (next_rho > 0) & torch.isfinite(next_rho)
        beta = torch.where(usable, next_rho, 0) / _unit(rho)
        direction = torch.where(usable, torch.where(first, z, z + beta * previous), 0)
        image, action_status = apply(action, direction)
        status = torch.maximum(status, torch.where(usable, action_status, 0))
        curvature = (direction.conj() * image).sum(dim=0).real
        valid = usable & (curvature > 0) & torch.isfinite(curvature)
        alpha = torch.where(valid, next_rho, 0) / torch.where(valid, curvature, 1)
        next_x = torch.where(valid, x + alpha * direction, x)
        next_residual = torch.where(valid, residual - alpha * image, residual)
        return (
            count + usable.to(count.dtype),
            status,
            next_x,
            next_residual,
            torch.where(usable, direction, previous),
            torch.where(usable, next_rho, rho),
            m_scale,
            valid & (norm(next_residual) > threshold),
        )

    result = while_loop(active, step, initial) if max_iterations else initial
    count, status, x, *_ = result
    x = x * scale
    image, final_status = apply(action, x)
    status = torch.maximum(status, final_status)
    converged = accuracy.within_tolerance(image, rhs, rtol, atol) & (status == 0)
    if vector:
        return x[:, 0], converged[0], count[0], status[0]
    return x, converged, count, status


_capturing = ContextVar("structax_capturing_loop", default=False)


def while_loop(condition, body, state):
    if torch.compiler.is_compiling():
        # Higher-order loops require fresh outputs, even for unchanged state.
        def step(state):
            return (tree_map(torch.clone, body(state)),)

        initial = (tree_map(torch.clone, state),)
        if torch.compiler.is_dynamo_compiling() or _capturing.get():
            # A loop inside a loop body, or one Dynamo is already tracing.
            (result,) = torch.while_loop(condition, step, initial)
        else:
            with defer_capture_checks():
                (result,) = _capture_loop(condition, step, initial)
        return result
    while condition(state):
        state = body(state)
    return state


def _capture_loop(condition, step, initial):
    """Capture an outermost loop with the sizes of its own state.

    Every loop is captured through the code of `step`. Once Dynamo has seen that
    code with states of two shapes, as it does for a second plan, it would make
    the sizes symbolic, and Inductor cannot lower a loop that carries them.
    """
    with _capture_scope(), torch.compiler.config.patch(automatic_dynamic_shapes=False):
        return torch.while_loop(condition, step, initial)


@contextmanager
def _capture_scope():
    token = _capturing.set(True)
    try:
        yield
    finally:
        _capturing.reset(token)


class _SelectionState(threading.local):
    def __init__(self) -> None:
        self.active = False


_selection = _SelectionState()
_transforms_active = torch._C._are_functorch_transforms_active


def with_selection(function, *args):
    """Call a function whose conditionals evaluate both branches and select a result.

    `torch.cond` returns wrong values inside `torch.func.jvp` in a compiled graph that a
    backend runs operation by operation.
    """
    previous = _selection.active
    _selection.active = True
    try:
        return function(*args)
    finally:
        _selection.active = previous


def conditional(test, yes, no):
    if torch.compiler.is_compiling():
        # Nested torch.func transforms cannot differentiate torch.cond
        # reliably, even when the predicate itself has been detached.
        if _selection.active or _transforms_active():
            return tree_map(lambda a, b: torch.where(test, a, b), yes(), no())
        if is_dynamo_compiling():
            return torch.cond(
                test, lambda: tree_map(torch.clone, yes()), lambda: tree_map(torch.clone, no())
            )
        with defer_capture_checks():
            return torch.cond(
                test, lambda: tree_map(torch.clone, yes()), lambda: tree_map(torch.clone, no())
            )
    if torch.jit.is_tracing() or mapped(test):
        # A Python truth test would freeze the traced example's branch.
        # Mapped lanes can also disagree on the predicate.
        return tree_map(lambda x, y: torch.where(test, x, y), yes(), no())
    return yes() if test else no()


def set_at(array, index, value):
    if isinstance(index, torch.Tensor):
        return array.index_copy(0, index.long().reshape(1), value.to(array.dtype).unsqueeze(0))
    updated = array.clone()
    updated[index] = value
    return updated


def mapped(value):
    """Look through any nested grad or JVP levels for a mapped tensor."""
    ft = torch._C._functorch
    for x in tree_flatten(value)[0]:
        while isinstance(x, torch.Tensor) and ft.is_functorch_wrapped_tensor(x):
            if ft.is_batchedtensor(x):
                return True
            x = ft.get_unwrapped(x)
    return False


def masked_loop(active, body, state):
    """Run until the last lane stops. The body freezes all inactive lanes."""

    def more(state):
        live = active(state)
        if not torch.compiler.is_compiling():
            # Only the loop predicate crosses the eager vmap boundary.
            ft = torch._C._functorch
            while ft.is_functorch_wrapped_tensor(live):
                live = ft.get_unwrapped(live)
        return live.any()

    return while_loop(more, body, state)
