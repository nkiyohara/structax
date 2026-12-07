import torch
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten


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


def _unit(x):
    return torch.where(x == 0, 1, x)


def _magnitude(x):
    return x.abs().amax() if x.numel() else x.real.new_zeros(())


def _norm(v):
    scale = _unit(_magnitude(v))
    return scale * torch.linalg.vector_norm(v / scale)


def conjugate_gradient(action, b, precondition=None, *, rtol, atol, max_iterations, x0=None):
    if min(rtol, atol, max_iterations) < 0:
        raise ValueError("Tolerances and the iteration limit must be nonnegative")
    if b.ndim not in (1, 2) or not (b.is_floating_point() or b.is_complex()):
        raise ValueError("CG needs a real or complex vector, or a matrix of right-hand sides")

    if x0 is not None and (x0.shape != b.shape or x0.dtype != b.dtype):
        raise ValueError("x0 must have the RHS shape and dtype")

    def column(rhs, guess=None):
        zero = rhs.new_zeros((), dtype=torch.int32)
        scale = _unit(_magnitude(rhs))
        residual = rhs / scale
        norm = _norm(residual)
        threshold = rtol * norm + atol / scale
        x = torch.zeros_like(rhs) if guess is None else guess / scale
        status = zero
        if guess is not None:
            image, status = action(guess)
            residual = (rhs - image) / scale
            norm = _norm(residual)
        initial = (
            zero,
            status,
            x,
            residual,
            x,
            norm.new_zeros(()),
            norm.new_ones(()),
            norm > threshold,
        )

        def active(state):
            count, status, _, _, _, _, _, ready = state
            return (count < max_iterations) & (status == 0) & ready

        def step(state):
            count, _, x, residual, previous, rho, m_scale, _ = state
            z, status = precondition(residual) if precondition else (residual, zero)
            first = count == 0
            m_scale = torch.where(first, _unit(_magnitude(z)), m_scale)
            z = z / m_scale
            next_rho = torch.vdot(residual, z).real
            direction = torch.where(first, z, z + (next_rho / _unit(rho)) * previous)

            def advance():
                image, action_status = action(direction)
                curvature = torch.vdot(direction, image).real
                valid = (curvature > 0) & torch.isfinite(curvature)
                alpha = next_rho / torch.where(valid, curvature, 1)
                next_x = torch.where(valid, x + alpha * direction, x)
                next_residual = torch.where(valid, residual - alpha * image, residual)
                return (
                    count + 1,
                    torch.maximum(status, action_status),
                    next_x,
                    next_residual,
                    valid & (_norm(next_residual) > threshold),
                )

            def stop():
                return count, status, x, residual, zero.bool()

            usable = (status == 0) & (next_rho > 0) & torch.isfinite(next_rho)
            count, status, x, residual, ready = conditional(usable, advance, stop)
            return count, status, x, residual, direction, next_rho, m_scale, ready

        count, status, x, *_ = while_loop(active, step, initial) if max_iterations else initial
        x = x * scale
        image, final_status = action(x)
        status = torch.maximum(status, final_status)
        error = _norm((rhs - image) / scale)
        converged = torch.isfinite(error) & (error <= threshold) & (status == 0)
        return x, converged, count, status

    if b.ndim == 1:
        return column(b, x0)
    if b.shape[1] == 0:
        info = b.new_empty((0,), dtype=torch.int32)
        return b.clone(), info.bool(), info, info
    xs, converged, iterations, statuses = zip(
        *(column(b[:, i], None if x0 is None else x0[:, i]) for i in range(b.shape[1])), strict=True
    )
    return (
        torch.stack(xs, dim=1),
        torch.stack(converged),
        torch.stack(iterations),
        torch.stack(statuses),
    )


def while_loop(condition, body, state):
    if torch.compiler.is_compiling():
        # Higher-order loops require fresh outputs, even for unchanged state.
        def step(state):
            return (tree_map(torch.clone, body(state)),)

        (result,) = torch.while_loop(condition, step, (tree_map(torch.clone, state),))
        return result
    while condition(state):
        state = body(state)
    return state


def conditional(test, yes, no):
    if torch.compiler.is_compiling():
        return torch.cond(
            test, lambda: tree_map(torch.clone, yes()), lambda: tree_map(torch.clone, no())
        )
    return yes() if test else no()


def set_at(array, index, value):
    if isinstance(index, torch.Tensor):
        return array.index_copy(0, index.long().reshape(1), value.to(array.dtype).unsqueeze(0))
    updated = array.clone()
    updated[index] = value
    return updated
