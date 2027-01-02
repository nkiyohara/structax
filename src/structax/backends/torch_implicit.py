"""Dense real implicit equations under native Torch transformations.

Explicit leading axes become a single lane axis outside the higher-order
loop. Only the callback and its differential see individual states.
"""

from math import isfinite, prod
from operator import index

import torch
from torch.utils import _pytree

from ..errors import Unsupported
from ..result import Diagnostics, Result, Status
from .accuracy import Accuracy
from .base import CachedFactors
from .torch import _FirstDerivative, fullgraph, numpy_dtype
from .torch_loops import masked_loop


@torch.compiler.assume_constant_result
def _pivot_tolerance(n, dtype):
    accuracy = Accuracy(torch, numpy_dtype, lambda: numpy_dtype(torch.get_default_dtype()))
    return accuracy.pivot_tolerance(n, dtype)


def _substitute(lu, pivots, valid, rhs, adjoint, anchor):
    # torch 2.15 lu_solve can mix factors across nested vmap levels. In
    # A = P L U, apply P.T before the forward solves and P after the adjoints.
    permutation, lower, upper = torch.lu_unpack(lu, pivots)
    source = -torch.where(valid[:, None], rhs, 0).unsqueeze(-1)
    if adjoint:
        y = torch.linalg.solve_triangular(upper.mT, source, upper=False)
        y = torch.linalg.solve_triangular(lower.mT, y, upper=True, unitriangular=True)
        y = permutation @ y
    else:
        y = torch.linalg.solve_triangular(
            lower, permutation.mT @ source, upper=False, unitriangular=True
        )
        y = torch.linalg.solve_triangular(upper, y, upper=True)
    y = y.squeeze(-1)
    valid = valid & y.isfinite().all(-1)
    # Recovery sends a zero cotangent to each rejected lane. Both the dual
    # and the connection to unused parameters must vanish in that lane.
    # A zero forward direction, in contrast, cannot certify a failed solve.
    failed = ~valid
    if adjoint:
        failed = failed & (rhs != 0).any(-1)
    fill = torch.where(failed, float("nan"), torch.zeros_like(anchor))
    return torch.where(valid[:, None], y, fill[:, None]), fill


class _Response(torch.autograd.Function):
    """Install the implicit differential at x, keeping iteration out of AD.

    The zero argument connects even unused parameters to the failure rule.
    It also keeps a path to the first-derivative boundary for constant seeds.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(x, residual, zero, lu, pivots, valid):
        return x.clone()

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs[2:])
        ctx.save_for_forward(*inputs[2:])

    @staticmethod
    def backward(ctx, bar):
        zero, lu, pivots, valid = ctx.saved_tensors
        dual, failed = _FirstDerivative.apply(_substitute, lu, pivots, valid, bar, True, zero)
        return None, dual, failed, None, None, None

    @staticmethod
    def jvp(ctx, dx, df, dzero, *unused):
        zero, lu, pivots, valid = ctx.saved_tensors
        change, _ = _FirstDerivative.apply(_substitute, lu, pivots, valid, df, False, zero)
        return change


@torch.compiler.allow_in_graph
def _response(x, residual, zero, lu, pivots, valid):
    # Keep the custom Function intact for Dynamo's eager backend. AOT traces
    # the tensor-only forward and pullback with every factor an explicit input.
    return _Response.apply(x, residual, zero, lu, pivots, valid)


def _tracked(value):
    # A BatchedTensor can hide requires_grad on its underlying tensor.
    if torch.compiler.is_compiling():
        return value.requires_grad
    ft = torch._C._functorch
    while ft.is_functorch_wrapped_tensor(value):
        if value.requires_grad:
            return True
        if ft.is_gradtrackingtensor(value) and torch.autograd.forward_ad._current_level >= 0:
            if torch.autograd.forward_ad.unpack_dual(value).tangent is not None:
                return True
        value = ft.get_unwrapped(value)
    return value.requires_grad


@torch.compiler.assume_constant_result
def _unsupported(message):
    raise Unsupported(message)


def _connect(vector, *params):
    # Multiplication before reduction supplies one zero per input coordinate.
    zero = vector.new_zeros(())
    for p in _pytree.tree_leaves(params):
        if isinstance(p, torch.Tensor) and (p.is_floating_point() or p.is_complex()):
            zero = zero + (p.real * 0).sum().to(vector.dtype)
    return zero


def _norm(f):
    scale = f.abs().amax(-1)
    return scale * torch.linalg.vector_norm(f / torch.where(scale == 0, 1, scale)[:, None], dim=-1)


def _newton(evaluate, jacobian, state, active, atol):
    def advance(state):
        x, f, norm, status, count = state
        live = active(state)
        matrix = jacobian(x)
        direction, info = torch.linalg.solve_ex(matrix, -f)
        good = (info == 0) & direction.isfinite().all(-1) & matrix.isfinite().all((-1, -2))
        direction = direction.to(x.dtype)

        def trial(scale):
            candidate = x + scale[:, None] * direction
            residual, error, code = evaluate(candidate)
            accepted = (code == 0) & ((error <= atol) | (error < (1 - 1e-4 * scale) * norm))
            return candidate, residual, error, code, accepted

        def searching(search):
            attempts, _, _, _, _, _, accepted = search
            return live & good & ~accepted & (attempts < 20)

        def halve(search):
            attempts, scale = search[:2]
            retry = searching(search)
            scale = torch.where(retry, scale / 2, scale)
            return attempts + retry.int(), scale, *trial(scale)

        one = torch.ones_like(norm)
        _, _, y, g, error, code, accepted = masked_loop(
            searching, halve, (torch.ones_like(count), one, *trial(one))
        )
        take = live & good & accepted
        reject = torch.where(code == 0, int(Status.NOT_CONVERGED), code)
        code = torch.where(good, reject, int(Status.UNRESOLVED))
        return (
            torch.where(take[:, None], y, x),
            torch.where(take[:, None], g, f),
            torch.where(take, error, norm),
            torch.where(live & ~take, code, status),
            count + live.int(),
        )

    return masked_loop(active, advance, state)


def _fixed(evaluate, state, active, history, relaxation, ridge):
    x = state[0]
    size = max(1, min(history, x.shape[-1] + 1))
    slots = torch.arange(size, device=x.device)
    storage = x.new_zeros((x.shape[0], size, x.shape[1]))

    def advance(state):
        x, f, norm, status, count, points, images = state
        live = active(state)
        y = x - relaxation * f
        if size > 1:
            slot = (slots == count[:, None] % size) & live[:, None]
            points = torch.where(slot[:, :, None], x[:, None], points)
            images = torch.where(slot[:, :, None], (x - f)[:, None], images)
            r = images - points
            scale = r.abs().amax((-1, -2), keepdim=True)
            r = r / torch.where(scale > 0, scale, 1)
            gram = r @ r.mT
            scale = gram.abs().amax((-1, -2), keepdim=True)
            gram = gram / torch.where(scale > 0, scale, 1)
            used = slots <= count[:, None]
            regularization = max(ridge, 10 * size * torch.finfo(x.dtype).eps)
            gram = gram + torch.diag_embed(
                torch.where(used, torch.full_like(norm[:, None], regularization), 1)
            )
            w, info = torch.linalg.solve_ex(gram, used.to(x.dtype))
            w = w / w.sum(-1, keepdim=True)
            proposal = (w[:, None, :] @ ((1 - relaxation) * points + relaxation * images))[:, 0, :]
            use = (count > 0) & (info == 0) & proposal.isfinite().all(-1)
            y = torch.where(use[:, None], proposal, y)
        g, error, code = evaluate(y)
        return (
            torch.where(live[:, None], y, x),
            torch.where(live[:, None], g, f),
            torch.where(live, error, norm),
            torch.where(live, code, status),
            count + live.int(),
            points,
            images,
        )

    return masked_loop(active, advance, (*state, storage, storage))[:5]


def eligible(initial, options):
    if not fullgraph():
        return False
    if torch._C._are_functorch_transforms_active():
        torch._dynamo.graph_break("Use ndims and in_axes for compiled implicit batches")
        return False
    if not isinstance(initial, torch.Tensor) or initial.dtype not in (torch.float32, torch.float64):
        return False
    if any(
        options.get(key) is not None
        for key in (
            "jacobian",
            "hessian",
            "residual_jacobian",
            "inner_method",
            "method",
            "constraints",
            "limits",
            "rules",
        )
    ) or options.get("derivative_method") not in (None, "direct"):
        return False
    ndims = options.get("ndims", 0)
    return initial.numel() > 0 and prod(initial.shape[ndims:]) <= 256


@torch._dynamo.error_on_graph_break(True)
def solve(
    origin,
    function,
    initial,
    args,
    ndims,
    in_axes,
    atol,
    max_iterations,
    options,
    derivative_method,
    *,
    verify=False,
    history=0,
    relaxation=1.0,
    ridge=1e-8,
):
    if any(option is not None for option in options) or derivative_method not in (None, "direct"):
        _unsupported(
            "Transformed implicit solves require default dense direct solves without custom options"
        )
    if not isinstance(initial, torch.Tensor) or initial.dtype not in (torch.float32, torch.float64):
        _unsupported("Transformed implicit solves require a float32 or float64 tensor state")
    ndims, max_iterations, history = index(ndims), index(max_iterations), index(history)
    if ndims < 0 or ndims > initial.ndim or (not ndims and in_axes is not None):
        raise ValueError("invalid ndims or in_axes")
    if max_iterations < 0 or atol < 0 or not isfinite(atol):
        raise ValueError("invalid iteration limit or tolerance")
    if history < 0 or not 0 < relaxation <= 1 or not isfinite(ridge) or ridge <= 0:
        raise ValueError("invalid Anderson parameters")
    if torch.compiler.is_compiling():
        # Loop bodies require a fixed coordinate layout across Dynamo recompiles.
        torch._dynamo.mark_static(initial)
    batch, shape = initial.shape[:ndims], initial.shape[ndims:]
    lanes, n = prod(batch), prod(shape)
    if not lanes or not 0 < n <= 256:
        _unsupported(
            "Transformed dense implicit solves need 1 to 256 coordinates and nonempty batches"
        )
    axes = (in_axes,) * len(args) if in_axes is None or isinstance(in_axes, int) else in_axes
    if len(axes) != len(args) or any(axis not in (0, None) for axis in axes):
        raise ValueError("in_axes needs a 0 or None per argument")

    def collapse(p):
        if p.shape[:ndims] != batch:
            raise ValueError("mapped argument leaves must match the leading batch shape")
        return p.reshape((lanes, *p.shape[ndims:]))

    params = tuple(
        _pytree.tree_map(collapse, p) if axis == 0 else p
        for p, axis in zip(args, axes, strict=True)
    )
    fixed = _pytree.tree_map(
        lambda p: p.detach().clone() if isinstance(p, torch.Tensor) else p, params
    )
    callback = torch.func.grad(function) if origin == "minimize" else function

    def equation(vector, *values):
        x = vector.reshape(shape)
        result = callback(x, *values)
        f = result.value if isinstance(result, Result) else result
        if f.shape != shape or f.dtype != x.dtype:
            raise TypeError("Transformed residual must preserve state shape and dtype")
        code = result.status if isinstance(result, Result) else 0
        if origin == "fixed_point":
            f = x - f
        return f.reshape(n), torch.as_tensor(code, dtype=torch.int32, device=x.device)

    mapped = torch.func.vmap(equation, in_dims=(0, *axes))
    derivative = torch.func.vmap(
        torch.func.jacrev(lambda x, *p: equation(x, *p)[0]), in_dims=(0, *axes)
    )

    def jacobian(x):
        return derivative(x, *fixed).detach()

    def evaluate(x):
        f, code = mapped(x, *fixed)
        if _tracked(f):
            _unsupported("Pass differentiable closed-over parameters as explicit solver arguments")
        norm = _norm(f)
        finite = x.isfinite().all(-1) & norm.isfinite()
        return f, norm, torch.where((code == 0) & ~finite, int(Status.UNRESOLVED), code)

    def active(state):
        return (state[3] == 0) & (state[2] > atol) & (state[4] < max_iterations)

    x = initial.detach().reshape(lanes, n)
    state = (x, *evaluate(x), x.new_zeros((lanes,), dtype=torch.int32))
    if max_iterations:
        if origin == "fixed_point":
            state = _fixed(evaluate, state, active, history, relaxation, ridge)
        else:
            state = _newton(evaluate, jacobian, state, active, atol)
    x, _, norm, status, count = state
    status = torch.where((status == 0) & (norm > atol), int(Status.NOT_CONVERGED), status)
    matrix = jacobian(x)
    if origin == "minimize":
        objective = torch.func.vmap(function, in_dims=(0, *axes))(
            x.reshape((lanes, *shape)), *fixed
        )
        status = torch.where((status == 0) & ~objective.isfinite(), int(Status.UNRESOLVED), status)
        if verify:
            finite = matrix.isfinite().all((-1, -2))
            spectrum = torch.linalg.eigvalsh(torch.where(finite[:, None, None], matrix, 0))
            threshold = n * torch.finfo(x.dtype).eps * spectrum.abs().amax(-1)
            unresolved = ~finite | (spectrum.abs().amin(-1) <= threshold)
            code = torch.where(
                unresolved,
                int(Status.UNRESOLVED),
                torch.where(spectrum[:, 0] < 0, int(Status.VIOLATED), 0),
            )
            status = torch.where(status == 0, code.int(), status)

    lu, pivots, info = torch.linalg.lu_factor_ex(matrix)
    scale = matrix.abs().amax((-1, -2))
    threshold = _pivot_tolerance(n, matrix.dtype) * scale
    resolved = lu.diagonal(dim1=-2, dim2=-1).abs().amin(-1) > threshold
    valid = (
        (status == 0)
        & (info == 0)
        & scale.isfinite()
        & (scale > 0)
        & lu.isfinite().all((-1, -2))
        & resolved
    )
    # Keep singular or nonfinite factors out of the triangular solves. The
    # original validity mask still controls the derivative in _substitute.
    unit = torch.eye(n, dtype=lu.dtype, device=lu.device)
    saved = CachedFactors.capture(_pytree, (torch.where(valid[:, None, None], lu, unit), pivots))

    def residual(vector, ok, *values):
        # A zero dual alone cannot suppress a nonfinite callback derivative.
        # Gate each leaf inside vmap, before shared parameters accumulate bars.
        def guard(p):
            if isinstance(p, torch.Tensor) and (p.is_floating_point() or p.is_complex()):
                return torch.where(ok, p, p.detach())
            return p

        point = torch.where(ok, vector, torch.ones_like(vector))
        return equation(point, *_pytree.tree_map(guard, values))[0]

    f = torch.func.vmap(residual, in_dims=(0, 0, *axes))(x, valid, *params)
    zero = torch.func.vmap(_connect, in_dims=(0, *axes))(x, *params)
    primal = torch.where((status == 0)[:, None], x, float("nan"))
    value = _response(primal, f, zero, *saved.restore(), valid)
    norm = norm.detach().reshape(batch)
    missing = torch.full_like(norm, float("nan"))
    diagnostics = Diagnostics(
        missing, count.reshape(batch), missing, residual_norm=norm, origin=origin
    )
    return Result(
        value.reshape(initial.shape),
        status.reshape(batch),
        diagnostics,
        _masked=True,
        status_axes=("batch",) * ndims,
    )
