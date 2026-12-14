"""Arnoldi function actions and held-subspace Fréchet derivatives."""

from ... import kernels
from ...backends import working_dtype
from ...calculus.derivatives import operator_variation
from ...checks import orthogonality_tolerance, relation_tolerance
from ...ir import ask, guard, hold, measure, require
from ...methods import ArnoldiFunction, iteration_tolerance
from ...operators import AppliedFunction
from ...queries import Apply, apply, working_precision
from ...result import Status
from ...rules.core import Pullback, derivative, reduction, tangent
from ...rules.forwarding import as_original
from ._common import Array, _columns, _length
from .derivatives import matrix_function_pullback, matrix_function_tangent
from .scalar import _map_nodes
from .schur_parlett import atomic_blocks, cluster_labels, hermite, parlett, reorder

_PROOF = "Structax.ExpClosures.arnoldi_function_exact"
_REFERENCE = "Y. Saad, SIAM J. Numer. Anal. 29 (1992), https://doi.org/10.1137/0729014"


def _basis(action, vector, steps):
    """Fixed-shape Arnoldi with two orthogonalization passes and safe breakdown."""
    n = int(vector.shape[0])
    magnitude = _length(vector)
    active = magnitude > 0
    direction = vector / kernels.where(active, magnitude, 1)
    basis, images, active_columns = [], [], []
    threshold = orthogonality_tolerance(n, vector.dtype)
    for step in range(steps):
        basis.append(direction[:, None])
        active_columns.append(active[None])
        q = kernels.concatenate(tuple(basis), axis=1)
        image = action(direction)
        images.append(image[:, None])
        residual = image - q @ (q.conj().T @ image)
        residual -= q @ (q.conj().T @ residual)
        length = _length(residual)
        # A tiny residual can reach a large nonnormal direction on the next step.
        # Only an exact zero is a happy breakdown; relative cutoffs can return a
        # completely wrong function value while the projection defect is tiny.
        active &= length > 0
        candidate = residual / kernels.where(active, length, 1)
        if step + 1 < steps:
            # At numerical breakdown, normalization can magnify the component
            # along Q. Complete deterministically instead of accepting duplicate
            # columns or declaring the tiny residual an invariant subspace.
            overlaps = _length(q.conj().T @ candidate)
            squares = kernels.abs(q) * kernels.abs(q)
            leverage = kernels.sum(squares, axis=1)
            rows = kernels.arange(vector, n=n)
            smallest = -kernels.max(-leverage)
            pivot = -kernels.max(kernels.where(kernels.eq(leverage, smallest), -rows, -n))
            fresh = kernels.one_hot(pivot, n=n, dtype=vector.dtype)
            fresh -= q @ (q.conj().T @ fresh)
            fresh -= q @ (q.conj().T @ fresh)
            fresh_length = _length(fresh)
            fresh /= kernels.where(fresh_length > 0, fresh_length, 1)
            candidate = kernels.where(overlaps <= threshold / (4 * steps), candidate, fresh)
        direction = kernels.where(active, candidate, 0)
    images = kernels.concatenate(tuple(images), axis=1)
    present = kernels.concatenate(tuple(active_columns))
    h = q.conj().T @ images
    # Inactive padded modes are decoupled, and placed at 1 for log/root domains.
    identity = kernels.eye(n=steps, dtype=h.dtype)
    h += identity * kernels.where(present, 0, 1)
    defect = images - q @ h
    orthogonal = _length(q.conj().T @ q - identity * kernels.astype(present, dtype=h.dtype))
    valid = kernels.all(kernels.isfinite(images)) & (orthogonal <= threshold)
    count = kernels.sum(kernels.astype(present, dtype="index"))
    complete = kernels.where(kernels.eq(count, n), True, kernels.eq(active, False))
    invariant = complete & (
        _length(defect) <= relation_tolerance(n, vector.dtype) * _length(images)
    )
    return q, h, defect, magnitude, count, invariant, valid


def _function(a, h, size):
    core, rotation, status = kernels.schur(
        kernels.astype(h, dtype=working_dtype(h.dtype, "complex"))
    )
    labels = cluster_labels(a.function, kernels.diagonal(core))
    core, change, labels = reorder(core, labels)
    nodes, mapped, allowed, finite = _map_nodes(a, kernels.diagonal(core), schur=True)
    rotation = rotation @ change
    # Exact breakdown pads the projected matrix. Only Schur vectors belonging
    # to the active leading block can contribute to the function or its domain.
    rows = kernels.arange(n=h.shape[0]) < size
    weights = kernels.abs(rotation)
    present = kernels.sum(kernels.where(rows[:, None], weights * weights, 0), axis=0) > 0.5
    mapped = kernels.where(present, mapped, kernels.where(allowed & finite, mapped, 0))
    f = parlett(core, atomic_blocks(a, core, nodes, mapped, labels), labels)
    return (
        rotation @ f @ rotation.conj().T,
        nodes,
        mapped,
        labels,
        present,
        kernels.eq(status, 0) & kernels.all(kernels.where(present, allowed & finite, True)),
    )


@reduction(Apply, batchable=False, method=ArnoldiFunction, proof=_PROOF, reference=_REFERENCE)
def apply_function_arnoldi(a: AppliedFunction, vector: Array, method: ArnoldiFunction):
    """Evaluate f on the small Hessenberg projection for each RHS."""
    dtype = working_precision(a, vector)
    columns = _columns(as_original(vector, dtype))
    n, count = map(int, columns.shape)
    if not n or not count:
        return kernels.zeros(vector.shape, dtype=dtype, like=vector)
    steps = min(n, method.num_steps)
    values, passes, checks, errors, residuals, iterations = [], [], [], [], [], []
    # CPU Schur is not batch-transformable on every backend. Each RHS has
    # independent Ritz data and status, including the zero column.
    for i in range(count):
        q, h, defect, magnitude, size, invariant, valid = _basis(
            lambda x: ask(apply(a.operand, x)), columns[:, i], steps
        )
        f, nodes, mapped, labels, present, defined = _function(a, h, size)
        for name, item in (
            ("basis", q),
            ("core", h),
            ("function", f),
            ("nodes", nodes),
            ("mapped", mapped),
            ("labels", labels),
            ("present", present),
            ("size", size),
        ):
            hold(f"{name}_{i}", item)
        image = magnitude * (q @ f[:, 0])
        residual = magnitude * _length(defect @ f[:, 0])
        error = kernels.constant(value=float("inf"), dtype=magnitude.dtype)
        if steps > 1 and steps < n:
            previous, _, _, _, _, prior_ok = _function(a, h[:-1, :-1], size)
            error = magnitude * _length(f[:, 0] - kernels.pad(previous[:, 0], after=1))
            defined &= kernels.where(invariant, True, prior_ok)
        error = kernels.where(invariant, 0, kernels.maximum(error, residual))
        passed = error <= iteration_tolerance(method, dtype) * _length(image)
        values.append(as_original(image, dtype)[:, None])
        passes.append(passed[None])
        checks.append((valid & defined & kernels.all(kernels.isfinite(image)))[None])
        errors.append(error[None])
        residuals.append(residual[None])
        iterations.append(size[None])

    def per_rhs(items):
        return items[0][0] if vector.ndim == 1 else kernels.concatenate(tuple(items))

    measure("iterations", per_rhs(iterations))
    measure("error_indicator", per_rhs(errors))
    measure("residual_norm", per_rhs(residuals))
    return guard(
        values[0][:, 0] if vector.ndim == 1 else kernels.concatenate(tuple(values), axis=1),
        require(per_rhs(passes), Status.NOT_CONVERGED, per_column=vector.ndim == 2),
        require(per_rhs(checks), per_column=vector.ndim == 2),
    )


def _projected(query, varied, vector, held, *, adjoint=False):
    columns = _columns(vector)
    output = []
    for i in range(int(columns.shape[1])):
        q, h, f = (held[f"{name}_{i}"] for name in ("basis", "core", "function"))
        coordinates = q.conj().T @ columns[:, i]
        if adjoint:
            result = f.conj().T @ coordinates
        else:
            # Upper block of the Newton polynomial on [[H,E],[0,H]].
            nodes, mapped, labels, present, size = (
                held[f"{name}_{i}"] for name in ("nodes", "mapped", "labels", "present", "size")
            )
            # Ignore artificial roots in the Newton polynomial. In particular,
            # they never increase the order of Taylor data needed from a callback.
            labels = kernels.where(present, labels, int(h.shape[0]))
            order = kernels.argsort(labels)
            nodes, weights = hermite(
                query.operator, *(kernels.gather(x, order) for x in (nodes, mapped, labels))
            )
            weights = [kernels.where(size * 2 > j, w, 0) for j, w in enumerate(weights)]
            projected = q.conj().T @ operator_variation(query.operator.operand, varied.operand, q)
            fixed_rhs = q.conj().T @ _columns(query.vector)[:, i]
            lower = weights[-1] * fixed_rhs
            upper = lower * 0
            for j in reversed(range(len(weights) - 1)):
                upper = h @ upper - nodes[j] * upper + projected @ lower
                lower = h @ lower - nodes[j] * lower + weights[j] * fixed_rhs
            result = upper + f @ coordinates
        output.append((q @ result)[:, None])
    result = output[0][:, 0] if vector.ndim == 1 else kernels.concatenate(tuple(output), axis=1)
    return as_original(
        result, query.vector.dtype if adjoint else working_precision(query.operator, vector)
    )


@tangent(
    Apply,
    specializes=matrix_function_tangent,
    producers=(apply_function_arnoldi,),
    proof="Structax.PhiDeriv.projected_frechet",
)
def arnoldi_function_tangent(query, value, d, *, held):
    """Apply the Fréchet derivative of the held compression."""
    if 0 in value.shape:
        return value * 0
    return d(lambda q: _projected(query, q.operator, q.vector, held))


@derivative(
    Apply,
    specializes=matrix_function_pullback,
    producers=(apply_function_arnoldi,),
    proof="Structax.PhiDeriv.projected_frechet",
)
def arnoldi_function_pullback(query, value, cotangent, *, held):
    """Transpose the held compression in the real inner product."""
    if 0 in value.shape:
        return Pullback({"vector": value * 0}, lambda _: kernels.real(kernels.sum(value * 0)))

    def scalar(operator):
        change = _projected(query, operator, query.vector * 0, held)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * change))

    return Pullback({"vector": _projected(query, None, cotangent, held, adjoint=True)}, scalar)


rules = (apply_function_arnoldi, arnoldi_function_tangent, arnoldi_function_pullback)
