"""The derivative of each kind of query, in reverse mode.

A cotangent reaches the operator's arrays through one device. The rule names a real
scalar that is linear in the operator, and the backend differentiates that scalar with
respect to the operator's arrays. For a solve the scalar is `−Re⟨λ, K x⟩`, a product
with K; for a log determinant it is `Re tr(K₀⁻¹ K)`, an ordinary trace query with the
factors of K₀ held fixed, answered by the same reductions as any trace. So the
gradient of a Kronecker-structured log determinant costs what its trace costs, a
matrix the size of K is never formed, and an iteration is never differentiated: the
adjoint system is solved by the same method as the original. An estimator named for a
trace or a diagonal uses the same probes in its derivative. Sketched estimators hold
their orthonormal bases fixed and estimate the mathematical derivative without
differentiating a factorization.

Nested products and sums compose the variations of their inverse and matrix-function
factors with the forward forms held fixed.

Cotangents are in the Hilbert pairing: a cotangent ȳ of y stands for dy ↦ Re⟨ȳ, dy⟩,
for real and complex values alike. A backend converts to its own convention.
A gradient is NaN where it depends, through a cotangent that is not zero, on an answer
or a pullback whose status is not `OK`, as at equal eigenvalues; it is never silently
wrong, and an answer whose cotangent is zero does not affect it.

Forward mode reads the same mathematics the other way, in `tangents.py`.
"""

from dataclasses import replace
from functools import partial, reduce
from operator import add, matmul
from typing import Any

from .. import kernels
from ..algebra import TensorNetwork
from ..algebra.autodiff import insert_direction, network_slots, slot_storage
from ..backends import canonical_dtype
from ..checks import structure_tolerance
from ..errors import Unsupported
from ..fields import array_leaves, map_leaves
from ..ir import ask, guard, require, verify_promise
from ..kernels import streams
from ..kernels.safe_math import guarded_branch
from ..methods import SLQ, CirculantEmbedding, HutchPP
from ..operators import (
    AppliedFunction,
    Block,
    BlockDiagonal,
    Dense,
    Factored,
    FixedExpression,
    FunctionVariation,
    Inverse,
    Kronecker,
    MappedDirectSum,
    MatrixFunction,
    NullSpace,
    Operator,
    Orthonormal,
    Product,
    Pseudoinverse,
    Sum,
    Toeplitz,
    Zero,
    diag,
    guard_operator,
    inv,
    operators_in,
    same,
)
from ..operators.expressions import ActionVariation
from ..operators.helpers import weight_value
from ..properties import assume, hermitian, invertible, unitary
from ..queries import (
    Apply,
    DenseEntries,
    DiagonalEntries,
    Eigenvalues,
    LeastSquares,
    LogAbsDet,
    LogDet,
    LogPDet,
    QuadraticForm,
    Query,
    Sample,
    SingularValues,
    SLogDet,
    Trace,
    entry_dtype,
    working_precision,
)
from ..rules import forms
from ..rules.core import Pullback, properties_of, pullback, reduction
from ..rules.forwarding import as_original
from . import differentials, second, spectral
from .blocks import bordered_semidefinite_parts
from .factorizations import matrix_action, matrix_orientation
from .named import (
    XTRACE_REFERENCE,
    diagonal_xdiag,
    on_coordinates,
    operator_product,
    sign_probes,
    trace_hutchpp,
    trace_xtrace,
)

Array = Any


def has_nested_action(a):
    return any(
        isinstance(part, (Inverse, AppliedFunction, Pseudoinverse, NullSpace))
        or (
            not part.variation_from_operands
            and type(part).action_variation is not Operator.action_variation
        )
        for part in operators_in(a)
    )


def needs_composed_variation(a):
    """Whether a query's coefficient contains an inverse or matrix function."""
    while isinstance(a, Factored):
        a = a.operator
    return has_nested_action(a.operand if isinstance(a, Inverse) else a)


def operator_variation(fixed, varied, rhs):
    """An action with the derivative of A(x) b at fixed A and b."""
    while isinstance(fixed, Factored):
        fixed = fixed.operator
    if type(varied).action_variation is not Operator.action_variation:
        if type(fixed) is not type(varied):
            if not has_nested_action(varied):
                # (dA) x needs no saved form of A, such as the factors of an assembled grid.
                return _apply(varied, rhs, columns=True)
            raise Unsupported("A nested variation requires the original operand structure")
        return fixed.action_variation(
            rhs, apply_operand=_apply, vary_operand=operator_variation, storage_tangent=varied
        )
    if isinstance(varied, Inverse):
        if fixed is None:
            raise Unsupported("nested inverse differentiation needs the saved coefficient forms")
        right = _apply(fixed, rhs, columns=True)
        coefficient = fixed.operand if isinstance(fixed, Inverse) else None
        operand, right = differentials.balanced_action(varied.operand, right)
        change = operator_variation(coefficient, operand, right)
        return -_apply(fixed, change, columns=True)
    if isinstance(varied, AppliedFunction):
        return _apply(FunctionVariation(FixedExpression(fixed), varied), rhs, columns=True)
    if isinstance(varied, (Pseudoinverse, NullSpace)):
        return _spectral_inverse_variation(fixed, varied, rhs)
    if not has_nested_action(varied):
        return _apply(varied, rhs, columns=True)
    if type(fixed) is not type(varied):
        raise Unsupported("nested differentiation needs the saved forms of the operator's parts")
    if isinstance(varied, TensorNetwork):
        return _network_operator_variation(fixed, varied, rhs)
    if isinstance(varied, Product):
        left, *rest = zip(fixed.factors, varied.factors, strict=True)
        actual = rhs
        change = None
        for original, variable in reversed(rest):
            term = operator_variation(original, variable, actual)
            change = term if change is None else _apply(original, change, columns=True) + term
            actual = _apply(original, actual, columns=True)
        original, variable = left
        return _apply(original, change, columns=True) + operator_variation(
            original, variable, actual
        )
    if isinstance(varied, Kronecker):
        # Along each axis, d(A x) = (dA) x + A dx.
        widths = tuple(part.shape[1] for part in fixed.factors)
        grid = kernels.reshape(rhs, shape=(*widths, *rhs.shape[1:]))
        change = None
        for axis, variable in enumerate(varied.factors):
            term = fixed.apply_axis(
                axis, grid, lambda part, x: operator_variation(part, variable, x)
            )
            change = term if change is None else term + fixed.apply_axis(axis, change, _apply)
            if axis + 1 < len(widths):
                grid = fixed.apply_axis(axis, grid, _apply)
        return kernels.reshape(change, shape=(fixed.shape[0], *rhs.shape[1:]))
    if isinstance(varied, Sum):
        return reduce(
            add,
            (
                w * operator_variation(a, da, rhs) + dw * _apply(a, rhs, columns=True)
                for w, dw, a, da in zip(
                    fixed.weights, varied.weights, fixed.terms, varied.terms, strict=True
                )
            ),
        )
    raise Unsupported("nested differentiation needs a supported decomposition of the operator")


def _network_operator_variation(fixed, varied, rhs):
    """Apply the sum of occurrence variations with the other generators held fixed."""
    shape = (fixed.shape[0], *rhs.shape[1:])
    fixed_slots = network_slots(fixed)

    def terms():
        for key, slot in network_slots(varied).items():
            value = slot_storage(slot)
            if not any(
                getattr(canonical_dtype(v), "kind", None) in ("f", "c") for v in array_leaves(value)
            ):
                continue
            if isinstance(value, Operator) and has_nested_action(value):
                primal = slot_storage(fixed_slots[key])
                value = ActionVariation(FixedExpression(primal), value)
            term = insert_direction(fixed, key, value)
            yield _apply(term, rhs, columns=True).reshape(shape)

    return reduce(add, terms(), kernels.zeros(shape, dtype=entry_dtype(varied), like=rhs))


@reduction(Apply, batchable=True, proof="Structax.Derivatives.apply")
def apply_node_variation(a: ActionVariation, vector: Array) -> Array:
    """Apply the generator variation directly to the columns exposed by the contraction."""
    return operator_variation(a.fixed.expression, a.varied, vector)


def cutoff_variation(a, da, rhs, rtol, *, projector=False):
    """Apply the cutoff differential one row at a time in the held thin bases.

    For dropped i and kept j, Structax.Derivatives.singular_triplets gives
    the left and right basis velocities u, v from p = E_ij, q = conj(E_ji).
    Differentiating Vₖ Σₖ⁻¹ Uₖᴴ contributes v/σⱼ at ij and conj(u)/σⱼ
    at ji. For I − Vₖ Vₖᴴ the entries are −v and −conj(v).
    Inside the retained block Structax.Derivatives.lstsq reduces to
    −Σₖ⁻¹ Eₖₖ Σₖ⁻¹. The dropped block and both diagonal projector blocks
    are constant in these coordinates. The rectangular complements are
    zero modes (Structax.Derivatives.lstsq and .null_projector).
    """
    form = a.factorization if isinstance(a, Factored) else a
    if forms.isometric.parts(form) is None:
        raise Unsupported("a cutoff variation needs the saved singular bases")
    left, sigma, right = spectral.singular_parts(form)
    count = sigma.shape[0]
    if not int(count):
        return kernels.zeros((a.shape[1], *rhs.shape[1:]), dtype=working_precision(a, rhs))

    def act(operator, vector):
        return _apply(operator, vector, columns=True)

    def change(vector, *, adjoint=False):
        return operator_variation(a.H if adjoint else a, da.H if adjoint else da, vector)

    # Keep the action even when all modes drop. A constant zero would
    # disconnect failed inputs from the reverse program's status mask.
    keep = spectral.kept_singular_values(sigma, rtol)
    scale = kernels.max(sigma)
    scale = kernels.where(scale > 0, scale, 1)
    # Split the two inverse powers across the action. Neither σ² nor
    # 1/σ² needs to be representable in the working dtype.
    inverse = kernels.where(keep, scale / kernels.where(keep, sigma, scale), 0)
    # Normalize before the rectangular complement actions so dAᴴ never
    # multiplies a residual that still carries a second copy of the scale.
    b = columns(rhs) if projector else columns(rhs) / scale
    basis = right if projector else left
    coordinates = act(basis.H, b)

    def row(index, s, active, h):
        unit = kernels.one_hot(index, n=count, dtype=working_precision(da))
        # Entries E_ij and conj(E_ji) of E = Uᴴ dA V / σ_max.
        e = act(right.H, change(act(left, unit), adjoint=True)).conj() / scale
        eh = act(left.H, change(act(right, unit))).conj() / scale
        mixed = kernels.ne(keep, active)
        large = kernels.where(active, s, sigma)
        small = kernels.where(active, sigma, s)
        ratio = kernels.where(mixed, small, 0) / kernels.where(mixed, large, 1)
        inv = kernels.where(active, h, inverse)
        rotation = inv / ((1 - ratio) * (1 + ratio))
        if projector:
            # -d(V_keep V_keepᴴ), using the right rotation and its adjoint.
            cross = kernels.where(active, e + ratio * eh, eh + ratio * e)
            entries = kernels.where(mixed, -rotation * cross, 0)
        else:
            cross = rotation * (eh + ratio * e) * inv
            entries = kernels.where(mixed, cross, -h * e * inverse)
        return kernels.sum(entries[:, None] * coordinates, axis=0)

    core = kernels.map(
        row, (kernels.arange(n=count), sigma, keep, inverse), count=count, column_loop=True
    )
    h = inverse[:, None]
    if int(basis.shape[0]) > int(count):
        remainder = b - act(basis, coordinates)
        if projector:
            core -= h * (act(left.H, change(remainder)) / scale)
        else:
            core += h * (act(right.H, change(remainder, adjoint=True)) / scale) * h
    result = act(right, core)
    if int(right.shape[0]) > int(count):
        dual = act(left, (-h if projector else h * h) * coordinates)
        image = change(dual, adjoint=True) / scale
        result += image - act(right, act(right.H, image))
    # At rtol ≥ 1 the least-squares fit has a constant empty selection.
    # pinv and null_space also check the cutoff on the primal itself.
    if rtol < 1:
        result = guard(result, spectral.cutoff_status(a, sigma, rtol))
    return result[:, 0] if rhs.ndim == 1 else result


def _spectral_inverse_variation(fixed, varied, rhs):
    """Moore–Penrose and kernel-projector variations on a separated stratum."""
    if type(fixed) is not type(varied):
        raise Unsupported("nested spectral differentiation needs the saved coefficient forms")
    a, da = fixed.operand, varied.operand
    if varied.rtol is not None:
        return cutoff_variation(a, da, rhs, varied.rtol, projector=isinstance(varied, NullSpace))
    form = a.factorization if isinstance(a, Factored) else a
    checks = differentials.pseudoinverse_rank_checks(form) if fixed.rank is None else ()
    p = Pseudoinverse(a, rank=fixed.rank)

    def act(operator, vector):
        return _apply(operator, vector, columns=True)

    def change(vector, *, adjoint=False):
        return operator_variation(a.H if adjoint else a, da.H if adjoint else da, vector)

    if isinstance(varied, NullSpace):
        direct = act(p, change(act(fixed, rhs)))
        dual = act(fixed, change(act(p.H, rhs), adjoint=True))
        return guard(-direct - dual, *checks)
    solution = act(p, rhs)
    residual = rhs - act(a, solution)
    direct = -act(p, change(solution))
    normal = act(p, act(p.H, change(residual, adjoint=True)))
    dual = change(act(p.H, solution), adjoint=True)
    return guard(direct + normal + dual - act(p, act(a, dual)), *checks)


def function_chain(a: Operator) -> tuple[Operator, tuple[MatrixFunction, ...]]:
    """Unwrap nested scalar functions, returning the base and inner-to-outer order.

    An operator with no applied function returns itself and an empty tuple.
    Reapplying the returned functions in order reconstructs the original chain.
    """
    functions = []
    while isinstance(a, AppliedFunction):
        functions.append(a.function)
        a = a.operand
    return a, tuple(reversed(functions))


def _normal_chain(form, functions, *, original=None):
    parts = forms.eigen.parts(form)
    if parts is None or unitary not in properties_of(parts[0]):
        raise Unsupported("nested matrix-function differentiation needs the saved eigenbasis")
    basis, middle = parts
    values = ask(DiagonalEntries(operator=middle))
    if (
        isinstance(original, Dense)
        and int(original.shape[0])
        and hermitian in properties_of(original)
    ):
        entries = original.matrix
        finite = kernels.isfinite(entries)
        scale = kernels.max(kernels.where(finite, kernels.abs(entries), 0))
        error = kernels.abs(entries - entries.conj().T)
        matches = error <= structure_tolerance(original.shape[0], entries.dtype) * scale
        status = verify_promise(
            hermitian, original, kernels.all(kernels.where(finite & finite.T, matches, True))
        )
        values = guard(values, status, require(kernels.all(finite)))
    stages = []
    for fn in functions:
        mapped = ask(DiagonalEntries(operator=fn(diag(values))))
        stages.append((fn, values, mapped))
        values = mapped
    return basis, values, stages


def _chain_form(a):
    base, _ = function_chain(a)
    return (forms.FormRequest(base, forms.eigen),)


@reduction(
    Query,
    where=lambda q: (
        isinstance(q, (Apply, Trace))
        and q.method is None
        and isinstance(q.operator, AppliedFunction)
        and isinstance(q.operator.operand, AppliedFunction)
    ),
    forms=_chain_form,
    proof="Structax.Derivatives.normal_function_chain",
)
def normal_function_chain(query: Query, forms: Any) -> Array:
    """A chain of scalar matrix functions maps the eigenvalues in one unitary basis."""
    base, functions = function_chain(query.operator)
    if isinstance(query, Apply):
        basis, values, _ = _normal_chain(forms[0], functions, original=base)
        coordinates = _apply(basis.H, query.vector, columns=True)
        result = _apply(basis, diag(values).matvec(coordinates), columns=True)
        finite = kernels.all(kernels.isfinite(result), axis=0)
        status = require(finite, per_column=query.vector.ndim == 2)
    else:
        _, values, _ = _normal_chain(forms[0], functions[:-1], original=base)
        result = ask(Trace(operator=functions[-1](diag(values))))
        status = require(kernels.isfinite(result))
    return as_original(guard(result, status), query.output_spec(frozenset())[1])


def _single_function_index(a):
    indices = [i for i, part in enumerate(a.factors) if isinstance(part, AppliedFunction)]
    return indices[0] if len(indices) == 1 else None


@reduction(
    Trace,
    where=lambda a: _single_function_index(a) is not None,
    forms=lambda a: _chain_form(a.factors[_single_function_index(a)]),
    proof="Structax.Derivatives.trace_cyclic_function_product",
)
def trace_normal_product(a: Product, forms: Any) -> Array:
    """Contract a single matrix function in a cyclic product in its unitary eigenbasis."""
    i = _single_function_index(a)
    base, functions = function_chain(a.factors[i])
    basis, values, _ = _normal_chain(forms[0], functions, original=base)
    rest = reduce(matmul, a.factors[i + 1 :] + a.factors[:i])
    if isinstance(basis, Orthonormal):
        columns = basis.in_orientation(basis.matrix).T

        def diagonal_entry(column):
            return kernels.sum(kernels.conj(column) * _apply(rest, column))

        diagonal = kernels.map(diagonal_entry, columns, count=values.shape[0], column_loop=True)
    else:
        diagonal = ask(DiagonalEntries(operator=basis.H @ rest @ basis))
    result = kernels.sum(values * diagonal)
    return as_original(
        guard(result, require(kernels.isfinite(result))),
        Trace(operator=a).output_spec(frozenset())[1],
    )


def _frechet_data(fixed, varied):
    base, functions = function_chain(fixed)
    variable, expected = function_chain(varied)
    if functions != expected:
        raise Unsupported("nested matrix-function differentiation needs the saved eigenbasis")
    basis, values, stages = _normal_chain(base, functions)
    return base, variable, basis, values, stages


def _frechet_row(base, variable, basis, column, stages, i, differences_of):
    """Row i of the Fréchet variation in the eigenbasis, using one adjoint action."""
    change = operator_variation(base.H, variable.H, column)
    projected = _apply(basis.H, change)
    differences = 1
    for fn, before, after in stages:
        differences = differences * differences_of(
            fn, before, after, kernels.gather(before, i), kernels.gather(after, i)
        )
    return guard(
        differences * kernels.conj(projected), require(kernels.all(kernels.isfinite(differences)))
    )


def _basis_column(basis, i, values):
    if isinstance(basis, Orthonormal):
        return kernels.gather(basis.in_orientation(basis.matrix).T, i)
    unit = kernels.one_hot(i, n=values.shape[0], dtype=basis.dtype or values.dtype)
    return _apply(basis, unit)


def projected_variation(
    base, variable, basis, stages, rhs, differences_of=differentials.divided_differences
):
    """Apply the chain rule in one eigenbasis, multiplying one divided difference per function."""
    values = stages[-1][1]
    count = values.shape[0]
    if not int(count):
        return rhs * 0
    projected_rhs = columns(_apply(basis.H, rhs, columns=True))
    indices = kernels.arange(n=count)

    def row(i):
        column = _basis_column(basis, i, values)
        entries = _frechet_row(base, variable, basis, column, stages, i, differences_of)
        return kernels.sum(entries[:, None] * projected_rhs, axis=0)

    change = kernels.map(row, indices, count=count, column_loop=True)
    result = _apply(basis, change, columns=True)
    return result[:, 0] if rhs.ndim == 1 else result


def trace_variation(query, varied):
    """Contract a composed variation one diagonal entry at a time."""
    n = varied.shape[0]
    dtype = query.output_spec(frozenset())[1]
    if not int(n):
        return kernels.zeros((), dtype=dtype)
    fixed = query.operator
    if isinstance(fixed, Product) and isinstance(varied, Product):
        i = _single_function_index(varied)
        if (
            i is not None
            and isinstance(fixed.factors[i], AppliedFunction)
            and forms.eigen.parts(function_chain(fixed.factors[i])[0]) is not None
        ):
            return as_original(_trace_frechet_product(fixed, varied, i), dtype)

    def entry(i):
        column = kernels.one_hot(i, n=n, dtype=dtype)
        image = operator_variation(fixed, varied, column)
        return kernels.gather(image, i)

    return as_original(
        kernels.sum(kernels.map(entry, kernels.arange(n=n), count=n, column_loop=True)), dtype
    )


def diagonal_variation(query, varied):
    """Read the requested entries of a composed variation without forming a matrix."""
    row, col, length = query.span()
    dtype = query.output_spec(frozenset())[1]

    def entry(i):
        column = kernels.one_hot(i + col, n=varied.shape[1], dtype=dtype)
        image = operator_variation(query.operator, varied, column)
        return kernels.gather(image, i + row)

    return as_original(
        kernels.map(entry, kernels.arange(n=length), count=length, column_loop=True), dtype
    )


def _jacobi_summands(original, varied):
    """Preserve the full sum so its axes can share a spectral basis."""
    fixed = set(array_leaves(original))
    if fixed.isdisjoint(array_leaves(varied)):
        return varied

    # Frozen slots need independent SSA names during search so primal rewrites
    # cannot cross into the variation. The IR removes these identity views.
    def independent(_, x):
        return kernels.reshape(x, shape=x.shape) if x in fixed else x

    return map_leaves(varied, independent)


def _unwrap_factored(operator: Operator) -> Operator:
    while isinstance(operator, Factored):
        operator = operator.operator
    return operator


def jacobi_variation(query, varied, original=None):
    """TensorEntries K₀⁻¹ dK, composing inner inverse variations with their held forms."""
    if original is not None and bordered_semidefinite_parts(original.operator) is not None:
        query = original
    fixed = query.operator
    if query.method is None and isinstance(varied, Sum):
        trace = second.woodbury_trace(original.operator if original is not None else fixed, varied)
        if trace is not None:
            return trace
    if (
        query.method is None
        and isinstance(query.operator, Sum)
        and isinstance(varied, Sum)
        and len(query.operator.terms) == 1
        and len(varied.terms) == 1
    ):
        # d log det(w A) = n dw/w + tr(A^-1 dA), keeping A's own structure and pivot scale.
        dtype = working_precision(query.operator)
        w0 = weight_value(query.operator.weights[0], dtype)
        w1 = weight_value(varied.weights[0], dtype)
        ratio = guarded_branch(
            kernels.ne(w0, 0), lambda num, den: num / den, 0, w1, w0, safe_true=(None, 1)
        )
        orig_term = (
            replace(original, operator=original.operator.terms[0])
            if original is not None
            and isinstance(original.operator, Sum)
            and len(original.operator.terms) == 1
            else None
        )
        inner = jacobi_variation(
            replace(query, operator=query.operator.terms[0]), varied.terms[0], orig_term
        )
        return int(query.operator.shape[0]) * ratio + inner
    while isinstance(fixed, Factored):
        fixed = fixed.operator
    if (
        query.method is None
        and isinstance(fixed, BlockDiagonal)
        and isinstance(varied, BlockDiagonal)
    ):
        orig_blocks = (
            original.operator.blocks
            if original is not None
            and isinstance(original.operator, BlockDiagonal)
            and len(original.operator.blocks) == len(fixed.blocks)
            else (None,) * len(fixed.blocks)
        )
        return sum(
            jacobi_variation(
                replace(query, operator=a),
                da,
                None if orig is None else replace(original, operator=orig),
            )
            for a, da, orig in zip(fixed.blocks, varied.blocks, orig_blocks, strict=True)
        )
    if query.method is None and isinstance(varied, MappedDirectSum):
        factors = fixed.factors if isinstance(fixed, Product) else (fixed,)
        if all(
            isinstance(p, MappedDirectSum) and p.num_blocks == varied.num_blocks for p in factors
        ):
            arrays = tuple(value for part in factors for value in part.arrays())

            def block_change(*parts):
                blocks, offset = [], 0
                for factor in factors:
                    end = offset + len(factor.arrays())
                    blocks.append(factor.bind_block(parts[offset:end]))
                    offset = end
                return jacobi_variation(
                    replace(query, operator=reduce(matmul, blocks)),
                    varied.bind_block(parts[offset:]),
                )

            return kernels.sum(
                kernels.map(block_change, (*arrays, *varied.arrays()), count=varied.num_blocks)
            )
    if (
        query.method is None
        and isinstance(varied, Product)
        and isinstance(fixed, Product)
        and len(fixed.factors) == len(varied.factors)
        and (
            original is None
            or (
                isinstance(original.operator, Product)
                and len(original.operator.factors) == len(fixed.factors)
                and all(
                    same(_unwrap_factored(a), _unwrap_factored(b))
                    for a, b in zip(fixed.factors, original.operator.factors, strict=True)
                )
            )
        )
        and all(part.shape[0] == part.shape[1] for part in varied.factors)
    ):
        # Jacobi's trace for a square product is the sum of its factors' traces.
        orig_factors = (
            original.operator.factors
            if original is not None and isinstance(original.operator, Product)
            else (None,) * len(fixed.factors)
        )
        return sum(
            jacobi_variation(
                replace(query, operator=a),
                da,
                None if orig is None else replace(original, operator=orig),
            )
            for a, da, orig in zip(fixed.factors, varied.factors, orig_factors, strict=True)
        )
    coefficient = varied.operand if isinstance(varied, Inverse) else varied
    if query.method is not None or not has_nested_action(coefficient):
        if query.method is None and original is not None and isinstance(varied, Sum):
            varied = _jacobi_summands(original.operator, varied)
        return differentials.jacobi_variation(query, varied)
    fixed = query.operator
    n = varied.shape[0]
    dtype = entry_dtype(varied)

    def entry(i):
        column = kernels.one_hot(i, n=n, dtype=dtype)
        image = operator_variation(fixed, varied, column)
        return kernels.gather(_apply(inv(fixed), image), i)

    return kernels.sum(kernels.map(entry, kernels.arange(n=n), count=n, column_loop=True))


def _trace_frechet_product(fixed, varied, i):
    """Contract each Fréchet row directly against the rest of the cyclic product."""
    base, variable, basis, values, stages = _frechet_data(fixed.factors[i], varied.factors[i])
    rest = reduce(matmul, fixed.factors[i + 1 :] + fixed.factors[:i])
    varied_rest = reduce(matmul, varied.factors[i + 1 :] + varied.factors[:i])
    n = values.shape[0]

    def entry(i):
        column = _basis_column(basis, i, values)
        image = _apply(basis.H, _apply(rest, column))
        row = _frechet_row(
            base, variable, basis, column, stages, i, differentials.divided_differences
        )
        change = operator_variation(rest, varied_rest, column)
        return kernels.sum(row * image) + kernels.gather(values, i) * kernels.sum(
            column.conj() * change
        )

    return kernels.sum(kernels.map(entry, kernels.arange(n=n), count=n, column_loop=True))


def defining_coefficient(query):
    """The K of a query on K⁻¹ as the caller wrote it, or None for another operator."""
    operator = None if query is None else query.operator
    return operator.operand if isinstance(operator, Inverse) else None


def fixed_solve_operator(a, original=None):
    """Recover checked diagonal pivot invertibility after retaining a root form.

    A retained S Sᴴ need not carry the original diagonal's promises. A block
    elimination with a structural zero opposite that pivot requires invertibility;
    check its diagonal and attach that fact to the held pivot only.

    A Hermitian bordered matrix keeps its `original` blocks. Retained forms of C and Cᴴ
    are no longer visibly adjoint, and its leading block may have no inverse to pivot on.
    """
    if original is not None and bordered_semidefinite_parts(original) is not None:
        return original
    if isinstance(a, Factored):
        return replace(
            a,
            operator=fixed_solve_operator(a.operator),
            factorization=fixed_solve_operator(a.factorization),
        )
    if not isinstance(a, Block) or len(a.rows) != 2 or len(a.rows[0]) != 2:
        return a
    (first, upper), (lower, last) = a.rows
    if (
        not isinstance(last, Zero)
        or not forms.diagonal_expression(first)
        or invertible in properties_of(first)
    ):
        return a
    values = ask(DiagonalEntries(operator=first))
    valid = require(kernels.all(kernels.isfinite(values) & kernels.ne(values, 0)))
    pivot = guard_operator(assume(first, invertible), valid)
    return replace(a, rows=((pivot, upper), (lower, last)))


def balances_columns(varied, value):
    """Whether −Re⟨λ, dK x⟩ for K⁻¹ pairs each column at unit scale: for a Toeplitz K, in
    any orientation, and columns that are not empty. See `differentials.balanced_pairing`."""
    return isinstance(varied, Toeplitz) and all(map(int, value.shape))


@pullback(
    Apply,
    where=lambda query: not isinstance(query.operator, (AppliedFunction, NullSpace, Pseudoinverse)),
    proof="Structax.Derivatives.apply_pullback",
)
def apply_pullback(
    query: Apply, value: Array, cotangent: Array, *, original=None, direction=None
) -> Pullback:
    """For y = A b: b̄ = Aᴴ ȳ, and the operator's cotangent is the gradient of Re⟨ȳ, A b⟩.
    For A = K⁻¹, with λ = K⁻ᴴ ȳ: b̄ = λ, and the scalar is −Re⟨λ, K y⟩."""
    if direction is not None:
        return second.action(query, original, direction, value, cotangent)
    a, b = query.operator, query.vector
    if isinstance(a, Inverse):
        coefficient = a.operand
        adjoint = ask(
            Apply(
                operator=inv(fixed_solve_operator(coefficient.H, defining_coefficient(original))),
                vector=cotangent,
                method=query.method,
            ),
            per_column=True,
        )

        def scalar(operator):
            if balances_columns(operator.operand, value):
                return -differentials.balanced_pairing(
                    operator.operand, adjoint, value, partial(operator_variation, coefficient)
                )
            product = operator_variation(coefficient, operator.operand, value)
            return -kernels.real(kernels.sum(kernels.conj(adjoint) * product))
    else:
        adjoint = _apply(a.H, cotangent, columns=True)

        def scalar(operator):
            product = operator_variation(a, operator, b)
            return kernels.real(kernels.sum(kernels.conj(cotangent) * product))

    return Pullback({"vector": adjoint}, scalar)


@pullback(QuadraticForm, proof="Structax.Derivatives.quad_pullback")
def quadratic_form_pullback(
    query: QuadraticForm, value: Array, cotangent: Array, *, held, original=None, direction=None
) -> Pullback:
    """For q = bᴴ A b, with x = A b and z = Aᴴ b: b̄ = conj(q̄) x + q̄ z, and the
    scalar is Re(conj(q̄) bᴴ A b). For A = K⁻¹ the scalar is −Re(conj(q̄) zᴴ K x).
    A Hermitian A has z = x and a real q, so the quadratic form of a Gaussian needs
    no solve beyond the one that gave x."""
    a, b = query.operator, query.vector
    product = Apply(operator=a, vector=b, method=query.method, key=query.key)
    if "product" in held:
        # An unseeded column may contain NaNs. Mask its retained action before
        # contractions reduce across columns into a parameter cotangent.
        x = kernels.where(kernels.ne(cotangent, 0), held["product"], 0)
    else:
        x = ask(product, per_column=True)
    if direction is not None:
        return second.quadratic(query, original, direction, x, cotangent)
    z = x if hermitian in properties_of(a) else ask(replace(product, operator=a.H), per_column=True)
    weight = kernels.conj(cotangent)
    if isinstance(a, Inverse):

        def scalar(operator):
            if balances_columns(operator.operand, x):
                action = partial(operator_variation, a.operand)
                return -differentials.balanced_pairing(operator.operand, z, x, action, cotangent)
            y = operator_variation(a.operand, operator.operand, x)
            return -kernels.real(kernels.sum(weight * kernels.conj(z) * y))
    else:

        def scalar(operator):
            y = (
                ask(replace(product, operator=operator), per_column=True)
                if not has_nested_action(a)
                else operator_variation(a, operator, b)
            )
            return kernels.real(kernels.sum(weight * kernels.conj(b) * y))

    return Pullback({"vector": weight * x + cotangent * z}, scalar)


def matrix_subquery(query):
    if not isinstance(query.operator, Dense):
        return matrix_action(query.operator, entry_dtype(query.operator))
    return None


@pullback(DenseEntries, via=matrix_subquery, proof="Structax.Derivatives.dense_entries")
def dense_entries_pullback(
    query: DenseEntries, value: Array, cotangent: Array, *, delegate
) -> Pullback:
    """Pair the incoming matrix cotangent with dA in the Frobenius inner product."""
    a = query.operator
    if isinstance(a, Dense):
        return Pullback({}, lambda op: pair(cotangent, op.in_orientation(op.matrix)))
    back = delegate(matrix_orientation(a, value), matrix_orientation(a, cotangent))
    if back.scalar is None:
        return Pullback({}, lambda _: kernels.zeros((), dtype="real"))
    return Pullback({}, lambda op: back.scalar(matrix_orientation(a, op)))


@pullback(DiagonalEntries, proof="Structax.Derivatives.selected_entries")
def diagonal_pullback(
    query: DiagonalEntries, value: Array, cotangent: Array, *, original=None
) -> Pullback:
    """Pair each cotangent with its entry of dA at the query's offset. For a square
    main diagonal, use Re tr(diag(d̄)ᴴ dA), which reaches the factors of a low-rank term without
    forming its diagonal: ten times fewer flops for U Uᴴ with U of 24 × 2. For A = K⁻¹ it is
    −Re tr(K₀⁻¹ diag(d̄) K₀⁻¹ K), with K₀ held fixed, so the inverse is never differentiated.

    For a named estimator, d̄ is paired with the same estimate of diag dA, on the probes it
    drew, with dA = −K₀⁻¹ dK K₀⁻¹ in that order for an inverse."""
    if query.offset and not int(value.shape[0]):
        return Pullback({}, lambda _: kernels.real(kernels.sum(cotangent)))
    if _needs_toeplitz_columns(query, original or query):
        row, col, length = query.span()
        index = kernels.arange(n=length)
        coordinates = index + row, index + col
        return Pullback({}, inverse_entries_scalar(query, original, *coordinates, cotangent))
    scalar_of = partial(_pair_variation if query.method is not None else _diagonal_scalar, query)
    return Pullback({}, differentials.balanced_pullback(original or query, cotangent, scalar_of))


def _diagonal_scalar(query, cotangent, size=None):
    """The exact contraction of the derivative, for a diagonal without a method."""

    def scalar(operator):
        # Recognize the varied expression: a retained factorization can have
        # a basis that depends on its data, unlike these fixed transforms.
        change = differentials.inverse_transform_variation(query, operator, size)
        if change is not None:
            return pair(cotangent, change)
        if needs_composed_variation(query.operator):
            return pair(cotangent, diagonal_variation(query, operator))
        if query.offset or query.operator.shape[0] != query.operator.shape[1]:
            return _pair_variation(query, cotangent)(operator)
        return _trace_scalar(query.operator, diag(kernels.conj(cotangent)))(operator)

    return scalar


def _is_nested_trace(query):
    return (
        query.method is None
        and not isinstance(query.operator, (Inverse, AppliedFunction))
        and has_nested_action(query.operator)
    )


@pullback(
    Trace, where=lambda query: not _is_nested_trace(query), proof="Structax.Derivatives.trace_curve"
)
def trace_pullback(query: Trace, value: Array, cotangent: Array, *, original=None) -> Pullback:
    """For t = tr A, the scalar is Re(t̄ tr A). For A = K⁻¹ it is −Re(t̄ tr(K₀⁻¹ K₀⁻¹ K)),
    with K₀ held fixed.

    For a named estimator, t̄ is paired with the same estimate of tr dA, on the probes it
    drew, with dA as for the diagonal."""
    if _needs_toeplitz_columns(query, original or query):
        n = query.operator.shape[0]
        index, weights = kernels.arange(n=n), cotangent * kernels.ones((n,), dtype=cotangent.dtype)
        return Pullback({}, inverse_entries_scalar(query, original, index, index, weights))

    def scalar_of(cotangent, size=None):
        if query.method is not None:
            return _pair_variation(query, cotangent, size)
        return _trace_scalar(query.operator, None, kernels.conj(cotangent), size)

    return Pullback({}, differentials.balanced_pullback(original or query, cotangent, scalar_of))


@pullback(Trace, where=_is_nested_trace, proof="Structax.Derivatives.trace_from_actions")
def nested_trace_pullback(query: Trace, value: Array, cotangent: Array) -> Pullback:
    """Contract the composed entrywise variation of a trace containing an inverse or function."""
    weight = kernels.conj(cotangent)
    return Pullback({}, lambda operator: kernels.real(weight * trace_variation(query, operator)))


def _needs_toeplitz_columns(query, original):
    """Whether an exact trace or diagonal of a Toeplitz inverse varies one column at a time."""
    t = differentials.inverted_toeplitz(original)
    return (
        t is not None
        and query.method is None
        and not differentials.has_toeplitz_diagonal_variation(query.operator.operand, t)
    )


def inverse_entries_scalar(query, original, rows, cols, cotangent, *statuses):
    """Pair a cotangent w with entries of −T⁻¹ dT T⁻¹, for a Toeplitz T and w of any size.

    Each entry reads its own column of the variation, with the copy of dT scaled for the
    range of its seed. The real and imaginary parts of a seed have their own copies. They are
    weighted before the left solve, so they share it. The solves are at unit scale, with
    T⁻¹ times the size of T on both sides of a copy of dT from `unit_copies`."""
    fixed, t = query.operator, differentials.inverted_toeplitz(original or query)
    parts = differentials.real_parts(cotangent)
    ranges, count = differentials.cotangent_ranges(t, parts), int(parts.shape[0])
    powers = [[power[i] for _, power in ranges] for i in range(count)]
    exponents = kernels.stack(tuple(power for part in powers for power in part))
    low, high = ranges[0][0], ranges[-1][0]
    group = kernels.where(low, 0, kernels.where(high, 2, 1))
    group += len(ranges) * kernels.arange(n=count)[:, None]
    size, dtype = differentials.toeplitz_size(t), entry_dtype(fixed)
    weights = differentials.times_power(parts, kernels.gather(exponents, group))
    weights = weights / differentials.power_below(size)

    def scalar(operator):
        dt = operator.operand
        copies = differentials.unit_copies(dt, size, powers)
        columns = kernels.stack(tuple(copy.column for copy in copies))
        dt_rows = None if dt.row is None else kernels.stack(tuple(copy.row for copy in copies))

        def term(row, col, *selected):
            right = _apply(fixed, size * kernels.one_hot(col, n=t.n, dtype=dtype), columns=True)

            def change(weight, i):
                varied = replace(
                    dt,
                    column=kernels.gather(columns, i),
                    row=None if dt_rows is None else kernels.gather(dt_rows, i),
                )
                return weight * _apply(varied, right, columns=True)

            # Re(w̄ v) for v = eᵀ T⁻¹ x is the real part of eᵀ T⁻¹ (w̄ x).
            total = change(*selected[:2])
            if len(selected) > 2:
                turned = change(*selected[2:])
                total = total + kernels.complex(kernels.imag(turned), -kernels.real(turned))
            return -size * kernels.real(kernels.gather(_apply(fixed, total, columns=True), row))

        selected = [x for i in range(count) for x in (weights[i], group[i])]
        values = kernels.map(term, (rows, cols, *selected), count=rows.shape[0], column_loop=True)
        return kernels.sum(guard(values, *statuses))

    return scalar


def _trace_scalar(fixed, weights, scale=1, size=None):
    """The exact trace contraction of the derivative, for a query without a method."""

    def scalar(operator):
        if weights is None:
            change = differentials.inverse_transform_variation(
                Trace(operator=fixed), operator, size
            )
            if change is not None:
                return kernels.real(scale * change)
        if weights is None and needs_composed_variation(operator):
            return kernels.real(scale * trace_variation(Trace(operator=fixed), operator))
        if isinstance(fixed, Inverse):
            left = fixed if weights is None else fixed @ weights
            return -kernels.real(scale * ask(Trace(operator=left @ fixed @ operator.operand)))
        product = operator if weights is None else weights @ operator
        return kernels.real(scale * ask(Trace(operator=product)))

    return scalar


def _pair_variation(query, cotangent, size=None):
    """Re⟨c̄, v⟩ for a cotangent c̄ and a variation v, exact or estimated. With a size, the
    varied operand of an inverse is a copy of dK from `differentials.unit_copies`."""
    fixed = differentials.inverse_probe_solutions(query)
    if fixed is not None:
        probes, right = fixed
        if isinstance(query, DiagonalEntries) and query.offset:
            row, col, length = query.span()
            weights = kernels.pad(
                cotangent[:, None] * probes[col : col + length],
                before=row,
                after=query.operator.shape[0] - row - length,
            )
        else:
            weights = (
                cotangent[:, None] if isinstance(query, DiagonalEntries) else cotangent
            ) * probes
        left = ask(
            Apply(operator=query.operator.H, vector=weights, method=query.method.inner_method)
        )

        if size is not None:
            right = size * right * (size / differentials.power_below(size))

        def inverse_scalar(operator):
            varied, held = differentials.balanced_action(operator.operand, right)
            return -pair(left, _apply(varied, held)) / query.method.num_probes

        return inverse_scalar

    def scalar(operator):
        return pair(cotangent, differentials.trace_or_diagonal_variation(query, operator, size))

    return scalar


def sketch_pairs(query, held, cotangent):
    """Fixed bilinear factors for a held-sketch trace or diagonal variation."""
    method = query.method
    basis = held["basis"]
    if isinstance(method, HutchPP):
        count = method.num_probes // 3
        _, key = kernels.split_key(query.key, count=2)
        probes = sign_probes(query.operator, key, count, tag=streams.HUTCH_PP)
        residual = probes - basis @ (kernels.conj(basis).T @ probes)
        return ((cotangent * basis, basis), (cotangent * residual / count, residual))
    count = int(basis.shape[1])
    probes = sign_probes(query.operator, query.key, count, tag=streams.EXCHANGEABLE)
    projectors = held["leave_one_out"]
    average = kernels.sum(projectors / count, axis=0)
    diagonal = isinstance(query, DiagonalEntries)
    pairs = (
        [(basis @ average, kernels.conj(cotangent)[:, None] * basis)]
        if diagonal
        else [(cotangent * (basis @ average), basis)]
    )
    for i in range(count):
        vector = probes[:, i]
        residual = vector - basis @ (projectors[i] @ (kernels.conj(basis).T @ vector))
        if diagonal:
            weighted = cotangent * vector
            left = weighted - basis @ (projectors[i] @ (kernels.conj(basis).T @ weighted))
            pairs.append((left / count, vector))
        else:
            pairs.append((cotangent * residual / count, residual))
    return tuple(pairs)


def sketch_pullback(query, cotangent, held):
    def action(operator, vector):
        return operator_product(operator, query.method)(vector)

    if "basis" not in held:

        def contraction(operator):
            def entry(i, unit):
                seed = (
                    kernels.gather(cotangent, i)
                    if isinstance(query, DiagonalEntries)
                    else cotangent
                )
                return bilinear_variation(query.operator, operator, seed * unit, unit, action)

            return kernels.real(kernels.sum(on_coordinates(query.operator, entry)))

        return Pullback({}, contraction)

    pairs = sketch_pairs(query, held, cotangent)

    def scalar(operator):
        return sum(
            bilinear_variation(query.operator, operator, left, right, action)
            for left, right in pairs
        )

    return Pullback({}, scalar)


@pullback(
    Trace,
    producers=(trace_hutchpp, trace_xtrace),
    specializes=trace_pullback,
    proof="Structax.Derivatives.held_probe_contraction",
    reference=XTRACE_REFERENCE,
    derivative_kind="target",
)
def sketch_trace_pullback(query: Trace, value: Array, cotangent: Array, *, held) -> Pullback:
    """Pair the cotangent with tr dA estimated on the held sketch and probes."""
    return sketch_pullback(query, cotangent, held)


@pullback(
    DiagonalEntries,
    producers=(diagonal_xdiag,),
    specializes=diagonal_pullback,
    proof="Structax.Derivatives.held_probe_contraction",
    reference=XTRACE_REFERENCE,
    derivative_kind="target",
)
def sketch_diagonal_pullback(
    query: DiagonalEntries, value: Array, cotangent: Array, *, held
) -> Pullback:
    """Pair the cotangent with diag dA estimated on the held leave-one-out sketches."""
    return sketch_pullback(query, cotangent, held)


SLQ_QUERIES = (LogDet, LogAbsDet, SLogDet)
SLQ_VARIATION_PROOF = "Structax.Derivatives.log_gauss_quadrature"
SLQ_VARIATION_REFERENCE = "Golub and Welsch (1969), Gauss quadrature; Daleckii–Krein formula"


def fixed_key_slq(query):
    return isinstance(query.method, SLQ) and query.method.derivative == "quadrature"


def uses_jacobi(query):
    return not fixed_key_slq(query)


def bilinear_variation(fixed, varied, left, right, action):
    """Re⟨left, dA right⟩, moving fixed inverse actions onto the two fixed vectors.

    The product rule and d(K⁻¹) = −K⁻¹ dK K⁻¹ keep every solve outside the
    varied expression, including when `action` uses an iterative solver.
    """
    if isinstance(varied, Inverse) and isinstance(fixed, Inverse):
        return -bilinear_variation(
            fixed.operand,
            varied.operand,
            action(fixed.H, left),
            action(fixed, right),
            action,
        )
    if isinstance(varied, Product) and isinstance(fixed, Product):
        rights = [right]
        for part in reversed(fixed.factors[1:]):
            rights.append(action(part, rights[-1]))
        terms = []
        for index, (original, variable, rhs) in enumerate(
            zip(fixed.factors, varied.factors, reversed(rights), strict=True)
        ):
            if index:
                left = action(fixed.factors[index - 1].H, left)
            terms.append(bilinear_variation(original, variable, left, rhs, action))
        return sum(terms)
    if isinstance(varied, Sum) and isinstance(fixed, Sum):
        return sum(
            bilinear_variation(original, variable, (left.conj() * w).conj(), right, action)
            + pair(left, dw * action(original, right))
            for w, dw, original, variable in zip(
                fixed.weights, varied.weights, fixed.terms, varied.terms, strict=True
            )
        )
    return pair(left, operator_variation(fixed, varied, right))


def slq_variation(query):
    """The variation of fixed-key Gauss quadrature for the logarithm.

    The Hermite polynomial matching log and its slope at the Ritz nodes has the
    same quadrature variation. Its Fréchet derivative on a Hermitian perturbation
    is a sum of bilinear forms, with the probe factors held fixed.
    """
    method = query.method
    fixed = query.operator
    steps = min(method.num_steps, int(fixed.shape[0]))
    if steps == 0:
        return lambda varied: kernels.constant(value=0, dtype="real")
    probes = sign_probes(fixed, query.key, method.num_probes, tag=streams.SLQ)

    def action(operator, vector):
        return operator_product(operator, method)(vector)

    left, right = kernels.log_quadrature_factors(
        operator_product(fixed, method), probes, steps=steps
    )

    def scalar(varied):
        forward = bilinear_variation(fixed, varied, left, right, action)
        adjoint = bilinear_variation(fixed, varied, right, left, action)
        return (forward + adjoint) / (2 * method.num_probes)

    return scalar


@pullback(
    SLQ_QUERIES,
    where=fixed_key_slq,
    proof=SLQ_VARIATION_PROOF,
    reference=SLQ_VARIATION_REFERENCE,
    method=SLQ,
    derivative_kind="approximation",
)
def slq_quadrature_pullback(query, value, cotangent) -> Pullback:
    """The variation of finite log quadrature pairs the fixed probe factors with dK."""
    magnitude = cotangent[1] if isinstance(query, SLogDet) else cotangent
    variation = slq_variation(query)
    return Pullback({}, lambda operator: magnitude * variation(operator))


@pullback(
    LogDet, where=uses_jacobi, proof="Structax.Derivatives.logdet", reference="Jacobi's formula"
)
def logdet_pullback(
    query: LogDet, value: Array, cotangent: Array, *, original=None, direction=None
) -> Pullback:
    """d log det K = tr(K⁻¹ dK), so the scalar is ℓ̄ · Re tr(K₀⁻¹ K) with K₀ the operator
    at the current values, its factors held fixed."""
    if direction is not None:
        return second.determinant(query, original, direction, cotangent)
    return _magnitude_pullback(query, cotangent, original)


@pullback(
    LogAbsDet, where=uses_jacobi, proof="Structax.Derivatives.slogdet", reference="Jacobi's formula"
)
def logabsdet_pullback(
    query: LogAbsDet, value: Array, cotangent: Array, *, original=None, direction=None
) -> Pullback:
    """d log |det K| = Re tr(K⁻¹ dK) for nonsingular real or complex K."""
    if direction is not None:
        return second.determinant(query, original, direction, cotangent)
    return _magnitude_pullback(query, cotangent, original)


def _magnitude_pullback(query, cotangent, original):
    def scalar(operator):
        return cotangent * kernels.real(jacobi_variation(query, operator, original))

    return Pullback({}, scalar)


@pullback(SLogDet, where=uses_jacobi, proof="Structax.Derivatives.slogdet")
def slogdet_pullback(query: SLogDet, value: Array, cotangent: Array, *, original=None) -> Pullback:
    """d log |det K| = Re tr(K⁻¹ dK), and the phase turns by Im tr(K⁻¹ dK)."""
    phase, _ = value
    phase_bar, magnitude_bar = cotangent
    angular_weight = -kernels.imag(kernels.conj(phase_bar) * phase)

    def scalar(operator):
        change = jacobi_variation(query, operator, original)
        return magnitude_bar * kernels.real(change) + angular_weight * kernels.imag(change)

    return Pullback({}, scalar)


@pullback(
    Sample,
    where=lambda query: query.method is None or isinstance(query.method, CirculantEmbedding),
    differentiates_forms=True,
    proof="Structax.Derivatives.sample",
)
def sample_pullback(query: Sample, value: Array, cotangent: Array) -> Pullback:
    """For x = S z, the scalar is Re⟨x̄, S z⟩ with z fixed by the key and S the factor
    with A = S Sᴴ that the plan chose, recomputed from A: the reparameterization gradient.

    Which S is chosen changes x, so a sample is defined by its factor, and this is the
    one derivative that differentiates a factorization. The plan names the factor."""
    return Pullback({}, lambda operator: pair(cotangent, value))


@pullback(
    LeastSquares,
    proof="Structax.Derivatives.lstsq",
    reference=differentials.PSEUDOINVERSE_DERIVATIVE,
)
def least_squares_pullback(query: LeastSquares, value: Array, cotangent: Array) -> Pullback:
    """For the minimum-norm solution x = A⁺ b: b̄ = A⁺ᴴ x̄, and the operator's cotangent is
    the gradient of the three-term formula of Golub and Pereyra, written as products and
    least-squares queries with A held fixed. The formula requires full rank or an explicit
    constant rank. With `rtol`, the derivative is that of the truncated problem, and an answer
    whose kept and dropped singular values are not separated in working precision is
    `UNRESOLVED`."""
    if query.rtol is not None:
        return _truncated_pullback(query, cotangent)
    fixed = query.operator
    checks = differentials.least_squares_rank_checks(query)

    def fit(operator, rhs):
        return ask(replace(query, operator=operator, vector=rhs), per_column=True)

    adjoint = fit(fixed.H, cotangent)
    residual = query.vector - _apply(fixed, value, columns=True)
    normal_solution = fit(fixed, adjoint)
    dual_solution = fit(fixed.H, value)
    null_component = cotangent - _apply(fixed.H, adjoint, columns=True)

    def scalar(operator):
        variation = (
            -pair(adjoint, operator_variation(fixed, operator, value))
            + pair(residual, operator_variation(fixed, operator, normal_solution))
            + pair(dual_solution, operator_variation(fixed, operator, null_component))
        )
        return guard(variation, *checks)

    return Pullback({"vector": guard(adjoint, *checks)}, scalar)


@pullback(
    Apply,
    where=lambda query: isinstance(query.operator, Pseudoinverse),
    proof="Structax.Derivatives.lstsq",
    reference=differentials.PSEUDOINVERSE_DERIVATIVE,
)
def pseudoinverse_pullback(query: Apply, value: Array, cotangent: Array) -> Pullback:
    """Transpose the least-squares variation of A⁺ b at constant rank or a resolved cutoff."""
    return _spectral_inverse_pullback(query, cotangent)


@pullback(
    Apply,
    where=lambda query: isinstance(query.operator, NullSpace),
    proof="Structax.Derivatives.null_projector",
    reference=differentials.PSEUDOINVERSE_DERIVATIVE,
)
def null_space_pullback(query: Apply, value: Array, cotangent: Array) -> Pullback:
    """For Q = I − A⁺ A at constant rank, pair with dQ = −A⁺ dA Q − Q dAᴴ A⁺ᴴ.

    With a cutoff, use the rotations from Structax.Derivatives.singular_triplets.
    """
    return _spectral_inverse_pullback(query, cotangent)


def _spectral_inverse_pullback(query, cotangent):
    a = query.operator
    form = a.operand.factorization if isinstance(a.operand, Factored) else a.operand
    checks = ()
    if a.rank is None and a.rtol is None:
        checks = differentials.pseudoinverse_rank_checks(form)

    def scalar(operator):
        return pair(cotangent, _spectral_inverse_variation(a, operator, query.vector))

    vector = guard(_apply(a.H, cotangent, columns=True), *checks)
    return Pullback({"vector": vector}, scalar)


def _apply(operator, vector, *, columns=False):
    return ask(Apply(operator=operator, vector=vector), per_column=columns)


def pair(left, right):
    return kernels.real(kernels.sum(kernels.conj(left) * right))


def columns(x):
    return x[:, None] if len(x.shape) == 1 else x


def _truncated_pullback(query, cotangent):
    a = query.operator
    adjoint = ask(replace(query, operator=a.H, vector=cotangent), per_column=True)

    def scalar(operator):
        return pair(cotangent, cutoff_variation(a, operator, query.vector, query.rtol))

    return Pullback({"vector": adjoint}, scalar)


@pullback(
    SingularValues,
    where=differentials.spectral_value_derivative,
    proof="Structax.Derivatives.svals",
)
def svdvals_pullback(query: SingularValues, value: Array, cotangent: Array, *, held) -> Pullback:
    """dσᵢ = Re(uᵢᴴ dA vᵢ), so the scalar is Re tr(V diag(σ̄) Uᴴ A) with U and V held
    fixed. Within a cluster of equal singular values the individual derivatives are not
    defined, and the answer is `UNRESOLVED`."""
    if held:
        return _ritz_pullback(query, cotangent, held)
    left, sigma, right = spectral.singular_parts(query.operator)
    count = int(sigma.shape[0])
    order = kernels.flip(kernels.argsort(sigma))
    ordered = kernels.gather(sigma, order)
    # A rectangular Kronecker product may have fewer thin singular directions
    # than min(m,n); the remaining reported values are exactly zero.
    selected = min(count, int(cotangent.shape[0]))
    ordered_bar = cotangent[:selected]
    if selected < count:
        ordered_bar = kernels.pad(ordered_bar, after=count - selected)
    weights = kernels.gather(ordered_bar, kernels.inverse_permutation(order))
    status = differentials.singular_value_separation(
        ordered, kernels.eq(ordered_bar, 0), max(query.operator.shape, key=int)
    )

    def scalar(operator):
        projected = ask(DiagonalEntries(operator=left.H @ operator @ right))
        return guard(pair(weights, projected), status)

    return Pullback({}, scalar)


def log_pdet_variation(query):
    """The map dB ↦ 2 Re tr(B⁺ dB) = 2 Σ Re(uᵢᴴ dB vᵢ) / σᵢ over the active triplets.

    The sum weights a repeated singular value equally on its whole subspace, so it
    is independent of the basis there and needs no spectral gap.
    """
    a = query.operator
    form = a.factorization if isinstance(a, Factored) else a
    left, sigma, right = spectral.singular_parts(form)
    active = spectral.resolved_singular_values(form, sigma)
    reciprocal = kernels.where(active, 1 / kernels.where(active, sigma, 1), 0)
    status = require(kernels.eq(kernels.sum(kernels.astype(active, dtype="index")), query.rank))

    def variation(operator):
        if has_nested_action(operator):
            weighted = ask(DenseEntries(operator=right @ diag(reciprocal)))
            image = operator_variation(a, operator, weighted)
            change = kernels.sum(kernels.diagonal(_apply(left.H, image, columns=True)))
        else:
            projected = ask(DiagonalEntries(operator=left.H @ operator @ right))
            change = kernels.sum(reciprocal * projected)
        return guard(2 * kernels.real(change), status)

    return variation


@pullback(LogPDet, proof="Structax.PseudoDet.log_pdet_differential")
def log_pdet_pullback(query: LogPDet, value: Array, cotangent: Array) -> Pullback:
    """d log pdet(B Bᴴ) = 2 Re tr(B⁺ dB) at constant rank, with the factors of B held."""
    variation = log_pdet_variation(query)
    return Pullback({}, lambda operator: cotangent * variation(operator))


@pullback(
    Eigenvalues,
    proof="Structax.Derivatives.eigvals",
    reference="T. Kato, Perturbation Theory for Linear Operators",
)
def eigvals_pullback(
    query: Eigenvalues, value: Array, cotangent: Array, *, held, original
) -> Pullback:
    """dλᵢ = (X⁻¹ dA X)ᵢᵢ for A = X Λ X⁻¹, so the scalar is Re tr(X diag(conj(λ̄)) X⁻¹ A)
    with X held fixed. Equal eigenvalues and magnitude ties affecting the output order make
    the derivative `UNRESOLVED`."""
    if held:
        return _ritz_pullback(query, cotangent, held)
    variation, checks = differentials.eigenvalue_variation(
        query.operator, value, query.k, query.which, original=original.operator
    )

    def scalar(operator):
        return guard(pair(cotangent, variation(operator)), *checks)

    return Pullback({}, scalar)


def _ritz_pullback(query, cotangent, held):
    left, right, status = differentials.ritz_directions(query, held)

    def scalar(operator):
        return guard(pair(left * cotangent[None, :], _apply(operator, right)), status)

    return Pullback({}, scalar)


rules = (
    apply_node_variation,
    normal_function_chain,
    trace_normal_product,
    sample_pullback,
    apply_pullback,
    quadratic_form_pullback,
    diagonal_pullback,
    dense_entries_pullback,
    trace_pullback,
    sketch_trace_pullback,
    sketch_diagonal_pullback,
    nested_trace_pullback,
    logdet_pullback,
    logabsdet_pullback,
    slogdet_pullback,
    slq_quadrature_pullback,
    least_squares_pullback,
    pseudoinverse_pullback,
    null_space_pullback,
    log_pdet_pullback,
    svdvals_pullback,
    eigvals_pullback,
)
