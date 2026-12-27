"""Identify new dense coefficients from the live array operations of a candidate."""

from enum import Flag, auto
from math import prod

from ..fields import array_leaves
from ..ir import Region, Value
from ..ir.program import dependencies
from ..kernels import Poly, declaration, kernel_kind
from ..kernels.scans import scan_regions
from ..operators import Operator, operators_in, same
from ..queries import Apply
from .goals import make_query


def _matrix(shape, target):
    """Do not equate independent symbolic axes just because today's sizes match."""

    def matches(x, y):
        # Nested programs can reuse a symbolic slot for a different concrete size.
        if int(x) != int(y):
            return False
        # A static slice length can be represented by an int or constant Poly.
        if isinstance(x, Poly) and isinstance(y, Poly):
            if any(m for m, _ in x.terms) and any(m for m, _ in y.terms):
                return x.terms == y.terms
        return True

    # Batch axes of length one do not change the matrix or its storage.
    if len(shape) > 2:
        shape = tuple(x for x in shape if int(x) != 1)
    return len(shape) == 2 and any(
        matches(shape[0], a) and matches(shape[1], b) for a, b in (target, target[::-1])
    )


class _Origin(Flag):
    OTHER = 0
    DATA = auto()  # Compact operator storage, including scalars and short bands.
    TENSOR_VIEW = auto()  # Whole, unexpanded storage with at least two axes.
    THIN = auto()  # A matrix factor with fewer than m × n entries.
    PRODUCT = auto()  # A product of thin factors, possibly before a rank reduction.
    STORED = auto()
    FLAT_RHS = auto()
    UNIT = auto()  # A single unit vector, before any stacking.
    RHS = auto()
    DRAWS = auto()  # Independent probe columns, only while matrix-valued.
    FACTOR = auto()  # Numerical basis, projection or packed factor.
    PIVOT = auto()  # Indices selected by a numerical reduction.
    IDENTITY = auto()
    BASIS = auto()  # A coordinate mask, basis vector or indexed entries.
    COORDINATES = auto()
    ROW_COORDINATES = auto()  # Only the leading axis supplies coordinates.
    REDUCED_BASIS = auto()
    SLICE = auto()  # Indexed part of a vector.
    BROADCAST = auto()
    PADDED = auto()
    ZEROS = auto()
    MATRIX_INPUT = RHS | DRAWS | FACTOR | STORED


_COMPARISONS = {"eq", "ne", "lt", "le", "gt", "ge", "is_zero"}


def _output_origin(ins, value, source, origins, inputs):
    """Join dependencies by default. Only producers with known roles reset them."""
    op = ins.op
    if op == "reshape" and inputs[0].ndim == 1 and sum(int(x) > 1 for x in value.shape) >= 2:
        # A Kronecker action unfolds a single RHS (including a unit vector)
        # into several smaller right-hand sides. A singleton axis does not.
        if source == _Origin.FLAT_RHS or (source & _Origin.UNIT and not source & _Origin.DATA):
            return _Origin.RHS
    # Only slicing one vector preserves the guarantee of at most one unit.
    # Selection rules such as where also consult individual input origins.
    if source & _Origin.UNIT and not (op == "getitem" and inputs[0].ndim == value.ndim == 1):
        source &= ~_Origin.UNIT
        origins = tuple(o & ~_Origin.UNIT for o in origins)
    if source & _Origin.TENSOR_VIEW and op not in {
        "reshape",
        "moveaxis",
        "transpose",
        "conj",
        "astype",
        "guard",
    }:
        source &= ~_Origin.TENSOR_VIEW
        origins = tuple(o & ~_Origin.TENSOR_VIEW for o in origins)
    if op in {"add", "sub"} and source & _Origin.IDENTITY:
        # A diagonal shift of an existing projection or whitened system
        # supplies no positions for the other operand's entries.
        for i, origin in enumerate(origins):
            if origin & _Origin.IDENTITY and not origin & _Origin.DATA:
                if inputs[1 - i].shape == value.shape and origins[1 - i] & _Origin.DATA:
                    return origins[1 - i]
    if op == "guard":
        return origins[0]
    if op == "arange" or (op == "prefix_sum" and not source & _Origin.DATA):
        return _Origin.COORDINATES
    if op == "constant" and value.ndim:
        if value.ndim >= 2:
            return _Origin.BASIS
        # A literal vector of numerical weights has no coordinate axes.
        return _Origin.COORDINATES if value.dtype.kind in "iub" else _Origin.OTHER
    if op == "zeros":
        return _Origin.ZEROS
    if op == "normal" and sum(int(x) > 1 for x in value.shape) >= 2:
        return _Origin.DRAWS
    if op in {"constant", "ones", "check", "verify"}:
        # Placement arguments and success codes supply no coefficient entries.
        return _Origin.OTHER
    if op == "eye":
        return _Origin.BASIS | _Origin.IDENTITY
    if op == "one_hot":
        # Selecting the sole entry of a one-element vector is a scalar read.
        if value.ndim == 1 and int(value.shape[0]) == 1:
            return _Origin.OTHER
        return source | _Origin.BASIS | (_Origin.UNIT if value.ndim == 1 else _Origin.OTHER)
    if kernel_kind(op) in {"factorization", "iteration"}:
        return _Origin.FACTOR if value.ndim >= 2 else _Origin.OTHER
    if op == "fft":
        # A transformed basis still supplies columns. Scattered kernel taps
        # instead give spectral weights, independent of their grid positions.
        if source & _Origin.DATA:
            return source & (_Origin.DATA | _Origin.MATRIX_INPUT)
        return source & (_Origin.BASIS | _Origin.MATRIX_INPUT)
    if op == "argsort":
        return source & _Origin.COORDINATES
    if op in {"sum", "max", "min", "all", "any"} and not value.ndim:
        if op in {"max", "min"} and source & _Origin.COORDINATES and value.dtype.kind in "iu":
            return _Origin.PIVOT
        return _Origin.OTHER
    if (
        op in {"sum", "max"}
        and value.ndim == 1
        and source & _Origin.BASIS
        and not source & _Origin.DATA
    ):
        return (source & _Origin.MATRIX_INPUT) | _Origin.REDUCED_BASIS
    if (
        op == "mul"
        and source & _Origin.BASIS
        and source & _Origin.REDUCED_BASIS
        and not source & _Origin.DATA
    ):
        # Eigenvector phases computed from the columns normalize a numerical basis.
        return _Origin.FACTOR
    return _indexed_origin(op, value, source, origins, inputs)


def _indexed_origin(op, value, source, origins, inputs):
    """Distinguish coordinate grids and indexed entries from numerical pivots."""
    if op == "where":
        # A one-axis pivot test exchanges packed rows. It is the selected
        # values, not the address of the row, that flow into the window.
        predicate, left, right = origins
        return left | right | (predicate & (_Origin.BASIS | _Origin.FACTOR))
    if op == "gather":
        # Gathering a list of pivots from a factor is a rank-space operation.
        if origins[1] & _Origin.PIVOT:
            return _Origin.FACTOR
        if not value.ndim and inputs[0].ndim == 1:
            return origins[0] & ~_Origin.BASIS
        # Indexing a batch of matrices selects whole components, whereas
        # expanded entry indices assign positions even before a flat reshape.
        if origins[1] & (_Origin.COORDINATES | _Origin.BASIS) and (
            inputs[1].ndim >= 2
            or (inputs[0].ndim == 1 and int(prod(value.shape)) > int(prod(inputs[0].shape)))
        ):
            return source | _Origin.BASIS
        return origins[0]
    if op in {"scatter", "scatter_add"}:
        # Accumulating a sparse matvec into a vector consumes its indices.
        if value.ndim == 1 and not origins[1] & (_Origin.COORDINATES | _Origin.BASIS):
            return origins[0]
        return source | _Origin.BASIS
    if op in _COMPARISONS and source & _Origin.PIVOT:
        return _Origin.FACTOR
    if source & _Origin.COORDINATES and not source & _Origin.DATA:
        # A coordinate difference already defines both axes. A comparison
        # with a scalar also defines a row that can be stacked by a region.
        grid = sum(int(x) > 1 for x in value.shape) >= 2
        row = value.ndim == 1 and int(value.shape[0]) > 1 and op in _COMPARISONS
        coordinates = [
            (v, o) for v, o in zip(inputs, origins, strict=True) if o & _Origin.COORDINATES
        ]
        # Finite differences along a batch of probe columns combine two
        # slices of the same row axis. A transpose or reshape loses this proof.
        rows_only = (
            value.ndim == 2
            and op in {"mul", "add", "sub", "cos", "astype", "getitem", "concatenate"}
            and (len(coordinates) == 1 or op == "sub")
            and all(
                v.ndim == 2 and (int(v.shape[1]) == 1 or o & _Origin.ROW_COORDINATES)
                for v, o in coordinates
            )
        )
        source &= ~_Origin.ROW_COORDINATES
        if rows_only:
            source |= _Origin.ROW_COORDINATES
        unfolded = op == "reshape" and value.dtype.kind in "iub" and inputs[0].ndim == 1
        if row or (grid and ((len(coordinates) >= 2 and not rows_only) or unfolded)):
            source |= _Origin.BASIS
    return _layout_origin(op, value, source, origins, inputs)


def _layout_origin(op, value, source, origins, inputs):
    """Preserve thin factors and distinguish contractions from changes of layout."""
    # Scaling a factor or updating a vector in a packed window keeps its
    # provenance. A reconstruction needs two uncontracted matrix axes.
    if value.ndim >= 2 and op in {"mul", "matmul", "einsum", "outer"}:
        thin = sum(bool(o & _Origin.THIN) for v, o in zip(inputs, origins, strict=True) if v.ndim)
        if thin >= 2:
            source |= _Origin.PRODUCT
    if op == "reshape" and source & _Origin.PRODUCT and inputs[0].ndim > 2:
        # Joining two rank axes in a row-wise tensor product creates a
        # wider thin factor. A sum over the shared rank reconstructs entries.
        shape = tuple(map(int, inputs[0].shape))
        if (
            len(shape) == 3
            and min(shape) > 1
            and tuple(map(int, value.shape)) == (shape[0], shape[1] * shape[2])
        ):
            source &= ~_Origin.PRODUCT
    if op in {"matmul", "einsum"} and not value.ndim:
        return source & ~(_Origin.BASIS | _Origin.COORDINATES | _Origin.PRODUCT)
    if op == "getitem" and inputs[0].ndim == 1 and int(prod(value.shape)) < int(inputs[0].shape[0]):
        source |= _Origin.SLICE
    if op == "broadcast_to":
        source |= _Origin.BROADCAST
    if op == "diag" or (op in {"tril", "triu"} and source & _Origin.BROADCAST):
        source |= _Origin.BASIS
    if op == "stack" and source & _Origin.SLICE:
        source |= _Origin.BASIS
    if (
        op == "concatenate"
        and source & _Origin.BASIS
        and source & _Origin.DATA
        and all(v.ndim == 2 and int(v.shape[1]) == 1 for v in inputs)
    ):
        # A generator and a separate unit column are independent columns,
        # unlike a stack of rows whose entries were selected by masks.
        if not any(o & _Origin.DATA and o & _Origin.BASIS for o in origins):
            source &= ~_Origin.BASIS
    if op == "concatenate" and any(
        v.ndim == 2 and min(map(int, v.shape)) > 1 and origin == _Origin.ZEROS
        for v, origin in zip(inputs, origins, strict=True)
    ):
        source |= _Origin.PADDED
    if op == "reshape" and source & _Origin.PADDED:
        # Padding interleaved with columns can be viewed with new strides.
        source |= _Origin.BASIS
    return source


def _workspaces(body, coefficients):
    """Identify storage by its consumer, confined to the actual input slots."""
    grids = set()
    designs = set()
    other_uses = set()
    for ins in reversed(body):
        if ins.op == "fft":
            grids.add(ins.inputs[0])
        elif (
            ins.op in {"real", "imag"}
            and ins.outputs[0] in grids
            and ins.outputs[0] not in other_uses
        ):
            grids.add(ins.inputs[0])
        elif ins.op == "qr":
            designs.add(ins.inputs[0])
        else:
            other_uses.update(dependencies(ins.inputs))
        if ins.outputs[0] in other_uses:
            continue
        if ins.op == "reshape" and ins.outputs[0] in grids and ins.inputs[0].ndim == 1:
            # A periodic embedding unfolded into the axes of a multidimensional FFT.
            yield ins.outputs[0]
        if ins.op == "concatenate" and ins.outputs[0] in designs:
            # A stacked QR design extends an already stored rectangular block.
            if any(isinstance(v, Value) and v in coefficients and v.ndim == 2 for v in ins.inputs):
                yield ins.outputs[0]


def _producers(body, requested):
    """Trace only ancestors of specific result slots in this SSA scope."""
    needed = set(requested)
    if needed:
        for ins in reversed(body):
            if not needed.isdisjoint(ins.outputs):
                needed.update(dependencies(ins.inputs))
    return needed


def _assembles(body, target, coefficients, rhs, readouts, factors):
    """Propagate origins through a call's actual arguments and individual outputs."""
    size = tuple(map(int, target))
    outer = {}
    for v in array_leaves(rhs):
        if v.ndim >= 2:
            outer[v] = _Origin.RHS
        # An outer vector may unfold into several columns for a smaller
        # factor even when only a subset of its rows or columns is selected.
        elif v.ndim == 1 and int(v.shape[0]) not in size:
            outer[v] = _Origin.FLAT_RHS
    for value in coefficients:
        # A square leaf may have separate symbolic row and column names.
        stored = tuple(map(int, value.shape)) in (size, size[::-1])
        outer[value] = _Origin.STORED if stored else _Origin.DATA
        if value.ndim >= 2:
            outer[value] |= _Origin.TENSOR_VIEW
        # An empty transition array in a singleton recurrence has no factors.
        if value.ndim == 2 and 0 < int(prod(value.shape)) < prod(size):
            outer[value] |= _Origin.THIN
    summaries = {}

    def origin_of(scope, value):
        # A fragment can also receive a stored matrix via an unbound form
        # or an external input. Replay resolves the actual producer.
        if value in scope:
            return scope[value]
        return _Origin.STORED if _matrix(value.shape, target) else _Origin.OTHER

    def at_rank(value, origin):
        # A single probe can be broadcast over a coordinate mask. Stacking
        # unit vectors can itself supply a full basis.
        if value.ndim < 2:
            origin &= ~_Origin.DRAWS
        if value.ndim != 1:
            origin &= ~_Origin.UNIT
        return origin

    def bind(scope, outputs, origins, allowed):
        # A row action fits. Stacking, reshaping or broadcasting can complete it.
        for value, origin in zip(outputs, origins, strict=True):
            if not value.ndim:
                # A scalar fill cannot make a new matrix an existing RHS or basis.
                origin &= ~(_Origin.MATRIX_INPUT | _Origin.FLAT_RHS)
            if value in allowed:
                origin = _Origin.STORED
            elif (
                origin & _Origin.DATA
                and origin & (_Origin.BASIS | _Origin.PRODUCT)
                and not origin & _Origin.MATRIX_INPUT
                and _matrix(value.shape, target)
            ):
                return True
            scope[value] = at_rank(value, origin)
        return False

    def region_results(ins, scope, scan, allowed):
        """Return each region's output origins, or None on a nested violation."""
        results: list[_Origin] = []
        for spec in declaration(ins.op).regions(*ins.inputs, **dict(ins.static)):
            if spec.position >= len(ins.inputs):
                continue
            region = ins.inputs[spec.position]
            child = {v: origin_of(scope, v) for v in region.captures}
            for param, (actual, _) in zip(region.params, spec.parameters, strict=True):
                child[param] = at_rank(param, origin_of(scope, actual))
            # A scan step can read coordinates written by a previous step.
            # Join carry origins until stable, bounded by the finite flag set.
            requested = tuple(
                v for v, out in zip(region.results, ins.outputs, strict=False) if out in allowed
            )
            while True:
                if visit(region.body, child, requested):
                    return None
                if not scan:
                    break
                carry = region.params[0]
                updated = child[carry] | child.get(region.results[0], _Origin.OTHER)
                if updated == child[carry]:
                    break
                child[carry] = updated
            results.extend(child.get(v, _Origin.OTHER) for v in region.results)
        return results

    factor_values = _producers(body, factors)

    def visit(body, scope, requested=()):
        # Follow the allowance into the corresponding outlined return slots.
        allowed = {v for v in _producers(body, requested) if _matrix(v.shape, target)}
        allowed.update(_workspaces(body, coefficients))
        subsets = {}
        for ins in body:
            inputs = tuple(v for v in ins.inputs if isinstance(v, Value))
            origins = tuple(origin_of(scope, v) for v in inputs)
            if (program := ins.outlined) is not None:
                # The same definition can be called on a basis and on a RHS.
                (record,) = program.results
                selected = tuple(
                    v for out, v in zip(ins.outputs, record.leaves(), strict=True) if out in allowed
                )
                key = id(program), origins, selected
                if key not in summaries:
                    child = dict(zip(program.inputs, origins, strict=True))
                    if visit(program.body, child, selected):
                        return True
                    summaries[key] = tuple(child.get(v, _Origin.OTHER) for v in record.leaves())
                if bind(scope, ins.outputs, summaries[key], allowed):
                    return True
                continue

            source = _Origin.OTHER
            for origin in origins:
                source |= origin
            if any(isinstance(v, Region) for v in ins.inputs):
                scan = declaration(ins.op).regions is scan_regions
                results = region_results(ins, scope, scan, allowed)
                if results is None:
                    return True
                if ins.op == "map" or scan:
                    # Maps and scans have one output per result, then status.
                    if bind(scope, ins.outputs[:-1], results, allowed):
                        return True
                    continue
                for origin in results:
                    source |= origin
            # A contraction can consume a full coordinate mask and the
            # weighted vector directly, without any matrix-shaped result.
            if (
                ins.op == "einsum"
                and source & _Origin.DATA
                and not source & _Origin.MATRIX_INPUT
                and any(
                    o & _Origin.BASIS and not o & _Origin.DATA and _matrix(v.shape, target)
                    for v, o in zip(inputs, origins, strict=True)
                )
            ):
                return True
            # Partial traces gather matching indices from a stored matrix
            # or train core, then contract the traced axis. The gather itself
            # is still checked, as are all uses other than the contraction.
            if (
                ins.op == "gather"
                and origins[0] & _Origin.TENSOR_VIEW
                and inputs[1].ndim >= 2
                and int(prod(ins.outputs[0].shape)) < int(prod(inputs[0].shape))
            ):
                subsets[ins.outputs[0]] = origins[0] & ~_Origin.TENSOR_VIEW
            if ins.op == "sum" and inputs[0] in subsets:
                source = subsets[inputs[0]]
            # Schur factors and singular vectors may scale the identity
            # by column phases. Only the actual factor producers get this
            # role, not other actions sharing the same inputs.
            if (
                ins.op == "mul"
                and ins.outputs[0] in factor_values
                and (_Origin.IDENTITY | _Origin.BASIS) in origins
            ):
                outputs = (_Origin.FACTOR,)
            else:
                outputs = tuple(
                    _output_origin(ins, v, source, origins, inputs) for v in ins.outputs
                )
            if bind(scope, ins.outputs, outputs, allowed):
                return True
        return False

    # A composite readout can use different symbolic axis names from a
    # same-sized child. Follow only its own producer chain into that child.
    formed = visit(body, outer, tuple(v for v in readouts if _matrix(v.shape, size)))
    return formed, {
        v
        for v, origin in outer.items()
        if origin & _Origin.BASIS and not origin & _Origin.MATRIX_INPUT
    }


def forms_coefficient(
    operator, body, holes, limit, *, result=None, rhs=(), readouts=(), factors=()
):
    """Account for a stored result, explicit assembly or an action on a full basis.

    A returned eigenbasis, a matrix of right-hand sides and an existing dense
    input do not by themselves imply materialization of the coefficient.
    This check sees SSA, including outlined bodies and declared regions. Opaque
    external kernels must enforce limits on their own internal allocations.
    """
    if not isinstance(operator, Operator) or operator.stored_matrix is not None:
        return False
    shape = operator.shape
    if prod(map(int, shape)) <= limit:
        return False
    coefficients = set(array_leaves(operator))
    # Selection and permutation indices address rows. They supply no entries.
    for part in operators_in(operator):
        if part.index_storage is not None:
            coefficients.discard(part.index_storage)
    if result is not None:
        for part in operators_in(result):
            matrix = part.stored_matrix
            if (
                isinstance(matrix, Value)
                and matrix not in coefficients
                and _matrix(matrix.shape, shape)
            ):
                return True
    assembled, bases = _assembles(body, shape, coefficients, rhs, readouts, factors)
    if assembled:
        return True
    for need, args, *_ in holes:
        if need.query is Apply and not bases.isdisjoint(args):
            action = make_query(need, args, selected=False)
            if (
                action.vector in bases
                and same(action.operator, operator)
                and len(action.vector.shape) == 2
                and action.vector.shape[1] == action.operator.shape[1]
            ):
                return True
    return False
