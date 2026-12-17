"""Concise displays of operator expressions."""

from __future__ import annotations

from ..backends import canonical_dtype
from ..fields import literal_one
from .base import Leaf
from .expressions import (
    AppliedFunction,
    Block,
    BlockDiagonal,
    Inverse,
    Kronecker,
    MappedDirectSum,
    NullSpace,
    Product,
    Pseudoinverse,
    RitzProjector,
    SingularValueFunction,
    SpectralProjector,
    Sum,
)
from .leaves import Linear
from .restricted import RestrictedInverse, RestrictedShift


def _operator_text(a, depth, *, top=False):
    a = a._display_expression()

    def child(part):
        return _operator_text(part, depth - 1)

    def joined(parts, symbol, weights=()):
        pieces = []
        for i, part in enumerate(parts[:3]):
            text = child(part)
            if weights and not literal_one(weights[i]):
                weight = weights[i]
                scale = f"scalar[{canonical_dtype(weight)}]" if hasattr(weight, "dtype") else weight
                text = f"{scale} * {text}"
            pieces.append(text)
        if len(parts) > 3:
            pieces.append("…")
        return symbol.join(pieces)

    tags = sorted(p.name for p in a.properties)
    orientation = getattr(a, "orientation", "plain")
    if orientation != "plain":
        tags.insert(0, orientation)
    if a.triangular_storage is not None:
        tags.insert(0, "lower" if a.lower else "upper")
        if a.unit:
            tags.append("unit")

    if isinstance(a, Leaf) or not depth:
        if not isinstance(a, Leaf):
            tags.append("…")
        text = None
    elif isinstance(a, (Product, Kronecker)):
        text = "(" + joined(a.factors, " @ " if isinstance(a, Product) else " ⊗ ") + ")"
    elif isinstance(a, Sum):
        text = "(" + joined(a.terms, " + ", a.weights) + ")"
    elif isinstance(a, BlockDiagonal):
        text = "(" + joined(a.blocks, " ⊕ ") + ")"
    elif parts := getattr(a, "_entrywise_operands", ()):
        text = f"({child(parts[0])} ⊙ {child(parts[1])})"
    elif isinstance(a, Inverse):
        text = f"inv({child(a.operand)})"
    elif isinstance(a, (Pseudoinverse, NullSpace)):
        name = "pinv" if isinstance(a, Pseudoinverse) else "null_space"
        cutoff = f", rtol={a.rtol}" if a.rtol is not None else ""
        rank = f", rank={a.rank}" if a.rank is not None else ""
        text = f"{name}({child(a.operand)}{cutoff}{rank})"
    elif isinstance(a, (RestrictedInverse, RestrictedShift)):
        name = "restricted_inv" if isinstance(a, RestrictedInverse) else "restricted_shift"
        text = f"{name}({child(a.coefficient)}, {child(a.constraints)}, rank={a.rank})"
    elif isinstance(a, SpectralProjector):
        selection = (
            f"interval={a.interval}" if a.rank is None else f"rank={a.rank}, which={a.which!r}"
        )
        text = f"spectral_projector({child(a.operand)}, {selection})"
    elif isinstance(a, RitzProjector):
        text = (
            f"spectral_projector({child(a.operand)}, rank={a.rank}, which={a.which!r}, "
            f"separation={a.separation}, method={a.method.describe()})"
        )
    elif isinstance(a, AppliedFunction):
        exponent = (
            f", {a.function.exponent}" if a.function.name == "fractional_matrix_power" else ""
        )
        text = f"{a.function.name}({child(a.operand)}{exponent})"
    elif isinstance(a, SingularValueFunction):
        operand = child(a.operand)
        if a.function is None:
            options = "".join(
                f", {key}={value}"
                for key, value in (("rank", a.rank), ("rtol", a.rtol))
                if value is not None
            )
            text = f"polar({operand}{options})"
        else:
            function = a.function.name
            if function in {"sqrtm", "expm", "logm", "sinm", "cosm", "sinhm", "coshm", "tanhm"}:
                function = function[:-1]
            if a.function.exponent is not None:
                function = f"partial({function}, p={a.function.exponent})"
            text = f"singular_value_function({operand}, {function})"
    elif getattr(a, "_display_wrapped", False):
        text = f"{type(a).__name__}({child(a.operator)})"
    elif isinstance(a, MappedDirectSum):
        text = f"MappedDirectSum({a.num_blocks} blocks, {child(a.bind_block())})"
    elif isinstance(a, Block):
        rows = ["[" + joined(row, ", ") + "]" for row in a.rows[:2]]
        if len(a.rows) > 2:
            rows.append("…")
        text = f"Block({', '.join(rows)})"
    else:
        text = None

    if text is None or top:
        shape = a._display_shape()
        dtype = a.dtype
        tags[:0] = [shape] if dtype is None else [shape, str(dtype)]
    details = ", ".join(tags)
    if text is None:
        name = type(a).__name__
        if isinstance(a, Linear):
            name = getattr(a.function, "_display_name", name)
        return f"{name}({details})"
    return f"{text} [{details}]" if details else text
