"""Jacobi contractions on fixed sparse supports, sharing the primal factors."""

from typing import cast

from ... import kernels
from ...calculus import derivatives, tangents
from ...errors import Unsupported
from ...ir import Value, ask
from ...queries import LogAbsDet, LogDet, SLogDet
from ...rules.core import Pullback, derivative, tangent
from .direct.analysis import StaticSparse, stored_values
from .direct.selected_inverse import selected_inverse_entries, selected_jacobi_change


def _sparse(query):
    return query.method is None and isinstance(query.operator, StaticSparse)


def _variation(fixed, varied):
    rows, cols = varied.rows, varied.cols
    if varied.orientation in ("transpose", "adjoint"):
        rows, cols = cols, rows
    entries = cast(Value, ask(selected_inverse_entries(fixed, cols, rows)))
    return kernels.sum(entries * stored_values(varied, dtype=entries.dtype))


def _pullback(query, value, cotangent):
    if isinstance(query, SLogDet):
        phase, _ = value
        phase_bar, magnitude_bar = cotangent
        angle = -kernels.imag(kernels.conj(phase_bar) * phase)
    else:
        magnitude_bar, angle = cotangent, 0

    def scalar(operator):
        change = _variation(query.operator, operator)
        return magnitude_bar * kernels.real(change) + angle * kernels.imag(change)

    return Pullback({}, scalar)


def _tangent(query, value, d):
    change = d(lambda q: _variation(query.operator, q.operator))
    if isinstance(query, SLogDet):
        phase, _ = value
        turn = 1j * phase * kernels.imag(change) if phase.dtype.kind == "c" else phase * 0
        return turn, kernels.real(change)
    return kernels.real(change)


def _rules():
    for query, name in ((LogDet, "logdet"), (LogAbsDet, "logabsdet"), (SLogDet, "slogdet")):
        for decorator, body, base, suffix in (
            (derivative, _pullback, derivatives, "pullback"),
            (tangent, _tangent, tangents, "tangent"),
        ):

            def contraction(query, value, argument, body=body, *, original, direction=None):
                """Contract inverse entries on the transposed sparse support with its variation."""
                if direction is not None:
                    if isinstance(query, SLogDet):
                        raise Unsupported("second derivatives of determinant phases")
                    delta = selected_jacobi_change(
                        query.operator, original.operator, direction.operator
                    )
                    return Pullback(
                        {},
                        lambda op: (
                            argument
                            * kernels.real(
                                kernels.sum(delta * stored_values(op, dtype=delta.dtype))
                            )
                        ),
                    )
                return body(query, value, argument)

            contraction.__name__ = f"sparse_{name}_{suffix}"
            yield decorator(
                query,
                where=_sparse,
                specializes=getattr(base, f"{name}_{suffix}"),
                proof="Structax.Derivatives.slogdet"
                if name != "logdet"
                else "Structax.Derivatives.logdet",
            )(contraction)


rules = tuple(_rules())
