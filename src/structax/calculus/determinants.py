"""Log-determinant differentials from a family's fixed-operator variation."""

from .. import kernels as k
from ..errors import Unsupported
from ..queries import LogAbsDet, LogDet, SLogDet
from ..rules.core import Pullback, pullback, tangent
from . import derivatives, tangents


def determinant_rules(
    operator_type,
    variation_at,
    *,
    module,
    name,
    statement,
    logdet_theorem,
    slogdet_theorem,
    mixed=None,
):
    """Specialize Jacobi's formula, preparing the fixed coefficients before applying d."""

    def matches(query):
        return isinstance(query.operator, operator_type) and query.method is None

    def pair(query_type, prefix, reverse, forward, theorem):
        def reverse_body(query, value, cotangent, *, original, direction=None):
            if direction is not None:
                if query_type is SLogDet or mixed is None:
                    raise Unsupported("second derivatives require a mixed determinant variation")
                variation = mixed(
                    original.operator, fixed=query.operator, direction=direction.operator
                )
            else:
                variation = variation_at(original.operator)
            if query_type is not SLogDet:
                return Pullback({}, lambda operator: cotangent * k.real(variation(operator)))

            phase, _ = value
            phase_bar, magnitude_bar = cotangent
            angular_weight = -k.imag(k.conj(phase_bar) * phase)

            def scalar(operator):
                change = variation(operator)
                return magnitude_bar * k.real(change) + angular_weight * k.imag(change)

            return Pullback({}, scalar)

        def pushforward(query, value, d, *, original):
            variation = variation_at(original.operator)
            change = d(lambda q: variation(q.operator))
            if query_type is not SLogDet:
                return k.real(change)

            phase, _ = value
            turn = 1j * phase * k.imag(change) if phase.dtype.kind == "c" else phase * 0
            return turn, k.real(change)

        # Rule IDs and catalog statements come from the declaring function's metadata.
        for body, suffix in ((reverse_body, "pullback"), (pushforward, "tangent")):
            body.__module__ = module
            body.__name__ = body.__qualname__ = f"{prefix}_{name}_{suffix}"
            body.__doc__ = statement

        return (
            pullback(query_type, specializes=reverse, where=matches, proof=theorem)(reverse_body),
            tangent(query_type, specializes=forward, where=matches, proof=theorem)(pushforward),
        )

    return (
        *pair(
            LogDet, "logdet", derivatives.logdet_pullback, tangents.logdet_tangent, logdet_theorem
        ),
        *pair(
            LogAbsDet,
            "logabsdet",
            derivatives.logabsdet_pullback,
            tangents.logabsdet_tangent,
            slogdet_theorem,
        ),
        *pair(
            SLogDet,
            "slogdet",
            derivatives.slogdet_pullback,
            tangents.slogdet_tangent,
            slogdet_theorem,
        ),
    )
