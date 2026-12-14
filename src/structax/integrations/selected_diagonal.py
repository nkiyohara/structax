"""Pull diagonal scaling through a stored selection before applying it."""

from dataclasses import replace

from .. import kernels as k
from ..families.diagonal import Diagonal, diag
from ..families.selection.laws import selected_core
from ..operators import Product
from ..queries import Query
from ..rules import reduction
from ..rules.codecs import Codecs
from ..rules.forwarding import forward_query


def _selected_diagonal(a):
    parts = selected_core(a)
    return parts is not None and isinstance(parts[1], Diagonal)


@reduction(
    Query,
    where=lambda q: isinstance(q.operator, Product) and _selected_diagonal(q.operator),
    proof="Structax.AxisPerm.select_diagonal_sides",
)
def query_selected_diagonal(query: Query):
    """Move diagonal scaling into selection space, including repeated picks."""
    a = query.operator
    left, middle, right = selected_core(a)
    values = middle.checked_values()
    if middle.orientation in ("adjoint", "conjugate"):
        values = k.conj(values)
    if left is not None and right is not None:
        selected = diag(k.gather(values, left.checked_indices())) @ left @ right
    elif left is not None:
        selected = diag(k.gather(values, left.checked_indices())) @ left
    else:
        selected = right @ diag(k.gather(values, right.checked_indices()))
    selected = replace(selected, properties=selected.properties | a.properties)
    return forward_query(query, selected)


RULES = (query_selected_diagonal,)
KERNELS = k.Kernels()
CODECS = Codecs()
