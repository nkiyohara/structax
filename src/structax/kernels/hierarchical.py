"""Small contractions used by hierarchical selected inversion."""

from .declare import inexact, kernel


@kernel(
    result=lambda a, b: ((a.shape[0],), inexact(a, b)),
    flops=lambda a, b: 2 * a.shape[0] * a.shape[1],
)
def hierarchical_row_product(a, b):
    """Diagonal of ``a @ b.H`` without forming the square product."""
