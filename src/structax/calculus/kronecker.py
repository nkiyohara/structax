"""Read independent axes of a Kronecker sum."""

from ..operators import Identity, Kronecker, Sum, identity


def kron_axes(coefficient):
    """Read independent square tensor axes, weights and a scalar identity shift.

    Return ``(axes, weights, shift, product)``; no factor properties are assumed.
    """
    if not isinstance(coefficient, Sum):
        return None
    products = [t for t in coefficient.terms if isinstance(t, Kronecker)]
    if not products or any(not isinstance(t, (Identity, Kronecker)) for t in coefficient.terms):
        return None
    sizes = tuple(t.shape for t in products[0].factors)
    if len(sizes) < 2 or any(m != n or not int(m) for m, n in sizes):
        return None
    if any(tuple(t.shape for t in p.factors) != sizes for p in products):
        return None
    shift = 0
    entries = []
    for w, term in zip(coefficient.weights, coefficient.terms, strict=True):
        if isinstance(term, Identity):
            shift = shift + w
        else:
            entries.append((w, term))
    if len(entries) == 1:
        w, term = entries[0]
        active = [j for j, t in enumerate(term.factors) if not isinstance(t, Identity)]
        if len(active) > 1:
            return term.factors, (w, *((1,) * (len(sizes) - 1))), shift, True
    axes, weights = [None] * len(sizes), [0] * len(sizes)
    for w, term in entries:
        active = [j for j, t in enumerate(term.factors) if not isinstance(t, Identity)]
        if len(active) != 1 or axes[active[0]] is not None:
            return None
        j = active[0]
        axes[j], weights[j] = term.factors[j], w
    for j, axis in enumerate(axes):
        if axis is None:
            axes[j] = identity(sizes[j][0], dtype=coefficient.dtype)
    return tuple(axes), tuple(weights), shift, False


def aligned_axes(a):
    """The factors of every term on each square axis of a sum of Kronecker products, with a
    multiple of the identity as one such term, or `None`."""
    template = next((term.factors for term in a.terms if isinstance(term, Kronecker)), None)
    if template is None or any(int(p.shape[0]) != int(p.shape[1]) for p in template):
        return None
    terms = []
    for term in a.terms:
        if isinstance(term, Identity):
            parts = tuple(identity(p.shape[0], dtype=term.dtype) for p in template)
        elif isinstance(term, Kronecker):
            parts = term.factors
        else:
            return None
        if len(parts) != len(template) or any(
            p.shape != ref.shape for p, ref in zip(parts, template)
        ):
            return None
        terms.append(parts)
    return tuple(zip(*terms, strict=True))
