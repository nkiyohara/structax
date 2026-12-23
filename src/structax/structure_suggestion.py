"""Explicit numerical inspection for people choosing operator representations."""

from dataclasses import dataclass
from numbers import Real
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True, repr=False)
class StructureSuggestion:
    """Observed structure at one set of values; suggestions are not promises."""

    shape: tuple[int, int]
    dtype: np.dtype
    symmetric: bool
    hermitian: bool
    positive_definite: bool | None
    unitary: bool
    lower_bandwidth: int
    upper_bandwidth: int
    diagonal: bool
    triangular: Literal["lower", "upper"] | None
    toeplitz: bool
    circulant: bool
    density: float
    suggestions: tuple[str, ...]

    def __repr__(self) -> str:
        return (
            f"StructureSuggestion(shape={self.shape}, dtype={self.dtype}, "
            f"density={self.density:.1%}, "
            f"bandwidth=({self.lower_bandwidth}, {self.upper_bandwidth}))"
        )

    def __str__(self) -> str:
        observed = [
            name
            for name in ("symmetric", "hermitian", "positive_definite", "unitary")
            if getattr(self, name)
        ]
        return "\n".join(
            (
                repr(self),
                "Observed: " + (", ".join(observed) or "no matrix properties"),
                "Suggestions (check before promising):",
                *(f"  {suggestion}" for suggestion in self.suggestions),
            )
        )


def suggest_structure(matrix: Any, /, *, rtol: float = 1e-8) -> StructureSuggestion:
    """Inspect numerical entries of one concrete 2D array to suggest builders and promises.

    This human-only helper is never called by the planner. It copies NumPy, JAX or
    Torch entries to NumPy; traced arrays are rejected. Comparisons use `rtol` times
    the largest magnitude. Suggestions describe these values within that tolerance,
    so check exact structure and future inputs before choosing a builder or promise.
    Definiteness is checked only for nonempty Hermitian matrices of order at most 512.

    Examples:
        >>> a = 4 * np.eye(4) - np.eye(4, k=1) - np.eye(4, k=-1)
        >>> print(stx.api.suggest_structure(a))
        StructureSuggestion(shape=(4, 4), dtype=float64, density=62.5%, bandwidth=(1, 1))
        Observed: symmetric, hermitian, positive_definite
        Suggestions (check before promising):
          stx.toeplitz(..., stx.positive_definite)
          stx.banded(..., ..., stx.positive_definite)
          stx.dense(..., stx.positive_definite)
    """
    if isinstance(rtol, bool) or not isinstance(rtol, Real) or not np.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be a finite nonnegative real number")
    try:
        if hasattr(matrix, "detach"):
            matrix = matrix.detach().cpu().resolve_conj().resolve_neg().numpy()
        array = np.asarray(matrix)
    except (TypeError, RuntimeError) as error:
        raise TypeError("suggest_structure needs a concrete array, outside JAX tracing") from error
    if array.ndim != 2:
        raise ValueError("suggest_structure expects a two-dimensional array")
    if array.dtype.kind not in "biufc":
        raise TypeError("suggest_structure expects numeric entries")
    if not np.all(np.isfinite(array)):
        raise ValueError("suggest_structure expects finite entries")
    values = array.astype(np.complex128 if array.dtype.kind == "c" else np.float64)
    magnitude = np.abs(values)
    scale = float(magnitude.max(initial=0))
    normalized = values / scale if scale else values

    def close(left, right):
        return bool(np.all(np.abs(left - right) <= rtol))

    m, n = array.shape
    square = m == n
    symmetric = square and close(normalized, normalized.T)
    hermitian = square and close(normalized, normalized.conj().T)
    positive = None
    if hermitian and 0 < n <= 512:
        try:
            np.linalg.cholesky(values)
        except np.linalg.LinAlgError:
            positive = False
        else:
            positive = True
    unitary = bool(
        square and scale <= np.sqrt(1 + rtol) and close(values.conj().T @ values, np.eye(n))
    )
    rows, cols = np.nonzero(np.abs(normalized) > rtol)
    lower = int((rows - cols).max(initial=0))
    upper = int((cols - rows).max(initial=0))
    diagonal = lower == upper == 0
    triangular = "lower" if upper == 0 else "upper" if lower == 0 else None
    toeplitz = close(normalized[1:, 1:], normalized[:-1, :-1])
    circulant = square and close(normalized[1:], np.roll(normalized[:-1], 1, axis=1))
    density = len(rows) / array.size if array.size else 0.0
    promise = (
        ", stx.positive_definite"
        if positive
        else ", stx.properties.unitary"
        if unitary
        else ", stx.hermitian"
        if hermitian
        else ", stx.symmetric"
        if symmetric
        else ""
    )
    suggestions = []
    if diagonal and square:
        suggestions.append(f"stx.diag(...{promise})")
    if circulant and n:
        suggestions.append(f"stx.circulant(...{promise})")
    if toeplitz and square and n:
        row = "" if hermitian else ", row=..."
        suggestions.append(f"stx.toeplitz(...{promise}{row})")
    if square and lower + upper + 1 < n:
        suggestions.append(f"stx.banded(..., ...{promise})")
    if triangular and square:
        suggestions.append(f"stx.triangular(..., lower={triangular == 'lower'})")
    if density < 0.25:
        suggestions.append(f"stx.sparsity.static_sparse(..., ..., ..., {array.shape}{promise})")
    suggestions.append(f"stx.dense(...{promise})")
    return StructureSuggestion(
        array.shape,
        array.dtype,
        symmetric,
        hermitian,
        positive,
        unitary,
        lower,
        upper,
        diagonal,
        triangular,
        toeplitz,
        circulant,
        density,
        tuple(suggestions),
    )


__all__ = ["StructureSuggestion", "suggest_structure"]
