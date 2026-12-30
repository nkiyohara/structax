"""Immutable shared-pattern sparse factor closures.

Separates one-time symbolic analysis (ordering, elimination tree and filled factor
pattern) from repeated numeric factorization across sequences of sparse matrices
that share a fixed sparsity pattern.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from .... import kernels as k
from ....backends import array_dtype, backend_of, snapshot
from ....checks import structure_tolerance
from ....errors import Unsupported
from ....limits import Limits
from ....operators import Array, Factored, Operator, diag
from ....operators.helpers import array_input, static_size
from ....properties import Property, assume, hermitian, positive_definite
from ....result import Status
from .analysis import (
    SparseAnalysis,
    SparseOrdering,
    SparseTriangular,
    StaticSparse,
    _analyze,
    _inverse_order,
    _pattern,
    static_sparse,
    stored_values,
)
from .factor import (
    _elimination_work,
    _ldlt_analysis,
    _lu_pattern,
    _sparse_permutation,
)
from .kernels import (
    _ELIMINATION_FLOPS,
    _elimination_indices,
    _indices,
    _sparse_eliminate,
)

FactorKind = Literal["cholesky", "ldlt", "lu"]
_VALID_KINDS = ("auto", "cholesky", "ldlt", "lu")


@dataclass(frozen=True)
class SparsePatternAssumptions:
    """Explicit symbolic-pattern assumptions carried by a sparse factor closure.

    Symbolic analysis (ordering, elimination tree and filled factor pattern) is
    reused across calls, whereas numeric values are never carried between calls.
    """

    shape: tuple[int, int]
    rows: tuple[int, ...]
    cols: tuple[int, ...]
    ordering: SparseOrdering
    kind: FactorKind
    max_nnz: int | None
    permutation: tuple[int, ...]
    row_permutation: tuple[int, ...]
    col_permutation: tuple[int, ...]
    parent: tuple[int, ...]
    factor_nnz: int
    properties: frozenset[Property]
    requires_fixed_pattern: bool = True
    reuses_numeric_values: bool = False


def _canonical_coordinates(a: StaticSparse) -> tuple[tuple[int, ...], tuple[int, ...]]:
    rows, cols = _pattern(a)
    if a.orientation in ("plain", "conjugate"):
        return rows, cols
    pairs = sorted(zip(rows, cols, strict=True))
    if not pairs:
        return (), ()
    canon_rows, canon_cols = zip(*pairs, strict=True)
    return tuple(canon_rows), tuple(canon_cols)


def _canonical_order(a: StaticSparse) -> tuple[int, ...] | None:
    if a.orientation in ("plain", "conjugate"):
        return None
    rows, cols = _pattern(a)
    indexed = sorted(enumerate(zip(rows, cols, strict=True)), key=lambda item: item[1])
    return tuple(pos for pos, _ in indexed)


def _pattern_diff_summary(
    expected_rows: tuple[int, ...],
    expected_cols: tuple[int, ...],
    actual_rows: tuple[int, ...],
    actual_cols: tuple[int, ...],
) -> str:
    expected = set(zip(expected_rows, expected_cols, strict=True))
    actual = set(zip(actual_rows, actual_cols, strict=True))
    added = sorted(actual - expected)
    removed = sorted(expected - actual)
    parts = []
    if added:
        sample = ", ".join(str(p) for p in added[:3])
        suffix = f" (+{len(added) - 3} more)" if len(added) > 3 else ""
        parts.append(f"added {sample}{suffix}")
    if removed:
        sample = ", ".join(str(p) for p in removed[:3])
        suffix = f" (+{len(removed) - 3} more)" if len(removed) > 3 else ""
        parts.append(f"removed {sample}{suffix}")
    return "; ".join(parts) if parts else "coordinate mismatch"


def _resolve_working_dtype(values: Any, limits: Limits | None) -> np.dtype[Any]:
    dtype = array_dtype(values)
    if dtype.kind not in "fc":
        dtype = np.dtype(backend_of(values).default_dtype)
    if limits is not None and limits.working_dtype is not None:
        dtype = np.promote_types(dtype, np.dtype(limits.working_dtype))
    return dtype


def _check_limits(
    limits: Limits | None,
    *,
    kind: FactorKind,
    nnz: int,
    n: int,
    work: int,
    depth: int,
    schedule: Any,
) -> None:
    if limits is None:
        return
    if not isinstance(limits, Limits):
        raise TypeError("limits must be a Limits instance")
    upper_nnz = nnz if kind == "lu" else 0
    if schedule is None:
        sides = 2 if kind == "lu" else 1
        flops = sides * (32 * nnz + (26 + 6 * depth) * work)
        memory = 2 * (nnz + upper_nnz) + 1 + 2 * nnz + 6 * n
    else:
        sweeps = 3 if kind == "lu" else 2
        flops = _ELIMINATION_FLOPS * sweeps * schedule.front_entries + 60 * (nnz + upper_nnz)
        memory = 2 * (nnz + upper_nnz) + 1 + schedule.workspace() + schedule.pivot_entries
    if limits.max_flops is not None and flops > limits.max_flops:
        raise Unsupported("The sparse factorization exceeds Limits.max_flops")
    if limits.max_stored_entries is not None and memory > limits.max_stored_entries:
        raise Unsupported("The sparse factorization exceeds Limits.max_stored_entries")


def _check_hermitian_eager(
    values: Any,
    finite: Any,
    lower_slots: tuple[int, ...],
    upper_slots: tuple[int, ...],
    diag_i_slots: tuple[int, ...],
    diag_j_slots: tuple[int, ...],
    n: int,
    dtype: np.dtype[Any],
) -> Any:
    safe_values = k.where(k.isfinite(values), values, 0)
    padded = k.concatenate((safe_values, k.zeros((1,), dtype=dtype, like=safe_values)))
    if not lower_slots:
        return padded, finite
    lower = k.gather(padded, _indices(lower_slots, padded))
    upper = k.gather(padded, _indices(upper_slots, padded))
    diag_i = k.gather(padded, _indices(diag_i_slots, padded))
    diag_j = k.gather(padded, _indices(diag_j_slots, padded))
    # Compare each mirror pair against its own magnitude and the geometric mean
    # of its diagonal entries so an unrelated large block cannot mask asymmetry.
    pair_scale = k.maximum(k.abs(lower), k.abs(upper))
    diag_scale = k.mul(k.sqrt(k.abs(diag_i)), k.sqrt(k.abs(diag_j)))
    local_scale = k.maximum(pair_scale, diag_scale)
    error = k.abs(k.sub(k.mul(lower, 0.5), k.mul(k.conj(upper), 0.5)))
    holds = (
        finite
        & k.all(k.isfinite(local_scale))
        & k.all(error <= k.mul(0.5 * structure_tolerance(n, dtype), local_scale))
    )
    return padded, holds


@dataclass(frozen=True)
class SparseFactorClosure:
    """Immutable closure that reuses one symbolic sparse analysis across numeric values.

    Symbolic analysis (ordering, elimination tree and filled factor pattern) is
    performed once when the closure is constructed. Each call to ``factor``
    validates that the supplied matrix or value vector matches the frozen pattern
    and ordering, then executes numeric elimination without repeating symbolic
    analysis. Failed numerical factorizations return a failed ``Factored`` record
    and leave the closure unchanged.
    """

    assumptions: SparsePatternAssumptions
    analysis: SparseAnalysis
    _lower_slots: tuple[int, ...]
    _upper_slots: tuple[int, ...]
    _herm_lower_slots: tuple[int, ...]
    _herm_upper_slots: tuple[int, ...]
    _herm_diag_i_slots: tuple[int, ...]
    _herm_diag_j_slots: tuple[int, ...]
    _work: int
    _depth: int
    _input_coalesce: tuple[int, ...] | None = None
    _input_nnz: int | None = None
    _input_conjugate: bool = False

    @property
    def shape(self) -> tuple[int, int]:
        return self.assumptions.shape

    @property
    def rows(self) -> tuple[int, ...]:
        return self.assumptions.rows

    @property
    def cols(self) -> tuple[int, ...]:
        return self.assumptions.cols

    @property
    def ordering(self) -> SparseOrdering:
        return self.assumptions.ordering

    @property
    def kind(self) -> FactorKind:
        return self.assumptions.kind

    @property
    def max_nnz(self) -> int | None:
        return self.assumptions.max_nnz

    @property
    def nnz(self) -> int:
        return len(self.assumptions.rows)

    @property
    def factor_nnz(self) -> int:
        return self.analysis.nnz

    @property
    def permutation(self) -> tuple[int, ...]:
        return self.assumptions.permutation

    @property
    def row_permutation(self) -> tuple[int, ...]:
        return self.assumptions.row_permutation

    @property
    def col_permutation(self) -> tuple[int, ...]:
        return self.assumptions.col_permutation

    @property
    def parent(self) -> tuple[int, ...]:
        return self.assumptions.parent

    @property
    def properties(self) -> frozenset[Property]:
        return self.assumptions.properties

    def validate(self, source: StaticSparse | Array) -> None:
        """Check that ``source`` matches this closure's shape, ordering and sparsity pattern."""
        if isinstance(source, StaticSparse):
            if source.shape != self.shape:
                raise ValueError(
                    f"sparse pattern shape mismatch: expected {self.shape}, got {source.shape}"
                )
            if source.ordering != self.ordering:
                raise ValueError(
                    f"sparse ordering mismatch: expected {self.ordering.value!r}, "
                    f"got {source.ordering.value!r}; build a closure with "
                    f"with_ordering({source.ordering.value!r})"
                )
            src_rows, src_cols = _canonical_coordinates(source)
            if (src_rows, src_cols) != (self.rows, self.cols):
                diff = _pattern_diff_summary(self.rows, self.cols, src_rows, src_cols)
                raise ValueError(f"sparse sparsity pattern mismatch: {diff}")
            if source.max_nnz is not None and self.analysis.nnz > source.max_nnz:
                raise Unsupported(
                    f"{self.ordering} requires nnz(L)={self.analysis.nnz}, "
                    f"max_nnz={source.max_nnz}. Increase max_nnz or choose a different ordering"
                )
            return
        if isinstance(source, Operator):
            raise TypeError(
                "SparseFactorClosure expects a StaticSparse operator or a 1-D values array, "
                f"got {type(source).__name__}"
            )
        values = array_input(source, 1)
        expected_len = self.nnz if self._input_nnz is None else self._input_nnz
        if int(values.shape[0]) != expected_len:
            raise ValueError(
                f"sparse values length mismatch: expected {expected_len} entries for the "
                f"closure pattern, got {int(values.shape[0])}"
            )

    def with_ordering(
        self,
        ordering: SparseOrdering | str,
        *,
        max_nnz: int | None = None,
    ) -> SparseFactorClosure:
        """Build a new immutable closure for the same sparsity pattern under ``ordering``."""
        resolved_max_nnz = self.max_nnz if max_nnz is None else static_size(max_nnz, "max_nnz")
        return _build_closure(
            self.shape,
            self.rows,
            self.cols,
            kind=self.kind,
            ordering=SparseOrdering(ordering),
            max_nnz=resolved_max_nnz,
            input_coalesce=self._input_coalesce,
            input_nnz=self._input_nnz,
            input_conjugate=self._input_conjugate,
        )

    def factor(
        self,
        source: StaticSparse | Array,
        *,
        limits: Limits | None = None,
    ) -> Factored:
        """Factor ``source`` numerically by reusing this closure's symbolic analysis."""
        self.validate(source)
        if isinstance(source, StaticSparse):
            snap_values = snapshot(source.values)
            op = assume(replace(source, values=snap_values), *self.properties)
            dtype = _resolve_working_dtype(snap_values, limits)
            raw_values = stored_values(op, dtype=dtype)
            reorder = _canonical_order(op)
            if reorder is not None:
                raw_values = k.gather(raw_values, _indices(reorder, raw_values))
            values = k.astype(raw_values, dtype=dtype)
        else:
            raw = snapshot(array_input(source, 1))
            dtype = _resolve_working_dtype(raw, limits)
            if self._input_coalesce is None and not self._input_conjugate:
                op = static_sparse(
                    raw,
                    self.rows,
                    self.cols,
                    self.shape,
                    *self.properties,
                    ordering=self.ordering,
                    max_nnz=self.max_nnz,
                )
                values = k.astype(raw, dtype=dtype)
            else:
                op = assume(
                    StaticSparse(
                        raw,
                        self.rows,
                        self.cols,
                        self.shape,
                        self._input_coalesce,
                        self.ordering,
                        self.max_nnz,
                        orientation="conjugate" if self._input_conjugate else "plain",
                    ),
                    *self.properties,
                )
                values = k.astype(stored_values(op, dtype=dtype), dtype=dtype)

        n = self.shape[0]
        rows_idx, ptr_idx, options = _elimination_indices(
            self.analysis.rows, self.analysis.column_ptr, values
        )
        _check_limits(
            limits,
            kind=self.kind,
            nnz=self.analysis.nnz,
            n=n,
            work=self._work,
            depth=self._depth,
            schedule=options.get("schedule"),
        )

        finite = k.all(k.isfinite(values))
        zero_status = k.zeros((), dtype=np.int32, like=values)
        code = k.where(finite, zero_status, int(Status.UNRESOLVED))

        if self.kind in ("cholesky", "ldlt"):
            padded, hermitian_holds = _check_hermitian_eager(
                values,
                finite,
                self._herm_lower_slots,
                self._herm_upper_slots,
                self._herm_diag_i_slots,
                self._herm_diag_j_slots,
                n,
                dtype,
            )
            code = k.maximum(code, k.where(hermitian_holds, 0, int(Status.VIOLATED)))
            initial = k.gather(padded, _indices(self._lower_slots, padded))
            empty = k.zeros((0,), dtype=dtype, like=values)
            entries, _, holds = _sparse_eliminate(
                initial,
                rows_idx,
                ptr_idx,
                empty,
                kind=self.kind,
                work=self._work,
                depth=self._depth,
                **options,
            )
            failure = int(Status.VIOLATED) if self.kind == "cholesky" else int(Status.UNRESOLVED)
            code = k.maximum(code, k.where(holds, 0, failure))
            code = k.astype(code, dtype=np.int32)
            masked_entries = k.where(k.eq(code, 0), entries, float("nan"))
            lower_factor = SparseTriangular(
                masked_entries,
                self.analysis.rows,
                self.analysis.cols,
                self.shape,
                unit=(self.kind == "ldlt"),
            )
            permutation = _sparse_permutation(self.row_permutation, values)
            basis = permutation.H @ lower_factor
            if self.kind == "cholesky":
                form: Operator = basis @ basis.H
                verified: tuple[tuple[str, Property], ...] = (
                    ("A", hermitian),
                    ("A", positive_definite),
                )
            else:
                pivots = k.real(
                    k.gather(masked_entries, _indices(self.analysis.column_ptr[:-1], values))
                )
                pivots = k.where(k.eq(code, 0), pivots, float("nan"))
                form = basis @ diag(pivots) @ basis.H
                verified = (("A", hermitian),)
        else:
            safe_values = k.where(k.isfinite(values), values, 0)
            padded = k.concatenate((safe_values, k.zeros((1,), dtype=dtype, like=safe_values)))
            lower_in = k.gather(padded, _indices(self._lower_slots, padded))
            upper_in = k.gather(padded, _indices(self._upper_slots, padded))
            lower_out, upper_out, valid = _sparse_eliminate(
                lower_in,
                rows_idx,
                ptr_idx,
                upper_in,
                kind="lu",
                work=self._work,
                depth=self._depth,
                **options,
            )
            code = k.maximum(code, k.where(valid, 0, int(Status.UNRESOLVED)))
            code = k.astype(code, dtype=np.int32)
            ok = k.eq(code, 0)
            lower_factor = SparseTriangular(
                k.where(ok, lower_out, float("nan")),
                self.analysis.rows,
                self.analysis.cols,
                self.shape,
                unit=True,
            )
            upper_factor = SparseTriangular(
                k.where(ok, upper_out, float("nan")),
                self.analysis.cols,
                self.analysis.rows,
                self.shape,
                lower=False,
            )
            p = _sparse_permutation(self.row_permutation, values)
            q = _sparse_permutation(self.col_permutation, values)
            form = p.H @ lower_factor @ upper_factor @ q
            verified = ()

        return Factored(op, form, code, verified=verified, properties=op.properties)

    def __call__(
        self,
        source: StaticSparse | Array,
        *,
        limits: Limits | None = None,
    ) -> Factored:
        return self.factor(source, limits=limits)


def _build_closure(
    shape: tuple[int, int],
    rows: tuple[int, ...],
    cols: tuple[int, ...],
    *,
    kind: FactorKind,
    ordering: SparseOrdering,
    max_nnz: int | None,
    input_coalesce: tuple[int, ...] | None = None,
    input_nnz: int | None = None,
    input_conjugate: bool = False,
) -> SparseFactorClosure:
    n = shape[0]
    if kind == "cholesky":
        analysis = _analyze(n, rows, cols, ordering, max_nnz)
        row_perm = col_perm = analysis.permutation
        props: frozenset[Property] = frozenset({hermitian, positive_definite})
    elif kind == "ldlt":
        placeholder = StaticSparse(
            np.zeros((len(rows),), dtype=np.float64),
            rows,
            cols,
            shape,
            None,
            ordering,
            max_nnz,
        )
        analysis = _ldlt_analysis(placeholder)
        row_perm = col_perm = analysis.permutation
        props = frozenset({hermitian})
    else:
        row_perm, col_perm, analysis = _lu_pattern(n, rows, cols, ordering, max_nnz)
        props = frozenset()

    sentinel = len(rows)
    if kind in ("cholesky", "ldlt"):
        inv = _inverse_order(row_perm)
        pattern_map = {(inv[i], inv[j]): p for p, (i, j) in enumerate(zip(rows, cols, strict=True))}
        lower_slots = tuple(
            pattern_map.get(pair, sentinel)
            for pair in zip(analysis.rows, analysis.cols, strict=True)
        )
        upper_slots: tuple[int, ...] = ()
        pairs = sorted({(max(i, j), min(i, j)) for i, j in pattern_map})
        herm_lower = tuple(pattern_map.get(p, sentinel) for p in pairs)
        herm_upper = tuple(pattern_map.get((p[1], p[0]), sentinel) for p in pairs)
        herm_diag_i = tuple(pattern_map.get((p[0], p[0]), sentinel) for p in pairs)
        herm_diag_j = tuple(pattern_map.get((p[1], p[1]), sentinel) for p in pairs)
    else:
        row_inv = _inverse_order(row_perm)
        col_inv = _inverse_order(col_perm)
        positions = {
            (row_inv[i], col_inv[j]): p for p, (i, j) in enumerate(zip(rows, cols, strict=True))
        }
        lower_slots = tuple(
            positions.get(pair, sentinel) for pair in zip(analysis.rows, analysis.cols, strict=True)
        )
        upper_slots = tuple(
            positions.get(pair, sentinel) for pair in zip(analysis.cols, analysis.rows, strict=True)
        )
        herm_lower = ()
        herm_upper = ()
        herm_diag_i = ()
        herm_diag_j = ()

    ptr = analysis.column_ptr
    work = _elimination_work(ptr)
    depth = max((b - a for a, b in zip(ptr, ptr[1:])), default=0).bit_length()
    assumptions = SparsePatternAssumptions(
        shape=shape,
        rows=rows,
        cols=cols,
        ordering=ordering,
        kind=kind,
        max_nnz=max_nnz,
        permutation=row_perm,
        row_permutation=row_perm,
        col_permutation=col_perm,
        parent=analysis.parent,
        factor_nnz=analysis.nnz,
        properties=props,
    )
    return SparseFactorClosure(
        assumptions=assumptions,
        analysis=analysis,
        _lower_slots=lower_slots,
        _upper_slots=upper_slots,
        _herm_lower_slots=herm_lower,
        _herm_upper_slots=herm_upper,
        _herm_diag_i_slots=herm_diag_i,
        _herm_diag_j_slots=herm_diag_j,
        _work=work,
        _depth=depth,
        _input_coalesce=input_coalesce,
        _input_nnz=len(rows) if input_nnz is None else input_nnz,
        _input_conjugate=input_conjugate,
    )


def sparse_factor_closure(
    a: StaticSparse,
    *,
    kind: Literal["auto", "cholesky", "ldlt", "lu"] = "auto",
    ordering: SparseOrdering | str | None = None,
    max_nnz: int | None = None,
) -> SparseFactorClosure:
    """Analyze a square static sparse pattern once and return a reusable numeric factor closure.

    Symbolic ordering, elimination tree and filled factor coordinates are computed
    once and stored immutably on the returned ``SparseFactorClosure``. Numeric
    values of ``a`` are not retained or reused. Call ``closure.factor(matrix)`` or
    ``closure.factor(values)`` to factor new values on the same pattern without
    repeating symbolic analysis.

    Args:
        a: A square ``StaticSparse`` template describing the fixed sparsity pattern.
        kind: Factorization kind: ``"auto"`` (selects Cholesky for positive-definite,
            LDLᴴ for Hermitian, LU otherwise), ``"cholesky"``, ``"ldlt"``, or ``"lu"``.
        ordering: Optional fill-reducing ordering overriding ``a.ordering``.
        max_nnz: Optional factor fill limit overriding ``a.max_nnz``.

    Returns:
        An immutable ``SparseFactorClosure`` exposing its symbolic assumptions.
    """
    if not isinstance(a, StaticSparse):
        raise TypeError(
            "sparse_factor_closure expects a StaticSparse operator, "
            f"got {type(a).__name__}. Build one with stx.sparsity.static_sparse(...)."
        )
    if a.shape[0] != a.shape[1]:
        raise Unsupported("sparse direct factorization requires a square matrix")
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind must be one of {_VALID_KINDS}, got {kind!r}")
    resolved_kind: FactorKind
    if kind == "auto":
        if positive_definite in a.properties:
            resolved_kind = "cholesky"
        elif hermitian in a.properties:
            resolved_kind = "ldlt"
        else:
            resolved_kind = "lu"
    else:
        resolved_kind = kind
    resolved_ordering = a.ordering if ordering is None else SparseOrdering(ordering)
    resolved_max_nnz = a.max_nnz if max_nnz is None else static_size(max_nnz, "max_nnz")
    canon_rows, canon_cols = _canonical_coordinates(a)
    raw_to_stored = a.coalesce if a.coalesce is not None else tuple(range(len(a.rows)))
    reorder = _canonical_order(a)
    if reorder is not None:
        stored_to_canon = _inverse_order(reorder)
        raw_to_canon = tuple(stored_to_canon[q] for q in raw_to_stored)
    else:
        raw_to_canon = raw_to_stored
    input_coalesce = None if raw_to_canon == tuple(range(len(canon_rows))) else raw_to_canon
    return _build_closure(
        (int(a.shape[0]), int(a.shape[1])),
        canon_rows,
        canon_cols,
        kind=resolved_kind,
        ordering=resolved_ordering,
        max_nnz=resolved_max_nnz,
        input_coalesce=input_coalesce,
        input_nnz=len(raw_to_canon),
        input_conjugate=a.orientation in ("adjoint", "conjugate"),
    )
