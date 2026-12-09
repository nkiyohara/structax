"""Build, plan and execute query trees."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from math import prod
from pathlib import Path
from typing import Any, Literal, overload

from ..algebra import OpenHypergraph
from ..answers import Result
from ..answers import unwrap as unwrap_results
from ..backends import by_name, storage_backend
from ..errors import PlanningError, Unsupported
from ..kernels.cost import Cost
from ..limits import Limits
from ..operators import Dense, Operator
from ..planner import report
from ..planner.autotune import tune_plan
from ..planner.goals import require_query
from ..planner.structure import (
    Batch,
    batch_queries,
    split,
)
from ..queries import Query, matrix
from ..rules import Rules
from ..serialization.plans import load_or_save_plan, plan_cache_key
from ._display import _batch_cost
from ._types import _K, _Q, Results, _QueryRoot, _Tree
from .calibrate import calibrate_target
from .plan import Plan, _compile, _named_paths
from .registry import default_rules
from .relational import RelationalPlan, contains_contraction, named_sizes, relational_plan


def batch(function: Callable, *arrays: Any, ndims: int | tuple[int, ...] = 1) -> Batch:
    """Independent queries over broadcastable leading shapes of parameter and RHS arrays.

    ``function`` builds a query tree from shape-only input slices, once per call.
    It may arrange those slices into operators and queries, but may not do array
    arithmetic; preprocess arrays before calling ``batch``. ``ndims`` gives the
    number of leading batch axes per argument; zero means shared. Remaining axes
    retain their usual meaning, including the ``(n, k)`` multi-RHS convention.
    The result works with ``plan`` and ``compute`` and is not a direct sum.

    JAX maps whole programs natively. PyTorch maps primal and reverse programs,
    warning before scalar fallback for missing batching rules; forward mode always
    uses warned scalar execution. NumPy lifts supported kernels and otherwise
    executes scalar slices. Checks and diagnostics stay local to each element.
    Mapping is not chunked, and shared coefficients are factored per element.
    ``cost`` and ``explain`` aggregate the scalar plan's work over the batch;
    they do not choose a different algorithm or promise a speedup for batching.
    """
    return batch_queries(function, arrays, ndims)


@overload
def compute(
    queries: Query | OpenHypergraph,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
) -> Result[Any]: ...


@overload
def compute(
    queries: tuple[Query, Query],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
) -> tuple[Result[Any], Result[Any]]: ...


@overload
def compute(
    queries: tuple[Query, Query, Query],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
) -> tuple[Result[Any], Result[Any], Result[Any]]: ...


@overload
def compute(
    queries: tuple[Query, Query, Query, Query],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
) -> tuple[Result[Any], Result[Any], Result[Any], Result[Any]]: ...


@overload
def compute(
    queries: tuple[Query, ...],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
) -> tuple[Result[Any], ...]: ...


@overload
def compute(
    queries: list[_Q],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
) -> list[Result[Any]]: ...


@overload
def compute(
    queries: Mapping[_K, Query],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
) -> dict[_K, Result[Any]]: ...


@overload
def compute(
    queries: _QueryRoot[_Tree],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
) -> Results: ...


def compute(
    queries: _QueryRoot[_Tree],
    *,
    rules: Rules = default_rules,
    limits: Limits = Limits(),
    check: bool = True,
) -> Results:
    """Answer the queries together, sharing every factorization they have in common.

    The plan depends only on the structure of the queries and is cached, so calling
    this inside a compiled or differentiated function plans once.

    `check=False` skips the independent residual check on solves. Numerical kernels
    still report their own status, including iteration stopping tests.

    Raises `PlanningError` when no plan exists, before any numerical work.
    """
    return plan(queries, rules=rules, limits=limits, check=check)(queries)


def unwrap(results: Any, *, mode: Literal["auto", "raise", "checkify", "assert"] = "auto") -> Any:
    """Recursively check and unwrap Results inside values and PyTree containers."""
    return unwrap_results(results, mode=mode)


def plan(
    queries: _QueryRoot[_Tree],
    *,
    rules: Rules = default_rules,
    limits: Limits = Limits(),
    check: bool = True,
    names: Mapping[Any, str] | Sequence[tuple[Any, str]] = (),
    tune: bool = False,
    tune_candidates: int = 5,
    tune_repeats: int = 5,
    cache: str | Path | None = None,
) -> "Plan":
    """Plan statically, or explicitly measure feasible policies with ``tune=True``.

    Tuning uses concrete arrays on their current backend/device, excludes warmup,
    and chooses the smallest synchronized median execution time. It never changes
    global settings or the static plan cache. Tune outside JAX transformations;
    the returned plan can subsequently be closed over by ``jax.jit``.
    When ``cache`` is a directory path, static plans are persisted as versioned JSON.
    """
    if not isinstance(tune, bool):
        raise TypeError("tune must be a bool")
    if isinstance(queries, Batch) and tune:
        raise ValueError("Tune a scalar query before mapping its plan over a batch")
    if contains_contraction(queries):
        if tune or cache is not None:
            raise Unsupported("Relational plans support static in-memory planning")
        structure, _ = split(queries)
        return relational_plan(
            structure, rules, limits, check, by_name(structure.backend).default_dtype
        )
    if not isinstance(queries, (Batch, Mapping, tuple, list)):
        require_query(queries)
    structure, arrays = split(queries)

    def checked(planned):
        if isinstance(queries, Batch):
            planned._check_batch_work(prod(queries.shape))
        return planned

    try:
        if not tune:
            if cache is not None:
                key = plan_cache_key(structure, limits, check, rules)
                return checked(
                    load_or_save_plan(
                        cache,
                        key,
                        lambda: _compile(
                            structure,
                            rules,
                            limits,
                            check,
                            by_name(structure.backend).default_dtype,
                        ),
                        rules=rules,
                    )
                )
            return checked(
                _compile(structure, rules, limits, check, by_name(structure.backend).default_dtype)
            )
        return tune_plan(
            structure,
            arrays,
            rules,
            limits,
            check,
            tune_candidates=tune_candidates,
            tune_repeats=tune_repeats,
            compile_plan=_compile.__wrapped__,
            calibrate_target=calibrate_target,
        )
    except PlanningError as error:
        if names and (graph := getattr(error, "_graph", None)) is not None:
            raise report.named_error(graph, error, _named_paths(graph, arrays, names)) from None
        raise


def to_dense(a: Operator, *, rules: Rules = default_rules, limits: Limits | None = None) -> Any:
    """Return the checked matrix of an operator, forming it through its shorter side.

    With no limits, allow up to 1,000,000 formed entries (8 MB in float64).
    An explicit `limits` is honored unchanged; raise `Limits(form=...)` for larger arrays.
    A stored dense array retains its native backend and precision unless a backend
    was selected. Under JAX transformations a failed status raises on execution.
    Use `compute(matrix(a))` to work with the status as an array.
    """
    with storage_backend(a.matrix if isinstance(a, Dense) else None):
        return compute(
            matrix(a), rules=rules, limits=Limits(form=1_000_000) if limits is None else limits
        ).unwrap()


def explain(
    queries: _QueryRoot[_Tree],
    *,
    names: Mapping[Any, str] | Sequence[tuple[Any, str]] = (),
    brief: bool = False,
    derivative: Literal["reverse", "forward"] | None = None,
    rules: Rules = default_rules,
    limits: Limits = Limits(),
    check: bool = True,
) -> str:
    """Explain the plan with optional names for operators and right-hand sides.

    `derivative` compiles reverse or forward derivative IR without numerical execution.
    """
    planned = plan(queries, names=names, rules=rules, limits=limits, check=check)
    if isinstance(planned, RelationalPlan):
        text = planned.explain(brief=brief, derivative=derivative)
        if names:
            labels = named_sizes(queries, names)
            text += "\n" + ", ".join(f"{name} = {size}" for name, size in labels.items())
        return text
    if isinstance(queries, Batch):
        paths = _named_paths(planned.assembled.graph, queries.arrays, names) if names else None
        text = planned._explain(paths, brief=True, derivative=derivative)
        if not brief:
            text += "\n" + str(
                _batch_cost(
                    planned.cost(paths=paths, derivative=derivative),
                    queries.shape,
                    queries.structure.backend,
                )
            )
        return f"Leading batch shape {queries.shape}; one shared scalar plan\n{text}"
    if not names:
        return planned.explain(brief=brief, derivative=derivative)
    paths = _named_paths(planned.assembled.graph, split(queries)[1], names)
    return planned._explain(paths, brief=brief, derivative=derivative)


def cost(
    queries: _QueryRoot[_Tree],
    *,
    names: Mapping[Any, str] | Sequence[tuple[Any, str]] = (),
    derivative: Literal["reverse", "forward"] | None = None,
    rules: Rules = default_rules,
    limits: Limits = Limits(),
    check: bool = True,
) -> Cost:
    """Report cost with named operator sizes and optional right-hand-side labels.

    Pass pairs, as in `[(A, "m"), (b, "b")]`, when a right-hand side is unhashable.
    `derivative` includes primal and derivative stages, compiled without execution.
    Reverse work uses the same three-times AD estimate as forward directional regions.
    """
    planned = plan(queries, names=names, rules=rules, limits=limits, check=check)
    if isinstance(planned, RelationalPlan):
        result = planned.cost(derivative=derivative)
        return replace(result, sizes=named_sizes(queries, names)) if names else result
    paths = _named_paths(planned.assembled.graph, split(queries)[1], names) if names else None
    result = planned.cost(paths=paths, derivative=derivative)
    return (
        _batch_cost(result, queries.shape, queries.structure.backend)
        if isinstance(queries, Batch)
        else result
    )


__all__ = ["batch", "compute", "plan", "unwrap", "to_dense", "explain", "cost", "default_rules"]
