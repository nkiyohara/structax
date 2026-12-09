"""Build, plan and execute query trees."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial, update_wrapper
from math import prod
from pathlib import Path
from typing import Any, Generic, Literal, ParamSpec, overload

from ..algebra import TensorNetwork
from ..backends import by_name, storage_backend
from ..errors import PlanningError
from ..kernels.cost import Cost
from ..limits import Limits
from ..operators import Dense, Operator
from ..planner import report
from ..planner.autotune import tune_plan
from ..planner.goals import require_query
from ..planner.structure import (
    Batch,
    batch_queries,
    separate_inputs,
)
from ..queries import Query, matrix
from ..result import Result
from ..result import unwrap as unwrap_results
from ..rules import Rules
from ..serialization.plans import load_or_save_plan, plan_cache_key
from ._batch_cost import _batch_cost
from ._types import _K, _Q, Results, _QueryRoot, _Tree
from .calibrate import calibrate_target
from .network_plan import (
    _compile_network_plan,
    _NetworkPlan,
    contains_network,
    named_sizes,
    tune_network_plan,
)
from .plans import Plan, _compile_rule_plan, _named_paths
from .registry import default_rules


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


_P = ParamSpec("_P")


class ComputedFunction(Generic[_P]):
    """A query builder with cached execution and plan inspection."""

    def __init__(
        self,
        function: Callable[_P, Any],
        rules: Rules,
        limits: Limits,
        check: bool,
        return_result: bool,
    ):
        update_wrapper(self, function, updated=())
        self.queries = function
        self._options: dict[str, Any] = dict(rules=rules, limits=limits, check=check)
        self._return_result = return_result

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        return type(self)(
            self.queries.__get__(instance, owner),
            return_result=self._return_result,
            **self._options,
        )

    def __call__(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Any:
        queries = self.queries(*args, **kwargs)
        return _execute(queries, return_result=self._return_result, **self._options)

    def result(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Results:
        """Execute and return the results with their status and diagnostics."""
        queries = self.queries(*args, **kwargs)
        return _execute(queries, return_result=True, **self._options)

    def plan(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Plan:
        return plan(self.queries(*args, **kwargs), **self._options)

    def explain(self, /, *args: _P.args, **kwargs: _P.kwargs) -> str:
        return explain(self.queries(*args, **kwargs), **self._options)

    def cost(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Cost:
        return cost(self.queries(*args, **kwargs), **self._options)


@overload
def compute(
    queries: Query | TensorNetwork,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
    return_result: Literal[True],
) -> Result[Any]: ...


@overload
def compute(
    queries: tuple[Query, Query],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
    return_result: Literal[True],
) -> tuple[Result[Any], Result[Any]]: ...


@overload
def compute(
    queries: tuple[Query, Query, Query],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
    return_result: Literal[True],
) -> tuple[Result[Any], Result[Any], Result[Any]]: ...


@overload
def compute(
    queries: tuple[Query, Query, Query, Query],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
    return_result: Literal[True],
) -> tuple[Result[Any], Result[Any], Result[Any], Result[Any]]: ...


@overload
def compute(
    queries: tuple[Query, ...],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
    return_result: Literal[True],
) -> tuple[Result[Any], ...]: ...


@overload
def compute(
    queries: list[_Q],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
    return_result: Literal[True],
) -> list[Result[Any]]: ...


@overload
def compute(
    queries: Mapping[_K, Query],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
    return_result: Literal[True],
) -> dict[_K, Result[Any]]: ...


@overload
def compute(
    queries: _QueryRoot[_Tree],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
    return_result: Literal[True],
) -> Results: ...


@overload
def compute(
    queries: _QueryRoot[_Tree],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
    return_result: bool = ...,
) -> Any: ...


@overload
def compute(
    queries: Callable[_P, _QueryRoot],
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    check: bool = ...,
    return_result: bool = ...,
) -> ComputedFunction[_P]: ...


@overload
def compute(
    *, rules: Rules = ..., limits: Limits = ..., check: bool = ..., return_result: bool = ...
) -> Callable[[Callable[_P, _QueryRoot]], ComputedFunction[_P]]: ...


def compute(
    queries=...,
    *,
    rules: Rules = default_rules,
    limits: Limits = Limits(),
    check: bool = True,
    return_result: bool = False,
) -> Any:
    """Execute a query tree or decorate a function that builds one.

    Return backend-native values by default. Inexact failed answers contain NaN
    in eager and compiled execution. Failed exact integer and Boolean values
    raise NumericalError in eager mode and use the backend status assertion
    under transformations. Pass `return_result=True` to keep each
    answer's status and diagnostics, or call a decorated function's `.result()`.

        @stx.compute
        def gp_terms(K, y):
            return stx.solve(K, y), stx.logdet(K)

        solution, logdet = gp_terms(K, y)

    The builder is available as `gp_terms.queries`. Its `.plan`, `.explain` and
    `.cost` methods take the same arguments. Configure execution on the decorator,
    for example with `@stx.compute(limits=stx.Limits(form=0))`.

    A plan shares factorizations across the tree and is cached by structure.
    `check=False` skips the independent residual check on solves. Numerical
    kernels still report their own status, including iteration stopping tests.
    An unplannable query raises `PlanningError` before any numerical work.
    """
    if queries is ...:
        return partial(
            ComputedFunction, rules=rules, limits=limits, check=check, return_result=return_result
        )
    if callable(queries) and not isinstance(
        queries, (Operator, Query, Batch, Mapping, tuple, list)
    ):
        return ComputedFunction(queries, rules, limits, check, return_result)
    return _execute(queries, rules=rules, limits=limits, check=check, return_result=return_result)


def _execute(queries, *, rules, limits, check, return_result):
    return plan(queries, rules=rules, limits=limits, check=check)(
        queries, return_result=return_result
    )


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
    network = contains_network(queries.layout.tree if isinstance(queries, Batch) else queries)
    if not network and not isinstance(queries, (Batch, Mapping, tuple, list)):
        require_query(queries)
    compile_plan = _compile_network_plan if network else _compile_rule_plan
    structure, arrays = separate_inputs(queries)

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
                        lambda: compile_plan(
                            structure,
                            rules,
                            limits,
                            check,
                            by_name(structure.backend).default_dtype,
                        ),
                        rules=rules,
                    )
                )
            return checked(_static_plan(compile_plan, structure, rules, limits, check))
        if network:
            return tune_network_plan(
                structure,
                arrays,
                rules,
                limits,
                check,
                tune_candidates=tune_candidates,
                tune_repeats=tune_repeats,
            )
        return tune_plan(
            structure,
            arrays,
            rules,
            limits,
            check,
            tune_candidates=tune_candidates,
            tune_repeats=tune_repeats,
            make_runner=_compile_rule_plan.__wrapped__,
            calibrate_target=calibrate_target,
        )
    except PlanningError as error:
        if names and (graph := getattr(error, "_graph", None)) is not None:
            raise report.named_error(graph, error, _named_paths(graph, arrays, names)) from None
        raise


def _static_plan(make_runner, structure, rules, limits, check):
    dtype = by_name(structure.backend).default_dtype
    if structure.backend == "torch":
        from ._torch import plan_outside_dynamo

        return plan_outside_dynamo(make_runner, structure, rules, limits, check, dtype)
    return make_runner(structure, rules, limits, check, dtype)


def to_dense(a: Operator, *, rules: Rules = default_rules, limits: Limits | None = None) -> Any:
    """Return the checked matrix of an operator, forming it through its shorter side.

    With no limits, allow up to 1,000,000 formed entries (8 MB in float64).
    An explicit `limits` is honored unchanged; raise `Limits(form=...)` for larger arrays.
    A stored dense array retains its native backend and precision unless a backend
    was selected. Under JAX transformations a failed status raises on execution.
    Use `compute(matrix(a), return_result=True)` to work with the status as an array.
    """
    with storage_backend(a.matrix if isinstance(a, Dense) else None):
        return compute(
            matrix(a),
            rules=rules,
            limits=Limits(form=1_000_000) if limits is None else limits,
            return_result=True,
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
    if isinstance(planned, _NetworkPlan):
        text = planned.explain(brief=brief or isinstance(queries, Batch), derivative=derivative)
        if isinstance(queries, Batch):
            text = f"Leading batch shape {queries.shape}; one shared scalar plan\n{text}"
            if not brief:
                text += "\n" + str(
                    _batch_cost(planned.cost(), queries.shape, queries.layout.backend)
                )
        if names:
            labels = named_sizes(queries, names)
            text += "\n" + ", ".join(f"{name} = {size}" for name, size in labels.items())
        return text
    if isinstance(queries, Batch):
        paths = _named_paths(planned._assembled.graph, queries.arrays, names) if names else None
        text = planned._explain(paths, brief=True, derivative=derivative)
        if not brief:
            text += "\n" + str(
                _batch_cost(
                    planned.cost(paths=paths, derivative=derivative),
                    queries.shape,
                    queries.layout.backend,
                )
            )
        return f"Leading batch shape {queries.shape}; one shared scalar plan\n{text}"
    if not names:
        return planned.explain(brief=brief, derivative=derivative)
    paths = _named_paths(planned._assembled.graph, separate_inputs(queries)[1], names)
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
    if isinstance(planned, _NetworkPlan):
        result = planned.cost(derivative=derivative)
        if names:
            result = replace(result, sizes=named_sizes(queries, names))
        return (
            _batch_cost(result, queries.shape, queries.layout.backend)
            if isinstance(queries, Batch)
            else result
        )
    paths = (
        _named_paths(planned._assembled.graph, separate_inputs(queries)[1], names)
        if names
        else None
    )
    result = planned.cost(paths=paths, derivative=derivative)
    return (
        _batch_cost(result, queries.shape, queries.layout.backend)
        if isinstance(queries, Batch)
        else result
    )


__all__ = ["batch", "compute", "plan", "unwrap", "to_dense", "explain", "cost", "default_rules"]
