"""Build, plan and execute query trees."""

import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from inspect import signature
from math import prod
from pathlib import Path
from types import FunctionType
from typing import Any, Generic, Literal, ParamSpec, overload

from ..algebra import TensorNetwork
from ..backends import by_name, storage_backend
from ..errors import PlanningError
from ..ir import Diagram
from ..kernels.cost import Cost
from ..limits import Limits
from ..operators import Dense, Operator
from ..planner import report
from ..planner.autotune import tune_plan
from ..planner.structure import (
    Batch,
    batch_queries,
    separate_inputs,
)
from ..queries import Query, dense_entries
from ..result import Result, values
from ..rules import Rules
from ..serialization.plans import load_or_save_plan, plan_cache_key
from ._batch_cost import _batch_cost
from ._types import _K, _Q, ResultTree, _QueryRoot, _Tree
from .calibrate import calibrate_hardware
from .network_plan import (
    _compile_network_plan,
    _map_roots,
    _NetworkPlan,
    contains_network,
    named_sizes,
    tune_network_plan,
)
from .plans import Plan, _compile_rule_plan, _named_paths
from .registry import default_rules


def batch(function: Callable, /, *arrays: Any, ndims: int | tuple[int, ...] = 1) -> Batch:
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


@dataclass(frozen=True, eq=False, init=False)
class _ComputePolicy(Generic[_P]):
    """A query builder with a reusable execution policy."""

    build_queries: Callable[_P, Any]
    errors: Literal["nan", "raise"]
    verify_residuals: bool
    rules: Rules
    limits: Limits

    def __init__(self, function, *, errors, verify_residuals, rules, limits):
        for name, value in (
            ("build_queries", function),
            ("errors", errors),
            ("verify_residuals", verify_residuals),
            ("rules", rules),
            ("limits", limits),
        ):
            object.__setattr__(self, name, value)
        for name in ("__name__", "__qualname__", "__module__", "__doc__", "__annotations__"):
            if hasattr(function, name):
                object.__setattr__(self, name, getattr(function, name))
        object.__setattr__(self, "__wrapped__", function)

    def __repr__(self):
        return f"<compute function {self.__name__}{signature(self.build_queries)}>"

    def _call_method(self, instance, /, *args, **kwargs):
        from ._torch import compiled_compute, prepare_compute

        prepare_compute(self)
        return compiled_compute(self, args, kwargs, instance)

    def _execute(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Any:
        compiler = sys.modules.get("torch.compiler")
        if compiler is not None and compiler.is_compiling():
            from ._torch import compiled_compute, prepare_compute

            if hasattr(self, "_unbound"):
                return self._unbound._call_method(self.build_queries.__self__, *args, **kwargs)
            prepare_compute(self)
            return compiled_compute(self, args, kwargs)
        return values(self.results(*args, **kwargs), errors=self.errors)

    def results(self, /, *args: _P.args, **kwargs: _P.kwargs) -> ResultTree:
        return self._query_results(self.build_queries(*args, **kwargs))

    def _query_results(self, query):
        return results(
            query,
            verify_residuals=self.verify_residuals,
            rules=self.rules,
            limits=self.limits,
        )

    def plan(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Plan:
        return plan(
            self.build_queries(*args, **kwargs),
            verify_residuals=self.verify_residuals,
            rules=self.rules,
            limits=self.limits,
        )

    def explain(self, /, *args: _P.args, **kwargs: _P.kwargs) -> str:
        return explain(
            self.build_queries(*args, **kwargs),
            verify_residuals=self.verify_residuals,
            rules=self.rules,
            limits=self.limits,
        )

    def cost(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Cost:
        return cost(
            self.build_queries(*args, **kwargs),
            verify_residuals=self.verify_residuals,
            rules=self.rules,
            limits=self.limits,
        )

    def diagram(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Diagram:
        """Draw the builder's plan, naming input slots from its arguments."""
        sig = signature(self.build_queries)
        # Older callers supplied input_names to the renderer. A builder that
        # accepts that keyword always gets it.
        if "input_names" in kwargs:
            try:
                sig.bind(*args, **kwargs)
            except TypeError:
                labels = kwargs.pop("input_names")
                return self.plan(*args, **kwargs).diagram(input_names=labels)
        query = self.build_queries(*args, **kwargs)
        planned = plan(
            query, verify_residuals=self.verify_residuals, rules=self.rules, limits=self.limits
        )
        labels = {id(v): k for k, v in sig.bind(*args, **kwargs).arguments.items()}
        slots = separate_inputs(query)[1]
        names = [labels[id(v)] for v in slots] if all(id(v) in labels for v in slots) else None
        return planned.diagram(input_names=names)


class _ComputeMethod:
    def __init__(self, computed):
        self.computed = computed
        self.policy = computed._policy

    def __get__(self, instance, owner=None):
        if instance is None:
            return self.computed
        compiler = sys.modules.get("torch.compiler")
        if compiler is not None and compiler.is_compiling():
            return partial(self.policy._call_method, instance)
        cache = getattr(instance, "__dict__", None)
        key = f"_structax_bound_{id(self)}"
        if cache is not None and key in cache:
            return cache[key]
        bound = ComputeFunction(
            self.computed.build_queries.__get__(instance, owner),
            errors=self.computed.errors,
            verify_residuals=self.computed.verify_residuals,
            rules=self.computed.rules,
            limits=self.computed.limits,
        )
        object.__setattr__(bound._policy, "_unbound", self.computed._policy)
        if cache is not None:
            cache[key] = bound
        return bound


@dataclass(frozen=True, eq=False, init=False, repr=False)
class ComputeFunction(partial, _ComputePolicy[_P]):
    """A function descriptor exposing the builder's execution and inspection methods."""

    def __new__(cls, function, **options):
        policy = _ComputePolicy(function, **options)

        def entry(*args, **kwargs):
            return policy._execute(*args, **kwargs)

        entry.__code__ = entry.__code__.replace()
        self = partial.__new__(cls, entry)
        object.__setattr__(self, "_policy", policy)
        self.__dict__.update(policy.__dict__)
        for name in ("__code__", "__closure__", "__globals__", "__defaults__", "__kwdefaults__"):
            object.__setattr__(self, name, getattr(entry, name))
        return self

    def __init__(self, function, **options):
        pass

    def __repr__(self):
        return _ComputePolicy.__repr__(self)

    def __set_name__(self, owner, name):
        setattr(owner, name, _ComputeMethod(self))

    @property
    def __class__(self):
        # Like a function proxy, expose the concrete entry to inspect and Dynamo.
        return FunctionType


@overload
def compute(
    queries: _QueryRoot[_Tree],
    /,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    verify_residuals: bool = ...,
    errors: Literal["nan", "raise"] = ...,
) -> Any: ...


@overload
def compute(
    queries: Callable[_P, _QueryRoot],
    /,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    verify_residuals: bool = ...,
    errors: Literal["nan", "raise"] = ...,
) -> ComputeFunction[_P]: ...


@overload
def compute(
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    verify_residuals: bool = ...,
    errors: Literal["nan", "raise"] = ...,
) -> Callable[[Callable[_P, _QueryRoot]], ComputeFunction[_P]]: ...


def compute(
    queries=...,
    /,
    *,
    errors: Literal["nan", "raise"] = "nan",
    verify_residuals: bool = True,
    rules: Rules = default_rules,
    limits: Limits = Limits(),
):
    """Execute queries, or decorate a function that builds them."""
    if errors not in ("nan", "raise"):
        raise ValueError('errors must be "nan" or "raise"')
    if queries is ... or _is_builder(queries):
        decorate = partial(
            ComputeFunction,
            errors=errors,
            verify_residuals=verify_residuals,
            rules=rules,
            limits=limits,
        )
        return decorate if queries is ... else decorate(queries)
    return values(
        results(queries, verify_residuals=verify_residuals, rules=rules, limits=limits),
        errors=errors,
    )


def _is_builder(queries):
    return callable(queries) and not isinstance(
        queries, (Operator, Query, Batch, Mapping, tuple, list)
    )


@overload
def results(
    queries: Query | TensorNetwork,
    /,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    verify_residuals: bool = ...,
) -> Result[Any]: ...


@overload
def results(
    queries: tuple[Query, Query],
    /,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    verify_residuals: bool = ...,
) -> tuple[Result[Any], Result[Any]]: ...


@overload
def results(
    queries: tuple[Query, Query, Query],
    /,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    verify_residuals: bool = ...,
) -> tuple[Result[Any], Result[Any], Result[Any]]: ...


@overload
def results(
    queries: tuple[Query, Query, Query, Query],
    /,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    verify_residuals: bool = ...,
) -> tuple[Result[Any], Result[Any], Result[Any], Result[Any]]: ...


@overload
def results(
    queries: tuple[Query, ...],
    /,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    verify_residuals: bool = ...,
) -> tuple[Result[Any], ...]: ...


@overload
def results(
    queries: list[_Q],
    /,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    verify_residuals: bool = ...,
) -> list[Result[Any]]: ...


@overload
def results(
    queries: Mapping[_K, Query],
    /,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    verify_residuals: bool = ...,
) -> dict[_K, Result[Any]]: ...


@overload
def results(
    queries: _QueryRoot[_Tree],
    /,
    *,
    rules: Rules = ...,
    limits: Limits = ...,
    verify_residuals: bool = ...,
) -> ResultTree: ...


def results(
    queries,
    /,
    *,
    verify_residuals: bool = True,
    rules: Rules = default_rules,
    limits: Limits = Limits(),
) -> ResultTree:
    """Execute a query tree and retain each answer's status and diagnostics."""
    if _is_builder(queries):
        raise TypeError("decorate with @stx.compute and call fn.results(...)")
    return plan(queries, verify_residuals=verify_residuals, rules=rules, limits=limits).results(
        queries
    )


def plan(
    queries: _QueryRoot[_Tree],
    /,
    *,
    verify_residuals: bool = True,
    rules: Rules = default_rules,
    limits: Limits = Limits(),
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
    tree = queries.layout.tree if isinstance(queries, Batch) else queries
    roots = []
    _map_roots(tree, roots.append)
    network = any(map(contains_network, roots))
    compile_plan = _compile_network_plan if network else _compile_rule_plan
    structure, arrays = separate_inputs(queries)

    def checked(planned):
        if isinstance(queries, Batch):
            planned._check_batch_work(prod(queries.shape))
        return planned

    try:
        if not tune:
            if cache is not None:
                key = plan_cache_key(structure, limits, verify_residuals, rules)
                return checked(
                    load_or_save_plan(
                        cache,
                        key,
                        lambda: compile_plan(
                            structure,
                            rules,
                            limits,
                            verify_residuals,
                            by_name(structure.backend).default_dtype,
                        ),
                        rules=rules,
                    )
                )
            return checked(_static_plan(compile_plan, structure, rules, limits, verify_residuals))
        if network:
            return tune_network_plan(
                structure,
                arrays,
                rules,
                limits,
                verify_residuals,
                tune_candidates=tune_candidates,
                tune_repeats=tune_repeats,
            )
        return tune_plan(
            structure,
            arrays,
            rules,
            limits,
            verify_residuals,
            tune_candidates=tune_candidates,
            tune_repeats=tune_repeats,
            make_runner=_compile_rule_plan.__wrapped__,
            calibrate_hardware=calibrate_hardware,
        )
    except PlanningError as error:
        if names and (graph := getattr(error, "_graph", None)) is not None:
            raise report.named_error(graph, error, _named_paths(graph, arrays, names)) from None
        raise


def _static_plan(make_runner, structure, rules, limits, verify_residuals):
    dtype = by_name(structure.backend).default_dtype
    if structure.backend == "torch":
        from ._torch import plan_outside_dynamo

        return plan_outside_dynamo(make_runner, structure, rules, limits, verify_residuals, dtype)
    return make_runner(structure, rules, limits, verify_residuals, dtype)


def to_dense(a: Operator, /, *, rules: Rules = default_rules, limits: Limits | None = None) -> Any:
    """Return the checked matrix of an operator, forming it through its shorter side.

    With no limits, allow up to 1,000,000 formed entries (8 MB in float64).
    To allow larger arrays, pass an explicit `Limits(max_dense_entries=...)`.
    A stored dense array retains its native backend and precision unless a backend
    was selected. Under JAX transformations a failed status raises on execution.
    Use `results(dense_entries(a))` to work with the status as an array.
    """
    with storage_backend(a.matrix if isinstance(a, Dense) else None):
        return compute(
            dense_entries(a),
            rules=rules,
            limits=Limits(max_dense_entries=1_000_000) if limits is None else limits,
            errors="raise",
        )


def explain(
    queries: _QueryRoot[_Tree],
    /,
    *,
    names: Mapping[Any, str] | Sequence[tuple[Any, str]] = (),
    brief: bool = False,
    derivative: Literal["reverse", "forward"] | None = None,
    verify_residuals: bool = True,
    rules: Rules = default_rules,
    limits: Limits = Limits(),
) -> str:
    """Explain the plan with optional names for operators and right-hand sides.

    `derivative` compiles reverse or forward derivative IR without numerical execution.
    """
    planned = plan(
        queries, names=names, rules=rules, limits=limits, verify_residuals=verify_residuals
    )
    if isinstance(planned, _NetworkPlan):
        text = planned.explain(brief=brief or isinstance(queries, Batch), derivative=derivative)
        if isinstance(queries, Batch):
            text = f"Leading batch shape {queries.shape}; one shared scalar plan\n{text}"
            if not brief:
                text += "\n" + str(
                    _batch_cost(
                        planned.cost(derivative=derivative), queries.shape, queries.layout.backend
                    )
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
                    planned._cost(paths=paths, derivative=derivative),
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
    /,
    *,
    names: Mapping[Any, str] | Sequence[tuple[Any, str]] = (),
    derivative: Literal["reverse", "forward"] | None = None,
    verify_residuals: bool = True,
    rules: Rules = default_rules,
    limits: Limits = Limits(),
) -> Cost:
    """Report cost with named operator sizes and optional right-hand-side labels.

    Pass pairs, as in `[(A, "m"), (b, "b")]`, when a right-hand side is unhashable.
    `derivative` includes primal and derivative stages, compiled without execution.
    Reverse work uses the same three-times AD estimate as forward directional regions.
    """
    planned = plan(
        queries, names=names, rules=rules, limits=limits, verify_residuals=verify_residuals
    )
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
    result = planned._cost(paths=paths, derivative=derivative)
    return (
        _batch_cost(result, queries.shape, queries.layout.backend)
        if isinstance(queries, Batch)
        else result
    )


__all__ = ["batch", "compute", "plan", "results", "to_dense", "explain", "cost", "default_rules"]
