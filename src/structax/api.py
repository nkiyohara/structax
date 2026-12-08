"""The entry points: compute, plan, factor, explain and cost.

`queries` is any pytree of queries: one query, a tuple, a dict. The answers come back
in the same shape.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from functools import cached_property, lru_cache
from html import escape
from inspect import signature
from math import prod
from pathlib import Path
from sys import _getframe
from time import perf_counter
from typing import Any, Literal, TypeAlias, TypeVar, overload
from weakref import ReferenceType, ref

import numpy as np

from . import kernels
from .answers import Diagnostics, Result
from .backends import backend_of, by_name, canonical_dtype, snapshot, storage_backend
from .backends.base import Backend
from .backends.batching import batch_implicit
from .errors import PlanningError, SearchBudgetExceeded
from .fields import map_container
from .functions import matrix_functions
from .functions.spectral import rules as spectral_decomposition_rules
from .ir import Program, Region, Value, run
from .ir.run import run_batch
from .ir.trace import project, target_time
from .kernels.cost import Cost, Work
from .limits import Limits, TargetProfile
from .methods import Method
from .operators import Dense, Factored, Operator
from .planner import report
from .planner.assemble import Assembled, LimitExceeded
from .planner.autotune import (
    CandidateTiming,
    StageTelemetry,
    TuningResult,
    array_device,
    measure,
    require_concrete,
    validate_count,
)
from .planner.diagnose import planning_error
from .planner.extract import NoPlan, assemble_feasible, extract, feasible_candidates
from .planner.forward import Forward
from .planner.goals import Candidate, Goal, Graph, RewriteStep, operand, require_query
from .planner.pullback import Reverse
from .planner.search import search
from .planner.structure import (
    Batch,
    Structure,
    batch_queries,
    join,
    separated_slots,
    slots,
    split,
    strong_arrays,
)
from .preconditioning import rules as preconditioning_rules
from .properties import Property, positive_definite
from .queries import Query, matrix, sample, solve
from .rules import Rule, Rules, core_rules, infer, shapes
from .rules.shapes import dense as dense_form
from .serialization import load_or_save_plan, plan_cache_key, register_plan_runtime
from .structures import boundary, semiseparable, tiled
from .structures.block_banded import rules as block_banded_rules
from .structures.displacement import rules as displacement_rules
from .structures.hierarchical import rules as hierarchical_rules
from .structures.lti_ssm import rules as lti_ssm_rules
from .structures.sparse_direct import rules as sparse_direct_rules
from .structures.tensor_train import rules as tensor_train_rules
from .structures.toeplitz import rules as toeplitz_rules

# Assemble structure-specific extensions above the rules and structure layers.
default_rules = core_rules.extend(
    *semiseparable.rules,
    *block_banded_rules,
    *tensor_train_rules,
    *lti_ssm_rules,
    *hierarchical_rules,
    *sparse_direct_rules,
    *spectral_decomposition_rules,
    *matrix_functions.rules,
    *preconditioning_rules,
    *tiled.rules,
    *boundary.rules,
    *displacement_rules,
    *toeplitz_rules,
)

Queries: TypeAlias = Query | tuple["Queries", ...] | list["Queries"] | Mapping[Any, "Queries"]
_Tree = TypeVar("_Tree", bound=Queries)
_QueryRoot: TypeAlias = Queries | list[_Tree] | Batch
Results: TypeAlias = Result[Any] | Sequence["Results"] | Mapping[Any, "Results"]
_K = TypeVar("_K")
_Q = TypeVar("_Q", bound=Query)

_inspection: ContextVar["InspectionReport | None"] = ContextVar("structax_inspection", default=None)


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


def _batch_work(work, count, *, sequential=False):
    return Work(
        work.flops * count,
        work.memory * count,
        work.depth * (count if sequential else int(count != 0)),
        tuple((name, amount * count) for name, amount in work.kernel_flops),
    )


def _batch_cost(cost, shape, backend):
    def scale(work):
        return _batch_work(work, prod(shape), sequential=backend == "numpy")

    return Cost(
        scale(cost.factor),
        {name: scale(work) for name, work in cost.queries.items()},
        scale(cost.checks),
        cost.sizes,
    )


def calibrate_target(
    *,
    backend: str | None = None,
    device: Any = None,
    dtype: Any = None,
    name: str | None = None,
    size: int = 256,
    repeats: int = 5,
) -> TargetProfile:
    """Measure kernel classes, traffic and sequential dispatch on a selected device.

    Arrays are deterministic; each operation is warmed up and synchronized. With no
    device, respect the backend's active default device. Rates describe eager kernels
    at this size, including their launch overhead, and vary with hardware load.
    No global backend, device or planning settings are changed.
    """
    size = validate_count("size", size, minimum=8)
    repeats = validate_count("repeats", repeats)
    if backend is not None and backend not in ("jax", "numpy", "torch"):
        raise ValueError('backend must be "jax", "numpy" or "torch"')
    selected = backend_of() if backend is None else by_name(backend)
    dtype = np.dtype(selected.default_dtype if dtype is None else canonical_dtype(dtype))
    if dtype.kind not in "fc":
        raise TypeError("calibrate_target needs a floating or complex dtype")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("Give the target profile a name")
    host = np.arange(size * size, dtype=np.float64).reshape(size, size)
    host = ((host % 17 - 8) / (32 * size) + np.eye(size)).astype(dtype)
    if selected.name == "torch":
        import torch

        selected_device = torch.get_default_device() if device is None else torch.device(device)
        array = torch.as_tensor(host, dtype=getattr(torch, dtype.name), device=selected_device)
        tiny = torch.ones((1,), dtype=array.dtype, device=array.device)
        vector = torch.ones(size, dtype=array.dtype, device=array.device)
        triangle = torch.tril(array)
        copy = array.clone

        def fft():
            return torch.fft.fft(vector)

        def trsm():
            return torch.linalg.solve_triangular(triangle, array, upper=False)

        device_name = str(array.device)
    elif selected.name == "jax":
        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg as jsl

        if jax.dtypes.canonicalize_dtype(dtype) != dtype:
            raise ValueError("Enable JAX x64 or choose a dtype supported by the active JAX mode")
        if isinstance(device, str):
            platform, _, ordinal = device.partition(":")
            device = jax.devices(platform)[int(ordinal or 0)]
        array = jax.device_put(host, device=device) if device is not None else jnp.asarray(host)
        tiny = jnp.ones((1,), dtype=dtype, device=array.device)
        vector = jnp.ones(size, dtype=dtype, device=array.device)
        triangle = jnp.tril(array)
        copy = array.copy

        def fft():
            return jnp.fft.fft(vector)

        def trsm():
            return jsl.solve_triangular(triangle, array, lower=True)

        device_name = str(array.device)
    else:
        if device not in (None, "cpu"):
            raise ValueError('NumPy supports device="cpu" only')
        from scipy.linalg import solve_triangular

        array, tiny, vector = host, np.ones(1, dtype=dtype), np.ones(size, dtype=dtype)
        triangle = np.tril(array)
        copy = array.copy

        def fft():
            return np.fft.fft(vector)

        def trsm():
            return solve_triangular(triangle, array, lower=True, check_finite=False)

        device_name = "cpu"

    latency = measure(lambda: tiny + 1, repeats=repeats, count=16)
    traffic = measure(copy, repeats=repeats)

    # Subtract the separately priced dispatch floor; bound by measured time to
    # avoid infinite rates when tiny operations are dominated by measurement noise.
    def throughput(amount, operation):
        seconds = measure(operation, repeats=repeats)
        return amount / max(seconds - latency, seconds * 0.1)

    rates = (
        ("gemm", throughput(size**3, lambda: array @ array)),
        ("gemv", throughput(size**2, lambda: array @ vector)),
        ("fft", throughput(size * np.log2(size), fft)),
        ("trsm", throughput(size**3, trsm)),
        ("elementwise", throughput(size**2, lambda: array + array)),
    )
    return TargetProfile(
        name=name if name is not None else f"{selected.name} {device_name} {dtype.name}",
        flops_per_second=dict(rates)["elementwise"],
        bytes_per_second=2 * size**2 * dtype.itemsize / traffic,
        depth_seconds=latency,
        kernel_rates=rates,
        device=device_name,
        dtype=dtype.name,
    )


@overload
def compute(
    queries: Query,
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


def unwrap(results: Any, *, mode: str = "auto") -> Any:
    """Unwrap every Result in a tuple, list or mapping, checking each status."""
    if isinstance(results, Result):
        return results.unwrap(mode=mode)
    if isinstance(results, (tuple, list, Mapping)):
        return map_container(results, lambda _, child: unwrap(child, mode=mode))
    raise TypeError(f"unwrap expects Result leaves; got {type(results).__name__}")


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
        tune_candidates = validate_count("tune_candidates", tune_candidates)
        tune_repeats = validate_count("tune_repeats", tune_repeats)
        require_concrete(arrays)
        start = perf_counter()
        # Prove there is a feasible static plan before doing any calibration work.
        base = _compile.__wrapped__(
            structure, rules, limits, check, by_name(structure.backend).default_dtype
        )
        numeric = next(
            (a for a in arrays if canonical_dtype(a) != "key" and canonical_dtype(a).kind in "fc"),
            None,
        )
        device = array_device(numeric) if numeric is not None else None
        dtype = canonical_dtype(numeric) if numeric is not None else base.backend.default_dtype
        target = (
            limits.target
            if limits.target is not None
            else calibrate_target(
                backend=structure.backend, device=device, dtype=dtype, size=64, repeats=tune_repeats
            )
        )
        if limits.target is None:
            limits = replace(limits, target=target)
            base = _compile.__wrapped__(structure, rules, limits, check, base.backend.default_dtype)
        inputs = strong_arrays(arrays, base.backend, structure)
        timings, best, best_time = [], None, float("inf")
        policies = feasible_candidates(base.graph)
        for index in range(tune_candidates):
            assembled = next(policies, None)
            if assembled is None:
                break
            candidate = Plan(structure, assembled, rules, limits)
            # Reject numerical failures on the supplied values before ranking time.
            records, _ = candidate.call(*inputs)
            valid = all(bool((status == 0).all()) for _, status, _ in records)
            if not valid:
                continue
            seconds = measure(lambda: candidate.call(*inputs), repeats=tune_repeats)
            work = candidate.program.work
            timings.append(
                CandidateTiming(
                    index,
                    tuple(r.name for r in candidate.rules_used),
                    seconds,
                    float(target_time(target, candidate.program.body, work)),
                    work,
                )
            )
            if seconds < best_time:
                best, best_time = candidate, seconds
        if best is None:
            raise ValueError("No tuned candidate returned OK on the supplied values")
        selected = min(timings, key=lambda entry: entry.seconds).index
        tuning = TuningResult(
            target,
            tuple(timings),
            selected,
            tune_repeats,
            perf_counter() - start,
            str(device) if device is not None else getattr(target, "device", None) or "default",
            str(dtype),
        )
        return replace(best, tuning=tuning)
    except PlanningError as error:
        if names and (graph := getattr(error, "_graph", None)) is not None:
            raise report.named_error(graph, error, _named_paths(graph, arrays, names)) from None
        raise


@lru_cache(maxsize=128)
def _compile(structure, rules, limits, check, default_dtype):
    graph = search(structure, rules, limits, check=check, default_dtype=default_dtype)
    try:
        assembled = assemble_feasible(graph, extract(graph))
    except SearchBudgetExceeded:
        raise
    except PlanningError as error:
        if isinstance(error, NoPlan):
            error = planning_error(graph)
        elif isinstance(error, LimitExceeded) and error.work is not None:
            error = planning_error(graph, work=error.work)
        explained = report.with_key_options(graph, error)
        explained._graph = graph
        raise explained from None
    return Plan(structure, assembled, rules, limits)


@contextmanager
def _diagnose_limits(graph):
    """Translate measured resource failures at the public derivative boundary."""
    try:
        yield
    except LimitExceeded as error:
        if error.work is not None:
            raise planning_error(graph, work=error.work) from None
        raise


def _pack(template, leaves):
    if isinstance(template, Query):
        return next(leaves)
    return map_container(template, lambda _, child: _pack(child, leaves))


def _promises_html(verified, relied_on) -> str:
    rows = []
    for label, pairs in (("Verified", verified), ("Relied on", relied_on)):
        promises = ", ".join(f"{path} {prop.name}" for path, prop in pairs)
        rows.append(f"<dt>{label}</dt><dd>{escape(promises) if promises else 'None'}</dd>")
    entries = "".join(rows)
    return f'<section aria-label="Promises"><strong>Promises</strong><dl>{entries}</dl></section>'


@dataclass(frozen=True, repr=False, eq=False)
class Plan:
    """A way to answer queries of one structure, made without looking at values.

    Call it with queries of that structure to run it. A plan is static: it can be
    closed over by compiled functions and holds no arrays.
    """

    structure: Structure
    assembled: Assembled
    rules: Rules
    limits: Limits
    tuning: TuningResult | None = None
    backend: Backend = field(init=False)
    reverse: Reverse = field(init=False)
    forward: Forward = field(init=False)
    call: Callable[..., Any] = field(init=False)
    _rules_used: tuple[Rule, ...] = field(init=False)
    _methods: tuple[type[Method], ...] = field(init=False)

    def __post_init__(self):
        backend = by_name(self.structure.backend)
        reverse, forward = Reverse(self.assembled, backend), Forward(self.assembled, backend)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "reverse", reverse)
        object.__setattr__(self, "forward", forward)
        object.__setattr__(self, "_rules_used", report.rules_used(self.assembled))
        object.__setattr__(self, "_methods", report.methods_used(self.assembled))
        object.__setattr__(
            self, "call", backend.implicit(self._primal, vjp=self._backward, jvp=self._tangent)
        )

    def _backward(self, *args):
        with _diagnose_limits(self.graph):
            return self.reverse.backward(*args)

    def _tangent(self, *args):
        with _diagnose_limits(self.graph):
            return self.forward.tangent(*args)

    @cached_property
    def telemetry(self) -> tuple[StageTelemetry, ...]:
        """Immutable stage work; tuning additionally reports planning and execution time.

        Static planning never reads a clock. Stage work is available during tracing;
        measured execution is the whole program, so stage times remain unspecified.
        """
        cost = self.cost()
        stages = [
            StageTelemetry("factor", cost.factor),
            *(StageTelemetry(name, work) for name, work in cost.queries.items()),
            StageTelemetry("check", cost.checks),
        ]
        if self.tuning is not None:
            stages.insert(0, StageTelemetry("plan", seconds=self.tuning.plan_seconds))
            selected = next(t for t in self.tuning.candidates if t.index == self.tuning.selected)
            stages.append(StageTelemetry("execute", self.program.work, selected.seconds))
        return tuple(stages)

    @property
    def program(self) -> Program:
        return self.assembled.program

    @property
    def forms(self) -> dict:
        return self.assembled.forms

    @property
    def graph(self) -> Graph:
        return self.assembled.graph

    @property
    def choice(self) -> dict[Goal, Candidate]:
        return self.assembled.choice

    def __repr__(self) -> str:
        queries, rules = len(self.graph.roots), len(self.rules_used)
        counts = f"{queries} {'query' if queries == 1 else 'queries'}, "
        counts += f"{rules} {'rule' if rules == 1 else 'rules'}"
        methods = ", ".join(method.__name__ for method in self.methods)
        mode = f"methods=({methods})" if methods else "exact"
        return f"Plan({counts}, {mode})"

    def _primal(self, *arrays):
        """Run the plan: each answer's value, status and diagnostics, then the arrays of
        the forms it chose, which the derivatives hold."""
        records = run(self.program, arrays, self.backend)
        answers = tuple(
            (r.value, r.status, tuple(v for _, v in r.diagnostics))
            for r in records[: len(self.graph.roots)]
        )
        return answers, tuple(r.value for r in records[len(self.graph.roots) :])

    @cached_property
    def _batch_call(self):
        def validate(mode, count):
            if self.limits.flops is not None or self.limits.memory is not None:
                self._check_batch_work(count, self._derivative_program(mode).work)

        return batch_implicit(
            self.backend,
            self._primal,
            self._backward,
            self._tangent,
            validate=validate,
            empty=self._empty_batch,
        )

    def _empty_batch(self, *arrays):
        def empty(value):
            if isinstance(value, tuple):
                return tuple(map(empty, value))
            return self.backend.kernels["zeros"](
                arrays[0], shape=(0, *map(int, value.shape)), dtype=value.dtype
            )

        count = len(self.graph.roots)
        return (
            tuple(
                (empty(r.value), empty(r.status), tuple(empty(v) for _, v in r.diagnostics))
                for r in self.program.results[:count]
            ),
            tuple(empty(r.value) for r in self.program.results[count:]),
        )

    def _check_batch_work(self, count, work=None):
        if self.limits.flops is None and self.limits.memory is None:
            return
        if work is None:
            work = self.program.work
        for name in ("flops", "memory"):
            limit = getattr(self.limits, name)
            measured = count * int(getattr(work, name))
            if limit is not None and measured > limit:
                raise LimitExceeded(self.graph, work=_batch_work(work, count))

    def _batch_records(self, queries, arrays):
        count = prod(queries.shape)
        self._check_batch_work(count)
        table = self.backend.kernels
        prepared = tuple(
            table["reshape"](
                table["broadcast_to"](a, shape=queries.shape + tuple(a.shape[n:])),
                shape=(count, *a.shape[n:]),
            )
            for a, n in zip(arrays, queries.ndims, strict=True)
        )
        if self.backend.name == "numpy":
            outputs = run_batch(self.program, prepared, self.backend, count=count)
            records = tuple(
                (r.value, r.status, tuple(v for _, v in r.diagnostics))
                for r in outputs[: len(self.graph.roots)]
            )
        else:
            records, _ = self._batch_call(*prepared)

        def restore(value):
            if isinstance(value, tuple):
                return tuple(map(restore, value))
            return table["reshape"](value, shape=queries.shape + tuple(value.shape[1:]))

        return restore(records)

    @overload
    def __call__(self, queries: Query) -> Result[Any]: ...

    @overload
    def __call__(self, queries: tuple[Query, Query]) -> tuple[Result[Any], Result[Any]]: ...

    @overload
    def __call__(
        self, queries: tuple[Query, Query, Query]
    ) -> tuple[Result[Any], Result[Any], Result[Any]]: ...

    @overload
    def __call__(
        self, queries: tuple[Query, Query, Query, Query]
    ) -> tuple[Result[Any], Result[Any], Result[Any], Result[Any]]: ...

    @overload
    def __call__(self, queries: tuple[Query, ...]) -> tuple[Result[Any], ...]: ...

    @overload
    def __call__(self, queries: list[_Q]) -> list[Result[Any]]: ...

    @overload
    def __call__(self, queries: Mapping[_K, Query]) -> dict[_K, Result[Any]]: ...

    @overload
    def __call__(self, queries: _QueryRoot[_Tree]) -> Results: ...

    def __call__(self, queries: _QueryRoot[_Tree]) -> Results:
        """Answer `queries`, which must have the structure the plan was made for."""
        structure, arrays = split(queries)
        if structure != self.structure:
            paths = separated_slots(self.structure, structure)
            if paths:
                message = (
                    f"This plan shares one array at queries{paths[0]} and queries{paths[1]}. "
                    "The call supplied distinct values at those paths."
                )
                if structure.backend == "jax":
                    message += (
                        " Under jax.jit, each occurrence of a passed array becomes its own value. "
                        "Build the queries from the shared array inside the jitted function, "
                        "then call sx.compute(queries) or plan(queries)."
                    )
                raise ValueError(message)
            raise ValueError("The query structure differs from this plan")
        if (inspection := _inspection.get()) is not None:
            inspection._record(
                self, arrays, batch_shape=queries.shape if isinstance(queries, Batch) else ()
            )
        arrays = strong_arrays(arrays, self.backend, self.graph.structure)
        if isinstance(queries, Batch):
            records = self._batch_records(queries, arrays)
        else:
            records, _ = self.call(*arrays)
        answers = []
        known_diagnostics = {f.name for f in fields(Diagnostics) if not f.metadata.get("static")}
        for template, (value, status, measured) in zip(
            self.program.results[: len(records)], records, strict=True
        ):
            diagnostics = dict(zip((n for n, _ in template.diagnostics), measured, strict=True))
            answers.append(
                Result(
                    value,
                    status,
                    Diagnostics(
                        **{
                            name: value
                            for name, value in diagnostics.items()
                            if name in known_diagnostics
                        }
                    ),
                )
            )
        template = self.structure.tree if isinstance(queries, Batch) else queries
        return _pack(template, iter(answers))

    def compile(self, **kwargs):
        """Return a backend-compiled callable (`jax.jit` or `torch.compile`) for this plan."""
        if self.backend.name == "jax":
            import jax

            return jax.jit(self, **kwargs)
        if self.backend.name == "torch":
            import torch

            return torch.compile(self, **kwargs)
        return self

    def explain(
        self, *, brief: bool = False, derivative: Literal["reverse", "forward"] | None = None
    ) -> str:
        """The rules chosen, as an indented tree, with what the queries share, each
        rule's statement and source, the promises relied on, and the cost.
        With `brief=True`, show only the tree. `derivative` compiles a reverse or
        forward derivative IR without executing arrays; its factors are retained
        from the primal plan."""
        return self._explain(brief=brief, derivative=derivative)

    def _derivative_program(self, derivative):
        if derivative not in (None, "reverse", "forward"):
            raise ValueError('derivative must be "reverse", "forward", or None')
        with _diagnose_limits(self.graph):
            if derivative == "reverse":
                return self.reverse.scalar_program
            if derivative == "forward":
                return self.forward.program
        return None

    def _explain(self, names=None, *, brief=False, derivative=None):
        program = self._derivative_program(derivative)
        primal = report.explain(self.assembled, names, brief=brief)
        if program is None:
            return primal
        lines = [
            "Primal",
            primal,
            "",
            f"Derivative ({derivative})",
        ]
        forms = sorted({form.shape.name for form in self.assembled.requested_forms})
        residuals = sorted(
            {
                name
                for group in self.assembled.held
                for _, retained in group.values()
                for name in retained
            }
        )
        if forms:
            lines.append("Retained primal factors [shared]: " + ", ".join(forms))
        if residuals:
            lines.append("Retained primal contractions [shared]: " + ", ".join(residuals))
        if derivative == "reverse":
            lines.append(
                "Scalar contraction IR; cost includes a 3x VJP estimate for differentiated work."
            )

        def describe(body, depth=1):
            for ins in body:
                lines.append("  " * depth + ins.op)
                for value in ins.inputs:
                    if isinstance(value, Region):
                        describe(value.body, depth + 1)

        describe(program.body)
        from .ir.program import column_loops

        if count := column_loops(program):
            lines.append(f"Warning: {count} derivative column loop(s), potentially O(n^2) work")
        if not brief:
            lines.append(str(self.cost(names, derivative=derivative)))
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Show the rule tree, rule sources and promises in a notebook."""
        tree = self.explain(brief=True)
        entries = []
        for rule in self.rules_used:
            sources = "".join(
                f"<div>{label} <code>{escape(source)}</code></div>"
                for label, source in (("Proof", rule.proof), ("Reference", rule.reference))
                if source
            )
            entries.append(
                f"<dt><code>{escape(rule.name)}</code></dt>"
                f"<dd>{escape(rule.statement)}{sources}</dd>"
            )
        rules = f"<dl>{''.join(entries)}</dl>" if entries else "<p>None</p>"
        verified, relied_on = report.promises(self.assembled)
        return (
            '<div><pre aria-label="Rule tree" style="overflow:auto;white-space:pre">'
            f"{escape(tree) if tree else 'No queries'}</pre>"
            f"<details><summary>Rule legend</summary>{rules}</details>"
            f"{_promises_html(verified, relied_on)}</div>"
        )

    def cost(
        self,
        names: Mapping[str, str] | None = None,
        *,
        derivative: Literal["reverse", "forward"] | None = None,
    ) -> Cost:
        """The cost as a formula in the input sizes. `names` gives a letter to the size
        of the operator at a path, as in `{"K.terms[0].factors[0]": "m"}`. A composite's
        size is a formula in its stored leaves. Name right-hand sides by `y` or
        `y[i]`. To use the objects themselves, pass them to `sx.cost(queries, names=…)`.
        `derivative` includes the primal and derivative stages. Reverse cost estimates
        backend VJP work at three times the differentiated scalar regions."""
        if names is not None and (
            not isinstance(names, Mapping) or any(not isinstance(path, str) for path in names)
        ):
            raise TypeError(
                "Plan.cost names sizes by path, such as names={'K': 'n'}. "
                "To name an operator, use sx.cost(queries, names={A: 'm'})."
            )
        program = self._derivative_program(derivative)
        return report.cost(
            self.assembled,
            names,
            derivative=program,
            mode=derivative,
            derivative_work=self.reverse.work if derivative == "reverse" else None,
        )

    @property
    def relied_on(self) -> tuple[tuple[str, Property], ...]:
        """The promises the plan uses without verifying them, as `(path, property)`
        pairs such as `("K.terms[0].factors[1]", positive_definite)`."""
        return report.promises(self.assembled)[1]

    @property
    def exact(self) -> bool:
        """Whether every selected rule is exact."""
        return all(method.exact for method in self.methods)

    @property
    def methods(self) -> tuple[type[Method], ...]:
        """The concrete named method classes used by this plan, each once."""
        return self._methods

    @property
    def rules_used(self) -> tuple[Rule, ...]:
        """The rules the plan uses, each once, in the order `explain` lists them, the
        facts behind the properties it relies on last, in the order of the rule set."""
        return self._rules_used

    @property
    def rewrite_steps(self) -> tuple[RewriteStep, ...]:
        """The selected rewrite applications, with symbolic operands and their choices."""
        return report.rewrite_steps(self.assembled)

    @property
    def verified(self) -> tuple[tuple[str, Property], ...]:
        """The promises the plan verifies at run time, reported as `VIOLATED` when false."""
        return report.promises(self.assembled)[0]


def factor(
    a: Operator,
    serve: Callable[..., Query] | Sequence[Callable[..., Query]] | None = None,
    *,
    rules: Rules = default_rules,
    limits: Limits = Limits(),
) -> Factored:
    """`a`, factored for the kinds of query in `serve`, for these particular values.

    `serve` is a query function or a nonempty sequence of them, as in
    `sx.factor(K, serve=(sx.solve, sx.logdet))`. By default it retains factors for
    solves and, for a positive-definite operator, its covariance root when available.
    The result is an operator like any other: queries on it plan without refactoring,
    and it can appear in new expressions, so `F + sx.low_rank(U)` updates the
    factorization instead of repeating it.

    Mutable input arrays are snapshotted. Each query can read the forms it asked
    for, including forms of intermediate operators. A query factory may take just
    the operator, or the operator and its right-hand side or key.

    `F.status` is not `OK` when a factor broke
    down or a promise was refuted, and every later answer inherits it; solves on `F`
    still measure their backward error against `a` as written.
    """
    if serve is None:
        functions = (solve, sample) if positive_definite in infer(a, rules) else (solve,)
    else:
        functions = (serve,) if callable(serve) else tuple(serve)
    if not functions:
        raise ValueError("factor needs at least one query function in serve")
    structure, inputs = split(a)
    backend = by_name(structure.backend)
    symbols = tuple(Value(s.shape, s.dtype) for s in slots(structure))
    source = join(structure, symbols)
    dtype = kernels.resolve_dtype(a.dtype or "real", (), backend.default_dtype)
    key = Value((2,) if backend.name == "jax" else (), "key")
    queries = tuple(_factor_query(function, source, dtype, key) for function in functions)
    question, actuals = split(queries, backend=structure.backend)
    try:
        planned = _compile(question, rules, limits, False, backend.default_dtype)
    except PlanningError as error:
        # A structured solve may exist without a covariance root.
        if (
            functions != (solve, sample)
            or serve is not None
            or isinstance(error, SearchBudgetExceeded)
            or "exceeded" in error.task()
        ):
            raise
        return factor(a, solve, rules=rules, limits=limits)
    # Factor and verify the same values even if the caller later mutates its array.
    arrays = tuple(map(snapshot, strong_arrays(inputs, backend, structure)))
    a = join(structure, arrays)
    remap = dict(zip(map(id, actuals), planned.graph.inputs, strict=True))
    source_values = tuple(remap.get(id(v), v) for v in symbols)
    source = join(structure, source_values)
    bindings = dict(zip(source_values, arrays, strict=True))
    chosen = {}
    for goal, form in reversed(planned.forms.items()):
        chosen.setdefault(goal.operators, form)
    if serve is None:
        for goal, form in planned.forms.items():
            if (
                goal.shape == shapes.root
                and shapes.solvable.parts(
                    join(form[0], tuple(planned.program.results[i].value for i in form[1]))
                )
                is not None
            ):
                chosen[goal.operators] = form

    positions = {}
    retained = set()

    def keep(form):
        template, indices = form
        return join(
            template,
            tuple(positions.setdefault(i, planned.program.results[i].value) for i in indices),
        )

    def retain(node):
        if isinstance(node, Operator):
            # A diagonal is already a solve representation. Replacing it with
            # its sampling root product can lose the diagonal and positive
            # definite structure needed by surrounding low-rank updates.
            # Requested root arrays remain available in the additional forms.
            if shapes.diagonal.parts(node) is not None:
                return node
            subject = operand(node, backend.name)
            saved = chosen.get(subject)
            if saved is not None:
                retained.add((subject, saved))
                return keep(saved)
            updates = {}
            for item in fields(node):
                if not item.metadata.get("static"):
                    child = getattr(node, item.name)
                    kept = retain(child)
                    if kept is not child:
                        updates[item.name] = kept
            return replace(node, **updates) if updates else node
        if isinstance(node, tuple):
            kept = tuple(map(retain, node))
            return node if all(x is y for x, y in zip(node, kept, strict=True)) else kept
        return node

    saved = retain(source)
    # Other uses may require a different form of this operand, or of an operand
    # introduced by a rule, such as the small system in the determinant lemma.
    extra = tuple(
        (goal.operators.read(), keep(form))
        for goal, form in planned.forms.items()
        if goal in planned.assembled.requested_forms
        and (goal.operators, form) not in retained
        and all(v in bindings for v in goal.operators.values)
    )
    records = planned.program.results
    form_records = tuple(records[i] for i in positions)
    form_program = project(planned.program, form_records) if form_records else None
    if form_program is not None and _verifications(form_program.body) >= _verifications(
        planned.program.body
    ):
        program = form_program
        status_count = 0
    else:
        statuses = tuple(
            replace(result, value=result.status, diagnostics=())
            for result in records[: len(queries)]
        )
        program = project(planned.program, (*statuses, *form_records))
        status_count = len(queries)
    if (inspection := _inspection.get()) is not None:
        supplied = dict(zip(source_values, inputs, strict=True))
        inspection._record(planned, tuple(supplied.get(v) for v in planned.program.inputs))
    like = arrays[0] if arrays else None
    for v in program.inputs:
        if v not in bindings:
            seed = np.uint32 if backend.name == "jax" else np.int64
            bindings[v] = backend.kernels["zeros"](
                shape=v.shape, dtype=seed if v.dtype == "key" else v.dtype, like=like
            )
    results = run(program, tuple(bindings[v] for v in program.inputs), backend)
    bindings.update(
        (v, r.value) for v, r in zip(positions.values(), results[status_count:], strict=True)
    )
    template, leaves = split((saved, extra), backend=backend.name)
    form, extra = join(template, tuple(bindings[v] for v in leaves))
    if saved is source:
        form = a

    status = kernels.max(results[0].status) if results[0].status.ndim else results[0].status
    for r in results[1:]:
        status = kernels.maximum(status, kernels.max(r.status) if r.status.ndim else r.status)
    return Factored(
        a, form, status, planned.verified, planned.relied_on, extra, properties=a.properties
    )


def _verifications(body):
    found = set()
    for ins in body:
        if ins.op == "verify":
            found.add(ins)
        for item in ins.inputs:
            if isinstance(item, Region):
                found.update(_verifications(item.body))
    return found


def _factor_query(function, source, dtype, key):
    parameters = signature(function)
    try:
        parameters.bind(source)
    except TypeError:
        pass
    else:
        return function(source)
    rows, cols = source.shape
    vector = Value((cols,), dtype)
    parameters.bind(source, vector)
    try:
        query = function(source, vector)
    except ValueError:
        if rows == cols:
            raise
        # A least-squares right-hand side lives in the codomain.
        vector = Value((rows,), dtype)
        query = function(source, vector)
    return replace(query, key=key) if getattr(query, "key", None) is vector else query


def to_dense(a: Operator, *, limits: Limits | None = None) -> Any:
    """Return the checked matrix of an operator, forming it through its shorter side.

    With no limits, allow up to 1,000,000 formed entries (8 MB in float64).
    An explicit `limits` is honored unchanged; raise `Limits(form=...)` for larger arrays.
    A stored dense array retains its native backend and precision unless a backend
    was selected. Under JAX transformations a failed status raises on execution.
    Use `compute(matrix(a))` to work with the status as an array.
    """
    with storage_backend(a.matrix if isinstance(a, Dense) else None):
        return compute(
            matrix(a), limits=Limits(form=1_000_000) if limits is None else limits
        ).unwrap()


def explain(
    queries: _QueryRoot[_Tree],
    *,
    names: Mapping[Any, str] | Sequence[tuple[Any, str]] = (),
    brief: bool = False,
    derivative: Literal["reverse", "forward"] | None = None,
    **options: Any,
) -> str:
    """Explain the plan with optional names for operators and right-hand sides.

    `derivative` compiles reverse or forward derivative IR without numerical execution.
    """
    planned = plan(queries, names=names, **options)
    if isinstance(queries, Batch):
        paths = _named_paths(planned.graph, queries.arrays, names) if names else None
        text = planned._explain(paths, brief=True, derivative=derivative)
        if not brief:
            text += "\n" + str(
                _batch_cost(
                    planned.cost(paths, derivative=derivative),
                    queries.shape,
                    queries.structure.backend,
                )
            )
        return f"Leading batch shape {queries.shape}; one shared scalar plan\n{text}"
    if not names:
        return planned.explain(brief=brief, derivative=derivative)
    paths = _named_paths(planned.graph, split(queries)[1], names)
    return planned._explain(paths, brief=brief, derivative=derivative)


def cost(
    queries: _QueryRoot[_Tree],
    *,
    names: Mapping[Any, str] | Sequence[tuple[Any, str]] = (),
    derivative: Literal["reverse", "forward"] | None = None,
    **options: Any,
) -> Cost:
    """Report cost with named operator sizes and optional right-hand-side labels.

    Pass pairs, as in `[(A, "m"), (b, "b")]`, when a right-hand side is unhashable.
    `derivative` includes primal and derivative stages, compiled without execution.
    Reverse work uses the same three-times AD estimate as forward directional regions.
    """
    planned = plan(queries, names=names, **options)
    paths = _named_paths(planned.graph, split(queries)[1], names) if names else None
    result = planned.cost(paths, derivative=derivative)
    return (
        _batch_cost(result, queries.shape, queries.structure.backend)
        if isinstance(queries, Batch)
        else result
    )


def _named_paths(graph, arrays, names):
    if not names:
        return {}
    symbols = {id(v): s for v, s in zip(arrays, graph.inputs, strict=True) if s.dtype != "key"}
    backend = graph.structure.backend
    named = {}
    for op, name in names.items() if isinstance(names, Mapping) else names:
        if not isinstance(name, str) or not name:
            raise ValueError("An operand name must be a nonempty string")
        if not isinstance(op, Operator):
            symbol = symbols.get(id(op))
            if symbol is None:
                raise ValueError("A named right-hand side is not part of these queries")
            named[symbol] = name
            continue
        structure, leaves = split(op, backend=backend)
        try:
            symbolic = join(structure, tuple(symbols[id(v)] for v in leaves))
        except KeyError:
            raise ValueError("A named operator is not part of these queries") from None
        named[operand(symbolic, backend)] = name
    paths, found = {}, set()
    operators = ((path, operand(op, backend)) for path, op in report.locations(graph).items())
    for locations in (operators, report.right_hand_sides(graph).items()):
        for path, subject in locations:
            if subject in named:
                paths[path] = named[subject]
                found.add(subject)
    if missing := named.keys() - found:
        kind = "right-hand side" if all(isinstance(v, Value) for v in missing) else "operator"
        raise ValueError(f"A named {kind} is not part of these queries")
    return paths


@dataclass(frozen=True)
class InspectionCall:
    """A plan execution and its Python call site, as `filename:line`."""

    location: str
    plan: Plan
    batch_shape: tuple[int, ...] = ()

    @cached_property
    def cost(self) -> Cost:
        """The plan's cost, with shared work charged once."""
        result = self.plan.cost()
        return (
            _batch_cost(result, self.batch_shape, self.plan.backend.name)
            if self.batch_shape
            else result
        )

    @cached_property
    def _promises(self):
        return report.promises(self.plan.assembled)

    @property
    def verified(self) -> tuple[tuple[str, Property], ...]:
        """Promises this plan checks at run time."""
        return self._promises[0]

    @property
    def relied_on(self) -> tuple[tuple[str, Property], ...]:
        """Promises this plan uses without checking them."""
        return self._promises[1]


@dataclass(frozen=True)
class DuplicateFactorization:
    """A repeated form and the locations of the calls that computed it."""

    form: str
    locations: tuple[str, ...]

    @property
    def remedy(self) -> str:
        """Ways to share the factorization."""
        return "Combine in one sx.compute((q1, q2)) or reuse F = sx.factor(K, serve=...)."


class InspectionReport:
    """The calls observed by one `sx.inspect()` block, in execution order."""

    def __init__(self):
        self._runs: list[tuple[InspectionCall, tuple[object, ...]]] = []
        self._inputs = {}

    def __repr__(self) -> str:
        calls, duplicates = len(self._runs), len(self.duplicate_factorizations)
        counts = f"{calls} {'call' if calls == 1 else 'calls'}"
        if duplicates:
            counts += f", {duplicates} {'duplicate' if duplicates == 1 else 'duplicates'}"
        return f"InspectionReport({counts})"

    def _identity(self, array):
        if array is None:
            return object()
        address = id(array)
        previous = self._inputs.get(address)
        if previous is not None:
            source, identity = previous
            original = source() if isinstance(source, ReferenceType) else source
            if original is array:
                return identity
        identity = object()
        # Track arrays and tracers weakly. Some inputs, such as NumPy scalars,
        # only support a strong reference, kept until the block ends.
        try:
            source = ref(array)
        except TypeError:
            source = array
        self._inputs[address] = source, identity
        return identity

    def _record(self, planned, arrays, *, batch_shape=()):
        frame = _getframe(1)
        while frame is not None:
            module = frame.f_globals.get("__name__", "")
            if module != "structax" and not module.startswith("structax."):
                break
            frame = frame.f_back
        location = f"{frame.f_code.co_filename}:{frame.f_lineno}" if frame else "<unknown>"
        call = InspectionCall(location, planned, batch_shape)
        self._runs.append((call, tuple(self._identity(array) for array in arrays)))

    @property
    def calls(self) -> tuple[InspectionCall, ...]:
        """Executions, with their call sites, plans, costs and promise reports."""
        return tuple(call for call, _ in self._runs)

    @property
    def plans(self) -> tuple[Plan, ...]:
        """Distinct plans in order of first execution."""
        return tuple(dict.fromkeys(call.plan for call, _ in self._runs))

    @property
    def relied_on(self) -> tuple[tuple[str, Property], ...]:
        """Distinct `(path, property)` pairs used without verification."""
        return tuple(dict.fromkeys(pair for call, _ in self._runs for pair in call.relied_on))

    @property
    def has_form_matrix(self) -> bool:
        """Whether any observed plan uses the `form_matrix` rule."""
        return any(rule.name == "form_matrix" for plan in self.plans for rule in plan.rules_used)

    @property
    def warnings(self) -> tuple[str, ...]:
        """Column loops and duplicate factorizations in observed plans."""
        return tuple(
            dict.fromkeys(
                [message for plan in self.plans for message in report.warnings(plan.assembled)]
                + [
                    f"Duplicate {item.form} factorization. {item.remedy}"
                    for item in self.duplicate_factorizations
                ]
            )
        )

    @property
    def duplicate_factorizations(self) -> tuple[DuplicateFactorization, ...]:
        """Repeated forms whose operands share the same input array objects and structure."""
        locations = {}
        for call, identities in self._runs:
            plan = call.plan
            # Form operands use the assembled program's SSA values. Input slot
            # numbers may differ between two plans for the same operator.
            inputs = dict(zip(plan.program.inputs, identities, strict=True))
            seen = set()
            for form, (result, positions) in plan.forms.items():
                source = form.operators
                if form.shape == dense_form or not all(v in inputs for v in source.values):
                    continue
                if all(plan.program.results[i].value in inputs for i in positions):
                    continue
                operands = tuple(inputs[v] for v in source.values)
                key = form.shape, source.structure, result, operands
                if key not in seen:
                    locations.setdefault(key, []).append(call.location)
                    seen.add(key)
        return tuple(
            DuplicateFactorization(shape.name, tuple(sites))
            for (shape, *_), sites in locations.items()
            if len(sites) > 1
        )

    def __str__(self) -> str:
        calls = self.calls
        lines = [f"Structax inspection ({len(calls)} calls)"]
        for call in calls:
            lines.append(call.location)
            lines.extend(f"  {line}" for line in str(call.cost).splitlines())
            if call.relied_on:
                promises = ", ".join(f"{path} {prop.name}" for path, prop in call.relied_on)
                lines.append(f"  Relied on {promises}")
        for repeat in self.duplicate_factorizations:
            sites = ", ".join(repeat.locations)
            lines.append(f"Duplicate {repeat.form} factorization at {sites}. {repeat.remedy}")
        lines.extend(
            f"Warning: {message}"
            for message in dict.fromkeys(
                message for plan in self.plans for message in report.warnings(plan.assembled)
            )
        )
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Show calls, their costs and promises, and repeated factorizations."""
        calls = self.calls
        runs = "".join(
            f"<details><summary><code>{escape(call.location)}</code></summary>"
            f"{call.cost._repr_html_()}{_promises_html(call.verified, call.relied_on)}</details>"
            for call in calls
        )
        repeats = "".join(
            f"<li>{escape(repeat.form)} at {escape(', '.join(repeat.locations))}. "
            f"{escape(repeat.remedy)}</li>"
            for repeat in self.duplicate_factorizations
        )
        duplicates = f"<ul>{repeats}</ul>" if repeats else "<p>None</p>"
        warnings = "".join(
            f"<li>{escape(message)}</li>"
            for message in dict.fromkeys(
                message for plan in self.plans for message in report.warnings(plan.assembled)
            )
        )
        warnings = f"<p>Warnings</p><ul>{warnings}</ul>" if warnings else ""
        return (
            f"<div><strong>Structax inspection ({len(calls)} calls)</strong>{runs}"
            f"<p>Duplicate factorizations</p>{duplicates}{warnings}</div>"
        )


@contextmanager
def inspect() -> Iterator[InspectionReport]:
    """Record `sx.compute`, `sx.factor` and direct `Plan` executions in an `InspectionReport`.

    Only the innermost active block records a call. Leaving it resumes the outer
    report, even if the inner block raises. Under `jax.jit`, inspection records the
    first Python trace. A warm call to an already compiled function skips Python.
    """
    inspection = InspectionReport()
    token = _inspection.set(inspection)
    try:
        yield inspection
    finally:
        _inspection.reset(token)
        inspection._inputs.clear()


register_plan_runtime(Plan, default_rules)


__all__ = [
    "Batch",
    "InspectionReport",
    "Plan",
    "Result",
    "batch",
    "calibrate_target",
    "compute",
    "cost",
    "explain",
    "factor",
    "inspect",
    "plan",
    "to_dense",
]
