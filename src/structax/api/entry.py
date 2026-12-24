"""Build, plan and execute query trees."""

import sys
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from inspect import Parameter, signature
from math import prod
from pathlib import Path
from types import MethodType
from typing import Any, Generic, Literal, ParamSpec, overload

import numpy as np

from ..algebra import TensorNetwork
from ..backends import by_name, capturing_graph, run_captured, storage_backend
from ..backends.capture import ComputeBoundary
from ..fields import static
from ..ir import Diagram, ProgramText
from ..ir.pretty import unique_input_names
from ..kernels.cost import Cost
from ..limits import Limits
from ..operators import Dense, Operator
from ..planner import report
from ..planner.autotune import tune_plan
from ..planner.differentiate import check_request, operands
from ..planner.structure import (
    Batch,
    batch_queries,
    bind_factory,
    separate_inputs,
)
from ..queries import Query, dense_entries
from ..result import Result
from ..rules import Rules
from ..rules.library import Library, select
from ._batch_cost import _batch_cost
from ._objective import build_request, parameter_numbers
from ._types import _K, _Q, ResultTree, _QueryRoot, _Tree
from .calibrate import calibrate_hardware
from .defaults import default_rules
from .plans import (
    Plan,
    _compile_plan,
    _diagnose_plan,
    _error_policy,
    _named_paths,
    _partition,
    _requested_plan,
    _shared_inputs,
)


@dataclass(frozen=True, eq=False, repr=False)
class _ChunkedBatch(Batch):
    chunk_size: int = static()


def _workspace(plan, query):
    """Peak live top-level SSA registers, in entries, separate from total work."""
    count = prod(query.shape)
    width = min(count, getattr(query, "chunk_size", count))

    def entries(slot):
        return prod(map(int, slot.shape))

    def peak(program):
        current = high = sum(map(entries, program.inputs))
        for ins, release in zip(program.body, program.releases, strict=True):
            current += sum(map(entries, ins.outputs))
            high = max(high, current)
            current -= sum(map(entries, release))
        return high

    prefix, lanes = _partition(plan._program, _shared_inputs(query))
    boundary = lanes.inputs[len(plan._program.inputs) :]
    shared = sum(map(entries, boundary)) if count else 0
    workspace = max(peak(prefix), shared + width * peak(lanes)) if count else 0
    results = lanes.results[: plan._root_count]
    retained = count * sum(entries(v) for record in results for v in record.leaves())
    return (
        f"Mapped lanes at once: {width}. Estimated peak workspace: {workspace} entries "
        f"(live primal registers, including chunk inputs). Retained outputs: {retained} entries. "
        f"Shared intermediates: {shared} entries. Excludes kernel internals, output assembly "
        "and autodiff storage."
    )


def batch(
    function: Callable,
    /,
    *arrays: Any,
    ndims: int | tuple[int, ...] = 1,
    chunk_size: int | None = None,
) -> Batch:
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
    A positive ``chunk_size`` limits the number of independent problems mapped
    at once, in row-major order. Coefficients shared over all batch axes are
    factored once across chunks. Empty batches execute no instructions.
    Each call reads the batch policy from the supplied queries, including
    calls to compiled or restored plans. Work limits and ``cost`` charge the scalar
    program per lane. ``explain`` also estimates peak live register storage and
    reports the retained outputs separately.

    Examples:
        Two diagonal log determinants, one per row of ``d``:

        >>> import jax.numpy as jnp
        >>> d = jnp.array([[1.0, 2.0], [4.0, 8.0]])
        >>> queries = stx.batch(lambda d: stx.logdet(stx.diag(d, stx.positive_definite)), d)
        >>> print(np.round(stx.compute(queries), 4))
        [0.6931 3.4657]
    """
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1):
        raise ValueError("chunk_size must be a positive integer or None")
    query = batch_queries(function, arrays, ndims)
    if chunk_size is None:
        return query
    return _ChunkedBatch(query.layout, query.arrays, query.shape, query.ndims, chunk_size)


def _verification(checks, verify_residuals) -> bool:
    if checks is not None:
        if verify_residuals is not None:
            raise ValueError("Pass either checks or verify_residuals, not both")
        if not isinstance(checks, str) or checks not in ("full", "fast"):
            raise ValueError('checks must be "full" or "fast"')
        return checks == "full"
    if verify_residuals is None:
        return True
    if not isinstance(verify_residuals, (bool, np.bool_)):
        raise TypeError("verify_residuals must be a bool")
    return bool(verify_residuals)


_P = ParamSpec("_P")


@dataclass(frozen=True, eq=False, init=False)
class _ComputePolicy(Generic[_P]):
    """A query builder with a reusable execution policy."""

    _capture: ComputeBoundary
    build_queries: Callable[_P, Any]
    errors: Literal["nan", "raise", "warn"]
    _values_errors: Literal["nan", "raise", "warn"] | None
    verify_residuals: bool
    rules: Rules
    limits: Limits

    optimize: Literal["forward", "joint"]
    argnums: tuple[int, ...] | None

    def __init__(
        self, function, *, errors, verify_residuals, rules, limits, optimize="forward", argnums=None
    ):
        check_request(optimize, argnums, option="argnums")
        if optimize == "joint":
            argnums = parameter_numbers(function, argnums)

        def execute(build, args, kwargs):
            query, layout, arrays, objective = build_request(build, args, kwargs, optimize, argnums)
            planned = _choose(query, layout, arrays, objective, rules, limits, verify_residuals)
            # A captured graph can replay this boundary on concrete tensors.
            # Keep its failure path identical to the default even on replay.
            return planned(query, errors=... if errors in (None, "warn") else errors)

        for name, value in (
            ("_capture", ComputeBoundary(function, bind_factory, execute)),
            ("build_queries", function),
            ("errors", "nan" if errors is None else errors),
            ("_values_errors", errors),
            ("verify_residuals", verify_residuals),
            ("rules", rules),
            ("limits", limits),
            ("optimize", optimize),
            ("argnums", argnums),
        ):
            object.__setattr__(self, name, value)
        for name in ("__name__", "__qualname__", "__module__", "__doc__", "__annotations__"):
            if hasattr(function, name):
                object.__setattr__(self, name, getattr(function, name))
            elif name in ("__name__", "__qualname__"):
                object.__setattr__(self, name, getattr(type(function), name))
        object.__setattr__(self, "__wrapped__", function)

    def __repr__(self):
        try:
            display = str(signature(self.build_queries))
        except (TypeError, ValueError):
            display = "(...)"
        return f"<compute function {self.__name__}{display}>"

    def _execute(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Any:
        if capturing_graph():
            return self._captured(args, kwargs)
        query, planned = self._build_and_plan(args, kwargs)
        return planned(
            query, errors=self._values_errors if self._values_errors is not None else ...
        )

    def results(self, /, *args: _P.args, **kwargs: _P.kwargs) -> ResultTree:
        """Answer the builder's queries for these arguments, keeping each status.

        The plan is the one a call would use; see `stx.results`.
        """
        query, planned = self._build_and_plan(args, kwargs)
        return planned.results(query)

    def plan(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Plan:
        """The `Plan` of the builder's queries for these arguments, without running it."""
        return self._build_and_plan(args, kwargs)[1]

    def _builder(self, args, kwargs):
        """The builder that receives these arguments, and the arguments it receives."""
        return self.build_queries, args, kwargs

    def _captured(self, args, kwargs):
        return run_captured(self._capture, None, args, kwargs)

    def _arguments(self, args, kwargs):
        build, args, kwargs = self._builder(args, kwargs)
        bound = signature(build).bind(*args, **kwargs)
        return [(value, name) for name, value in bound.arguments.items()]

    def _build_and_plan(self, args, kwargs):
        build, arguments, keywords = self._builder(args, kwargs)
        query, layout, arrays, objective = build_request(
            build, arguments, keywords, self.optimize, self.argnums
        )
        return query, _choose(
            query,
            layout,
            arrays,
            objective,
            self.rules,
            self.limits,
            self.verify_residuals,
            builder_arguments=lambda: self._arguments(args, kwargs),
        )

    def _inspect(self, args, kwargs):
        query, planned = self._build_and_plan(args, kwargs)
        slots = separate_inputs(query)[1]
        arguments = self._arguments(args, kwargs)
        paths = _named_paths(planned._assembled.graph, slots, arguments, builder=True)
        return query, planned, paths, slots, arguments

    def explain(self, /, *args: _P.args, **kwargs: _P.kwargs) -> str:
        """The rule tree of the plan for these arguments; see `stx.explain`.

        Operands are named after the builder's parameters.
        """
        query, planned, paths, _, _ = self._inspect(args, kwargs)
        if isinstance(query, Batch):
            scalar = planned._explain(paths, brief=True)
            cost = _batch_cost(planned._cost(labels=paths), query.shape, query.layout.backend)
            return (
                f"Leading batch shape {query.shape}; one shared scalar plan\n{scalar}\n{cost}\n"
                + _workspace(planned, query)
                + "\n"
                + report.checks_summary(planned._assembled, cost)
            )
        return planned._explain(paths)

    def cost(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Cost:
        """Flops, stored entries and depth of the plan for these arguments; see `stx.cost`."""
        query, planned, paths, _, _ = self._inspect(args, kwargs)
        cost = planned._cost(labels=paths)
        return (
            _batch_cost(cost, query.shape, query.layout.backend)
            if isinstance(query, Batch)
            else cost
        )

    def diagram(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Diagram:
        """Draw the builder's plan, naming input slots from its arguments."""
        planned, names = self._display_inputs(args, kwargs)
        return planned.diagram(input_names=names)

    def program(self, /, *args: _P.args, **kwargs: _P.kwargs) -> ProgramText:
        """Show experimental, display-only SSA with the builder's argument names.

        All arguments go to the builder, and the inputs are labelled with the names of
        its parameters. For the ``checks``, ``derivative`` and label options, call
        `Plan.program` on the plan, ``self.plan(...).program(...)``, which also states
        what the text does and does not promise.

        Examples:
            >>> @stx.compute
            ... def solve(d, y):
            ...     return stx.solve(stx.diag(d, stx.positive_definite), y)
            >>> print(solve.program(np.ones(2), np.ones(2)))
            // checks omitted: use checks="full"
            program(d: f32[n], y: f32[n]) {  # n=2
              %0 = isfinite(d)  # n
              %1 = constant(dtype=f32, value=0)
              %2 = ne(d, %1)  # n
              %3 = logical_and(%0, %2)  # n
              %4 = constant(dtype=f32, value=1)
              %5 = where(%3, d, %4)  # n
              %6 = div(y, %5)  ! unresolved, positive_definite, residual, finite  # n
              return (%6)
            }
        """
        planned, names = self._display_inputs(args, kwargs)
        return planned.program(input_names=names)

    def _display_inputs(self, args, kwargs):
        _, planned, paths, slots, arguments = self._inspect(args, kwargs)
        labels = {id(value): name for value, name in arguments}
        defaults = report.input_labels(planned._assembled.graph, paths)
        direct = {i: labels[id(v)] for i, v in enumerate(slots) if id(v) in labels}
        return planned, unique_input_names(defaults, arguments=direct)


def _restore(function, options):
    return ComputeFunction(function, **options)


@dataclass(frozen=True, eq=False, init=False, repr=False)
class ComputeFunction(_ComputePolicy[_P]):
    """A query builder that runs its queries when called.

    It keeps the builder's name, signature and documentation, and exposes the
    builder's results, plan, explanation, cost, diagram and program for the same arguments.
    Use `fn.with_checks("fast")` for a separate callable that skips residual verification.
    The original callable retains its check level and failure policy.
    Decorating a function in a class body makes it a method: `model.f(x)`,
    `Model.f(model, x)` and, for `__call__`, `model(x)` give the builder its receiver
    first, and `argnums` counts only the arguments after it. Storing an existing
    compute function on a class, as an alias or a field default, leaves it unchanged.
    It copies and pickles like a function: by name where it is defined in a module or
    class, and with its instance when bound.
    """

    _original: "ComputeFunction | None"
    _owner: type | None
    _receives: bool

    def __init__(
        self,
        function,
        *,
        checks: Literal["full", "fast"] | None = None,
        verify_residuals: bool | None = None,
        errors: Literal["nan", "raise", "warn"] | None = None,
        rules: Rules = default_rules,
        limits: Limits = Limits(),
        optimize: Literal["forward", "joint"] = "forward",
        argnums=None,
        _original=None,
    ):
        super().__init__(
            function,
            errors=_error_policy(errors) if errors is not None else None,
            verify_residuals=_verification(checks, verify_residuals),
            rules=rules,
            limits=limits,
            optimize=optimize,
            argnums=argnums,
        )
        object.__setattr__(self, "_original", _original)
        # Where pickling finds this function, and whether a class-level call
        # takes a receiver. Only `__set_name__` changes them.
        object.__setattr__(self, "_owner", None)
        object.__setattr__(self, "_receives", False)

    @property
    def checks(self) -> Literal["full", "fast"]:
        """The static check level used for execution and inspection."""
        return "full" if self.verify_residuals else "fast"

    def with_checks(self, level: Literal["full", "fast"]) -> "ComputeFunction[_P]":
        """Return a builder with its own static check level, suitable for separate JITs.

        Fast mode skips residual verification but retains breakdown, promise
        and finiteness checks and the same failure policy.
        Bind `fast_fn = fn.with_checks("fast")` outside loops to reuse the
        `jax.jit` compilation cache.
        """
        if level is None:
            raise ValueError('checks must be "full" or "fast"')
        enabled = _verification(level, None)
        if enabled == self.verify_residuals:
            return self
        if self._original is not None:
            return self._original
        options = dict(self._options, verify_residuals=enabled)
        return ComputeFunction(self.build_queries, _original=self, **options)

    def __call__(self, /, *args: _P.args, **kwargs: _P.kwargs) -> Any:
        return self._execute(*args, **kwargs)

    @property
    def _is_method(self) -> bool:
        """Whether a class body defined this builder, or the one this variant switches."""
        definition = self if self._original is None else self._original
        return self._receives or definition._receives

    def _receiver(self, args, kwargs):
        """Separate the receiver, given first or by its parameter name, from the rest."""
        if args:
            return args[0], args[1:], kwargs
        first = next(iter(signature(self.build_queries).parameters.values()), None)
        if first is not None and first.kind is Parameter.POSITIONAL_OR_KEYWORD:
            if first.name in kwargs:
                rest = dict(kwargs)
                return rest.pop(first.name), args, rest
        raise TypeError(f"{self.__name__}() missing its receiver, the first argument")

    def _builder(self, args, kwargs):
        if not self._is_method:
            return self.build_queries, args, kwargs
        receiver, args, kwargs = self._receiver(args, kwargs)
        return MethodType(self.build_queries, receiver), args, kwargs

    def _captured(self, args, kwargs):
        if not self._is_method:
            return super()._captured(args, kwargs)
        receiver, args, kwargs = self._receiver(args, kwargs)
        return self._bound(receiver, args, **kwargs)

    def _bound(self, instance, args, /, **kwargs):
        return run_captured(self._capture, instance, args, kwargs)

    def __set_name__(self, owner, name):
        # Pickling looks the function up where a class first stored it, or in the
        # class that `@dataclass(slots=True)` builds in place of that class.
        current = self._owner
        if current is None or (current.__module__, current.__qualname__) == (
            owner.__module__,
            owner.__qualname__,
        ):
            object.__setattr__(self, "_owner", owner)
            object.__setattr__(self, "_attribute", name)
        # Only a builder defined in this class body is a method. An alias in another
        # class, or a field default, must not shift its arguments.
        if self.__qualname__.rpartition(".")[0] == owner.__qualname__:
            object.__setattr__(self, "_receives", True)

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        return _BoundComputeFunction(self, instance)

    @property
    def _options(self):
        return {
            "errors": self._values_errors,
            "verify_residuals": self.verify_residuals,
            "rules": self.rules,
            "limits": self.limits,
            "optimize": self.optimize,
            "argnums": self.argnums,
        }

    def __reduce__(self):
        if self._original is not None:
            return self._original.with_checks, (self.checks,)
        found = sys.modules.get(self.__module__)
        for part in self.__qualname__.split("."):
            found = getattr(found, part, None)
        if found is self:
            return self.__qualname__
        # Aliases and lambdas may only be addressable through their class.
        owner = self._owner
        if owner is not None and getattr(owner, self._attribute, None) is self:
            return getattr, (owner, self._attribute)
        return _restore, (self.build_queries, self._options)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def _definition_option(name):
    return property(lambda self: getattr(self._definition, name))


class _DefinitionModule:
    """`__module__` of a class, while each of its instances reports its definition's."""

    __slots__ = ("module",)

    def __init__(self, module: str):
        self.module = module

    def __get__(self, instance, owner=None):
        return self.module if instance is None else instance._definition.__module__

    def __set__(self, instance, value):
        raise AttributeError("__module__ of a bound compute function is read-only")


class _BoundComputeType(type):
    """A metaclass whose own `__module__` string hides `type.__module__`.

    `cls.__module__` then binds the entry in the class dictionary like any class
    attribute, so the class reports an exact `str` and pickles by reference.
    """


class _BoundComputeFunction(Generic[_P], metaclass=_BoundComputeType):
    """A compute function bound to an instance, as `model.f` or `model.__call__`.

    It calls and inspects the definition with the receiver given first, like a
    bound method, and holds nothing else. It is not a descriptor, so storing it
    on another class never binds it again. Calls under `torch.compile` reach the
    same captured boundary as `Model.f(model, x)`.
    """

    # JAX transformations keep weak references to the functions they transform.
    __slots__ = ("_definition", "_instance", "__weakref__")
    __module__ = _DefinitionModule(__module__)  # type: ignore[assignment]

    def __init__(self, definition: ComputeFunction[_P], instance: Any):
        self._definition = definition
        self._instance = instance

    # The definition's calls and inspection, with this builder.
    __call__ = _ComputePolicy._execute
    results = _ComputePolicy.results
    plan = _ComputePolicy.plan
    explain = _ComputePolicy.explain
    cost = _ComputePolicy.cost
    diagram = _ComputePolicy.diagram
    program = _ComputePolicy.program
    __repr__ = _ComputePolicy.__repr__
    _arguments = _ComputePolicy._arguments
    _build_and_plan = _ComputePolicy._build_and_plan
    _inspect = _ComputePolicy._inspect
    _display_inputs = _ComputePolicy._display_inputs

    errors = _definition_option("errors")
    verify_residuals = _definition_option("verify_residuals")
    checks = _definition_option("checks")
    rules = _definition_option("rules")
    limits = _definition_option("limits")
    optimize = _definition_option("optimize")
    argnums = _definition_option("argnums")
    _values_errors = _definition_option("_values_errors")
    __name__ = _definition_option("__name__")
    __doc__ = _definition_option("__doc__")
    __annotations__ = _definition_option("__annotations__")

    def __getattr__(self, name):
        # A class body cannot hold a `__qualname__` descriptor, so forward it here.
        if name == "__qualname__":
            return self._definition.__qualname__
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def build_queries(self) -> Callable[_P, Any]:
        """The builder bound to the instance."""
        return MethodType(self._definition.build_queries, self._instance)

    __wrapped__ = build_queries

    def _builder(self, args, kwargs):
        return self.build_queries, args, kwargs

    def _captured(self, args, kwargs):
        return self._definition._bound(self._instance, args, **kwargs)

    def with_checks(self, level: Literal["full", "fast"]) -> "_BoundComputeFunction[_P]":
        """The definition's variant at this check level, bound to the same instance."""
        return self._definition.with_checks(level).__get__(self._instance)

    def __reduce__(self):
        definition, instance = self._definition, self._instance
        name = getattr(definition, "_attribute", definition.__name__)
        if getattr(type(instance), name, None) is definition:
            return getattr, (instance, name)
        # A switched variant or a base method hidden by an override must
        # bind this exact definition, bypassing the receiver's lookup.
        return definition.__get__, (instance,)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self._definition.__get__(deepcopy(self._instance, memo))


@overload
def compute(
    queries: _QueryRoot[_Tree],
    /,
    *,
    optimize: Literal["forward", "joint"] = ...,
    wrt: tuple[Any, ...] | None = ...,
    rules: Rules | None = ...,
    library: Library | None = ...,
    limits: Limits = ...,
    checks: Literal["full", "fast"] | None = ...,
    verify_residuals: bool | None = ...,
    errors: Literal["nan", "raise", "warn"] = ...,
) -> Any: ...


@overload
def compute(
    queries: Callable[_P, _QueryRoot],
    /,
    *,
    optimize: Literal["forward", "joint"] = ...,
    argnums: int | tuple[int, ...] | None = ...,
    rules: Rules | None = ...,
    library: Library | None = ...,
    limits: Limits = ...,
    checks: Literal["full", "fast"] | None = ...,
    verify_residuals: bool | None = ...,
    errors: Literal["nan", "raise", "warn"] = ...,
) -> ComputeFunction[_P]: ...


@overload
def compute(
    *,
    optimize: Literal["forward", "joint"] = ...,
    argnums: int | tuple[int, ...] | None = ...,
    rules: Rules | None = ...,
    library: Library | None = ...,
    limits: Limits = ...,
    checks: Literal["full", "fast"] | None = ...,
    verify_residuals: bool | None = ...,
    errors: Literal["nan", "raise", "warn"] = ...,
) -> Callable[[Callable[_P, _QueryRoot]], ComputeFunction[_P]]: ...


def compute(
    queries=...,
    /,
    *,
    errors: Literal["nan", "raise", "warn"] = ...,  # type: ignore[assignment]
    checks: Literal["full", "fast"] | None = None,
    verify_residuals: bool | None = None,
    optimize: Literal["forward", "joint"] = "forward",
    argnums: int | tuple[int, ...] | None = None,
    wrt: tuple[Any, ...] | None = None,
    rules: Rules | None = None,
    library: Library | None = None,
    limits: Limits = Limits(),
):
    """Answer queries together, or decorate a function that builds them.

    Queries answered in one call share every factorization they have in common:
    `inv(K) @ y`, `logdet(K)` and `diagonal(inv(K))` cost one factorization of `K`.
    Under `jax.jit` the plan is made while JAX traces, so the compiled program holds
    only the chosen factorizations and later calls never plan again. Eager calls
    reuse a cached plan for the same structure.

    Stack `@stx.compute` under the framework's compiler: `@jax.jit`,
    `@eqx.filter_jit` or `@torch.compile(isolate_recompiles=True)` above it,
    or nothing on NumPy.

    Args:
        queries (QueryTree | Batch | Callable): A query, a tree of queries,
            a `stx.batch` or a function that returns one.
        errors: What a failed answer becomes. By default a failed floating-point or
            complex value is NaN and a failed integer or boolean value raises.
            ``"raise"`` raises `NumericalError` for any failure. ``"nan"`` asks for
            NaN everywhere, so a query with an integer or boolean value, which
            cannot hold NaN, is rejected with `ValueError` whatever its status.
            ``"warn"`` keeps the default behavior and emits a `RuntimeWarning`
            for concrete failures. Traced floating and complex results use
            pure NaN masking without a host callback.
        checks: ``"full"`` (default) verifies residuals. ``"fast"`` skips that
            test while retaining breakdown, promise and finiteness guards.
            Pass only one of `checks` and `verify_residuals`.
        verify_residuals: Check each direct solve against the operator as written.
            For each right-hand-side column the plan evaluates
            η = ‖b − Kx‖₂ / (M ‖x‖₂ + ‖b‖₂), where M ≤ ‖K‖₂ is a lower bound
            taken from the structure and stored entries, such as
            M = max(max |aᵢⱼ|, ‖A‖_F / √min(p, q)) for a stored p × q matrix.
            The column passes when η ≤ τ(n, dtype) = 8nε / (1 + 8n√ε), where n is
            the larger dimension and ε the machine epsilon of the returned dtype;
            τ increases with n and stays below √ε. Passing is a necessary condition
            for `OK`. The test concerns the backward error and gives no bound on
            the forward error. With `False` only this test is skipped, and an
            inexact value marked `OK` is still finite.
        optimize: Price evaluation alone (the default) or include one reverse
            pass with ``"joint"``.
        argnums: For a joint builder, the zero-based position or tuple of
            positions in its signature, excluding a bound receiver. Omit to
            price all differentiable inputs. Gradients remain available for
            unselected inputs.
        wrt: For a joint query, a tuple of bound operands such as ``(K,)``.
        rules: The rules to plan with.
        library: An explicit rule, kernel and codec selection.
        limits: The resources the plan may use. A plan that needs more is not
            considered.

    Returns:
        output (PyTree | ComputeFunction): A function input produces a `ComputeFunction`.
            Queries produce arrays on the inputs' backend in the shape of `queries`.
            Use `stx.results` to keep each status and diagnostics.

    Raises:
        PlanningError: Before anything runs, when no plan answers the queries within
            `limits`. The message names the missing promise or method that would
            give one.
        NumericalError: With ``errors="raise"``, or for a failed integer or boolean
            answer.
        ValueError: With ``errors="nan"`` and a query with an integer or boolean
            value.

    Examples:
        Queries answered in one call share their factorizations:

        >>> K = stx.diag(np.array([1.0, 2.0, 4.0]), stx.positive_definite)
        >>> x, logdet = stx.compute((stx.solve(K, np.ones(3)), stx.logdet(K)))
        >>> print(x, round(float(logdet), 4))
        [1.   0.5  0.25] 2.0794

        A decorated builder takes and returns arrays, and composes with `jax.jit`:

        >>> import jax
        >>> @jax.jit
        ... @stx.compute
        ... def terms(d, U, y):
        ...     K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
        ...     return stx.inv(K) @ y, stx.logdet(K)
        >>> x, logdet = terms(np.ones(3), np.ones((3, 1)), np.ones(3))
        >>> print(x, round(float(logdet), 4))
        [0.25 0.25 0.25] 1.3863

        ``optimize="joint"`` ranks plans by the forward work plus one reverse pass
        with respect to the arguments in ``argnums``:

        >>> @stx.compute(optimize="joint", argnums=0)
        ... def log_volume(d):
        ...     return stx.logdet(stx.diag(d, stx.positive_definite))
        >>> print(jax.grad(log_volume)(np.array([1.0, 2.0, 4.0])))
        [1.   0.5  0.25]
    """
    verify_residuals = _verification(checks, verify_residuals)
    rules, _ = select(library, rules, None, default_rules)
    policy = _error_policy(errors)
    if queries is ... or _is_builder(queries):
        if wrt is not None:
            raise ValueError("wrt selects bound query operands. Use argnums on a builder")
        decorate = partial(
            ComputeFunction,
            optimize=optimize,
            argnums=argnums,
            errors=policy,
            verify_residuals=verify_residuals,
            rules=rules,
            limits=limits,
        )
        return decorate if queries is ... else decorate(queries)
    if argnums is not None:
        raise ValueError("argnums selects builder parameters. Use wrt on a bound query")
    planned = plan(
        queries,
        optimize=optimize,
        wrt=wrt,
        verify_residuals=verify_residuals,
        rules=rules,
        limits=limits,
    )
    return planned(queries, errors=errors)


def _is_builder(queries):
    return callable(queries) and not isinstance(
        queries, (Operator, Query, Batch, Mapping, tuple, list)
    )


@overload
def results(
    queries: Query | TensorNetwork,
    /,
    *,
    optimize: Literal["forward", "joint"] = ...,
    wrt: tuple[Any, ...] | None = ...,
    rules: Rules | None = ...,
    library: Library | None = ...,
    limits: Limits = ...,
    checks: Literal["full", "fast"] | None = ...,
    verify_residuals: bool | None = ...,
) -> Result[Any]: ...


@overload
def results(
    queries: tuple[Query, Query],
    /,
    *,
    optimize: Literal["forward", "joint"] = ...,
    wrt: tuple[Any, ...] | None = ...,
    rules: Rules | None = ...,
    library: Library | None = ...,
    limits: Limits = ...,
    checks: Literal["full", "fast"] | None = ...,
    verify_residuals: bool | None = ...,
) -> tuple[Result[Any], Result[Any]]: ...


@overload
def results(
    queries: tuple[Query, Query, Query],
    /,
    *,
    optimize: Literal["forward", "joint"] = ...,
    wrt: tuple[Any, ...] | None = ...,
    rules: Rules | None = ...,
    library: Library | None = ...,
    limits: Limits = ...,
    checks: Literal["full", "fast"] | None = ...,
    verify_residuals: bool | None = ...,
) -> tuple[Result[Any], Result[Any], Result[Any]]: ...


@overload
def results(
    queries: tuple[Query, Query, Query, Query],
    /,
    *,
    optimize: Literal["forward", "joint"] = ...,
    wrt: tuple[Any, ...] | None = ...,
    rules: Rules | None = ...,
    library: Library | None = ...,
    limits: Limits = ...,
    checks: Literal["full", "fast"] | None = ...,
    verify_residuals: bool | None = ...,
) -> tuple[Result[Any], Result[Any], Result[Any], Result[Any]]: ...


@overload
def results(
    queries: tuple[Query, ...],
    /,
    *,
    optimize: Literal["forward", "joint"] = ...,
    wrt: tuple[Any, ...] | None = ...,
    rules: Rules | None = ...,
    library: Library | None = ...,
    limits: Limits = ...,
    checks: Literal["full", "fast"] | None = ...,
    verify_residuals: bool | None = ...,
) -> tuple[Result[Any], ...]: ...


@overload
def results(
    queries: list[_Q],
    /,
    *,
    optimize: Literal["forward", "joint"] = ...,
    wrt: tuple[Any, ...] | None = ...,
    rules: Rules | None = ...,
    library: Library | None = ...,
    limits: Limits = ...,
    checks: Literal["full", "fast"] | None = ...,
    verify_residuals: bool | None = ...,
) -> list[Result[Any]]: ...


@overload
def results(
    queries: Mapping[_K, Query],
    /,
    *,
    optimize: Literal["forward", "joint"] = ...,
    wrt: tuple[Any, ...] | None = ...,
    rules: Rules | None = ...,
    library: Library | None = ...,
    limits: Limits = ...,
    checks: Literal["full", "fast"] | None = ...,
    verify_residuals: bool | None = ...,
) -> dict[_K, Result[Any]]: ...


@overload
def results(
    queries: _QueryRoot[_Tree],
    /,
    *,
    optimize: Literal["forward", "joint"] = ...,
    wrt: tuple[Any, ...] | None = ...,
    rules: Rules | None = ...,
    library: Library | None = ...,
    limits: Limits = ...,
    checks: Literal["full", "fast"] | None = ...,
    verify_residuals: bool | None = ...,
) -> ResultTree: ...


def results(
    queries: _QueryRoot,
    /,
    *,
    checks: Literal["full", "fast"] | None = None,
    verify_residuals: bool | None = None,
    optimize: Literal["forward", "joint"] = "forward",
    wrt: tuple[Any, ...] | None = None,
    rules: Rules | None = None,
    library: Library | None = None,
    limits: Limits = Limits(),
) -> ResultTree:
    """Answer queries and keep each answer's status and diagnostics.

    The plan is the one `stx.compute` would use; only the return value differs.
    A `Result` is a PyTree of arrays, so it passes through `jax.jit` and `jax.vmap`.

    Args:
        queries: A query or a tree of queries (tuple, list or dict), or a
            `stx.batch`. For a function decorated with `@stx.compute`, call its
            `results` method instead.
        checks: ``"full"`` (default) verifies residuals. ``"fast"`` skips that
            test while retaining breakdown, promise and finiteness guards.
            Pass only one of `checks` and `verify_residuals`.
        verify_residuals: Check each direct solve's backward error against the
            operator as written, with the test described for `compute`.
        optimize: Price evaluation alone (the default) or include one reverse
            pass with ``"joint"``.
        wrt: In joint mode, price the selected inputs. Pass a tuple of bound
            operands such as ``(b,)``. Omit for all differentiable
            inputs. This hint leaves supported gradients available.
        rules: The rules to plan with.
        library: An explicit rule, kernel and codec selection.
        limits: The resources the plan may use.

    Returns:
        A `Result` for each query, in the shape of `queries`.

    Raises:
        PlanningError: When no plan answers the queries within `limits`.
        TypeError: If `queries` is a function.

    Examples:
        A zero pivot leaves the solve `UNRESOLVED`, and its value is NaN:

        >>> answer = stx.results(stx.solve(stx.diag(np.array([2.0, 0.0])), np.ones(2)))
        >>> print(answer.status_name, answer.value)
        UNRESOLVED [nan nan]
        >>> answer = stx.results(stx.solve(stx.diag(np.array([2.0, 4.0])), np.ones(2)))
        >>> print(answer)
        Result(value=(2,) float32, status=OK, backward_error=0, residual_norm=0, rhs_norm=1.41)
    """
    verify_residuals = _verification(checks, verify_residuals)
    rules, _ = select(library, rules, None, default_rules)
    if _is_builder(queries):
        raise TypeError("decorate with @stx.compute and call fn.results(...)")
    planned = plan(
        queries,
        optimize=optimize,
        wrt=wrt,
        verify_residuals=verify_residuals,
        rules=rules,
        limits=limits,
    )
    return planned.results(queries)


def plan(
    queries: _QueryRoot[_Tree],
    /,
    *,
    checks: Literal["full", "fast"] | None = None,
    verify_residuals: bool | None = None,
    optimize: Literal["forward", "joint"] = "forward",
    wrt: tuple[Any, ...] | None = None,
    rules: Rules | None = None,
    library: Library | None = None,
    limits: Limits = Limits(),
    names: Mapping[Any, str] | Sequence[tuple[Any, str]] = (),
    tune: bool = False,
    tune_candidates: int = 5,
    tune_repeats: int = 5,
    cache: str | Path | None = None,
) -> "Plan":
    """A reusable `Plan` for these queries, made without reading array values.

    A plan depends on the shapes, dtypes, structure and promises of the queries,
    never on their values, so one plan answers every set of arrays of that
    structure: `plan(queries).results(other_queries)`.

    Args:
        queries: A query, a tree of queries, or a `stx.batch`.
        checks: ``"full"`` (default) verifies residuals. ``"fast"`` skips that
            test while retaining breakdown, promise and finiteness guards.
            Pass only one of `checks` and `verify_residuals`.
        verify_residuals: Check each direct solve's backward error against the
            operator as written, with the test described for `compute`.
        optimize: Price evaluation alone (the default) or include one reverse
            pass with ``"joint"``.
        wrt: In joint mode, price the selected inputs. Pass a tuple of bound
            operands such as ``(b,)``. Omit for all differentiable
            inputs. This hint leaves supported gradients available.
        rules: The rules to plan with.
        library: An explicit rule, kernel and codec selection.
        limits: The resources the plan may use.
        names: Labels for operators and right-hand sides in a `PlanningError`, as a
            mapping or as `(object, name)` pairs when an object is unhashable.
        tune: Forward only. Time feasible candidates on the given arrays instead of ranking
            them by the cost model. Tuning runs on the arrays' current device,
            excludes warmup, and keeps the smallest median time. It never changes
            global settings or the static plan cache. Tune outside JAX
            transformations; `jax.jit` can then close over the returned plan.
        tune_candidates: How many candidates to time.
        tune_repeats: How many timed runs per candidate.
        cache: A directory in which static plans persist as versioned JSON.

    Returns:
        The plan. Its `results` method answers queries of this structure, and its
        `explain`, `cost`, `diagram` and `program` methods describe the computation.

    Raises:
        PlanningError: When no plan answers the queries within `limits`.
        SearchBudgetExceeded: When the search stops at `Limits.search_budget`.

    Examples:
        A plan made for one diagonal answers another of the same shape and dtype:

        >>> K = stx.diag(np.array([1.0, 2.0]), stx.positive_definite)
        >>> plan = stx.plan(stx.solve(K, np.ones(2)))
        >>> K2 = stx.diag(np.array([4.0, 8.0]), stx.positive_definite)
        >>> print(plan(stx.solve(K2, np.ones(2))))
        [0.25  0.125]
        >>> print(plan.results(stx.solve(K2, np.ones(2))).status_name)
        OK
    """
    verify_residuals = _verification(checks, verify_residuals)
    rules, _ = select(library, rules, None, default_rules)
    if not isinstance(tune, bool):
        raise TypeError("tune must be a bool")
    if isinstance(queries, Batch) and tune:
        raise ValueError("Tune a scalar query before mapping its plan over a batch")
    structure, arrays = separate_inputs(queries)
    objective = operands(structure, arrays, optimize, wrt)
    return _choose(
        queries,
        structure,
        arrays,
        objective,
        rules,
        limits,
        verify_residuals,
        names=names,
        tune=tune,
        cache=cache,
        tune_candidates=tune_candidates,
        tune_repeats=tune_repeats,
    )


def _choose(
    queries,
    structure,
    arrays,
    objective,
    rules,
    limits,
    verify_residuals,
    *,
    names=(),
    builder_arguments=None,
    tune=False,
    cache=None,
    tune_candidates=5,
    tune_repeats=5,
):
    mask = objective.mask
    if tune and mask is not None:
        raise ValueError("tune=True measures forward execution only and cannot rank joint plans")

    def resolve_names(graph):
        if builder_arguments is not None:
            return _named_paths(graph, arrays, builder_arguments(), builder=True)
        return _named_paths(graph, arrays, names)

    def checked(planned):
        if mask is not None:
            planned = _requested_plan(planned, objective)
        if isinstance(queries, Batch):
            planned._check_batch_work(prod(queries.shape), resolve_names=resolve_names)
        return planned

    if not tune:

        def build():
            return _static_plan(
                structure, rules, limits, verify_residuals, mask, resolve_names=resolve_names
            )

        if cache is not None:
            from ..serialization.plans import load_or_save_plan, plan_cache_key

            key = plan_cache_key(structure, limits, verify_residuals, rules, mask=mask)
            return checked(load_or_save_plan(cache, key, build, rules=rules, mask=mask))
        return checked(build())
    with _diagnose_plan(resolve_names):
        return tune_plan(
            structure,
            arrays,
            rules,
            limits,
            verify_residuals,
            tune_candidates=tune_candidates,
            tune_repeats=tune_repeats,
            make_runner=_compile_plan.__wrapped__,
            calibrate_hardware=calibrate_hardware,
        )


def _static_plan(structure, rules, limits, verify_residuals, mask=None, *, resolve_names=None):
    with _diagnose_plan(resolve_names):
        return by_name(structure.backend).plan_static(
            _bound_plan, structure, rules, limits, verify_residuals, mask
        )


def _bound_plan(structure, rules, limits, verify_residuals, mask):
    # Resolve and fingerprint the binding outside Dynamo, before the cache lookup.
    backend = by_name(structure.backend)
    return _compile_plan(
        structure, rules, limits, verify_residuals, backend.default_dtype, rules.bind(backend), mask
    )


def to_dense(
    a: Operator,
    /,
    *,
    rules: Rules | None = None,
    library: Library | None = None,
    limits: Limits | None = None,
) -> Any:
    """Return the checked matrix of an operator, forming it through its shorter side.

    With no limits, allow up to 1,000,000 formed entries (8 MB in float64).
    To allow larger arrays, pass an explicit `Limits(max_dense_entries=...)`.
    A stored dense array retains its native backend and precision unless a backend
    was selected. Under JAX transformations a failed status raises on execution.
    Use `results(dense_entries(a))` to work with the status as an array.

    Examples:
        >>> M = stx.kron(stx.diag(np.array([1.0, 2.0])), stx.dense(np.ones((1, 2))))
        >>> print(stx.to_dense(M))
        [[1. 1. 0. 0.]
         [0. 0. 2. 2.]]
    """
    with storage_backend(a.matrix if isinstance(a, Dense) else None):
        return compute(
            dense_entries(a),
            rules=rules,
            library=library,
            limits=Limits(max_dense_entries=1_000_000) if limits is None else limits,
            errors="raise",
        )


def explain(
    queries: _QueryRoot[_Tree],
    /,
    *,
    names: Mapping[Any, str] | Sequence[tuple[Any, str]] = (),
    brief: bool = False,
    derivative: Literal["reverse", "forward", "hvp", "hessian"] | None = None,
    checks: Literal["full", "fast"] | None = None,
    verify_residuals: bool | None = None,
    optimize: Literal["forward", "joint"] = "forward",
    wrt: tuple[Any, ...] | None = None,
    rules: Rules | None = None,
    library: Library | None = None,
    limits: Limits = Limits(),
) -> str:
    """The rule tree of the plan for these queries, as text.

    Each line names one rule, the operator it applies to, and the queries that
    share it, as in ``cholesky (K) [shared by solve(K, y), logdet(K)]``. Every
    rule name is a row of the rules catalog.

    Args:
        queries: A query, a tree of queries, or a `stx.batch`.
        names: Labels for operators and right-hand sides, as a mapping or as
            `(object, name)` pairs when an object is unhashable.
        brief: Print the rule tree only, without rule statements, sources and
            promises.
        derivative: Show the ``"reverse"``, ``"forward"``, ``"hvp"`` or ``"hessian"``
            program, compiled without numerical execution.
        checks: ``"full"`` (default) verifies residuals. ``"fast"`` skips that
            test while retaining breakdown, promise and finiteness guards.
            Pass only one of `checks` and `verify_residuals`.
        verify_residuals: Check each direct solve's backward error against the
            operator as written, with the test described for `compute`.
        optimize: Price evaluation alone (the default) or include one reverse
            pass with ``"joint"``.
        wrt: In joint mode, price the selected inputs. Pass a tuple of bound
            operands such as ``(b,)``. Omit for all differentiable
            inputs. This hint leaves supported gradients available.
        rules: The rules to plan with.
        library: A composed selection shared with execution and plan loading.
        limits: The resources the plan may use.

    Returns:
        The explanation.

    Examples:
        >>> K = stx.diag(np.array([1.0, 2.0]), stx.positive_definite)
        >>> y = np.ones(2)
        >>> print(stx.explain((stx.solve(K, y), stx.logdet(K)), brief=True))
        solve(K, y)
          solve_diagonal  (K)
        logdet(K)
          logdet_congruent  (K)
            logabsdet_unitary  (the basis of K)

        Arrays are unhashable, so name them with ``(object, name)`` pairs:

        >>> print(stx.explain(stx.solve(K, y), names=[(K, "D"), (y, "b")], brief=True))
        solve(D, b)
          solve_diagonal  (D)
    """
    planned = plan(
        queries,
        names=names,
        checks=checks,
        optimize=optimize,
        wrt=wrt,
        rules=rules,
        library=library,
        limits=limits,
        verify_residuals=verify_residuals,
    )
    if isinstance(queries, Batch):
        paths = _named_paths(planned._assembled.graph, queries.arrays, names) if names else None
        text = planned._explain(paths, brief=True, derivative=derivative)
        if not brief:
            stages = _batch_cost(
                planned._cost(paths=paths, derivative=derivative, batch=queries),
                queries.shape,
                queries.layout.backend,
            )
            text += f"\n{stages}\n" + _workspace(planned, queries)
            text += "\n" + report.checks_summary(planned._assembled, stages)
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
    derivative: Literal["reverse", "forward", "hvp", "hessian"] | None = None,
    checks: Literal["full", "fast"] | None = None,
    verify_residuals: bool | None = None,
    optimize: Literal["forward", "joint"] = "forward",
    wrt: tuple[Any, ...] | None = None,
    rules: Rules | None = None,
    library: Library | None = None,
    limits: Limits = Limits(),
) -> Cost:
    """Flops, stored entries and depth of the plan for these queries, per stage.

    The stages are the shared factorization, each query, and the checks. With
    `names`, each size is also given as a formula in the named dimensions.

    Args:
        queries: A query, a tree of queries, or a `stx.batch`.
        names: Labels for operators and right-hand sides, as a mapping or as pairs,
            as in ``[(A, "m"), (b, "b")]``, when an object is unhashable.
        derivative: Price ``"reverse"``, ``"forward"``, ``"hvp"`` or ``"hessian"``,
            compiled without execution. Reverse work uses the same three-times
            estimate as forward directional regions.
        checks: ``"full"`` (default) verifies residuals. ``"fast"`` skips that
            test while retaining breakdown, promise and finiteness guards.
            Pass only one of `checks` and `verify_residuals`.
        verify_residuals: Count the residual checks of direct solves, as described
            for `compute`.
        optimize: Price evaluation alone (the default) or include one reverse
            pass with ``"joint"``.
        wrt: In joint mode, price the selected inputs. Pass a tuple of bound
            operands such as ``(b,)``. Omit for all differentiable
            inputs. This hint leaves supported gradients available.
        rules: The rules to plan with.
        library: A composed selection shared with execution and plan loading.
        limits: The resources the plan may use.

    Returns:
        The cost, printable as a table.

    Examples:
        Naming an operator by a dimension gives each entry as a formula in it:

        >>> K = stx.diag(np.ones(1000), stx.positive_definite)
        >>> y = np.ones(1000)
        >>> print(stx.cost(stx.solve(K, y), names=[(K, "n"), (y, "b")]))
        stage       |     flops | stored entries | depth
        solve(K, b) |  12 n + 3 |       10 n + 7 |    15
        checks      | 27 n + 54 |      17 n + 78 |    81
        n = 1000
    """
    planned = plan(
        queries,
        names=names,
        checks=checks,
        optimize=optimize,
        wrt=wrt,
        rules=rules,
        library=library,
        limits=limits,
        verify_residuals=verify_residuals,
    )
    paths = (
        _named_paths(planned._assembled.graph, separate_inputs(queries)[1], names)
        if names
        else None
    )
    result = planned._cost(
        paths=paths, derivative=derivative, batch=queries if isinstance(queries, Batch) else None
    )
    return (
        _batch_cost(result, queries.shape, queries.layout.backend)
        if isinstance(queries, Batch)
        else result
    )


__all__ = ["batch", "compute", "plan", "results", "to_dense", "explain", "cost", "default_rules"]
