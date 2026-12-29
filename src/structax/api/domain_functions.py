"""Execution policy for domain functions and bound domain methods."""

import sys
from functools import update_wrapper, wraps
from inspect import Parameter, signature
from typing import Any, Literal, get_args, get_origin

from ..backends import (
    can_capture_implicit,
    capturing_graph,
    dynamo_compiling,
    run_domain,
    run_domain_fullgraph,
)
from ..result import Result, values


def validate_errors(errors):
    if errors not in ("nan", "raise", "warn"):
        raise ValueError('errors must be "nan", "raise" or "warn"')


def _eval_bound(function, takes_errors, receiver, /, *args, **kwargs):
    if takes_errors:
        errors = kwargs.get("errors", "nan")
    else:
        errors = kwargs.pop("errors", None)
    if errors is None:
        errors = receiver.errors
    validate_errors(errors)
    return values(function(receiver, *args, **kwargs), errors=errors)


def _eval_classmethod(function, takes_errors, owner, /, *args, **kwargs):
    if takes_errors:
        errors = kwargs.get("errors", "nan")
    else:
        errors = kwargs.pop("errors", "nan")
    validate_errors(errors)
    return values(function(owner, *args, **kwargs), errors=errors)


def _eval_free(function, takes_errors, unbound_method, /, *args, **kwargs):
    receiver = (args[0] if args else kwargs.get("self")) if unbound_method else None
    if takes_errors:
        errors = kwargs.get("errors", "nan")
    else:
        errors = kwargs.pop("errors", None if receiver is not None else "nan")
    if receiver is not None and errors is None:
        errors = receiver.errors
    validate_errors(errors)
    return values(function(*args, **kwargs), errors=errors)


class _BoundDomainFunction:
    """Lightweight bound descriptor for Dynamo tracing without copying __dict__."""

    __slots__ = ("_descriptor", "_instance", "_owner")

    def __init__(self, descriptor, instance, owner):
        self._descriptor = descriptor
        self._instance = instance
        self._owner = owner

    @property
    def results(self):
        return self._call_results

    def _call_results(self, /, *args, **kwargs):
        target = self._owner if self._descriptor._classmethod else self._instance
        return run_domain_fullgraph(self._descriptor._function, (target, *args), kwargs)

    def __call__(self, /, *args, **kwargs):
        if self._descriptor._classmethod:
            return run_domain(
                _eval_classmethod,
                (self._descriptor._function, self._descriptor._takes_errors, self._owner, *args),
                kwargs,
            )
        return run_domain(
            _eval_bound,
            (self._descriptor._function, self._descriptor._takes_errors, self._instance, *args),
            kwargs,
        )


class DomainFunction:
    """Expose a checked computation as both a value call and a results call."""

    _capture_results = True
    __wrapped__: Any
    __qualname__: str

    def __init__(self, function):
        self._classmethod = isinstance(function, classmethod)
        function = function.__func__ if self._classmethod else function
        update_wrapper(self, function)
        self._function = function
        self._descriptor = self
        self._instance = None
        self._owner = None
        self._unbound_method = False
        self._checked_signature = signature(function, eval_str=True)
        self._takes_errors = "errors" in self._checked_signature.parameters
        self._set_signature()

    def _set_signature(self):
        sig = self._checked_signature
        checked_type = sig.return_annotation
        raw_type = get_args(checked_type)[0] if get_origin(checked_type) is Result else Any
        parameters = list(sig.parameters.values())
        if not self._takes_errors:
            insertion = len(parameters)
            if parameters and parameters[-1].kind == Parameter.VAR_KEYWORD:
                insertion -= 1
            policy = Literal["nan", "raise", "warn"]
            parameters.insert(
                insertion,
                Parameter(
                    "errors",
                    Parameter.KEYWORD_ONLY,
                    default=None if self._unbound_method else "nan",
                    annotation=policy | None if self._unbound_method else policy,
                ),
            )
        self.__signature__ = sig.replace(parameters=parameters, return_annotation=raw_type)
        self.__annotations__ = {
            p.name: p.annotation for p in parameters if p.annotation is not Parameter.empty
        } | {"return": raw_type}

    @property
    def results(self) -> Any:
        """The original status-bearing function, bound to the same receiver."""
        if self._capture_results and dynamo_compiling():
            return self._call_results
        return self.__wrapped__

    def _call_results(self, /, *args, **kwargs):
        if self._instance is not None:
            return run_domain_fullgraph(self._function, (self._instance, *args), kwargs)
        if self._classmethod and self._owner is not None:
            return run_domain_fullgraph(self._function, (self._owner, *args), kwargs)
        return run_domain_fullgraph(self._function, args, kwargs)

    def __set_name__(self, owner, name):
        self._unbound_method = not self._classmethod
        self._set_signature()
        parameters = list(self.__signature__.parameters.values())
        self._bound_signature = self.__signature__.replace(parameters=parameters[1:])

    def __get__(self, instance, owner=None):
        if instance is None and not self._classmethod:
            return self
        if self._capture_results and dynamo_compiling():
            return _BoundDomainFunction(self, None if self._classmethod else instance, owner)
        bound = object.__new__(type(self))
        bound.__dict__.update(self.__dict__)
        bound._descriptor = self
        bound.__wrapped__ = self.__wrapped__.__get__(
            owner if self._classmethod else instance, owner
        )
        bound.__signature__ = self._bound_signature
        bound._instance = None if self._classmethod else instance
        bound._owner = owner if self._classmethod else None
        bound._unbound_method = False
        return bound

    def __call__(self, /, *args, **kwargs):
        if dynamo_compiling():
            if self._instance is not None:
                return run_domain(
                    _eval_bound,
                    (
                        self._descriptor._function,
                        self._descriptor._takes_errors,
                        self._instance,
                        *args,
                    ),
                    kwargs,
                )
            if self._classmethod and self._owner is not None:
                return run_domain(
                    _eval_classmethod,
                    (
                        self._descriptor._function,
                        self._descriptor._takes_errors,
                        self._owner,
                        *args,
                    ),
                    kwargs,
                )
            return run_domain(
                _eval_free,
                (
                    self._descriptor._function,
                    self._descriptor._takes_errors,
                    self._unbound_method,
                    *args,
                ),
                kwargs,
            )
        return run_domain(self._evaluate, args, kwargs, allow_fullgraph=False)

    def _evaluate(self, /, *args, **kwargs):
        receiver = self._instance
        if self._unbound_method:
            receiver = args[0] if args else kwargs.get("self")
        if self._takes_errors:
            errors = kwargs.get("errors", "nan")
        else:
            errors = kwargs.pop("errors", None if receiver is not None else "nan")
        if receiver is not None and errors is None:
            errors = receiver.errors
        validate_errors(errors)
        return values(self.__wrapped__(*args, **kwargs), errors=errors)

    def __repr__(self):
        sig = signature(self.__wrapped__)
        parameters = [p.replace(annotation=Parameter.empty) for p in sig.parameters.values()]
        display = sig.replace(parameters=parameters, return_annotation=Parameter.empty)
        module = self.__module__
        parent = module.rpartition(".")[0]
        owner = self.__qualname__.partition(".")[0]
        if owner in getattr(sys.modules.get(parent), "__all__", ()):
            module = parent
        return f"<domain function {module}.{self.__qualname__}{display}>"


def domain_function(function):
    """Decorate a function that returns a status-bearing answer."""
    return DomainFunction(function)


class _ImplicitFunction(DomainFunction):
    """Implicit solvers provide their own capture path and already mask failures."""

    _capture_results = False

    def __call__(self, /, *args, **kwargs):
        if capturing_graph() and kwargs.get("errors", "nan") == "nan":
            kwargs.pop("errors", None)
            return self.results(*args, **kwargs).value
        return super().__call__(*args, **kwargs)


def implicit_function(function):
    @wraps(function)
    def checked(*args, **kwargs):
        if capturing_graph():
            initial = args[1] if len(args) > 1 else kwargs["x0"]
            if not can_capture_implicit(initial, kwargs):
                return run_domain(function, args, kwargs, allow_fullgraph=False)
        return function(*args, **kwargs)

    return _ImplicitFunction(checked)
