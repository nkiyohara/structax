"""Execution policy for domain functions and bound domain methods."""

import sys
from functools import update_wrapper, wraps
from inspect import Parameter, signature
from typing import Any, Literal, get_args, get_origin

from ..backends import can_capture_implicit, capturing_graph, run_domain
from ..result import Result, values


def validate_errors(errors):
    if errors not in ("nan", "raise"):
        raise ValueError('errors must be "nan" or "raise"')


class DomainFunction:
    """Expose a checked computation as both a value call and a results call."""

    def __init__(self, function):
        self._classmethod = isinstance(function, classmethod)
        function = function.__func__ if self._classmethod else function
        update_wrapper(self, function)
        self._instance = None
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
            policy = Literal["nan", "raise"]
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
    def results(self):
        """The original status-bearing function, bound to the same receiver."""
        return self.__wrapped__

    def __set_name__(self, owner, name):
        self._unbound_method = not self._classmethod
        self._set_signature()
        parameters = list(self.__signature__.parameters.values())
        self._bound_signature = self.__signature__.replace(parameters=parameters[1:])

    def __get__(self, instance, owner=None):
        if instance is None and not self._classmethod:
            return self
        bound = object.__new__(type(self))
        bound.__dict__.update(self.__dict__)
        bound.__wrapped__ = self.results.__get__(owner if self._classmethod else instance, owner)
        bound.__signature__ = self._bound_signature
        bound._instance = None if self._classmethod else instance
        bound._unbound_method = False
        return bound

    def __call__(self, /, *args, **kwargs):
        return run_domain(self._evaluate, args, kwargs)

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
        return values(self.results(*args, **kwargs), errors=errors)

    def __repr__(self):
        sig = signature(self.results)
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

    def __call__(self, /, *args, **kwargs):
        if capturing_graph() and kwargs.get("errors", "nan") == "nan":
            kwargs.pop("errors", None)
            return self.results(*args, **kwargs).value
        return super().__call__(*args, **kwargs)


def implicit_function(function):
    callback_name = next(iter(signature(function).parameters))

    @wraps(function)
    def checked(*args, **kwargs):
        if capturing_graph():
            callback = args[0] if args else kwargs[callback_name]
            initial = args[1] if len(args) > 1 else kwargs["x0"]
            if not can_capture_implicit(callback, initial, kwargs):
                return run_domain(function, args, kwargs)
        return function(*args, **kwargs)

    return _ImplicitFunction(checked)
