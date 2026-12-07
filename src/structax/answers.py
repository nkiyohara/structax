"""What a computation returns: a value, its status, and what was measured.

The contract is short. A value whose status is not `OK` is NaN, so a wrong number never
looks right; an exact integer value, which cannot hold NaN, is zero instead, and its
status is what says it failed. `OK` means:

- for a direct solve `inv(K) @ b`: the backward error ‖b − K x‖ / (‖K‖ ‖x‖ + ‖b‖) is
  at the level of rounding, with K applied by its own definition as you wrote it, not
  through the factors the plan used, and ‖K‖ bounded from its structure; for a map
  known only by its action ‖K x‖ stands in for ‖K‖ ‖x‖, which is stricter;
- for an iterative method you named: ‖b − K x‖ ≤ rtol ‖b‖ + atol, rechecked on K as
  you wrote it;
- for a quantity read from factors, such as a log determinant: every factor used was
  resolved in working precision, and every promise the plan could verify held;
- for an estimator you named: the estimate was computed, and `standard_error` says how
  good it is.

A status is about the whole answer, or, with several right-hand sides, about each
column, when the method keeps the columns apart.

Every inexact answer marked `OK` is finite. This output check remains active with
`check=False`, which disables only the optional residual verification.

What `OK` never means is that Structax changed the problem to make it solvable.
"""

import enum
from dataclasses import dataclass, fields
from typing import Any, Generic, TypeVar

import numpy as np

from .backends import backend_of, canonical_dtype
from .fields import Structured

Array = Any
T = TypeVar("T")


class Status(enum.IntEnum):
    """The outcome of one answer, in order of severity. The worst one wins.

    Each status calls for a different remedy: iterate longer or precondition, raise the
    precision or reformulate, fix the model or the promise.
    """

    OK = 0
    NOT_CONVERGED = 1  # a named iterative method missed its tolerance
    UNRESOLVED = 2  # not confirmable in this precision: near-singular, cancelled, non-finite
    VIOLATED = 3  # a promise or a requirement of the query is false for these values


_remedies = {
    Status.NOT_CONVERGED: "Increase max_iterations or improve the preconditioner.",
    Status.UNRESOLVED: "Use higher precision or reformulate the operator.",
    Status.VIOLATED: "Check the operator's promises and the query's requirements.",
}


def _failed_status(code, diagnostics=None):
    status = Status(int(code))
    parts = diagnostics._parts() if diagnostics is not None else ()
    details = ", ".join((status.name, *parts))
    raise RuntimeError(f"Structax result failed with {details}. {_remedies[status]}")


def _dtype(value):
    return canonical_dtype(value if hasattr(value, "dtype") else type(value))


def _summary(value):
    if isinstance(value, tuple):
        return "(" + ", ".join(map(_summary, value)) + ("," if len(value) == 1 else "") + ")"
    return f"{tuple(getattr(value, 'shape', ()))} {_dtype(value)}"


def _concrete_reduction(value, reduce):
    scalar = reduce(value)
    if not backend_of(scalar).is_concrete(scalar):
        # A transformation can trace an operation on a closed-over concrete array.
        scalar = reduce(np.asarray(value.tolist()))
    return scalar.item()


def _status_text(status):
    shape = getattr(status, "shape", ())
    if backend_of(status).is_concrete(status) and all(shape):
        if isinstance(status, int) or _dtype(status).kind in "iu":
            code = int(_concrete_reduction(status, lambda s: s.max()) if shape else status)
            try:
                name = Status(code).name
            except ValueError:
                name = str(code)
            return f"{tuple(shape)} (worst {name})" if shape else name
    return _summary(status)


@dataclass(frozen=True, repr=False)
class Diagnostics(Structured):
    """What was measured while answering. A field that does not apply is NaN.

    `backward_error` is `‖b − A x‖ / (‖A‖ ‖x‖ + ‖b‖)` for a solve, per column, with
    ‖A‖ bounded from the structure, or ‖A x‖ in place of ‖A‖ ‖x‖ when no bound is known.
    `iterations` counts the steps of an iterative method. `standard_error` is the
    estimated standard deviation of a randomized estimate.
    """

    backward_error: Array
    iterations: Array
    standard_error: Array
    error_indicator: Array = float("nan")

    def _parts(self):
        parts = []
        for field in fields(self):
            value = getattr(self, field.name)
            text = _summary(value)
            kind = _dtype(value).kind
            if backend_of(value).is_concrete(value) and kind in "iuf":
                if getattr(value, "shape", ()):
                    if kind == "f" and _concrete_reduction(value, lambda v: (v != v).all()):
                        continue
                else:
                    scalar = value.item() if hasattr(value, "item") else value
                    if scalar != scalar:
                        continue
                    text = f"{scalar:.3g}" if kind == "f" else str(scalar)
            parts.append(f"{field.name}={text}")
        return parts

    def __repr__(self):
        return f"Diagnostics({', '.join(self._parts())})"


@dataclass(frozen=True, repr=False)
class Result(Structured, Generic[T]):
    """The answer to one query.

    `status` has one entry per column for a query with several right-hand sides, and is
    a scalar otherwise. `status_name` displays the name of a concrete scalar status.
    A `Result` is a pytree of arrays, so it passes through `jit` and `vmap`.
    """

    value: T
    status: Array
    diagnostics: Diagnostics

    def __repr__(self):
        parts = [f"value={_summary(self.value)}", f"status={_status_text(self.status)}"]
        return f"Result({', '.join((*parts, *self.diagnostics._parts()))})"

    @property
    def status_name(self) -> str | None:
        """The enum name of a concrete scalar status, or None for arrays and tracers."""
        if not getattr(self.status, "shape", ()) and backend_of(self.status).is_concrete(
            self.status
        ):
            return Status(int(self.status)).name
        return None

    @property
    def ok(self) -> Array:
        """Whether every entry of `status` is `OK`."""
        ok = self.status == Status.OK
        return ok if isinstance(ok, bool) else ok.all()

    def unwrap(self) -> T:
        """Return the value, raising on failure. Under JAX the check runs on execution."""
        backend = backend_of(self.status)
        if not backend.is_concrete(self.status):
            backend.check_traced_status(self.status, _failed_status)
            return self.value
        shape = getattr(self.status, "shape", ())
        if shape and 0 in shape:
            return self.value
        code = _concrete_reduction(self.status, lambda s: s.max()) if shape else int(self.status)
        if code:
            _failed_status(code, self.diagnostics)
        return self.value
