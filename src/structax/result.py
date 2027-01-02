"""What a computation returns: a value, its status, and what was measured.

By default, failed floating-point and complex values are masked with NaN.
A failed integer or boolean answer raises `NumericalError`. Use `stx.results(...)`
to inspect the status array alongside the value. `OK` means:

- for a fully checked solve `inv(K) @ b`: the backward error ‖b − K x‖ / (‖K‖ ‖x‖ + ‖b‖) is
  at the level of rounding, with K applied by its own definition as you wrote it, not
  through the factors the plan used, and ‖K‖ bounded from its structure; for a map
  known only by its action ‖K x‖ stands in for ‖K‖ ‖x‖, which is stricter;
- for an iterative method you named: ‖b − K x‖ ≤ rtol ‖b‖ + atol, rechecked on K as
  you wrote it;
- for a quantity read from factors, such as a log determinant: every factor used was
  resolved in working precision, and every promise the plan could verify held;
- for an estimator you named, the estimate was computed. Sampling uncertainty can be
  unknown even when the estimate is finite. In particular, randomized XTrace and XDiag
  report the spread of correlated samples in `sample_spread` and NaN in `standard_error`.

A status is about the whole answer, or, with several right-hand sides, about each
column, when the method keeps the columns apart.

Every inexact answer marked `OK` is finite. This output check remains active with
`verify_residuals=False`, which disables only the optional residual verification.

What `OK` never means is that Structax changed the problem to make it solvable.
"""

import enum
import inspect
import warnings
from collections.abc import Callable, Mapping
from dataclasses import KW_ONLY, InitVar, dataclass, fields, is_dataclass
from dataclasses import field as dataclass_field
from functools import wraps
from types import MemberDescriptorType
from typing import Any, ClassVar, Generic, Literal, NamedTuple, Protocol, TypeVar

import numpy as np
from array_api_compat import numpy as np_api

from .errors import NumericalError
from .fields import (
    PyTreeNode,
    ShapeOnlyArray,
    copy_structure,
    dataclass_fields,
    is_structure,
    literal_key,
    map_container,
    static,
    status_metadata,
)

Array = Any
T = TypeVar("T")


class _Host:
    """Operations needed before backend registration for plain NumPy results."""

    @staticmethod
    def is_concrete(value):
        return True

    @staticmethod
    def is_compiling():
        return False

    @staticmethod
    def asarray(x, *, like):
        return np.asarray(x)

    @staticmethod
    def assert_status(status, message, fail):
        code = np.max(status, initial=0)
        if code:
            fail(code)


def _no_checkify(status, message):
    raise RuntimeError("checkify requires the JAX backend")


class _Trees(Protocol):
    def tree_leaves(self, tree: Any, is_leaf: Callable | None = None) -> list[Any]: ...
    def tree_flatten_with_path(
        self, tree: Any, is_leaf: Callable | None = None
    ) -> tuple[list[tuple[Any, Any]], Any]: ...
    def keystr(self, keys: Any) -> str: ...
    def tree_unflatten(self, treedef: Any, leaves: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class ResultRuntime:
    """Backend operations installed as a single immutable result policy."""

    native_backend_of: Callable[[Any], Any] = lambda value: _Host
    array_namespace: Callable[..., Any] = lambda *args: np_api
    canonical_dtype: Callable[[Any], np.dtype | str] = np.dtype
    status_reference: Callable[[Any], Any] = lambda codes: None
    tree: _Trees | None = None
    checkify: Callable[[Any, str], None] = _no_checkify
    flatten: Callable[[Any], Any] = lambda node: None
    run_handle: Callable = lambda function, args, *, shared_only: function(*args)
    run_nodes: Callable = lambda function, tree: function(tree)
    is_shape_spec: Callable[[Any], bool] = lambda value: False


_runtime = ResultRuntime()
_prepare: Callable[[], None] | None = None


def defer_result_runtime(prepare: Callable[[], None]) -> None:
    """Let the public API register hand-built results without a backend dependency here."""
    global _prepare
    _prepare = prepare


def install_result_runtime(runtime: ResultRuntime) -> None:
    """Publish a complete policy when loading the backend registry."""
    global _runtime
    _runtime = runtime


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


def _valid_codes(status):
    """Status codes with each value outside `Status` counted as `VIOLATED`.

    Apply this before a reduction, where an `OK` lane would hide a negative code.
    """
    if isinstance(status, int):
        return int(status) if 0 <= status <= Status.VIOLATED else int(Status.VIOLATED)
    xp = _runtime.array_namespace(status)
    valid = (status >= 0) & (status <= int(Status.VIOLATED))
    return xp.where(valid, status, int(Status.VIOLATED))


def _host_array(value):
    # Concrete diagnostics may live on an accelerator or require gradients.
    return np.asarray(value.tolist() if hasattr(value, "tolist") else value)


def _failure_message(status, diagnostics, path, codes=None, tolerance=None):
    parts = [status.name]
    if codes is not None and len(getattr(codes, "shape", ())):
        failed = np.argwhere(_host_array(codes) != 0)
        indices = failed[:8].tolist() if failed.shape[1] > 1 else failed[:8, 0].tolist()
        parts.append(f"failed columns={len(failed)}, indices={indices}")
    error = diagnostics.backward_error
    if error is not None and _is_concrete(error):
        measured = _host_array(error)
        finite = measured[np.isfinite(measured)]
        if finite.size:
            worst = float(finite.max())
            detail = f"backward_error={worst:.6g}"
            if tolerance is not None:
                comparison = ">" if worst > tolerance else "<="
                detail += f" {comparison} tol={tolerance:.6g}"
            parts.append(detail)
    parts.extend(p for p in diagnostics._parts() if not p.startswith("backward_error="))
    location = f" at {path}" if path else ""
    return f"Structax result failed{location} with {', '.join(parts)}. {_remedies[status]}"


def _failed_status(code, diagnostics, path, codes=None, tolerance=None):
    status = Status(int(code))
    raise NumericalError(
        _failure_message(status, diagnostics, path, codes, tolerance),
        status=status,
        diagnostics=diagnostics,
    )


def _dtype(value):
    return _runtime.canonical_dtype(value if hasattr(value, "dtype") else type(value))


def _summary(value):
    if value is None or isinstance(value, (Result, Diagnostics)):
        return repr(value)
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{key!r}: {_summary(child)}" for key, child in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(_summary, value)) + "]"
    if isinstance(value, PyTreeNode):
        return (
            type(value).__name__
            + "("
            + ", ".join(
                f"{field.name}={_summary(getattr(value, field.name))}"
                for field in dataclass_fields(type(value))
                if not field.metadata.get("static")
            )
            + ")"
        )
    if isinstance(value, tuple):
        return "(" + ", ".join(map(_summary, value)) + ("," if len(value) == 1 else "") + ")"
    if not hasattr(value, "shape") and not is_structure(value) and _runtime.tree is not None:
        leaves = _runtime.tree.tree_leaves(value, is_leaf=lambda v: isinstance(v, Result))
        if any(leaf is not value for leaf in leaves):
            return type(value).__name__ + "(" + ", ".join(map(_summary, leaves)) + ")"
    return f"{tuple(getattr(value, 'shape', ()))} {_dtype(value)}"


def _is_concrete(value):
    if isinstance(value, (int, float, complex, np.generic)):
        return True
    return _runtime.native_backend_of(value).is_concrete(value)


def _concrete_reduction(value, reduce):
    scalar = reduce(value)
    if not _is_concrete(scalar):
        # A transformation can trace an operation on a closed-over concrete array.
        scalar = reduce(np.asarray(value.tolist()))
    return scalar.item()


def _worst_code(status):
    """The worst code of a concrete, nonempty status."""
    if getattr(status, "shape", ()):
        return _concrete_reduction(
            status, lambda s: _runtime.array_namespace(s).max(_valid_codes(s))
        )
    return _valid_codes(int(status))


def _status_text(status):
    shape = getattr(status, "shape", ())
    if _is_concrete(status) and all(shape):
        if isinstance(status, int) or _dtype(status).kind in "iu":
            name = Status(_worst_code(status)).name
            return f"{tuple(shape)} (worst {name})" if shape else name
    return _summary(status)


@dataclass(frozen=True, repr=False)
class Diagnostics(PyTreeNode):
    """What was measured while answering. Unavailable measurements are NaN or None.

    `backward_error` is `‖b − A x‖ / (‖A‖ ‖x‖ + ‖b‖)` for a solve, per column, with
    ‖A‖ bounded from the structure, or ‖A x‖ in place of ‖A‖ ‖x‖ when no bound is known.
    `iterations` counts the steps of an iterative method. `standard_error` is the
    estimated standard deviation of a randomized estimate. `sample_spread` is the
    empirical standard deviation across correlated leave-one-out values. It can
    vanish even when the estimate is inaccurate. `stability_margin` is
    the signed stability gap of a Riccati solution, positive on the stable side.

    These are rounded measurements and prove nothing on their own. In exact arithmetic, let
    η be the backward error with ‖A‖ itself and r = b − A x. A relative perturbation of A
    and b explains x exactly when it is at least η
    (`Structax.ErrorBounds.TwoSided.explains_iff` and `backward_isLeast`), and η ≤ 1
    (`Structax.ErrorBounds.TwoSided.backward_le_one`). Enclosures of ‖A‖, ‖x‖, ‖b‖ and ‖r‖
    enclose η (`Structax.ErrorBounds.TwoSided.backward_enclosure`), where an upper bound
    on ‖A‖ cannot give the upper side
    (`Structax.ErrorBounds.TwoSided.upper_scale_alone`). The solution error is at least
    ‖r‖ / ‖A‖ (`Structax.ErrorBounds.TwoSided.forward_lower`). A bound on it from above
    needs the smallest singular value (`Structax.ErrorBounds.TwoSided.forward_upper`), and
    `Structax.ErrorBounds.TwoSided.forward_enclosure` gives both sides. Magnitudes are
    enclosed through their squares
    (`Structax.ErrorBounds.TwoSided.root_enclosure`). An enclosure passes a tolerance
    (`Structax.ErrorBounds.TwoSided.certified_pass`), fails it
    (`Structax.ErrorBounds.TwoSided.certified_fail` and `backward_refuted`) or leaves it
    open (`Structax.ErrorBounds.TwoSided.unresolved_iff`).

    Such an enclosure can come from integer arithmetic on the stored bits. A finite pattern
    denotes an integer times a power of two
    (`Structax.ErrorBounds.Dyadic.decode_normal` and `decode_subnormal`).
    `Structax.ErrorBounds.Dyadic.residual_sound` encloses ‖r‖ by its exact square, and
    `Structax.ErrorBounds.Dyadic.forward_sound` divides it by both norm bounds without
    rounding a quotient.
    """

    backward_error: Array = float("nan")
    iterations: Array = float("nan")
    standard_error: Array = float("nan")
    error_indicator: Array = float("nan")
    residual_norm: Array = float("nan")
    rhs_norm: Array = float("nan")
    condition_estimate: Array = float("nan")
    sample_spread: Any = None
    stability_margin: Any = None
    origin: str | None = static(default=None)

    def __post_init__(self):
        if _prepare is not None:
            _prepare()

    def _parts(self):
        parts = []
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "origin":
                if value:
                    parts.append(f"origin={value!r}")
                continue
            if value is None:
                continue
            text = _summary(value)
            kind = _dtype(value).kind
            if _is_concrete(value) and kind in "iuf":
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

    def _concrete(self):
        """Measurements that can safely be retained by a backend's host callback."""
        return Diagnostics(
            **{
                name: value
                for name in DIAGNOSTIC_FIELDS
                if (value := getattr(self, name)) is not None and _is_concrete(value)
            },
            origin=self.origin,
        )


DiagnosticName = Literal[
    "backward_error",
    "iterations",
    "standard_error",
    "sample_spread",
    "error_indicator",
    "residual_norm",
    "rhs_norm",
    "condition_estimate",
    "stability_margin",
]
DIAGNOSTIC_FIELDS = frozenset(
    field.name for field in fields(Diagnostics) if not field.metadata.get("static")
)


class _MaskOrigin:
    """The record that `dataclasses.replace` copies, true if its value is masked.

    Without a record, it is a caller's own ``_masked=True``.
    """

    __slots__ = ("record",)

    def __init__(self, record):
        self.record = record

    def __bool__(self):
        return self.record is None or self.record._premasked


def _remember_mask(record, value):
    """Keep a `_masked` argument in `_premasked` until `__post_init__` reads it.

    An outer constructor may have stored the argument of its caller already. The default
    of an inner constructor or hook, None or False, must not erase it.
    """
    if value is None or (not value and isinstance(record._premasked, _MaskOrigin)):
        return
    object.__setattr__(record, "_premasked", value)


class _MaskArgument:
    """The `_masked` constructor argument, which a record keeps only as `_premasked`.

    `dataclasses.replace` reads each argument that the caller omits from the source
    record. Reading this one names the source, so the constructor can tell a copied
    mask from an explicit ``_masked=True``. The class attribute is the default, None.
    """

    def __get__(self, record, owner=None):
        return None if record is None else _MaskOrigin(record)

    def __set__(self, record, value):
        # A handwritten constructor can assign every argument before `__post_init__`.
        _remember_mask(record, value)


def _without_mask_argument(hook):
    """Let a subclass define `__post_init__` without naming the `_masked` argument."""

    @wraps(hook)
    def __post_init__(self, *arguments):
        if type(self).__post_init__ is not __post_init__:
            # A further subclass has called this hook through super().
            return hook(self, *arguments)
        # The constructor of `Result` reads the argument from its own slot. A handwritten
        # constructor calls the hook without one.
        if arguments:
            _remember_mask(self, arguments[0])
        hook(self, *arguments[1:])
        object.__setattr__(self, "_premasked", self._premasked is True)

    return __post_init__


def _with_mask_arguments(constructor):
    """Let a handwritten constructor ignore the private arguments that `replace` copies."""
    parameters = inspect.signature(constructor).parameters
    open_ended = any(item.kind is item.VAR_KEYWORD for item in parameters.values())
    dropped = tuple(
        name for name in ("_masked", "_event_axis") if not (open_ended or name in parameters)
    )

    @wraps(constructor)
    def __init__(self, *arguments, **options):
        private = {name: options.pop(name, None) for name in dropped}
        masked = private.get("_masked", options.get("_masked"))
        event = private.get("_event_axis")
        stated = private.get("_masked")
        _remember_mask(self, _MaskOrigin(None) if stated is True else stated)
        constructor(self, *arguments, **options)
        object.__setattr__(self, "_premasked", self._premasked is True)
        if event is not None:
            # As in `__post_init__`, a column role or new roles drop the copied layout.
            axes = self.status_axes
            copied = not isinstance(masked, _MaskOrigin) or axes == masked.record.status_axes
            if copied and axes[-1:] != ("column",):
                object.__setattr__(self, "_event_axis", event)

    return __init__


@dataclass(frozen=True, repr=False)
class Result(PyTreeNode, Generic[T]):
    """The answer to one query.

    `status` has one entry per column for a query with several right-hand sides, and is
    a scalar otherwise. `status_name` displays the name of a concrete scalar status.
    Independent ``stx.batch`` axes prefix values, statuses and measured diagnostics;
    a multi-RHS solve therefore has status shape ``(*batch_shape, k)``.
    ``status_axes`` records batch dimensions followed by a possible column dimension.
    A `Result` is a pytree of arrays, so it passes through `jit` and `vmap`.
    External transforms preserve these logical roles but do not expose their
    output permutation. Use leading axes for the canonical layout. Floating
    and complex arrays with column status are masked at construction, so
    `values` also works with nonleading mapped output axes.
    ``dataclasses.replace`` masks again when it changes the value, the status or its
    axes, and reads the new arrays in the canonical layout.
    """

    value: T
    status: Array = dataclass_field(metadata=status_metadata(lambda _: len(Status)))
    diagnostics: Diagnostics
    _: KW_ONLY
    # Pass True only if the value already carries the failures of this status.
    _masked: InitVar[Any] = _MaskArgument()
    # Derived by the constructor, so `replace` cannot pass it on by itself.
    _premasked: bool = static(init=False, default=False, repr=False, compare=False)
    # The one value axis that `status` lacks, counted from the end, for batch axes
    # that do not lead the value. Read it through `_lane_shape`.
    _event_axis: int | None = static(default=None, repr=False, compare=False)
    status_axes: tuple[Literal["batch", "column"], ...] = static(default=None)

    # Whether this class or a base defines its own constructor.
    _handwritten: ClassVar[bool] = False

    def __init_subclass__(cls, **options):
        super().__init_subclass__(**options)
        # The dataclass decorator runs later and keeps a constructor written here.
        if "__init__" in cls.__dict__:
            setattr(cls, "__init__", _with_mask_arguments(cls.__dict__["__init__"]))
            setattr(cls, "_handwritten", True)
        hook = cls.__dict__.get("__post_init__")
        if hook is not None and "_masked" not in inspect.signature(hook).parameters:
            setattr(cls, "__post_init__", _without_mask_argument(hook))

    def __post_init__(self, _masked=None):
        if _prepare is not None:
            _prepare()
        _remember_mask(self, _masked)
        _masked = self._premasked
        source = _masked.record if isinstance(_masked, _MaskOrigin) else None
        object.__setattr__(self, "_premasked", bool(_masked))
        if source is not None and self._event_axis is None:
            # A handwritten constructor may not accept the layout that goes with the mask.
            object.__setattr__(self, "_event_axis", source._event_axis)
        # Mapped transforms prepend axes and retain the original static roles.
        shape = tuple(getattr(self.status, "shape", ()))
        axes = self.status_axes
        if axes is None:
            # Preserve positional construction for hand-written results.
            value = tuple(getattr(self.value, "shape", ()))
            column = bool(
                shape
                and value
                and len(value) > len(shape)
                and (*value[: len(shape) - 1], value[-1]) == shape
                and (len(value) == len(shape) + 1 or value[: len(shape)] != shape)
            )
            axes = ("batch",) * (len(shape) - int(column)) + (("column",) if column else ())
            object.__setattr__(self, "status_axes", axes)
        elif (
            not isinstance(axes, tuple)
            or len(axes) != len(shape)
            or any(role != "batch" for role in axes[:-1])
            or axes
            and axes[-1] not in ("batch", "column")
        ):
            raise ValueError("status_axes must label each status axis as batch or a final column")

        if axes[-1:] == ("column",) or (source is not None and axes != source.status_axes):
            # A column role and new roles both describe the canonical layout.
            object.__setattr__(self, "_event_axis", None)

        # Mask before vmap can move the axes, even for a prebuilt result.
        # The static _premasked flag must agree across eager and traced branches.
        if (
            source is not None
            and self._premasked
            and not (
                self.value is source.value
                and self.status is source.status
                and self.status_axes == source.status_axes
            )
        ):
            # The copied mask describes the source, not the replaced fields.
            object.__setattr__(self, "_premasked", False)
            object.__setattr__(self, "value", _map_results(self, "mask"))
            object.__setattr__(self, "_premasked", True)
        elif (
            not self._premasked
            and axes[-1:] == ("column",)
            and (dtype := getattr(self.value, "dtype", None)) is not None
            and _runtime.array_namespace(self.value).isdtype(
                dtype, ("real floating", "complex floating")
            )
        ):
            object.__setattr__(self, "value", _nan_leaf(self.value, self, "output"))
            object.__setattr__(self, "_premasked", True)

    def __setstate__(self, state):
        """Restore a pickle or a copy, including one that stored `_masked` itself."""
        attributes, slots = state if isinstance(state, tuple) else (state, None)
        values = {**(attributes or {}), **(slots or {})}
        if "_masked" in values:
            values["_premasked"] = bool(values.pop("_masked"))
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def _restore_axes(self):
        """Keep the column role when a PyTree transform changes the batch rank."""
        rank = getattr(self.status, "ndim", None)
        if self.status_axes is not None and isinstance(rank, int) and rank != len(self.status_axes):
            column = self.status_axes[-1:] == ("column",) and rank > 0
            roles = ("batch",) * (rank - int(column)) + (("column",) if column else ())
            object.__setattr__(self, "status_axes", roles)

    def __repr__(self):
        parts = [f"value={_summary(self.value)}", f"status={_status_text(self.status)}"]
        return f"Result({', '.join((*parts, *self.diagnostics._parts()))})"

    @property
    def status_name(self) -> str | None:
        """The enum name of a concrete scalar status, or None for arrays and tracers."""
        if not getattr(self.status, "shape", ()) and _is_concrete(self.status):
            return Status(_worst_code(self.status)).name
        return None

    @property
    def ok(self) -> Array:
        """Whether every entry of `status` is `OK`."""
        ok = self.status == int(Status.OK)
        return ok if isinstance(ok, bool) else ok.all()

    def unwrap(self, *, mode: Literal["auto", "host", "checkify", "assert"] = "auto") -> T:
        """Return the value with a host, functional JAX, or backend assertion check.

        ``auto`` checks concrete statuses on the host and traced statuses through the
        active backend's runtime check. ``host`` requires concrete status. Transform
        ``checkify`` with ``jax.experimental.checkify.checkify`` before compiling or
        exporting it. ``assert`` uses PyTorch assertions, NumPy assertions, or a JAX
        debug callback.
        """
        return self._unwrap(mode, path=None)

    def _unwrap(self, mode, path, tolerance=None, *, warn=False):
        if mode not in ("auto", "host", "checkify", "assert"):
            raise ValueError("unwrap mode must be 'auto', 'host', 'checkify', or 'assert'")
        message = "Structax result failed"
        if path:
            message += f" at {path}"
        if self.diagnostics.origin:
            message += f" at {self.diagnostics.origin}"
        if mode == "checkify":
            _runtime.checkify(self.status, message)
            return self.value
        if mode == "assert":
            diagnostics = self.diagnostics._concrete()
            _runtime.native_backend_of(self.status).assert_status(
                _valid_codes(self.status),
                message,
                lambda code: _failed_status(code, diagnostics, path),
            )
            return self.value
        if not _is_concrete(self.status):
            if mode == "auto":
                diagnostics = self.diagnostics._concrete()
                _runtime.native_backend_of(self.status).check_traced_status(
                    _valid_codes(self.status), lambda code: _failed_status(code, diagnostics, path)
                )
                return self.value
            raise RuntimeError(
                "unwrap(mode='host') requires a concrete status; use mode='checkify' "
                "with checkify.checkify, or mode='assert' inside a transformation"
            )
        shape = getattr(self.status, "shape", ())
        if shape and 0 in shape:
            return self.value
        code = _worst_code(self.status)
        if code:
            if warn:
                message = _failure_message(
                    Status(int(code)), self.diagnostics, path, self.status, tolerance
                )
                warnings.warn(
                    message + " Inspect with stx.results(...) or pass errors='raise'.",
                    RuntimeWarning,
                    stacklevel=5,
                )
            else:
                _failed_status(code, self.diagnostics, path, self.status, tolerance)
        return self.value


class _Check(NamedTuple):
    status: Any
    column: bool


def _stored_field(kind, name):
    # Never read a computed attribute to decide whether a record is checked. Class
    # dictionaries hold the descriptor itself, and Dynamo can trace this lookup where
    # it cannot trace inspect.getattr_static.
    for base in kind.__mro__:
        if name in base.__dict__:
            descriptor = base.__dict__[name]
            return not hasattr(descriptor, "__get__") or isinstance(
                descriptor, (MemberDescriptorType, type(_Check.status))
            )
    return True


def _status_fields(node, *, recovering=True):
    """A foreign field named status can also hold unrelated application data."""
    if isinstance(node, Result):
        return ("status",)
    kind = type(node)
    names: tuple[str, ...] = ()
    if is_dataclass(node):
        names = tuple(
            item.name
            for item in fields(node)
            if not item.metadata.get("static")
            and (item.metadata.get("status") or item.name == "status")
            and _stored_field(kind, item.name)
            and (
                item.metadata.get("status")
                or recovering
                or _integer_status(getattr(node, item.name))
            )
        )
    elif isinstance(node, tuple) and "status" in getattr(kind, "_fields", ()):
        if _stored_field(kind, "status") and (
            recovering or _integer_status(getattr(node, "status"))
        ):
            names = ("status",)
    return names


def _children(node, computed):
    """Status inspection also sees storage inside opaque value projections."""
    if isinstance(node, (tuple, list)):
        return node
    # A native dataclass flattener could itself evaluate a computed descriptor.
    if not isinstance(node, PyTreeNode) and not computed:
        native = _runtime.flatten(node)
        if native is not None:
            return native[0]
    if is_dataclass(node):
        return [
            getattr(node, f.name)
            for f in fields(node)
            if not f.metadata.get("static") and (not computed or f.name != "status")
        ]
    return ()


def _stored_checks(tree, *, recovering=False):
    if _runtime.tree is None and _prepare is not None:
        _prepare()
    checks: dict[tuple, _Check] = {}

    def visit(node, path):
        if node is None or isinstance(node, (bool, int, float, complex, str, bytes)):
            return
        # A foreign record may also expose a dtype. Only skip native arrays.
        if isinstance(node, (np.ndarray, np.generic)) or (
            not is_dataclass(node)
            and hasattr(node, "dtype")
            and _runtime.status_reference((node,)) is node
        ):
            return
        # Graph capture can fail on a missing class attribute. These exact
        # types have known layouts, but subclasses still need inspection.
        kind = type(node)
        computed = False
        if kind not in (Result, Diagnostics, tuple, list, dict):
            computed = not _stored_field(kind, "status")
            if recovering and (computed or getattr(kind, "_unevaluated_checks", False)):
                raise TypeError(
                    "recover requires stored statuses and cannot read a computed status"
                )
        if is_structure(node):
            return
        names = _status_fields(node, recovering=recovering)
        codes = [getattr(node, name) for name in names]
        for code in getattr(node, "stored_statuses", ()):
            if all(code is not other for other in codes):
                codes.append(code)
        if codes:
            column = getattr(node, "status_axes", ())[-1:] == ("column",)
            for index, code in enumerate(codes):
                checks[path, index] = _Check(code, column)
        # A mapping's iteration order is local to this tree. Use the same
        # keys as selection, without requiring an ordering on sibling keys.
        children = (
            node.items() if isinstance(node, Mapping) else enumerate(_children(node, computed))
        )
        for key, child in children:
            visit(child, (*path, key))

    visit(tree, ())
    return checks


def worst_status(tree, /):
    """Worst stored status in a tree, or OK when there are no checks.

    Includes stored checks inside opaque records and nested results. Static
    fields, computed properties and noninteger foreign status labels are
    ignored. Explicit checks require integers. Reductions stay on the array's
    backend.
    """
    codes: list[Any] = []
    for check in _stored_checks(tree).values():
        code = _status_array(check.status)
        if 0 in code.shape:
            continue
        codes.append(_runtime.array_namespace(code).max(_valid_codes(code)))
    like = _runtime.status_reference(codes)
    if like is not None:
        xp = _runtime.array_namespace(like)
        backend = _runtime.native_backend_of(like)
        return xp.max(xp.stack([backend.asarray(c, like=like) for c in codes]))
    return Status(max((int(c) for c in codes), default=int(Status.OK)))


def _integer_status(code):
    if isinstance(code, int):
        return not isinstance(code, bool)
    return hasattr(code, "dtype") and _runtime.array_namespace(code).isdtype(code.dtype, "integral")


def _status_array(code):
    if not _integer_status(code):
        raise TypeError("stored checks require integer status codes")
    return np.asarray(int(code)) if isinstance(code, int) else code


def _compatible(a, b):
    if a.shape != b.shape:
        raise ValueError("recover requires matching leaf shapes")
    if _runtime.native_backend_of(a) is not _runtime.native_backend_of(b):
        raise TypeError("recover requires matching array backends")
    if a.dtype != b.dtype:
        raise TypeError("recover requires matching leaf dtypes")
    left, right = getattr(a, "device", None), getattr(b, "device", None)
    if left is not None and right is not None and left != right:
        raise ValueError("recover requires matching devices")


def _host_scalar(value):
    return not value.shape and isinstance(value, (np.ndarray, np.generic))


def _acceptance(candidate, fallback):
    checks = _stored_checks(candidate, recovering=True)
    previous = _stored_checks(fallback, recovering=True)
    if not checks or checks.keys() != previous.keys():
        raise TypeError("recover requires matching trees with stored statuses")
    root = checks.get(((), 0))
    columns = len(checks) == 1 and root is not None and root.column
    ok = None
    for path, (code, column) in checks.items():
        other, axis = previous[path]
        if column != axis:
            raise ValueError("recover requires matching status axes and structure")
        status = _status_array(code)
        _compatible(status, _status_array(other))
        xp = _runtime.array_namespace(status)
        accepted = status == int(Status.OK)
        if column and not columns:
            accepted = xp.all(accepted, axis=-1)
        if ok is not None:
            if _host_scalar(ok):
                ok = _runtime.native_backend_of(accepted).asarray(ok, like=accepted)
            elif _host_scalar(accepted):
                accepted = _runtime.native_backend_of(ok).asarray(accepted, like=ok)
            _compatible(accepted, ok)
            accepted = accepted & ok
        ok = accepted
    return ok, columns


def recover(candidate: T, fallback: T, /) -> T:
    """Keep successful candidate lanes and take failed lanes from fallback.

    A single checked record with a final column status selects each column
    independently. A composite carry accepts a batch lane only when every
    stored check in that lane succeeds. Both inputs must have identical
    structure, static metadata, array shapes, dtypes, backends and devices.
    A computed status or distribution with unevaluated parameter checks anywhere
    in the carry raises TypeError without evaluation.

    Examples:
        >>> old = stx.Result(np.array(2.0), np.array(0), stx.Diagnostics())
        >>> trial = stx.Result(np.array(np.nan), np.array(3), stx.Diagnostics())
        >>> print(stx.recover(trial, old).unwrap())
        2.0
    """
    return _runtime.run_handle(_recover, (candidate, fallback), shared_only=True)


def _takes_every_field(result):
    """Whether the constructor of this record is generated from all of its fields."""
    kind = type(result)
    if kind is Result:
        return True
    # Dynamo reads the fields of an instance, but not those of a class.
    return (
        not kind._handwritten
        and kind.__dataclass_params__.init
        and all(item.init or item.name == "_premasked" for item in fields(result))
    )


def _recover(candidate, fallback):
    ok, columns = _acceptance(candidate, fallback)
    batch = tuple(ok.shape[:-1] if columns else ok.shape)
    mismatch = "recover requires identical PyTree structure and static metadata"

    def select(a, b, sharing=None, event=None):
        if not is_dataclass(a) and not isinstance(a, tuple) and hasattr(a, "dtype"):
            if not hasattr(b, "dtype") or is_dataclass(b):
                raise TypeError(mismatch)
            _compatible(a, b)
            shape = tuple(a.shape)
            lanes = tuple(ok.shape)
            if event is not None and len(shape) == len(lanes) + 1:
                shape = (*shape[:event], *shape[len(shape) + event + 1 :])
            if shape[: len(batch)] != batch:
                raise ValueError("every leaf must have the batch prefix; try vmap over recover")
            if columns and (a.ndim <= len(batch) or a.shape[-1] != ok.shape[-1]):
                raise ValueError("every dynamic leaf needs a matching final column axis")
            if sharing is not None:
                # Validate the alias bijection even for unchanged leaves.
                left, right, selected = sharing
                if left.setdefault(id(a), b) is not b or right.setdefault(id(b), a) is not a:
                    raise ValueError(mismatch)
            if a is b:
                return a
            # A host status or a factor with host inputs and native storage
            # can have a scalar predicate on a different backend from this pair.
            mask = ok
            if _host_scalar(ok):
                mask = _runtime.native_backend_of(a).asarray(ok, like=a)
            elif not ok.shape and isinstance(a, (np.ndarray, np.generic)):
                if _is_concrete(ok):
                    mask = _runtime.native_backend_of(a).asarray(ok, like=a)
                else:
                    # A traced predicate cannot be copied back to the host.
                    backend = _runtime.native_backend_of(ok)
                    a, b = backend.asarray(a, like=ok), backend.asarray(b, like=ok)
            xp = _runtime.array_namespace(a, mask)
            mask = xp.reshape(mask, _lane_shape(lanes, a.shape, column=columns, event=event))
            if sharing is None:
                return xp.where(mask, a, b)
            if id(a) not in selected:
                selected[id(a)] = xp.where(mask, a, b)
            return selected[id(a)]
        if type(a) is not type(b):
            raise TypeError(mismatch)
        if is_structure(a):
            if a is not b and literal_key(a) != literal_key(b):
                raise ValueError(mismatch)
            return a
        if isinstance(a, Mapping):
            if a.keys() != b.keys():
                raise TypeError(mismatch)
            return map_container(a, lambda key, child: select(child, b[key], sharing, event))
        statuses = _status_fields(a)
        if isinstance(a, (tuple, list)):
            if len(a) != len(b):
                raise TypeError(mismatch)
            if statuses:
                names = getattr(type(a), "_fields", ())
                return type(a)(
                    *(
                        select(_status_array(x), _status_array(y), sharing, event)
                        if name in statuses
                        else select(x, y, sharing, event)
                        for name, x, y in zip(names, a, b, strict=True)
                    )
                )
            return map_container(a, lambda i, child: select(child, b[i], sharing, event))
        shared = getattr(type(a), "_preserve_sharing", False)
        if not isinstance(a, PyTreeNode) or shared:
            native = _runtime.flatten(a)
            if native is not None:
                other = _runtime.flatten(b)
                leaves, spec = native
                if other is None or spec != other[1]:
                    raise ValueError(mismatch)
                return spec.unflatten(
                    [select(x, y, None, event) for x, y in zip(leaves, other[0], strict=True)]
                )
            if shared and sharing is None:
                sharing = ({}, {}, {})
        if not is_dataclass(a):
            raise TypeError(mismatch)
        values = {}
        for f in fields(a):
            x, y = getattr(a, f.name), getattr(b, f.name)
            if f.metadata.get("static"):
                if x is not y and literal_key(x) != literal_key(y):
                    raise ValueError(mismatch)
                values[f.name] = x
            else:
                if f.name in statuses:
                    x, y = _status_array(x), _status_array(y)
                inner = event
                if isinstance(a, Result):
                    # Only the value has an event axis, not its status or measurements.
                    inner = a._event_axis if f.name == "value" else None
                values[f.name] = select(x, y, sharing, inner)
        # Graph capture needs ordinary constructors to return frozen records.
        # Operator constructors, conversely, may perform numerical checks.
        if isinstance(a, Diagnostics):
            return type(a)(**values)
        if isinstance(a, Result) and _takes_every_field(a):
            masked = values.pop("_premasked")
            return type(a)(**values, _masked=masked)
        result = object.__new__(type(a))
        for name, value in values.items():
            object.__setattr__(result, name, value)
        return result

    return select(candidate, fallback)


def stop_gradient(tree: T, /) -> T:
    """The same tree, held constant by every derivative.

    Each floating-point or complex array passes through the framework's own barrier,
    `jax.lax.stop_gradient` or `torch.Tensor.detach`, which blocks forward and reverse
    mode at every nesting level. Types, promises, statuses, NaNs and sharing are kept,
    and integers, random keys, `None` and Python literals are returned as they are.
    Nothing is copied, evaluated or refactored. A new array may share its storage
    with the original. NumPy has no derivatives, so its trees are returned unchanged.

    Only the returned tree is constant. In ``solve(stop_gradient(diag(d)), d)`` the
    right-hand side still carries the gradient of ``d``.

    Args:
        tree (PyTree): An array, an operator, a factor handle, a `Result`, a
            distribution, or a tuple, list, dict or registered PyTree of these.

    Raises:
        TypeError: For a query or a batch that has not been computed, a shape-only slice
            inside `stx.batch`, a leaf that is neither an array nor a literal, or a
            tree that mixes JAX and PyTorch arrays.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> def total(d):
        ...     return stx.compute(stx.solve(stx.stop_gradient(stx.diag(d)), d)).sum()
        >>> print(jax.grad(total)(jnp.array([2.0, 4.0])))
        [0.5  0.25]
    """
    if _prepare is not None:
        _prepare()
    return _runtime.run_nodes(_stop_gradient, tree)


_PENDING = {
    "query": "stop_gradient cannot hold a pending query constant. Stop its inputs, as in "
    "solve(stop_gradient(K), b), or stop the computed answer",
    "batch": "stop_gradient cannot hold a pending batch constant. Stop its arrays before "
    "stx.batch, or stop the computed answers",
}


def _stop_gradient(tree, *known):
    # One barrier for each source array keeps aliases together. A live use of the
    # same array elsewhere is never consulted, so it stays distinct. A compiler
    # adapter can supply pairs of nodes and stopped nodes that it has handled.
    stopped: dict[int, Any] = {id(node): (node, new, True) for node, new in known}
    families: dict[str, Any] = {}
    # Whether the node being visited holds a JAX or PyTorch array.
    native = False

    def visit(node, owned=False):
        nonlocal native
        if owned and is_structure(node):
            return node
        key = id(node)
        if key not in stopped:
            outer, native = native, False
            new = transform(node, owned)
            stopped[key] = (node, new, native)
            native = outer
        _, new, found = stopped[key]
        native = native or found
        return new

    def array(node):
        nonlocal native
        native = True
        backend = _runtime.native_backend_of(node)
        families[backend.name] = backend
        if len(families) > 1:
            raise TypeError("stop_gradient cannot mix JAX and PyTorch arrays in one tree")
        if _runtime.is_shape_spec(node) or _runtime.canonical_dtype(node) == "key":
            return node
        xp = _runtime.array_namespace(node)
        if xp.isdtype(node.dtype, ("real floating", "complex floating")):
            return backend.stop_gradient(node)
        return node

    def record(node):
        # Our own records can hold functions as literals. A result's value is the caller's.
        owned = not isinstance(node, Result)
        values, changed = {}, False
        # Dynamo reads the fields of an instance, but not those of a class.
        for item in fields(node):
            old = new = getattr(node, item.name)
            if not item.metadata.get("static"):
                new = visit(old, owned)
                changed = changed or new is not old
            values[item.name] = new
        if not changed:
            return node
        result = object.__new__(type(node))
        for name, value in values.items():
            object.__setattr__(result, name, value)
        layout = node.tree_layout
        if layout is not None:
            # The slots and literals are the same, so the tree definition is too.
            object.__setattr__(result, "_tree_layout", layout)
        return result

    def transform(node, owned):
        if isinstance(node, PyTreeNode):
            if pending := getattr(type(node), "_pending", None):
                raise TypeError(_PENDING[pending])
            return record(node)
        if isinstance(node, (np.ndarray, np.generic)) and node.dtype != object:
            return node
        if node is None or isinstance(node, (bool, int, float, complex, str, bytes)):
            return node
        if isinstance(node, (enum.Enum, np.dtype)):
            return node
        if isinstance(node, ShapeOnlyArray):
            raise TypeError(
                "stop_gradient received a shape-only slice of stx.batch. Call it on the "
                "arrays before stx.batch"
            )
        if type(node) in (tuple, list, dict):
            items = node.items() if type(node) is dict else enumerate(node)
            if all(visit(child, owned) is child for _, child in items):
                return node
            return map_container(node, lambda _, child: visit(child, owned))
        if _runtime.is_shape_spec(node) or _runtime.status_reference((node,)) is node:
            return array(node)
        parts = _runtime.flatten(node)
        if parts is not None:
            leaves, definition = parts
            children = [visit(child, owned) for child in leaves]
            if all(new is old for new, old in zip(children, leaves, strict=True)):
                return node
            return definition.unflatten(children)
        if isinstance(node, (tuple, Mapping)):
            # Nothing can rebuild this container. It may pass only if it holds constants.
            for child in node.values() if isinstance(node, Mapping) else node:
                visit(child, owned)
            if not native:
                return node
        raise TypeError(
            f"stop_gradient cannot see the arrays inside a {type(node).__qualname__}. Pass "
            "its arrays, or register it as a PyTree"
        )

    return visit(tree)


def values(results, /, *, errors: Literal["nan", "raise", "warn"] = "nan"):
    """The values of a tree of results, with failures handled by `errors`.

    `stx.compute(queries)` is `stx.values(stx.results(queries))`.

    Args:
        results (PyTree): A `Result` or a tree of them.
        errors: By default a failed floating-point or complex value is NaN and a
            failed integer or boolean value raises. ``"raise"`` raises for any
            failure. ``"warn"`` adds a RuntimeWarning to the
            default behavior for concrete failures. Traced floating and complex
            outputs use NaN masking without callbacks.

    Returns:
        values (PyTree): Arrays on their original backend, in the shape of `results`.

    Raises:
        NumericalError: For a failure that `errors` does not turn into NaN.

    Examples:
        >>> K = stx.diag(np.array([2.0, 4.0]), stx.positive_definite)
        >>> answers = stx.results({"x": stx.solve(K, np.ones(2)), "logdet": stx.logdet(K)})
        >>> print(answers["x"].status_name, stx.values(answers)["x"])
        OK [0.5  0.25]
    """
    return result_values(results, errors)


def result_values(results, errors, tolerances=()):
    """Apply the value policy with optional host tolerances in plan root order."""
    if errors not in ("nan", "raise", "warn"):
        raise ValueError('errors must be "nan", "raise" or "warn"')
    return _map_results(results, errors, tolerances)


def _lane_shape(lanes, shape, *, column, event=None):
    """The shape that broadcasts one entry per lane against a leaf.

    Lanes lead the leaf, except that a column lane is its last axis. An `event` axis,
    counted from the end, is the one leaf axis between the lanes instead.
    """
    if event is not None and len(shape) == len(lanes) + 1 and 0 <= len(shape) + event:
        split = len(shape) + event
        placed = (*lanes[:split], 1, *lanes[split:])
    else:
        padding = (1,) * (len(shape) - len(lanes))
        placed = (*lanes[:-1], *padding, lanes[-1]) if column else (*lanes, *padding)
    return placed


def _nan_leaf(value, result, path, *, check_exact=True):
    status = result.status
    is_array = hasattr(value, "dtype")
    if not is_array and not isinstance(value, (float, int, complex)):
        return value
    xp = _runtime.array_namespace(value) if is_array else np_api
    dtype = value.dtype if is_array else _dtype(value)
    if xp.isdtype(dtype, ("bool", "integral")):
        if check_exact:
            result._unwrap(
                "assert" if _runtime.native_backend_of(status).is_compiling() else "auto", path
            )
        return value
    if result._premasked or not xp.isdtype(dtype, ("real floating", "complex floating")):
        return value
    host = is_array and isinstance(status, (np.ndarray, np.generic))
    if is_array and not host and hasattr(status, "shape"):
        backend = _runtime.native_backend_of(status)
        if backend is not _runtime.native_backend_of(value):
            if _is_concrete(status):
                # An empty nested list has lost the axes after its first empty one.
                status, host = _host_array(status).reshape(tuple(status.shape)), True
            else:
                # A traced status cannot be copied to the host, so the value joins it.
                value = backend.asarray(value, like=status)
                dtype = value.dtype
    # The mask joins the value's backend, so a host status needs no common namespace.
    arrays = [v for v in ((value,) if host else (value, status)) if hasattr(v, "shape")]
    xp = _runtime.array_namespace(*arrays) if arrays else np
    like = arrays[0] if arrays else None
    ok = _runtime.native_backend_of(like).asarray(status == 0, like=like)
    # Batched column statuses have shape (*batch, k) for values (*batch, n, k).
    if ok.ndim and ok.ndim < getattr(value, "ndim", 0):
        column = result.status_axes[-1:] == ("column",)
        shape = tuple(value.shape)
        ok = xp.reshape(ok, _lane_shape(ok.shape, shape, column=column, event=result._event_axis))
    if not check_exact:
        # Masking a copied NaN again would turn its failed derivative into zero.
        if xp.isdtype(dtype, "complex floating"):
            # One NaN component does not mask the other. Only failed lanes read `masked`,
            # since multiplying a healthy infinite part by 1j would give a NaN.
            real, imag = xp.real(value), xp.imag(value)
            real = xp.where(xp.isnan(real), real, float("nan"))
            imag = xp.where(xp.isnan(imag), imag, 0.0)
            masked = xp.astype(real + 1j * imag, dtype)
            return xp.where(ok, value, masked)
        ok = ok | xp.isnan(value)
    return xp.where(ok, value, float("nan"))


def _unchecked_values(tree):
    """Extract values without consulting any status."""
    return _map_results(tree, None)


def _map_results(tree, errors, tolerances=()):
    """Project results to their values under a policy of `values`.

    The internal policy "mask" keeps nested results and failed exact leaves, so the
    projected value can be stored in a result that `values` will still check.
    """
    cutoffs = iter(tolerances)
    if _runtime.tree is None and _prepare is not None:
        _prepare()
    memo = {}

    def visit(node, masks=(), path="output"):
        # Shared leaves can occur under different failure statuses. Retain each
        # source for as long as its id is a key in this traversal.
        key = (id(node), *map(id, masks))
        if key not in memo:
            memo[key] = (node, transform(node, masks, path))
        return memo[key][1]

    def transform(node, masks, path):
        if isinstance(node, Result):
            if errors == "mask" and masks:
                value = visit(node.value, masks, path)
                if value is node.value:
                    return node
                result = copy_structure(node)
                object.__setattr__(result, "value", value)
                return result
            if errors == "warn":
                tolerance = next(cutoffs, None)
                if _is_concrete(node.status):
                    node._unwrap("host", path, tolerance, warn=True)
            if errors == "raise":
                mode = (
                    "assert" if _runtime.native_backend_of(node.status).is_compiling() else "auto"
                )
                return visit(node._unwrap(mode, path, next(cutoffs, None)), path=path)
            if errors == "mask" or (
                errors in ("nan", "warn")
                and not (isinstance(node.status, (int, np.integer)) and node.status == 0)
            ):
                masks = (*masks, node)
            return visit(node.value, masks, path)
        if getattr(type(node), "_result_tree_leaf", False):
            return node
        if isinstance(node, PyTreeNode):
            result = node
            for field in dataclass_fields(type(node)):
                if field.metadata.get("static"):
                    continue
                old = getattr(node, field.name)
                new = visit(old, masks, f"{path}.{field.name}")
                if new is not old:
                    if result is node:
                        result = copy_structure(node)
                    object.__setattr__(result, field.name, new)
            return result
        if isinstance(node, (tuple, list, Mapping)):
            items = node.items() if isinstance(node, Mapping) else enumerate(node)

            def child_at(key, child):
                return visit(child, masks, f"{path}[{key!r}]")

            if all(child_at(key, child) is child for key, child in items):
                return node
            return map_container(node, child_at)
        if not is_structure(node) and not hasattr(node, "shape"):
            tree_api = _runtime.tree
            if tree_api is None:
                return node
            leaves, definition = tree_api.tree_flatten_with_path(
                node,
                is_leaf=lambda v: (
                    isinstance(v, PyTreeNode) or getattr(type(v), "_result_tree_leaf", False)
                ),
            )
            if leaves and leaves[0][1] is not node:
                projected = [visit(leaf, masks, path + tree_api.keystr(p)) for p, leaf in leaves]
                if any(v is not leaf for v, (_, leaf) in zip(projected, leaves)):
                    return tree_api.tree_unflatten(definition, projected)
                return node
        for result in reversed(masks):
            node = _nan_leaf(node, result, path, check_exact=errors != "mask")
        return node

    return visit(tree)
