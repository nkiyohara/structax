"""What a computation returns: a value, its status, and what was measured.

By default, failed floating-point and complex values are masked with NaN.
A failed integer or boolean answer raises `NumericalError`. Use `stx.results(...)`
to inspect the status array alongside the value. `OK` means:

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
`verify_residuals=False`, which disables only the optional residual verification.

What `OK` never means is that Structax changed the problem to make it solvable.
"""

import enum
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Generic, Literal, TypeVar

import numpy as np
from array_api_compat import is_jax_array
from array_api_compat import numpy as np_api

from .backends import canonical_dtype, native_backend_of
from .backends.base import array_namespace, is_torch_array
from .errors import NumericalError
from .fields import Structured, copy_structure, is_structure, map_container, static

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


def _failed_status(code, diagnostics=None, path=None):
    status = Status(int(code))
    parts = diagnostics._parts() if diagnostics is not None else ()
    details = ", ".join((status.name, *parts))
    location = f" at {path}" if path else ""
    raise NumericalError(
        f"Structax result failed{location} with {details}. {_remedies[status]}",
        status=status,
        diagnostics=diagnostics,
    )


def _dtype(value):
    return canonical_dtype(value if hasattr(value, "dtype") else type(value))


def _summary(value):
    if value is None or isinstance(value, (Result, Diagnostics)):
        return repr(value)
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{key!r}: {_summary(child)}" for key, child in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(_summary, value)) + "]"
    if isinstance(value, Structured):
        return (
            type(value).__name__
            + "("
            + ", ".join(
                f"{field.name}={_summary(getattr(value, field.name))}"
                for field in fields(value)
                if not field.metadata.get("static")
            )
            + ")"
        )
    if isinstance(value, tuple):
        return "(" + ", ".join(map(_summary, value)) + ("," if len(value) == 1 else "") + ")"
    if not hasattr(value, "shape") and not is_structure(value):
        from jax.tree_util import tree_leaves

        leaves = tree_leaves(value, is_leaf=lambda v: isinstance(v, Result))
        if any(leaf is not value for leaf in leaves):
            return type(value).__name__ + "(" + ", ".join(map(_summary, leaves)) + ")"
    return f"{tuple(getattr(value, 'shape', ()))} {_dtype(value)}"


def _is_concrete(value):
    if isinstance(value, (int, float, complex, np.generic)):
        return True
    return native_backend_of(value).is_concrete(value)


def _concrete_reduction(value, reduce):
    scalar = reduce(value)
    if not _is_concrete(scalar):
        # A transformation can trace an operation on a closed-over concrete array.
        scalar = reduce(np.asarray(value.tolist()))
    return scalar.item()


def _status_text(status):
    shape = getattr(status, "shape", ())
    if _is_concrete(status) and all(shape):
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
    """What was measured while answering. Unavailable measurements are NaN or None.

    `backward_error` is `‖b − A x‖ / (‖A‖ ‖x‖ + ‖b‖)` for a solve, per column, with
    ‖A‖ bounded from the structure, or ‖A x‖ in place of ‖A‖ ‖x‖ when no bound is known.
    `iterations` counts the steps of an iterative method. `standard_error` is the
    estimated standard deviation of a randomized estimate. `stability_margin` is
    the signed stability gap of a Riccati solution, positive on the stable side.
    """

    backward_error: Array = float("nan")
    iterations: Array = float("nan")
    standard_error: Array = float("nan")
    error_indicator: Array = float("nan")
    residual_norm: Array = float("nan")
    rhs_norm: Array = float("nan")
    condition_estimate: Array = float("nan")
    stability_margin: Any = None
    origin: str | None = static(default=None)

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
    "error_indicator",
    "residual_norm",
    "rhs_norm",
    "condition_estimate",
    "stability_margin",
]
DIAGNOSTIC_FIELDS = frozenset(
    field.name for field in fields(Diagnostics) if not field.metadata.get("static")
)


@dataclass(frozen=True, repr=False)
class Result(Structured, Generic[T]):
    """The answer to one query.

    `status` has one entry per column for a query with several right-hand sides, and is
    a scalar otherwise. `status_name` displays the name of a concrete scalar status.
    Independent ``stx.batch`` axes prefix values, statuses and measured diagnostics;
    a multi-RHS solve therefore has status shape ``(*batch_shape, k)``.
    A `Result` is a pytree of arrays, so it passes through `jit` and `vmap`.
    """

    value: T
    status: Array
    diagnostics: Diagnostics
    _masked: bool = static(kw_only=True, default=False, repr=False, compare=False)
    _scalar_status: bool = static(init=False, default=False, repr=False, compare=False)

    def __post_init__(self):
        # A backend may prepend mapped axes to both arrays. Keep the original
        # scalar scope so a batch of failures still masks whole vectors.
        if not self._masked and not getattr(self.status, "shape", ()):
            object.__setattr__(self, "_scalar_status", True)

    def __repr__(self):
        parts = [f"value={_summary(self.value)}", f"status={_status_text(self.status)}"]
        return f"Result({', '.join((*parts, *self.diagnostics._parts()))})"

    @property
    def status_name(self) -> str | None:
        """The enum name of a concrete scalar status, or None for arrays and tracers."""
        if not getattr(self.status, "shape", ()) and _is_concrete(self.status):
            return Status(int(self.status)).name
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

    def _unwrap(self, mode, path):
        if mode not in ("auto", "host", "checkify", "assert"):
            raise ValueError("unwrap mode must be 'auto', 'host', 'checkify', or 'assert'")
        message = "Structax result failed"
        if path:
            message += f" at {path}"
        if self.diagnostics.origin:
            message += f" at {self.diagnostics.origin}"
        if mode == "checkify":
            import jax.numpy as jnp
            from jax.experimental import checkify

            checkify.check(jnp.all(jnp.asarray(self.status) == int(Status.OK)), message)
            return self.value
        if mode == "assert":
            diagnostics = self.diagnostics._concrete()
            native_backend_of(self.status).assert_status(
                self.status, message, lambda code: _failed_status(code, diagnostics, path)
            )
            return self.value
        if not _is_concrete(self.status):
            if mode == "auto":
                diagnostics = self.diagnostics._concrete()
                native_backend_of(self.status).check_traced_status(
                    self.status, lambda code: _failed_status(code, diagnostics, path)
                )
                return self.value
            raise RuntimeError(
                "unwrap(mode='host') requires a concrete status; use mode='checkify' "
                "with checkify.checkify, or mode='assert' inside a transformation"
            )
        shape = getattr(self.status, "shape", ())
        if shape and 0 in shape:
            return self.value
        code = _concrete_reduction(self.status, lambda s: s.max()) if shape else int(self.status)
        if code:
            _failed_status(code, self.diagnostics, path)
        return self.value


def worst_status(tree, /):
    """Worst status among all results in a tree. An empty tree has status OK.

    Result values may themselves contain results. Structured static fields and
    ordinary array leaves are ignored. Reductions stay on the array's backend.
    """
    codes = []

    def visit(node):
        if isinstance(node, Result):
            code = node.status
            if 0 not in getattr(code, "shape", ()):
                codes.append(code.max() if getattr(code, "shape", ()) else code)
            visit(node.value)
        elif isinstance(node, Structured):
            for item in fields(node):
                if not item.metadata.get("static"):
                    visit(getattr(node, item.name))
        elif isinstance(node, Mapping):
            for child in node.values():
                visit(child)
        elif isinstance(node, (tuple, list)):
            for child in node:
                visit(child)
        elif not is_structure(node) and not hasattr(node, "shape"):
            # Honor user-defined JAX pytree containers as well as Structured records.
            from jax.tree_util import tree_leaves

            for child in tree_leaves(node, is_leaf=lambda value: isinstance(value, Result)):
                if child is not node:
                    visit(child)

    visit(tree)
    like = next((c for c in codes if is_torch_array(c)), None)
    if like is None:
        like = next((c for c in codes if is_jax_array(c)), None)
    if like is not None:
        xp = array_namespace(like)
        backend = native_backend_of(like)
        return xp.max(xp.stack([backend.asarray(c, like=like) for c in codes]))
    return Status(max((int(c) for c in codes), default=int(Status.OK)))


def values(results, /, *, errors: Literal["nan", "raise"] | None = None):
    """The values of a tree of results, with failures handled by `errors`.

    `stx.compute(queries)` is `stx.values(stx.results(queries))`.

    Args:
        results: A `Result` or a tree of them.
        errors: By default a failed floating-point or complex value is NaN and a
            failed integer or boolean value raises. ``"raise"`` raises for any
            failure. ``"nan"`` asks for NaN everywhere and rejects a tree with an
            integer or boolean value.

    Returns:
        The values, in the shape of `results`, as arrays of their own backend.

    Raises:
        NumericalError: For a failure that `errors` does not turn into NaN.
        ValueError: With ``errors="nan"`` and an integer or boolean value.
    """
    if errors not in (None, "nan", "raise"):
        raise ValueError('errors must be "nan" or "raise"')
    if errors == "nan":
        _reject_exact_for_explicit_nan(results)
    return _map_results(results, errors or "nan")


def _nan_leaf(value, result, path):
    status = result.status
    is_array = hasattr(value, "dtype")
    if not is_array and not isinstance(value, (float, int, complex)):
        return value
    xp = array_namespace(value) if is_array else np_api
    dtype = value.dtype if is_array else _dtype(value)
    if xp.isdtype(dtype, ("bool", "integral")):
        result._unwrap("assert" if native_backend_of(status).is_compiling() else "auto", path)
        return value
    if result._masked or not xp.isdtype(dtype, ("real floating", "complex floating")):
        return value
    arrays = [v for v in (value, status) if hasattr(v, "shape")]
    xp = array_namespace(*arrays) if arrays else np
    like = arrays[0] if arrays else None
    ok = native_backend_of(like).asarray(status == 0, like=like)
    # Batched column statuses have shape (*batch, k) for values (*batch, n, k).
    if ok.ndim and ok.ndim < getattr(value, "ndim", 0):
        shape = tuple(value.shape)
        padding = (1,) * (len(shape) - ok.ndim)
        matches_columns = (*shape[: ok.ndim - 1], shape[-1]) == tuple(ok.shape)
        matches_batch = shape[: ok.ndim] == tuple(ok.shape)
        # When the shapes match both ways, a per-RHS status omits one matrix
        # row axis. A status on a batch of whole matrices omits both axes.
        if (
            not result._scalar_status
            and matches_columns
            and (len(padding) == 1 or not matches_batch)
        ):
            ok = xp.reshape(ok, (*ok.shape[:-1], *padding, ok.shape[-1]))
        else:
            ok = xp.reshape(ok, (*ok.shape, *padding))
    return xp.where(ok, value, float("nan"))


def _unchecked_values(tree):
    """Extract values without consulting any status."""
    return _map_results(tree, None)


def _reject_exact_for_explicit_nan(tree):
    """Check that every checked output can represent the requested NaN mask."""
    _map_results(tree, "validate_nan")


def _map_results(tree, errors):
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
            if errors == "raise":
                mode = "assert" if native_backend_of(node.status).is_compiling() else "auto"
                return visit(node._unwrap(mode, path), path=path)
            if errors == "validate_nan":
                visit(node.value, (*masks, node), path)
                return node
            if errors == "nan" and not (
                isinstance(node.status, (int, np.integer)) and node.status == 0
            ):
                masks = (*masks, node)
            return visit(node.value, masks, path)
        if getattr(type(node), "_result_tree_leaf", False):
            return node
        if isinstance(node, Structured):
            result = node
            for field in fields(node):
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
            try:
                from jax.tree_util import keystr, tree_flatten_with_path, tree_unflatten
            except ModuleNotFoundError as error:
                if error.name not in {"jax", "jaxlib"}:
                    raise
                return node
            leaves, definition = tree_flatten_with_path(
                node,
                is_leaf=lambda v: (
                    isinstance(v, Structured) or getattr(type(v), "_result_tree_leaf", False)
                ),
            )
            if leaves and leaves[0][1] is not node:
                projected = [visit(leaf, masks, path + keystr(p)) for p, leaf in leaves]
                if any(v is not leaf for v, (_, leaf) in zip(projected, leaves)):
                    return tree_unflatten(definition, projected)
                return node
        if errors == "validate_nan":
            if masks and (hasattr(node, "dtype") or isinstance(node, (bool, int))):
                if _dtype(node).kind in "biu":
                    raise ValueError(
                        f'{path} has dtype {_dtype(node)}, which cannot represent errors="nan". '
                        'Use stx.results(...) or errors="raise".'
                    )
            return node
        for result in reversed(masks):
            node = _nan_leaf(node, result, path)
        return node

    return visit(tree)
