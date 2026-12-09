"""What a computation returns: a value, its status, and what was measured.

With `errors="nan"`, failed floating-point and complex values are masked with NaN.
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

from .backends import backend_of, canonical_dtype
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


def _failed_status(code, diagnostics=None):
    status = Status(int(code))
    parts = diagnostics._parts() if diagnostics is not None else ()
    details = ", ".join((status.name, *parts))
    raise NumericalError(
        f"Structax result failed with {details}. {_remedies[status]}",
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
    from array_api_compat import is_torch_array

    if is_torch_array(value):
        import torch

        if torch.compiler.is_compiling():
            return False
    return backend_of(value).is_concrete(value)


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
        if mode not in ("auto", "host", "checkify", "assert"):
            raise ValueError("unwrap mode must be 'auto', 'host', 'checkify', or 'assert'")
        message = "Structax result failed"
        if self.diagnostics.origin:
            message += f" at {self.diagnostics.origin}"
        if mode == "checkify":
            import jax.numpy as jnp
            from jax.experimental import checkify

            checkify.check(jnp.all(jnp.asarray(self.status) == int(Status.OK)), message)
            return self.value
        if mode == "assert":
            from array_api_compat import is_jax_array, is_torch_array

            if is_torch_array(self.status):
                import torch

                torch._assert_async((self.status == 0).all(), message)
            elif is_jax_array(self.status):
                import jax

                def verify(code):
                    if np.size(code) and np.max(code):
                        _failed_status(np.max(code), self.diagnostics)

                jax.debug.callback(verify, self.status)
            else:
                assert self.ok, message
            return self.value
        if not _is_concrete(self.status):
            if mode == "auto":
                backend_of(self.status).check_traced_status(
                    self.status, lambda code, d=self.diagnostics: _failed_status(code, d)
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
            _failed_status(code, self.diagnostics)
        return self.value


def worst_status(tree, /):
    """Worst status among all results in a tree. An empty tree has status OK.

    Result values may themselves contain results. Structured static fields and
    ordinary array leaves are ignored. Reductions stay on the array's backend.
    """
    from array_api_compat import is_jax_array, is_torch_array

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
    tensor = next((c for c in codes if is_torch_array(c)), None)
    if tensor is not None:
        import torch

        return torch.stack([torch.as_tensor(c, device=tensor.device) for c in codes]).amax()
    if any(is_jax_array(c) for c in codes):
        import jax.numpy as jnp

        return jnp.max(jnp.stack([jnp.asarray(c) for c in codes]))
    return Status(max((int(c) for c in codes), default=int(Status.OK)))


def values(results, /, *, errors: Literal["nan", "raise"] = "nan"):
    """Project a tree of checked results onto backend-native values."""
    if errors not in ("nan", "raise"):
        raise ValueError('errors must be "nan" or "raise"')
    return _map_results(results, errors)


def _nan_leaf(value, result):
    from array_api_compat import array_namespace, is_torch_array

    status = result.status
    if not hasattr(value, "dtype") and not isinstance(value, (float, int, complex)):
        return value
    kind = (
        ("f" if value.dtype.is_floating_point or value.dtype.is_complex else "i")
        if is_torch_array(value)
        else _dtype(value).kind
    )
    if kind in "biu":
        if is_torch_array(status):
            import torch

            if torch.compiler.is_compiling():
                result.unwrap(mode="assert")
                return value
        result.unwrap()
        return value
    if result._masked or kind not in "fc":
        return value
    arrays = [v for v in (value, status) if hasattr(v, "shape")]
    xp = array_namespace(*arrays) if arrays else np
    ok = xp.asarray(status == 0, device=getattr(value, "device", None))
    # Batched column statuses have shape (*batch, k) for values (*batch, n, k).
    if ok.ndim and ok.ndim < getattr(value, "ndim", 0):
        shape = tuple(value.shape)
        if shape[: ok.ndim - 1] == tuple(ok.shape[:-1]) and shape[-1] == ok.shape[-1]:
            ok = xp.reshape(ok, (*ok.shape[:-1], *(1,) * (len(shape) - ok.ndim), ok.shape[-1]))
        else:
            ok = xp.reshape(ok, (*ok.shape, *(1,) * (len(shape) - ok.ndim)))
    return xp.where(ok, value, float("nan"))


def _unchecked_values(tree):
    """Extract values without consulting any status."""
    return _map_results(tree, None)


def _map_results(tree, errors):
    memo = {}

    def visit(node, masks=()):
        # Shared leaves can occur under different failure statuses. Retain each
        # source for as long as its id is a key in this traversal.
        key = (id(node), *map(id, masks))
        if key not in memo:
            memo[key] = (node, transform(node, masks))
        return memo[key][1]

    def transform(node, masks):
        if isinstance(node, Result):
            if errors == "raise":
                return visit(node.unwrap())
            if errors == "nan" and not (
                isinstance(node.status, (int, np.integer)) and node.status == 0
            ):
                masks = (*masks, node)
            return visit(node.value, masks)
        if getattr(type(node), "_result_tree_leaf", False):
            return node
        if isinstance(node, Structured):
            result = node
            for field in fields(node):
                if field.metadata.get("static"):
                    continue
                old = getattr(node, field.name)
                new = visit(old, masks)
                if new is not old:
                    if result is node:
                        result = copy_structure(node)
                    object.__setattr__(result, field.name, new)
            return result
        if isinstance(node, (tuple, list, Mapping)):
            children = node.values() if isinstance(node, Mapping) else node
            if all(visit(child, masks) is child for child in children):
                return node
            return map_container(node, lambda _, child: visit(child, masks))
        if not is_structure(node) and not hasattr(node, "shape"):
            try:
                from jax.tree_util import tree_flatten, tree_unflatten
            except ModuleNotFoundError as error:
                if error.name not in {"jax", "jaxlib"}:
                    raise
                return node
            leaves, definition = tree_flatten(
                node,
                is_leaf=lambda v: (
                    isinstance(v, Structured) or getattr(type(v), "_result_tree_leaf", False)
                ),
            )
            if any(leaf is not node and visit(leaf, masks) is not leaf for leaf in leaves):
                return tree_unflatten(definition, [visit(leaf, masks) for leaf in leaves])
        for result in reversed(masks):
            node = _nan_leaf(node, result)
        return node

    return visit(tree)
