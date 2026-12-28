"""Per-instance kernel inventory and execution support."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..errors import Unsupported

EXECUTION_MODES = ("eager", "compiled", "batched", "differentiated")


class CapabilityRefusal(Unsupported):
    """A kernel the requested target refuses or has not verified.

    Search rejects the candidate that needs it and keeps looking. `reason` gives
    the dependency path and the refused mode, combination, device, dtype or TF32.
    """

    def __init__(self, kernel, support, target, reason):
        self.kernel, self.support, self.target, self.reason = kernel, support, target, reason
        state = "unsupported" if support is False else "unverified"
        super().__init__(f"{kernel} is {state} for {target}: {reason}")


def describe_target(mode, device=None, tf32=False) -> str:
    """A target in words, as refusals report it."""
    modes = " then ".join(mode) if isinstance(mode, tuple) else mode
    where = f" on device {device!r}" if device is not None else ""
    return f"{modes} execution{where}{' with TF32' if tf32 else ''}"


@dataclass(frozen=True, slots=True)
class Capability:
    """Supported execution modes. None means the mode has not been certified."""

    kind: str
    eager: bool
    compiled: bool | None
    batched: bool | None
    differentiated: bool | None
    devices: frozenset[str] | None = None
    tf32: bool | None = None
    combinations: frozenset[tuple[str, ...]] = frozenset()

    @classmethod
    def composite(cls, backend, *, kind, modes, combinations, requirements):
        """Intersect the declaration, native execution limits and direct dependencies."""

        def supported(mode):
            if mode not in modes or not getattr(backend, mode):
                return False
            answers = [getattr(c, mode) for c in requirements]
            return False if False in answers else None if None in answers else True

        return cls(
            kind,
            *(supported(mode) for mode in EXECUTION_MODES),
            devices=backend.devices,
            tf32=backend.tf32,
            combinations=frozenset(combinations),
        )


HOST_PENCILS = ("qz", "pencil_vectors")
"""Kernels that run SciPy and NumPy on the host CPU for every backend."""


def native_kind(name):
    callbacks = {"call", "call_adjoint", "call_if", *HOST_PENCILS}
    return "callback" if name in callbacks else "primitive"


def array_capability(name):
    """Common native array operations with separately verified transform orders."""
    kind = native_kind(name)
    if name in {
        "add",
        "mul",
        "neg",
        "sub",
        "matmul",
        "real",
        "conj",
        "transpose",
        # Scalar creation and the status path of an elementwise program.
        "constant",
        "isfinite",
        "all",
        "logical_and",
        "eq",
        "where",
        "check",
        "guard",
        "freeze",
        "max",
        # Bounds and uniqueness of stored indices, for one leaf or mapped blocks.
        "astype",
        "backward_error_metrics",
        "ge",
        "lt",
        "map",
        "maximum",
        "ones",
        "scatter_add",
        "zeros",
    }:
        return Capability(kind, True, True, True, True)
    # Native operations exercised by compiled programs. Keep batching and
    # differentiation independent of the compiler contract.
    if name in {
        "abs",
        "any_subnormal",
        "component_abs",
        "broadcast_to",
        "cholesky",
        "complex",
        "concatenate",
        "conjugate_gradient",
        "diagonal",
        "div",
        "einsum",
        "eye",
        "frexp",
        "gather",
        "getitem",
        "gt",
        "imag",
        "inverse_permutation",
        "is_zero",
        "ldexp",
        "le",
        "log",
        "logical_not",
        "logical_or",
        "ne",
        "pad",
        "prefix_sum",
        "reshape",
        "solve_triangular",
        "sqrt",
        "sum",
        "sum_squares",
        "tril",
        "verify",
        "hermitian_banded_eigh",
    }:
        return Capability(kind, True, True, None, None)
    return Capability(kind, True, None, None, None)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class KernelTable(Mapping):
    """An immutable snapshot of one backend's native and portable routines."""

    identity: object

    _routines: Mapping
    capabilities: Mapping[str, Capability]
    _check_dtypes: Callable
    _requires: Mapping

    def __init__(self, backend, routines, *, capabilities=None, requires=None):
        object.__setattr__(self, "identity", object())
        object.__setattr__(self, "_check_dtypes", backend.kernel_requirement)
        object.__setattr__(self, "_requires", MappingProxyType(dict(requires or {})))
        owned = dict(routines)
        if capabilities is None:
            capabilities = {name: backend.native_capability(name) for name in owned}
        if capabilities.keys() != owned.keys() or not all(
            callable(fn) and isinstance(capabilities[name], Capability)
            for name, fn in owned.items()
        ):
            raise ValueError("Every executable kernel needs capability metadata")
        object.__setattr__(self, "_routines", MappingProxyType(owned))
        object.__setattr__(self, "capabilities", MappingProxyType(dict(capabilities)))

    def supports(self, name, *, mode="eager", device=None, dtypes=(), tf32=False):
        """Return False for known refusals and None for unverified combinations."""
        return self._answer(name, mode, device, tuple(dtypes), tf32)[0]

    def refusal(self, name, *, mode="eager", device=None, dtypes=(), tf32=False):
        """Why `supports` is not True: the dependency path and the refused or unverified
        mode, combination, device, dtype or TF32 request. None when it is supported."""
        support, why = self._answer(name, mode, device, tuple(dtypes), tf32)
        return None if support is True else why

    def _answer(self, name, mode, device, dtypes, tf32):
        if isinstance(mode, tuple):
            requested = mode
            if len(requested) != len(set(requested)):
                raise ValueError("Duplicate execution mode")
            answers = [self._answer(name, m, device, dtypes, tf32) for m in requested]
            refused = next((a for a in answers if a[0] is False), None)
            if refused is not None:
                return refused
            if len(requested) == 1:
                return answers[0]
            if not requested:
                raise ValueError("Expected at least one execution mode")
            unverified = next((a for a in answers if a[0] is None), None)
            if unverified is not None:
                return unverified
            if requested not in self.capabilities[name].combinations:
                return None, (
                    f"{name} supports each of {', '.join(requested)} but does not "
                    f"certify their ordered combination {requested}"
                )
            return self._dependencies(name, requested, device, dtypes, tf32, True, None)
        if mode not in EXECUTION_MODES:
            raise ValueError(f"Unknown execution mode {mode!r}")
        capability = self.capabilities.get(name)
        if capability is None:
            return False, f"{name} is not in this kernel table"
        if getattr(capability, mode) is False:
            return False, f"{name} does not support {mode} execution"
        if dtypes and (reason := self._check_dtypes(name, dtypes)) is not None:
            return False, f"{name} refuses {_dtype_names(dtypes)}: {reason}"
        if (
            device is not None
            and capability.devices is not None
            and device not in capability.devices
        ):
            return False, f"{name} does not run on device {device!r}"
        if tf32 and device not in (None, "cuda", "gpu"):
            return False, f"TF32 is unavailable on device {device!r}"
        if tf32 and capability.tf32 is False:
            return False, f"{name} refuses TF32 arithmetic"
        support = getattr(capability, mode)
        why = None if support else f"{name} has no verified {mode} support"
        if tf32 and capability.tf32 is None:
            support, why = None, why or f"{name} has no verified TF32 support"
        if device not in (None, "cpu") and capability.devices is None:
            support, why = None, why or f"{name} has no verified support on device {device!r}"
        return self._dependencies(name, mode, device, dtypes, tf32, support, why)

    def _dependencies(self, name, mode, device, dtypes, tf32, support, why):
        """Propagate the same request to every direct dependency."""
        for required in self._requires.get(name, ()):
            child, reason = self._answer(required, mode, device, dtypes, tf32)
            if child is False:
                return False, f"{name} -> {reason}"
            if child is None and support is not None:
                support, why = None, f"{name} -> {reason}"
        return support, why

    def __getitem__(self, name):
        return self._routines[name]

    def __iter__(self):
        return iter(self._routines)

    def __len__(self):
        return len(self._routines)


def _dtype_names(dtypes):
    return ", ".join(str(getattr(d, "name", d)) for d in dtypes)
