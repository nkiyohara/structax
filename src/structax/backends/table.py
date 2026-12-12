"""Per-instance kernel inventory and execution support."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

EXECUTION_MODES = ("eager", "compiled", "batched", "differentiated")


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
        host = backend == "numpy"

        def supported(mode):
            if mode not in modes or (host and mode in ("compiled", "differentiated")):
                return False
            answers = [getattr(c, mode) for c in requirements]
            return False if False in answers else None if None in answers else True

        return cls(
            kind,
            *(supported(mode) for mode in EXECUTION_MODES),
            devices=frozenset({"cpu"}) if host else None,
            tf32=False if host else None,
            combinations=frozenset(combinations),
        )


def _capability(backend, name):
    kind = "primitive"
    if name in {"call", "call_adjoint", "call_if"}:
        kind = "callback"
    cpu = frozenset({"cpu"})
    if backend == "numpy":
        available = name != "directional"
        return Capability(kind, available, False, available, False, cpu, False)
    if backend == "torch" and name in {"schur", "hessenberg"}:
        return Capability(kind, True, False, False, False, cpu, False)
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
        "max",
    } or (backend == "jax" and name == "sum"):
        return Capability(
            kind,
            True,
            True,
            True,
            True,
            combinations=frozenset({("compiled", "batched", "differentiated")})
            if backend == "jax"
            else frozenset(),
        )
    # Native operations exercised by compiled programs. Keep batching and
    # differentiation independent of the compiler contract.
    if backend in ("jax", "torch") and name in {
        "abs",
        "astype",
        "broadcast_to",
        "cholesky",
        "concatenate",
        "conjugate_gradient",
        "diagonal",
        "div",
        "einsum",
        "eye",
        "frexp",
        "gather",
        "ge",
        "getitem",
        "gt",
        "imag",
        "ldexp",
        "le",
        "log",
        "logical_not",
        "logical_or",
        "lt",
        "maximum",
        "ne",
        "ones",
        "pad",
        "reshape",
        "solve_triangular",
        "sqrt",
        "sum",
        "sum_squares",
        "tril",
        "verify",
        "zeros",
        "hermitian_banded_eigh",
        "_semiseparable_associative_scan",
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
            capabilities = {name: _capability(backend.name, name) for name in owned}
        if capabilities.keys() != owned.keys() or not all(
            callable(fn) and isinstance(capabilities[name], Capability)
            for name, fn in owned.items()
        ):
            raise ValueError("Every executable kernel needs capability metadata")
        object.__setattr__(self, "_routines", MappingProxyType(owned))
        object.__setattr__(self, "capabilities", MappingProxyType(dict(capabilities)))

    def supports(self, name, *, mode="eager", device=None, dtypes=(), tf32=False):
        """Return False for known refusals and None for unverified combinations."""
        if isinstance(mode, tuple):
            requested = mode
            if len(requested) != len(set(requested)):
                raise ValueError("Duplicate execution mode")
            answers = [
                self.supports(name, mode=m, device=device, dtypes=dtypes, tf32=tf32)
                for m in requested
            ]
            if False in answers:
                return False
            if len(requested) == 1:
                return answers[0]
            if not requested:
                raise ValueError("Expected at least one execution mode")
            certified = self.capabilities[name].combinations
            if None in answers or requested not in certified:
                return None
            children = [
                self.supports(n, mode=requested, device=device, dtypes=dtypes, tf32=tf32)
                for n in self._requires.get(name, ())
            ]
            return False if False in children else None if None in children else True
        if mode not in EXECUTION_MODES:
            raise ValueError(f"Unknown execution mode {mode!r}")
        capability = self.capabilities.get(name)
        if capability is None or getattr(capability, mode) is False:
            return False
        if dtypes and self._check_dtypes(name, dtypes) is not None:
            return False
        if (
            device is not None
            and capability.devices is not None
            and device not in capability.devices
        ):
            return False
        if tf32 and (device not in (None, "cuda", "gpu") or capability.tf32 is False):
            return False
        support = getattr(capability, mode)
        if (tf32 and capability.tf32 is None) or (
            device not in (None, "cpu") and capability.devices is None
        ):
            support = None
        for required in self._requires.get(name, ()):
            child = self.supports(required, mode=mode, device=device, dtypes=dtypes, tf32=tf32)
            if child is False:
                return False
            if child is None:
                support = None
        return support

    def __getitem__(self, name):
        return self._routines[name]

    def __iter__(self):
        return iter(self._routines)

    def __len__(self):
        return len(self._routines)
