"""Immutable provider declarations and their resolution on a native backend."""

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache, partial, wraps
from graphlib import TopologicalSorter
from hashlib import sha256
from inspect import Parameter, signature
from types import CodeType, MappingProxyType
from uuid import uuid4

from ..backends import backend_of
from ..backends.table import Capability, KernelTable
from ..errors import Unsupported

_MODES = ("eager", "compiled", "batched", "differentiated")
_active = ContextVar("structax_kernel_binding", default=None)


def _key(value):
    """Stable code and literal data, independent of the checkout path."""
    if isinstance(value, CodeType):
        return value.co_code, value.co_names, tuple(map(_key, value.co_consts))
    if hasattr(value, "__code__"):
        return (
            value.__module__,
            value.__qualname__,
            _key(value.__code__),
            _key(value.__defaults__),
            _key(value.__kwdefaults__),
        )
    if isinstance(value, dict):
        return tuple((k, _key(v)) for k, v in sorted(value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(map(_key, value))
    if isinstance(value, frozenset):
        return sorted(map(repr, value))
    return (
        value
        if isinstance(value, (str, bytes, int, float, complex, type(None)))
        else type(value).__qualname__
    )


def _static(value):
    """Only explicit, immutable, portable literals are part of provider configuration."""
    if type(value) is tuple:
        return tuple(_static(item) for item in value)
    if type(value) in (bool, int, str, bytes, type(None)):
        return value
    if type(value) is float:
        return value
    raise TypeError("Kernel config must contain immutable scalar literals and tuples")


@dataclass(frozen=True, slots=True, eq=False)
class KernelSpec:
    name: str
    kernel_id: str
    version: int
    declaration: Callable
    body: Callable | None
    requires: tuple[str, ...]
    modes: tuple[str, ...]
    region: bool
    config: tuple = ()
    portable: bool = True
    combinations: tuple[tuple[str, ...], ...] = ()

    def validate(self):
        if type(self.config) is not tuple or type(self.portable) is not bool:
            raise TypeError("Expected an immutable config tuple and boolean portable flag")
        _static(self.config)
        if any(
            len(group) < 2 or len(set(group)) != len(group) or not set(group).issubset(self.modes)
            for group in self.combinations
        ):
            raise ValueError(f"Invalid execution mode combination for {self.name}")
        if len(set(self.requires)) != len(self.requires):
            raise ValueError(f"Duplicate dependency for {self.name}")
        if not self.name or "." not in self.kernel_id or not all(self.kernel_id.split(".")):
            raise ValueError("Expected a namespaced kernel ID")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("Kernel version must be a positive integer")
        if not self.modes or not set(self.modes) <= set(_MODES):
            raise ValueError(f"Invalid execution modes for {self.name}")
        fn = self.declaration
        if not all(callable(f) for f in (fn.result, fn.flops, fn.regions)):
            raise ValueError(f"Missing kernel metadata for {self.name}")
        if self.body is None:
            return
        parameters = signature(self.body).parameters
        if "backend" in parameters and parameters["backend"].kind != Parameter.KEYWORD_ONLY:
            raise ValueError("A kernel backend must be keyword-only")
        positional = []
        keywords = {}
        for param in signature(fn).parameters.values():
            if param.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD):
                positional.append(None)
            elif param.kind == Parameter.KEYWORD_ONLY:
                keywords[param.name] = None
        for callback in (fn.result, fn.flops, fn.memory, fn.depth):
            if callback is not None:
                try:
                    signature(callback).bind(*positional, **keywords)
                except TypeError as error:
                    raise ValueError(f"Incompatible signature for {self.name}: {error}") from error

    def contract(self):
        fn = self.declaration
        return (
            self.kernel_id,
            self.version,
            _static(self.config),
            tuple(sorted(self.combinations)),
            self.name,
            self.requires,
            self.modes,
            str(signature(fn)),
            fn.key_positions,
            fn.kind,
            fn.per_column_status,
            _key(
                (self.body, fn.result, fn.flops, fn.memory, fn.depth, fn.kernel_class, fn.regions)
            ),
        )


def current_binding():
    return _active.get()


class KernelRef(str):
    """An IR symbol retaining its provider and, for portable calls, its resolution."""

    def __new__(cls, spec, binding=None, *, library=None, deferred=False):
        name = super().__new__(cls, spec.name)
        object.__setattr__(name, "spec", spec)
        object.__setattr__(name, "binding", binding)
        object.__setattr__(name, "library", library)
        object.__setattr__(name, "deferred", deferred)
        return name

    def __setattr__(self, name, value):
        raise AttributeError("Kernel references are immutable")

    def __deepcopy__(self, memo):
        return self


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Kernels:
    """An explicit collection. Importing another provider never mutates it."""

    specs: Mapping[str, KernelSpec]
    fingerprint: str
    live_only: tuple[str, ...]

    def __init__(self, *operations):
        specs = {}
        ids = set()
        for operation in operations:
            spec = getattr(operation, "spec", None)
            if not isinstance(spec, KernelSpec):
                raise ValueError("Executable kernel missing a descriptor")
            spec.validate()
            if spec.name in specs or spec.kernel_id in ids:
                raise ValueError(f"Duplicate kernel name or ID: {spec.kernel_id}")
            ids.add(spec.kernel_id)
            specs[spec.name] = spec
        # Every dependency resolves by name within this closed table. Include
        # its wire ID and version even if the caller's own body is unchanged.
        live = tuple(sorted(s.kernel_id for s in specs.values() if not s.portable))
        object.__setattr__(self, "live_only", live)
        contracts = tuple(
            (
                spec.contract(),
                tuple(
                    (specs[n].kernel_id, specs[n].version) if n in specs else (n, None)
                    for n in spec.requires
                ),
            )
            for _, spec in sorted(specs.items())
        )
        if live:
            contracts += (uuid4().hex,)
        object.__setattr__(self, "specs", MappingProxyType(specs))
        object.__setattr__(self, "fingerprint", sha256(repr(contracts).encode()).hexdigest())

    def __deepcopy__(self, memo):
        return self

    @classmethod
    def compose(cls, *groups):
        return cls(*(s.declaration for g in groups for s in g.specs.values()))

    def require_portable(self):
        if self.live_only:
            raise Unsupported(f"Live-only kernel has no portable identity: {self.live_only}")

    def entry(self, operation):
        """Give a standalone numerical entry point an explicit provider scope."""
        if self.specs.get(operation.spec.name) is not operation.spec:
            raise ValueError("The declaration is not part of this provider")

        @wraps(operation)
        def invoke(*inputs, **options):
            if _active.get() is not None or operation.tracing():
                return operation(*inputs, **options)
            with self.bind(backend_of(*inputs)).use():
                return operation(*inputs, **options)

        return invoke

    def bind(self, backend, *, mode="eager", device=None, tf32=False):
        if isinstance(mode, tuple) and len(mode) == 1:
            mode = mode[0]
        if mode not in _MODES and not (
            isinstance(mode, tuple)
            and mode
            and len(set(mode)) == len(mode)
            and set(mode).issubset(_MODES)
        ):
            raise ValueError(f"Unknown execution mode {mode!r}")
        native = backend.kernels
        if isinstance(native, KernelTable):
            return _bind(self, backend, native.identity, mode, device, tf32)
        return _bind.__wrapped__(self, backend, None, mode, device, tf32)


@dataclass(frozen=True, slots=True, eq=False)
class Binding:
    library: Kernels
    backend: object
    table: KernelTable
    mode: str | tuple[str, ...]
    device: str | None
    tf32: bool
    fingerprint: str

    def __deepcopy__(self, memo):
        return self

    @contextmanager
    def use(self):
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)

    def supports(self, name, *, dtypes=(), mode=None):
        return self.table.supports(
            name,
            mode=self.mode if mode is None else mode,
            dtypes=dtypes,
            device=self.device,
            tf32=self.tf32,
        )

    def resolve(self, name, *, dtypes=(), symbolic=False):
        spec = self.library.specs.get(name)
        if spec is None or (isinstance(name, KernelRef) and spec is not name.spec):
            raise Unsupported(f"Missing or incompatible kernel {name}")
        if self.supports(name, dtypes=dtypes) is not True:
            if symbolic and spec.body is None:
                # Derivative costs can be inspected on an eager-only backend.
                # Recheck before any attempt to execute that instruction.
                return KernelRef(spec, self, deferred=True)
            raise Unsupported(f"{name} is unavailable for {self.mode} on {self.backend.name}")
        return KernelRef(spec, self)

    def describe(self, name, *inputs, **options):
        ref = self.resolve(name, dtypes=tuple(x.dtype for x in inputs if hasattr(x, "dtype")))
        return ref.spec.declaration.describe(
            *inputs, default_dtype=self.backend.default_dtype, **options
        )

    def check_current(self):
        current = _active.get()
        if current is not None and current.fingerprint != self.fingerprint:
            raise Unsupported("Stale kernel binding")


@lru_cache(maxsize=128)
def _bind(library, backend, identity, mode, device, tf32):
    native = backend.kernels
    if identity is None:
        native = KernelTable(backend, native)
    routines = dict(native)
    capabilities = dict(native.capabilities)
    dependencies = {n: s.requires for n, s in library.specs.items()}
    for name in TopologicalSorter(dependencies).static_order():
        spec = library.specs.get(name)
        if spec is None or (spec.body is None and name not in native):
            raise ValueError(f"Unresolved kernel dependency {name}")
        if spec.body is None:
            if spec.region:
                capabilities[name] = replace(capabilities[name], kind="region")
            continue
        if name in native:
            raise ValueError(f"Duplicate native kernel {name}")
        fn = spec.body
        routines[name] = (
            partial(fn, backend=backend) if "backend" in signature(fn).parameters else fn
        )
        requirements = [capabilities[n] for n in spec.requires]

        def supported(request):
            if request not in spec.modes or (
                backend.name == "numpy" and request in ("compiled", "differentiated")
            ):
                return False
            answers = [getattr(c, request) for c in requirements]
            return False if False in answers else None if None in answers else True

        capabilities[name] = Capability(
            "region" if spec.region else "composite",
            *(supported(m) for m in _MODES),
            devices=frozenset({"cpu"}) if backend.name == "numpy" else None,
            tf32=False if backend.name == "numpy" else None,
            combinations=frozenset(spec.combinations),
        )
    table = KernelTable(backend, routines, capabilities=capabilities, requires=dependencies)
    key = library.fingerprint, backend.name, _key(mode), device, tf32
    return Binding(
        library, backend, table, mode, device, tf32, sha256(repr(key).encode()).hexdigest()
    )


def _execute_portable(binding, function, *args, **kwargs):
    with binding.use():
        return function(*args, **kwargs)


def routine(backend, op, *, dtypes=()):
    """An unbound portable declaration never authorizes execution."""
    spec = getattr(op, "spec", None)
    binding = getattr(op, "binding", None) or _active.get()
    if binding is None and isinstance(op, KernelRef) and op.library is not None:
        binding = op.library.bind(backend)
    if binding is not None:
        if binding.backend is not backend:
            raise Unsupported("Kernel binding belongs to another backend")
        binding.check_current()
        if isinstance(op, KernelRef) and op.binding is binding and not op.deferred:
            fn = binding.table[spec.name]
            if spec.body is not None and spec.requires:
                return partial(_execute_portable, binding, fn)
            return fn
        ref = binding.resolve(op, dtypes=dtypes)
        return binding.table[ref.spec.name]
    if (spec is None or spec.body is None) and op in backend.kernels:
        return backend.kernels[op]
    raise Unsupported(f"{backend.name} has no bound kernel named {op}")
