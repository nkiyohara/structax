"""Immutable provider declarations and their resolution on a native backend."""

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial, wraps
from graphlib import TopologicalSorter
from hashlib import sha256
from inspect import Parameter, signature
from itertools import chain
from struct import pack
from sys import modules
from types import (
    BuiltinFunctionType,
    CellType,
    CodeType,
    FunctionType,
    MappingProxyType,
    ModuleType,
)
from uuid import uuid4

import numpy as np

from ..backends import backend_of, static_check
from ..backends.captures import LIBRARIES
from ..backends.table import (
    EXECUTION_MODES,
    Capability,
    CapabilityRefusal,
    KernelTable,
    describe_target,
)
from ..errors import Unsupported

_active = ContextVar("structax_kernel_binding", default=None)


@lru_cache(maxsize=512)
def code_signature(code):
    """Executable identity without checkout paths, line numbers or debug tables."""
    return (
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_nlocals,
        code.co_stacksize,
        code.co_flags,
        code.co_code.hex(),
        _key(code.co_consts),
        code.co_names,
        code.co_varnames,
        # Code equality ignores co_qualname. Record it only on the function.
        code.co_name,
        code.co_exceptiontable.hex(),
        code.co_freevars,
        code.co_cellvars,
    )


def _in_library_code(value: FunctionType) -> bool:
    module = value.__globals__.get("__name__")
    if not isinstance(module, str) or not module:
        module = getattr(value, "__module__", None) or ""
    return module.partition(".")[0] in LIBRARIES


def _key(value, active=frozenset(), watched=None, guarded=None):
    """Encode portable literals and callables without invoking user repr or equality."""
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return kind.__name__, value
    if kind is bytes:
        return "bytes", value.hex()
    if kind in (float, complex):
        return kind.__name__, pack(">dd", value.real, value.imag).hex()
    if value is Ellipsis:
        return ("ellipsis",)
    if kind is CodeType:
        return "code", code_signature(value)
    if id(value) in active:
        raise TypeError("recursive capture")
    nested = active | {id(value)}

    def child(item):
        return _key(item, nested, watched, guarded)

    def keywords(items):
        # Only the interpreter's keyword dictionaries are part of a callable.
        # A user dictionary stored in a cell or default can change in place.
        return tuple(sorted((child(k), child(v)) for k, v in items.items()))

    if kind is slice:
        return "slice", child((value.start, value.stop, value.step))
    if kind is tuple:
        return "tuple", tuple(map(child, value))
    if kind is frozenset:
        return "frozenset", tuple(sorted(map(child, value), key=repr))
    if kind is FunctionType:
        spec = getattr(value, "spec", None)
        if isinstance(spec, KernelSpec) and spec.declaration is value:
            # The referenced declaration has its own contract in the library.
            return "kernel", spec.kernel_id, spec.version, spec.name
        cells = value.__closure__ or ()
        try:
            captured = tuple(cell.cell_contents for cell in cells)
        except ValueError as error:
            raise TypeError("empty closure cell") from error
        if watched is not None:
            watched.extend(zip(cells, captured, strict=True))
            if value.__defaults__ or value.__kwdefaults__:
                watched.append((value, (value.__defaults__, dict(value.__kwdefaults__ or {}))))
        if (
            guarded is not None
            and not _in_library_code(value)
            and (cells or value.__defaults__ or value.__kwdefaults__)
        ):
            guarded[0] = True
        return (
            "function",
            value.__module__,
            value.__qualname__,
            code_signature(value.__code__),
            child(value.__defaults__),
            keywords(value.__kwdefaults__ or {}),
            child(captured),
        )
    if isinstance(value, ModuleType) and modules.get(value.__name__) is value:
        return "module", value.__name__
    if kind is BuiltinFunctionType and isinstance(value.__self__, ModuleType):
        return "builtin", value.__module__, value.__qualname__
    if isinstance(value, np.ufunc):
        name = value.__name__
        if getattr(np, name, None) is value:
            return "numpy", name
    if kind is partial:
        key = ("partial", child(value.func), child(value.args), keywords(value.keywords))
    elif kind is np.ndarray or isinstance(value, np.generic):
        dtype = value.dtype
        if (
            dtype.hasobject
            or dtype.kind == "V"
            or dtype.metadata
            or kind not in (np.ndarray, dtype.type)
        ):
            raise TypeError(f"unsupported array capture of dtype {dtype}")
        key = (
            "array" if kind is np.ndarray else "scalar",
            dtype.str,
            value.shape,
            sha256(value.tobytes()).hexdigest(),
        )
    else:
        raise TypeError(f"unsupported capture of type {kind.__qualname__}")
    if kind in (np.ndarray, partial):
        if watched is not None:
            watched.append((value, key))
        if guarded is not None:
            guarded[0] = True
    return key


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
        if not self.modes or not set(self.modes) <= set(EXECUTION_MODES):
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

    def contract(self, watched=None, guarded=None):
        fn = self.declaration
        config = _static(self.config)
        if not self.portable:
            return self.kernel_id, self.version
        parameters = tuple(
            (p.name, p.kind.name, () if p.default is Parameter.empty else (p.default,))
            for p in signature(fn).parameters.values()
        )
        try:
            implementation = _key(
                (
                    parameters,
                    self.body,
                    fn.result,
                    fn.flops,
                    fn.memory,
                    fn.depth,
                    fn.kernel_class,
                    fn.regions,
                ),
                watched=watched,
                guarded=guarded,
            )
        except TypeError as error:
            raise TypeError(
                f"Portable kernel {self.name}: {error}. Move settings to immutable "
                "config= literals or use portable=False"
            ) from error
        return (
            self.kernel_id,
            self.version,
            _key(config),
            tuple(sorted(self.combinations)),
            self.name,
            self.requires,
            self.modes,
            implementation,
            fn.key_positions,
            fn.kind,
            fn.per_column_status,
        )


def current_binding():
    return _active.get()


class KernelRef(str):
    """An IR symbol retaining its provider and, for portable calls, its resolution."""

    spec: KernelSpec
    binding: "Binding | None"
    library: "Kernels | None"
    deferred: bool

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


def _capture_change(library, name) -> str | None:
    """Check rebinding by identity and mutable contents by their portable encoding."""
    entries = (
        chain.from_iterable(library._watched.values())
        if name is None
        else library._watched.get(name, ())
    )
    for value, expected in entries:
        try:
            if isinstance(value, CellType):
                unchanged = value.cell_contents is expected
            elif isinstance(value, FunctionType):
                defaults, keywords = expected
                current = value.__kwdefaults__ or {}
                unchanged = (
                    value.__defaults__ is defaults
                    and current.keys() == keywords.keys()
                    and all(current[k] is v for k, v in keywords.items())
                )
            else:
                unchanged = _key(value) == expected
        except (TypeError, ValueError) as error:
            return str(error)
        if not unchanged:
            return "portable capture changed"
    return None


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False, eq=False)
class Kernels:
    """An explicit collection. Importing another provider never mutates it."""

    specs: Mapping[str, KernelSpec]
    fingerprint: str
    live_only: tuple[str, ...]
    _watched: Mapping[str, tuple] = field(repr=False)
    _runtime_guarded: frozenset[str] = field(repr=False)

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
        watched: dict[str, list] = {name: [] for name in specs}
        guarded: dict[str, list[bool]] = {name: [False] for name in specs}
        contracts = tuple(
            (
                spec.contract(watched[spec.name], guarded[spec.name]),
                tuple(
                    (specs[n].kernel_id, specs[n].version) if n in specs else (n, None)
                    for n in spec.requires
                ),
            )
            for _, spec in sorted(specs.items())
        )
        captures = {name: tuple(items) for name, items in watched.items() if items}
        runtime_guarded = frozenset(name for name, flag in guarded.items() if flag[0])
        object.__setattr__(self, "_watched", MappingProxyType(captures))
        object.__setattr__(self, "_runtime_guarded", runtime_guarded)
        if live:
            contracts += (uuid4().hex,)
        object.__setattr__(self, "specs", MappingProxyType(specs))
        object.__setattr__(self, "fingerprint", sha256(repr(contracts).encode()).hexdigest())

    def __deepcopy__(self, memo):
        return self

    @classmethod
    def compose(cls, *groups):
        return cls(*(s.declaration for g in groups for s in g.specs.values()))

    def _check_captures(self, name=None):
        change = static_check(
            _capture_change,
            self,
            name,
            runtime=name in self._runtime_guarded,
        )
        if change is not None:
            raise Unsupported(f"Stale kernel binding: {change}")

    def require_portable(self):
        self._check_captures()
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
        self._check_captures()
        if isinstance(mode, tuple) and len(mode) == 1:
            mode = mode[0]
        if mode not in EXECUTION_MODES and not (
            isinstance(mode, tuple)
            and mode
            and len(set(mode)) == len(mode)
            and set(mode).issubset(EXECUTION_MODES)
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
        self.library._check_captures()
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
        support = self.supports(name, dtypes=dtypes)
        if support is not True:
            if symbolic and spec.body is None:
                # Derivative costs can be inspected on an eager-only backend.
                # Recheck before any attempt to execute that instruction.
                return KernelRef(spec, self, deferred=True)
            raise CapabilityRefusal(
                name,
                support,
                f"{describe_target(self.mode, self.device, self.tf32)} on {self.backend.name}",
                self.table.refusal(
                    name, mode=self.mode, device=self.device, dtypes=dtypes, tf32=self.tf32
                ),
            )
        return KernelRef(spec, self)

    def describe(self, name, *inputs, **options):
        ref = self.resolve(name, dtypes=tuple(x.dtype for x in inputs if hasattr(x, "dtype")))
        return ref.spec.declaration.describe(
            *inputs, default_dtype=self.backend.default_dtype, **options
        )

    def check_current(self, name=None):
        self.library._check_captures(name)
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
        capabilities[name] = Capability.composite(
            backend.execution,
            kind="region" if spec.region else "composite",
            modes=spec.modes,
            combinations=spec.combinations,
            requirements=[capabilities[n] for n in spec.requires],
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
        binding.check_current(spec.name if spec is not None else op)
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
