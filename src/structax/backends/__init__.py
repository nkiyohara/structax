"""Array backends.

A backend is a table of numerical routines, one for each kernel, plus the few hooks
below. The backend is chosen from the arrays the queries hold. JAX is the default
when installed, and NumPy can be selected explicitly.
"""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import fields
from numbers import Integral
from sys import modules
from threading import RLock
from typing import Any

import numpy as np
from array_api_compat import is_jax_array

from ..errors import Unsupported as Unsupported
from ..fields import PyTreeNode, array_leaves
from ..result import Diagnostics, Result, ResultRuntime, install_result_runtime
from . import jax_registration, torch_registration
from .base import Backend, CachedFactors, array_namespace, is_torch_array, working_dtype
from .base import fft_scale as fft_scale

_backends: dict[str, Backend] = {}
_jax_ready = False
_torch_trees = False
prng_key: type | None = None
_selected: ContextVar[str | None] = ContextVar("structax_backend", default=None)
_roots: set[type] = set()
_registration = RLock()


def _register(backend):
    pending = list(_roots)
    seen = set()
    while pending:
        kind = pending.pop()
        if kind in seen:
            continue
        seen.add(kind)
        pending.extend(kind.__subclasses__())
        data, static = [], []
        for item in fields(kind):
            (static if item.metadata.get("static") else data).append(item.name)
        backend.register(kind, tuple(data), tuple(static))


def _install_jax_trees() -> None:
    """Publish the tree registry and result policy without importing any JAX kernels."""
    global prng_key
    # Wait for an in-flight import before taking the registry lock. The importing
    # thread itself may need that lock to finish installing the PyTrees.
    from jax import dtypes, tree_util

    with _registration:
        if prng_key is not None:
            return
        jax_registration.register_literal(tree_util)
        _register(jax_registration)
        install_result_runtime(
            ResultRuntime(
                native_backend_of,
                array_namespace,
                canonical_dtype,
                status_reference,
                tree_util,
                _checkify,
                _result_flatten,
                run_handle,
                run_nodes,
                is_shape_spec,
            )
        )
        prng_key = dtypes.prng_key


def _prepare_torch_trees() -> None:
    """Make every Structax record a PyTorch container before its first tensor is read.

    Structax cannot be the first to import PyTorch, so this runs when the backends
    load after it, and otherwise when a tensor or a result first arrives. The kernel
    table is still built on its first use.
    """
    global _torch_trees
    # Dynamo cannot trace the registry. Its own entry points select the backend.
    if _torch_trees or capturing_graph() or not torch_registration.imported():
        return
    with _registration:
        if not _torch_trees:
            _register(torch_registration)
            _torch_trees = True


def _ensure_jax() -> None:
    """Initialize the numerical backend only when selected or needed for dtype policy."""
    global _jax_ready
    if _jax_ready:
        return
    try:
        from .jax import JAX
    except ModuleNotFoundError as exc:
        if exc.name not in ("jax", "jaxlib"):
            raise
        return
    prepare_results()
    with _registration:
        if "jax" not in _backends:
            _backends["jax"] = JAX()
    _jax_ready = True


def prepare_results() -> None:
    """Ensure the tree policy is installed before traversing user-defined containers."""
    if prng_key is None and jax_registration.imported():
        _install_jax_trees()
    _prepare_torch_trees()


def register_kinds(*roots: type) -> None:
    """Make these kinds and their subclasses containers of arrays for every backend's
    transformations: now for backends already created, and for any other when it is
    first created."""
    with _registration:
        _roots.update(roots)
        if prng_key is not None and "jax" not in _backends:
            _register(jax_registration)
        if _torch_trees and "torch" not in _backends:
            _register(torch_registration)
        for backend in _backends.values():
            _register(backend)


def snapshot(array):
    """Keep the current value of an array, preserving its derivative and device."""
    if isinstance(array, np.ndarray):
        return array.copy()
    if is_torch_array(array):
        return array.clone()
    return array


_KEYS = {
    "numpy": "A NumPy key must be a scalar integer seed array",
    "torch": "A PyTorch key must be a scalar integer seed tensor",
    "jax": "A JAX key must be a typed key or a pair of uint32 words",
}


def _key_dtype(value, dtype, family):
    """Check an untyped random key against the form its backend draws from.

    A bare dtype, as when the arrays of a batch are checked against their plan, has
    no shape to check. A shape-only stand-in for a slice of a batch belongs to no
    backend, so it may have either form: its arrays are checked when they are bound.
    """
    shape = None if isinstance(value, (type, np.dtype)) else getattr(value, "shape", None)
    seed = dtype.kind in "iu" and shape in (None, ())
    words = dtype == np.uint32 and shape in (None, (2,))
    if family is None:
        if seed or words:
            return "key"
        raise TypeError(
            "A random key must be a scalar integer seed, or for JAX a typed key or "
            "a pair of uint32 words"
        )
    if not (words if family == "jax" else seed):
        raise TypeError(_KEYS[family])
    return "key"


def canonical_dtype(dtype, *, key=False) -> np.dtype | str:
    """The NumPy dtype of an array or dtype of any backend, read from its type alone.
    A random key has the dtype "key": a typed JAX key always, and any other array
    when it stands in a key's place."""
    if isinstance(dtype, np.dtype) and not key:
        return dtype
    value = dtype
    if not isinstance(dtype, (type, np.dtype)):
        dtype = getattr(dtype, "dtype", dtype)
        if type(dtype).__module__ == "torch":
            # An import statement, which Dynamo runs where it traces one. It refuses
            # to trace `import_module`, and the backend must load before Dynamo's graph ends.
            from .torch import fast_numpy_dtype

            _prepare_torch_trees()
            dtype = fast_numpy_dtype(dtype)
            return _key_dtype(value, dtype, "torch") if key else dtype
        if not key and _jax_ready and isinstance(dtype, np.dtype):
            # The common case once JAX is loaded: an array or a symbolic value with
            # a NumPy dtype, never a typed key, a PyTorch dtype or a bare type.
            host = isinstance(value, (np.ndarray, np.generic))
            if host and _using_numpy():
                return dtype
            if host or is_jax_array(value) or is_shape_spec(value):
                from .jax import physical_dtype

                return physical_dtype(dtype)
            return dtype
    if isinstance(dtype, str) and dtype == "key":
        return "key"
    if type(dtype).__module__ == "torch":
        from .torch import fast_numpy_dtype

        _prepare_torch_trees()
        dtype = fast_numpy_dtype(dtype)
        return _key_dtype(value, dtype, "torch") if key else dtype
    # A Torch tensor never needs JAX's key policy. In particular, a first
    # Dynamo trace after importing JAX must not enter the registration lock.
    if not _jax_ready and jax_registration.imported():
        _ensure_jax()
    if prng_key is not None and getattr(dtype, "type", None) is prng_key:
        if key and getattr(value, "shape", ()) != ():
            raise TypeError("Expected one typed JAX key")
        return "key"
    if key and dtype is value and not isinstance(value, (type, np.dtype)):
        # Neither an array nor a dtype: a Python number, a string, a generator.
        raise TypeError(
            f"A random key must be an array, got {type(value).__name__}: pass a typed "
            "JAX key, or an integer seed array of the NumPy or PyTorch backend"
        )
    dtype = np.dtype(dtype)
    if not key and isinstance(value, (str, type)):
        return dtype
    host = isinstance(value, (np.ndarray, np.generic))
    bare = isinstance(value, (type, np.dtype))
    if (host or bare) and _using_numpy():
        return _key_dtype(value, dtype, "numpy") if key else dtype
    if (host or is_jax_array(value) or is_shape_spec(value)) and "jax" in _backends:
        from .jax import physical_dtype

        dtype = physical_dtype(dtype)
    if not key:
        return dtype
    jax_key = host or bare or is_jax_array(value) or is_shape_spec(value)
    return _key_dtype(value, dtype, "jax" if jax_key else None)


def array_dtype(value) -> np.dtype:
    """The dtype of an ordinary array, including masks, indices and statuses."""
    dtype = canonical_dtype(value)
    if isinstance(dtype, str):
        raise TypeError("A random key cannot be used as a numeric or Boolean array")
    return dtype


def arithmetic_dtype(value) -> np.dtype:
    """The dtype of an array used as numbers: an operator's entries, a weight, or a
    query's vector. Boolean arrays and unsupported arithmetic dtypes are refused
    with what to pass instead. Indices, keys and statuses use `canonical_dtype`."""
    dtype = array_dtype(value)
    if dtype == np.dtype(bool):
        raise TypeError(
            "A Boolean array has no arithmetic as a matrix or vector; "
            "cast it to an integer or floating dtype, e.g. a.astype(int)"
        )
    if dtype.name == "bfloat16":
        raise TypeError("Structax does not support bfloat16 arithmetic. Cast to float32.")
    native = getattr(value, "dtype", value)
    if type(native).__module__ == "torch" and dtype.kind == "u" and dtype.itemsize > 1:
        raise TypeError(
            f"PyTorch has no arithmetic for {native}; pass torch.int64 or a floating tensor"
        )
    return dtype


def is_device_array(value):
    """An array carrying its own execution backend rather than host input data."""
    return is_jax_array(value) or is_torch_array(value)


def host_array(value):
    """Detach storage for serialization, resolving lazy conjugate and sign views."""
    if is_torch_array(value):
        value = value.detach().resolve_conj().resolve_neg().cpu().numpy()
    return np.asarray(value)


def status_reference(codes):
    """Choose the device on which to aggregate concrete and traced statuses."""
    # Avoid tracing array-api-compat's cached JAX predicates inside Dynamo.
    for code in codes:
        if is_torch_array(code):
            return code
    return next((c for c in codes if is_jax_array(c)), None)


def dynamo_compiling() -> bool:
    """Detect Dynamo bytecode tracing without importing an optional runtime."""
    compiler = modules.get("torch.compiler")
    return compiler is not None and compiler.is_dynamo_compiling()


def run_domain(function, args, kwargs, *, allow_fullgraph=True):
    """Capture a domain call in fullgraph mode, or leave Dynamo when graph breaks are allowed."""
    if "torch.compiler" in modules:
        from .torch import compiled_domain, fullgraph, outside_compiler

        if dynamo_compiling():
            if allow_fullgraph and fullgraph():
                return compiled_domain(function, args, kwargs, _initialize_torch)
            return outside_compiler(function, args, kwargs)
        if capturing_graph():
            return function(*args, **kwargs)
        return outside_compiler(function, args, kwargs)
    return function(*args, **kwargs)


def run_domain_fullgraph(function, args, kwargs=None):
    """Capture a domain method in one graph when Dynamo compiles with fullgraph=True."""
    if dynamo_compiling():
        from .torch import compiled_domain, fullgraph

        if fullgraph():
            return compiled_domain(
                function, args, {} if kwargs is None else kwargs, _initialize_torch
            )
    return function(*args) if kwargs is None else function(*args, **kwargs)


def static_check(check, owner, name, *, runtime=False):
    """Evaluate a metadata check on its original Python objects during graph capture.

    When `runtime` is true, also emit an ordered check into the captured graph so
    cached compiled calls detect in-place mutations without recompiling.
    """
    if capturing_graph():
        from .torch import static_check as evaluate

        return evaluate(check, owner, name, runtime=runtime)
    return check(owner, name)


def static_union(existing, additions):
    """Construct immutable metadata once outside a tracing compiler's tensor graph."""
    if capturing_graph():
        from .torch import static_union as build

        return build(existing, additions)
    return existing.union(additions)


def run_nodes(function, tree):
    """Apply a map of the arrays in one tree, keeping the storage contract of its handles.

    In a graph the function also receives pairs of nodes and results already mapped.
    """
    if dynamo_compiling():
        from .torch import fullgraph, outside_compiler
        from .torch_capture import compiled_nodes, contains_shared

        if contains_shared(tree):
            # A resumed Dynamo frame cannot rebuild immutable operator metadata.
            if not fullgraph():
                return outside_compiler(function, (tree,), {})
            return compiled_nodes(function, tree, by_name)
    return function(tree)


def _needs_domain_recover(value) -> bool:
    """Whether recovery needs domain capture to avoid Dynamo's getattr_static failure."""
    from ..result import Diagnostics, Result

    if isinstance(value, (Result, Diagnostics)):
        return _needs_domain_recover(value.value) if isinstance(value, Result) else False
    if isinstance(value, PyTreeNode):
        return True
    if isinstance(value, dict):
        return any(_needs_domain_recover(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(_needs_domain_recover(v) for v in value)
    return False


def run_handle(function, args, policy=(), *, shared_only=False):
    """Capture operations on shared handles with the same storage contract as eager calls."""
    if dynamo_compiling():
        from .torch import compiled_domain, fullgraph, outside_compiler
        from .torch_capture import compiled_handle, contains_shared

        if shared_only and not contains_shared(args):
            if fullgraph() and _needs_domain_recover(args):
                return compiled_domain(function, (*args, *policy), {}, _initialize_torch)
            return function(*args, *policy)
        # A resumed Dynamo frame cannot rebuild immutable operator metadata.
        if not fullgraph():
            return outside_compiler(function, (*args, *policy), {})
        return compiled_handle(function, args, policy, by_name)
    return function(*args, *policy)


def run_captured(boundary, receiver, args, kwargs):
    """Load the graph adapter only inside the compiler that requested it."""
    if not dynamo_compiling():
        if receiver is not None:
            from types import MethodType

            return boundary.execute(MethodType(boundary.build_queries, receiver), args, kwargs)
        return boundary.execute(boundary.build_queries, args, kwargs)
    from .torch_capture import compiled_compute

    return compiled_compute(boundary, receiver, args, kwargs, by_name)


def capturing_graph() -> bool:
    """Detect Dynamo before a query has inputs, without importing an optional runtime."""
    compiler = modules.get("torch.compiler")
    return compiler is not None and compiler.is_compiling()


def _initialize_torch() -> Backend:
    """Initialize and register the PyTorch backend outside Dynamo's lock tracing."""
    from . import torch as _torch_mod
    from . import torch_capture as _torch_capture  # noqa: F401  # ensure _Record PyTree registration

    if "torch" in _backends:
        _torch_mod._torch_box.backend = _backends["torch"]
        return _backends["torch"]
    with _registration:
        if "torch" not in _backends:
            try:
                backend: Backend = _torch_mod.Torch()
            except ModuleNotFoundError as exc:
                if exc.name == "torch":
                    raise Unsupported("The PyTorch backend needs torch to be installed") from exc
                raise
            _register(backend)
            _backends["torch"] = backend
        _torch_mod._torch_box.backend = _backends["torch"]
    return _backends["torch"]


def by_name(name: str) -> Backend:
    """The named backend. Load optional backends on first use."""
    if not isinstance(name, str):
        raise ValueError(f"Expected a backend name, got {name!r}")
    if name == "torch" and dynamo_compiling():
        from .torch import _torch_box, setup_backend

        setup_backend(_initialize_torch)
        return _torch_box.backend
    if name == "jax":
        _ensure_jax()
    if name in _backends:
        return _backends[name]
    if name == "jax":
        raise Unsupported("The JAX backend needs jax and jaxlib")
    if name not in ("torch", "numpy"):
        raise ValueError(f"Unknown backend {name!r}")
    with _registration:
        if name not in _backends:
            backend: Backend
            try:
                if name == "torch":
                    from .torch import Torch, _torch_box

                    backend = Torch()
                    _torch_box.backend = backend
                else:
                    from .numpy import NumPy

                    backend = NumPy()
            except ModuleNotFoundError as exc:
                if name == "torch" and exc.name == "torch":
                    raise Unsupported("The PyTorch backend needs torch to be installed") from exc
                if name == "numpy" and exc.name == "scipy":
                    raise Unsupported("The NumPy backend needs scipy to be installed") from exc
                raise
            _register(backend)
            _backends[name] = backend
    return _backends[name]


def providing(kernel: str) -> tuple[Backend, ...]:
    """Backends available to dispatch with a routine for `kernel`, in name order.

    The explicit NumPy backend is listed when selected or when JAX is absent.
    """
    _ensure_jax()
    with _registration:
        return tuple(
            backend
            for name, backend in sorted(_backends.items())
            if (name != "numpy" or _using_numpy()) and kernel in backend.kernels
        )


@contextmanager
def use_backend(name: str):
    """Select a backend for building, planning and running queries in this context.

    Use NumPy arrays with `use_backend("numpy")`. Leave the context to restore automatic
    dispatch, which treats plain NumPy arrays as JAX inputs when JAX is installed.

    Examples:
        >>> with stx.use_backend("numpy"):
        ...     x = stx.compute(stx.solve(stx.diag(np.array([2.0, 4.0])), np.ones(2)))
        >>> print(type(x).__name__, x.dtype, x)
        ndarray float64 [0.5  0.25]

        Outside the context the same NumPy inputs run on JAX, in 32-bit precision
        unless `jax_enable_x64` is set:

        >>> y = stx.compute(stx.solve(stx.diag(np.array([2.0, 4.0])), np.ones(2)))
        >>> print(type(y).__name__, y.dtype)
        ArrayImpl float32
    """
    backend = by_name(name)
    token = _selected.set(name)
    try:
        yield backend
    finally:
        _selected.reset(token)


def _default_backend():
    _ensure_jax()
    return "jax" if "jax" in _backends else "numpy"


def native_backend_of(x) -> type[Backend]:
    """Array hooks for materialized values, independent of the planning context."""
    if is_torch_array(x):
        from .torch import Torch

        return Torch
    if is_jax_array(x) or is_shape_spec(x):
        _ensure_jax()
        from .jax import JAX

        return JAX
    from .numpy import NumPy

    return NumPy


def _result_flatten(node):
    """Expose foreign PyTree children, preserving native sharing maps and metadata."""

    def child(value):
        return value is not node

    registries = []
    if prng_key is not None:
        from jax import tree_util

        registries.append(tree_util.tree_flatten)
    if modules.get("torch") is not None:
        from torch.utils._pytree import tree_flatten, tree_leaves

        # Probe Structax storage directly. Flattening a shared handle with
        # the wrong registry would translate its layout before selection.
        leaves = array_leaves(node) if isinstance(node, PyTreeNode) else tree_leaves(node)
        if any(is_torch_array(x) for x in leaves):
            registries.insert(0, tree_flatten)
        else:
            registries.append(tree_flatten)
    for flatten in registries:
        children, spec = flatten(node, is_leaf=child)
        if not (len(children) == 1 and children[0] is node):
            return children, spec
    return None


def tree_backend(tree):
    """Choose a native PyTree registry before interpreting user-defined containers.

    PyTorch can register containers unknown to JAX and preserves dictionary order.
    Probe its registry only when the caller has loaded PyTorch.
    """
    if modules.get("torch") is not None:
        from torch.utils._pytree import tree_leaves

        if any(is_torch_array(x) for x in tree_leaves(tree)):
            return by_name("torch")
    return by_name("jax")


def storage_backend(array):
    """Preserve the native backend when reading stored entries, unless one was selected."""
    if _selected.get() is None and isinstance(array, np.ndarray):
        return use_backend("numpy")
    return nullcontext()


def _using_numpy():
    return (_selected.get() or _default_backend()) == "numpy"


_batch_inputs: ContextVar[tuple] = ContextVar("batch_inputs", default=())


@contextmanager
def building_batch(arrays):
    token = _batch_inputs.set(arrays)
    try:
        yield
    finally:
        _batch_inputs.reset(token)


def query_key(key, operator):
    """Normalize only seeds and generators. Array and symbolic keys retain identity."""
    if isinstance(key, (bool, np.bool_)):
        raise TypeError("A random key cannot be a bool")
    if key is None:
        return key
    compiling = capturing_graph()
    if compiling:
        from .torch import guard_generator

        guard_generator(key)
    if isinstance(key, Integral):
        key = int(key)
    elif hasattr(key, "dtype"):
        return key
    batch = () if compiling else _batch_inputs.get()
    torch_generator = isinstance(key, getattr(modules.get("torch"), "Generator", ()))
    if isinstance(key, np.random.Generator) or torch_generator:
        message = (
            "Mutable generators are eager-only. Use an integer key in jax.jit, jax.grad, "
            "jax.vmap, torch.compile or stx.batch"
        )
        if compiling or batch:
            raise TypeError(message)
        if jax_registration.imported():
            from jax._src.core import trace_ctx

            if not trace_ctx.is_top_level():
                raise TypeError(message)
    elif not isinstance(key, int):
        return key
    leaves = batch or array_leaves(operator)
    like = leaves[0] if leaves else None
    backend = by_name("torch") if torch_generator and operator is None else backend_of(*leaves)
    if isinstance(key, np.random.Generator) and backend.name != "numpy":
        key = int(key.integers(0, 2**31 - 1))
    return backend.sample_key(key, like=like)


def is_shape_spec(value):
    """Recognize a concrete JAX specification without loading an optional runtime."""
    if (
        value is None
        or type(value) in (int, float, bool, complex, str, bytes)
        or is_torch_array(value)
    ):
        return False
    return isinstance(value, getattr(modules.get("jax"), "ShapeDtypeStruct", ()))


def require_values(arrays):
    if any(is_shape_spec(x) for x in arrays):
        raise TypeError(
            "jax.ShapeDtypeStruct is for plan, explain and cost only. "
            "Supply real arrays for execution or tuning."
        )


def backend_key(*arrays: Any) -> str:
    """Resolve the storage identity for layouts, even before a kernel table is loaded."""
    selected = _selected.get()
    families = set()
    pending = list(arrays)
    while pending:
        x = pending.pop()
        if x is None or type(x) in (int, float, bool, complex, str, bytes):
            continue
        if isinstance(x, (tuple, list)):
            pending.extend(x)
        elif isinstance(x, dict):
            pending.extend(x.values())
        elif is_torch_array(x):
            families.add("torch")
        elif isinstance(x, (np.ndarray, np.generic)) and _using_numpy():
            families.add("numpy")
        elif is_shape_spec(x):
            families.add("jax")
        elif hasattr(x, "__dlpack__") or hasattr(x, "__jax_array__"):
            module = type(x).__module__.split(".")[0]
            if module in ("jax", "jaxlib", "numpy") or hasattr(x, "__jax_array__"):
                families.add("jax")
            else:
                families.add(module)
    if len(families) > 1:
        raise TypeError(f"Cannot mix array backends: {', '.join(sorted(families))}")
    if selected is not None:
        if families and selected not in families:
            if selected == "numpy":
                raise Unsupported(
                    "The NumPy backend is eager-only and has no automatic differentiation. "
                    "Pass NumPy arrays to this context."
                )
            raise TypeError(f"The {selected} backend cannot use {next(iter(families))} arrays")
        return selected
    family = next(iter(families)) if families else _default_backend()
    if family == "jax":
        _ensure_jax()
    if family not in ("torch", "numpy") and family not in _backends:
        raise Unsupported(f"No backend for {family} arrays")
    return family


def backend_of(*arrays: Any) -> Backend:
    """The backend of these arrays. Mixing backends is an error."""
    if arrays and not dynamo_compiling() and _selected.get() is None and "torch" in _backends:
        torch_mod = modules.get("torch")
        if torch_mod is not None:
            tensor_cls = torch_mod.Tensor
            if len(arrays) == 1 and isinstance(arrays[0], tensor_cls):
                return _backends["torch"]
            has_tensor = False
            pure = True
            for item in arrays:
                if isinstance(item, tensor_cls):
                    has_tensor = True
                elif type(item) not in (int, float, bool, complex, type(None)):
                    pure = False
                    break
            if pure and has_tensor:
                return _backends["torch"]
    return by_name(backend_key(*arrays))


def scaled_mul3(a: Any, b: Any, c: Any) -> Any:
    """Overflow/underflow-safe triple product with runtime-cotangent-balanced AD."""
    if is_torch_array(a) or is_torch_array(b) or is_torch_array(c):
        from .torch_scaling import scaled_mul3 as _torch_scaled_mul3

        return _torch_scaled_mul3(a, b, c)
    if backend_key(a, b, c) == "jax":
        from .jax_scaling import scaled_mul3 as _jax_scaled_mul3

        return _jax_scaled_mul3(a, b, c)
    from .numpy import scaled_mul3 as _numpy_scaled_mul3

    return _numpy_scaled_mul3(a, b, c)


__all__ = [
    "Backend",
    "arithmetic_dtype",
    "array_dtype",
    "backend_of",
    "by_name",
    "canonical_dtype",
    "providing",
    "register_kinds",
    "scaled_mul3",
    "working_dtype",
]


def _checkify(status, message):
    import jax.numpy as jnp
    from jax.experimental import checkify

    checkify.check(jnp.all(jnp.asarray(status) == 0), message)


install_result_runtime(
    ResultRuntime(
        native_backend_of,
        array_namespace,
        canonical_dtype,
        status_reference,
        flatten=_result_flatten,
        run_handle=run_handle,
        run_nodes=run_nodes,
        is_shape_spec=is_shape_spec,
    )
)
register_kinds(Result, Diagnostics, CachedFactors)
jax_registration.when_imported(_install_jax_trees)
_prepare_torch_trees()


def explicit_output_spec(name, function, *arrays):
    """`output_spec`, refusing a function whose result varies with a captured tensor.

    JAX reports a captured tracer by itself. PyTorch would drop the derivative, and
    the evaluation that finds the shape also shows it.
    """
    backend = backend_of(*arrays)
    if backend.name != "torch" or modules["torch.compiler"].is_dynamo_compiling():
        return backend.output_spec(function, *arrays)
    from .torch import result_spec
    from .torch_closures import evaluate_closed

    return result_spec(evaluate_closed(name, function, *arrays))


def implicit_kernel(initial, args):
    """Select a tensor-only iteration when the native transform needs one."""
    if capturing_graph():
        from .torch_implicit import solve

        return solve
    if "torch" in modules and modules["torch"]._C._are_functorch_transforms_active():
        from .torch_implicit import solve
        from .torch_loops import mapped

        if mapped((initial, args)):
            by_name("torch")
            return solve
    return None


def can_capture_implicit(initial, options):
    """Decide before entering the strict tensor-only loop boundary."""
    from .torch_implicit import eligible

    return eligible(initial, options)
