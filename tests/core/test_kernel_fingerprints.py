"""Portable kernel identity covers implementations, callbacks and captured settings."""

import gc
import os
import shutil
import subprocess
import sys
import weakref
from functools import partial

import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.backends import by_name
from structax.kernels.library import routine


def _shape(x, **kwargs):
    return x.shape, x.dtype


def _cost(x, **kwargs):
    return x.shape[0]


def _declare(body, **options):
    return k.composite_kernel(
        name="gain",
        kernel_id="tests.gain",
        result=options.pop("result", _shape),
        flops=options.pop("flops", _cost),
        **options,
    )(body)


def _capture(value):
    def multiply(x):
        return value * x

    return multiply


def _default(value):
    def multiply(x, *, scale=value):
        return scale * x

    return multiply


def _nested(value):
    helper = _capture(value)

    def multiply(x):
        return helper(x)

    return multiply


def _multiply(scale, x):
    return scale * x


def _identity(body, **options):
    return k.Kernels(_declare(body, **options)).fingerprint


@pytest.mark.parametrize("factory", [_capture, _nested, _default])
def test_distinct_captured_values(factory):
    values = [
        True,
        1,
        1.0,
        1 + 0j,
        2,
        3,
        (1, "a"),
        ("a", 1),
        frozenset({2, "a"}),
        frozenset({3, "a"}),
        np.array([2], dtype=np.int32),
        np.array([3], dtype=np.int32),
        np.array([[2]], dtype=np.int32),
        np.array([2], dtype=np.uint32),
    ]
    assert len({_identity(factory(v)) for v in values}) == len(values)
    assert _identity(factory(np.array([2]))) == _identity(factory(np.array([2])))


def test_partial_function_arguments_and_keywords():
    def divide(scale, x):
        return x / scale

    def times(x, *, scale):
        return x * scale

    bodies = [
        partial(_multiply, 2),
        partial(_multiply, 3),
        partial(divide, 2),
        partial(times, scale=2),
        partial(times, scale=3),
    ]
    assert len({_identity(body) for body in bodies}) == len(bodies)
    assert _identity(partial(_multiply, 2)) == _identity(partial(_multiply, 2))


@pytest.mark.parametrize(
    "callback", ["result", "flops", "memory", "depth", "kernel_class", "regions"]
)
def test_callback_captures(callback):
    def identity(value):
        return _identity(_capture(1), **{callback: _capture(value)})

    assert identity(2) == identity(2)
    assert identity(2) != identity(3)


@pytest.mark.parametrize("value", [[1], {"x": 1}, {1}, {2}, object(), np.array([object()])])
def test_mutable_or_opaque_captures_require_live_binding(value):
    for body in (_capture(value), _nested(value), _default(value)):
        with pytest.raises(TypeError, match="config=.*portable=False"):
            _identity(body)
        assert k.Kernels(_declare(body, portable=False)).live_only == ("tests.gain",)
    with pytest.raises(TypeError, match="portable=False"):
        _identity(_capture(1), flops=_capture(value))


def test_empty_and_recursive_cells():
    value = 1

    def empty(x):
        return x * value

    del empty.__closure__[0].cell_contents

    def recursive(x):
        return recursive(x)

    for body in (empty, recursive):
        with pytest.raises(TypeError, match="portable=False"):
            _identity(body)


def test_bound_execution_and_checkpoint_require_same_capture(tmp_path):
    def rules(value):
        kernels = k.Kernels(_declare(_capture(value)))
        defaults = stx.api.default_rules
        return defaults.with_kernels(k.Kernels.compose(defaults.kernels, kernels))

    backend = by_name("numpy")
    original = rules(2)
    ref = original.bind(backend).resolve("gain")
    with rules(2).bind(backend).use():
        np.testing.assert_equal(routine(backend, ref)(np.ones(2)), [2, 2])
    with rules(3).bind(backend).use(), pytest.raises(stx.Unsupported, match="Stale"):
        routine(backend, ref)(np.ones(2))

    with stx.use_backend("numpy"):
        query = stx.diag(np.ones(2)) @ np.ones(2)
        path = tmp_path / "plan.json"
        stx.serialization.save_plan(stx.plan(query, rules=original), path)
        restored = stx.serialization.load_plan(path, rules=rules(2))
        np.testing.assert_equal(restored(query), np.ones(2))
        with pytest.raises(ValueError, match="fingerprint"):
            stx.serialization.load_plan(path, rules=rules(3))


def test_portable_identity_across_processes_and_paths(tmp_path):
    source = """
from functools import partial
import numpy as np
import structax as stx
from structax import kernels as k

def make(factors):
    def body(x, *, fn=partial(times, scale=np.array([2]))):
        return fn(x) * len(factors)
    return k.composite_kernel(result=lambda x, **_: (x.shape, x.dtype),
                              flops=lambda x, **_: len(factors))(body)

def times(x, *, scale):
    return x * scale

print(k.Kernels.compose(stx.api.default_rules.kernels,
                        k.Kernels(make(frozenset({"a", "b", 1})))).fingerprint)
"""

    def fingerprint(seed):
        path = tmp_path / f"checkout{seed}.py"
        path.write_text(source)
        return subprocess.check_output(
            [sys.executable, str(path)], text=True, env={**os.environ, "PYTHONHASHSEED": str(seed)}
        )

    assert fingerprint(1) == fingerprint(2)


def test_mutation_invalidates_execution_and_persistence():
    def times(x, *, scale):
        return x * scale

    array = np.array([2])
    body = partial(times, scale=2)
    for fn, storage, key in ((_capture(array), array, 0), (body, body.keywords, "scale")):
        library = k.Kernels(_declare(fn))
        backend = by_name("numpy")
        binding = library.bind(backend)
        ref = binding.resolve("gain")
        library.require_portable()
        np.testing.assert_equal(routine(backend, ref)(np.ones(1)), [2])
        storage[key] = 3
        with pytest.raises(stx.Unsupported, match="Stale"):
            routine(backend, ref)(np.ones(1))
        with pytest.raises(stx.Unsupported, match="Stale"):
            library.require_portable()


def test_immutable_config_and_partial_callbacks():
    def cost(x, *, factor, bias):
        return factor * x.shape[0] + bias

    def identity(**options):
        return _identity(_capture(1), flops=partial(cost, **options))

    assert identity(factor=1, bias=2) == identity(bias=2, factor=1)
    assert identity(factor=1, bias=2) != identity(factor=2, bias=1)
    assert _identity(_capture(1), config=(("factor", 1),)) != _identity(
        _capture(1), config=(("factor", True),)
    )
    with pytest.raises(TypeError, match="portable=False"):
        identity(factor=[], bias=2)


def test_named_numpy_ufunc_and_partial_default_name():
    assert _identity(_capture(np.add)) != _identity(_capture(np.multiply))
    operation = k.composite_kernel(result=_shape, flops=_cost)(partial(_multiply, 2))
    assert operation.spec.name == "_multiply"
    with stx.use_backend("numpy"), k.Kernels(operation).bind(by_name("numpy")).use():
        np.testing.assert_array_equal(operation(np.ones(2)), [2, 2])


def _loop_gains():
    for factor in (2.0, 3.0):

        def gain(x):
            return factor * x

        yield gain


@pytest.mark.parametrize("change", ["loop", "nonlocal", "empty", "nested", "callback"])
def test_changed_cell_invalidates_sealed_library(tmp_path, change):
    factor = 2.0

    def gain(x):
        return factor * x

    def nested(x):
        return gain(x)

    def cost(x):
        return gain(x.shape[0])

    def update():
        nonlocal factor
        if change == "empty":
            del factor
        else:
            factor = 3.0

    if change == "loop":
        gains = _loop_gains()
        operation = _declare(next(gains))
    elif change == "callback":
        operation = _declare(_capture(2), flops=cost)
    else:
        operation = _declare(nested if change == "nested" else gain)

    defaults = stx.api.default_rules
    library = k.Kernels.compose(defaults.kernels, k.Kernels(operation))
    rules = defaults.with_kernels(library)
    backend = by_name("numpy")
    binding = library.bind(backend)
    ref = binding.resolve("gain")
    with stx.use_backend("numpy"):
        query = stx.diag(np.ones(2)) @ np.ones(2)
        path = tmp_path / "plan.json"
        stx.serialization.save_plan(stx.plan(query, rules=rules), path)
        restored = stx.serialization.load_plan(path, rules=rules)
        np.testing.assert_equal(restored(query), np.ones(2))
        with binding.use():
            binding.check_current()
            library.require_portable()
            np.testing.assert_equal(routine(backend, ref)(np.ones(2)), [2, 2])

        if change == "loop":
            next(gains)
        else:
            update()

        with pytest.raises(stx.Unsupported, match="Stale"):
            binding.check_current()
        with pytest.raises(stx.Unsupported, match="Stale"):
            library.require_portable()
        with pytest.raises(stx.Unsupported, match="Stale"):
            library.bind(backend)
        with pytest.raises(stx.Unsupported, match="Stale"), binding.use():
            pytest.fail("entered stale binding")
        with pytest.raises(stx.Unsupported, match="Stale"):
            routine(backend, ref)(np.ones(2))
        with pytest.raises(stx.Unsupported, match="Stale"):
            stx.serialization.load_plan(path, rules=rules)


@pytest.mark.parametrize("keyword", [False, True])
def test_changed_function_defaults_invalidate_sealed_library(keyword):
    def gain(x, scale=2):
        return scale * x

    body = _default(2) if keyword else gain
    operation = _declare(
        body, result=lambda x, scale=2: (x.shape, x.dtype), flops=lambda x, scale=2: x.shape[0]
    )
    library = k.Kernels(operation)
    library.require_portable()
    if keyword:
        body.__kwdefaults__["scale"] = 3
    else:
        body.__defaults__ = (3,)
    with pytest.raises(stx.Unsupported, match="Stale"):
        library.require_portable()


def test_factory_fingerprints_are_independent_of_code_cache_order():
    from structax.serialization.plans import _code_signature

    def factory(name):
        namespace = {"__name__": "provider"}
        exec(
            f"""def {name}(factor):
    def gain(x):
        def inner(y):
            return y * factor
        return inner(x)
    return gain
""",
            namespace,
        )
        return namespace[name](2)

    make, craft = factory("make"), factory("craft")
    assert make.__qualname__ != craft.__qualname__

    def in_order(first, second):
        _code_signature.cache_clear()
        return [(_identity(fn), _code_signature(fn.__code__)) for fn in (first, second)]

    forward = in_order(make, craft)
    assert forward == in_order(craft, make)[::-1]
    assert forward[0][0] != forward[1][0]
    assert forward[0][1] == forward[1][1]


@pytest.mark.parametrize("change", ["cell", "default", "array"])
def test_instruction_checks_only_its_own_captures(tmp_path, change):
    scale = np.array([2.0]) if change == "array" else 2.0
    gain = _default(scale) if change == "default" else _capture(scale)
    other = k.composite_kernel(
        name="other_gain", kernel_id="tests.other_gain", result=_shape, flops=_cost
    )(_capture(3.0))
    defaults = stx.api.default_rules
    library = k.Kernels.compose(defaults.kernels, k.Kernels(_declare(gain), other))
    rules = defaults.with_kernels(library)
    backend = by_name("numpy")
    binding = library.bind(backend)
    changed = binding.resolve("gain")
    healthy = binding.resolve("other_gain")
    with stx.use_backend("numpy"):
        path = tmp_path / "plan.json"
        query = stx.diag(np.ones(2)) @ np.ones(2)
        stx.serialization.save_plan(stx.plan(query, rules=rules), path)
        binding.check_current("gain")
        np.testing.assert_equal(routine(backend, changed)(np.ones(2)), [2, 2])

        if change == "cell":
            gain.__closure__[0].cell_contents = 4.0
        elif change == "default":
            gain.__kwdefaults__["scale"] = 4.0
        else:
            scale[0] = 4.0

        binding.check_current("other_gain")
        np.testing.assert_equal(routine(backend, healthy)(np.ones(2)), [3, 3])
        with pytest.raises(stx.Unsupported, match="Stale"):
            binding.check_current("gain")
        with pytest.raises(stx.Unsupported, match="Stale"):
            routine(backend, changed)(np.ones(2))
        with pytest.raises(stx.Unsupported, match="Stale"):
            binding.check_current()
        with pytest.raises(stx.Unsupported, match="Stale"):
            library.bind(backend)
        with pytest.raises(stx.Unsupported, match="Stale"), binding.use():
            pytest.fail("entered stale binding")
        with pytest.raises(stx.Unsupported, match="Stale"):
            library.require_portable()
        with pytest.raises(stx.Unsupported, match="Stale"):
            stx.serialization.load_plan(path, rules=rules)


@pytest.mark.torch
@pytest.mark.parametrize("mutation", ["none", "before_trace", "after_trace"])
def test_fullgraph_checks_original_portable_captures(mutation):
    torch = pytest.importorskip("torch")
    scale = (2.0,)

    def gain(x, *, offset=(1.0,)):
        return x * scale[0] + offset[0]

    backend = by_name("torch")
    library = k.Kernels(_declare(gain))
    binding = library.bind(backend)
    ref = binding.resolve("gain")

    @torch.compile(fullgraph=True, backend="eager", isolate_recompiles=True)
    def run(x):
        return routine(backend, ref)(x)

    x = torch.ones(2)
    if mutation != "before_trace":
        torch.testing.assert_close(run(x), 2 * x + 1)
    if mutation != "none":
        scale = (3.0,)
        with pytest.raises(torch._dynamo.exc.Unsupported, match="Stale kernel binding"):
            run(x)


_HAS_CXX = bool(os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++"))
_TORCH_COMPILERS = [
    "eager",
    "aot_eager",
    pytest.param(
        "inductor",
        marks=pytest.mark.skipif(not _HAS_CXX, reason="Inductor needs a C++ compiler"),
    ),
]


@pytest.mark.torch
@pytest.mark.parametrize("compiler", _TORCH_COMPILERS)
def test_fullgraph_rejects_mutated_portable_array_capture(compiler):
    torch = pytest.importorskip("torch")
    scale = np.array([2.0], dtype=np.float32)

    def gain(x):
        return x * scale[0]

    backend = by_name("torch")
    library = k.Kernels(_declare(gain))
    binding = library.bind(backend)
    ref = binding.resolve("gain")

    @torch.compile(fullgraph=True, backend=compiler, isolate_recompiles=True)
    def run(x):
        return routine(backend, ref)(x)

    x = torch.ones(2, dtype=torch.float32)
    torch.testing.assert_close(run(x), 2.0 * x)
    with torch.compiler.set_stance("fail_on_recompile"):
        torch.testing.assert_close(run(3.0 * x), 6.0 * x)
        scale[0] = 5.0
        with pytest.raises(stx.Unsupported, match="Stale kernel binding"):
            run(x)


@pytest.mark.torch
def test_fullgraph_unmodified_portable_array_capture_stays_one_graph():
    torch = pytest.importorskip("torch")
    scale = np.array([2.0], dtype=np.float32)

    def gain(x):
        return x * scale[0]

    backend = by_name("torch")
    library = k.Kernels(_declare(gain))
    binding = library.bind(backend)
    ref = binding.resolve("gain")

    graphs = 0

    def count(gm, example_inputs):
        nonlocal graphs
        graphs += 1
        return gm.forward

    @torch.compile(fullgraph=True, backend=count, isolate_recompiles=True)
    def run(x):
        return routine(backend, ref)(x)

    x = torch.ones(2, dtype=torch.float32)
    torch.testing.assert_close(run(x), 2.0 * x)
    assert graphs == 1
    with torch.compiler.set_stance("fail_on_recompile"):
        torch.testing.assert_close(run(3.0 * x), 6.0 * x)
        torch.testing.assert_close(run(-x), -2.0 * x)
        assert graphs == 1
        scale[0] = 5.0
        with pytest.raises(stx.Unsupported, match="Stale kernel binding"):
            run(x)
        assert graphs == 1


@pytest.mark.torch
@pytest.mark.parametrize("compiler", _TORCH_COMPILERS)
def test_fullgraph_compiled_plan_rejects_mutated_portable_array_capture(compiler):
    torch = pytest.importorskip("torch")
    from structax.operators import Diagonal
    from structax.queries import Apply
    from structax.rules import Rules, reduction

    scale = np.array([2.0], dtype=np.float32)
    gain = _declare(
        lambda x: x * scale[0],
        requires=("mul",),
        modes=("eager", "compiled", "batched", "differentiated"),
    )

    @reduction(Apply)
    def apply_gain(a: Diagonal, vector):
        return gain(vector) * a.values

    rules = Rules((apply_gain,)).with_kernels(k.Kernels.compose(k.CORE, k.Kernels(gain)))
    d = torch.ones(2, dtype=torch.float32)
    v = torch.ones(2, dtype=torch.float32)
    plan = stx.plan(stx.apply(stx.diag(d), v), rules=rules)

    @torch.compile(fullgraph=True, backend=compiler, isolate_recompiles=True)
    def run(diag_values, vector):
        return plan(stx.apply(stx.diag(diag_values), vector))

    torch.testing.assert_close(run(d, v), 2.0 * d * v)
    with torch.compiler.set_stance("fail_on_recompile"):
        torch.testing.assert_close(run(2.0 * d, v), 4.0 * d * v)
        scale[0] = 5.0
        with pytest.raises(stx.Unsupported, match="Stale kernel binding"):
            run(d, v)


@pytest.mark.torch
def test_torch_capture_check_registry_releases_collected_libraries():
    torch = pytest.importorskip("torch")
    from structax.backends import torch as torch_backend
    from structax.kernels.library import _bind

    def build_and_warm():
        scale = np.array([2.0], dtype=np.float32)

        def gain(x):
            return x * scale[0]

        backend = by_name("torch")
        library = k.Kernels(_declare(gain))
        ref = library.bind(backend).resolve("gain")

        @torch.compile(fullgraph=True, backend="eager", isolate_recompiles=True)
        def run(x):
            return routine(backend, ref)(x)

        run(torch.ones(2, dtype=torch.float32))
        tokens = tuple(torch_backend._capture_owners[library].allocated)
        return weakref.ref(library), tokens

    library_ref, tokens = build_and_warm()
    assert tokens and all(token in torch_backend._capture_checks for token in tokens)
    _bind.cache_clear()
    torch._dynamo.reset()
    gc.collect()
    assert library_ref() is None
    assert all(token not in torch_backend._capture_checks for token in tokens)
