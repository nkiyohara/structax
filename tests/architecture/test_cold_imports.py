"""Import boundaries and nominal identity across clean interpreters."""

import subprocess
import sys

import pytest


def test_foundation_is_cold():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import structax
assert not any(name.startswith("structax.") for name in sys.modules)
from structax import errors, fields, result, limits
assert not {"jax", "torch", "scipy", "structax.backends", "structax.operators"} & sys.modules.keys()
assert result.Result(2., result.Status.OK, result.Diagnostics()).unwrap() == 2.
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("first", ["operators", "structures", "families.displacement.operators"])
def test_provider_identity_and_repeatable_registration(first):
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import sys, importlib
import structax as s
importlib.import_module("structax.{first}")
assert "structax.api.defaults" not in sys.modules
assert not any(name.startswith("structax.structures.") for name in sys.modules)
assert "structax.families.sparse" not in sys.modules
from structax import structures, operators
from structax.families.displacement.operators import CauchyLike
from structax.backends import register_kinds
from concurrent.futures import ThreadPoolExecutor
import jax
import numpy as np
op = operators.diag(np.ones(2))
assert jax.tree.leaves(op)[0] is op.values
with ThreadPoolExecutor(4) as pool:
    list(pool.map(register_kinds, [operators.Operator] * 8))
assert s.Operator is operators.Operator
assert s.diag is operators.diag
assert structures.cauchy_like is importlib.import_module(CauchyLike.__module__).cauchy_like
assert jax.tree.leaves(op)[0] is op.values
""",
        ],
        check=True,
    )


def test_sparse_provider_owns_its_types_in_a_clean_process():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from structax.families.sparse import direct
from structax.families import sparse
assert direct.analysis.StaticSparse is direct.StaticSparse is sparse.StaticSparse
assert direct.factor.Inertia is direct.Inertia
assert direct.selected_inverse.SelectedInverseEntries is direct.SelectedInverseEntries
assert direct.updates.SparseCholeskyUpdate is direct.SparseCholeskyUpdate
assert "structax.structures" not in sys.modules
assert "structax.api.defaults" not in sys.modules
""",
        ],
        check=True,
    )


_LIGHT_IMPORT = """
import sys
from importlib import import_module
from types import SimpleNamespace
import structax as stx

def check(name, owner):
    # Keep checking the lightweight definition modules independently of the
    # public catalogs that also load providers (tensor_ops) or defaults (api).
    public = {"Property": "properties", "Method": "methods", "CG": "methods",
              "Rules": "rules", "Provider": "rules", "Query": "queries",
              "Axis": "algebra", "TensorNetwork": "algebra"}
    if owner in ("queries", "algebra") and name in public:
        module = import_module("structax." + owner)
    else:
        module = getattr(stx, public[name]) if name in public else stx
    obj = getattr(module, name)
    assert vars(module)[name] is obj is getattr(module, name), name
    assert obj is getattr(import_module("structax." + owner), name), name
    forbidden = (
        "jax", "jaxlib", "torch", "scipy", "structax.facade", "structax.api",
        "structax.families", "structax.functions", "structax.generic",
        "structax.integrations", "structax.preconditioning", "structax.structures",
    )
    loaded = {m for m in sys.modules if m in forbidden or m.startswith(
        tuple(prefix + "." for prefix in forbidden)
    )}
    assert not loaded, loaded
"""


@pytest.mark.parametrize(
    "owner, names",
    [
        ("limits", "Limits"),
        ("result", "Result Status Diagnostics values"),
        ("errors", "PlanningError StructaxError NumericalError SearchBudgetExceeded Unsupported"),
        ("properties", "Property positive_definite hermitian assume"),
        ("operators", "Operator dense diag identity"),
        ("methods", "Method CG"),
        ("queries", "Query solve"),
        ("algebra", "Axis TensorNetwork"),
        ("rules.library", "Provider"),
        ("rules.core", "Rules"),
    ],
)
def test_lightweight_exports_load_only_their_dependencies(owner, names):
    source = (
        _LIGHT_IMPORT
        + f"""
for name in {names.split()!r}:
    check(name, {owner!r})
if {owner!r} in ("limits", "result", "errors", "properties"):
    heavy = {{"structax.backends", "structax.operators", "structax.planner"}}
    assert heavy.isdisjoint(sys.modules)
if {owner!r} == "operators":
    assert "structax.algebra" not in sys.modules
"""
    )
    subprocess.run([sys.executable, "-c", source], check=True)


@pytest.mark.parametrize(
    "mutation, failure",
    [
        ("del stx._EXPORTS['Limits']", "AttributeError: module 'structax'"),
        (
            "stx._EXPORTS['Limits'] = stx._EXPORTS['Status']",
            "AttributeError: module 'structax.result'",
        ),
        ("stx._EXPORTS['Limits'] = lambda: stx", "RecursionError:"),
        (
            "stx._EXPORTS['Limits'] = lambda: SimpleNamespace(Limits=stx.Status)",
            "AssertionError: Limits",
        ),
        ("import structax.families", "AssertionError: {'structax.families'}"),
    ],
    ids=["missing", "wrong-module", "cycle", "wrong-type", "unrelated-provider"],
)
def test_lightweight_export_controls(mutation, failure):
    source = _LIGHT_IMPORT + mutation + "\ncheck('Limits', 'limits')"
    run = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True)
    assert run.returncode != 0 and failure in run.stderr, run.stderr


def test_concurrent_first_access_preserves_identity():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import sys
import structax as stx

names = ("Limits", "Result", "Status", "PlanningError", "Operator", "diag",
         "positive_definite", "solve", "CG", "diag", "Result", "Provider")
start = Barrier(len(names))

def resolve(name):
    start.wait()
    module = stx.methods if name == "CG" else stx.rules if name == "Provider" else stx
    return getattr(module, name)

with ThreadPoolExecutor(len(names)) as pool:
    objects = list(pool.map(resolve, names))

assert "structax.facade" not in sys.modules
assert "structax.families" not in sys.modules
for name, obj in zip(names, objects, strict=True):
    module = stx.methods if name == "CG" else stx.rules if name == "Provider" else stx
    assert obj is vars(module)[name] is getattr(sys.modules[obj.__module__], name), name
""",
        ],
        check=True,
        timeout=120,
    )


def test_jax_registers_hand_built_results_and_operators_after_cold_lookup():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from structax import Diagnostics, Result, Status, diag
assert "jax" not in sys.modules
import jax
import jax.numpy as jnp

x = jnp.arange(3.)
answer = Result(x, Status.OK, Diagnostics())
assert jax.tree.leaves(answer)[0] is x
assert jax.tree.leaves(diag(x))[0] is x
assert jax.jit(lambda result: result.value)(answer).shape == x.shape
assert "structax.api.defaults" not in sys.modules
""",
        ],
        check=True,
    )


def test_method_descriptions_resolve_uncached_public_constructors():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import structax as stx
from structax.methods import CG, Method

assert "CG" not in vars(stx)
assert CG().describe() == "stx.methods.CG()"
assert stx.methods.CG is CG

class GMRES(Method):
    pass

assert GMRES().describe() == "GMRES()"
""",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "case",
    [
        """
method = stx.methods.CG()
answer = stx.Result(np.ones(2), stx.Status.OK, stx.Diagnostics())
assert "jax" not in sys.modules
import jax

value, status = jax.tree.leaves(answer)
assert value is answer.value and status is answer.status
assert jax.tree.leaves(method) == []
assert jax.jit(lambda m, x: x)(method, 1.0) == 1.0
np.testing.assert_array_equal(jax.jit(lambda r: r.value)(answer), value)
""",
        """
answer = stx.Result(np.ones(2), stx.Status.VIOLATED, stx.Diagnostics())
assert "jax" not in sys.modules
import jax

@jax.tree_util.register_pytree_node_class
class Box:
    def __init__(self, value):
        self.value = value

    def tree_flatten(self):
        return (self.value,), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

try:
    stx.values(Box(answer), errors="raise")
except stx.NumericalError as exc:
    assert exc.status is stx.Status.VIOLATED
else:
    raise AssertionError("A failed result escaped through a custom PyTree")
""",
        """
with stx.use_backend("numpy"):
    op = stx.diag(np.ones(2))
assert "jax" not in sys.modules
import jax

assert jax.tree.leaves(op)[0] is op.values
np.testing.assert_array_equal(jax.jit(lambda a: a.values)(op), op.values)
""",
    ],
    ids=["method-and-result", "failure-in-custom-tree", "numpy-operator"],
)
def test_objects_built_before_jax_import_are_pytrees(case):
    source = """
import sys
import numpy as np
import structax as stx
"""
    subprocess.run([sys.executable, "-c", source + case], check=True, timeout=120)


def test_late_jax_import_retries_and_finishes_once_under_concurrent_access():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import sys

class Unavailable:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jax":
            raise ModuleNotFoundError(name=fullname)

blocker = Unavailable()
sys.meta_path.insert(0, blocker)
import structax as stx
method = stx.methods.CG()
from structax.backends import by_name, register_kinds

try:
    import jax
except ModuleNotFoundError as exc:
    assert exc.name == "jax"
else:
    raise AssertionError("The existing finder was bypassed")
sys.meta_path.remove(blocker)

start = Barrier(4)
def use_jax(i):
    start.wait()
    if i % 2:
        by_name("jax")
    import jax
    assert jax.tree.leaves(method) == []
    register_kinds(stx.methods.Method)
    return by_name("jax")

with ThreadPoolExecutor(4) as pool:
    backends = list(pool.map(use_jax, range(4)))
assert all(backend is backends[0] for backend in backends)
assert not any(type(f).__module__.startswith("structax.") for f in sys.meta_path)
import jax
assert jax.__spec__.loader is jax.__loader__
assert not type(jax.__loader__).__module__.startswith("structax.")
""",
        ],
        check=True,
        timeout=120,
    )


@pytest.mark.parametrize("phase", ["create_module", "exec_module", "create_module_with_probe"])
def test_first_method_during_jax_import_is_registered_after_execution(phase):
    source = """
import sys
from importlib.machinery import PathFinder
from importlib.util import find_spec
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import structax as stx

started, resume = Event(), Event()

class PausedImport:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jax":
            spec = PathFinder.find_spec(fullname, path)
            self.spec_type = type(spec)
            self.loader, spec.loader = spec.loader, self
            return spec

    def pause(self, stage):
        if phase.removesuffix("_with_probe") == stage:
            started.set()
            assert resume.wait(30)

    def create_module(self, spec):
        self.pause("create_module")
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.pause("exec_module")
        self.loader.exec_module(module)
        from structax import backends
        assert backends.prng_key is None

paused = PausedImport()
sys.meta_path.insert(0, paused)
with ThreadPoolExecutor(1) as pool:
    future = pool.submit(__import__, "jax")
    assert started.wait(30)
    try:
        method = stx.methods.CG()
        if phase.endswith("_with_probe"):
            assert find_spec("jax") is not None
    finally:
        resume.set()
    jax = future.result()

assert type(jax.__spec__) is paused.spec_type
assert jax.tree.leaves(method) == []
assert jax.jit(lambda m, x: x)(method, 1.) == 1.
assert not any(type(f).__module__.startswith("structax.") for f in sys.meta_path)
"""
    subprocess.run([sys.executable, "-c", f"phase = {phase!r}\n" + source], check=True, timeout=90)


def test_backend_lookup_recovers_from_missing_jax():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from structax.backends import Unsupported, by_name

class Unavailable:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jax":
            raise ModuleNotFoundError(name=fullname)

blocker = Unavailable()
sys.meta_path.insert(0, blocker)
try:
    by_name("jax")
except Unsupported:
    pass
else:
    raise AssertionError("JAX was available despite the blocker")
sys.meta_path.remove(blocker)

import jax
from structax.backends.jax import JAX
assert isinstance(by_name("jax"), JAX)
""",
        ],
        check=True,
        timeout=90,
    )


def test_registration_failure_warns_without_breaking_jax_import():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import warnings
import structax as stx
method = stx.methods.CG()
from structax import backends

register = backends._register
def fail_once(backend):
    backends._register = register
    raise RuntimeError("injected PyTree failure")

backends._register = fail_once
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import jax
assert sys.modules["jax"] is jax
assert any("injected PyTree failure" in str(w.message) for w in caught)
assert not any(type(f).__module__.startswith("structax.") for f in sys.meta_path)
backends.by_name("jax")
assert jax.tree.leaves(method) == []
""",
        ],
        check=True,
        timeout=90,
    )


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("stx.tensor_ops.cumsum(x)", "[1., 4., 11.]"),
        ("stx.structures.prefix_sum(3) @ x", "[1., 4., 11.]"),
        ("stx.tensor_ops.flip(x)", "[7., 3., 1.]"),
        ("stx.tensor_ops.roll(x, 1)", "[7., 1., 3.]"),
        ("stx.tensor_ops.diff(x)", "[2., 4.]"),
        ("stx.tensor_ops.pad(x, 1)", "[0., 1., 3., 7., 0.]"),
        ("stx.dense(a).sum(axis=0)", "a.sum(axis=0)"),
        ("stx.diag(x).mean(axis=1)", "np.diag(x).mean(axis=1)"),
        ("stx.dense(a).transpose((1, 0))", "a.T"),
    ],
)
def test_first_builder_call_has_its_dispatch_implementations(expression, expected):
    expected_families = set()
    if expression.startswith("stx.tensor_ops."):
        expected_families = {"semiseparable", "tensor_network", "tensor_train"}
    elif expression.startswith("stx.structures."):
        expected_families = {
            "banded",
            "block_banded",
            "dense",
            "diagonal",
            "displacement",
            "fourier",
            "hierarchical",
            "lti_state_space",
            "orthonormal",
            "permutation",
            "semiseparable",
            "tensor_train",
            "tiled",
            "toeplitz",
            "triangular",
            "wavelet",
        }
    source = f"""
import sys
import numpy as np
import structax as stx

x = np.array([1., 3., 7.], dtype=np.float32)
a = np.arange(6., dtype=np.float32).reshape(2, 3)
query = {expression}
assert "structax.api.defaults" not in sys.modules
assert "structax.facade" not in sys.modules
families = {{m.split(".")[2] for m in sys.modules if m.startswith("structax.families.")}}
assert families == {expected_families!r}
np.testing.assert_allclose(stx.compute(query), {expected}, rtol=1e-6)
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=120)


@pytest.mark.parametrize(
    "imports, builder, expected",
    [
        ("", "stx.structures.wavelet(4)", "()"),
        ("", "stx.linalg.principal_angles(u, v)", "(u, v)"),
        (
            "from structax.families.block_banded import block_banded",
            "block_banded((band,), (0,))",
            "(band,)",
        ),
        (
            "from structax.planner.internal_queries import JointQuery",
            "JointQuery(operator=stx.dense(u))",
            "(u,)",
        ),
    ],
)
def test_first_builder_registers_new_kinds_when_jax_is_already_loaded(imports, builder, expected):
    source = f"""
import jax
import numpy as np
import structax as stx
{imports}

u, v = np.eye(3), np.eye(3)[:, :2]
band = u[:, None, :1]
obj = {builder}
leaves = jax.tree.leaves(obj)
assert all(a is b for a, b in zip(leaves, {expected}, strict=True))
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=120)
