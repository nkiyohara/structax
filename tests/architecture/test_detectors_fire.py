"""Small controls exercising the same detectors as the production checks."""

import ast
import subprocess
import sys
import tomllib
from graphlib import CycleError
from pathlib import Path

import pytest
from support.architecture import Inspection, dynamic_import, family_order


def inspect_source(source, module="structax.planner.helper", concrete=None):
    check = Inspection(module, module.rpartition(".")[0], concrete or {"Kronecker"})
    check.visit(ast.parse(source))
    return check.sites


@pytest.mark.parametrize(
    ("allowed", "forbidden", "kind"),
    [
        ("from .. import kernels", "from .. import structures", "provider"),
        ("from .. import kernels", "from ..families import banded", "provider"),
        ("from .. import kernels", "from .. import integrations", "provider"),
        ("from .. import kernels", "from .. import preconditioning", "provider"),
        ("from .. import calculus", "from ..functions.polar_wy import linearize", "provider"),
        ("from .. import calculus", "from ..generic.closure import action", "provider"),
        ("import numpy", "def local(): import torch as t", "framework"),
        ("x = op.shape", "if backend.name == 'torch': pass", "backend"),
        ("x = op.shape", "if getattr(backend, 'name', None) == 'jax': pass", "backend"),
        ("isinstance(op, Value)", "isinstance(op, Kronecker)", "dispatch"),
        ("match x:\n case Value(): pass", "match x:\n case Kronecker(): pass", "dispatch"),
        ("type(x).__name__ == 'Value'", "type(x).__name__ == 'Kronecker'", "dispatch"),
        ("from .. import fields", "from ..operators import Kronecker as K", "provider"),
        ("import importlib", "import importlib as lib\nlib.import_module(path)", "dynamic"),
        ("pass", "__import__('structax.structures.displacement')", "provider"),
        (
            "pass",
            "from importlib import import_module as load\nload('..structures', __package__)",
            "provider",
        ),
    ],
)
def test_paired_controls(allowed, forbidden, kind):
    assert not inspect_source(allowed)
    assert any(f":{kind}:" in site for site in inspect_source(forbidden))


@pytest.mark.parametrize(
    "source",
    [
        "from torch import Tensor",
        "import sys as s; s.modules.get('torch.compiler')",
        "from sys import modules as loaded; loaded['torch']",
        "from sys import modules as loaded; 'torch._dynamo' in loaded",
        "import sys; 'jax' not in sys.modules",
    ],
)
def test_framework_boundary_covers_compiler_adapters(source):
    for module in ("structax.api.entry", "structax.api.torch_capture"):
        assert not inspect_source("import sys; sys.modules.get(__name__)", module)
        assert any(":framework:" in site for site in inspect_source(source, module))
    assert not inspect_source(source, "structax.backends.torch_capture")


def test_relative_dynamic_edge_and_parent_initializer():
    call = ast.parse("load('.rules', __name__)").body[0].value
    owner = "structax.families.displacement"
    assert (
        dynamic_import(call, {"load": "importlib.import_module"}, owner, owner) == owner + ".rules"
    )
    assert not inspect_source("from . import fields", "structax.result")
    assert inspect_source("from . import operators", "structax.result")
    assert not inspect_source("import torch", "structax.backends.torch")


@pytest.mark.parametrize(
    ("call", "target"),
    [
        ("load('.lean', package='structax.interop')", "structax.interop.lean"),
        ("load(package='structax.interop', name='.lean')", "structax.interop.lean"),
        ("load('.rules', package=__package__)", "structax.planner.rules"),
        ("load('.rules', package=__name__)", "structax.planner.search.rules"),
        ("__import__('interop.lean', globals(), None, (), 2)", "structax.interop.lean"),
        ("__import__('rules', level=1)", "structax.planner.rules"),
        ("__import__('structax.rules', globals())", "structax.rules"),
        ("load('.lean', package=chosen)", "<computed>"),
        ("load('.lean', package=None)", "<computed>"),
        ("load('.lean', **options)", "<computed>"),
        ("load('.lean', *options)", "<computed>"),
        ("load(name=chosen)", "<computed>"),
        ("__import__('rules', level=chosen)", "<computed>"),
    ],
)
def test_dynamic_edges_resolve_every_argument_form(call, target):
    node = ast.parse(call).body[0].value
    bindings = {"load": "importlib.import_module"}
    assert dynamic_import(node, bindings, "structax.planner", "structax.planner.search") == target


def test_family_manifest_needs_complete_acyclic_direct_edges():
    observed = {"a": {"b"}, "b": set()}
    assert family_order({"a": ["b"], "b": []}, observed) == ("b", "a")
    for invalid in ({"a": []}, {"a": [], "b": []}, {"a": ["c"], "b": []}):
        with pytest.raises(ValueError):
            family_order(invalid, observed)
    cycle = {"a": {"b"}, "b": {"a"}}
    with pytest.raises(CycleError):
        family_order(cycle, cycle)


@pytest.mark.parametrize(
    ("module", "allowed", "forbidden", "target"),
    [
        ("planner/search", "from .. import kernels", "import torch", "torch"),
        (
            "planner/search",
            "from .. import backends",
            "from .. import preconditioning",
            "structax.preconditioning",
        ),
        (
            "preconditioning/policy",
            "from .. import families",
            "from .. import functions",
            "structax.functions",
        ),
        (
            "families/leaf",
            "from .. import calculus",
            "from .. import preconditioning",
            "structax.preconditioning",
        ),
        ("helpers", "from . import backends", "import torch", "torch"),
        ("result", "from . import fields", "from . import backends", "torch"),
        ("planner/search", "from .. import calculus", "from .. import generic", "structax.generic"),
        (
            "planner/forward",
            "from .. import calculus",
            "from .. import functions",
            "structax.functions",
        ),
        ("families/leaf", "from .. import calculus", "from .. import generic", "structax.generic"),
        (
            "calculus/law",
            "from .. import kernels",
            "from .. import functions",
            "structax.functions",
        ),
        (
            "planner/search",
            "from .. import kernels",
            "from ..interop.lean import _ir",
            "structax.interop.lean",
        ),
        ("interop/scipy", "from .. import backends", "from . import lean", "structax.interop.lean"),
        (
            "interop/__init__",
            "from importlib import import_module\n"
            "def __getattr__(name): return import_module('.lean', __name__)",
            "from . import lean",
            "structax.interop.lean",
        ),
    ],
)
def test_import_linter_contracts(tmp_path, module, allowed, forbidden, target):
    config = Path(__file__).parents[2] / "pyproject.toml"
    policy = tomllib.loads(config.read_text())["tool"]["importlinter"]
    assert policy["include_external_packages"]
    package = tmp_path / "structax"
    package.mkdir()
    (tmp_path / "pyproject.toml").write_text(config.read_text())
    for path in (
        "__init__",
        "errors",
        "limits",
        "fields",
        "result",
        "backends",
        "kernels",
        "ir",
        "egraph",
        "planner/__init__",
        "planner/search",
        "families/__init__",
        "functions/__init__",
        "generic/__init__",
        "calculus/__init__",
        "rules/__init__",
        "structures",
        "integrations/__init__",
        "preconditioning/__init__",
        "interop/__init__",
        "interop/lean/__init__",
        "interop/lean/_ir",
        "api/__init__",
        "api/defaults",
    ):
        file = package / (path + ".py")
        file.parent.mkdir(exist_ok=True)
        file.touch()
    (package / "backends.py").write_text("import torch, jax, scipy")
    for expected, source in enumerate((allowed, forbidden)):
        (package / (module + ".py")).write_text(source)
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                "from importlinter.cli import lint_imports_command; lint_imports_command()",
                "--no-cache",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert process.returncode == expected, process.stdout + process.stderr
        if expected:
            name = module.removesuffix("/__init__").replace("/", ".")
            assert "structax." + name in process.stdout
            assert target in process.stdout


@pytest.mark.parametrize(
    "module",
    [
        "structax.implicit.roots",
        "structax.kernels.factor_updates",
        "structax.algebra.network",
        "structax.families.test",
        "structax.api.entry",
        "structax.operators.builders",
        "structax.generic.example",
        "structax.calculus.example",
        "structax.preconditioning.example",
        "structax.functions.example",
        "structax.serialization.example",
        "structax.future.example",
    ],
)
@pytest.mark.parametrize(
    "source",
    [
        "if backend.name == 'torch': pass",
        "if backend != 'jax': pass",
        "if backend.name in ('jax', 'torch'): pass",
        "if backend not in {'torch', 'jax'}: pass",
        "if backend.name == target: pass",
        "if flavor in ['torch', 'numpy']: pass",
        "if flavor in {'jax': handler}: pass",
        "match backend.name:\n case 'jax' | 'torch': pass",
        "if getattr(backend, 'name') == selected: pass",
        "if getattr(backend, 'name', None) == 'jax': pass",
        "from array_api_compat import is_torch_namespace as test; test(xp)",
        "x.at[i].set(y)",
        "from ..backends import backend_of as pick\nif pick(x).name == 'jax': pass",
        "from ..backends import backend_of\nb = backend_of(x)\nif b.name == 'numpy': pass",
        "from array_api_compat import is_torch_array as detect\nif detect(x): pass",
    ],
)
def test_numerical_code_uses_capabilities(module, source):
    assert not inspect_source("if backend.supports_implicit_ad: pass", module)
    assert not inspect_source("if value.dtype.name == 'float64': pass", module)
    assert any(":backend:" in site for site in inspect_source(source, module))


def test_backend_names_are_metadata_at_binding_and_serialization():
    for module in (
        "structax.api.entry",
        "structax.kernels.library",
        "structax.serialization.plans",
    ):
        assert not inspect_source("record(backend.name)", module)
        assert not inspect_source("if dtype.name in ('int32', 'float32'): pass", module)
    for module in ("structax.backends.table", "structax.interop.lineax"):
        assert not inspect_source("if backend.name in ('jax', 'torch'): pass", module)


def test_executable_needs_a_descriptor_and_capabilities():
    import numpy as np

    from structax import kernels as k
    from structax.backends import by_name
    from structax.backends.table import KernelTable

    def double(x):
        return 2 * x

    backend = by_name("numpy")
    native = backend.kernels
    routines = {**native, "double": double}
    data = np.array([3.0])
    np.testing.assert_array_equal(double(data), [6.0])
    with pytest.raises(ValueError, match="missing a descriptor"):
        k.Kernels(double)
    with pytest.raises(ValueError, match="capability metadata"):
        KernelTable(backend, routines, capabilities=native.capabilities)
    declaration = k.composite_kernel(
        kernel_id="tests.double", result=lambda x: (x.shape, x.dtype), flops=lambda x: x.shape[0]
    )(double)
    group = k.Kernels(declaration)
    bound = group.bind(backend)
    assert bound.supports("double")
    assert int(bound.describe("double", data)[1].flops) == 1
    np.testing.assert_array_equal(bound.table["double"](data), [6.0])
    with pytest.raises(ValueError, match="Duplicate"):
        k.Kernels.compose(group, group)


def test_exact_integration_edges_and_implementation_ownership():
    from support.architecture import provider_graph

    from structax.families import banded
    from structax.families.graph import closure, family_providers, waves

    a, b, c = "structax.families.a", "structax.families.b", "structax.families.c"
    impl = a + ".operators"
    joint = "structax.integrations.joint"
    modules = {a, b, c, impl, joint}
    edges = {a: {impl}, impl: {b}, b: {c}, joint: {a, b}}
    observed = provider_graph(modules, edges)
    declared = {
        "families.a": ["families.b"],
        "families.b": ["families.c"],
        "families.c": [],
        "integrations.joint": ["families.a", "families.b"],
    }
    assert family_order(declared, observed) == closure(declared, "integrations.joint")
    assert list(waves(declared)) == [(n,) for n in family_order(declared, observed)]
    for origin, targets in [(impl, {b, c}), (joint, {a, b, c})]:
        with pytest.raises(ValueError, match="Wrong direct"):
            family_order(declared, provider_graph(modules, {**edges, origin: targets}))
    for origin in [
        a,
        impl,
        "structax.generic.x",
        "structax.functions.y",
        "structax.integrations.other",
        "structax.preconditioning.policy",
    ]:
        with pytest.raises(ValueError, match="Prohibited integration"):
            provider_graph(modules, {origin: {joint}})
    with pytest.raises(ValueError, match="Prohibited catalog"):
        provider_graph(modules, {impl: {"structax.structures"}})
    for targets in (["families.b"] * 2, ["families.missing"]):
        bad = {**declared, "families.a": targets}
        with pytest.raises(ValueError):
            family_order(bad, observed)
        with pytest.raises(ValueError):
            list(waves(bad))
    with pytest.raises(CycleError):
        list(waves({"a": ["b"], "b": ["a"]}))
    with pytest.raises(ValueError, match="Unknown family"):
        closure(declared, "absent")
    for args in ((banded,), (banded, banded)):
        with pytest.raises(ValueError, match="Missing or duplicate"):
            family_providers(*args)


@pytest.mark.parametrize(
    "module", ["operators.builders", "queries", "rules.forms", "algebra.nodes", "tensors.network"]
)
def test_structured_dispatch_in_expression_language(module):
    source = "structax." + module
    assert not inspect_source("return_value = isinstance(a, Operator)", source)
    assert any(
        ":dispatch:" in site
        for site in inspect_source("return_value = isinstance(a, Banded)", source, {"Banded"})
    )


@pytest.mark.parametrize(
    "source",
    [
        "from ..backends import jax_loops",
        "from ..backends.jax_loops import map_slices",
        "import structax.backends.torch_capture",
    ],
)
def test_framework_helpers_stay_in_backends(source):
    assert not inspect_source("from ..backends.base import Backend", "structax.api.entry")
    assert any(":framework:" in site for site in inspect_source(source, "structax.api.entry"))
    assert not inspect_source(source, "structax.backends.registration")


@pytest.mark.parametrize(
    "source",
    [
        "fn.__code__ = fn.__code__.replace()",
        "setattr(fn, '__code__', other.__code__)",
        "object.__setattr__(fn, '_torchdynamo_orig_callable', target)",
        "fn._torchdynamo_wrapper_id = id(fn)",
    ],
)
def test_compiler_metadata_cannot_be_forged_even_in_an_adapter(source):
    for module in ("structax.api.entry", "structax.backends.torch"):
        assert not inspect_source("key = fn.__code__.co_names", module)
        assert any(":compiler:" in site for site in inspect_source(source, module))
