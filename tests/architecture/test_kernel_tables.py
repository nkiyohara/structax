"""Audit the declaration crosswalk against complete fresh backend snapshots."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize("providers_first", [False, True])
@pytest.mark.parametrize("extra", [None, "torch"], ids=["base", "torch"])
def test_kernel_inventory_is_order_independent(extra, providers_first):
    names = ["jax", "numpy"]
    if extra:
        pytest.importorskip(extra)
        names.append(extra)
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import structax
from structax.backends import by_name
if {providers_first}:
    from structax.api import default_rules
backends = [by_name(n) for n in {names[::-1] if providers_first else names}]
assert {set(names)} == {{b.name for b in backends}}
native = [dict(b.kernels) for b in backends]
from structax.api import default_rules
from structax.kernels.declare import _no_regions
specs = default_rules.kernels.specs
tables = [default_rules.bind(b).table for b in backends]
helpers = {{"dtype_of", "scan", "solve_checked", "matrix_exp", "bicgstab",
           "chebyshev", "flexible_cg"}}
assert len(specs) == 189
assert "cholesky_append" in specs and "cholesky_delete" in specs
assert specs["freeze"].body is None
assert specs["fold_in"].declaration.key_positions == (0,)
assert "prefix_sum" in specs
for b, table, original in zip(backends, tables, native):
    assert dict(b.kernels) == original
    assert set(table) == specs.keys() | helpers
    assert set(original) == helpers | {{n for n, spec in specs.items() if spec.body is None}}
    for n, spec in specs.items():
        cap = table.capabilities[n]
        assert (cap.kind == "region") == (spec.declaration.regions is not _no_regions)
        assert (cap.kind == "composite") == (spec.body is not None)
    assert table is default_rules.bind(b).table
    assert len([name for name in table if name.startswith("_sparse_")]) == 9
    assert table.keys() == table.capabilities.keys()
    assert all(callable(routine) for routine in table.values())
    for mapping in (specs, b.kernels, table, table.capabilities):
        try:
            mapping["add"] = None
        except TypeError:
            pass
        else:
            raise AssertionError("A published kernel table was mutable")
assert by_name("numpy").kernels.capabilities["add"].compiled is False
""",
        ],
        check=True,
        timeout=90,
    )


def test_capability_refusals_are_explicit():
    import numpy as np

    from structax.backends import by_name

    table = by_name("numpy").kernels
    assert table.supports("add", device="cpu")
    assert not table.supports("add", device="cuda")
    assert not table.supports("directional")
    assert not table.supports("add", mode="differentiated")
    assert not table.supports("matmul", tf32=True)
    assert not table.supports("cholesky", dtypes=(np.dtype("float16"),))
    assert table.supports("cholesky", dtypes=(np.dtype("float32"),))
    assert by_name("jax").kernels.supports("matmul", tf32=True) is None


def test_binding_rejects_invalid_and_unresolved_declarations():
    from structax import kernels as k
    from structax.backends import by_name

    def scale(x):
        return 2 * x

    def declare(function, **options):
        return k.composite_kernel(
            kernel_id="example.scale",
            result=lambda x: (x.shape, x.dtype),
            flops=lambda x: x.shape[0],
            **options,
        )(function)

    original = declare(scale)
    with pytest.raises(ValueError, match="Duplicate"):
        k.Kernels(original, declare(scale, name="another_name"))
    with pytest.raises(ValueError, match="signature"):
        k.Kernels(declare(lambda a, b: a * b))
    with pytest.raises(ValueError, match="Unresolved"):
        k.Kernels(declare(scale, requires=("missing",))).bind(by_name("numpy"))
    updated = declare(scale, version=2)
    assert k.Kernels(original).fingerprint != k.Kernels(updated).fingerprint
    assert (
        k.Kernels(original).fingerprint
        != k.Kernels(declare(lambda x: x * 3, name="scale")).fingerprint
    )


def test_unsupported_region_dependency_and_dtype_are_refused():
    import numpy as np

    import structax as stx
    from structax import kernels as k
    from structax.backends import by_name
    from structax.errors import Unsupported
    from structax.ir import Builder, Value

    @k.composite_kernel(
        result=lambda x: (x.shape, x.dtype),
        flops=lambda x: x.shape[0],
        requires=("directional",),
    )
    def needs_ad(x):
        raise AssertionError("An unavailable implementation was selected")

    @k.composite_kernel(
        result=lambda x: (x.shape, x.dtype),
        flops=lambda x: x.shape[0] ** 3,
        requires=("cholesky",),
    )
    def needs_lapack(x):
        return k.cholesky(x)

    library = k.Kernels.compose(k.CORE, k.Kernels(needs_ad, needs_lapack))
    binding = library.bind(by_name("numpy"))
    slot = Value((2, 2), np.dtype("float32"))
    with stx.use_backend("numpy"), binding.use():
        assert not binding.supports("needs_ad")
        assert not binding.supports("needs_lapack", dtypes=(np.dtype("float16"),))
        assert binding.supports("needs_lapack", dtypes=(np.dtype("float32"),))
        with pytest.raises(Unsupported, match="needs_ad"):
            with Builder((slot,)):
                k.map(needs_ad, slot, count=2)
        with pytest.raises(Unsupported, match="needs_lapack"):
            needs_lapack(np.eye(2, dtype=np.float16))
        np.testing.assert_array_equal(needs_lapack(np.eye(2)), np.eye(2))
    with stx.use_backend("numpy"), library.bind(by_name("numpy"), mode="compiled").use():
        with pytest.raises(Unsupported, match="compiled"):
            needs_lapack(np.eye(2))


def test_compile_checks_nested_programs_before_backend_tracing():
    import numpy as np

    from structax import kernels as k
    from structax.backends import by_name
    from structax.errors import Unsupported
    from structax.ir import Builder, Value
    from structax.ir.runtime import validate_execution

    @k.composite_kernel(result=lambda x: (x.shape, x.dtype), flops=lambda x: 1, modes=("eager",))
    def eager_only(x):
        return x * 2

    @k.subprogram
    def outlined(x):
        return eager_only(x)

    library = k.Kernels.compose(k.CORE, k.Kernels(eager_only))
    binding = library.bind(by_name("jax"))
    slot = Value((2,), np.dtype("float32"))
    for name, call in (("subprogram", outlined), ("map", lambda x: k.map(eager_only, x, count=2))):
        with Builder((slot,), binding=binding) as builder:
            program = builder.finish(call(slot))
        with pytest.raises(Unsupported, match=f"{name} -> eager_only.*compiled"):
            validate_execution(program, binding, mode="compiled")


def test_derivative_cost_does_not_authorize_numpy_execution():
    import numpy as np

    import structax as stx
    from structax.ir import run
    from structax.ir.runtime import validate_execution

    with stx.use_backend("numpy"):
        q = stx.solve(stx.diag(np.array([2.0, 3.0])), np.ones(2))
        p = stx.plan(q)
        assert "_compiled" not in vars(p._forward)
        assert p.cost(derivative="forward").queries
        program = p._forward.program
        assert any(getattr(ins.op, "deferred", False) for ins in program.body)
        with pytest.raises(stx.Unsupported, match="directional"):
            validate_execution(program, p.rules.bind(p.backend), mode="eager")
        inputs = tuple(np.ones(tuple(map(int, v.shape)), dtype=v.dtype) for v in program.inputs)
        with pytest.raises(stx.Unsupported, match="directional"):
            run(program, inputs, p.backend)
