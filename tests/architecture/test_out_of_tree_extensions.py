"""Independent registration, candidate extraction and execution in a clean interpreter."""

import shutil
import subprocess
import sys
from pathlib import Path


def test_third_party_operator_in_compositions(tmp_path):
    package = Path(__file__).parents[1] / "fixtures" / "foreign_scale"
    shutil.copytree(package, tmp_path / package.name)
    subprocess.run(
        [sys.executable, "-c", DRIVER],
        cwd=tmp_path,
        check=True,
        timeout=90,
    )


DRIVER = """
import numpy as np
import structax as stx
from structax.backends import by_name
backend = by_name("numpy")
before = dict(backend.kernels)
from foreign_scale import Gain, gain_once, gain_twice, registry

with stx.use_backend("numpy"):
    w = np.array([2., 3., 4.])
    d = np.array([7., 5., 3.])
    rhs = np.arange(1., 4.)
    a = Gain(w, properties=frozenset([stx.positive_definite]))
    b = stx.diag(d)
    limits = stx.Limits(max_dense_entries=0)
    for op, expected in [(a, w), (a+b, w+d), (a@b, w*d)]:
        query = op @ rhs
        reference = np.diag(expected) @ rhs
        for routes in ((gain_twice,), (gain_twice, gain_once), (gain_once, gain_twice)):
            rules = registry(*routes)
            plan = stx.plan(query, rules=rules, limits=limits)
            names = {rule.name for rule in plan.rules_used}
            assert names & {"gain_once", "gain_twice"} == {
                "gain_once" if gain_once in routes else "gain_twice"
            }
            np.testing.assert_allclose(plan.results(query).unwrap(), reference)
        try:
            stx.plan(query, rules=registry(), limits=limits)
        except stx.PlanningError:
            pass
        else:
            raise AssertionError("An unregistered operator acquired an implicit fallback")
assert dict(backend.kernels) == before
"""


def test_isolation_after_import_and_compilation_in_both_orders(tmp_path):
    package = Path(__file__).parents[1] / "fixtures" / "foreign_scale"
    shutil.copytree(package, tmp_path / package.name)
    for order in ("base-first", "extension-first"):
        subprocess.run(
            [sys.executable, "-c", ISOLATION, order], cwd=tmp_path, check=True, timeout=120
        )


ISOLATION = """
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from threading import Barrier
import sys
import numpy as np
import pytest
import structax as stx
from structax import kernels as k
from structax.backends import by_name
from structax.errors import Unsupported
from structax.ir import Builder, Value, run
from structax.operators import Diagonal
from structax.queries import Apply
from structax.rules import reduction

if sys.argv[1] == "base-first":
    initial = stx.default_rules.bind(by_name("numpy"))
    assert "double" not in initial.table
from foreign_scale import KERNELS, apply_double, double
rules = stx.Rules((apply_double,)).with_kernels(k.Kernels.compose(k.CORE, KERNELS))
base = rules.with_kernels(k.CORE)

@k.composite_kernel(
    kernel_id="example.eager",
    result=lambda d, x: (x.shape, x.dtype),
    flops=lambda d, x: x.shape[0],
    modes=("eager",),
    requires=("mul",),
)
def eager_gain(d, x):
    return d * x

@reduction(Apply)
def cheaper(a: Diagonal, vector):
    return eager_gain(a.values, vector)

library = k.Kernels.compose(rules.kernels, k.Kernels(eager_gain))
if sys.argv[1] == "base-first":
    assert stx.default_rules.bind(by_name("numpy")) is initial
    assert not initial.supports("double")

def exercise(name):
    backend = by_name(name)
    with stx.use_backend(name):
        array = backend.asarray(np.array([3.], dtype=np.float32))
        query = stx.diag(backend.asarray(np.array([2.], dtype=np.float32))) @ array
        extended = rules.bind(backend)
        plain = base.bind(backend)
        assert not plain.supports("double")
        assert extended.supports("double")
        assert extended.supports("double", mode="compiled") == (name != "numpy")
        assert "double" not in backend.kernels
        assert "double" not in stx.default_rules.bind(backend).table
        with pytest.raises(Unsupported):
            double(array)
        with pytest.raises(stx.PlanningError):
            stx.plan(query, rules=base)
        with pytest.raises(Unsupported):
            plain.describe("double", array)
        with extended.use():
            np.testing.assert_array_equal(double(array), [6.])
            slot = Value((1,), np.dtype("float32"))
            with Builder((slot,), binding=extended) as builder:
                program = builder.finish(double(slot))
            ins, = [i for i in program.body if i.op == "double"]
            assert ins.work == extended.describe("double", slot)[1]
            assert int(ins.work.flops) == 1
            np.testing.assert_array_equal(run(program, (array,), backend)[0].value, [6.])
        plan = stx.plan(query, rules=rules)
        assert any(i.op == "double" and i.work == ins.work for i in plan._program.body)
        compiled = plan.compile(**({"backend": "aot_eager"} if name == "torch" else {}))
        np.testing.assert_array_equal(compiled(query), [6.])
        with plain.use():
            with pytest.raises(Unsupported, match="Stale"):
                compiled(query)
            with pytest.raises(Unsupported):
                run(program, (array,), backend)
        # The cheap eager-only path cannot win a request for another mode.
        alternatives = stx.Rules((cheaper, apply_double))
        eager = stx.plan(query, rules=alternatives.with_kernels(library))
        assert cheaper in eager.rules_used
        if name == "numpy":
            np.testing.assert_array_equal(eager.compile()(query), [6.])
        else:
            with pytest.raises(Unsupported, match="eager_gain.*compiled.*replan"):
                eager.compile()
            np.testing.assert_array_equal(eager(query), [6.])
        mode = "batched" if name == "numpy" else "compiled"
        requested = alternatives.with_kernels(library, mode=mode, device="cpu")
        selected = stx.plan(query, rules=requested)
        assert apply_double in selected.rules_used and cheaper not in selected.rules_used
        options = {"backend": "aot_eager"} if name == "torch" else {}
        np.testing.assert_array_equal(selected.compile(**options)(query), [6.])
        with pytest.raises(stx.PlanningError):
            stx.plan(query, rules=requested.without("apply_double"))
        if name != "numpy":
            return
        stx.serialization.save_plan(plan, "scale.json")
        restored = stx.serialization.load_plan("scale.json", rules=rules)
        np.testing.assert_array_equal(restored(query), [6.])
        with pytest.raises(ValueError, match="fingerprint"):
            stx.serialization.load_plan("scale.json", rules=base)

        gate = Barrier(2)
        def worker(binding):
            with stx.use_backend(name), binding.use():
                gate.wait(timeout=20)
                if binding is extended:
                    np.testing.assert_array_equal(double(array), [6.])
                    np.testing.assert_array_equal(stx.plan(query, rules=rules)(query), [6.])
                else:
                    with pytest.raises(Unsupported):
                        double(array)
                    with pytest.raises(stx.PlanningError):
                        stx.plan(query, rules=base)
        environments = (plain, extended)
        with ThreadPoolExecutor(2) as pool:
            order = environments if sys.argv[1] == "base-first" else environments[::-1]
            list(pool.map(worker, order))

for name in ["numpy", "jax"] + (["torch"] if find_spec("torch") else []):
    exercise(name)
"""
