"""Independent registration, candidate extraction and execution in a clean interpreter."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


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


@pytest.mark.parametrize("extra", [None, "torch"], ids=["base", "torch"])
@pytest.mark.parametrize("order", ["base-first", "extension-first"])
def test_isolation_after_import_and_compilation(tmp_path, extra, order):
    names = ["numpy", "jax"]
    if extra:
        pytest.importorskip(extra)
        names.append(extra)
    package = Path(__file__).parents[1] / "fixtures" / "foreign_scale"
    shutil.copytree(package, tmp_path / package.name)
    subprocess.run(
        [sys.executable, "-c", ISOLATION, order, *names], cwd=tmp_path, check=True, timeout=120
    )


ISOLATION = """
from concurrent.futures import ThreadPoolExecutor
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
    initial = stx.api.default_rules.bind(by_name("numpy"))
    assert "double" not in initial.table
from foreign_scale import KERNELS, apply_double, double
rules = stx.rules.Rules.compose(
    stx.rules.Provider("foreign.scale", 1, (apply_double,), KERNELS, stx.api.default_rules.codecs)
)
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
    assert stx.api.default_rules.bind(by_name("numpy")) is initial
    assert not initial.supports("double")

def exercise(name):
    backend = by_name(name)
    assert backend.name == name
    with stx.use_backend(name):
        array = backend.asarray(np.array([3.], dtype=np.float32))
        query = stx.diag(backend.asarray(np.array([2.], dtype=np.float32))) @ array
        extended = rules.bind(backend)
        plain = base.bind(backend)
        assert not plain.supports("double")
        assert extended.supports("double")
        assert extended.supports("double", mode="compiled") == (name != "numpy")
        assert "double" not in backend.kernels
        assert "double" not in stx.api.default_rules.bind(backend).table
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
        alternatives = stx.rules.Rules((cheaper, apply_double))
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

for name in sys.argv[2:]:
    exercise(name)
"""


def test_external_update_and_original_residual(tmp_path):
    package = Path(__file__).parents[1] / "fixtures" / "foreign_update"
    shutil.copytree(package, tmp_path / package.name)
    for mode in ("save", "restore", "differentiate"):
        subprocess.run([sys.executable, "-c", UPDATE, mode], cwd=tmp_path, check=True, timeout=120)


UPDATE = """
import sys
import numpy as np
import pytest
import structax as s
from structax.errors import Unsupported
from structax.serialization import save_operator,load_operator,save_plan,load_plan
from foreign_update import Update,registry,CODECS,RULES,library
mode = sys.argv[1]
backend = "jax" if mode=="differentiate" else "numpy"
xp = np
if backend=="jax":
    jax=pytest.importorskip("jax")
    import jax.numpy as xp
rules=registry()
lib=library()
with_codecs=s.rules.Rules.compose(s.api.default_rules,s.rules.Provider("foreign.records",1,codecs=CODECS)).extend(*RULES).with_kernels(rules.kernels)
with s.use_backend(backend):
    u=xp.arange(12,dtype=xp.float32).reshape(6,2)/30
    d=xp.arange(1.,7.,dtype=xp.float32)
    b=xp.ones((6,),dtype=xp.float32)
    def op(d,u):
        return s.diag(d,s.positive_definite)+Update(u)
    def q(d,u,b):
        return s.solve(op(d,u),b)
    def exact(d,u,b):
        return xp.linalg.solve(xp.diag(d)+u@u.T,b)
    limits=s.Limits(max_dense_entries=4,max_column_loops=0)
    query=q(d,u,b)
    if mode=="restore":
        with pytest.raises((ValueError,TypeError)):
            load_operator("op.npz",backend="numpy")
        with pytest.raises((ValueError,TypeError)):
            load_plan("plan.json",rules=rules)
        p=load_plan("plan.json",rules=with_codecs)
        loaded=load_operator("op.npz",backend="numpy",rules=with_codecs)
        portable=load_plan("library.json",rules=lib)
        with pytest.raises(ValueError,match="fingerprint"):
            load_plan("library.json",rules=s.api.default_rules)
        np.testing.assert_allclose(portable(q(d,u,b)),exact(d,u,b),rtol=2e-5)
        np.testing.assert_allclose(p(s.solve(loaded,b*2)),exact(d,u,b*2),rtol=2e-5)
    elif mode=="save":
        p=s.plan(query,rules=with_codecs,limits=limits)
        assert any(r.name=="woodbury" for r in p.rules_used)
        assert sum(ins.op=="gram_action" for ins in p._program.body)==1
        np.testing.assert_allclose(p(query),exact(d,u,b),rtol=2e-5)
        save_operator(op(d,u),"op.npz",rules=with_codecs)
        save_plan(p,"plan.json")
        portable=s.plan(query,rules=lib,limits=limits)
        save_plan(portable,"library.json")
        with pytest.raises((Unsupported,s.PlanningError)):
            s.plan(query,rules=s.api.default_rules.extend(*RULES),limits=limits)
    else:
        def f(d,u,b): return s.compute(q(d,u,b),rules=lib,limits=limits)
        args=d,u,b
        tangents=b,u/3,d
        for a,c in zip(jax.jvp(f,args,tangents),jax.jvp(exact,args,tangents),strict=True):
            np.testing.assert_allclose(a,c,rtol=2e-5,atol=1e-6)
        for a,c in zip(jax.vjp(f,*args)[1](d),jax.vjp(exact,*args)[1](d),strict=True):
            np.testing.assert_allclose(a,c,rtol=2e-5,atol=1e-6)
"""


@pytest.mark.parametrize("route", ["integrated", "generic"])
def test_external_joint_solve_and_selection(tmp_path, route):
    package = Path(__file__).parents[1] / "fixtures" / "foreign_update"
    shutil.copytree(package, tmp_path / package.name)
    for mode in ("save", "restore"):
        _run_joint(tmp_path, mode, route)


def _run_joint(directory, mode, route):
    run = subprocess.run(
        [sys.executable, "-m", "foreign_update.joint", mode, route],
        cwd=directory,
        check=True,
        timeout=120,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert f"completed {mode} {route}" in run.stdout.splitlines(), run.stdout


def test_joint_driver_rejects_successful_no_op(tmp_path):
    package = tmp_path / "foreign_update"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "joint.py").write_text("def exercise(mode, integrated): pass\n")
    with pytest.raises(AssertionError, match="completed"):
        _run_joint(tmp_path, "save", "integrated")
