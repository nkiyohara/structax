"""Provider identity, deployment and opt-in integration contracts."""

import os
import subprocess
import sys
from graphlib import CycleError
from pathlib import Path

import numpy as np
import pytest
from support.configured import COMBINED, configured

import structax as s
from structax.api.defaults import family_library, providers
from structax.backends import by_name
from structax.families.graph import closure, manifest, waves
from structax.integrations import selected_diagonal
from structax.rules import Provider, Rules


def test_configured_helper_and_cache(tmp_path):
    with s.use_backend("numpy"):
        query = s.diag(np.arange(1.0, 4.0)) @ np.ones(3)
        libraries = [configured(i) for i in (2, 3)]
        for scale, lib in enumerate(libraries, 2):
            plan = s.plan(query, rules=lib, cache=tmp_path)
            np.testing.assert_array_equal(plan(query), scale * np.arange(1.0, 4.0))
        assert len(list(tmp_path.glob("*.json"))) == 2
        path = tmp_path / "saved.json"
        s.serialization.save_plan(plan, path)
        with pytest.raises(ValueError, match="fingerprint"):
            s.serialization.load_plan(path, rules=libraries[0])
        with pytest.raises(ValueError, match="fingerprint"):
            s.serialization.load_plan(path, rules=configured(3, dependency_version=2))
        with pytest.raises(TypeError, match="library"):
            s.plan(query, library=libraries[0], rules=s.api.default_rules)
        with pytest.raises(TypeError, match="codecs"):
            s.serialization.load_plan(path, rules=lib, codecs=s.api.default_rules.codecs)
        with pytest.raises(TypeError, match="immutable"):
            configured(np.arange(3))
        live = configured(2, portable=False)
        program = s.plan(query, rules=live)
        np.testing.assert_array_equal(program(query), 2 * np.arange(1.0, 4.0))
        with pytest.raises(s.Unsupported, match="Live-only"):
            s.serialization.save_plan(program, path)
        with pytest.raises(s.Unsupported, match="Live-only"):
            s.plan(query, rules=live, cache=tmp_path)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys,numpy as np,structax as s
from support.configured import configured
with s.use_backend("numpy"):
    p=s.serialization.load_plan(sys.argv[1],rules=configured(3))
    np.testing.assert_equal(p(s.diag(np.ones(3))@np.ones(3)),[3.,3.,3.])
""",
            str(path),
        ],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join((str(Path(__file__).parents[1]), *sys.path)),
        },
        check=True,
    )


def test_composition_rejects_collisions_and_unmet_contracts():
    first = Provider("demo.alpha", 1)
    second = Provider("demo.beta", 2, requires=(("demo.alpha", 1),))
    assert len(Rules.compose(second, first).providers) == 2
    for providers_ in ((first, first), (second,), (Provider("demo.alpha", 2), second)):
        with pytest.raises(ValueError):
            Rules.compose(*providers_)
    with pytest.raises(CycleError):
        Rules.compose(Provider("demo.alpha", 1, requires=(("demo.beta", 2),)), second)
    with pytest.raises(ValueError):
        Provider("demo.alpha", True)
    with pytest.raises(ValueError):
        Rules.compose(first, Provider("demo.gamma", 1, requires=(("demo.alpha", 1),) * 2))
    assert not hasattr(s.api, "default_library")
    assert not hasattr(s.api, "default_codecs")
    assert not hasattr(s.serialization, "default_codecs")


def test_combined_transform_checks_reach_primitive_dependencies():
    import jax
    import jax.numpy as jnp

    with s.use_backend("jax"):
        a = jnp.arange(3.0) + 1
        q = s.diag(a) @ a
        for verified in (False, True):
            lib = configured(2, joint=verified)
            target = lib.with_kernels(lib.kernels, mode=COMBINED)
            binding = target.bind(by_name("jax"))
            assert all(binding.supports("outer_gain", mode=m) for m in COMBINED)
            assert binding.supports("outer_gain") is (True if verified else None)
            assert binding.supports("outer_gain", mode=COMBINED[::-1]) is None
            if not verified:
                with pytest.raises(s.PlanningError):
                    s.plan(q, rules=target)
                continue
            p = s.plan(q, rules=target)

            def apply(x):
                return p(s.diag(x) @ x).sum()

            x = jnp.stack((a, a + 1))
            np.testing.assert_array_equal(jax.jit(jax.vmap(jax.grad(apply)))(x), 4 * x)
            assert apply(a) == 2 * jnp.sum(a * a)


def test_optional_integration_is_a_real_extra_candidate():
    import jax
    import jax.numpy as jnp

    pair = ("selection", "diagonal")
    joined = family_library(*pair, integrations=(selected_diagonal,))
    rule = selected_diagonal.query_selected_diagonal
    assert rule in s.api.default_rules
    with s.use_backend("jax"):
        indices = jnp.array([10, 10, 1])
        left = s.selection(indices, 100)
        x = jnp.arange(100.0) + 1
        d = x / 10

        def query(d):
            return left @ s.diag(d) @ x

        limits = s.Limits(max_dense_entries=0, max_column_loops=0)
        for name, a in zip(pair, (left, s.diag(d)), strict=True):
            solo = family_library(name)
            assert rule not in solo.rules
            np.testing.assert_allclose(s.compute(a @ x, rules=solo), a.matvec(x))
            with pytest.raises(ValueError, match="requires"):
                family_library(name, integrations=(selected_diagonal,))
        alone = family_library(*pair)
        base = s.plan(query(d), rules=alone, limits=limits)
        fast = s.plan(query(d), rules=joined, limits=limits)
        assert rule not in base.rules_used and rule in fast.rules_used
        assert 0 < int(fast._program.work.flops) < int(base._program.work.flops)
        for plan in (base, fast):
            np.testing.assert_allclose(plan(query(d)), (d * x)[indices])
            np.testing.assert_allclose(
                jax.grad(lambda v: plan(query(v)).sum())(d),
                jnp.zeros_like(d).at[indices].add(x[indices]),
            )


def test_preconditioning_pins_its_actual_dependencies():
    selected = {p.id: p for p in s.api.default_rules.providers}
    preconditioning = selected["structax.preconditioning"]
    assert dict(preconditioning.requires) == {
        "structax.generic": 1,
        "families.block_banded": 1,
        "families.sparse": 1,
        "families.toeplitz": 1,
    }
    for missing, version in preconditioning.requires:
        remaining = [p for p in selected.values() if p.id != missing]
        with pytest.raises(ValueError, match=f"requires {missing}@{version}"):
            Rules.compose(*remaining)
        with pytest.raises(ValueError, match=f"requires {missing}@{version}"):
            Rules.compose(*remaining, Provider(missing, version + 1))


def test_manifest_isolated_closures():
    deps = {name: spec["requires"] for name, spec in manifest()["families"].items()}
    assert set(providers) == set(deps)
    assert tuple(providers) == tuple(n for wave in waves(deps) for n in wave)
    for name in providers:
        library = family_library(name)
        assert [p.id for p in library.providers[1:]] == [
            "families." + n for n in closure(deps, name)
        ]
        assert not any(p.id.startswith("integrations.") for p in library.providers)
        assert set(library.rules) <= set(s.api.default_rules)
        assert library.kernels.specs.keys() <= s.api.default_rules.kernels.specs.keys()
        assert library.codecs.records.keys() <= s.api.default_rules.codecs.records.keys()
        library.bind(by_name("numpy"))


def test_inspection_and_factoring_share_the_selected_library():
    from structax.api.experimental import plan as trial

    with s.use_backend("numpy"):
        d, x = np.arange(1.0, 4.0), np.ones(3)
        op = s.diag(d)
        query = op @ x
        custom = configured(3)
        plan = s.plan(query, rules=custom)
        assert s.explain(query, rules=custom) == plan.explain()
        assert str(s.cost(query, rules=custom)) == str(plan.cost())
        assert "weighted" in s.explain(query, rules=custom)
        compared = trial(query, arguments=(d, x), rules=custom)
        np.testing.assert_array_equal(compared.plan(query), 3 * d)
        diagonal = family_library("diagonal")
        np.testing.assert_array_equal(s.to_dense(op, rules=diagonal), np.diag(d))
        factored = s.factor(op, rules=diagonal)
        np.testing.assert_allclose(s.compute(s.inv(factored) @ x, rules=diagonal), x / d)
        for call, target in ((s.explain, query), (s.cost, query), (s.factor, op), (s.to_dense, op)):
            with pytest.raises(TypeError, match="library"):
                call(target, library=custom, rules=s.api.default_rules)
        with pytest.raises(TypeError, match="library"):
            trial(query, arguments=(d, x), library=custom, rules=s.api.default_rules)


def test_recomposition_rejects_bare_and_modified_selections():
    from dataclasses import replace

    from structax.kernels import CORE

    installed = s.api.default_rules
    extra = Provider("demo.extra", 1)
    rule = installed.rules[0]
    selection = Rules.compose(Provider("demo.one", 1, rules=(rule,)))
    for changed in (
        Rules((rule,)),
        Rules.compose(extra).extend(rule),
        selection.without(rule.name),
        installed.with_kernels(CORE),
        installed.with_kernels(installed.kernels, mode="compiled"),
        replace(installed, codecs=None),
    ):
        with pytest.raises(ValueError, match="compose before modifying"):
            Rules.compose(changed, Provider("demo.records", 1))
    combined = Rules.compose(installed, extra)
    assert combined.providers == (*installed.providers, extra)
    assert combined.rules == installed.rules
    assert combined.kernels.specs == installed.kernels.specs
    assert combined.codecs == installed.codecs


def test_bare_rules_inherit_installed_checkpoint_records(tmp_path):
    installed = s.api.default_rules
    rules = Rules(installed.rules, installed.kernels)
    with s.use_backend("numpy"):
        op = s.diag(np.array([2.0, 4.0]))
        query = s.solve(op, np.array([6.0, 8.0]))
        cache = tmp_path / "cache"
        plan = s.plan(query, rules=rules, cache=cache)
        assert len(list(cache.glob("*.json"))) == 1
        path = tmp_path / "solve.json"
        s.serialization.save_plan(plan, path)
        s.api.clear_plan_caches()
        loaded = s.serialization.load_plan(path, rules=rules)
        cached = s.plan(query, rules=rules, cache=cache)
        for restored in (loaded, cached):
            assert restored.rules is rules
            np.testing.assert_array_equal(restored(query), [3.0, 2.0])
        path = tmp_path / "diag.npz"
        s.serialization.save_operator(op, path, rules=rules)
        restored = s.serialization.load_operator(path, rules=rules, backend="numpy")
        np.testing.assert_array_equal(restored.values, op.values)
        closed = Rules.compose(Provider("demo.empty", 1))
        with pytest.raises(ValueError):
            s.serialization.load_operator(path, rules=closed, backend="numpy")
