"""Static selection survives disk caching, fresh values and a fresh interpreter."""

import json
import subprocess
import sys
from hashlib import sha256

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.serialization import load_plan, plan_summary, save_plan


def _write_modified(document, path):
    # Recompute the transport checksum to exercise semantic validation.
    data = json.dumps(document["payload"], sort_keys=True, separators=(",", ":")).encode("ascii")
    document["checksum"] = sha256(data).hexdigest()
    path.write_text(json.dumps(document))


def test_disk_cache_partitions_by_mask_and_rebinds_requested_names(tmp_path, monkeypatch):
    import structax.api.plans as plans

    with stx.use_backend("numpy"):
        d, b = np.array([2.0, 4.0]), np.array([8.0, 4.0])
        q = stx.solve(stx.diag(d), b)
        for kwargs in ({}, *({"optimize": "joint", "wrt": x} for x in [None, (), (d,), (b,)])):
            stx.plan(q, cache=tmp_path, **kwargs)
        assert len(list(tmp_path.glob("*.json"))) == 5
        stx.api.clear_plan_caches()

        def forbidden(*args, **kwargs):
            pytest.fail("unexpected plan search during reload")

        monkeypatch.setattr(plans, "search", forbidden)
        d2, b2 = d + 1, 2 * b
        fresh = stx.solve(stx.diag(d2), b2)
        for wrt, expected in (
            (None, (0, 1)),
            ((b2, d2), (0, 1)),
            ((), ()),
            ((d2,), (0,)),
            ((b2,), (1,)),
        ):
            p = stx.plan(fresh, optimize="joint", wrt=wrt, cache=tmp_path)
            assert p.objective.selected == expected
            assert p.objective.wrt == (None if wrt is None else frozenset(expected))
            np.testing.assert_array_equal(p(fresh), b2 / d2)
        direct = stx.plan(fresh, cache=tmp_path)
        assert direct.objective.optimize == "forward"
        assert len(list(tmp_path.glob("*.json"))) == 5
        paths = {
            tuple(json.loads(f.read_text())["payload"]["objective"].get("selected", (-1,))): f
            for f in tmp_path.glob("*.json")
        }
        paths[(1,)].write_bytes(paths[(0,)].read_bytes())
        with pytest.raises(ValueError, match="objective"):
            stx.plan(fresh, optimize="joint", wrt=(b2,), cache=tmp_path)


def test_named_paths_aliases_and_widening_survive_reload(tmp_path):
    with stx.use_backend("numpy"):

        @stx.compute(optimize="joint", argnums=1)
        def solve(config, rhs):
            return stx.solve(stx.diag(np.exp(config["theta"])), rhs)

        p = solve.plan({"theta": np.array([2.0, 1.0])}, np.ones(2))
        assert p.objective.widened and p.objective.selected == (0, 1)
        path = tmp_path / "bound.json"
        save_plan(p, path)
        restored = load_plan(path)
        assert p.objective == restored.objective
        assert p.joint_cost == restored.joint_cost
        assert plan_summary(restored) == plan_summary(p)
        assert restored.explain() == p.explain()
        assert plan_summary(p)["objective"]["argnums"] == [1]
        assert plan_summary(p)["objective"]["names"] == ["config", "rhs"]
        assert "opaque (widened)" in restored.explain()


@pytest.mark.parametrize(
    "field", ["wrt", "argnums", "opaque", "slot", "paths", "selected", "optimize"]
)
def test_policy_corruption_with_valid_transport_checksum_fails(tmp_path, field):
    @stx.compute(optimize="joint", argnums=0)
    def solve(theta, b):
        return stx.solve(stx.diag(jnp.exp(theta)), b)

    path = tmp_path / "named.json"
    save_plan(solve.plan(jnp.arange(1.0, 4.0), jnp.ones(3)), path)
    doc = json.loads(path.read_text())
    objective = doc["payload"]["objective"]
    origin = objective["origins"][0]
    if field == "wrt":
        objective[field] = ["b"]
    elif field == "argnums":
        objective[field] = [1]
    elif field == "opaque":
        origin[field] = 1
    elif field == "slot":
        origin[field] = 1
    elif field == "paths":
        origin[field] = [[99, ""]]
    elif field == "selected":
        objective[field] = [True]
    else:
        objective[field] = "forward"
    _write_modified(doc, path)
    with pytest.raises(ValueError, match="objective"):
        load_plan(path)


def test_named_selection_round_trips_across_processes(tmp_path):
    @stx.compute(optimize="joint", argnums=0)
    def solve(params, b):
        return stx.solve(stx.diag(jnp.exp(params["theta"])), b)

    with jax.enable_x64(True):
        t = jnp.arange(3.0)
        p = solve.plan({"theta": t, "tied": t}, jnp.ones(3))
    path = tmp_path / "joint.json"
    save_plan(p, path)
    code = """
import sys
import jax
import jax.numpy as jnp
import numpy as np
import structax as stx
from structax.serialization import load_plan
with jax.enable_x64(True):
    p = load_plan(sys.argv[1])
    assert p.objective.selected == (0,)
    text = p.explain()
    assert "argnums=(0,), parameters=['params']" in text
    assert p.objective.argnums == (0,)
    assert "params['theta']" in text and "params['tied']" in text
    def apply(t,b):
        return p(stx.solve(stx.diag(jnp.exp(t)), b))
    t, b = jnp.array([0., -0.5, 0.5]), jnp.array([7., -2., 3.])
    np.testing.assert_allclose(apply(t,b), b*jnp.exp(-t), rtol=1e-12)
    dt, db = jax.jit(jax.grad(lambda t,b: apply(t,b).sum(), (0,1)))(t,b)
    np.testing.assert_allclose(dt, -b*jnp.exp(-t), rtol=1e-12)
    np.testing.assert_allclose(db, jnp.exp(-t), rtol=1e-12)
"""
    subprocess.run([sys.executable, "-c", code, str(path)], check=True, timeout=90)
