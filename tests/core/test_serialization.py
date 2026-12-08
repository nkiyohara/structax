"""Rebuild operators from stored arrays and data-only manifests."""

import json
from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax.backends import use_backend
from structax.operators import Linear
from structax.planner.structure import split
from structax.serialization import load_operator, plan_summary, save_operator, save_plan_metadata
from structax.structures.block_banded import BandedQ
from structax.structures.tensor_train import TensorTrain
from structax.structures.tiled import TiledKernel


def _operator_tree():
    a = np.array([[3, 1 + 0.25j], [0.5 - 0.125j, 4]], dtype=np.complex64)
    d = np.array([4, 5], dtype=np.float64)
    i = np.array([1, 0], dtype=np.int16)
    values = np.array([2, 4, 1], dtype=np.float32)
    x, y = sx.dense(a), sx.diag(d)
    sparse = sx.sparse(values, np.array([0, 1, 1], dtype=np.int32), np.array([0, 0, 1]), (2, 2))
    static = sx.static_sparse(
        values,
        (1, 0, 1),
        (0, 0, 0),
        (2, 2),
        ordering="natural",
        max_nnz=9,
    ).H
    semiseparable = sx.semiseparable(d, a[:, :1], a[:, 1:], chunk_size=2)
    block_banded = sx.block_tridiagonal(np.stack([a, a]), a[None], upper=a.conj().T[None])
    core = np.reshape(a, (1, 2, 2, 1))
    return sx.block_diag(
        sx.assume(x.H, sx.invertible),
        y,
        sx.triangular(a, lower=False, unit=True).T,
        sx.orthonormal(np.eye(2, dtype=np.float32)).H,
        sx.permutation(i),
        sx.select(i, 3).H,
        sparse.T,
        sx.circulant(a[:, 0]).H.T,
        sx.toeplitz(a[:, 0], row=a[:, 1], n=3).H,
        sx.banded((d, d[:1]), (0, -1)),
        sx.fourier(2).H,
        sx.sine(3),
        sx.cosine(3),
        sx.reflective_tridiagonal(3, np.float32(2), np.float32(-1)),
        sx.assume(x + np.asarray(1 + 0.25j, np.complex64) * y, sx.invertible),
        x @ y,
        sx.kron(sx.identity(2), x),
        sx.block([[x, None], [y, x.H]]),
        sx.inv(x),
        sx.hadamard(x, y),
        sx.tensor_train((core, core)),
        semiseparable,
        block_banded,
        static,
        sx.pinv(x, rank=2),
        sx.null_space(x, rank=2),
        sx.sqrt(y),
    )


@pytest.mark.parametrize("target", ["numpy", "jax", "torch"])
def test_operator_tree_preserves_structure_and_arrays(tmp_path, target):
    torch = pytest.importorskip("torch") if target == "torch" else None
    path = tmp_path / "operator.npz"
    with use_backend("numpy"):
        original = _operator_tree()
        expected_structure, expected = split(original)
        save_operator(original, path)
    precision = jax.enable_x64() if target == "jax" else nullcontext()
    with precision, use_backend(target):
        restored = load_operator(path, backend=target)
        actual_structure, actual = split(restored, backend="numpy")
        assert actual_structure == expected_structure
        assert restored.shape == original.shape
        for old, new in zip(expected, actual, strict=True):
            if target == "numpy":
                assert isinstance(new, np.ndarray)
            elif target == "jax":
                assert isinstance(new, jax.Array)
            else:
                assert isinstance(new, torch.Tensor)
            assert np.asarray(new).dtype == old.dtype
            np.testing.assert_array_equal(new, old)
        assert restored.blocks[0].matrix is restored.blocks[2].matrix
        train = next(block for block in restored.blocks if isinstance(block, TensorTrain))
        assert train.cores[0] is train.cores[1]


def test_custom_properties_and_python_complex_weights(tmp_path):
    a = np.diag([3, 2]).astype(np.complex64)
    prop = sx.Property("custom", (sx.hermitian, sx.invertible))
    with use_backend("numpy"):
        original = sx.assume(sx.dense(a) + (3 + 0.125j) * sx.diag(a.diagonal()), prop)
        path = tmp_path / "operator.npz"
        save_operator(original, path)
        restored = load_operator(path, backend="numpy")
        assert restored.properties == original.properties
        assert restored.weights == original.weights
        np.testing.assert_array_equal(sx.to_dense(restored), sx.to_dense(original))


def test_stored_banded_qr_round_trips_and_solves_without_refactoring(tmp_path):
    bands = tuple(
        np.asarray(x) for x in ([0.5, 0.7, 0.6], [2.0, -4.0, 3.0, -3.0, 5.0], [1.0, 2.0, -1.0, 0.3])
    )
    rhs = np.arange(1.0, 6.0)
    limits = sx.Limits(form=0)
    rules = sx.rules.default_rules.without("banded_lu")
    path = tmp_path / "qr.npz"
    with use_backend("numpy"):
        operator = sx.banded(bands, (-2, 0, 1))
        factor = sx.factor(operator, rules=rules, limits=limits)
        assert factor.ok and isinstance(factor.form.factors[0], BandedQ)
        save_operator(factor, path)
        restored = load_operator(path, backend="numpy")
        assert restored.status == factor.status
        np.testing.assert_array_equal(restored.form.matvec(rhs), factor.form.matvec(rhs))
        np.testing.assert_allclose(restored.matvec(rhs), operator.matvec(rhs))
        answer = sx.compute(
            sx.solve(restored, rhs), rules=rules.without("banded_qr"), limits=limits
        )
        assert answer.ok
        np.testing.assert_allclose(operator.matvec(answer.value), rhs)


def test_jax_x64_is_required_to_load_wide_arrays(tmp_path):
    path = tmp_path / "operator.npz"
    save_operator(sx.dense(np.eye(2, dtype=np.float64)), path)
    with jax.enable_x64(False):
        with pytest.raises(sx.Unsupported, match="enable JAX x64"):
            load_operator(path)


@pytest.mark.parametrize("kind", ["Linear", "TiledKernel"])
def test_opaque_actions_are_refused_without_replacing_checkpoint(tmp_path, kind):
    path = tmp_path / "operator.npz"
    a = np.array([3.0, 4.0])
    save_operator(sx.diag(a), path)
    before = path.read_bytes()
    if kind == "Linear":
        opaque = sx.linear(lambda x: a * x, (2, 2), a.dtype)
    else:
        opaque = sx.tiled_kernel(lambda x, y: x[:, None] * y[None, :], a)
    with pytest.raises(sx.Unsupported, match=f"Cannot checkpoint {kind}.*rebuild"):
        save_operator(opaque, path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("bad", ["version", "record", "missing_field", "extra_field", "object"])
def test_unsafe_or_unknown_checkpoints_are_refused(tmp_path, bad):
    path = tmp_path / "invalid.npz"
    diagonal = sx.diag(np.array([2, 3], dtype=np.float32))
    save_operator(sx.Factored(diagonal, diagonal, np.int32(sx.Status.OK)), path)
    with np.load(path, allow_pickle=False) as archive:
        entries = dict(archive)
    manifest = json.loads(entries["manifest"].tobytes())
    if bad == "version":
        manifest["version"] += 1
        message = "checkpoint version"
    elif bad == "record":
        manifest["operator"]["record"][0] = "subprocess.Popen"
        message = "Unknown checkpoint record"
    elif bad == "missing_field":
        del manifest["operator"]["record"][1]["saved_forms"]
        message = "Invalid fields for checkpoint record 'Factored'"
    elif bad == "extra_field":
        manifest["operator"]["record"][1]["unknown"] = 0
        message = "Invalid fields for checkpoint record 'Factored'"
    else:
        entries["array_0"] = np.array([object()], dtype=object)
        message = "Object arrays cannot be loaded"
    entries["manifest"] = np.frombuffer(json.dumps(manifest).encode(), dtype=np.uint8)
    np.savez(path, **entries)
    with pytest.raises(ValueError, match=message):
        load_operator(path, backend="numpy")


def test_summaries_are_value_independent_and_compare_across_backends(tmp_path):
    path = tmp_path / "plan.json"

    def query(a, b):
        matrix = sx.dense(a, sx.positive_definite)
        return {"solve": sx.solve(matrix, b), "logdet": sx.logdet(matrix)}

    a, b = np.eye(2, dtype=np.float32) * 2, np.array([1, -2], dtype=np.float32)
    with use_backend("numpy"):
        planned = sx.plan(query(a, b), limits=sx.Limits(form=0))
        summary = plan_summary(planned)
        assert plan_summary(sx.plan(query(2 * a, -b), limits=planned.limits)) == summary
        save_plan_metadata(planned, path)
        assert json.loads(path.read_text()) == summary
        assert (
            plan_summary(sx.plan(query(a, b), check=False))["fingerprint"] != summary["fingerprint"]
        )
    jax_summary = plan_summary(
        sx.plan(query(jnp.asarray(a), jnp.asarray(b)), limits=planned.limits)
    )
    assert jax_summary["backend"] == "jax" and summary["backend"] == "numpy"
    assert jax_summary["fingerprint"] == summary["fingerprint"]
    assert {r["name"] for r in summary["rules"]} >= {"cholesky"}
    assert summary["limits"]["form"] == 0
    assert summary["promises"]["verified"]
    assert summary["cost"]["checks"]["flops"] != "0"


def test_imported_lineax_function_plan_summary_and_export(tmp_path):
    lx = pytest.importorskip("lineax")
    from structax.interop.lineax import from_lineax

    native = lx.FunctionLinearOperator(
        lambda x: x.sum().reshape(1), jax.ShapeDtypeStruct((2,), jnp.float32)
    )
    operator = from_lineax(native)
    query = operator @ jnp.ones(2, dtype=jnp.float32)
    planned = sx.plan(query)
    assert planned(query).ok
    summary = plan_summary(planned)
    changed = sx.plan(from_lineax(native) @ jnp.array([2.0, -3.0], dtype=jnp.float32))
    assert plan_summary(changed) == summary
    operator_record = summary["queries"]["record"][1]["operator"]["record"][1]
    assert operator_record["function"] == {"callable": "structax.interop.lineax._LineaxAction"}
    path = tmp_path / "lineax-plan.json"
    save_plan_metadata(planned, path)
    assert json.loads(path.read_text()) == summary


def test_jax_export_after_loading_operator(tmp_path):
    export = pytest.importorskip("jax.export")
    pytest.importorskip("flatbuffers")
    path = tmp_path / "diagonal.npz"
    save_operator(sx.diag(np.array([2, 4], dtype=np.float32)), path)
    operator = load_operator(path)
    rhs = jnp.array([2, -3], dtype=jnp.float32)
    plan = sx.plan(sx.solve(operator, rhs))

    def solve(values, vector):
        result = plan(sx.solve(sx.diag(values), vector))
        return result.value, result.status, result.diagnostics.backward_error

    compiled = export.export(jax.jit(solve))(operator.values, rhs)
    restored = export.deserialize(compiled.serialize())
    value, status, error = restored.call(operator.values, rhs)
    assert status == sx.Status.OK
    np.testing.assert_array_equal(value, [1, -0.75])
    assert error == 0
    value, status, _ = restored.call(jnp.array([0, 4], dtype=jnp.float32), rhs)
    assert status == sx.Status.UNRESOLVED and np.isnan(value).all()


def test_torch_weights_only_operator_arrays_and_plan_output(tmp_path):
    torch = pytest.importorskip("torch")
    checkpoint, weights_path = tmp_path / "operator.npz", tmp_path / "weights.pt"
    matrix = torch.tensor([[4, 1j], [-1j, 3]], dtype=torch.complex128, requires_grad=True)
    save_operator(sx.dense(matrix, sx.positive_definite).H, checkpoint)
    operator = load_operator(checkpoint, backend="torch")
    rhs = torch.tensor([2j, 4], dtype=torch.complex128)
    query = sx.solve(operator, rhs)
    plan = sx.plan(query)
    _, arrays = split(query)
    result = plan(query)
    torch.save(
        {
            "arrays": arrays,
            "value": result.value,
            "status": result.status,
            "error": result.diagnostics.backward_error,
        },
        weights_path,
    )
    contents = torch.load(weights_path, weights_only=True, map_location="cpu")
    a, b = contents["arrays"]
    changed = plan(sx.solve(sx.dense(a, sx.positive_definite).H, b))
    assert changed.ok and changed.status.item() == contents["status"].item()
    torch.testing.assert_close(changed.value, contents["value"])
    torch.testing.assert_close(changed.value, torch.linalg.solve(matrix, rhs))
    torch.testing.assert_close(changed.diagnostics.backward_error, contents["error"])


def test_wave5_cross_lane_serialization_and_numpy_execution(tmp_path):
    from structax.backends import use_backend

    # 1. Checkpoint round-trip + eager NumPy execution of CauchyLike, HODLR, HSS, Semiseparable
    omega = np.array([2.0, 3.0, 4.0, 5.0])
    lam = np.array([-2.0, -3.0, -4.0, -5.0])
    u = np.array([[1.0, 0.2], [0.5, 0.7], [0.3, -0.4], [0.8, 0.1]])
    v = np.array([[0.9, -0.1], [0.4, 0.6], [0.2, 0.5], [0.7, -0.3]])
    d0 = np.array([[4.0, 0.5], [0.5, 4.0]])
    d1 = np.array([[5.0, -0.2], [-0.2, 5.0]])
    u_off = np.array([[0.3], [0.2]])
    v_off = np.array([[0.2], [0.4]])

    with use_backend("numpy"):
        cauchy = sx.cauchy_like(omega, lam, u, v)
        hodlr_op = sx.hodlr((d0, d1), (((u_off, v_off),),), sx.positive_definite)
        hss_op = sx.hss(
            (d0, d1),
            (u_off, v_off),
            (u_off, v_off),
            (((np.array([[1.0]]), np.array([[1.0]])),),),
        )
        semi = sx.semiseparable(
            np.full(4, 3.0),
            np.full((4, 1), 0.2),
            np.full((4, 1), 0.2),
            np.full((3, 1), 0.6),
            sx.positive_definite,
        )
        rhs = np.array([1.0, -0.5, 0.25, 2.0])
        for idx, op in enumerate((cauchy, hodlr_op, hss_op, semi)):
            path = tmp_path / f"wave5_{idx}.npz"
            sx.save_operator(op, path)
            restored = sx.load_operator(path, backend="numpy")
            res = sx.compute(sx.solve(restored, rhs), limits=sx.Limits(form=0))
            assert res.ok
            np.testing.assert_allclose(restored.matvec(res.value), rhs, atol=1e-11)


def test_every_public_operator_kind_has_a_checkpoint_policy():
    from structax.operators.base import Entrywise, Leaf
    from structax.operators.expressions import ProductExpression
    from structax.serialization import _record_types

    def concrete_kinds(base):
        for kind in base.__subclasses__():
            if (
                kind.__module__.startswith("structax.")
                and not kind.__name__.startswith("_")
                and kind.shape is not sx.Operator.shape
            ):
                yield kind
            yield from concrete_kinds(kind)

    for abstract in (Leaf, Entrywise, ProductExpression):
        assert abstract.__dict__["serializable"] is False
    assert Linear.__dict__["serializable"] is False
    assert TiledKernel.__dict__["serializable"] is False
    concrete = set(concrete_kinds(sx.Operator))
    assert {kind for kind in concrete if not kind.serializable} == {Linear, TiledKernel}
    assert set(_record_types().values()) == {
        sx.Property,
        sx.operators.MatrixFunction,
        *(kind for kind in concrete if kind.serializable),
    }


def test_new_operator_record_is_discovered_without_registration(tmp_path, monkeypatch):
    from dataclasses import dataclass

    @dataclass(frozen=True, repr=False, eq=False)
    class StoredScale(sx.Operator):
        values: object

        @property
        def shape(self):
            return (1, 1)

        @property
        def dtype(self):
            return self.values.dtype

    monkeypatch.setattr(StoredScale, "__module__", "structax.testing")
    path = tmp_path / "scale.npz"
    operator = StoredScale(np.array([3.0], dtype=np.float32))
    save_operator(operator, path)
    restored = load_operator(path, backend="numpy")
    assert type(restored) is StoredScale
    np.testing.assert_array_equal(restored.values, operator.values)


def test_duplicate_operator_record_names_fail_clearly(monkeypatch, tmp_path):
    from structax.operators import Dense as StoredDense

    class Dense(StoredDense):
        pass

    monkeypatch.setattr(Dense, "__module__", "structax.testing")
    with pytest.raises(ValueError, match="Duplicate checkpoint record name 'Dense'"):
        save_operator(sx.diag(np.ones(2)), tmp_path / "duplicate.npz")


def test_plan_disk_cache_roundtrip_without_search(tmp_path, monkeypatch):
    a = sx.dense(np.array([[4.0, 0.5], [0.5, 3.0]]), sx.positive_definite)
    b = np.array([1.0, 2.0])
    query = sx.solve(a, b)
    with use_backend("numpy"):
        first = sx.plan(query, cache=tmp_path)
        expected = first(query)
        monkeypatch.setattr(
            "structax.api.search",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should load from cache")),
        )
        second = sx.plan(query, cache=tmp_path)
        actual = second(query)
    assert expected.ok and actual.ok
    np.testing.assert_allclose(actual.value, expected.value, atol=1e-14)
    assert any(tmp_path.glob("*.json"))


def test_plan_compile_jax_and_numpy():
    a_np = np.array([[4.0, 0.5], [0.5, 3.0]])
    b_np = np.array([1.0, 2.0])
    with use_backend("numpy"):
        q = sx.solve(sx.dense(a_np, sx.positive_definite), b_np)
        compiled = sx.plan(q).compile()
        res = compiled(q)
        assert res.ok
        np.testing.assert_allclose(res.value, np.linalg.solve(a_np, b_np))

    with jax.enable_x64(), use_backend("jax"):
        q = sx.solve(sx.dense(jnp.asarray(a_np), sx.positive_definite), jnp.asarray(b_np))
        compiled = sx.plan(q).compile()
        res = compiled(q)
        assert res.ok
        np.testing.assert_allclose(res.value, np.linalg.solve(a_np, b_np))
