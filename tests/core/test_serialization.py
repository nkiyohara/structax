"""Rebuild operators from stored arrays and data-only manifests."""

import json
from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.backends import use_backend
from structax.families.block_banded import BandedQ
from structax.families.tensor_train import TensorTrain
from structax.families.tiled import TiledKernel
from structax.operators import Linear
from structax.planner.structure import separate_inputs
from structax.serialization import load_operator, plan_summary, save_operator, save_plan_metadata


def _operator_tree():
    a = np.array([[3, 1 + 0.25j], [0.5 - 0.125j, 4]], dtype=np.complex64)
    d = np.array([4, 5], dtype=np.float64)
    i = np.array([1, 0], dtype=np.int16)
    values = np.array([2, 4, 1], dtype=np.float32)
    x, y = stx.dense(a), stx.diag(d)
    sparse = stx.sparse(values, np.array([0, 1, 1], dtype=np.int32), np.array([0, 0, 1]), (2, 2))
    static = stx.sparsity.static_sparse(
        values,
        (1, 0, 1),
        (0, 0, 0),
        (2, 2),
        ordering="natural",
        max_nnz=9,
    ).H
    semiseparable = stx.state_space.semiseparable(d, a[:, :1], a[:, 1:], chunk_size=2)
    block_banded = stx.structures.block_tridiagonal(
        np.stack([a, a]), a[None], upper=a.conj().T[None]
    )
    core = np.reshape(a, (1, 2, 2, 1))
    return stx.block_diag(
        stx.assume(x.H, stx.invertible),
        y,
        stx.triangular(a, lower=False, unit=True).T,
        stx.orthonormal(np.eye(2, dtype=np.float32)).H,
        stx.permutation(i),
        stx.selection(i, 3).H,
        sparse.T,
        stx.circulant(a[:, 0]).H.T,
        stx.toeplitz(a[:, 0], row=a[:, 1], n=3).H,
        stx.banded((d, d[:1]), (0, -1)),
        stx.structures.dft(2).H,
        stx.structures.dst(3),
        stx.structures.dct(3),
        stx.structures.reflective_tridiagonal(
            3, diagonal=np.float32(2), off_diagonal=np.float32(-1)
        ),
        stx.assume(x + np.asarray(1 + 0.25j, np.complex64) * y, stx.invertible),
        x @ y,
        stx.kron(stx.identity(2), x),
        stx.block([[x, None], [y, x.H]]),
        stx.inv(x),
        stx.tensor_ops.multiply(x, y),
        stx.structures.tensor_train((core, core)),
        semiseparable,
        block_banded,
        static,
        stx.pinv(x, rank=2),
        stx.linalg.null_space(x, rank=2),
        stx.linalg.sqrtm(y),
    )


@pytest.mark.parametrize("target", ["numpy", "jax", "torch"])
def test_operator_tree_preserves_structure_and_arrays(tmp_path, target):
    torch = pytest.importorskip("torch") if target == "torch" else None
    path = tmp_path / "operator.npz"
    with use_backend("numpy"):
        original = _operator_tree()
        expected_structure, expected = separate_inputs(original)
        save_operator(original, path)
    precision = jax.enable_x64() if target == "jax" else nullcontext()
    with precision, use_backend(target):
        restored = load_operator(path, backend=target)
        actual_structure, actual = separate_inputs(restored, backend="numpy")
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
    prop = stx.properties.Property("custom", (stx.hermitian, stx.invertible))
    with use_backend("numpy"):
        original = stx.assume(stx.dense(a) + (3 + 0.125j) * stx.diag(a.diagonal()), prop)
        path = tmp_path / "operator.npz"
        save_operator(original, path)
        restored = load_operator(path, backend="numpy")
        assert restored.properties == original.properties
        assert restored.weights == original.weights
        np.testing.assert_array_equal(stx.to_dense(restored), stx.to_dense(original))


def test_stored_banded_qr_round_trips_and_solves_without_refactoring(tmp_path):
    bands = tuple(
        np.asarray(x) for x in ([0.5, 0.7, 0.6], [2.0, -4.0, 3.0, -3.0, 5.0], [1.0, 2.0, -1.0, 0.3])
    )
    rhs = np.arange(1.0, 6.0)
    limits = stx.Limits(max_dense_entries=0)
    rules = stx.api.default_rules.without("banded_lu")
    path = tmp_path / "qr.npz"
    with use_backend("numpy"):
        operator = stx.banded(bands, (-2, 0, 1))
        factor = stx.factor(operator, rules=rules, limits=limits)
        assert factor.ok and isinstance(factor.factorization.factors[0], BandedQ)
        save_operator(factor, path)
        restored = load_operator(path, backend="numpy")
        assert restored.status == factor.status
        np.testing.assert_array_equal(
            restored.factorization.matvec(rhs), factor.factorization.matvec(rhs)
        )
        np.testing.assert_allclose(restored.matvec(rhs), operator.matvec(rhs))
        answer = stx.results(
            stx.solve(restored, rhs),
            rules=rules.without("banded_qr"),
            limits=limits,
        )
        assert answer.ok
        np.testing.assert_allclose(operator.matvec(answer.value), rhs)


@pytest.mark.usefixtures("jax_x64_disabled")
def test_jax_x64_is_required_to_load_wide_arrays(tmp_path):
    path = tmp_path / "operator.npz"
    save_operator(stx.dense(np.eye(2, dtype=np.float64)), path)
    with pytest.raises(stx.Unsupported, match="enable JAX x64"):
        load_operator(path)


@pytest.mark.parametrize("kind", ["Linear", "TiledKernel"])
def test_opaque_actions_are_refused_without_replacing_checkpoint(tmp_path, kind):
    path = tmp_path / "operator.npz"
    a = np.array([3.0, 4.0])
    save_operator(stx.diag(a), path)
    before = path.read_bytes()
    if kind == "Linear":
        opaque = stx.linear(lambda x: a * x, (2, 2), a.dtype)
    else:
        opaque = stx.structures.tiled_kernel(lambda x, y: x[:, None] * y[None, :], a)
    with pytest.raises(stx.Unsupported, match=f"Cannot checkpoint {kind}.*rebuild"):
        save_operator(opaque, path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("bad", ["version", "record", "missing_field", "extra_field", "object"])
def test_unsafe_or_unknown_checkpoints_are_refused(tmp_path, bad):
    path = tmp_path / "invalid.npz"
    diagonal = stx.diag(np.array([2, 3], dtype=np.float32))
    save_operator(stx.operators.Factored(diagonal, diagonal, np.int32(stx.Status.OK)), path)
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
        del manifest["operator"]["record"][1]["cached_factorizations"]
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
        matrix = stx.dense(a, stx.positive_definite)
        return {"solve": stx.solve(matrix, b), "logdet": stx.logdet(matrix)}

    a, b = np.eye(2, dtype=np.float32) * 2, np.array([1, -2], dtype=np.float32)
    with use_backend("numpy"):
        planned = stx.plan(query(a, b), limits=stx.Limits(max_dense_entries=0))
        summary = plan_summary(planned)
        assert plan_summary(stx.plan(query(2 * a, -b), limits=planned.limits)) == summary
        save_plan_metadata(planned, path)
        assert json.loads(path.read_text()) == summary
        assert (
            plan_summary(stx.plan(query(a, b), verify_residuals=False))["fingerprint"]
            != summary["fingerprint"]
        )
    jax_summary = plan_summary(
        stx.plan(query(jnp.asarray(a), jnp.asarray(b)), limits=planned.limits)
    )
    assert jax_summary["backend"] == "jax" and summary["backend"] == "numpy"
    assert jax_summary["fingerprint"] == summary["fingerprint"]
    assert {r["name"] for r in summary["rules"]} >= {"cholesky"}
    assert summary["limits"]["max_dense_entries"] == 0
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
    planned = stx.plan(query)
    assert planned.results(query).ok
    summary = plan_summary(planned)
    changed = stx.plan(from_lineax(native) @ jnp.array([2.0, -3.0], dtype=jnp.float32))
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
    save_operator(stx.diag(np.array([2, 4], dtype=np.float32)), path)
    operator = load_operator(path)
    rhs = jnp.array([2, -3], dtype=jnp.float32)
    plan = stx.plan(stx.solve(operator, rhs))

    def solve(values, vector):
        result = plan.results(stx.solve(stx.diag(values), vector))
        return result.value, result.status, result.diagnostics.backward_error

    compiled = export.export(jax.jit(solve))(operator.values, rhs)
    restored = export.deserialize(compiled.serialize())
    value, status, error = restored.call(operator.values, rhs)
    assert status == stx.Status.OK
    np.testing.assert_array_equal(value, [1, -0.75])
    assert error == 0
    value, status, _ = restored.call(jnp.array([0, 4], dtype=jnp.float32), rhs)
    assert status == stx.Status.UNRESOLVED and np.isnan(value).all()


@pytest.mark.torch
def test_torch_weights_only_operator_arrays_and_plan_output(tmp_path):
    torch = pytest.importorskip("torch")
    checkpoint, weights_path = tmp_path / "operator.npz", tmp_path / "weights.pt"
    matrix = torch.tensor([[4, 1j], [-1j, 3]], dtype=torch.complex128, requires_grad=True)
    save_operator(stx.dense(matrix, stx.positive_definite).H, checkpoint)
    operator = load_operator(checkpoint, backend="torch")
    rhs = torch.tensor([2j, 4], dtype=torch.complex128)
    query = stx.solve(operator, rhs)
    plan = stx.plan(query)
    _, arrays = separate_inputs(query)
    result = plan.results(query)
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
    changed = plan.results(stx.solve(stx.dense(a, stx.positive_definite).H, b))
    assert changed.ok and changed.status.item() == contents["status"].item()
    torch.testing.assert_close(changed.value, contents["value"])
    torch.testing.assert_close(changed.value, torch.linalg.solve(matrix, rhs))
    torch.testing.assert_close(changed.diagnostics.backward_error, contents["error"])


def test_cross_lane_serialization_and_numpy_execution(tmp_path):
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
        cauchy = stx.structures.cauchy_like(omega, lam, u, v)
        hodlr_op = stx.structures.hodlr((d0, d1), (((u_off, v_off),),), stx.positive_definite)
        hss_op = stx.structures.hss(
            (d0, d1),
            (u_off, v_off),
            v_bases=(u_off, v_off),
            b_generators=(((np.array([[1.0]]), np.array([[1.0]])),),),
        )
        semi = stx.state_space.semiseparable(
            np.full(4, 3.0),
            np.full((4, 1), 0.2),
            np.full((4, 1), 0.2),
            stx.positive_definite,
            transitions=np.full((3, 1), 0.6),
        )
        rhs = np.array([1.0, -0.5, 0.25, 2.0])
        for idx, op in enumerate((cauchy, hodlr_op, hss_op, semi)):
            path = tmp_path / f"wave5_{idx}.npz"
            stx.serialization.save_operator(op, path)
            restored = stx.serialization.load_operator(path, backend="numpy")
            res = stx.results(stx.solve(restored, rhs), limits=stx.Limits(max_dense_entries=0))
            assert res.ok
            np.testing.assert_allclose(restored.matvec(res.value), rhs, atol=1e-11)


def test_every_public_operator_kind_has_a_checkpoint_policy():
    from structax.operators.base import Entrywise, Leaf

    def concrete_kinds(base):
        for kind in base.__subclasses__():
            if (
                kind.__module__.startswith("structax.")
                and not kind.__name__.startswith("_")
                and kind.shape is not stx.Operator.shape
            ):
                yield kind
            yield from concrete_kinds(kind)

    for abstract in (Leaf, Entrywise):
        assert abstract.__dict__["_serializable"] is False
    assert Linear.__dict__["_serializable"] is False
    assert TiledKernel.__dict__["_serializable"] is False
    concrete = set(concrete_kinds(stx.Operator))
    assert {kind for kind in concrete if not kind._serializable} == {Linear, TiledKernel}
    public_operators = {
        kind
        for kind in stx.api.default_rules.codecs.records.values()
        if issubclass(kind, stx.Operator) and not kind.__name__.startswith("_")
    }
    assert public_operators == {kind for kind in concrete if kind._serializable}


def test_operator_subclass_requires_registration_even_with_builtin_namespace(tmp_path, monkeypatch):
    from dataclasses import dataclass

    @dataclass(frozen=True, repr=False, eq=False)
    class StoredScale(stx.Operator):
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
    with pytest.raises(stx.Unsupported, match="StoredScale"):
        save_operator(operator, path)
    codecs = stx.serialization.Codecs(stx.serialization.codec(StoredScale, id="example.Scale"))
    rules = stx.rules.Rules.compose(
        stx.api.default_rules, stx.rules.Provider("test.records", 1, codecs=codecs)
    )
    save_operator(operator, path, rules=rules)
    with pytest.raises(ValueError, match="Unknown checkpoint"):
        load_operator(path, backend="numpy")
    restored = load_operator(path, backend="numpy", rules=rules)
    assert type(restored) is StoredScale
    np.testing.assert_array_equal(restored.values, operator.values)


def test_duplicate_operator_record_names_fail_clearly(monkeypatch, tmp_path):
    from structax.operators import Dense as StoredDense

    class Dense(StoredDense):
        pass

    monkeypatch.setattr(Dense, "__module__", "structax.testing")
    with pytest.raises(ValueError, match="Duplicate checkpoint record name 'Dense'"):
        stx.serialization.Codecs(builtin=(StoredDense, Dense))
    save_operator(stx.diag(np.ones(2)), tmp_path / "unaffected.npz")


def test_plan_disk_cache_roundtrip_without_search(tmp_path, monkeypatch):
    from importlib import import_module

    a = stx.dense(np.array([[4.0, 0.5], [0.5, 3.0]]), stx.positive_definite)
    b = np.array([1.0, 2.0])
    query = stx.solve(a, b)
    with use_backend("numpy"):
        first = stx.plan(query, cache=tmp_path)
        expected = first.results(query)
        monkeypatch.setattr(
            import_module("structax.api.plans"),
            "search",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should load from cache")),
        )
        second = stx.plan(query, cache=tmp_path)
        actual = second.results(query)
    assert expected.ok and actual.ok
    np.testing.assert_allclose(actual.value, expected.value, atol=1e-14)
    assert any(tmp_path.glob("*.json"))


def test_plan_compile_jax_and_numpy():
    a_np = np.array([[4.0, 0.5], [0.5, 3.0]])
    b_np = np.array([1.0, 2.0])
    with use_backend("numpy"):
        q = stx.solve(stx.dense(a_np, stx.positive_definite), b_np)
        compiled = stx.plan(q).compile()
        res = compiled(q, errors="raise")
        np.testing.assert_allclose(res, np.linalg.solve(a_np, b_np))

    with jax.enable_x64(), use_backend("jax"):
        q = stx.solve(stx.dense(jnp.asarray(a_np), stx.positive_definite), jnp.asarray(b_np))
        compiled = stx.plan(q).compile()
        res = compiled(q, errors="raise")
        np.testing.assert_allclose(res, np.linalg.solve(a_np, b_np))


@pytest.mark.parametrize("target", ["numpy", "jax", "torch"])
def test_stored_factors_and_unfoldings_roundtrip(tmp_path, target):
    if target == "torch":
        pytest.importorskip("torch")
    path = tmp_path / "factor.npz"
    strict = stx.Limits(max_dense_entries=0, max_column_loops=0)
    with use_backend("numpy"):
        a = stx.sparsity.static_sparse(np.array([2.0, 3.0]), (0, 1), (0, 1), (2, 2))
        h = stx.structures.hss(
            (2 * np.eye(2), 3 * np.eye(2)),
            (np.ones((2, 1)),) * 2,
            b_generators=((np.array([[0.1]]),),),
        )
        cases = (
            stx.factor(a, for_queries=stx.lstsq, limits=strict),
            stx.factor(h, for_queries=stx.solve, limits=strict),
            stx.factor(stx.assume(h, stx.positive_definite), limits=strict),
            stx.tensor_ops.axis_permutation((2, 3), (1, 0)),
            stx.tensor_ops.rowwise_kron(np.arange(6.0).reshape(3, 2), np.eye(3)),
            stx.tensor_ops.cp_unfold((np.ones((2, 1)),) * 3, np.ones(1), row_modes=(0,)),
            stx.tensor_ops.tucker_unfold(np.eye(2), (np.eye(2), np.eye(2)), row_modes=(0,)),
        )
    with jax.enable_x64():
        for op in cases:
            with use_backend("numpy"):
                save_operator(op, path)
                expected = stx.to_dense(op)
                structure, arrays = separate_inputs(op)
            with use_backend(target):
                restored = load_operator(path, backend=target)
                restored_structure, restored_arrays = separate_inputs(restored, backend="numpy")
                assert restored_structure == structure
                for actual, original in zip(restored_arrays, arrays, strict=True):
                    np.testing.assert_array_equal(np.asarray(actual), original, strict=True)
                # Dense reconstruction can round near-zero entries differently across backends.
                np.testing.assert_allclose(stx.to_dense(restored), expected, atol=1e-15)


@pytest.mark.parametrize(
    "fn",
    [
        stx.linalg.sinm,
        stx.linalg.cosm,
        stx.linalg.sinhm,
        stx.linalg.coshm,
        stx.linalg.tanhm,
        stx.linalg.inv_sqrtm,
    ],
)
def test_builtin_function_identity_roundtrip(tmp_path, fn):
    with use_backend("numpy"):
        a = stx.diag(np.array([1.0, 2.0]), stx.positive_definite)
        path = tmp_path / "scalar.npz"
        for op in (fn(a), stx.linalg.singular_value_function(a, fn)):
            save_operator(op, path)
            restored = load_operator(path, backend="numpy")
            assert restored.function is fn
            np.testing.assert_allclose(stx.to_dense(restored), stx.to_dense(op))
        with pytest.raises(stx.Unsupported, match="Cannot checkpoint"):
            save_operator(stx.linalg.matrix_function(fn.name, lambda x: x)(a), path)


def test_checkpoint_preserves_failed_typed_zero_and_requires_scalar_storage(tmp_path):
    from structax.algebra import TensorNetwork

    path = tmp_path / "tensor.npz"
    with use_backend("numpy"):
        d = stx.diag(np.ones(2, dtype=np.complex64))
        zero = 0 * TensorNetwork.from_array(
            stx.operators.Factored(d, d, np.int32(stx.Status.NOT_CONVERGED))
        )
        save_operator(zero, path)
        result = stx.results(load_operator(path, backend="numpy"))
        assert result.status == stx.Status.NOT_CONVERGED
        assert result.value.dtype == np.complex64 and np.isnan(result.value).all()

        original = stx.einsum("i->i", np.ones(2, dtype=np.float32))
        save_operator(original, path)
        with np.load(path) as archive:
            entries = dict(archive)
        manifest = json.loads(entries["manifest"].tobytes())
        del manifest["operator"]["record"][1]["_coefficients"]
        entries["manifest"] = np.frombuffer(json.dumps(manifest).encode(), dtype=np.uint8)
        np.savez(path, **entries)
        with pytest.raises(ValueError, match="Invalid fields"):
            load_operator(path, backend="numpy")


def test_sparse_ordering_uses_provider_identity(tmp_path):
    from structax.families.sparse import SparseOrdering, static_sparse

    wire_name = "structax.families.sparse.direct.analysis.SparseOrdering"
    assert stx.api.default_rules.codecs.records[wire_name] is SparseOrdering
    op = static_sparse(np.array([3.0, 5.0]), (0, 1), (0, 1), (2, 2), ordering="natural")
    path = tmp_path / "sparse.npz"
    save_operator(op, path)
    with np.load(path) as archive:
        manifest = json.loads(archive["manifest"].tobytes())
    assert manifest["operator"]["record"][1]["ordering"] == {"enum": [wire_name, "natural"]}
    assert load_operator(path, backend="numpy").ordering is SparseOrdering.NATURAL


def test_rule_signatures_ignore_install_location_and_debug_lines():
    from structax.serialization.plans import _code_signature

    def signature(source, location):
        namespace = {}
        exec(compile(source, location, "exec"), namespace)
        return _code_signature(namespace["f"].__code__)

    body = "def f(x):\n    return lambda y: x + 3 * y"
    original = signature(body, "/a/site-packages/example.py")
    assert signature("\n\n" + body, "/b/example.py") == original
    assert signature(body.replace("3", "4"), "/a/site-packages/example.py") != original
