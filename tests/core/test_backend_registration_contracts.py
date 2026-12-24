"""Contracts shared by planner rules, operator families and backend registrations."""

import ast
import gc
import re
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import fields, replace
from importlib import import_module
from math import frexp
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.distributions import Gaussian, StudentT
from structax.distributions._common import _replace
from structax.fields import copy_structure
from structax.ir.program import Region
from structax.structures import CyclicReduction, block_tridiagonal


def _instructions(program):
    for ins in program.body:
        yield ins
        for arg in ins.inputs:
            if isinstance(arg, Region):
                yield from _instructions(arg)


def _queries():
    rhs = np.arange(1, 4, dtype=np.float32)
    eye = np.eye(3, dtype=np.float32)
    a = stx.dense(eye + rhs[:, None] * rhs, stx.positive_definite)
    key = np.asarray(9)
    yield "solve", stx.solve(a, rhs)
    yield "inverse", stx.inv(a) @ rhs
    yield "least_squares", stx.lstsq(a, rhs)
    yield "logdet", stx.logdet(a)
    yield "sample", stx.sample(a, key)
    yield "precision_sample", stx.sample(stx.inv(a), key)
    for n, r in [(4, 3), (3, 4)]:
        u = stx.dense(np.eye(n, r, dtype=np.float32))
        yield f"update_{n}x{r}", stx.inv(stx.identity(n) + u @ u.H) @ u @ np.ones(r, np.float32)
    blocks = block_tridiagonal(rhs[:, None, None], eye[:2, :1, None] * 0.1)
    yield "cyclic", stx.solve(blocks, rhs, method=CyclicReduction())
    yield (
        "compatible",
        stx.linalg.compatible_solve(
            stx.diag(rhs - 1, stx.hermitian), rhs - 1, kernel=stx.dense(eye[:, :1])
        ),
    )
    for method in (stx.methods.CG, stx.methods.GMRES, stx.methods.MINRES):
        yield method.__name__, stx.solve(a, rhs, method=method(preconditioner=None))


def test_unchecked_plans():
    # Pivot, finiteness, Hermitian and PD checks still protect checked primitives.
    # Compatible solves also enforce kernel, RHS and gauge constraints. Krylov
    # methods return their own convergence bit even without a final residual check.
    pivot = ["all", "all", "where"]
    permitted = {
        "solve": pivot,
        "inverse": pivot,
        "precision_sample": pivot,
        "update_4x3": pivot,
        "update_3x4": pivot,
        "least_squares": ["logical_and", "all", "all", "where"],
        "logdet": ["all", "all", "where"],
        "sample": ["where"],
        "cyclic": ["all", "where"],
        "compatible": ["logical_and", "where"] * 3 + ["le", "where"],
        **{name: ["guard", "where"] for name in ("CG", "MINRES", "GMRES")},
    }
    with stx.use_backend("numpy"):
        for name, query in _queries():
            rules = stx.api.default_rules
            if name == "precision_sample":
                rules = rules.without("sqrt_factor_inverse")  # Exercise the perturb-and-solve rule.
            plan = stx.plan(query, verify_residuals=False, rules=rules)
            body = list(_instructions(plan._program))
            producers = {out: ins.op for ins in body for out in ins.outputs}
            checks = [producers[ins.inputs[0]] for ins in body if ins.op == "check"]
            assert sorted(checks) == sorted(permitted[name]), name
            verifies = [producers[ins.inputs[0]] for ins in body if ins.op == "verify"]
            expected_verifies = []
            if name == "logdet":
                expected_verifies = ["all", "isfinite", "logical_or"]
            elif name in {"solve", "inverse", "sample", "precision_sample"}:
                expected_verifies = ["all", "logical_or"]
            elif name in {"update_3x4", "update_4x3"}:
                expected_verifies = ["all"]
            assert sorted(verifies) == sorted(expected_verifies), name
            for ins in body:
                if ins.op == "verify":
                    symmetry = producers[ins.inputs[0]] == "logical_or"
                    expected = "hermitian" if symmetry else "positive_definite"
                    assert dict(ins.static)["property"] == expected, name
                assert not any(s in ins.op for s in ("backward_error", "residual_check")), name
            assert "backward_error" not in dict(plan._program.results[0].diagnostics), name
            if name in {"precision_sample", "update_4x3", "cyclic"}:
                rule = {
                    "precision_sample": "sample_precision",
                    "update_4x3": "apply_push_through",
                    "cyclic": "solve_cyclic_reduction",
                }[name]
                assert rule in {r.name for r in plan.rules_used}


def _descendants(root):
    yield root
    for child in root.__subclasses__():
        yield from _descendants(child)


def _roundtrip(flatten, node):
    leaves, tree = flatten(node)
    rebuilt = tree.unflatten(leaves)
    actual, spec = flatten(rebuilt)
    assert type(rebuilt) is type(node) and tree == spec
    assert all(a is b for a, b in zip(actual, leaves, strict=True))
    for placeholder in (0, None):
        axes = [placeholder] * len(leaves)
        slots = tree.flatten_up_to(tree.unflatten(axes))
        assert all(x is y for x, y in zip(slots, axes, strict=True))
    return rebuilt


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_registered_lifecycle(backend):
    from structax import algebra, backends, implicit, riccati, scaling, state_space  # noqa: F401

    if backend == "torch":
        torch = pytest.importorskip("torch")
        flatten, array = torch.utils._pytree.tree_flatten, torch.as_tensor
    else:
        flatten, array = jax.tree.flatten, jnp.asarray
    with stx.use_backend(backend):
        values = array([1.0, 2.0])
        new = array([3.0, 4.0])
        registered = import_module(f"structax.backends.{backend}")._registered
        expected = {
            c
            for root in backends._roots
            for c in _descendants(root)
            if c.__module__.startswith("structax.")
        }
        assert expected == {c for c in registered if c.__module__.startswith("structax.")}
        if backend == "torch":
            from structax.backends.capture import ComputeBoundary
            from structax.backends.pytree import Literal
            from structax.backends.torch import _PlanCall
            from structax.backends.torch_capture import _Record

            # Compiler inputs have their own registration and must expose
            # exactly the tensors in the record, including repeated arguments.
            boundary = ComputeBoundary(tuple, dict, list)
            record = _Record(dict, {"first": values, "second": values})
            assert flatten(boundary)[0] == []
            assert _roundtrip(flatten, boundary) == boundary
            rebuilt = _roundtrip(flatten, record)
            assert rebuilt.attributes["first"] is rebuilt.attributes["second"] is values
            assert _roundtrip(flatten, Literal(-0.0)) == Literal(-0.0)
            assert flatten(Literal(-0.0))[1] != flatten(Literal(0.0))[1]
            assert flatten(_PlanCall(tuple))[0] == []
            assert _roundtrip(flatten, _PlanCall(tuple)) == _PlanCall(tuple)
            assert flatten(_PlanCall(tuple))[1] != flatten(_PlanCall(list))[1]
            assert expected | {ComputeBoundary, _Record, Literal, _PlanCall} == {
                c
                for c in torch.utils._pytree.SUPPORTED_NODES
                if c.__module__.startswith("structax.")
            }
        # Registrations describe storage, independently of constructor invariants. Give
        # every dynamic slot an array, including on classes without a public builder.
        for cls in sorted(expected, key=lambda x: x.__name__):
            node = object.__new__(cls)
            dynamic = [f.name for f in fields(cls) if not f.metadata.get("static")]
            for f in fields(cls):
                value = values if f.name in dynamic else None
                object.__setattr__(node, f.name, value)
            slots, _ = flatten(node)
            nslots = (
                int(bool(dynamic)) if getattr(cls, "_preserve_sharing", False) else len(dynamic)
            )
            assert len(slots) == nslots and all(x is values for x in slots), cls
            rebuilt = _roundtrip(flatten, node)
            if dynamic:
                name = dynamic[0]
                for replacement in (None, new):
                    # Compare with an independently edited fresh node. A transformed
                    # copy may otherwise roundtrip consistently with stale metadata.
                    object.__setattr__(node, name, replacement)
                    edited = copy_structure(rebuilt)
                    object.__setattr__(edited, name, replacement)
                    rebuilt = _roundtrip(flatten, edited)
                    assert flatten(rebuilt)[1] == flatten(node)[1], cls
                    assert getattr(rebuilt, name) is replacement
                    assert all(getattr(rebuilt, k) is values for k in dynamic[1:])

        op = stx.diag(values)
        factored = stx.operators.Factored(op, op, array(0), cached_factorizations=((op, op),))
        prior = Gaussian.from_covariance(factored)
        rebuilt = _roundtrip(flatten, prior)
        changed = _replace(
            rebuilt, _parameter=new, operator=replace(rebuilt.operator, operator=stx.diag(new))
        )
        edited = _roundtrip(flatten, changed)
        assert edited._parameter is edited.operator.operator.values is new
        assert (
            edited.operator.factorization.values
            is edited.operator.cached_factorizations[0][1].values
            is values
        )
        assert _roundtrip(flatten, _replace(edited, _parameter=None))._parameter is None


def test_nested_vmap_field_edits():
    x = jnp.arange(8, dtype=jnp.float32).reshape(2, 2, 2)
    op = stx.diag(jnp.ones(2))
    saved = stx.operators.Factored(
        stx.diag(jnp.zeros(2)), op, jnp.int32(0), cached_factorizations=((op, op),)
    )
    gaussian = Gaussian.from_covariance(saved)
    student = StudentT.from_scale(5, saved)
    leaves, tree = jax.tree.flatten(gaussian)
    batch = tree.unflatten([x, *leaves[1:]])
    axes = tree.unflatten([0, *([None] * (len(leaves) - 1))])

    def edit(g, t):
        loc = g.operator.operator.values
        factor = replace(g.operator, operator=stx.diag(loc + 1))
        return _replace(g, operator=factor, _parameter=loc), replace(t, loc=loc + 2)

    inner = jax.vmap(edit, in_axes=(axes, None))
    g, t = jax.vmap(inner, in_axes=(axes, None))(batch, student)
    np.testing.assert_array_equal(g._parameter, x)
    np.testing.assert_array_equal(g.operator.operator.values, x + 1)
    np.testing.assert_array_equal(g.operator.factorization.values, np.ones(x.shape))
    assert g.operator.factorization.values is g.operator.cached_factorizations[0][1].values
    np.testing.assert_array_equal(t.loc, x + 2)


@pytest.mark.parametrize("backend", ["jax", "flax", "equinox"])
def test_interop_releases_actions(backend):
    point = jnp.asarray([1.0, 2.0])
    if backend == "flax":
        nnx = pytest.importorskip("flax.nnx")

        class Model(nnx.Module):
            def __init__(self):
                self.x = nnx.Param(point)

        point = Model()
    elif backend == "equinox":
        pytest.importorskip("equinox")
    adapter = import_module(f"structax.interop.{backend}")
    space = (adapter.pytree_coordinates if backend == "jax" else adapter.module_coordinates)(point)
    rebuilt = _roundtrip(jax.tree.flatten, space)
    leaves, spec = jax.tree.flatten(rebuilt)
    assert any(x is rebuilt.vector for x in leaves)
    changed = spec.unflatten([x + 1 if x is rebuilt.vector else x for x in leaves])
    np.testing.assert_array_equal(_roundtrip(jax.tree.flatten, changed).vector, rebuilt.vector + 1)

    def make():
        def loss(x):
            return jnp.sum((x.x[...] if backend == "flax" else x) ** 2)

        first = space.hessian(loss)
        action = first.function.function
        assert space.hessian(loss).function.function is action
        return weakref.ref(loss), weakref.ref(action)

    refs = make()
    gc.collect(0)
    assert all(ref() is None for ref in refs)


def test_lineax_registered_nodes():
    pytest.importorskip("lineax")
    from structax.interop.lineax import to_lineax

    x = jnp.asarray([1.0, 2.0])
    operator = to_lineax(stx.diag(x))
    for node in (operator, operator.fn):
        rebuilt = _roundtrip(jax.tree.flatten, node)
        edited = jax.tree.map(lambda v: v + 1, rebuilt)
        leaves, _ = jax.tree.flatten(_roundtrip(jax.tree.flatten, edited))
        np.testing.assert_array_equal(leaves[0], x + 1)


def test_custom_pytree_registry():
    # JAX has no public registration iterator. Direct registrations and Equinox
    # modules bypass Structax's dataclass registry and need real constructors.
    from jax._src.tree_util import _registry

    from structax.backends.jax import _Literal, _registered

    assert _roundtrip(jax.tree.flatten, _Literal(1)).value == 1
    adapters = {
        "structax.interop.jax.PyTreeCoordinates",
        "structax.interop.flax.ModuleCoordinates",
        "structax.interop.equinox.ModuleCoordinates",
        "structax.interop.lineax._Action",
        "structax.interop.lineax._PlannedOperator",
    }
    custom = {cls for cls in _registry if cls.__module__.startswith("structax.")}
    assert {
        f"{c.__module__}.{c.__qualname__}" for c in custom - _registered - {_Literal}
    } <= adapters


@contextmanager
def _unchecked_subplans():
    with stx.api.record_plans() as report:
        yield
    assert report.plans
    assert all(
        "backward_error" not in dict(result.diagnostics)
        for plan in report.plans
        for result in plan._program.results
    )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("check", [False, True])
def test_padded_float32_condition(backend, check):
    rng = np.random.default_rng(1)
    h = rng.normal(size=(3, 4)).astype(np.float32)
    h[1] += 7 * h[0]
    y = rng.normal(size=3).astype(np.float32)
    eye = np.eye(4, dtype=np.float32)

    def condition(design, observed, precision, columns):
        prior = Gaussian.from_covariance(stx.identity(4, dtype=np.float32), verify_residuals=check)
        post = prior.condition(stx.dense(design), observed, noise_precision=stx.diag(precision))
        mean = post.mean.results()
        cov = stx.results(post.covariance @ columns, verify_residuals=check)
        return mean.value, cov.value, mean.status, cov.status, mean.diagnostics.backward_error

    with stx.use_backend(backend), _unchecked_subplans() if not check else nullcontext():
        run = jax.jit(condition) if backend == "jax" else condition
        for last_weight in (0.25, 0.0):
            weights = np.array([1, 0.8, last_weight], np.float32)
            gain = h.astype(float).T * weights
            covariance = np.linalg.inv(eye + gain @ h)
            expected = covariance @ gain @ y
            results = []
            for pad in (0, 1):
                mean, cov, status, cov_status, error = run(
                    np.pad(h, ((0, pad), (0, 0))),
                    np.pad(y, (0, pad)),
                    np.pad(weights, (0, pad)),
                    eye,
                )
                assert mean.dtype == cov.dtype == np.float32
                np.testing.assert_array_equal(status, stx.Status.OK)
                np.testing.assert_array_equal(cov_status, stx.Status.OK)
                np.testing.assert_allclose(mean, expected, atol=5e-5, rtol=1e-4)
                np.testing.assert_allclose(cov, covariance, atol=5e-5, rtol=1e-4)
                if not check:
                    assert np.isnan(error).all()
                results.append((mean, cov))
            for rectangular, padded in zip(*results, strict=True):
                np.testing.assert_allclose(rectangular, padded, atol=5e-5, rtol=1e-4)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_unchecked_condition_boundaries(backend):
    eye = np.eye(3, dtype=np.float32)

    def observe(matrix, mu, y):
        prior = Gaussian.from_covariance(
            stx.identity(3, dtype=np.float32), mean=mu, verify_residuals=False
        )
        h = stx.dense(matrix)
        masked = prior.condition(h, y, noise_precision=0.0).mean.results()
        exact = prior.condition(h, y, rank=1).mean.results()
        # An inconsistent exact observation is outside the support. This domain
        # check must survive verify_residuals=False and is identified in the diagnostics.
        assert exact.diagnostics.origin == "exact observation consistency"
        return masked, exact

    with stx.use_backend(backend), _unchecked_subplans():
        run = jax.jit(observe) if backend == "jax" else observe
        # Two dependent rows, with compatible and incompatible columns side by side.
        h = np.stack((eye[0], 2 * eye[0]))
        mu = eye[0] * 1e8
        observed = np.array([[1, 1], [2, 4]], np.float32)
        masked, exact = run(h, mu, observed)
        np.testing.assert_array_equal(masked.unwrap(), np.broadcast_to(mu[:, None], (3, 2)))
        assert np.isnan(masked.diagnostics.backward_error).all()
        np.testing.assert_array_equal(exact.status, [stx.Status.OK, stx.Status.VIOLATED])
        np.testing.assert_allclose(exact.value[:, 0], eye[0], atol=2e-6)
        assert exact.diagnostics.backward_error[1] > exact.diagnostics.backward_error[0]


def test_unchecked_student_condition():
    with stx.use_backend("numpy"), _unchecked_subplans():
        student = StudentT.from_scale(5, stx.diag(np.ones(3, np.float32)), verify_residuals=False)
        answer = student.condition_on_coordinates([0], np.array([1], np.float32)).mean.results()
        np.testing.assert_array_equal(answer.unwrap(), [0, 0])
        assert np.isnan(answer.diagnostics.backward_error)


def _bound_cases(large, small):
    """Scalar witnesses whose bounds are known independently of the implementation."""
    from structax import operators as op
    from structax.algebra.network import TensorSlice
    from structax.families import hierarchical as hier
    from structax.families import semiseparable as semi
    from structax.families import toeplitz
    from structax.families.block_banded.operators import BandedQ, BlockBanded, BlockBidiagonal
    from structax.families.chain import triangle
    from structax.families.displacement import GKOFactor, cauchy_like
    from structax.families.hierarchical.operators import _SymmetricNode
    from structax.families.lti_state_space import lti_state_space
    from structax.families.sketch import SparseSketch
    from structax.families.sparse import direct as sparse
    from structax.families.sparse.direct.factor import _SparsePermutation
    from structax.families.sparse.direct.selected_inverse import _SelectedSparseTriangular
    from structax.families.tensor_network import tensor_ops
    from structax.families.tensor_train import TensorTrain
    from structax.families.tiled import tiled
    from structax.families.tiled.boundary import BoundaryConvolution
    from structax.families.wavelet import Wavelet
    from structax.functions.compatible import _KernelShift
    from structax.operators.base import Oriented
    from structax.operators.restricted import RestrictedShift

    x = np.array([large], np.float32)
    y = np.array([small], np.float32)
    m, n = x[:, None], y[:, None]
    one = np.ones_like(m)
    z = np.zeros_like(x)
    i = np.zeros(1, np.int32)
    bank = m[None]
    coords = ((0,), (0,), (1, 1))
    d, e = op.Diagonal(x), op.Diagonal(y)
    select = op.Selection(i, 1)
    cauchy = cauchy_like(z + 1, z, m, n)
    hss = hier.HSS((m,), (one,), None, (), (), None)
    ss = semi.Semiseparable(x, one, one)
    coo = sparse.StaticSparse(x, *coords)
    grid = tiled.tiled_kernel(lambda a, b: a[:, None] * b, z + 1, bound=1)
    mask = op.Sparse(x, i, i, (1, 1))
    # These bounds are fixed by an isometry, a projector or a user-supplied promise.
    yield 2.0, (triangle().edges,)
    yield (
        1,
        (
            op.Identity(1),
            op.Orthonormal(one),
            stx.tensor_ops.axis_permutation((1,), (0,)),
            op.Permutation(i),
            _SparsePermutation(i, (0,)),
            select,
            op.DFT(1),
            op.DST(1),
            op.DCT(1),
            op.SymplecticForm(1),
            BandedQ(one[:0], (1, 1), 0),
            Wavelet(2, "haar", 1),
            op.NullSpace(d),
            op.SpectralProjector(d, rank=1),
            op.RitzProjector(d, one, stx.methods.LOBPCG(), rank=1, separation=0.0),
            SparseSketch(i, one[0], (1, 1)),
            grid,
            tiled._SelectedKernel(grid, select),
        ),
    )
    yield 0, (op.Zero((1, 1)), op.CheckedZero((1, 1), source=(op.Zero((1, 1)),)))
    yield (
        large,
        (
            op.Dense(m),
            Oriented(op.Dense(m), "adjoint"),
            TensorSlice(np.stack((one, m), axis=1), axis=1, index=1),
            stx.einsum("ij->ij", m),
            d,
            tiled._PeriodicSpectrum(x),
            op.Triangular(m),
            op.Circulant(x),
            op.Toeplitz(x, None, 1),
            op.Banded((x,), (0,)),
            op.ReflectiveTridiagonal(x[0], z[0], 1),
            mask,
            coo,
            sparse.SparseTriangular(x, *coords),
            _SelectedSparseTriangular(x, *coords, inverse_lower=x, inverse_upper=x),
            sparse.SparseQR(x, one[0], z, sparse.analyze_sparse_qr(coo)),
            op.Block(((d,),)),
            op.BlockDiagonal((d,)),
            op.RealPart(d),
            op.ImagPart(d),
            op.MappedDirectSum(op.Diagonal(m), 1),
            op.Factored(d, d, i[0]),
            op.guard_operator(d, i[0]),
            BoundaryConvolution(x, (1,), "reflect"),
            toeplitz.BCCB(x),
            toeplitz.BlockCirculant(bank),
            toeplitz.SummedBlockCirculant(bank, x[0]),
            toeplitz.BlockCirculantRoot(bank.astype(np.complex64), True),
            toeplitz.BTTB(x, (1,)),
            toeplitz.BlockToeplitz(bank, None),
            BlockBanded((bank,), (0,), (1, 1)),
            BlockBidiagonal(bank, bank[:0]),
            ss,
            semi.SemiseparableTriangular(x, one, one),
            semi.SemiseparableQR(ss, m, one, m, 1),
            hier.HODLR((m,), ()),
            hier.HODLRFactor((m,)),
            hier.HODLRWoodbury(hier.HODLR((m,), ()), (m, i), one[0, 0], x[0]),
            hss,
            hier.HSSULV(hss, (), (), m, i, one[0, 0], x[0]),
            tiled._MaskedKernel(grid, mask),
        ),
    )
    node = _SymmetricNode(one, one[:0, :0], one[:, :0], (), 1)
    yield max(1, large) if not np.isnan(large) else np.nan, (hier.HSSRoot(node, m, one[0, 0]),)
    yield (
        large if large != 0 else 1,
        (_KernelShift(d, op.Dense(one[:, :0])), RestrictedShift(d, op.Dense(one), 1)),
    )
    product = float(large) * float(small)
    yield (
        product,
        (
            stx.tensor_ops.multiply(d, e),
            op.Sum((y[0],), (d,)),
            stx.tensor_ops.rowwise_kron(m, n),
            tensor_ops.cp_unfold((m, n)),
            cauchy,
            GKOFactor(cauchy, i, x, x, x),
            lti_state_space(op.Identity(1), x, y, length=1),
            semi.BlockSemiseparable(one[None], bank, n[None], z[:, None, None]),
        ),
    )
    if large == 1e20:
        # The geometric factor can itself overflow before both channel scales cancel it.
        yield 3 * product**2, (lti_state_space(d, y, y, length=3),)
    # In the three-factor case, the first two factors can overflow before the third.
    middle = np.float32(1e10)
    factors = (d, op.Diagonal(z + middle), e)
    yield 2 * product * float(middle), (lti_state_space(op.Diagonal(z + middle), x, y, length=2),)
    yield (
        product * float(middle),
        (
            op.Product(factors),
            op.Kronecker(factors),
            TensorTrain(tuple(f.values.reshape(1, 1, 1, 1) for f in factors)),
        ),
    )


def test_operator_norm_registry():
    from structax.families import sketch as _sketch  # noqa: F401
    from structax.interop import scipy as _scipy_interop  # noqa: F401

    # These base classes and implicit actions explicitly inherit the no-bound protocol.
    unbounded = set(
        """
        Operator Leaf Entrywise AppliedFunction Inverse Linear Pseudoinverse
        ActionVariation FunctionVariation ProjectorVariation SingularValueFunction
        BandedLU ToeplitzLevinson RestrictedInverse
        _Frames _MetricMap _Pencil _PointKernel _RestrictedKernel _ScipyLinear
    """.split()
    )
    kinds = {c for c in _descendants(stx.Operator) if c.__module__.startswith("structax.")}
    assert {c.__name__ for c in kinds if c.norm_bound is stx.Operator.norm_bound} == unbounded
    with stx.use_backend("numpy"), np.errstate(invalid="ignore"):
        for large, small in [(1e20, 1e-20), (1e30, 1e-10), (0, 1), (np.inf, 1), (np.nan, 1)]:
            covered = set()
            for expected, operators in _bound_cases(large, small):
                for operator in operators:
                    covered.add(type(operator))
                    value = operator.norm_bound()
                    if np.isfinite(expected):
                        np.testing.assert_allclose(
                            value, expected, rtol=3e-6, atol=0, err_msg=type(operator).__name__
                        )
                    else:
                        assert not np.isfinite(value), type(operator).__name__
            assert covered == {c for c in kinds if c.__name__ not in unbounded}


_OPTIONAL = {"torch", "flax", "equinox"}
_TORCH_CALL = re.compile(rb"""use_backend\s*\(\s*["']torch["']""")
_PATCH = re.compile(rb"""setattr\s*\(\s*(?:(?:torch|jax)\s*,|["'](?:torch|jax)\.\w+["'])""")
_FROM = re.compile(rb"from[ \t]+(?:structax\.interop\.)?(?:torch|flax|equinox)\b")
_IMPORT = re.compile(rb"import[ \t]+(?:[\w.]+(?: as \w+)? *, *)*(?:torch|flax|equinox)\b")
_DEFINITION = re.compile(rb"\n\n\n(?=(?:async )?def |class |@)")


def _suspect(source):
    if b"setattr" in source and _PATCH.search(source):
        return True
    if b"torch" not in source and b"flax" not in source and b"equinox" not in source:
        return False
    return (b"use_backend" in source and _TORCH_CALL.search(source)) or (
        _FROM.search(source) or _IMPORT.search(source)
    )


def _hygiene_errors(node, guards, *, module=True, case=None):
    if isinstance(node, (ast.Name, ast.Constant, ast.alias)) or not node._fields:
        return
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        guards = guards.copy()
        module = isinstance(node, ast.ClassDef) and module
        # Some parametrized tests import torch and use it in separate branches.
        # Follow their declared backend values so a guard in an unrelated branch
        # cannot authorize a later use.
        for decorator in node.decorator_list:
            if not (
                isinstance(decorator, ast.Call)
                and getattr(decorator.func, "attr", None) == "parametrize"
                and len(decorator.args) >= 2
            ):
                continue
            arg, choices = decorator.args[:2]
            if isinstance(arg, ast.Constant) and isinstance(choices, (ast.List, ast.Tuple)):
                options = [getattr(choice, "value", None) for choice in choices.elts]
                if "torch" in options and all(isinstance(v, str) for v in options):
                    for option in options:
                        active = guards.copy()
                        for statement in node.body:
                            yield from _hygiene_errors(
                                statement, active, module=False, case=(arg.value, option)
                            )
                    return
    if isinstance(node, ast.Call):
        name = getattr(node.func, "attr", getattr(node.func, "id", None))
        arg = node.args[0] if node.args else None
        value = getattr(arg, "value", None)
        if (
            name == "importorskip"
            and isinstance(node.func, ast.Attribute)
            and getattr(node.func.value, "id", None) == "pytest"
            and isinstance(value, str)
        ):
            guards.add(value.partition(".")[0])
        if name == "use_backend" and value == "torch" and "torch" not in guards:
            yield node.lineno, "selecting torch before importorskip"
        if name == "setattr" and (
            getattr(arg, "id", None) in {"torch", "jax"}
            or isinstance(value, str)
            and re.fullmatch(r"(?:torch|jax)\.\w+", value)
        ):
            yield node.lineno, "patching a framework module"
    if module and isinstance(node, (ast.ImportFrom, ast.Import)):
        targets = (
            [node.module or ""]
            if isinstance(node, ast.ImportFrom)
            else [alias.name for alias in node.names]
        )
        if isinstance(node, ast.ImportFrom) and node.module == "structax.interop":
            targets = [alias.name for alias in node.names]
        for target in targets:
            if target.removeprefix("structax.interop.").partition(".")[0] in _OPTIONAL - guards:
                yield node.lineno, f"unguarded import of {target}"
    if isinstance(node, ast.If):
        test = node.test
        if (
            case
            and isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and getattr(test.left, "id", None) == case[0]
            and isinstance(test.comparators[0], ast.Constant)
        ):
            branch = node.body if test.comparators[0].value == case[1] else node.orelse
            for statement in branch:
                yield from _hygiene_errors(statement, guards, module=module, case=case)
            return
        for branch in (node.body, node.orelse):
            active = guards.copy()
            for statement in branch:
                yield from _hygiene_errors(statement, active, module=module, case=case)
    else:
        for child in ast.iter_child_nodes(node):
            yield from _hygiene_errors(child, guards, module=module, case=case)


def _hygiene_blocks(source):
    # Most of the suite has no optional import or literal backend selection. For
    # matching files, parse the relevant test definitions up to their last use.
    offset = 0
    for block in _DEFINITION.split(source):
        lines = block.count(b"\n")
        if _suspect(block) or (
            b"importorskip" in block
            and re.search(rb"(?m)^(?![ \t#])[^\n]*pytest\.importorskip", block)
        ):
            last = max(
                block.rfind(token) for token in (b"use_backend", b"setattr", b"import", b"from")
            )
            end = block.find(b"\n", last)
            prefix = block if end < 0 else block[:end]
            if prefix.rstrip().endswith(b":"):
                prefix += b" pass"
            try:
                tree = ast.parse(prefix)
            except SyntaxError:  # Multiline expressions and embedded source strings.
                tree = ast.parse(block)
            yield offset, tree
        offset += lines + 3


def test_optional_import_and_framework_hygiene():
    errors = []
    for path in Path(__file__).resolve().parents[1].rglob("*.py"):
        source = path.read_bytes()
        if _suspect(source):
            guards = set()
            try:
                blocks = list(_hygiene_blocks(source))
            except SyntaxError:
                blocks = [(0, ast.parse(source))]
            for offset, tree in blocks:
                for line, message in _hygiene_errors(tree, guards):
                    errors.append(f"{path.name}:{line + offset} {message}")
    assert not errors, errors


def _method_queries(rtol, atol, iterations):
    from structax import methods

    b = np.ones(4, np.float32)
    dense = stx.dense(np.diag(b), stx.positive_definite)
    from structax.api.experimental import IterativeRefinement

    yield (
        IterativeRefinement,
        stx.solve(
            dense, b, method=IterativeRefinement(rtol=rtol, atol=atol, corrections=iterations)
        ),
    )
    for cls in (
        stx.methods.CG,
        stx.methods.GMRES,
        stx.methods.MINRES,
        stx.methods.BiCGSTAB,
        stx.methods.BlockCG,
        stx.methods.BlockGMRES,
        stx.methods.FlexibleGMRES,
        stx.methods.FlexibleCG,
        stx.methods.Chebyshev,
        stx.methods.LSMR,
        stx.methods.Auto,
    ):
        method = cls(rtol=rtol, atol=atol, max_iterations=iterations, preconditioner=None)
        # Auto may choose a direct solve unless the operator is matrix-free.
        coefficient = (
            stx.linear(lambda x: x, (4, 4), b.dtype, adjoint=lambda x: x)
            if cls is stx.methods.Auto
            else dense
        )
        rhs = (
            np.stack((b, 2 * b), axis=1)
            if cls in (stx.methods.BlockCG, stx.methods.BlockGMRES)
            else b
        )
        query = stx.lstsq if cls is stx.methods.LSMR else stx.solve
        yield cls, query(coefficient, rhs, method=method)
    for cls in (stx.methods.Lanczos, stx.methods.LOBPCG, methods.Arnoldi):
        options = {} if cls is methods.Arnoldi else {"max_iterations": iterations}
        coefficient = stx.dense(np.diag(b)) if cls is methods.Arnoldi else dense
        yield (
            cls,
            stx.eigenpairs(coefficient, k=1, key=np.asarray(1), method=cls(rtol=rtol, **options)),
        )
    for cls in (methods.ArnoldiFunction, methods.LanczosFunction, methods.TaylorExp):
        options = {} if cls is methods.TaylorExp else {"num_steps": 1}
        yield cls, stx.apply(stx.expm(dense), b, method=cls(rtol=rtol, **options))
    blocks = block_tridiagonal(b[:, None, None], b[:3, None, None] * 0.1)
    yield CyclicReduction, stx.solve(blocks, b, method=CyclicReduction(rtol=rtol, atol=atol))
    band = stx.banded((b[:2],), (0,))
    adi = stx.methods.ADI(shifts=(-1.0, 2.0), rtol=rtol, atol=atol, max_iterations=iterations)
    yield stx.methods.ADI, stx.solve(stx.kron_sum(band, band), b, method=adi)
    rational = stx.methods.RationalKrylov(rtol=rtol, atol=atol)
    fraction = stx.linalg.PartialFraction(poles=(-1.0,), weights=(1.0,))
    yield (
        stx.methods.RationalKrylov,
        stx.linalg.rational_action(dense, b, fraction, method=rational),
    )


def test_method_controls():
    from structax.api import experimental as ex

    with stx.use_backend("numpy"):
        for rtol, atol, count in [(0.03125, 0.0078125, 2), (0.015625, 0.00390625, 3)]:
            covered = set()
            for cls, q in _method_queries(rtol, atol, count):
                covered.add(cls)
                limits = (
                    stx.Limits(max_dense_entries=0) if cls is stx.methods.Auto else stx.Limits()
                )
                library = ex.rules if cls is ex.IterativeRefinement else stx.api.default_rules
                p = stx.plan(
                    q, limits=limits, verify_residuals=cls is CyclicReduction, rules=library
                )
                if cls is ex.IterativeRefinement:
                    assert sum(i.op == "solve_triangular" for i in p._program.body) == 2 * (
                        1 + count
                    )
                body = list(_instructions(p._program))
                attrs = [dict(ins.static) for ins in body]
                constants = [dict(ins.static)["value"] for ins in body if ins.op == "constant"]
                for name, value in (("rtol", rtol), ("atol", atol), ("max_iterations", count)):
                    if not hasattr(q.method, name):
                        continue
                    if cls is stx.methods.ADI and name == "max_iterations":
                        scan = next(ins for ins in body if ins.op == "_adi_scan")
                        assert int(scan.inputs[-1].shape[0]) == count
                    else:
                        # A tolerance can also appear as its fraction and its power of two.
                        assert any(a.get(name) == value for a in attrs) or (
                            name != "max_iterations"
                            and (value in constants or set(frexp(value)) <= set(constants))
                        ), (cls, name)
            assert covered == {
                cls
                for cls in _descendants(stx.methods.Method)
                if cls.__module__.startswith("structax.")
                and cls.__name__ != "_Krylov"
                and {"rtol", "atol", "max_iterations"} & {f.name for f in fields(cls)}
            }


def test_jit_low_rank_likelihood_shares_gram_factor():
    def nll(K, y):
        x, ld = stx.compute((stx.solve(K, y), stx.logdet(K)))
        return 0.5 * (y @ x + ld)

    d = np.arange(1.0, 5.0, dtype=np.float32)
    u = np.arange(4.0, dtype=d.dtype)[:, None] / 5
    y = d / 3
    k = np.diag(d) + u @ u.T
    x = np.linalg.solve(k, y)
    expected = 0.5 * (y @ x + np.linalg.slogdet(k)[1])
    dk_dense = 0.5 * (np.linalg.inv(k) - np.outer(x, x))
    K = stx.diag(jnp.asarray(d), stx.positive_definite) + stx.low_rank(jnp.asarray(u))
    value, (dk, dy) = jax.jit(jax.value_and_grad(nll, (0, 1)))(K, jnp.asarray(y))
    leaves = jax.tree.leaves(dk)
    assert len(leaves) == 2
    for got, want in zip(
        (value, *leaves, dy), (expected, dk_dense.diagonal(), 2 * dk_dense @ u, x), strict=True
    ):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=2e-6)
