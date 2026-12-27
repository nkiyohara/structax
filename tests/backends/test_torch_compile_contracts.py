"""PyTorch compilation contracts for plans, compute functions and domain functions."""

import copy
import enum
import io
import os
import pickle
import shutil
import subprocess
import sys
import warnings
from dataclasses import dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.algebra import Axis, Signature, TensorNetwork, TensorSpace
from structax.api.plans import CompiledPlan
from structax.backends import by_name, canonical_dtype
from structax.distributions import Gaussian
from structax.state_space import LinearGaussianStateSpace

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from torch.nn import Module  # noqa: E402

_scale = 2.0


def tensor(values, **kwargs):
    return torch.tensor(values, dtype=torch.float64, **kwargs)


def _positive(d):
    return stx.diag(d, stx.positive_definite)


def _spd(a):
    return stx.dense(a, stx.positive_definite)


def _tensors(tree):
    leaves = torch.utils._pytree.tree_flatten(tree)[0]
    assert leaves and all(isinstance(leaf, torch.Tensor) for leaf in leaves)
    return leaves


# Compiled plans.

_ONE_SIGNATURE = {
    "apply then solve": (
        (lambda a, b: _spd(a) @ b, lambda a, b: a @ b),
        (lambda a, b: stx.solve(_spd(a), b), torch.linalg.solve),
    ),
    "logdet then trace": (
        (lambda a, b: stx.logdet(_spd(a)), lambda a, b: torch.logdet(a)),
        (lambda a, b: stx.trace(_spd(a)), lambda a, b: torch.trace(a)),
    ),
}


@pytest.mark.parametrize("pair", _ONE_SIGNATURE.values(), ids=_ONE_SIGNATURE)
@pytest.mark.parametrize("compiler", ["eager", "aot_eager"])
def test_compiled_plans_of_one_tensor_signature_keep_their_own_answers(pair, compiler):
    a = tensor([[4.0, 1.0], [1.0, 3.0]], requires_grad=True)
    b = tensor([1.0, 2.0])
    compiled = [stx.plan(build(a, b)).compile(backend=compiler) for build, _ in pair]
    for run, (build, reference) in zip(compiled, pair, strict=True):
        value, expected = run(build(a, b)), reference(a, b)
        torch.testing.assert_close(value, expected)
        gradients = (torch.autograd.grad(out.sum(), a)[0] for out in (value, expected))
        torch.testing.assert_close(*gradients)


@pytest.mark.parametrize(
    "method", [None, stx.methods.IterativeRefinement()], ids=["direct", "refined"]
)
@pytest.mark.parametrize(
    "chunk, grad_a, grad_b", [(None, False, True), (1, True, False), (2, True, True)]
)
def test_fullgraph_batch_solve_reuses_shared_matrix_plan(method, chunk, grad_a, grad_b):
    def query(a, b):
        return stx.batch(
            lambda x, y: stx.solve(_spd(x), y, method=method),
            a,
            b,
            ndims=(0, 1),
            chunk_size=chunk,
        )

    matrix = tensor([[2.0, 0.2], [0.2, 3.0]], requires_grad=grad_a)
    rhs = tensor([[1.0, 2.0], [3.0, 4.0], [2.0, 0.0]], requires_grad=grad_b)
    plan = stx.plan(query(matrix, rhs))
    compiled = plan.compile(backend="aot_eager", fullgraph=True)
    for a, b in ((matrix, rhs), (matrix * 2, rhs + 1)):
        q = query(a, b)
        inputs = tuple(x for x in (a, b) if x.requires_grad)
        expected = plan(q)
        if a is matrix:
            actual = compiled(q)
        else:
            # Observe execution after tracing. A shared factor must be computed
            # once on the new matrix, even when the last chunk is short.
            with torch.autograd.profiler.profile(record_shapes=True) as profile:
                actual = compiled(q)
            factors = [
                event.input_shapes[0]
                for event in profile.function_events
                if event.name == "aten::linalg_cholesky_ex"
            ]
            assert factors == [[2, 2]]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), inputs),
            torch.autograd.grad(expected.square().sum(), inputs),
        )


def test_fullgraph_batch_solve_across_layouts_and_methods():
    matrix = tensor([[2.0, 0.2], [0.2, 3.0]], requires_grad=True)
    rhs = tensor([[1.0, 2.0], [3.0, 4.0], [2.0, 0.0]], requires_grad=True)
    matrices = torch.stack((matrix, matrix * 2, matrix * 3))
    # Exercise Dynamo's shape history across plans without resetting its caches.
    for a, method in (
        (matrix, None),
        (matrices, None),
        (matrix, stx.methods.IterativeRefinement()),
    ):
        q = stx.batch(
            lambda x, y: stx.solve(_spd(x), y, method=method),
            a,
            rhs,
            ndims=(a.ndim - 2, 1),
        )
        plan = stx.plan(q)
        actual = plan.compile(backend="aot_eager", fullgraph=True)(q)
        expected = plan(q)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), (a, rhs)),
            torch.autograd.grad(expected.sum(), (a, rhs)),
        )


@pytest.mark.parametrize("fullgraph", [True, False])
@pytest.mark.parametrize("shared, chunk", [(True, None), (False, 2)])
@pytest.mark.parametrize("second", ["quadratic", "solve"])
def test_compiled_batch_joint_gradients(fullgraph, shared, chunk, second):
    def queries(x, y):
        operator = _spd(x)
        if second == "quadratic":
            return stx.logdet(operator), stx.quadratic_form(stx.inv(operator), y)
        return stx.logdet(operator), stx.solve(operator, y)

    matrix = tensor([[2.0, 0.2], [0.2, 3.0]])
    a = matrix if shared else torch.stack((matrix, matrix * 2, matrix * 3))
    a.requires_grad_()
    b = tensor([[1.0, 2.0], [3.0, 4.0], [2.0, 0.0]], requires_grad=True)
    q = stx.batch(queries, a, b, ndims=(a.ndim - 2, 1), chunk_size=chunk)
    plan = stx.plan(q)
    actual = plan.compile(backend="aot_eager", fullgraph=fullgraph)(q)
    expected = plan(q)
    torch.testing.assert_close(actual, expected)
    assert all(value.requires_grad for value in actual)

    def gradients(outputs):
        return torch.autograd.grad(sum(x.square().sum() for x in outputs), (a, b))

    torch.testing.assert_close(gradients(actual), gradients(expected))


def test_compiled_plan_is_one_wrapper_on_every_backend(backend):
    a, b = np.array([[4.0, 1.0], [1.0, 3.0]]), np.array([1.0, 2.0])
    query = stx.solve(_spd(backend.array(a)), backend.array(b))
    plan = stx.plan(query)
    compiled = plan.compile(**({"backend": "eager"} if backend.name == "torch" else {}))
    assert isinstance(compiled, CompiledPlan)
    assert compiled.plan is plan
    assert compiled.plan.explain() == plan.explain()
    assert compiled.plan.rules_used == plan.rules_used
    result = compiled.results(query)
    assert int(result.status) == 0
    for value in (result.value, compiled(query), compiled(query, errors="raise")):
        np.testing.assert_allclose(np.asarray(value), np.linalg.solve(a, b))


def test_cancelled_orthonormal_generator_names_no_placeholder_operands():
    with stx.use_backend("numpy"):
        signature = Signature(inputs=TensorSpace((Axis(2),)), outputs=TensorSpace((Axis(3),)))
        operand = TensorNetwork.from_array(
            np.eye(3, 2),
            stx.properties.isometric,
            signature=signature,
        )
        product = operand.H @ operand
        plan = stx.plan(product)
        np.testing.assert_allclose(plan(product), np.eye(2))
        steps = [step for step in plan.rewrite_steps if step.rule.name == "isometric_cancel"]
        assert steps and all(step.source is None and step.result is None for step in steps)
        assert any(prop == stx.properties.isometric for _, prop in plan.relied_on)
        assert "A @ A.H" not in plan.explain()


# Compute functions on modules.


class _Kind(enum.Enum):
    PLAIN = 1
    DOUBLE = 2


@dataclass(frozen=True)
class _Config:
    shift: float
    kind: _Kind = _Kind.PLAIN


def _configured(d, config):
    d = d + config.shift
    return 2 * d if config.kind is _Kind.DOUBLE else d


class _Scaled(Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(tensor([2.0, 3.0]))
        self.config = _Config(1.0)
        self.settings = SimpleNamespace(offset=0.0)

    def weights(self):
        return self.weight

    @stx.compute
    def scale(self, y):
        return _positive(self.weight) @ y

    @stx.compute
    def aliased(self, y):
        me = self
        return _positive(me.weight) @ y

    @stx.compute
    def through_helper(self, y):
        return _positive(self.weights()) @ y

    @stx.compute
    def configured(self, y):
        return _positive(_configured(self.weight + self.settings.offset, self.config)) @ y

    def forward(self, y):
        return self.scale(y)


@stx.compute
def _plain(d, y):
    return _positive(d) @ y


def _pickled(value):
    return pickle.loads(pickle.dumps(value))


def _saved(value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


@pytest.mark.parametrize("copied", [copy.deepcopy, _pickled, _saved])
@pytest.mark.parametrize("called", [False, True], ids=["fresh", "called"])
def test_module_with_a_compute_method_copies_and_pickles(copied, called):
    module, y = _Scaled(), tensor([1.0, 2.0])
    if called:
        module.scale(y)
    twin = copied(module)
    assert not any("structax" in name for name in (*vars(module), *vars(twin)))
    with torch.no_grad():
        twin.weight.mul_(2)
    # The copy's method reads the copy, and the original its own weights.
    torch.testing.assert_close(twin.scale(y), 2 * module.weight * y)
    torch.testing.assert_close(module.scale(y), module.weight * y)
    compiled = torch.compile(
        twin.scale, fullgraph=True, isolate_recompiles=True, backend="aot_eager"
    )
    torch.testing.assert_close(compiled(y), twin.weight * y)


@pytest.mark.parametrize("copied", [copy.deepcopy, _pickled])
def test_compute_function_copies_like_a_function(copied):
    assert copied(_plain) is _plain
    assert copy.copy(_plain) is _plain
    module, y = _Scaled(), tensor([1.0, 2.0])
    bound = copied(module.scale)
    assert bound.__name__ == "scale"
    torch.testing.assert_close(bound(y), module.weight * y)

    @stx.compute(errors="raise")
    def local(d, y):
        return _positive(d) @ y

    assert copy.deepcopy(local) is local


@pytest.mark.parametrize(
    "name, shift", [("scale", 0), ("aliased", 0), ("through_helper", 0), ("configured", 1)]
)
def test_compute_method_compiles_in_one_graph(name, shift):
    module, y = _Scaled(), tensor([1.0, 2.0])
    value = torch.compile(
        getattr(module, name), fullgraph=True, isolate_recompiles=True, backend="aot_eager"
    )(y)
    torch.testing.assert_close(value, (module.weight + shift) * y)
    (gradient,) = torch.autograd.grad(value.sum(), module.weight)
    torch.testing.assert_close(gradient, y)


def test_compiled_module_follows_its_parameters():
    module, y = _Scaled(), tensor([1.0, 2.0])
    compiled = torch.compile(module, fullgraph=True, backend="aot_eager")
    torch.testing.assert_close(compiled(y), module.weight * y)
    with torch.no_grad():
        module.weight.add_(1)
    torch.testing.assert_close(compiled(y), module.weight * y)


def test_compute_method_follows_its_receiver_changed_in_place():
    module, y = _Scaled(), tensor([1.0, 2.0])
    run = torch.compile(
        module.configured, fullgraph=True, isolate_recompiles=True, backend="aot_eager"
    )
    torch.testing.assert_close(run(y), (module.weight + 1) * y)
    module.config = _Config(2.0, _Kind.DOUBLE)
    torch.testing.assert_close(run(y), 2 * (module.weight + 2) * y)
    module.settings.offset = 3.0
    torch.testing.assert_close(run(y), 2 * (module.weight + 5) * y)


# What a compiled builder reads.


def test_cold_compiled_builder_named_after_an_attribute():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import torch
import structax as stx

@torch.compile(fullgraph=True, backend="aot_eager")
@stx.compute
def solve(d, b):
    return stx.solve(stx.diag(d, stx.positive_definite), b)

d = torch.arange(1., 5.)
torch.testing.assert_close(solve(d, d), torch.ones_like(d))
torch.testing.assert_close(solve(2*d, 3*d), torch.full_like(d, 1.5))
""",
        ],
        check=True,
        timeout=120,
    )


def test_compiled_builder_follows_a_global_read_by_a_nested_lambda(monkeypatch):
    @torch.compile(fullgraph=True, isolate_recompiles=True, backend="aot_eager")
    @stx.compute
    def scaled(d, y):
        return _positive(d * (lambda: _scale)()) @ y

    d, y = tensor([2.0, 3.0]), tensor([1.0, 2.0])
    torch.testing.assert_close(scaled(d, y), 2 * d * y)
    monkeypatch.setitem(globals(), "_scale", 5.0)
    torch.testing.assert_close(scaled(d, y), 5 * d * y)


@pytest.mark.parametrize("held", ["argument", "closure"])
def test_compiled_builder_reads_dataclasses_and_enums(held):
    d, y = tensor([2.0, 3.0]), tensor([1.0, 2.0])
    doubled = _Config(3.0, _Kind.DOUBLE)

    @stx.compute
    def by_argument(d, y, config):
        return _positive(_configured(d, config)) @ y

    @stx.compute
    def by_closure(d, y):
        return _positive(_configured(d, doubled)) @ y

    if held == "closure":
        run = torch.compile(
            by_closure, fullgraph=True, isolate_recompiles=True, backend="aot_eager"
        )
        torch.testing.assert_close(run(d, y), 2 * (d + 3) * y)
        return
    run = torch.compile(by_argument, fullgraph=True, isolate_recompiles=True, backend="aot_eager")
    torch.testing.assert_close(run(d, y, _Config(1.0)), (d + 1) * y)
    torch.testing.assert_close(run(d, y, doubled), 2 * (d + 3) * y)
    torch.testing.assert_close(run(d, y, _Config(0.5)), (d + 0.5) * y)


def test_compiled_builder_follows_objects_changed_in_place():
    held = SimpleNamespace(shift=1.0, inner=SimpleNamespace(scale=1.0, offset=tensor(0.0)))
    listed = [SimpleNamespace(shift=0.0)]

    def scaled(d):
        return d * held.inner.scale + held.inner.offset + held.shift + listed[0].shift

    @torch.compile(fullgraph=True, isolate_recompiles=True, backend="aot_eager")
    @stx.compute
    def build(d, y):
        return _positive(scaled(d)) @ y

    d, y = tensor([2.0, 3.0]), tensor([1.0, 2.0])
    changes = [
        lambda: None,
        lambda: setattr(held, "shift", 2.0),
        lambda: setattr(held.inner, "scale", 3.0),
        lambda: setattr(held.inner, "offset", tensor(4.0)),
        lambda: setattr(listed[0], "shift", 5.0),
    ]
    for change in changes:
        change()
        torch.testing.assert_close(build(d, y), scaled(d) * y)


def test_compiled_builder_reports_its_own_error():
    @torch.compile(fullgraph=True, isolate_recompiles=True, backend="aot_eager")
    @stx.compute
    def mismatched(d, y):
        return stx.solve(stx.diag(d), y[:1])

    with pytest.raises(Exception, match="expected a vector or matrix with 2 rows") as raised:
        mismatched(tensor([2.0, 3.0]), tensor([1.0, 2.0]))
    assert "Unsupported output type" not in str(raised.value)


def test_compiled_compute_raises_at_run_time_and_leaves_later_compiles_clean():
    good, b = tensor([[4.0, 1.0], [1.0, 3.0]]), tensor([1.0, 2.0])

    @torch.compile(fullgraph=True, isolate_recompiles=True, backend="eager")
    @stx.compute(errors="raise")
    def checked(a, b):
        return stx.solve(_spd(a), b)

    torch.testing.assert_close(checked(good, b), torch.linalg.solve(good, b))
    with pytest.raises(stx.NumericalError):
        checked(torch.zeros(2, 2, dtype=torch.float64), b)

    @torch.compile(fullgraph=True, isolate_recompiles=True, backend="aot_eager")
    @stx.compute
    def unchecked(a, b):
        return stx.solve(_spd(a), b)

    torch.testing.assert_close(unchecked(good, b), torch.linalg.solve(good, b))


# Krylov methods.

_KRYLOV = {
    "CG": (stx.positive_definite,),
    "FlexibleCG": (stx.positive_definite,),
    "MINRES": (stx.hermitian,),
    "BiCGSTAB": (),
    "GMRES": (),
    "LSMR": (),
}


def _krylov(name, compiler):
    method = getattr(stx.methods, name)()

    @torch.compile(fullgraph=True, isolate_recompiles=True, backend=compiler)
    @stx.compute
    def solve(a, rhs):
        if name == "LSMR":
            return stx.lstsq(stx.dense(a), rhs, method=method)
        return stx.solve(stx.dense(a, *_KRYLOV[name]), rhs, method=method)

    return solve


def _system():
    generator = torch.Generator().manual_seed(0)
    root = torch.randn(6, 6, dtype=torch.float64, generator=generator)
    matrix = root @ root.T + 6 * torch.eye(6, dtype=torch.float64)
    return matrix, torch.randn(6, dtype=torch.float64, generator=generator)


@pytest.mark.parametrize("name", _KRYLOV)
def test_default_krylov_method_compiles_in_one_graph(name):
    a, rhs = _system()
    solution = _krylov(name, "aot_eager")(a, rhs)
    torch.testing.assert_close(solution, torch.linalg.solve(a, rhs), rtol=1e-5, atol=1e-7)


@pytest.mark.skipif(
    not (os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")),
    reason="Inductor needs a C++ compiler",
)
def test_inductor_compiles_one_krylov_plan_after_another():
    a, rhs = _system()
    expected = torch.linalg.solve(a, rhs)
    for name in ("CG", "BiCGSTAB", "GMRES"):
        solution = _krylov(name, "inductor")(a, rhs)
        torch.testing.assert_close(solution, expected, rtol=1e-5, atol=1e-7)


# Domain functions under plain torch.compile.


def _domain_case(name):
    eye = torch.eye(2, dtype=torch.float64)
    match name:
        case "nested compute" | "nested root" | "helper branch":

            def target(a):
                if name == "nested compute":
                    return stx.compute(stx.solve(stx.dense(2 * eye), a))
                if name == "nested root":
                    return stx.implicit.find_root(lambda y, b: y * y - b, torch.ones_like(a), a)
                return a * 2 if a.sum() > 0 else -a

            def solve(p):
                return stx.implicit.find_root(lambda x, a: x - target(a), torch.zeros_like(p), p)

            return solve, (tensor([4.0, 9.0], requires_grad=True),)
        case "custom jacobian":
            return (
                lambda x: stx.implicit.find_root(
                    lambda y: y - 1, x, jacobian=lambda y: stx.diag(torch.ones_like(y))
                )
            ), (tensor([2.0]),)
        case "iterative root":
            method = stx.methods.GMRES(preconditioner=None)
            return (lambda x: stx.implicit.find_root(lambda y: y - 1, x, inner_method=method)), (
                tensor([2.0]),
            )
        case "limits" | "large root":
            n = 300 if name == "large root" else 2
            limits = stx.Limits(max_dense_entries=n * n)
            return (lambda x: stx.implicit.find_root(lambda y: y - 1, x, limits=limits)), (
                torch.ones(n, dtype=torch.float64),
            )
        case "pytree":
            return (lambda x: stx.implicit.find_root(lambda y: {"x": y["x"] - 1}, {"x": x})), (
                tensor([2.0]),
            )
        case "complex root":
            return (lambda x: stx.implicit.find_root(lambda y: y - 1, x)), (
                torch.ones(2, dtype=torch.complex128),
            )
        case "bfgs":
            optimizer = stx.methods.BFGS()
            return (
                lambda x: stx.implicit.minimize(lambda y: y.square().sum(), x, method=optimizer)
            ), (tensor([2.0]),)
        case "constrained":
            constraints = (tensor([[1.0]]), tensor([1.0]))
            return (
                lambda x: stx.implicit.minimize(
                    lambda y: y.square().sum(), x, constraints=constraints
                )
            ), (tensor([2.0]),)
        case "iterative fixed point":
            method = stx.methods.GMRES(preconditioner=None)
            return (
                lambda x: stx.implicit.fixed_point(
                    lambda y: y / 2 + 0.5, x, derivative_method=method
                )
            ), (tensor([1.0]),)
        case "tensor branch":

            def piecewise(x):
                return x - 1 if x.sum() > 0 else x + 1

            return (lambda x: stx.implicit.find_root(piecewise, x)), (tensor([2.0]),)
        case "root jvp" | "root vjp":

            def solve(p):
                return stx.implicit.find_root(lambda x, a: x * x - a, torch.ones_like(p), p)

            if name == "root jvp":
                return (lambda p: torch.func.jvp(solve, (p,), (torch.ones_like(p),))), (
                    tensor([4.0]),
                )
            return (lambda p: torch.func.vjp(solve, p)[1](torch.ones_like(p))), (tensor([4.0]),)
        case "gaussian":
            gaussian = Gaussian.from_covariance(_spd(tensor([[2.0, 0.3], [0.3, 1.0]])))

            def answers(x):
                return gaussian.log_prob(x), gaussian.whiten(x), gaussian.kl_divergence(gaussian)

            return answers, (tensor([0.5, -1.0]),)
        case "gaussian built in the frame":
            return (lambda c, x: Gaussian.from_covariance(_spd(c)).log_prob(x)), (
                tensor([[2.0, 0.3], [0.3, 1.0]]),
                tensor([0.5, -1.0]),
            )
        case "state space":

            def log_likelihood(a, observations):
                times = torch.arange(3.0, dtype=torch.float64)
                states = LinearGaussianStateSpace.from_continuous(a, eye, times, eye, eye)
                return states.log_likelihood(observations)

            return log_likelihood, (-eye, torch.ones(3, 2, dtype=torch.float64))
        case "riccati":
            return (lambda a, q: stx.riccati.solve_continuous_are(a, eye, q, eye)), (-eye, eye)
        case "root":
            return (lambda x0: stx.implicit.find_root(lambda x: x**3 + x - 1, x0)), (
                torch.ones(2, dtype=torch.float64),
            )
        case "fixed point":
            return (lambda x0: stx.implicit.fixed_point(lambda x: x / 2 + 0.5, x0)), (
                torch.ones(2, dtype=torch.float64),
            )
        case "scaling":
            kernel = tensor([[1.0, 0.5], [0.5, 1.0]])
            return (lambda a, b, k: stx.scaling.matrix_scaling(a, b, kernel=stx.dense(k))), (
                tensor([0.4, 0.6]),
                tensor([0.5, 0.5]),
                kernel,
            )


_DOMAIN_CASES = [
    "nested compute",
    "nested root",
    "helper branch",
    "custom jacobian",
    "iterative root",
    "limits",
    "large root",
    "pytree",
    "complex root",
    "bfgs",
    "constrained",
    "iterative fixed point",
    "tensor branch",
    "root jvp",
    "root vjp",
    "gaussian",
    "gaussian built in the frame",
    "state space",
    "riccati",
    "root",
    "fixed point",
    "scaling",
]


def _assert_plain_compile_matches_eager(name):
    function, args = _domain_case(name)
    expected = function(*args)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual = torch.compile(function, backend="aot_eager")(*args)
    for value, reference in zip(_tensors(actual), _tensors(expected), strict=True):
        assert torch.equal(value, reference)
        if any(x.requires_grad for x in args):
            torch.testing.assert_close(
                torch.autograd.grad(value.sum(), args), torch.autograd.grad(reference.sum(), args)
            )
    messages = [str(warning.message) for warning in caught]
    assert not [m for m in messages if "structax" in m or "lru_cache" in m]


@pytest.mark.parametrize("name", _DOMAIN_CASES)
def test_domain_function_under_plain_compile_matches_eager(name):
    _assert_plain_compile_matches_eager(name)


def test_domain_functions_stay_outside_dynamo_call_after_call():
    # Dynamo stops tracing a call it has compiled too often, and then runs it.
    for name in ("gaussian", "state space", "gaussian", "riccati"):
        _assert_plain_compile_matches_eager(name)


def test_operator_built_in_a_compiled_frame_survives_a_graph_break():
    def solve(covariance, x):
        operator = _spd(covariance)
        torch._dynamo.graph_break()
        return stx.compute(stx.solve(operator, x))

    covariance, x = tensor([[2.0, 0.3], [0.3, 1.0]]), tensor([0.5, -1.0])
    # Cold backend setup can end the trace before it reaches kernel selection.
    stx.compute(stx.solve(_spd(covariance), x))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = torch.compile(solve, backend="aot_eager")
        for rhs in (x, -x):
            torch.testing.assert_close(
                compiled(covariance, rhs), torch.linalg.solve(covariance, rhs)
            )
    messages = [str(warning.message) for warning in caught]
    assert not [m for m in messages if "lru_cache" in m or "sha256" in m]


def test_canonical_dtype_of_a_tensor_traces_in_one_graph():
    @torch.compile(fullgraph=True, backend="eager")
    def widened(x):
        return x * canonical_dtype(x).itemsize

    x = torch.ones(2, dtype=torch.float32)
    torch.testing.assert_close(widened(x), 4 * x)


# Kernels and derivatives.


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf")])
def test_eigh_marks_a_nonfinite_matrix_instead_of_raising(nonfinite):
    eigh = by_name("torch").kernels["eigh"]
    good = tensor([[2.0, 1.0], [1.0, 3.0]])
    bad = tensor([[nonfinite, 1.0], [1.0, 3.0]])
    for part in eigh(bad):
        assert part.isnan().all()
    values, vectors = eigh(torch.stack([good, bad, 2 * good]))
    assert values[1].isnan().all() and vectors[1].isnan().all()
    kept = torch.stack([good, 2 * good])
    torch.testing.assert_close(values[[0, 2]], torch.linalg.eigvalsh(kept))
    torch.testing.assert_close(vectors[[0, 2]], torch.linalg.eigh(kept)[1])
    # LAPACK reads the lower triangle: an unread entry does not spoil the matrix.
    unread = good.clone()
    unread[0, 1] = nonfinite
    torch.testing.assert_close(eigh(unread)[0], torch.linalg.eigvalsh(good))
    assert not stx.results(stx.linalg.inertia(stx.dense(bad, stx.hermitian))).ok


def _model(x):
    return torch.sin(x) * x.sum()


def _energy(x):
    return (torch.sin(x) * x).sum() * x[0]


_ACTIONS = {
    "jacobian": (
        lambda x, v: stx.compute(stx.jacobian(_model, x) @ v),
        lambda x, v: torch.func.jvp(_model, (x,), (v,))[1],
    ),
    "hessian": (
        lambda x, v: stx.compute(stx.hessian(_energy, x) @ v),
        lambda x, v: torch.func.jvp(torch.func.grad(_energy), (x,), (v,))[1],
    ),
}


@pytest.mark.parametrize("pair", _ACTIONS.values(), ids=_ACTIONS)
@pytest.mark.parametrize("varied", [0, 1], ids=["point", "vector"])
def test_forward_derivative_passes_through_a_derivative_action(pair, varied):
    inputs = [tensor([0.3, -0.7, 1.1]), tensor([1.0, 2.0, -1.0])]
    direction = tensor([0.5, 0.25, -0.75])

    def derivatives(function):
        def at(value):
            return function(*(value if i == varied else x for i, x in enumerate(inputs)))

        primal, tangent = torch.func.jvp(at, (inputs[varied],), (direction,))
        return primal, tangent, torch.func.jacfwd(at)(inputs[varied])

    for value, expected in zip(*map(derivatives, pair), strict=True):
        torch.testing.assert_close(value, expected)


# Random keys of a batch.


def _samples(d, key):
    return stx.sample(_positive(d), key)


_DIAGONALS = np.array([[1.0, 2.0], [3.0, 4.0]])
_KEYS = {
    "numpy int64": ("numpy", lambda: np.array([1, 2], dtype=np.int64)),
    "numpy int32": ("numpy", lambda: np.array([1, 2], dtype=np.int32)),
    "torch int64": ("torch", lambda: torch.tensor([1, 2])),
    "torch int32": ("torch", lambda: torch.tensor([1, 2], dtype=torch.int32)),
    "jax typed": ("jax", lambda: jax.random.split(jax.random.key(0), 2)),
    "jax legacy": ("jax", lambda: jax.random.split(jax.random.PRNGKey(0), 2)),
}
_ARRAYS = {"numpy": np.asarray, "torch": torch.from_numpy, "jax": jnp.asarray}


@pytest.mark.parametrize("name, keys", _KEYS.values(), ids=_KEYS)
def test_batch_draws_from_one_key_per_lane(name, keys):
    with stx.use_backend(name):
        diagonals, keys = _ARRAYS[name](_DIAGONALS), keys()
        draws = stx.compute(stx.batch(_samples, diagonals, keys))
        assert tuple(draws.shape) == (2, 2)
        for lane, (d, key) in enumerate(zip(diagonals, keys, strict=True)):
            np.testing.assert_allclose(
                np.asarray(draws[lane]), np.asarray(stx.compute(_samples(d, key)))
            )


@pytest.mark.parametrize("name", ["numpy", "torch", "jax"])
def test_batch_rejects_keys_that_are_not_keys(name):
    with stx.use_backend(name):
        array = _ARRAYS[name]
        diagonals = array(_DIAGONALS)
        with pytest.raises(TypeError, match="key"):
            stx.compute(stx.batch(_samples, diagonals, array(np.array([1.0, 2.0]))))
        with pytest.raises(TypeError, match="A random key must be an array, got int"):
            canonical_dtype(3, key=True)
        # A query converts the seed before the array-only validation boundary.
        query = _samples(diagonals[0], 3)
        assert canonical_dtype(query.key, key=True) == "key"
        expected = by_name(name).sample_key(3, like=diagonals[0])
        np.testing.assert_array_equal(
            np.asarray(stx.compute(query)),
            np.asarray(stx.compute(_samples(diagonals[0], expected))),
        )
    if name == "jax":
        with pytest.raises(TypeError, match="A JAX key must be a typed key or a pair of uint32"):
            stx.compute(stx.batch(_samples, diagonals, jnp.array([1, 2])))


def test_nested_and_concurrent_capture_errors_stay_local():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from structax.backends import torch_capture as capture

    rendezvous = Barrier(2, timeout=20)

    def trial(message):
        assert capture._trial.get() is None
        capture._begin_trial()
        outer = capture._trial.get()
        capture._begin_trial()
        capture._trial.get().error = RuntimeError(message)
        rendezvous.wait()
        with pytest.raises(RuntimeError, match=message):
            capture._raise_failure()
        assert capture._trial.get() is outer
        capture._raise_failure()
        assert capture._trial.get() is None

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(trial, ("first", "second")))


def test_loop_capture_is_local_and_resets_on_failure():
    from concurrent.futures import ThreadPoolExecutor

    from structax.backends import torch_loops

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert not pool.submit(torch_loops._capturing.get).result()

        with pytest.raises(RuntimeError, match="loop capture failed"), torch_loops._capture_scope():
            assert torch_loops._capturing.get()
            assert not pool.submit(torch_loops._capturing.get).result()
            raise RuntimeError("loop capture failed")
        assert not torch_loops._capturing.get()


def test_selection_state_is_thread_local_nested_and_exception_safe(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from structax.backends import torch_loops

    flag = torch.tensor(True)
    yes = tensor([2.0])
    no = tensor([5.0])

    stub_torch = SimpleNamespace(
        compiler=SimpleNamespace(is_compiling=lambda: True),
        where=torch.where,
        cond=lambda pred, true_fn, false_fn: "cond",
        clone=torch.clone,
    )
    monkeypatch.setattr(torch_loops, "torch", stub_torch)

    def mode():
        result = torch_loops.conditional(flag, lambda: yes, lambda: no)
        if isinstance(result, str):
            return result
        torch.testing.assert_close(result, yes)
        return "where"

    entered_first = Barrier(2, timeout=20)
    entered_second = Barrier(2, timeout=20)
    exited_second = Barrier(2, timeout=20)
    barriers = (entered_first, entered_second, exited_second)

    def abort_all():
        for barrier in barriers:
            barrier.abort()

    def first_thread():
        try:
            assert mode() == "cond"

            def outer():
                assert mode() == "where"
                entered_first.wait()

                def inner():
                    assert mode() == "where"
                    entered_second.wait()
                    exited_second.wait()
                    assert mode() == "where"
                    raise RuntimeError("inner selection failed")

                with pytest.raises(RuntimeError, match="inner selection failed"):
                    torch_loops.with_selection(inner)
                # Outer selection remains active after inner failure and sibling thread exit.
                assert mode() == "where"
                return "done"

            assert torch_loops.with_selection(outer) == "done"
            assert mode() == "cond"
        except BaseException:
            abort_all()
            raise

    def second_thread():
        try:
            assert mode() == "cond"
            entered_first.wait()
            # First thread's active selection must not leak to this thread.
            assert mode() == "cond"

            def inner():
                assert mode() == "where"
                entered_second.wait()
                return "ok"

            assert torch_loops.with_selection(inner) == "ok"
            assert mode() == "cond"
            exited_second.wait()
            assert mode() == "cond"
        except BaseException:
            abort_all()
            raise

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(first_thread)
        second = pool.submit(second_thread)
        first.result()
        second.result()
    assert mode() == "cond"


_SELECTION_COMPILERS = ["eager", "aot_eager"] + (
    ["inductor"]
    if (os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++"))
    else []
)


@pytest.mark.parametrize("compiler", _SELECTION_COMPILERS)
@pytest.mark.parametrize("choose_true", [True, False], ids=["true_branch", "false_branch"])
def test_compiled_selection_preserves_ordinary_dual_and_jvp_parity(compiler, choose_true):
    from concurrent.futures import ThreadPoolExecutor

    from structax.backends import torch_loops

    def value(x, flag):
        return torch_loops.conditional(flag, lambda: 2.0 * x, lambda: 5.0 * x)

    def jvp(arguments, directions, _result):
        _, flag = arguments
        dx, _ = directions
        return torch_loops.conditional(flag, lambda: 2.0 * dx, lambda: 5.0 * dx)

    def vjp(arguments, _result, cotangent):
        _, flag = arguments
        return (
            torch_loops.conditional(flag, lambda: 2.0 * cotangent, lambda: 5.0 * cotangent),
            None,
        )

    implicit = by_name("torch").implicit(value, jvp=jvp, vjp=vjp)
    flag = torch.tensor(choose_true)
    x = tensor([1.5, -2.5])
    dx = tensor([0.5, 3.0])
    scale = 2.0 if choose_true else 5.0

    def apply(v):
        return implicit(v, flag)

    def jvp_call(v, dv):
        return torch.func.jvp(apply, (v,), (dv,))

    def dual_call(v, dv):
        with torch.autograd.forward_ad.dual_level():
            out = apply(torch.autograd.forward_ad.make_dual(v, dv))
            return torch.autograd.forward_ad.unpack_dual(out)

    compiled_ordinary = torch.compile(
        apply, backend=compiler, fullgraph=True, isolate_recompiles=True
    )
    compiled_jvp = torch.compile(
        jvp_call, backend=compiler, fullgraph=True, isolate_recompiles=True
    )
    compiled_dual = torch.compile(
        dual_call, backend=compiler, fullgraph=True, isolate_recompiles=True
    )

    torch.testing.assert_close(compiled_ordinary(x), scale * x)
    primal, tangent = compiled_jvp(x, dx)
    torch.testing.assert_close(primal, scale * x)
    torch.testing.assert_close(tangent, scale * dx)
    dual_primal, dual_tangent = compiled_dual(x, dx)
    torch.testing.assert_close(dual_primal, scale * x)
    torch.testing.assert_close(dual_tangent, scale * dx)

    with torch.compiler.set_stance("fail_on_recompile"), ThreadPoolExecutor(1) as pool:
        worker_primal, worker_tangent = pool.submit(compiled_jvp, 2 * x, 2 * dx).result()
        torch.testing.assert_close(worker_primal, 2 * scale * x)
        torch.testing.assert_close(worker_tangent, 2 * scale * dx)
        assert not pool.submit(lambda: torch_loops._selection.active).result()
    assert not torch_loops._selection.active


@stx.compute
def _offset_product(d, config):
    return stx.diag(config.scale * d + config.offset) @ d


@pytest.mark.parametrize("compiler", ["eager", "aot_eager"])
def test_each_compilation_owns_its_opaque_inputs(compiler):
    import gc
    import weakref

    @dataclass(frozen=True)
    class Argument:
        offset: torch.Tensor
        scale: float

    compiled = torch.compile(
        _offset_product, fullgraph=True, isolate_recompiles=True, backend=compiler
    )
    d = tensor([2.0, 3.0])
    for scale in (2.0, 3.0, 2.0):
        value = Argument(tensor([1.0, -1.0], requires_grad=True), scale)
        ref = weakref.ref(value)
        storage = weakref.ref(value.offset)
        result = compiled(d, value)
        torch.testing.assert_close(result, (scale * d + value.offset) * d)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), value.offset)[0], d)
        del result, value
        gc.collect()
        assert ref() is None
        assert storage() is None
    torch.testing.assert_close(compiled(d, Argument(d, 1.0)), 2 * d**2)


@pytest.mark.parametrize("compiler", ["eager", "aot_eager"])
def test_compiled_builder_reads_changed_fields_inside_plain_records(compiler):
    class Settings:
        def __init__(self, **kwargs):
            vars(self).update(kwargs)

    @dataclass(frozen=True, slots=True)
    class Input:
        settings: Settings

    @stx.compute
    def product(d, *, arg):
        options = arg.settings.inner
        return stx.diag(d * options.scale + options.bias) @ d

    compiled = torch.compile(product, fullgraph=True, isolate_recompiles=True, backend=compiler)
    d = tensor([2.0, 3.0])
    inner = Settings(scale=1.0, bias=tensor([2.0, 5.0]))
    arg = Input(Settings(inner=inner))
    for scale, shift in ((1.0, 0.0), (3.0, 0.0), (3.0, 2.0)):
        inner.scale = scale
        inner.bias = tensor([2.0 + shift, 5.0 + shift], requires_grad=True)
        actual = compiled(d, arg=arg)
        torch.testing.assert_close(actual, (d * scale + inner.bias) * d)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), inner.bias)[0], d)


def test_compiled_builder_rejects_untracked_or_cyclic_state_before_execution():
    class Opaque:
        __slots__ = ("scale",)

    @stx.compute
    def product(d, settings):
        return stx.diag(d * settings.scale) @ d

    compiled = torch.compile(product, fullgraph=True, isolate_recompiles=True, backend="eager")
    d = tensor([2.0, 3.0])
    opaque = Opaque()
    opaque.scale = 2.0
    with pytest.raises(Exception, match="Cannot capture .*Opaque.*registered PyTree"):
        compiled(d, opaque)
    cyclic = SimpleNamespace(scale=3.0)
    cyclic.other = cyclic
    with pytest.raises(Exception, match="Cyclic inputs"):
        compiled(d, cyclic)
    torch.testing.assert_close(compiled(d, SimpleNamespace(scale=4.0)), 4.0 * d**2)


def test_parallel_compilation_of_one_builder_keeps_inputs_separate():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    @stx.compute
    def product(d, config):
        return stx.diag(_configured(d, config)) @ d

    rendezvous = Barrier(2, timeout=20)

    def trial(compiler, shift):
        run = torch.compile(product, backend=compiler, fullgraph=True, isolate_recompiles=True)
        d = tensor([2.0, 3.0])
        rendezvous.wait()
        for offset in (shift, shift + 1, shift):
            torch.testing.assert_close(run(d, _Config(offset)), (d + offset) * d)

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(trial, "aot_eager", 1.0)
        second = pool.submit(trial, "eager", -1.0)
        first.result()
        second.result()


@pytest.mark.parametrize("compiler", ["aot_eager", "eager"])
def test_compiled_builder_reads_device_dtype_and_post_init_tensors(compiler):
    @dataclass
    class Config:
        bias: torch.Tensor

        def __post_init__(self):
            self.shift = 2 * self.bias

    device = torch.device("cpu")
    dtype = torch.float64

    @stx.compute
    def scale(d, config):
        values = d.to(dtype=dtype, device=device)
        return stx.diag(values + config.shift) @ values

    run = torch.compile(scale, backend=compiler, fullgraph=True, isolate_recompiles=True)
    d = torch.tensor([2.0, 3.0])
    for dtype in (torch.float64, torch.float32, torch.float64):
        bias = torch.tensor([1.0, -2.0], dtype=dtype, requires_grad=True)
        config = Config(bias)
        actual = run(d, config)
        torch.testing.assert_close(actual, (d.to(dtype) + 2 * bias) * d)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), bias)[0], 2 * d.to(dtype))


@pytest.mark.parametrize("compiler", ["eager", "aot_eager"])
def test_compiled_builder_tracks_operator_literals_and_shared_storage(compiler):
    @stx.compute
    def product(operator, vector):
        return operator @ vector

    run = torch.compile(product, fullgraph=True, isolate_recompiles=True, backend=compiler)
    d = tensor([2.0, 3.0], requires_grad=True)
    y = tensor([1.0, -2.0])
    for weight in (2.0, 3.0, 2.0):
        scaled = stx.diag(d, stx.positive_definite) * weight
        actual = run(scaled, y)
        torch.testing.assert_close(actual, weight * d * y)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), d)[0], weight * y)
    square = stx.diag(d) @ stx.diag(d)
    actual = run(square, y)
    torch.testing.assert_close(actual, d**2 * y)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), d)[0], 2 * d * y)


@pytest.mark.parametrize("compiler", ["eager", "aot_eager"])
def test_one_compiled_caller_switches_plans_with_the_same_signature(compiler):
    @torch.compile(backend=compiler, fullgraph=True)
    def evaluate(plan, x, b):
        answers, _ = plan._call(x, b)
        return answers[0][0]

    x = tensor([[4.0, 1.0], [1.0, 3.0]], requires_grad=True)
    b = tensor([1.0, 2.0])
    apply = stx.plan(_spd(x) @ b)
    solve = stx.plan(stx.solve(_spd(x), b))
    for selected, expected in ((apply, x @ b), (solve, torch.linalg.solve(x, b)), (apply, x @ b)):
        actual = evaluate(selected, x, b)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0]
        )


def test_independent_plan_compilation_budgets_are_enforced():
    # A single allowed specialization per plan suffices even for different
    # programs with identical array signatures. No global cache reset is needed.
    a = tensor([[3.0, 1.0], [1.0, 4.0]])
    b = tensor([2.0, 5.0])
    queries = [_spd(a) @ b, stx.solve(_spd(a), b)]
    runs = [
        stx.plan(q).compile(backend="eager", fullgraph=True, recompile_limit=1) for q in queries
    ]
    for run, query, expected in zip(runs, queries, [a @ b, torch.linalg.solve(a, b)], strict=True):
        torch.testing.assert_close(run(query), expected)


@pytest.mark.parametrize("compiler", ["eager", "aot_eager"])
def test_compiled_joint_builder_reads_current_defaults(compiler):
    initial = tensor([1, 2, 3])

    @stx.compute(optimize="joint", argnums=1)
    def scale(b, *, d=initial):
        return stx.diag(d) @ b

    x = tensor([1, -2, 3])
    compiled = torch.compile(scale, backend=compiler, fullgraph=True, isolate_recompiles=True)
    torch.testing.assert_close(compiled(x), initial * x)
    replacement = tensor([10, 20, 30])
    scale.build_queries.__kwdefaults__["d"] = replacement
    torch.testing.assert_close(compiled(x), replacement * x)
    torch.testing.assert_close(compiled(x, d=initial), initial * x)


def test_argnums_excludes_the_bound_receiver_in_eager_and_compiled_calls():
    class Model:
        def __init__(self):
            self.shift = 2.0

        @stx.compute(optimize="joint", argnums=0)
        def solve(self, theta, rhs):
            return stx.solve(stx.diag(torch.exp(theta) + self.shift), rhs)

    model = Model()
    theta, rhs = tensor([0.1, 0.2]), tensor([3, 4])
    target = model.solve.plan(theta, rhs).objective
    assert target.names == ("theta", "rhs")
    assert target.selected == (0,)
    compiled = torch.compile(
        model.solve, backend="aot_eager", fullgraph=True, isolate_recompiles=True
    )
    torch.testing.assert_close(compiled(theta, rhs), rhs / (torch.exp(theta) + model.shift))


class _CallableDiagonal:
    def __init__(self, weight):
        self.weight = weight

    @stx.compute(optimize="joint", argnums=0)
    def __call__(self, x):
        return stx.diag(self.weight * x) @ x


class _OverreachingDiagonal(_CallableDiagonal):
    @stx.compute(optimize="joint", argnums=1)
    def __call__(self, x):
        return stx.diag(self.weight * x) @ x


class _ForwardingDiagonal(_CallableDiagonal):
    def __call__(self, x):
        return self.apply(x)

    @stx.compute(optimize="joint", argnums=0)
    def apply(self, x):
        return stx.diag(self.weight * x) @ x


class _HookedDiagonal(Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(tensor([1.0, 1.0]))

    @stx.compute(optimize="joint", argnums=0)
    def forward(self, x):
        return stx.diag(self.weight * x) @ x


def _fullgraph(function):
    return torch.compile(function, fullgraph=True, isolate_recompiles=True, backend="aot_eager")


def _check_diagonal_call(run, model, transform=lambda x: x, scale=1.0):
    """Values, both gradients and in-place receiver updates, with no recompilation."""
    x = tensor([2.0, 3.0], requires_grad=True)
    value = run(x)
    torch.testing.assert_close(value, scale * model.weight * transform(x) ** 2)
    x_grad, weight_grad = torch.autograd.grad(value.sum(), (x, model.weight))
    torch.testing.assert_close(x_grad, scale * 2 * model.weight * transform(x))
    torch.testing.assert_close(weight_grad, scale * transform(x).detach() ** 2)
    with torch.compiler.set_stance("fail_on_recompile"):
        with torch.no_grad():
            model.weight.mul_(3)
        torch.testing.assert_close(run(x), scale * model.weight * transform(x) ** 2)
        with torch.no_grad():
            model.weight.div_(3)
        torch.testing.assert_close(run(2 * x), scale * model.weight * transform(2 * x) ** 2)


def test_compute_call_compiles_through_the_instance_and_the_class():
    model = _CallableDiagonal(tensor([1.0, 1.0], requires_grad=True))
    state = dict(vars(model))
    entries = {
        "instance": lambda x: model.__call__(x),
        "class": lambda x: _CallableDiagonal.__call__(model, x),
        "bound": model.__call__,
    }
    for run in entries.values():
        _check_diagonal_call(_fullgraph(run), model)
    assert model.__call__.plan(tensor([2.0, 3.0])).objective.names == ("x",)
    with pytest.raises(Exception, match="argnums index 1 is outside the bound signature"):
        _fullgraph(_OverreachingDiagonal(model.weight).__call__)(tensor([2.0, 3.0]))
    assert vars(model) == state


def test_implicit_compute_call_breaks_a_full_graph_until_dynamo_binds_descriptors():
    # Dynamo inlines `model(x)` only when `type(model).__call__` is a Python function.
    # A compiled `model.__call__(x)` captures the same boundary in one graph.
    model = _CallableDiagonal(tensor([1.0, 1.0], requires_grad=True))
    with pytest.raises(torch._dynamo.exc.Unsupported, match="no traceable __call__"):
        _fullgraph(lambda x: model(x))(tensor([2.0, 3.0]))
    implicit = torch.compile(lambda x: model(x), isolate_recompiles=True, backend="aot_eager")
    x = tensor([2.0, 3.0], requires_grad=True)
    value = implicit(x)
    torch.testing.assert_close(value, x * x)
    torch.testing.assert_close(torch.autograd.grad(value.sum(), x)[0], 2 * x)
    # A plain `__call__` that calls the decorated method compiles in one graph.
    forwarding = _ForwardingDiagonal(model.weight)
    _check_diagonal_call(_fullgraph(lambda x: forwarding(x)), forwarding)


class _Inspecting(Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.fast = model.__call__.with_options(verify_residuals=False)

    def forward(self, x):
        call = self.model.__call__
        names = ("plan", "explain", "results", "cost", "diagram", "program", "with_options")
        assert all(callable(getattr(call, name)) for name in names)
        assert (call.verify_residuals, self.fast.verify_residuals) == (True, False)
        return (
            call.with_options(verify_residuals=True)(x),
            self.fast(x),
            self.fast.with_options(verify_residuals=True)(x),
        )


def test_bound_compute_call_keeps_its_inspection_api_under_capture():
    # Inside the captured frame the bound callable still has its inspection
    # attributes. Only calls that create nothing during capture work there: the
    # variant is bound before compiling, and switching back reaches the existing one.
    model = _CallableDiagonal(tensor([1.0, 1.0], requires_grad=True))
    x = tensor([2.0, 3.0], requires_grad=True)
    for value in _fullgraph(_Inspecting(model))(x):
        torch.testing.assert_close(value, x * x)
        torch.testing.assert_close(torch.autograd.grad(value.sum(), x, retain_graph=True)[0], 2 * x)


def test_compute_forward_compiles_with_module_hooks():
    model = _HookedDiagonal()
    shifted = model.register_forward_pre_hook(lambda module, args: (args[0] + 1,))
    doubled = model.register_forward_hook(lambda module, args, output: 2 * output)
    _check_diagonal_call(_fullgraph(model), model, transform=lambda x: x + 1, scale=2.0)
    shifted.remove()
    doubled.remove()
    for run in (model, model.forward, lambda x: _HookedDiagonal.forward(model, x)):
        _check_diagonal_call(_fullgraph(run), model)
    assert not any("structax" in name for name in vars(model))


@pytest.mark.parametrize("name", ["tensor branch", "custom jacobian", "pytree"])
def test_fullgraph_rejects_eager_implicit_options(name):
    function, args = _domain_case(name)
    run = torch.compile(function, backend="eager", fullgraph=True)
    if name == "tensor branch":
        with pytest.raises(torch._dynamo.exc.Unsupported, match="Data-dependent branching"):
            run(*args)
    else:
        with pytest.raises(torch._dynamo.exc.Unsupported, match="outside_compiler"):
            run(*args)
