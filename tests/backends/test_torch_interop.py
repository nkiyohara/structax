"""PyTorch modules as Structax parameter spaces and operators."""

import gc
import threading
import weakref

import numpy as np
import pytest

import structax as stx

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

sxt = pytest.importorskip("structax.interop.torch")


def tensor(values, *, dtype=torch.float64, **kwargs):
    return torch.tensor(values, dtype=dtype, **kwargs)


@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state:UserWarning")
@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
@pytest.mark.parametrize("static_pattern", [False, True])
@pytest.mark.parametrize("complex_values", [False, True])
def test_sparse_import_actions_solves_round_trips_and_gradients(
    layout, static_pattern, complex_values
):
    from structax.interop.scipy import to_scipy_sparse

    dtype = torch.complex128 if complex_values else torch.float64
    off = 1j if complex_values else 1.0
    matrix = tensor(
        [[4, off, 0], [complex(off).conjugate() if complex_values else off, 4, 1], [0, 1, 3]],
        dtype=dtype,
    )
    source = getattr(matrix, f"to_sparse_{layout}")() if layout != "coo" else matrix.to_sparse()
    source.requires_grad_(True)
    operator = sxt.from_torch_sparse(source, stx.positive_definite, static_pattern=static_pattern)
    assert operator.values.device == source.device and operator.values.dtype == dtype
    assert stx.positive_definite in operator.properties
    rhs = tensor([1, 2, -1], dtype=dtype)
    product = stx.results(operator @ rhs, limits=stx.Limits(max_dense_entries=0))
    torch.testing.assert_close(product.unwrap(), matrix @ rhs)
    method = None if static_pattern else stx.methods.CG(preconditioner=None, rtol=1e-12)
    answer = stx.results(
        stx.solve(operator, rhs, method=method), limits=stx.Limits(max_dense_entries=0)
    )
    torch.testing.assert_close(answer.unwrap(), torch.linalg.solve(matrix, rhs))
    np.testing.assert_array_equal(
        to_scipy_sparse(operator.H).toarray(), matrix.mH.resolve_conj().numpy()
    )
    gradient = torch.autograd.grad(answer.value.real.sum(), source)[0].to_dense()
    dense = matrix.clone().requires_grad_(True)
    expected = torch.autograd.grad(torch.linalg.solve(dense, rhs).real.sum(), dense)[0]
    torch.testing.assert_close(gradient, expected * (matrix != 0))


@pytest.mark.parametrize("static_pattern", [False, True])
def test_sparse_duplicate_entries_keep_gradients(static_pattern):
    values = tensor([1, 2, 4], requires_grad=True)
    source = torch.sparse_coo_tensor(
        torch.tensor([[0, 0, 1], [0, 0, 1]]), values, (2, 2), check_invariants=True
    )
    operator = sxt.from_torch_sparse(source, static_pattern=static_pattern)
    result = stx.results(operator @ tensor([2, 3]), limits=stx.Limits(max_dense_entries=0))
    torch.testing.assert_close(result.unwrap(), tensor([6, 12]))
    gradient = torch.autograd.grad(result.value.sum(), values)[0]
    torch.testing.assert_close(gradient, tensor([2, 2, 3]))


@pytest.mark.parametrize("static_pattern", [False, True])
def test_sparse_integer_duplicates_are_not_coalesced_before_promotion(static_pattern):
    values = torch.tensor([100, 100], dtype=torch.int8)
    source = torch.sparse_coo_tensor(
        torch.tensor([[0, 0], [0, 0]]), values, (1, 1), check_invariants=True
    )
    operator = sxt.from_torch_sparse(source, static_pattern=static_pattern)
    torch.testing.assert_close(operator.values, values)
    torch.testing.assert_close(stx.compute(operator @ tensor([1]), errors="raise"), tensor([200]))


@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state:UserWarning")
@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize("static_pattern", [False, True])
def test_sparse_compressed_duplicates_and_empty_inputs(layout, static_pattern):
    constructor = getattr(torch, f"sparse_{layout}_tensor")
    source = constructor(
        torch.tensor([0, 2, 3]),
        torch.tensor([0, 0, 1]),
        tensor([1, 2, 4]),
        (2, 2),
        check_invariants=False,
    )
    operator = sxt.from_torch_sparse(source, static_pattern=static_pattern)
    torch.testing.assert_close(
        stx.compute(operator @ tensor([2, 3]), errors="raise"), tensor([6, 12])
    )
    source = getattr(torch.zeros((2, 3), dtype=torch.float64), f"to_sparse_{layout}")()
    operator = sxt.from_torch_sparse(source, static_pattern=static_pattern)
    assert operator.shape == (2, 3)
    assert operator.values.numel() == 0
    torch.testing.assert_close(
        stx.compute(operator @ tensor([1, 2, 3]), errors="raise"), tensor([0, 0])
    )


def test_sparse_import_rejects_dense_nonmatrix_and_hybrid_tensors():
    with pytest.raises(TypeError, match="COO, CSR or CSC"):
        sxt.from_torch_sparse(torch.eye(2))
    with pytest.raises(TypeError, match="COO, CSR or CSC"):
        sxt.from_torch_sparse(np.eye(2))
    for source in (torch.ones(3).to_sparse(), torch.ones((2, 2)).to_sparse(1)):
        with pytest.raises(ValueError, match="two-dimensional scalar"):
            sxt.from_torch_sparse(source)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("static_pattern", [False, True])
def test_sparse_import_keeps_cuda_storage(static_pattern):
    source = torch.eye(3, dtype=torch.float64, device="cuda").to_sparse()
    operator = sxt.from_torch_sparse(source, static_pattern=static_pattern)
    assert operator.values.device == source.device
    if not static_pattern:
        assert operator.rows.device == operator.cols.device == source.device
    rhs = torch.ones(3, dtype=torch.float64, device="cuda")
    torch.testing.assert_close(stx.compute(operator @ rhs, errors="raise"), rhs)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(tensor([0.2, -0.3]))
        self.tied = self.weight
        self.bias = torch.nn.Parameter(tensor(0.1), requires_grad=False)
        self.register_buffer("scale", tensor(1.5))
        self.register_buffer("calls", tensor(0, dtype=torch.int64))

    def forward(self, x):
        self.calls.add_(1)
        return self.scale * (x @ (self.weight + self.tied) + self.bias).tanh()


def residual(model, data):
    return model(data["x"]) - data["target"]


def test_gauss_newton_solve_and_gradient_with_tied_weights():
    model = Model()
    params = sxt.module_coordinates(model)
    x = tensor([[0.5, 1.0], [-1.0, 0.5], [0.3, 0.1]], requires_grad=True)
    target = tensor([0.3, -0.2, 0.7])
    g = tensor([1.0, -2.0])
    data = {"x": x, "target": target}
    jac = params.jacobian(residual, data)
    jac_dense = torch.func.jacfwd(lambda w: model.scale * (2 * x @ w + model.bias).tanh() - target)(
        model.weight
    )
    assert jac.shape == (3, 2)
    pred, adjoint, diag = stx.results((jac @ g, jac.H @ target, stx.diagonal(jac)))
    assert pred.ok and adjoint.ok and diag.ok
    torch.testing.assert_close(pred.value, jac_dense @ g)
    torch.testing.assert_close(adjoint.value, jac_dense.mH @ target)
    torch.testing.assert_close(diag.value, jac_dense.diag())

    precision = jac.H @ jac + stx.identity(params.size)
    method = stx.methods.CG(preconditioner=None, rtol=1e-12)
    solve = stx.results(
        stx.solve(precision, g, method=method), limits=stx.Limits(max_dense_entries=0)
    )
    expected = torch.linalg.solve(jac_dense.mH @ jac_dense + torch.eye(2, dtype=g.dtype), g)
    assert solve.ok
    torch.testing.assert_close(solve.value, expected)
    actual_grads = torch.autograd.grad(g @ solve.value, (model.weight, x))
    expected_grads = torch.autograd.grad(g @ expected, (model.weight, x))
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected)

    assert model.weight is model.tied
    assert model.calls.item() == 0
    torch.testing.assert_close(model.bias, tensor(0.1))
    torch.testing.assert_close(model.scale, tensor(1.5))
    torch.testing.assert_close(params.vector, params.ravel(model))
    assert set(params.unravel(g)) == {"weight"}


def quadratic(model, x, scale):
    return scale * (model(x).square().sum() + model.weight.square().sum()) / 2


def test_hessian_solve_diagonal_and_gradients():
    model = torch.nn.Linear(2, 1, dtype=torch.float64)
    model.bias.requires_grad_(False)
    params = sxt.module_coordinates(model)
    x = tensor([[0.5, 1.0], [-1.0, 0.5], [0.3, 0.1]])
    scale = tensor(1.5, requires_grad=True)
    rhs = tensor([1.0, -2.0])
    hess = params.hessian(quadratic, x, scale)
    assert stx.hermitian in hess.properties
    hess = stx.assume(hess, stx.positive_definite)
    dense = scale * (x.mT @ x + torch.eye(2, dtype=x.dtype))
    direct, diag = stx.results((stx.solve(hess, rhs), stx.diagonal(hess)))
    method = stx.methods.GMRES(preconditioner=None, rtol=1e-12, restart=2)
    iterative = stx.results(
        stx.solve(hess, rhs, method=method), limits=stx.Limits(max_dense_entries=0)
    )
    assert direct.ok and iterative.ok and diag.ok
    expected = torch.linalg.solve(dense, rhs)
    torch.testing.assert_close(direct.value, expected)
    torch.testing.assert_close(iterative.value, expected)
    torch.testing.assert_close(diag.value, dense.diag())
    actual = torch.autograd.grad(iterative.value.sum(), scale)[0]
    expected = torch.autograd.grad(expected.sum(), scale)[0]
    torch.testing.assert_close(actual, expected)


def test_spaces_ravel_updates_and_select_parameters():
    model = Model()
    params = sxt.module_coordinates(model, lambda p: p.ndim == 0)
    assert params.size == 1
    torch.testing.assert_close(params.vector, model.bias.reshape(1))
    update = params.unravel(tensor([-1]))
    assert set(update) == {"bias"}
    torch.testing.assert_close(update["bias"], tensor(-1.0))
    torch.testing.assert_close(params.ravel(update), tensor([-1.0]))
    with pytest.raises(ValueError, match="names, shapes and dtypes"):
        params.ravel({"bias": tensor([-1.0])})
    with pytest.raises(ValueError, match="parameter vector of shape"):
        params.unravel(tensor(-1.0))

    empty = sxt.module_coordinates(model, lambda p: False)
    assert empty.size == 0
    assert empty.unravel(empty.ravel({})) == {}


class LockedScale(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(tensor([2, 3]))
        self.lock = threading.Lock()

    def forward(self, x):
        with self.lock:
            return (1 if self.training else 3) * self.weight * x


def test_resource_copies_capture_third_party_modules_without_copy_hooks():
    model = LockedScale()
    model.eval()
    x = tensor([1, 2])
    old = weakref.ref(model)
    params = sxt.module_coordinates(model, resource_copies=[(model.lock, threading.Lock())])
    operator = sxt.linear(model, x, resource_copies=[(model.lock, threading.Lock())])
    with pytest.raises(ValueError, match="independent copies"):
        sxt.module_coordinates(model, resource_copies=[(model.lock, model.lock)])
    model.train()
    jac = params.jacobian(lambda m, v: m(v), x)
    hess = params.hessian(lambda m, v: m(v).square().sum() / 2, x)
    del model
    gc.collect()
    assert old() is None
    value, jvp, hvp = stx.results((operator @ x, jac @ x, hess @ x))
    torch.testing.assert_close(value.unwrap(), 3 * params.vector * x)
    torch.testing.assert_close(jvp.unwrap(), 3 * x.square())
    torch.testing.assert_close(hvp.unwrap(), 9 * x.pow(3))


def test_uncopyable_configuration_allows_parameter_coordinates():
    model = LockedScale()
    source = weakref.ref(model)
    params = sxt.module_coordinates(model)
    assert params.size == 2
    torch.testing.assert_close(params.vector, params.ravel(model))
    direction = tensor([4, -5])
    update = params.unravel(direction)
    torch.testing.assert_close(update["weight"], direction)
    torch.testing.assert_close(params.ravel(update), direction)
    message = "Cannot copy LockedScale.*__deepcopy__"
    with pytest.raises(TypeError, match=message):
        sxt.linear(model, direction)
    del model
    gc.collect()
    assert source() is None
    with pytest.raises(TypeError, match=message):
        params.jacobian(lambda m: m.weight)
    with pytest.raises(TypeError, match=message):
        params.hessian(lambda m: m.weight.square().sum())


@pytest.mark.parametrize("error_type", [MemoryError, RecursionError])
def test_snapshot_resource_errors_propagate(error_type):
    class Exhausted(torch.nn.Module):
        def __deepcopy__(self, memo):
            raise error_type("out of resources")

    with pytest.raises(error_type, match="out of resources"):
        sxt.module_coordinates(Exhausted())


@pytest.mark.parametrize("slots", [(), ("lock",)])
def test_module_copy_hooks_capture_configuration_for_operators(slots):
    class CopyableScale(LockedScale):
        __slots__ = slots

        def __getstate__(self):
            state = super().__getstate__()
            state.pop("lock", None)
            return state

        def __setstate__(self, state):
            super().__setstate__(state)
            self.lock = threading.Lock()

    model = CopyableScale()
    x = tensor([1, 2])
    params, operator = sxt.module_coordinates(model), sxt.linear(model, x)
    model.eval()
    jac = params.jacobian(lambda m, v: m(v), x)
    hess = params.hessian(lambda m, v: m(v).square().sum() / 2, x)
    product, jvp, hvp = stx.results((operator @ x, jac @ x, hess @ x))
    assert product.ok and jvp.ok and hvp.ok
    torch.testing.assert_close(product.value, model.weight * x)
    torch.testing.assert_close(jvp.value, x.square())
    torch.testing.assert_close(hvp.value, x.pow(3))


def test_plan_reuse_reads_the_copied_module_configuration():
    scales = iter((2, 3, 2))

    class Scale(torch.nn.Module):
        scale = 1

        def __setstate__(self, state):
            super().__setstate__(state)
            self.scale = next(scales)

        def forward(self, x):
            return self.scale * x

    model, x = Scale(), tensor([1, 2])
    first, changed, repeated = (sxt.linear(model, x) @ x for _ in range(3))
    plan = stx.plan(first)
    assert stx.plan(changed) is not plan
    assert stx.plan(repeated) is plan
    torch.testing.assert_close(stx.compute(first), 2 * x)
    torch.testing.assert_close(stx.compute(changed), 3 * x)


def test_a_copy_hook_can_rebuild_a_child_but_must_capture_its_configuration():
    class Scale(torch.nn.Module):
        __slots__ = ("scale",)

        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def forward(self, x):
            return self.scale * x

    class Layers(torch.nn.Sequential):
        def __deepcopy__(self, memo):
            return Layers(Scale(self[0].scale))

    class SharesChild(Layers):
        def __deepcopy__(self, memo):
            return Layers(self[0])

    model = Layers(Scale(2))
    x = torch.ones(2)
    operator = sxt.linear(model, x)
    model[0].scale = 3
    torch.testing.assert_close(stx.compute(operator @ x, errors="raise"), 2 * x)
    with pytest.raises(TypeError, match="live source module"):
        sxt.linear(SharesChild(model[0]), x)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_linear_layer_action_adjoint_and_weight_gradient(dtype):
    model = torch.nn.Linear(3, 2, bias=False, dtype=dtype)
    x, y = tensor([1.0, -2.0, 0.7], dtype=dtype), tensor([0.5, 3.0], dtype=dtype)
    if dtype.is_complex:
        x, y = (1 + 1j) * x, (1 - 2j) * y
    operator = sxt.linear(model, x)
    product, adjoint = stx.results(
        (operator @ x, operator.H @ y), limits=stx.Limits(max_dense_entries=0)
    )
    assert product.ok and adjoint.ok
    torch.testing.assert_close(product.value, model(x))
    torch.testing.assert_close(adjoint.value, model.weight.mH @ y)
    actual = torch.autograd.grad(torch.vdot(y, product.value).real, model.weight)[0]
    torch.testing.assert_close(actual, torch.outer(y, x.conj()))


def test_linear_pytree_and_parameterless_module():
    class Double(torch.nn.Module):
        def forward(self, x):
            return {"a": 2 * x["a"], "b": 2 * x["b"]}

    operator = sxt.linear(Double(), {"a": tensor([1, 2]), "b": tensor(3)})
    vector = tensor([1 + 2j, 2, 3 - 1j], dtype=torch.complex128)
    product, diagonal = stx.results((operator.H @ vector, stx.diagonal(operator)))
    assert product.ok and diagonal.ok
    torch.testing.assert_close(product.value, 2 * vector)
    torch.testing.assert_close(diagonal.value, tensor([2, 2, 2]))


def test_linear_reuses_the_plan_and_releases_module_state():
    model = torch.nn.Linear(2, 2, bias=False)
    rhs = torch.ones(2)
    first = sxt.linear(model, rhs) @ rhs
    planned = stx.plan(first)
    assert stx.plan(sxt.linear(model, rhs) @ rhs) is planned

    original_weight = weakref.ref(model.weight)
    model.weight = torch.nn.Parameter(torch.eye(2))
    second = sxt.linear(model, rhs) @ rhs
    assert stx.plan(second) is planned

    module = weakref.ref(model)
    replacement_weight = weakref.ref(model.weight)
    del model, first
    gc.collect()
    assert module() is None and original_weight() is None
    answer = planned.results(second)
    assert answer.ok
    torch.testing.assert_close(answer.value, rhs)
    del second, answer
    gc.collect()
    assert replacement_weight() is None


def test_differential_plan_reuses_structure_for_new_values():
    model = Model()
    x = tensor([[0.5, 1.0], [-1.0, 0.5], [0.3, 0.1]])
    target = tensor([0.3, -0.2, 0.7])
    rhs = tensor([1.0, -2.0])
    first = sxt.module_coordinates(model).jacobian(residual, {"x": x, "target": target}) @ rhs
    second = sxt.module_coordinates(model).jacobian(residual, {"x": 2 * x, "target": target}) @ rhs
    assert stx.plan(first) is stx.plan(second)
    assert not torch.equal(stx.compute(first), stx.compute(second))


def test_differential_accepts_unhashable_static_arguments():
    def select(model, x, indices):
        return model(x)[indices.tolist()]

    params = sxt.module_coordinates(Model())
    x = tensor([[0.5, 1.0], [-1.0, 0.5], [0.3, 0.1]])
    rhs = tensor([1.0, -2.0])
    jac = params.jacobian(select, x, np.array([0, 1]))
    reverse = params.jacobian(select, x, np.array([1, 0]))
    first, second = stx.results((jac @ rhs, reverse @ rhs))
    assert first.ok and second.ok
    torch.testing.assert_close(first.value, second.value.flip((0,)))


def test_linear_captures_configuration_independently_of_the_source_lifetime():
    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scales = [2, 3]

        def forward(self, x):
            return self.scales[0 if self.training else 1] * x

    source = torch.nn.Sequential(Scale())
    x = torch.ones(2)
    train = sxt.linear(source, x) @ x
    before = stx.plan(train)
    source[0].eval()
    evaluation = sxt.linear(source, x) @ x
    after = stx.plan(evaluation)
    source[0].scales[1] = 4
    changed = sxt.linear(source, x) @ x
    source[0].scales[1] = 3
    source.train()
    assert stx.plan(sxt.linear(source, x) @ x) is before
    del source
    gc.collect()
    assert before is not after
    torch.testing.assert_close(before(train), 2 * x)
    torch.testing.assert_close(after(evaluation), 3 * x)
    torch.testing.assert_close(stx.compute(changed), 4 * x)


def test_linear_snapshots_inherited_slots_and_their_shared_attributes():
    class Scale(torch.nn.Module):
        __slots__ = ("__scale", "unassigned")

        def __init__(self):
            super().__init__()
            self.__scale = [2]
            self.scale = self.__scale

        def forward(self, x):
            return (self.scale is self.__scale) * self.__scale[0] * x

    class Child(Scale):
        __slots__ = ()

    x = torch.ones(2)
    source = torch.nn.Sequential(Child())
    shared = sxt.linear(source, x) @ x
    assert stx.plan(sxt.linear(torch.nn.Sequential(Child()), x) @ x) is stx.plan(shared)
    source[0].scale = [2]
    separate = sxt.linear(source, x) @ x
    assert stx.plan(separate) is not stx.plan(shared)
    torch.testing.assert_close(stx.compute(shared), 2 * x)
    torch.testing.assert_close(stx.compute(separate), torch.zeros_like(x))


def test_linear_keeps_opaque_configuration_private_to_its_plan():
    class Config:
        def __init__(self, scale):
            self.scale = scale

    class Scale(torch.nn.Module):
        __slots__ = ("configuration",)

        def __init__(self, configuration):
            super().__init__()
            self.configuration = configuration

        def forward(self, x):
            return self.configuration.scale * x

    x = torch.ones(2)
    config = Config(2)
    first = sxt.linear(Scale(config), x) @ x
    config.scale = 3
    second = sxt.linear(Scale(config), x) @ x
    assert stx.plan(first) is not stx.plan(second)
    torch.testing.assert_close(stx.compute(first), 2 * x)
    torch.testing.assert_close(stx.compute(second), 3 * x)


def test_parameter_space_captures_configuration_for_both_derivatives():
    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(tensor([2.0]))

        def forward(self, x):
            return (1 if self.training else 3) * self.weight * x

    def prediction(model, x):
        return model(x)

    def loss(model, x):
        return model(x).square().sum() / 2

    model = Scale()
    source, weight = weakref.ref(model), weakref.ref(model.weight)
    x = tensor([1.0])

    def derivatives(params):
        return params.jacobian(prediction, x) @ x, params.hessian(loss, x) @ x

    training = sxt.module_coordinates(model)
    model.eval()
    before, after = derivatives(training), derivatives(sxt.module_coordinates(model))
    model.train()
    assert stx.plan(derivatives(sxt.module_coordinates(model))) is stx.plan(before)
    del model, training
    gc.collect()
    assert source() is None
    for pair, expected in ((before, (1, 1)), (after, (3, 9))):
        jac, hess = stx.results(pair)
        assert jac.ok and hess.ok
        torch.testing.assert_close(jac.value, expected[0] * x)
        torch.testing.assert_close(hess.value, expected[1] * x)
    del before, after, pair, jac, hess
    gc.collect()
    assert weight() is None


class CallbackScale(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(tensor([3.0]))
        self.scale = 2
        self.bind_action()

    def bind_action(self):
        self.actions = [lambda x: self.scale * self.weight * x]

    def forward(self, x):
        return self.actions[0](x)


def test_a_shared_callback_cannot_retain_the_source_in_a_plan():
    model, x = CallbackScale(), tensor([1.0])
    source = weakref.ref(model)
    params = sxt.module_coordinates(model)
    torch.testing.assert_close(params.ravel(model), tensor([3.0]))
    with pytest.raises(TypeError, match="live source closure.*structax.linear"):
        sxt.linear(model, x)
    with pytest.raises(TypeError, match="live source closure"):
        params.jacobian(lambda m: m(x))
    del model
    gc.collect()
    assert source() is None


def test_rebuilt_module_callbacks_use_owned_config_and_dynamic_tensor_inputs():
    class Owned(CallbackScale):
        def __getstate__(self):
            state = super().__getstate__()
            del state["actions"]
            return state

        def __setstate__(self, state):
            super().__setstate__(state)
            self.bind_action()

    model, x = Owned(), tensor([4.0])
    source = weakref.ref(model)
    weight = model.weight
    q = sxt.linear(model, x) @ x
    plan = stx.plan(q)
    params = sxt.module_coordinates(model)
    jac = params.jacobian(lambda m, v: m(v), x)
    model.scale = 7
    del model
    gc.collect()
    assert source() is None
    for factor in (1.0, 2.0):
        with torch.no_grad():
            weight.fill_(3 * factor)
        result = plan(q, errors="raise")
        torch.testing.assert_close(result, 2 * x * weight)
        (gradient,) = torch.autograd.grad(result.sum(), (weight,))
        torch.testing.assert_close(gradient, 2 * x)
    torch.testing.assert_close(stx.compute(jac @ tensor([1.0]), errors="raise"), 2 * x)


@pytest.mark.parametrize("capture", ["default", "keyword", "object", "slot", "bound"])
def test_callbacks_cannot_share_mutable_captures(capture):
    class Config:
        __slots__ = ("values",)

        def __init__(self):
            self.values = [2]

        def action(self, x):
            return self.values[0] * x

    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            config = Config()
            if capture == "default":
                self.action = lambda x, values=config.values: values[0] * x
            elif capture == "keyword":
                self.action = lambda x, *, values=config.values: values[0] * x
            elif capture == "bound":
                # deepcopy binds the method to its independent copied receiver.
                self.action = config.action
            else:
                holder = Config() if capture == "slot" else type("Holder", (), {})()
                holder.values = {"callback": lambda x: config.action(x)}
                self.holder = holder
                self.action = self.evaluate

        def evaluate(self, x):
            return self.holder.values["callback"](x)

        def forward(self, x):
            return self.action(x)

    source, x = Scale(), torch.ones(2)
    if capture == "bound":
        operator = sxt.linear(source, x)
        source.action.__self__.values[0] = 5
        torch.testing.assert_close(stx.compute(operator @ x, errors="raise"), 2 * x)
    else:
        with pytest.raises(TypeError, match="live source"):
            sxt.linear(source, x)


def test_copy_hooks_cannot_share_mutable_instance_state():
    class Config:
        def __init__(self):
            self.scale = 2
            self.cycle = [self]

        def __deepcopy__(self, memo):
            return self

    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = Config()

        def forward(self, x):
            return self.config.scale * x

    with pytest.raises(TypeError, match="live source attribute"):
        sxt.linear(Scale(), torch.ones(2))


@pytest.mark.parametrize("method", ["count", "__len__"])
@pytest.mark.parametrize("independent", [False, True])
def test_copy_hooks_must_copy_builtin_method_receivers(method, independent):
    class Scale(torch.nn.Module):
        def __init__(self, values):
            super().__init__()
            self.scale = getattr(values, method)

        def __deepcopy__(self, memo):
            values = self.scale.__self__
            copied = Scale(list(values) if independent else values)
            memo[id(self)] = copied
            return copied

        def forward(self, x):
            return (self.scale(2) if method == "count" else self.scale()) * x

    values, x = [2], torch.ones(2)
    source = Scale(values)
    if independent:
        operator = sxt.linear(source, x)
        values.append(2)
        torch.testing.assert_close(stx.compute(operator @ x, errors="raise"), x)
    else:
        with pytest.raises(TypeError, match="live source"):
            sxt.linear(source, x)


@pytest.mark.parametrize("container", ["partial", "deque", "defaultdict"])
def test_standard_callback_containers_cannot_retain_the_source(container):
    from collections import defaultdict, deque
    from functools import partial

    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = 2

            def callback(x):
                return self.scale * x

            if container == "partial":
                self.callback = partial(callback)
            elif container == "deque":
                self.callbacks = deque([callback])
            else:
                self.callbacks = defaultdict(lambda: callback)

        def forward(self, x):
            callback = self.callback if container == "partial" else self.callbacks[0]
            return callback(x)

    with pytest.raises(TypeError, match="live source closure"):
        sxt.linear(Scale(), torch.ones(2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_selection_places_host_indices_on_the_reference_device():
    x = torch.arange(5.0, device="cuda")
    for coordinates in (np.array([1, 2, 3], dtype=np.int32), slice(1, 4)):
        selected = stx.selection(coordinates, 5, like=x)
        assert selected.indices.device == x.device
        torch.testing.assert_close(stx.compute(selected @ x), x[1:4])


def test_linear_multiple_arguments():
    class Combine(torch.nn.Module):
        def forward(self, x, y):
            return x * y

    x, y = tensor([1]), tensor([3])
    operator = sxt.linear(Combine(), x, y)
    torch.testing.assert_close(stx.compute(operator @ x), tensor([3]))
    torch.testing.assert_close(stx.compute(operator.H @ x), tensor([3]))
