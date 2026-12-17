"""Connect products and definite solves of a Kronecker pencil to their final programs.

Every workload is stated before any plan exists: two weighted Kronecker products of
stored factors. Most mutations use axes of one size, where no shape can reveal a wrong
cast, a swapped factor or an exchanged axis. The slow tests run Lean.
"""

import re
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import _checked, _kronecker
from structax.planner.verification import ProofRejected

LEAN = Path(__file__).resolve().parents[2] / "lean"


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


# Workloads, as plain arrays and weights


def _product(rows=(2, 4), columns=(3, 5), width=(3,), weights=(1, 2), seed=0, dtype=float):
    """Two terms w · A ⊗ B with rectangular factors and an operand of `width` columns."""
    rng = np.random.default_rng(seed)

    def draw(*shape):
        x = rng.standard_normal(shape)
        return x + 1j * rng.standard_normal(shape) if dtype is complex else x

    (m, n), (p, q) = rows, columns
    terms = [(w, draw(m, p), draw(n, q)) for w in weights]
    return terms, draw(p * q, *width)


def _symmetric(rng, n):
    x = rng.standard_normal((n, n))
    return x + x.T + 2 * n * np.eye(n)


def _definite(rng, n):
    x = rng.standard_normal((n, n))
    return x @ x.T + n * np.eye(n)


def _system(m=2, n=3, width=3, weights=(1, 1), seed=0):
    """K₁ ⊗ M₂ + M₁ ⊗ K₂ with definite masses, as separable discretizations produce."""
    rng = np.random.default_rng(seed)
    k1, m1, k2, m2 = (f(rng, s) for s in (m, n) for f in (_symmetric, _definite))
    terms = [(weights[0], k1, m2), (weights[1], m1, k2)]
    return terms, rng.standard_normal((m * n, width))


def _reference(terms):
    """The coefficient through NumPy's own Kronecker product, formed at its full size."""
    return sum(w * np.kron(a, b) for w, a, b in terms)


def _pencil(terms, wrap=lambda axis, term, x: stx.dense(x)):
    (w1, a1, b1), (w2, a2, b2) = terms
    first = stx.kron(wrap(0, 0, a1), wrap(1, 0, b1))
    second = stx.kron(wrap(0, 1, a2), wrap(1, 1, b2))
    return w1 * first + w2 * second


def _promised(axis, term, x):
    """The mass matrices are definite and the stiffness matrices symmetric."""
    return stx.assume(stx.dense(x), stx.positive_definite if axis != term else stx.hermitian)


def _action(terms, x):
    return stx.apply(_pencil(terms), x)


def _solve(terms, b):
    return stx.solve(_pencil(terms, _promised), b)


def _small(terms):
    """Room for each factor and not for the coefficient."""
    return stx.Limits(max_dense_entries=max(x.size for _, *pair in terms for x in pair))


def _plan(query, terms):
    return stx.plan(query, limits=_small(terms))


def _source(plan):
    solve = type(plan._layout.tree.operator) is stx.operators.Inverse
    emit = _kronecker._solve_source if solve else _kronecker._action_source
    return emit(plan._layout, plan._program)


def _contract(plan):
    if type(plan._layout.tree.operator) is stx.operators.Inverse:
        return _kronecker._solve_contract(_kronecker._system(plan._layout)[0])
    return _kronecker._action_contract(_kronecker._query(plan._layout))


ACTIONS = {
    "rectangular": {},
    "vector": {"width": ()},
    "equal": {"rows": (3, 3), "columns": (3, 3), "weights": (2, -0.5)},
    "complex": {"dtype": complex},
}
SOLVES = {"unequal": {}, "equal": {"m": 3, "n": 3, "weights": (1, 0.5)}}


# Numerical results against an independent dense reference


@pytest.mark.parametrize("name", ACTIONS)
def test_product_agrees_with_a_dense_reference(name):
    terms, x = _product(**ACTIONS[name])
    query = _action(terms, x)
    plan = _plan(query, terms)
    result = plan.results(query)
    assert not np.any(result.status)
    np.testing.assert_allclose(result.value, _reference(terms) @ x, rtol=1e-13, atol=1e-12)
    assert "theorem checked" in _source(plan)


@pytest.mark.parametrize("name", SOLVES)
def test_solve_agrees_with_a_dense_reference(name):
    terms, b = _system(**SOLVES[name])
    query = _solve(terms, b)
    plan = _plan(query, terms)
    result = plan.results(query)
    np.testing.assert_array_equal(result.status, np.zeros(b.shape[1]))
    np.testing.assert_allclose(result.value, np.linalg.solve(_reference(terms), b), rtol=1e-10)
    assert "theorem checked" in _source(plan)


@pytest.mark.parametrize("make", [_product, _system])
def test_plan_never_stores_the_coefficient(make):
    terms, x = make()
    solve = make is _system
    plan = _plan((_solve if solve else _action)(terms, x), terms)
    rows, columns = _reference(terms).shape
    stored = [v for i in plan._program.body for v in i.outputs]
    assert max(int(np.prod(v.shape)) for v in stored) < rows * columns
    ops = [i.op for i in plan._program.body]
    assert ops.count("cholesky") == ops.count("eigh") == 2 * solve


def test_equal_axes_share_one_factorization():
    # K ⊗ M + M ⊗ K reads one pair of factors on both axes.
    rng = np.random.default_rng(3)
    k, m, other = _symmetric(rng, 3), _definite(rng, 3), _symmetric(rng, 3)
    stiffness, mass = _promised(0, 0, k), _promised(0, 1, m)
    second = _promised(0, 0, other)
    b = rng.standard_normal((9, 2))
    whole = stx.kron(stiffness, mass) + stx.kron(mass, stiffness)
    half = stx.kron(stiffness, mass) + stx.kron(mass, second)
    for a, dense, spectra in ((whole, k, 1), (half, other, 2)):
        query = stx.solve(a, b)
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=9))
        ops = [i.op for i in plan._program.body]
        assert ops.count("cholesky") == 1 and ops.count("eigh") == spectra
        assert "theorem checked" in _source(plan)
        full = np.kron(k, m) + np.kron(m, dense)
        np.testing.assert_allclose(full @ plan.results(query).value, b, atol=1e-11)


def _opposed(shift):
    """K ⊗ I − I ⊗ K up to a shift, with its right-hand side outside the space that cancels.

    Without a shift, three joint eigenvalues are only the last digits of K. No component of
    the right-hand side reads them, so the residual of a returned answer would be small.
    """
    k, unit = np.diag([1.0, 2.0, 3.0]), np.eye(3)
    terms = [(1, k, unit), (1, unit, shift * unit - (1 + 2.0**-50) * k)]
    b = (1 - unit).reshape(-1, 1) * [1.0, 2.0]
    return terms, b


def test_solve_refuses_cancelled_joint_eigenvalues():
    for shift, status in ((0.5, 0), (0, 2)):
        terms, b = _opposed(shift)
        query = _solve(terms, b)
        plan = _plan(query, terms)
        assert "theorem checked" in _source(plan)
        result = plan.results(query)
        np.testing.assert_array_equal(result.status, [status, status])
        if status:
            assert np.isnan(result.value).all()
        else:
            np.testing.assert_allclose(_reference(terms) @ result.value, b, atol=1e-12)


@pytest.mark.parametrize(("weights", "tests"), [((1, 2), 1), ((2, -0.5), 2)])
def test_definite_factors_need_the_row_check_only_with_a_negative_weight(weights, tests):
    terms, b = _definite_system(weights)
    plan = _plan(_solve_definite(terms, b), terms)
    assert [i.op for i in plan._program.body].count("ge") == tests
    assert "theorem checked" in _source(plan)


def _definite_system(weights=(1, 2)):
    rng = np.random.default_rng(4)
    terms = [(w, _definite(rng, 2), _definite(rng, 3)) for w in weights]
    return terms, rng.standard_normal((6, 2))


def _solve_definite(terms, b):
    wrap = lambda axis, term, x: stx.assume(stx.dense(x), stx.positive_definite)  # noqa: E731
    return stx.solve(_pencil(terms, wrap), b)


# What is refused before Lean starts


def _refused(name):
    terms, x = _product(rows=(3, 3), columns=(3, 3))
    system, b = _system(3, 3)
    d, (_, a, c), (_, e, f) = stx.dense, *terms
    one, other = stx.kron(d(a), d(c)), stx.kron(d(e), d(f))
    match name:
        case "three terms":
            return stx.apply(one + other + stx.kron(d(a), d(f)), x)
        case "one term":
            return stx.apply(one, x)
        case "three factors":
            cube = stx.kron(d(a), d(c), d(np.eye(2)))
            return stx.apply(cube + 2 * stx.kron(d(e), d(f), d(np.eye(2))), np.ones((18, 2)))
        case "identity factor":
            return stx.apply(stx.kron(stx.identity(3), d(c)) + other, x)
        case "structured factor":
            return stx.apply(stx.kron(stx.diag(a[0]), d(c)) + other, x)
        case "promised product":
            return stx.apply(_pencil(system, _promised), b)
        case "unpromised solve":
            return stx.solve(_pencil(system), b)
        case "vector solve":
            return _solve(system, b[:, 0])
        case "complex solve":
            return _solve([(w, p + 0j, q + 0j) for w, p, q in system], b + 0j)
        case "complex weight":
            (_, p, q), last = [(w, p + 0j, q + 0j) for w, p, q in terms]
            return _action([(1j, p, q), last], x + 0j)
        case "determinant":
            return stx.logdet(stx.assume(_pencil(system, _promised), stx.positive_definite))


REFUSED = (
    "three terms",
    "one term",
    "three factors",
    "identity factor",
    "structured factor",
    "promised product",
    "unpromised solve",
    "vector solve",
    "complex solve",
    "complex weight",
    "determinant",
)


@pytest.mark.parametrize("name", REFUSED)
def test_other_queries_are_refused_before_lean(name, monkeypatch):
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("reached Lean"))
    # Enough room to form the coefficient, so a plan exists without the promises.
    plan = stx.plan(_refused(name), limits=stx.Limits(max_dense_entries=324))
    with pytest.raises(Unsupported, match="No checker covers outputs") as refusal:
        lean.check(plan, lean_root=LEAN, require="exact")
    assert "As a product with a Kronecker pencil: Expected" in str(refusal.value)
    assert "As a definite Kronecker pencil solve: Expected" in str(refusal.value)


def test_neither_contract_has_a_bound(monkeypatch):
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("reached Lean"))
    for query, data in ((_action, _product()), (_solve, _system())):
        plan = _plan(query(*data), data[0])
        with pytest.raises(Unsupported, match="Kronecker pencil.*no error bound"):
            lean.check(plan, lean_root=LEAN)


# Mutations of the final program


def _producer(program, v):
    return next(i for i in program.body if v in i.outputs)


def _edit(program, ins, **changes):
    new = replace(ins, **changes)
    assert new != ins and any(i is ins for i in program.body)
    return replace(program, body=tuple(new if i is ins else i for i in program.body))


def _only(program, op, at=0, **static):
    found = [i for i in program.body if i.op == op and static.items() <= dict(i.static).items()]
    return found[at]


def _exchanges(program):
    return [i for i in program.body if i.op == "moveaxis"]


def _reshape_of(program, exchange):
    return next(i for i in program.body if i.op == "reshape" and i.inputs == exchange.outputs)


def _plain_cast(program, at):
    """Reshape without the exchange. With equal axes every shape stays the same."""
    exchange = _exchanges(program)[at]
    program = _edit(program, _reshape_of(program, exchange), inputs=exchange.inputs)
    # Nothing reads the exchange now, and a leftover instruction would be refused first.
    return replace(program, body=tuple(i for i in program.body if i is not exchange))


def _products(program, *matrices):
    """The last product with each matrix. The row check of a solve has earlier ones."""
    body = program.body[::-1]
    return [next(i for i in body if i.op == "matmul" and i.inputs[0] is m) for m in matrices]


def _action_factors(program):
    a, b, *_ = program.inputs
    left, right = _products(program, a, b)
    program = _edit(program, left, inputs=(b, left.inputs[1]))
    return _edit(program, right, inputs=(a, right.inputs[1]))


def _action_weight(program):
    """Weigh the first term instead of the second."""
    scale = _only(program, "mul")
    total = _only(program, "add")
    first, second = total.inputs[0], scale.inputs[1]
    out = scale.outputs[0]
    assert total.inputs == (first, out)
    program = _edit(program, scale, inputs=(scale.inputs[0], first))
    return _edit(program, _only(program, "add"), inputs=(second, out))


def _action_tested(program):
    """Test one term for finite entries instead of the returned sum."""
    test = _only(program, "isfinite")
    return _edit(program, test, inputs=(_only(program, "add").inputs[0],))


def _residual_factors(program):
    """Reapply the factors of the first term along each other's axis."""
    a, b = program.inputs[:2]
    left, right = _products(program, a, b)
    program = _edit(program, left, inputs=(b, left.inputs[1]))
    return _edit(program, right, inputs=(a, right.inputs[1]))


def _divisor_axes(program):
    """Pair the diagonals of both axes in the other order, for equal axes."""
    outer = _only(program, "outer")
    return _edit(program, outer, inputs=outer.inputs[::-1])


def _half_whitened(program):
    """Whiten the stored factor twice instead of its half-reduced transpose."""
    half = _only(program, "solve_triangular", lower=True)
    turned = next(i for i in program.body if i.op == "transpose" and i.inputs == half.outputs)
    return _edit(program, turned, inputs=(half.inputs[1],))


def _unguarded_axis(program):
    """Let the first sweep pass without the eigenvalue check of its axis."""
    sweep = _only(program, "solve_triangular", orientation="plain")
    guard = next(i for i in program.body if i.op == "guard" and i.inputs[0] is sweep.outputs[0])
    raw, *statuses = guard.inputs
    (old,) = guard.outputs
    # The fourth check is the one on the eigendecomposition.
    kept = (*statuses[:3], *statuses[4:])
    new = replace(old, guards=kept)
    body = []
    for i in program.body:
        if i is guard:
            i = replace(i, inputs=(raw, *kept), outputs=(new,))
        else:
            i = replace(i, inputs=tuple(new if x is old else x for x in i.inputs))
        body.append(i)
    return replace(program, body=tuple(body))


def _prior_status(program):
    """Report the status before the finite test of the answer."""
    record, *rest = program.results
    prior = next(i for i in program.body if i.op == "eq" and i.inputs[0].per_column).inputs[0]
    return replace(program, results=(replace(record, status=prior), *rest))


# The decision that must change, and only that one: casts, arithmetic or gates.
ACTION_MUTATIONS = {
    "baseline": (lambda p: p, (True, True, True)),
    "exchange_dropped": (lambda p: _plain_cast(p, 0), (False, True, True)),
    "flatten_without_exchange": (lambda p: _plain_cast(p, 1), (False, True, True)),
    "factor_order": (_action_factors, (True, False, True)),
    "weight": (_action_weight, (True, False, True)),
    "tested_register": (_action_tested, (True, True, False)),
}
SOLVE_MUTATIONS = {
    "baseline": (lambda p: p, (True, True, True)),
    "sweep_exchange_dropped": (lambda p: _plain_cast(p, 0), (False, True, True)),
    "residual_exchange_dropped": (lambda p: _plain_cast(p, 4), (False, True, True)),
    "residual_factor_order": (_residual_factors, (True, False, True)),
    "divisor_axes": (_divisor_axes, (True, False, True)),
    "reported_status": (_prior_status, (True, True, False)),
}


def _dropped_check(source):
    """Claim that the first sweep waits for one check less than its axis has."""
    sweep = re.search(r"\(reg start \d+\), \(reg finished \d+\), \[(\.mk \d+), ", source)
    return source[: sweep.start(1)] + source[sweep.end(1) + 2 :]


# A program that drops a check is refused earlier, so these edit the stated plan.
PLAN_MUTATIONS = {"missing_check": (_dropped_check, (True, True, False))}


def _altered(plan, program):
    return replace(plan, _assembled=replace(plan._assembled, program=program))


def _equal_action():
    terms, x = _product(rows=(3, 3), columns=(3, 3))
    return _plan(_action(terms, x), terms)


def _equal_solve(weights=(1, 1)):
    terms, b = _system(3, 3, weights=weights)
    return _plan(_solve(terms, b), terms)


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (_half_whitened, "one transpose of the same operands"),
        (_unguarded_axis, "a guard preserving its value and all inherited checks"),
    ],
    ids=["kernel_operand", "missing_guard"],
)
def test_a_broken_kernel_chain_is_refused_before_lean(mutate, reason, monkeypatch):
    # These cannot be stated as a plan: the kernels of an axis are named from their
    # operands, and a guard carries the checks of everything it reads.
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("reached Lean"))
    plan = _equal_solve()
    bad = _altered(plan, mutate(plan._program))
    with pytest.raises(Unsupported, match=reason):
        lean.check(bad, lean_root=LEAN, require="exact")


def _strict(program, at):
    """Compare strictly, which is another predicate."""
    return _edit(program, _only(program, "ge", at), op="gt")


def _one_size(program, at):
    """Compare with twice the size of the second term instead of both sizes."""
    product = _producer(program, _only(program, "ge", at).inputs[1])
    total = _producer(program, product.inputs[1])
    if total.op == "max":
        total = _producer(program, total.inputs[0])
    assert total.op == "add"
    return _edit(program, total, inputs=(total.inputs[1], total.inputs[1]))


def _unreported(program, at):
    """Leave the check out of the reported status. The answer keeps its guard."""
    held = _only(program, "ge", at).outputs[0]
    test = next(i for i in program.body if i.op == "all" and i.inputs[0] is held).outputs[0]
    check = next(i for i in program.body if i.op == "check" and i.inputs[0] is test).outputs[0]
    join = next(i for i in program.body if i.op == "maximum" and check in i.inputs)
    (kept,) = (v for v in join.inputs if v is not check)
    return _edit(program, join, inputs=(kept, kept))


@pytest.mark.parametrize("at", [0, 1], ids=["eigenvalues", "rows"])
@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (_strict, "Expected ge in the numerical predicate"),
        (_one_size, "numerical predicate|predicate operand"),
        (_unreported, "joined checks that are read together"),
    ],
    ids=["comparison", "size", "status"],
)
def test_another_cancellation_check_is_refused_before_lean(mutate, reason, at, monkeypatch):
    # Lean reads each of these checks and the next one on the same path as one site.
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("reached Lean"))
    plan = _equal_solve()
    bad = _altered(plan, mutate(plan._program, at))
    with pytest.raises(Unsupported, match=reason):
        lean.check(bad, lean_root=LEAN, require="exact")


def _respelled(program, op, key, value, spelling, dtype=None):
    """Write one static argument in another type. Python still calls most of these equal."""
    body = []
    for ins in program.body:
        static = dict(ins.static)
        old = static.get(key)
        if ins.op == op and type(old) is type(value) and old == value:
            if dtype is None or static["dtype"] == np.dtype(dtype):
                static[key] = spelling
                ins = replace(ins, static=tuple(static.items()))
        body.append(ins)
    changed = replace(program, body=tuple(body))
    assert any(a is not b for a, b in zip(program.body, changed.body, strict=True))
    return changed


def _float_shape(program):
    """Give the initial column statuses a length that NumPy refuses."""
    ((_, shape),) = [x for x in _only(program, "zeros").static if x[0] == "shape"]
    return _respelled(program, "zeros", "shape", shape, tuple(float(int(n)) for n in shape))


AXIS = {"op": "all", "key": "axis", "value": (0,)}
STATUS = {"op": "constant", "key": "value", "value": 0}
WEIGHT = {"op": "constant", "key": "value", "value": 2}
MAKE = {"product": _equal_action, "solve": partial(_equal_solve, weights=(1, 2))}


@pytest.mark.parametrize(
    ("kind", "respell"),
    [
        *(
            pytest.param(kind, partial(_respelled, **fields), id=f"{kind}-{name}")
            for kind in MAKE
            for name, fields in {
                "float_axis": {**AXIS, "spelling": (0.0,)},
                "bool_axis": {**AXIS, "spelling": (False,)},
                "float_status": {**STATUS, "spelling": 0.0, "dtype": "int32"},
                "bool_status": {**STATUS, "spelling": False, "dtype": "int32"},
                "complex_weight": {**WEIGHT, "spelling": 2 + 0j, "dtype": "float64"},
            }.items()
        ),
        pytest.param("product", _float_shape, id="product-float_shape"),
    ],
)
def test_static_arguments_of_another_type_are_refused(kind, respell, monkeypatch):
    # 0 == 0.0 == False in Python, while NumPy accepts only the first one as an axis.
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("reached Lean"))
    plan = MAKE[kind]()
    with pytest.raises(Unsupported):
        lean.check(_altered(plan, respell(plan._program)), lean_root=LEAN, require="exact")


def _appended(program, ins, **changes):
    """A copy of an instruction, after the last one, whose result nothing reads."""
    changes.setdefault("outputs", tuple(replace(v) for v in ins.outputs))
    return replace(program, body=(*program.body, replace(ins, **changes)))


LEFTOVERS = {
    # No array of these programs has one entry, so this one cannot even run.
    "reshape": lambda p: _appended(p, _only(p, "reshape"), static=(("shape", (1, 1)),)),
    "valid_reshape": lambda p: _appended(p, _only(p, "reshape")),
    "moveaxis": lambda p: _appended(p, _only(p, "moveaxis")),
    "transpose": lambda p: _appended(
        p, _only(p, "matmul"), op="transpose", inputs=p.inputs[:1], outputs=(replace(p.inputs[0]),)
    ),
    "matmul": lambda p: _appended(p, _only(p, "matmul")),
    "constant": lambda p: _appended(p, _only(p, "constant")),
    "no_result": lambda p: _appended(
        p, _only(p, "reshape"), static=(("shape", (1, 1)),), outputs=()
    ),
}


@pytest.mark.parametrize("kind", MAKE)
@pytest.mark.parametrize("leftover", LEFTOVERS)
def test_leftover_instructions_are_refused(kind, leftover, monkeypatch):
    # An execution runs the whole program, so nothing in it may escape the proof.
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("reached Lean"))
    plan = MAKE[kind]()
    bad = _altered(plan, LEFTOVERS[leftover](plan._program))
    with pytest.raises(Unsupported, match="every instruction|Malformed SSA"):
        lean.check(bad, lean_root=LEAN, require="exact")


def _compile(source):
    _checked._check(source + _checked._CONFIRM, _checked._environment(LEAN), 900)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("make", "mutations", "edits"),
    [(_equal_action, ACTION_MUTATIONS, {}), (_equal_solve, SOLVE_MUTATIONS, PLAN_MUTATIONS)],
    ids=["product", "solve"],
)
def test_lean_rejects_each_mutation_for_its_own_reason(make, mutations, edits, lean_library):
    plan = make()
    cases = [
        "import Structax.IR.KroneckerPencil\nimport Lean\n",
        'run_cmd IO.println s!"ready with Lean {Lean.versionString}"\n',
    ]
    stated = [
        (name, _source(_altered(plan, mutate(plan._program))), decisions)
        for name, (mutate, decisions) in mutations.items()
    ]
    stated += [(name, edit(_source(plan)), decisions) for name, (edit, decisions) in edits.items()]
    for name, source, decisions in stated:
        body = source.split("open Structax.IR.KroneckerPencil\n", 1)[1]
        body = body.split("theorem casts_accepted", 1)[0]
        expected = ", ".join(str(x).lower() for x in decisions)
        cases.append(f"""
namespace Case_{name}
open Structax.IR Structax.IR.KroneckerPencil
{body}
example : (plan.views, plan.arithmetic query, plan.gates) = ({expected}) := by decide +kernel
end Case_{name}
""")
    _compile("".join(cases))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("flatten_without_exchange", "plan.views = true"),
        ("factor_order", "plan.arithmetic query = true"),
        ("tested_register", "plan.gates = true"),
    ],
    ids=["casts", "arithmetic", "gates"],
)
def test_check_reports_the_failed_decision(mutation, reason, lean_library):
    plan = _equal_action()
    bad = _altered(plan, ACTION_MUTATIONS[mutation][0](plan._program))
    with pytest.raises(ProofRejected, match=re.escape(reason)):
        lean.check(bad, lean_root=LEAN, require="exact", timeout=600)


@pytest.mark.slow
def test_lean_rejects_missing_premises_and_substituted_outputs(lean_library):
    plan = _equal_solve()
    source, contract = _source(plan), _contract(plan)
    premise = "(h : code plan.wires.status (plan.column t j) = 0 → plan.Premises σ j)"
    assert premise in source and "(casts : plan.Casts σ)" in contract
    returned = "plan.program.run σ plan.value"
    assert returned in contract
    # Each edit leaves the program, query and plan intact.
    changes = {
        # Without the kernel equations, and then without the casts.
        "premise": (source.replace(premise, ""), contract, "nknown identifier `h`"),
        "casts": (
            source,
            contract.replace("(casts : plan.Casts σ)", "", 1),
            "nknown identifier `casts`",
        ),
        # The residual solves nothing, though it has the shape of the answer.
        "output": (
            source,
            contract.replace(returned, "plan.program.run σ plan.residual.value"),
            "mismatch",
        ),
    }
    for changed, statement, reason in changes.values():
        assert changed + statement != source + contract
        with pytest.raises(ProofRejected, match=reason) as rejection:
            _compile(changed + statement)
        assert "timeout" not in str(rejection.value)


@pytest.mark.slow
def test_coordinated_change_fails_the_independent_statement(lean_library):
    # Exchange both factors of the first term in the query and in the implementation.
    # The pair still agrees with itself, so only the original statement can object.
    terms, x = _product(rows=(3, 3), columns=(3, 3))
    (w, a, b), second = terms
    original = _plan(_action(terms, x), terms)
    layout, program = original._layout, original._program
    spec = _kronecker._query(layout)
    first = spec.terms[0]
    exchanged = replace(
        spec, terms=(replace(first, left=first.right, right=first.left), spec.terms[1])
    )
    source = _source(_altered(original, _action_factors(program)))
    assert spec.expression in source
    source = source.replace(spec.expression, exchanged.expression)
    # The changed query and the changed program are accepted together.
    _compile(source + _kronecker._action_contract(exchanged))
    with pytest.raises(ProofRejected, match="mismatch") as rejection:
        _compile(source + _kronecker._action_contract(spec))
    assert "coefficient" in str(rejection.value) and "timeout" not in str(rejection.value)


# The casts themselves


@pytest.mark.slow
def test_views_agree_with_numpy_moves(lean_library):
    # Enumerate where each cast reads its entries, and compare with NumPy's own moves.
    cases = []
    for x, y, z in ((2, 3, 2), (3, 3, 2), (4, 1, 3), (2, 5, 1)):
        source = np.arange(x * y * z)
        moved = np.moveaxis(source.reshape(x, y, z), 0, 1).reshape(-1)
        assert moved.tolist() == np.moveaxis(source.reshape(x, y, z), 1, 0).reshape(-1).tolist()
        cases.append(
            f"example : (List.range {x * y * z}).map (View.swap {x} {y} {z}).position = "
            f"{moved.tolist()} := by decide"
        )
    grid = np.arange(12).reshape(3, 4)
    cases.append(
        "example : (View.reshape.apply (K := ℚ) (s := rect 3 4) (t := rect 2 6) "
        "fun i j => (i * 4 + j : ℕ)) = !!["
        + "; ".join(", ".join(map(str, row)) for row in grid.reshape(2, 6))
        + "] := by\n  ext i j; fin_cases i <;> fin_cases j <;> simp [View.apply, View.position, "
        "View.reshape] <;> norm_num"
    )
    _compile(
        "import Structax.IR.KroneckerPencil\nimport Mathlib.Tactic.FinCases\n"
        "import Mathlib.LinearAlgebra.Matrix.Notation\nimport Lean\n"
        'run_cmd IO.println s!"ready with Lean {Lean.versionString}"\n'
        "open Structax.IR Structax.IR.KroneckerPencil\n" + "\n".join(cases) + "\n"
    )


@pytest.mark.slow
def test_casts_are_satisfiable_for_every_input(lean_library):
    # The only premise of a product is an equation for each cast slot. Fill the slots in
    # execution order, for arbitrary inputs, so that premise is never vacuous.
    plan = _equal_action()
    statement = """
noncomputable example {K : Type} [RCLike K] (ρ : Env (Val K) inputs) :
    {σ : Env (Val K) start //
      (∀ {s} (r : Ref inputs s), plan.inputs σ r = ρ r) ∧ plan.Casts σ} :=
  let a : Mat 3 3 K := ρ (reg inputs 0)
  let b : Mat 3 3 K := ρ (reg inputs 1)
  let c : Mat 3 3 K := ρ (reg inputs 2)
  let d : Mat 3 3 K := ρ (reg inputs 3)
  let lead : Val K (rect 3 9) := View.reshape.apply (ρ (reg inputs 4))
  let t₁ : Val K (rect 3 9) := (View.swap 3 3 3).apply (s := rect 3 9) (a * lead)
  let f₁ : Val K (rect 9 3) := (View.swap 3 3 3).apply (s := rect 3 9) (b * t₁)
  let t₂ : Val K (rect 3 9) := (View.swap 3 3 3).apply (s := rect 3 9) (c * lead)
  let f₂ : Val K (rect 9 3) := (View.swap 3 3 3).apply (s := rect 3 9) (d * t₂)
  ⟨Env.bind (Env.bind (Env.bind (Env.bind (Env.bind ρ f₂) t₂) f₁) t₁) lead,
    fun _ => rfl, rfl, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩⟩
"""
    _compile(_source(plan) + statement)


# Accepted programs


@pytest.mark.slow
def test_checked_product_of_rectangular_factors(lean_library):
    terms, x = _product()
    query = _action(terms, x)
    plan = _plan(query, terms)
    checked = lean.check(plan, lean_root=LEAN, require="exact", timeout=600)
    assert checked.guarantees == (lean.Guarantee.EXACT,)
    assert checked.source.startswith(_source(plan))
    result = checked.results(query)
    np.testing.assert_allclose(result.value, _reference(terms) @ x, atol=1e-12)
    # New values run the same frozen program. A failed column fails alone.
    again, y = _product(seed=5)
    y[4, 1] = np.nan
    other = checked.results(_action(again, y))
    np.testing.assert_array_equal(other.status, [0, 2, 0])
    assert np.isnan(other.value[:, 1]).all()
    np.testing.assert_allclose(other.value[:, ::2], (_reference(again) @ y)[:, ::2], atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("name", SOLVES)
def test_checked_solve_of_a_definite_pencil(name, lean_library):
    terms, b = _system(**SOLVES[name])
    query = _solve(terms, b)
    checked = lean.check(_plan(query, terms), lean_root=LEAN, require="exact", timeout=600)
    full = _reference(terms)
    np.testing.assert_allclose(full @ checked.results(query).value, b, atol=1e-11)
    assert "exact Cholesky" in checked.explain()
    # A failed column fails alone, and a broken promise stops all of them.
    b = b.copy()
    b[0, 1] = np.nan
    with np.errstate(invalid="ignore"):
        failed = checked.results(_solve(terms, b))
    np.testing.assert_array_equal(failed.status, [0, 2, 0])
    assert np.isnan(failed.value[:, 1]).all()
    np.testing.assert_allclose(full @ failed.value[:, ::2], b[:, ::2], atol=1e-11)
    (w1, k1, m2), (w2, m1, k2) = terms
    broken = [(w1, k1, -m2), (w2, m1, k2)]
    with np.errstate(invalid="ignore"):
        assert (checked.results(_solve(broken, np.ones_like(b))).status == 3).all()


@pytest.mark.slow
def test_checked_solve_refuses_cancelled_joint_eigenvalues(lean_library):
    terms, b = _opposed(0.5)
    query = _solve(terms, b)
    checked = lean.check(_plan(query, terms), lean_root=LEAN, require="exact", timeout=600)
    np.testing.assert_allclose(_reference(terms) @ checked.results(query).value, b, atol=1e-12)
    # The same frozen program, with data whose joint eigenvalues are rounding errors.
    failed = checked.results(_solve(*_opposed(0)))
    np.testing.assert_array_equal(failed.status, [2, 2])
    assert np.isnan(failed.value).all()


@pytest.mark.slow
def test_checked_solve_with_definite_factors(lean_library):
    terms, b = _definite_system()
    query = _solve_definite(terms, b)
    checked = lean.check(_plan(query, terms), lean_root=LEAN, require="exact", timeout=600)
    np.testing.assert_allclose(_reference(terms) @ checked.results(query).value, b, atol=1e-11)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["equal", "complex", "vector"])
def test_lean_accepts_other_products(name, lean_library):
    terms, x = _product(**ACTIONS[name])
    plan = _plan(_action(terms, x), terms)
    lean.check(plan, lean_root=LEAN, require="exact", timeout=600)


@pytest.mark.slow
def test_selection_prices_and_proves_a_factored_plan(lean_library):
    for query, data in ((_action, _product()), (_solve, _system())):
        terms, x = data
        chosen = lean.plan(
            query(terms, x), lean_root=LEAN, require="exact", limits=_small(terms), timeout=900
        )
        assert chosen.report.optimal and chosen.outputs == (0,)
        assert chosen.report.attempts[-1].outcome == "accepted"
        value = chosen.results(query(terms, x)).value
        full = _reference(terms)
        expected = np.linalg.solve(full, x) if query is _solve else full @ x
        np.testing.assert_allclose(value, expected, rtol=1e-9)
