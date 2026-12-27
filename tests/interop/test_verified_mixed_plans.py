"""One tensor contraction whose register feeds a public output and a structured solve.

The workload is fixed before any plan exists: Y = (A ⊗ B) X and (diag d ⊕ T) Z = Y. Most
mutations use axes and blocks of one size, where no shape can reveal a reversed axis, an
exchanged region or a status of the other output. The slow tests run Lean.
"""

import re
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from support.denormals import flushed

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import _checked, _mixed
from structax.planner.verification import ProofRejected

LEAN = Path(__file__).resolve().parents[2] / "lean"


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


@pytest.fixture
def accepted(monkeypatch):
    """Stand in for a Lean process that accepts each proof it is given."""
    sources = []
    monkeypatch.setattr(_checked, "_check", lambda source, *rest: sources.append(source))
    return sources


@pytest.fixture
def unreachable(monkeypatch):
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("the request reached Lean"))


# The workload, as plain arrays


@dataclass(frozen=True)
class Data:
    left: np.ndarray
    right: np.ndarray
    operand: np.ndarray
    diagonal: np.ndarray
    block: np.ndarray

    @property
    def contraction(self):
        """The product through NumPy's own Kronecker product, formed at its full size."""
        return np.kron(self.left, self.right) @ self.operand

    @property
    def coefficient(self):
        a, b = len(self.diagonal), len(self.block)
        full = np.zeros((a + b, a + b), self.block.dtype)
        full[:a, :a], full[a:, a:] = np.diag(self.diagonal), self.block
        return full

    def queries(self):
        k = stx.kron(stx.dense(self.left), stx.dense(self.right))
        system = stx.block_diag(stx.diag(self.diagonal), stx.dense(self.block))
        return stx.apply(k, self.operand), stx.apply(stx.inv(system) @ k, self.operand)


def _data(rows=(2, 4), columns=(3, 5), split=4, width=2, seed=0, dtype=float):
    rng = np.random.default_rng(seed)
    (m, n), (p, q) = rows, columns
    b = m * n - split
    draw = lambda *shape: rng.standard_normal(shape)  # noqa: E731
    diagonal = (2 + np.abs(draw(split))) * np.where(np.arange(split) % 2, -1, 1)
    block = draw(b, b) + 6 * b * np.eye(b)
    parts = draw(m, p), draw(n, q), draw(p * q, width), diagonal, block
    return Data(*(x.astype(dtype) for x in parts))


CASES = {
    "rectangular": {},
    "equal": {"rows": (2, 2), "columns": (2, 2), "split": 2},
    "uneven": {"rows": (3, 3), "columns": (2, 4), "split": 7, "width": 3},
    "single": {"width": 1, "split": 3, "dtype": np.float32},
}
EQUAL = CASES["equal"]


def _source(plan):
    return _mixed._source(plan._layout, plan._program)


def _contract(plan):
    return _mixed._contract(_mixed._workload(plan._layout))


def _rational(x):
    return [[Fraction(float(v)) for v in row] for row in np.atleast_2d(x)]


def _product(a, x):
    return [
        [sum(u * v for u, v in zip(r, c, strict=True)) for c in zip(*x, strict=True)] for r in a
    ]


def _solved(a, b):
    """Gauss elimination on fractions, apart from every kernel and every budget."""
    n = len(a)
    rows = [[*x, *y] for x, y in zip(a, b, strict=True)]
    for i in range(n):
        pivot = next(k for k in range(i, n) if rows[k][i])
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for k in range(n):
            if k != i and rows[k][i]:
                rows[k] = [u - rows[k][i] * v for u, v in zip(rows[k], rows[i], strict=True)]
    return [row[n:] for row in rows]


def _exact(data):
    """Both outputs in exact arithmetic."""
    k = [[u * v for u in r for v in s] for r in _rational(data.left) for s in _rational(data.right)]
    target = _product(k, _rational(data.operand))
    return target, _solved(_rational(data.coefficient), target)


def _encloses(enclosure, returned, exact, j):
    """Compare squares, so that no root is rounded."""
    square = sum(
        (Fraction(float(y)) - x[j]) ** 2 for y, x in zip(returned[:, j], exact, strict=True)
    )
    return enclosure.lower**2 <= square <= enclosure.upper**2


# The plan and its values


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("order", [1, -1], ids=["contraction_first", "solve_first"])
def test_both_outputs_agree_with_a_dense_reference(name, order):
    data = _data(**CASES[name])
    queries = data.queries()[::order]
    plan = stx.plan(queries)
    contraction, solve = plan.results(queries)[::order]
    assert not np.any(contraction.status) and not np.any(solve.status)
    rtol = 1e-4 if data.operand.dtype == np.float32 else 1e-11
    np.testing.assert_allclose(contraction.value, data.contraction, rtol=rtol, atol=rtol)
    expected = np.linalg.solve(data.coefficient, data.contraction)
    np.testing.assert_allclose(solve.value, expected, rtol=rtol, atol=rtol)
    assert "theorem bounded" in _source(plan)


def _producer(program, v):
    return next(i for i in program.body if v in i.outputs)


def _shared(program):
    """The register of the contraction, named by the finite test of its own output."""
    guarded = _producer(program, program.results[0].value).inputs[1]
    return _producer(program, guarded).inputs[0]


def test_one_register_feeds_both_outputs():
    data = _data()
    program = stx.plan(data.queries())._program
    shared = _shared(program)
    uses = Counter(i.op for i in program.body if shared in i.inputs)
    # The public value and its test, and one region for each block.
    assert uses == {"guard": 1, "isfinite": 1, "getitem": 2}
    ops = Counter(i.op for i in program.body)
    assert (ops["matmul"], ops["lu"], ops["solve_triangular"]) == (2, 1, 2)
    largest = max(int(np.prod(v.shape)) for i in program.body for v in i.outputs)
    assert largest < np.kron(data.left, data.right).size


# What is refused before Lean starts


def _refused(name):
    data = _data()
    k = stx.kron(stx.dense(data.left), stx.dense(data.right))
    d, t, x = stx.diag(data.diagonal), stx.dense(data.block), data.operand
    inverse = stx.inv(stx.block_diag(d, t))
    contraction, solve = data.queries()
    match name:
        case "contraction alone":
            return contraction
        case "solve alone":
            return solve
        case "three outputs":
            return contraction, solve, contraction
        case "two contractions":
            return contraction, stx.apply(k, 2 * x)
        case "two solves":
            return solve, stx.apply(inverse @ k, 2 * x)
        case "other operand":
            return contraction, stx.apply(inverse @ k, x + 1)
        case "other factor":
            other = stx.kron(stx.dense(data.left + 1), stx.dense(data.right))
            return contraction, stx.apply(inverse @ other, x)
        case "blocks exchanged":
            return contraction, stx.apply(stx.inv(stx.block_diag(t, d)) @ k, x)
        case "diagonal blocks":
            blocks = stx.block_diag(d, stx.diag(data.diagonal + 9))
            return contraction, stx.apply(stx.inv(blocks) @ k, x)
        case "promised block":
            promised = stx.assume(stx.dense(data.block @ data.block.T), stx.positive_definite)
            return contraction, stx.apply(stx.inv(stx.block_diag(d, promised)) @ k, x)
        case "transposed factor":
            k = stx.kron(stx.dense(data.left.T.copy()).T, stx.dense(data.right))
            return stx.apply(k, x), stx.apply(inverse @ k, x)
        case "vector operand":
            return stx.apply(k, x[:, 0]), stx.apply(inverse @ k, x[:, 0])
        case "complex operand":
            data = Data(*(v + 0j for v in vars(data).values()))
            return data.queries()
        case "stored right-hand side":
            return contraction, stx.apply(stx.inv(stx.block_diag(d, t)), data.contraction)


REFUSED = (
    "contraction alone",
    "solve alone",
    "three outputs",
    "two contractions",
    "two solves",
    "other operand",
    "other factor",
    "blocks exchanged",
    "diagonal blocks",
    "promised block",
    "transposed factor",
    "vector operand",
    "complex operand",
    "stored right-hand side",
)


@pytest.mark.parametrize("name", REFUSED)
def test_other_combinations_are_refused_before_lean(name, unreachable):
    plan = stx.plan(_refused(name))
    # Neither request is served with weaker evidence.
    for require in ("bound", "exact"):
        with pytest.raises(Unsupported, match="No checker covers outputs") as refusal:
            lean.check(plan, lean_root=LEAN, require=require)
        assert f"As {_mixed.CheckedMixedPlan._subject}: Expected" in str(refusal.value)


# Bounds on the returned numbers


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("order", [1, -1], ids=["contraction_first", "solve_first"])
def test_bounds_enclose_the_exact_errors(name, order, accepted):
    data = _data(**CASES[name])
    queries = data.queries()[::order]
    checked = lean.check(stx.plan(queries), lean_root=LEAN)
    assert checked.guarantees == (lean.Guarantee.BOUND,) * 2
    run = checked.run(queries)
    contraction, solve = run.results[::order]
    direct, errors = run.bounds[::order]
    target, solution = _exact(data)
    tolerance = Fraction(1, 100 if data.operand.dtype == np.float32 else 10**9)
    for j in range(data.operand.shape[1]):
        assert _encloses(direct[j], contraction.value, target, j)
        assert errors[j].column == j and _encloses(errors[j].forward, solve.value, solution, j)
        assert direct[j].decide(tolerance) == errors[j].forward.decide(tolerance) == "pass"
        assert direct[j].tcb_tier is errors[j].forward.tcb_tier is checked._execution._tier
    # The operands are read once, and each output once.
    sizes = sum(x.size for x in vars(data).values())
    assert checked._execution.rational_entries == sizes + contraction.value.size + solve.value.size


def test_fresh_data_gives_fresh_results_and_bounds(accepted):
    old, new = _data(), _data(seed=7)
    checked = lean.check(stx.plan(old.queries()), lean_root=LEAN)
    first = checked.run(old.queries())
    second = checked.run(new.queries())
    assert len(accepted) == 1 and first.fingerprint == second.fingerprint
    target, solution = _exact(new)
    for j in range(2):
        assert _encloses(second.bounds[0][j], second.results[0].value, target, j)
        assert _encloses(second.bounds[1][j].forward, second.results[1].value, solution, j)
        assert first.bounds[1][j] != second.bounds[1][j]
    np.testing.assert_allclose(second.results[0].value, new.contraction, atol=1e-12)
    # The earlier evidence still describes the earlier call.
    assert checked.run(old.queries()).bounds == first.bounds


def test_stale_witness_is_refused(accepted, tmp_path):
    old, new = _data(), _data(seed=7)
    checked = lean.check(stx.plan(old.queries()), lean_root=LEAN)
    # Evidence from the old inputs refutes the new columns, and does not bound them.
    stale = _mixed._Evidence(
        _mixed._workload(checked._execution._layout),
        (old.left, old.right, old.operand, old.diagonal, old.block),
    )
    contraction, solve = checked.results(new.queries())
    tolerance = Fraction(1, 10**9)
    for j in range(2):
        assert stale.contraction(j, contraction.value[:, j]).decide(tolerance) == "fail"
        assert stale.solve(j, solve.value[:, j]).forward.decide(tolerance) == "fail"
    # Inputs of another layout, order or dtype do not bind to the frozen program.
    for other in (
        _data(split=3).queries(),
        _data(dtype=np.float32).queries(),
        new.queries()[::-1],
        new.queries()[0],
    ):
        with pytest.raises(ValueError, match="differs from the checked NumPy program"):
            checked.run(other)
    # A saved binding belongs to one program.
    path = tmp_path / "evidence.json"
    checked.save_evidence(path)
    lean.check(stx.plan(new.queries()), lean_root=LEAN, evidence=path)
    with pytest.raises(ValueError, match="Saved evidence differs"):
        lean.check(stx.plan(_data(split=3).queries()), lean_root=LEAN, evidence=path)


def test_substituted_program_is_refused_at_run_time(accepted):
    data = _data(**EQUAL)
    checked = lean.check(stx.plan(data.queries()), lean_root=LEAN)
    execution = checked._execution
    object.__setattr__(execution, "_program", _factor_order(execution._program))
    with pytest.raises(ValueError, match="changed"):
        checked.run(data.queries())


def test_missing_stability_premise_withholds_only_that_bound(accepted):
    data = _data()
    checked = lean.check(stx.plan(data.queries()), lean_root=LEAN)
    # A well-conditioned permutation has no dominant diagonal, so the theorem is silent.
    turned = replace(data, block=np.roll(np.eye(4), 1, axis=0) * 3)
    ordinary = stx.results(turned.queries())
    assert not np.any(ordinary[1].status)
    run = checked.run(turned.queries())
    contraction, solve = run.results
    np.testing.assert_array_equal(contraction.status, [0, 0])
    np.testing.assert_array_equal(contraction.value, ordinary[0].value)
    np.testing.assert_array_equal(solve.status, [2, 2])
    assert np.isnan(solve.value).all()
    assert run.bound_established == ((True, True), (False, False))


@pytest.mark.parametrize("broken", ["diagonal", "block"])
def test_failed_kernel_leaves_the_contraction_bounded(broken, accepted):
    data = _data()
    checked = lean.check(stx.plan(data.queries()), lean_root=LEAN)
    values = getattr(data, broken).copy()
    values[1] = 0
    with np.errstate(all="ignore"):
        run = checked.run(replace(data, **{broken: values}).queries())
    np.testing.assert_array_equal(run.results[0].status, [0, 0])
    np.testing.assert_array_equal(run.results[1].status, [2, 2])
    assert run.bound_established == ((True, True), (False, False))


def test_failed_column_fails_alone_in_both_outputs(accepted):
    data = _data(width=3)
    checked = lean.check(stx.plan(data.queries()), lean_root=LEAN)
    operand = data.operand.copy()
    operand[4, 1] = np.inf
    with np.errstate(all="ignore"):
        run = checked.run(replace(data, operand=operand).queries())
    for result, established in zip(run.results, run.bound_established, strict=True):
        np.testing.assert_array_equal(result.status, [0, 2, 0])
        assert np.isnan(result.value[:, 1]).all() and np.isfinite(result.value[:, ::2]).all()
        assert established == (True, False, True)


def _unit(dtype, **changes):
    """Identity factors and blocks, so that each output returns its operand."""
    eye, one = np.eye(2, dtype=dtype), np.ones(2, dtype)
    operand = np.ones((4, 2), dtype)
    return replace(Data(eye, eye, operand, one, eye), **changes)


def _smallest(dtype):
    """The smallest positive number, and its exact value from the format alone."""
    word, exponent = {np.float32: (np.uint32, 149), np.float64: (np.uint64, 1074)}[dtype]
    return np.array([1], word).view(dtype)[0], Fraction(1, 2**exponent)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_flushed_operand_has_a_nonzero_error_in_both_outputs(dtype, accepted):
    tiny, exact = _smallest(dtype)
    operand = np.ones((4, 2), dtype)
    operand[:, 0] = tiny, 0, 0, 0
    data = _unit(dtype, operand=operand)
    checked = lean.check(stx.plan(data.queries()), lean_root=LEAN)
    with flushed():
        run = checked.run(data.queries())
    contraction, solve = run.results
    for result in (contraction, solve):
        np.testing.assert_array_equal(result.status, [0, 0])
        # The execution lost the only entry of this column.
        assert not result.value[:, 0].any() and (result.value[:, 1] == 1).all()
    for error in (run.bounds[0][0], run.bounds[1][0].residual, run.bounds[1][0].forward):
        assert error.lower == error.upper == exact
    assert run.bounds[1][0].backward.lower > 0
    assert run.bounds[0][1].upper == run.bounds[1][1].forward.upper == 0
    # Without the mode the same program returns the entry, and the error is zero.
    ordinary = checked.run(data.queries())
    assert all(result.value[0, 0] == tiny for result in ordinary.results)
    assert ordinary.bounds[0][0].upper == ordinary.bounds[1][0].forward.upper == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_flushed_diagonal_keeps_its_exact_stability(dtype, accepted):
    tiny, exact = _smallest(dtype)
    operand = np.ones((4, 2), dtype)
    operand[0] = tiny
    data = _unit(dtype, operand=operand, diagonal=np.array([tiny, 1], dtype))
    checked = lean.check(stx.plan(data.queries()), lean_root=LEAN)
    inputs = checked._execution._inputs(data.queries())
    answer = np.array([0, 1, 1, 1], dtype)
    with flushed(), np.errstate(all="ignore"):
        run = checked.run(data.queries())
        evidence = _mixed._Evidence(_mixed._workload(checked._execution._layout), inputs)
        errors = evidence.solve(0, answer)
    # The executed divisor test reads zero, so the solve fails while the contraction is bounded.
    np.testing.assert_array_equal(run.results[1].status, [2, 2])
    assert run.bound_established == ((True, True), (False, False))
    assert run.bounds[0][0].lower == run.bounds[0][0].upper == exact
    # The stored system is nonsingular. Its solution is one in each row.
    assert errors is not None
    assert errors.residual.lower == errors.residual.upper == exact
    assert errors.forward.lower == exact and errors.forward.upper == 1


def test_intermediate_evidence_never_certifies_the_solve(accepted, monkeypatch):
    data = _data(**EQUAL)
    plan = stx.plan(data.queries())
    # A request for the contraction alone says nothing about the other output.
    partial_check = lean.check(plan, lean_root=LEAN, outputs=[0])
    run = partial_check.run(data.queries())
    assert partial_check.outputs == (0,) and partial_check.guarantees == (lean.Guarantee.BOUND,)
    assert run.bounds[0] is not None and run.bounds[1] is None
    assert run.bound_established == ((True, True), None)

    # Return the contraction, exactly right, in place of the solution and report success.
    checked = lean.check(plan, lean_root=LEAN)
    execute = _mixed.run

    def substitute(*args, **options):
        contraction, solve, *factors = execute(*args, **options)
        return contraction, replace(solve, value=contraction.value.copy()), *factors

    monkeypatch.setattr(_mixed, "run", substitute)
    wrong = checked.run(data.queries())
    tolerance = Fraction(1, 10**9)
    _, solution = _exact(data)
    for j in range(2):
        assert wrong.bounds[0][j].decide(tolerance) == "pass"
        assert wrong.bounds[1][j].forward.decide(tolerance) == "fail"
        assert _encloses(wrong.bounds[1][j].forward, wrong.results[1].value, solution, j)


# Mutations of the final program


def _edit(program, ins, **changes):
    new = replace(ins, **changes)
    assert new != ins and any(i is ins for i in program.body)
    return replace(program, body=tuple(new if i is ins else i for i in program.body))


def _only(program, op, at=0, **static):
    found = [i for i in program.body if i.op == op and static.items() <= dict(i.static).items()]
    return found[at]


def _plain_cast(program, at):
    """Reshape without the exchange. With equal axes every shape stays the same."""
    exchange = _only(program, "moveaxis", at)
    reshape = next(i for i in program.body if i.op == "reshape" and i.inputs == exchange.outputs)
    program = _edit(program, reshape, inputs=exchange.inputs)
    # Nothing reads the exchange now, and a leftover instruction would be refused first.
    return replace(program, body=tuple(i for i in program.body if i is not exchange))


def _products(program):
    return [i for i in program.body if i.op == "matmul"]


def _factor_order(program):
    """Apply each factor along the axis of the other one."""
    a, b, *_ = program.inputs
    left, right = _products(program)
    program = _edit(program, left, inputs=(b, left.inputs[1]))
    return _edit(program, right, inputs=(a, right.inputs[1]))


def _reduction(program):
    """Contract both axes with the first factor."""
    a, *_ = program.inputs
    _, right = _products(program)
    return _edit(program, right, inputs=(a, right.inputs[1]))


def _regions(program):
    shared = _shared(program)
    return [i for i in program.body if i.op == "getitem" and i.inputs == (shared,)]


def _exchanged_regions(program):
    """Give each block the rows of the other one."""
    first, second = _regions(program)
    statics = first.static, second.static
    program = _edit(program, first, static=statics[1])
    return _edit(program, second, static=statics[0])


def _substituted_block(program):
    """Factor a square factor of the contraction instead of the stored block."""
    return _edit(program, _only(program, "lu"), inputs=program.inputs[1:2])


def _status_of_the_solve(program):
    """Report the status of the solve on the contraction."""
    first, second, *rest = program.results
    return replace(program, results=(replace(first, status=second.status), second, *rest))


def _status_of_the_contraction(program):
    first, second, *rest = program.results
    return replace(program, results=(first, replace(second, status=first.status), *rest))


def _exchanged_statuses(program):
    first, second, *rest = program.results
    results = replace(first, status=second.status), replace(second, status=first.status), *rest
    return replace(program, results=results)


# The decision that must change, and only that one: casts, arithmetic or gates.
MUTATIONS = {
    "baseline": (lambda p: p, (True, True, True)),
    "axis_reversal": (partial(_plain_cast, at=0), (False, True, True)),
    "flatten_without_exchange": (partial(_plain_cast, at=1), (False, True, True)),
    "exchanged_regions": (_exchanged_regions, (False, True, True)),
    "factor_order": (_factor_order, (True, False, True)),
    "changed_reduction": (_reduction, (True, False, True)),
    "substituted_block": (_substituted_block, (True, False, True)),
    "status_of_the_solve": (_status_of_the_solve, (True, True, False)),
    "status_of_the_contraction": (_status_of_the_contraction, (True, True, False)),
    "exchanged_statuses": (_exchanged_statuses, (True, True, False)),
}


def _replaced(old, new, source):
    assert source.count(old) == 1
    return source.replace(old, new)


def _other_test(source):
    """Claim that the finite test of the solve reads the contraction."""
    ports = re.findall(r"⟨\(reg finished \d+\), (\(reg finished \d+\)), \(\.mk \d\),", source)
    tested, other = ports
    assert tested != other
    start = source.rindex(f"{other}, {other}, (.mk 1)")
    return source[:start] + f"{other}, {tested}" + source[start + len(f"{other}, {other}") :]


# A program that breaks one of these is refused earlier, so edit the stated plan.
PLAN_MUTATIONS = {
    "missing_pivot_check": (
        partial(_replaced, "[.mk 2], [.mk 3], [.mk 3, .mk 4]⟩", "[.mk 2], [.mk 3], [.mk 3]⟩"),
        (True, True, False),
    ),
    "missing_divisor_check": (
        partial(_replaced, "[.mk 2], [.mk 3], [.mk 3, .mk 4]⟩", "[], [.mk 3], [.mk 3, .mk 4]⟩"),
        (True, True, False),
    ),
    "test_of_the_contraction": (_other_test, (True, True, False)),
}


def _altered(plan, program):
    return replace(plan, _assembled=replace(plan._assembled, program=program))


def _equal_plan():
    return stx.plan(_data(**EQUAL).queries())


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


def _first_row(spelling, program):
    """Spell the first row of the first region in another type."""
    region, _ = _regions(program)
    (((kind, _, stop, step),),) = dict(region.static).values()
    static = (("index", ((kind, spelling, stop, step),)),)
    body = tuple(replace(i, static=static) if i is region else i for i in program.body)
    return replace(program, body=body)


STATUS = {"op": "constant", "key": "value", "value": 0, "dtype": "int32"}
SPELLINGS = {
    "float_row": partial(_first_row, 0.0),
    "bool_row": partial(_first_row, False),
    "float_axis": partial(_respelled, op="all", key="axis", value=(0,), spelling=(0.0,)),
    "bool_axis": partial(_respelled, op="all", key="axis", value=(0,), spelling=(False,)),
    "float_status": partial(_respelled, **STATUS, spelling=0.0),
    "bool_status": partial(_respelled, **STATUS, spelling=False),
    "bool_stack": partial(_respelled, op="concatenate", key="axis", value=0, spelling=False),
    "integer_flag": partial(_respelled, op="solve_triangular", key="unit", value=True, spelling=1),
    "float_code": partial(_respelled, op="check", key="otherwise", value=2, spelling=2.0),
    "bool_exchange": partial(_respelled, op="moveaxis", key="source", value=0, spelling=False),
}


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_static_arguments_of_another_type_are_refused(spelling, unreachable):
    # 0 == 0.0 == False in Python, while NumPy accepts only the first one as a row or axis.
    plan = _equal_plan()
    with pytest.raises(Unsupported):
        lean.check(_altered(plan, SPELLINGS[spelling](plan._program)), lean_root=LEAN)


def _other_axis(op, axis, program):
    ins = _only(program, op, axis=axis)
    return _edit(program, ins, static=(("axis", (1,) if axis == (0,) else 0),))


def _substituted_rows(program):
    """Solve the rows of the diagonal block again. The other region is then unused."""
    first, second = _regions(program)
    gather = _only(program, "gather")
    assert gather.inputs[0] is second.outputs[0]
    return _edit(program, gather, inputs=(first.outputs[0], gather.inputs[1]))


def _recomputed(program):
    """Read one region from a second computation of the same cast."""
    shared = _shared(program)
    first, _ = _regions(program)
    cast = _producer(program, shared)
    again = replace(cast, outputs=(replace(shared),))
    body = []
    for i in program.body:
        body.append(replace(i, inputs=again.outputs) if i is first else i)
        if i is cast:
            body.append(again)
    return replace(program, body=tuple(body))


def _other_prior(program, make):
    """Replace the status that the contraction had before its own finite test."""
    final = _producer(program, program.results[0].value).inputs[1].guards[-1]
    test = _producer(program, _producer(program, final).inputs[0])
    compare = _producer(program, test.inputs[0])
    extra, prior = make(compare.inputs[0])
    body = []
    for i in program.body:
        if i is compare:
            body.extend(extra)
            i = replace(i, inputs=(prior, i.inputs[1]))
        body.append(i)
    return replace(program, body=tuple(body))


def _incompatible_zeros(program):
    """Join three statuses to the two columns. The join cannot run, whatever shape it declares."""

    zeros = _only(program, "zeros")

    def make(prior):
        assert prior.shape == (2,) and zeros.outputs[0].shape == (2,)
        static = {**dict(zeros.static), "shape": (3,)}
        longer = replace(
            zeros, static=tuple(static.items()), outputs=(replace(zeros.outputs[0], shape=(3,)),)
        )
        join = _producer(program, prior)
        assert join.op == "maximum"
        join = replace(join, inputs=(*longer.outputs, prior), outputs=(replace(prior),))
        return (longer, join), join.outputs[0]

    return _other_prior(program, make)


def _input_as_status(program):
    """Report the stored diagonal, which has one entry for each column here."""
    first, *rest = program.results
    return replace(program, results=(replace(first, status=program.inputs[3]), *rest))


def _input_as_prior(program):
    return _other_prior(program, lambda prior: ((), program.inputs[3]))


def _input_as_region(program):
    """Divide a stored factor, which has the shape of the first region."""
    first, _ = _regions(program)
    quotient = next(i for i in program.body if i.op == "div" and i.inputs[0] is first.outputs[0])
    return _edit(program, quotient, inputs=(program.inputs[0], quotient.inputs[1]))


BROKEN = {
    "incompatible_zeros": _incompatible_zeros,
    "input_as_status": _input_as_status,
    "input_as_prior": _input_as_prior,
    "input_as_region": _input_as_region,
    "finite_test_over_columns": partial(_other_axis, "all", (0,)),
    "pivot_scale_over_rows": partial(_other_axis, "max", 1),
    "substituted_rows": _substituted_rows,
    "recomputed_register": _recomputed,
}


@pytest.mark.parametrize("change", BROKEN)
def test_changed_reductions_and_registers_are_refused_before_lean(change, unreachable):
    # Every shape is unchanged, since each axis and each block has two entries.
    plan = _equal_plan()
    with pytest.raises(Unsupported):
        lean.check(_altered(plan, BROKEN[change](plan._program)), lean_root=LEAN)


def _appended(program, ins, **changes):
    """A copy of an instruction, after the last one, whose result nothing reads."""
    changes.setdefault("outputs", tuple(replace(v) for v in ins.outputs))
    return replace(program, body=(*program.body, replace(ins, **changes)))


LEFTOVERS = {
    "reshape": lambda p: _appended(p, _only(p, "reshape")),
    "moveaxis": lambda p: _appended(p, _only(p, "moveaxis")),
    "matmul": lambda p: _appended(p, _only(p, "matmul")),
    "region": lambda p: _appended(p, _regions(p)[0]),
    "constant": lambda p: _appended(p, _only(p, "constant")),
    "zeros": lambda p: _appended(p, _only(p, "zeros")),
    "check": lambda p: _appended(p, _only(p, "check")),
    "no_result": lambda p: _appended(p, _only(p, "reshape"), outputs=()),
}


@pytest.mark.parametrize("leftover", LEFTOVERS)
def test_leftover_instructions_are_refused(leftover, unreachable):
    # An execution runs the whole program, so nothing in it may escape the proof.
    plan = _equal_plan()
    bad = _altered(plan, LEFTOVERS[leftover](plan._program))
    with pytest.raises(Unsupported):
        lean.check(bad, lean_root=LEAN)


# Lean


def _compile(source):
    _checked._check(source + _checked._CONFIRM, _checked._environment(LEAN), 900)


def _ready(*imports):
    return "".join(f"import {name}\n" for name in (*imports, "Lean")) + (
        'run_cmd IO.println s!"ready with Lean {Lean.versionString}"\n'
    )


@pytest.mark.slow
def test_lean_rejects_each_mutation_for_its_own_reason(lean_library):
    plan = _equal_plan()
    stated = [
        (name, _source(_altered(plan, mutate(plan._program))), decisions)
        for name, (mutate, decisions) in MUTATIONS.items()
    ]
    stated += [
        (name, edit(_source(plan)), decisions) for name, (edit, decisions) in PLAN_MUTATIONS.items()
    ]
    cases = [_ready("Structax.IR.MixedTensorPlan")]
    for name, source, decisions in stated:
        body = source.split("open Structax.IR.MixedTensorPlan\n", 1)[1]
        body = body.split("theorem casts_accepted", 1)[0]
        expected = ", ".join(str(x).lower() for x in decisions)
        cases.append(f"""
namespace Case_{name}
open Structax.IR Structax.IR.KroneckerPencil Structax.IR.MixedTensorPlan
{body}
example : (plan.views, plan.arithmetic query, plan.gates) = ({expected}) := by decide +kernel
end Case_{name}
""")
    _compile("".join(cases))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("axis_reversal", "plan.views = true"),
        ("changed_reduction", "plan.arithmetic query = true"),
        ("status_of_the_solve", "plan.gates = true"),
    ],
    ids=["casts", "arithmetic", "gates"],
)
def test_check_reports_the_failed_decision(mutation, reason, lean_library):
    plan = _equal_plan()
    bad = _altered(plan, MUTATIONS[mutation][0](plan._program))
    with pytest.raises(ProofRejected, match=re.escape(reason)):
        lean.check(bad, lean_root=LEAN, timeout=600)


@pytest.mark.slow
def test_lean_rejects_missing_premises_and_substituted_outputs(lean_library):
    plan = _equal_plan()
    source, contract = _source(plan), _contract(plan)
    premise = "(h : code plan.solve.wires.status (t · j) = 0 → plan.Premises σ j)"
    solution = "plan.program.run σ plan.solve.value"
    assert premise in source
    # Each edit leaves the program, query and plan intact.
    changes = {
        "kernels": (source.replace(premise, ""), contract, "nknown identifier `h`"),
        "casts": (
            source,
            _replaced("(casts : plan.Casts σ)", "", contract),
            "nknown identifier `casts`",
        ),
        # The contraction is proved without any premise. It is not the solution.
        "intermediate": (
            source,
            _replaced(solution, "plan.program.run σ plan.contraction.value", contract),
            "mismatch",
        ),
        "stability": (source, _replaced("0 < dominance → ", "", contract), "mismatch"),
        "residual": (
            source,
            _replaced("Matrix.toEuclideanLin coefficient z‖ ∈", "z‖ ∈", contract),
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
    # Exchange both factors in the query and in the implementation. The pair still agrees
    # with itself, so only the original statement can object.
    original = _equal_plan()
    spec = _mixed._workload(original._layout)
    exchanged = replace(spec, left=spec.right, right=spec.left)
    source = _source(_altered(original, _factor_order(original._program)))
    source = _replaced(spec.expression, exchanged.expression, source)
    # The changed query and the changed program are accepted together.
    _compile(source + _mixed._contract(exchanged))
    with pytest.raises(ProofRejected, match="mismatch") as rejection:
        _compile(source + _mixed._contract(spec))
    assert "timeout" not in str(rejection.value)


@pytest.mark.slow
def test_premises_are_satisfiable_and_theorems_use_standard_axioms(lean_library):
    # Fill the slots in execution order, for a unit diagonal and block and any factors and
    # operand. The casts and every kernel equation then hold, so no premise is vacuous.
    source = _source(_equal_plan())
    statement = """
noncomputable def filled (ρ : Env (Val ℝ) inputs) : Env (Val ℝ) start :=
  let a : Mat 2 2 ℝ := ρ (reg inputs 0)
  let b : Mat 2 2 ℝ := ρ (reg inputs 1)
  let lead : Val ℝ (rect 2 4) := View.reshape.apply (ρ (reg inputs 2))
  let turn : Val ℝ (rect 2 4) := (View.swap 2 2 2).apply (s := rect 2 4) (a * lead)
  let shared : Val ℝ (rect 4 2) := (View.swap 2 2 2).apply (s := rect 2 4) (b * turn)
  let upper : Val ℝ (rect 2 2) := rows 0 shared
  let lower : Val ℝ (rect 2 2) := rows 2 shared
  let answer : Mat (2 + 2) 2 ℝ := Block.stack ((1 : Mat 2 2 ℝ) * upper : Mat 2 2 ℝ) lower
  Env.bind (Env.bind (Env.bind (Env.bind (Env.bind (Env.bind (Env.bind (Env.bind ρ
    shared) turn) lead) (s := rect 4 2) answer) lower) lower) upper) (s := rect 2 2)
      (1 : Mat 2 2 ℝ)

example (ρ : Env (Val ℝ) inputs) (d : ρ (reg inputs 3) = (fun _ _ => 1 : Mat 2 1 ℝ))
    (t : ρ (reg inputs 4) = (1 : Mat 2 2 ℝ)) (j : Fin 2) :
    plan.Casts (filled ρ) ∧ plan.Premises (filled ρ) j := by
  refine ⟨⟨rfl, ⟨rfl, rfl⟩, rfl, rfl, rfl⟩,
    ⟨⟨fun _ => 1⟩, Matrix.diagonal_one.symm, fun i => ?_⟩,
    ⟨Equiv.refl _, 1, 1⟩, rows 2 (filled ρ plan.branch.flat.slot), ?_, ?_, ?_⟩
  · exact (mul_one _).trans (congrFun (congrFun d i) (0 : Fin 1))
  · exact (Matrix.one_mul _).trans t.symm
  · exact Matrix.one_mul _
  · exact Matrix.one_mul _
"""
    theorems = (
        "Plan.sound",
        "Query.transfer",
        "Plan.compose",
        "intermediate_alone",
    )
    audit = _checked._audit(*(f"Structax.IR.MixedTensorPlan.{name}" for name in theorems))
    _compile(source + statement + audit)


# Accepted programs


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_checked_outputs_are_bounded(name, lean_library):
    data, fresh = _data(**CASES[name]), _data(**CASES[name], seed=5)
    checked = lean.check(stx.plan(data.queries()), lean_root=LEAN, timeout=600)
    assert checked.guarantees == (lean.Guarantee.BOUND,) * 2
    for values in (data, fresh):
        run = checked.run(values.queries())
        assert all(all(column) for column in run.bound_established)
        target, solution = _exact(values)
        for j in range(values.operand.shape[1]):
            assert _encloses(run.bounds[0][j], run.results[0].value, target, j)
            assert _encloses(run.bounds[1][j].forward, run.results[1].value, solution, j)


@pytest.mark.slow
@pytest.mark.parametrize("order", [1, -1], ids=["contraction_first", "solve_first"])
def test_selection_requires_a_bound_for_both_outputs(order, lean_library):
    data = _data()
    queries = data.queries()[::order]
    chosen = lean.plan(queries, lean_root=LEAN, timeout=900)
    assert chosen.report.optimal and chosen.outputs == (0, 1)
    assert chosen.report.attempts[-1].outcome == "accepted"
    assert chosen.guarantees == (lean.Guarantee.BOUND,) * 2 and chosen.rational_entries
    contraction, solve = chosen.results(queries)[::order]
    np.testing.assert_allclose(contraction.value, data.contraction, rtol=1e-11)
    np.testing.assert_allclose(data.coefficient @ solve.value, data.contraction, atol=1e-10)


def test_mutating_kernel_cannot_change_the_mixed_evidence_inputs(accepted, monkeypatch):
    data = _data()
    query = data.queries()
    checked = lean.check(stx.plan(query), lean_root=LEAN)
    before = checked.run(query)
    assert before.bound_established == ((True, True), (True, True))
    execute = _mixed.run

    def overwrite(program, inputs, backend):
        records = execute(program, inputs, backend)
        for array in inputs:
            array.fill(0)
        return records

    original = data.operand.copy()
    monkeypatch.setattr(_mixed, "run", overwrite)
    after = checked.run(query)
    np.testing.assert_array_equal(data.operand, original)
    assert after.bounds == before.bounds
