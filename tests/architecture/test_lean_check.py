"""One check for every supported query, with no weaker or unverified substitute.

Most cases replace the Lean process, since they concern what is requested, refused
and reported around it. The slow cases run Lean.
"""

import inspect
import json
import warnings
from dataclasses import fields, replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import ANY

import numpy as np
import pytest

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import _checked, _dispatch, _woodbury
from structax.interop.lean._actions import CheckedActions
from structax.interop.lean._block import CheckedBlockSolve
from structax.interop.lean._diagonal import solve_slots
from structax.planner.verification import ProofRejected
from structax.serialization.plans import program_fingerprint

LEAN = Path(__file__).resolve().parents[2] / "lean"
NOT_COVERED = "Not covered: floating-point rounding inside the computation; derivatives"
SMALL = stx.Limits(max_dense_entries=4)
BLOCKS = stx.Limits(max_dense_entries=16)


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


def _diagonal_solve():
    d = stx.diag(np.array([2.0, -4.0]))
    return stx.solve(d, np.array([[6.0, 2.0, 8.0], [4.0, 8.0, 16.0]]))


def _diagonal_pair():
    d, e = (stx.diag(np.array(x)) for x in ([3.0, 7.0], [5.0, 8.0]))
    return stx.solve(d, np.array([[2.0, 3.0], [4.0, 5.0]])), stx.diagonal(stx.inv(d @ e))


def _actions():
    a, b, x = np.eye(3), 2 * np.eye(3), np.ones((3, 2))
    return stx.apply(stx.dense(a) @ stx.dense(b), x), stx.apply(stx.dense(b), x)


def _update():
    u = stx.dense(np.arange(16.0).reshape(8, 2))
    w = stx.dense(np.arange(16.0).reshape(2, 8))
    return stx.solve(stx.diag(np.arange(1.0, 9.0)) + u @ w, np.ones((8, 3)))


def _update_pair(promise="base"):
    base = stx.diag(np.arange(1.0, 9.0))
    factor = np.arange(16.0).reshape(8, 2) / 8
    if promise == "base":
        a = stx.assume(base, stx.positive_definite) + stx.low_rank(factor)
    else:
        a = base + stx.dense(factor) @ stx.dense(factor.T.copy())
        a = stx.assume(a, stx.positive_definite)
    return stx.solve(a, np.ones((8, 3))), stx.logdet(a)


def _block():
    a = 4 * np.eye(4) + np.arange(16.0).reshape(4, 4) / 16
    rows = (a, np.ones((4, 2)) / 2), (np.arange(8.0).reshape(2, 4) / 8, 3 * np.eye(2))
    coefficient = stx.block(tuple(tuple(stx.dense(x) for x in row) for row in rows))
    return stx.solve(coefficient, np.arange(18.0).reshape(6, 3))


def _pencil():
    first = stx.kron(stx.dense(np.arange(6.0).reshape(2, 3)), stx.dense(np.eye(2)))
    second = stx.kron(stx.dense(np.ones((2, 3))), stx.dense(np.arange(4.0).reshape(2, 2)))
    return stx.apply(first + 2 * second, np.arange(12.0).reshape(6, 2))


def _pencil_solve():
    k = stx.assume(stx.dense(2 * np.eye(3) - np.eye(3, k=1) - np.eye(3, k=-1)), stx.hermitian)
    m = stx.assume(stx.dense(np.eye(3) + np.ones((3, 3)) / 4), stx.positive_definite)
    return stx.solve(stx.kron(k, m) + stx.kron(m, k), np.arange(18.0).reshape(9, 2))


def _tensor_and_solve():
    contraction = stx.kron(
        stx.dense(np.arange(6.0).reshape(2, 3) / 4), stx.dense(np.ones((2, 2)) + np.eye(2))
    )
    system = stx.block_diag(stx.diag(np.array([2.0, -4.0])), stx.dense(np.eye(2) * 4 + 1))
    x = np.arange(12.0).reshape(6, 2)
    return stx.apply(contraction, x), stx.apply(stx.inv(system) @ contraction, x)


# Query, limits, strongest guarantee and expected internal checker for the six
# former entry points. Both diagonal cases now use the same checker.
KINDS = {
    "diagonal": (_diagonal_solve, stx.Limits(), "bound", _checked._CheckedProgram),
    "diagonal pair": (_diagonal_pair, stx.Limits(), "bound", _checked._CheckedProgram),
    "actions": (_actions, stx.Limits(), "exact", CheckedActions),
    "update": (_update, SMALL, "exact", _woodbury.CheckedWoodburySolve),
    "update pair": (_update_pair, SMALL, "exact", _woodbury.CheckedWoodburyPair),
    "block": (_block, BLOCKS, "exact", CheckedBlockSolve),
    "pencil": (_pencil, stx.Limits(), "exact", None),
    "pencil solve": (_pencil_solve, stx.Limits(max_dense_entries=9), "exact", None),
    "tensor and solve": (_tensor_and_solve, stx.Limits(), "bound", None),
}
DEDICATED = [name for name, (*_, entry) in KINDS.items() if entry is not None]
EXACT_ONLY = [name for name, (_, _, guarantee, _) in KINDS.items() if guarantee == "exact"]


def _planned(kind):
    query, limits, guarantee, entry = KINDS[kind]
    q = query()
    return q, stx.plan(q, limits=limits), lean.Guarantee(guarantee), entry


def _same(result, expected):
    np.testing.assert_array_equal(result.value, expected.value)
    np.testing.assert_array_equal(result.status, expected.status)


@pytest.mark.parametrize("kind", KINDS)
def test_one_call_covers_every_kind_of_query(kind, accepted):
    query, plan, guarantee, _ = _planned(kind)
    checked = lean.check(plan, lean_root=LEAN, require="exact")
    assert isinstance(checked, lean.Checked)
    count = len(query) if isinstance(query, tuple) else 1
    # Asking for less never hides the stronger contract that was proved.
    assert checked.outputs == tuple(range(count))
    assert checked.guarantees == (guarantee,) * count
    assert checked.bound_available == (guarantee is lean.Guarantee.BOUND,) * count
    assert accepted == [checked.source]

    # One result for a query and a tuple for a tuple, whichever checker ran.
    results = checked.results(query)
    assert isinstance(results, tuple) == isinstance(query, tuple)
    run = checked.run(query)
    assert len(run.results) == count and run.fingerprint == checked.fingerprint
    expected = stx.results(query, limits=KINDS[kind][1])
    for got in (results if isinstance(query, tuple) else (results,), run.results):
        for x, y in zip(got, expected if isinstance(query, tuple) else (expected,), strict=True):
            _same(x, y)
    for entries in run.bounds:
        assert (entries is None) == (guarantee is lean.Guarantee.EXACT)
    with pytest.raises(TypeError, match="check it again"):
        checked._execution.__reduce__()


@pytest.mark.parametrize("kind", EXACT_ONLY)
def test_default_request_never_settles_for_exact_agreement(kind, unreachable, monkeypatch):
    _, plan, _, _ = _planned(kind)
    with monkeypatch.context() as patch:
        # The refusal comes first. The program is not even lowered.
        patch.setattr(
            _checked._CheckedExecution, "_freeze", lambda *args: pytest.fail("lowered the program")
        )
        for options in ({}, {"require": "bound"}, {"require": lean.Guarantee.BOUND}):
            with pytest.raises(Unsupported, match="no error bound.*require=.exact") as refusal:
                lean.check(plan, lean_root=LEAN, **options)
            assert str(refusal.value).startswith("Outputs [0")
    # Positive control: only the explicit weaker request goes on to Lean.
    monkeypatch.setattr(_checked, "_check", lambda *args: None)
    checked = lean.check(plan, lean_root=LEAN, require="exact")
    assert set(checked.guarantees) == {lean.Guarantee.EXACT}


def test_bound_is_the_default_of_both_entry_points(unreachable):
    for function in (lean.check, lean.plan):
        parameter = inspect.signature(function).parameters["require"]
        assert parameter.default == "bound" and parameter.kind is parameter.KEYWORD_ONLY
    query = _diagonal_solve()
    for require in ("proved", "", None, True):
        for refused in (
            lambda r: lean.check(stx.plan(query), lean_root=LEAN, require=r),
            lambda r: lean.plan(query, lean_root=LEAN, require=r),
        ):
            with pytest.raises(ValueError, match='require must be "bound" or "exact"'):
                refused(require)


@pytest.mark.parametrize(
    "require",
    [np.array(["exact"]), np.array("exact"), ANY, None, 0, 1, ["exact"], ("exact",), b"exact"],
    ids=repr,
)
def test_request_is_read_by_type(require, unreachable):
    # Each of these could otherwise be taken for the weaker contract.
    (_, actions, _, _), (solve, diagonal, _, _) = _planned("actions"), _planned("diagonal")
    for refused in (
        lambda: lean.check(actions, lean_root=LEAN, require=require),
        lambda: lean.check(diagonal, lean_root=LEAN, require=require),
        lambda: lean.plan(solve, lean_root=LEAN, require=require),
    ):
        with pytest.raises(ValueError, match='require must be "bound" or "exact"'):
            refused()


def test_request_accepts_either_spelling(accepted):
    _, plan, _, _ = _planned("actions")
    for require in ("exact", lean.Guarantee.EXACT):
        assert lean.check(plan, lean_root=LEAN, require=require).guarantees[0] == "exact"


def test_one_output_without_a_bound_refuses_the_whole_request(accepted):
    solve = _diagonal_solve()
    queries = solve, stx.apply(solve.operator.operand, np.ones((2, 3)))
    plan = stx.plan(queries)
    for options in ({}, {"outputs": [1]}, {"require": "exact"}):
        with pytest.raises(Unsupported, match="No checker covers outputs") as refusal:
            lean.check(plan, lean_root=LEAN, **options)
        # Each checker gives its own reason.
        assert all(f"As {c._subject}: " in str(refusal.value) for c in _dispatch._CHECKERS)
    with pytest.raises(Unsupported):
        lean.plan(queries, lean_root=LEAN)
    assert not accepted
    # Positive control: the caller can select the output that has a bound.
    checked = lean.check(plan, lean_root=LEAN, outputs=[0])
    assert checked.outputs == (0,) and checked.guarantees == (lean.Guarantee.BOUND,)
    run = checked.run(queries)
    assert run.bounds[0] is not None and run.bounds[1] is None
    assert run.bound_established == ((True,) * 3, None)


@pytest.mark.parametrize("require", ["bound", "exact"])
def test_diagnostic_evidence_satisfies_no_requirement(require, accepted, monkeypatch):
    query = _diagonal_solve()
    plan = stx.plan(query)
    issue = (
        lambda: lean.check(plan, lean_root=LEAN, require=require),
        lambda: lean.plan(query, lean_root=LEAN, require=require),
    )
    for tier in lean.TcbTier:
        monkeypatch.setattr(_checked._CheckedProgram, "_tier", tier)
        for attempt in issue:
            accepted.clear()
            if tier is lean.TcbTier.DIAGNOSTIC:
                with pytest.raises(Unsupported, match="only Diagnostic evidence"):
                    attempt()
                assert not accepted
            else:
                checked = attempt()
                assert accepted and f"tier {tier}" in checked.explain()


def test_failed_column_gets_no_bound(accepted):
    query = _diagonal_solve()
    checked = lean.check(stx.plan(query), lean_root=LEAN)
    good = checked.run(query)
    assert good.bound_established == ((True, True, True),)

    rhs = query.vector.copy()
    rhs[0, 1] = np.nan
    failed = checked.run(stx.solve(query.operator.operand, rhs))
    (result,), (bounds,) = failed.results, failed.bounds
    np.testing.assert_array_equal(result.status, [0, 2, 0])
    assert [b is None for b in bounds] == [False, True, False]
    assert failed.bound_established == ((True, False, True),)
    singular = checked.run(stx.solve(stx.diag(np.array([2.0, 0.0])), query.vector))
    assert singular.bounds == ((None,) * 3,)
    assert singular.bound_established == ((False,) * 3,)
    # The capability is a property of the program. No call changes it.
    assert checked.bound_available == (True,)

    # A bound belongs to one call. New values give new evidence.
    other = checked.run(stx.solve(stx.diag(np.array([8.0, -4.0])), query.vector))
    assert other.bounds[0][0].inverse_norm == Fraction(1, 4)
    assert good.bounds[0][0].inverse_norm == Fraction(1, 2)
    # Neither an ordinary result nor a checked one says that anything was proved.
    claims = {"guarantees", "bound_available", "bound_established", "bounds", "proved", "checked"}
    for r in (*good.results, stx.results(query)):
        assert type(r) is stx.Result and not claims & set(dir(r))


@pytest.mark.parametrize("kind", KINDS)
def test_scope_is_always_displayed(kind, accepted):
    query, plan, guarantee, entry = _planned(kind)
    issued = [lean.check(plan, lean_root=LEAN, require="exact")]
    if entry is not None:
        issued.append(lean.check(plan, lean_root=LEAN, require=guarantee))
    if guarantee is lean.Guarantee.BOUND:
        issued.append(lean.plan(query, lean_root=LEAN))
    for checked in issued:
        for text in (checked.explain(), repr(checked)):
            assert text.endswith(NOT_COVERED)
            for i in checked.outputs:
                assert f"\n{i} | {guarantee} | " in "\n" + text
                assert (
                    f"Output {i}: tier IndependentlyChecked; "
                    "floating-point profile NumPy float64; unmet premises: "
                ) in text
            discharged = kind in ("diagonal", "diagonal pair", "actions", "pencil")
            # Only the solve has kernel premises. The contraction beside it has none.
            both = kind == "tensor and solve"
            assert ("unmet premises: none" in text) == (discharged or both)
            assert ("unmet premises: exact" in text) == (both or not discharged)


def test_unmet_promise_is_reported_where_it_is_used(accepted):
    lines = {}
    for promise in ("base", "sum"):
        plan = stx.plan(_update_pair(promise), limits=SMALL)
        text = lean.check(plan, lean_root=LEAN, require="exact").explain()
        lines[promise] = [x for x in text.splitlines() if x.startswith("Output ")][1:]
    # The runtime tests the base. It cannot establish the promise on the whole sum,
    # which only the determinant needs.
    assert not any("definite" in x for x in lines["base"])
    solve, logdet = lines["sum"]
    assert "definite" not in solve and logdet.endswith("positive definite full matrix")


@pytest.mark.parametrize("kind", DEDICATED)
def test_earlier_entry_points_delegate_with_their_guarantees(kind, accepted, monkeypatch, tmp_path):
    query, plan, guarantee, entry = _planned(kind)
    requests = []

    admit = _dispatch.admit

    def observe(checker, outputs, required):
        requests.append(required)
        admit(checker, outputs, required)

    monkeypatch.setattr(_dispatch, "admit", observe)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        checked = lean.check(plan, lean_root=LEAN, require=guarantee)
        results = checked.results(query)
    assert isinstance(checked, _dispatch.Issued)
    assert requests == [guarantee] and type(checked._execution) is entry
    unified = lean.check(plan, lean_root=LEAN, require=guarantee.value)
    assert isinstance(checked, lean.Checked)
    assert set(checked.guarantees) == {guarantee}
    # The same program, proof and binding, so saved evidence moves between them.
    assert (checked.source, checked.fingerprint) == (unified.source, unified.fingerprint)
    unified.save_evidence(tmp_path / "evidence.json")
    lean.check(plan, lean_root=LEAN, require=guarantee, evidence=tmp_path / "evidence.json")
    assert isinstance(results, tuple) == isinstance(query, tuple)
    for x, y in zip(
        results if isinstance(results, tuple) else (results,),
        unified.run(query).results,
        strict=True,
    ):
        _same(x, y)


def test_earlier_entry_points_never_switch_to_another_checker(unreachable):
    plans = {name: _planned(name)[1] for name in KINDS}
    for name in DEDICATED:
        entry = KINDS[name][3]
        assert entry is not None
        for other, plan in plans.items():
            # The general diagonal checker covers a single solve as well.
            if other == name or (name, other) == ("diagonal pair", "diagonal"):
                continue
            with pytest.raises(Unsupported) as refusal:
                if name == "diagonal":
                    solve_slots(plan._layout)
                else:
                    entry._admits(plan._layout, _checked.selected_outputs(plan._layout, None))
            assert "No checker covers" not in str(refusal.value)
            assert "require=" not in str(refusal.value)


def test_program_is_a_copy_of_the_bound_one(accepted, tmp_path):
    query, plan, _, _ = _planned("actions")
    checked = lean.check(plan, lean_root=LEAN, require="exact")
    checked.save_evidence(tmp_path / "evidence.json")
    bound = json.loads((tmp_path / "evidence.json").read_text())["ssa_sha256"]
    program = checked.program()
    assert program_fingerprint(program, layout=plan._layout) == bound
    object.__setattr__(program, "body", program.body[:-1])
    _same(checked.results(query)[0], stx.results(query)[0])
    frozen = checked._execution._program
    object.__setattr__(frozen, "body", frozen.body[:-1])
    for use in (checked.program, lambda: checked.run(query)):
        with pytest.raises(ValueError, match="changed|unbound"):
            use()


def test_selected_outputs_are_part_of_the_binding(accepted):
    query, plan, _, _ = _planned("actions")
    whole = lean.check(plan, lean_root=LEAN, require="exact")
    second = lean.check(plan, lean_root=LEAN, require="exact", outputs=[1])
    assert second.outputs == (1,) and len(second.guarantees) == 1
    # The proof still covers the whole tuple. The claim and its binding do not.
    assert second.source == whole.source and second.fingerprint != whole.fingerprint
    assert len(second.results(query)) == 2
    for outputs in ([], [2], [0, 0], [True]):
        with pytest.raises(ValueError, match="distinct, in-range"):
            lean.check(plan, lean_root=LEAN, require="exact", outputs=outputs)


def _mixed():
    """A dense action, which has no bound, followed by a diagonal solve, which has one."""
    solve = _diagonal_solve()
    return stx.apply(solve.operator.operand, np.ones((2, 3))), solve


@pytest.mark.parametrize("change", ["outputs", "targets", "actions"])
def test_claims_cannot_move_to_another_output(change, accepted, tmp_path):
    if change == "actions":
        queries, plan, _, _ = _planned("actions")
    else:
        queries = _mixed()
        plan = stx.plan(queries)
    checked = lean.check(
        plan, lean_root=LEAN, outputs=[1], require="exact" if change == "actions" else "bound"
    )
    execution = checked._execution
    statements = (
        lambda: checked.outputs,
        lambda: checked.guarantees,
        lambda: checked.bound_available,
        checked.explain,
        lambda: repr(checked),
        checked.program,
        lambda: checked.run(queries),
        lambda: checked.save_evidence(tmp_path / "evidence.json"),
    )
    # Positive control: every statement names the one selected output.
    assert checked.outputs == (1,) and len(checked.guarantees) == 1
    assert "\n1 | " in checked.explain() and "\n0 | " not in checked.explain()
    run = checked.run(queries)
    assert run.bounds[0] is None and (run.bounds[1] is None) == (change == "actions")

    # `outputs` is derived, so it cannot be assigned apart from the binding.
    with pytest.raises(AttributeError):
        object.__setattr__(execution, "outputs", (0,))
    if change == "targets":
        moved = tuple(replace(target, output=0) for target in execution.targets)
        object.__setattr__(execution, "targets", moved)
        object.__setattr__(execution, "_outputs", (0,))
    else:
        object.__setattr__(execution, "_outputs", (0,))
    for statement in statements:
        with pytest.raises(ValueError, match="differ from the proved targets|changed"):
            statement()


@pytest.mark.parametrize(
    ("kind", "selected", "forged"),
    [
        # Repeating the solve hides the determinant and its unmet premise.
        ("sum", None, (0, 0)),
        ("sum", None, (1, 1)),
        ("actions", None, (1, 0)),
        ("actions", None, (0, 2)),
        ("actions", None, (-1, 0)),
        ("actions", None, (False, True)),
        ("actions", None, (0.0, 1.0)),
        ("actions", None, [0, 1]),
        ("actions", None, ()),
        ("actions", [1], (True,)),
        ("update", None, (False,)),
        ("diagonal pair", None, (0, 0)),
        ("diagonal pair", None, (1, 0)),
        ("diagonal pair", [1], (True,)),
        ("diagonal pair", [1], (np.int64(1),)),
        ("diagonal pair", [1], [1]),
    ],
)
def test_only_one_spelling_of_a_selection_is_bound(kind, selected, forged, accepted, tmp_path):
    if kind == "sum":
        queries, limits, guarantee = _update_pair("sum"), SMALL, "exact"
    else:
        make, limits, guarantee, _ = KINDS[kind]
        queries = make()
    plan = stx.plan(queries, limits=limits)
    checked = lean.check(plan, lean_root=LEAN, outputs=selected, require=guarantee)
    execution = checked._execution
    statements = (
        lambda: checked.outputs,
        lambda: checked.guarantees,
        lambda: checked.bound_available,
        checked.explain,
        lambda: repr(checked),
        checked.program,
        lambda: checked.run(queries),
        lambda: checked.save_evidence(tmp_path / "evidence.json"),
    )
    original = execution._outputs
    object.__setattr__(execution, "_outputs", forged)
    for statement in statements:
        with pytest.raises(ValueError, match="changed"):
            statement()
    # Positive control: the original spelling is accepted again.
    object.__setattr__(execution, "_outputs", original)
    for statement in statements:
        statement()
    assert [type(i) for i in checked.outputs] == [int] * len(original)
    if kind == "sum":
        (logdet,) = [x for x in checked.explain().splitlines() if x.startswith("Output 1:")]
        assert logdet.endswith("positive definite full matrix")


def test_enclosure_keeps_values_apart_from_the_threshold():
    tier = lean.TcbTier.INDEPENDENTLY_CHECKED
    half, one, two = Fraction(1, 2), Fraction(1), Fraction(2)
    both = lean.Enclosure(quantity="x", lower=half, exact=one, upper=two, tcb_tier=tier)
    assert both.threshold is None
    with pytest.raises(ValueError, match="threshold alone"):
        lean.Enclosure(quantity="x", threshold=one, tcb_tier=lean.TcbTier.DIAGNOSTIC)
    for wrong in (
        {"lower": two, "upper": one},
        {"lower": two, "exact": one},
        {"exact": two, "upper": one},
    ):
        with pytest.raises(ValueError, match="lower <= exact <= upper"):
            lean.Enclosure(quantity="x", tcb_tier=tier, **wrong)
    for name in ("exact", "lower", "upper", "threshold"):
        values = {"exact": one, name: 1.0}
        with pytest.raises(TypeError, match=f"{name} must be a Fraction"):
            lean.Enclosure(quantity="x", tcb_tier=tier, **values)
    with pytest.raises(TypeError):
        lean.Enclosure(quantity="x", exact=one)
    for unread in ("IndependentlyChecked", None, lean.Guarantee.BOUND):
        with pytest.raises(TypeError, match="tcb_tier must be a TcbTier"):
            lean.Enclosure(quantity="x", exact=one, tcb_tier=unread)


def test_bounds_state_each_quantity_once(accepted):
    queries = _diagonal_pair()
    solve, product = lean.check(stx.plan(queries), lean_root=LEAN).run(queries).bounds
    column, vector = solve[0], product[0]
    backward, residual, inverse, forward, componentwise = column.enclosures
    # Only the backward error was compared with a threshold. The theorem turns a
    # passed comparison into an upper bound.
    assert backward.upper == backward.threshold == column.joint_backward
    assert residual.exact == column.residual_squared and inverse.exact == column.inverse_norm
    # The same quantity is also known exactly, so it stays one claim.
    assert forward.upper == column.forward_squared and forward.exact == column.forward_squared_exact
    assert componentwise.exact == column.componentwise_backward and componentwise.upper is None
    norm, local, total = vector.enclosures
    assert (norm.upper, local.exact, total.upper) == (
        vector.norm_upper,
        vector.local_error,
        vector.error,
    )
    assert total.exact == vector.direct_error
    # Only the output was compared with the query.
    assert {operand.enclosures[2].exact for operand in vector.operands} == {None}
    others = residual, inverse, forward, componentwise, norm, local, total
    assert all(claim.threshold is None for claim in others)
    assert {claim.tcb_tier for claim in (backward, *others)} == {lean.TcbTier.INDEPENDENTLY_CHECKED}
    assert {f.name for f in fields(column)} == {
        "factor_slots",
        "rhs_slot",
        "column",
        "joint_backward",
        "residual_squared",
        "inverse_norm",
        "componentwise_backward",
        "row_errors",
    }


def _with_body(plan, body):
    program = replace(plan._program, body=tuple(body))
    return replace(plan, _assembled=replace(plan._assembled, program=program))


@pytest.mark.parametrize("spelling", [0.0, False], ids=["float", "bool"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_status_literal_keeps_its_type(kind, spelling, unreachable):
    # 0.0 and False equal the OK status in Python. Neither is the recorded code.
    _, plan, guarantee, _ = _planned(kind)
    body, changed = [], 0
    for ins in plan._program.body:
        static = dict(ins.static)
        if ins.op == "constant" and static["dtype"] == np.dtype("int32") and static["value"] == 0:
            ins = replace(ins, static=tuple({**static, "value": spelling}.items()))
            changed += 1
        body.append(ins)
    assert changed
    with pytest.raises(Unsupported):
        lean.check(_with_body(plan, body), lean_root=LEAN, require=guarantee)


@pytest.mark.parametrize("kind", KINDS)
def test_an_instruction_without_a_result_is_refused(kind, unreachable):
    # Nothing can read it, so no proof mentions it. An execution would still run it.
    _, plan, guarantee, _ = _planned(kind)
    body = plan._program.body
    with pytest.raises(Unsupported, match="without a result"):
        lean.check(
            _with_body(plan, (*body, replace(body[-1], outputs=()))),
            lean_root=LEAN,
            require=guarantee,
        )


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["diagonal pair", "actions"])
def test_lean_accepts_the_unified_check(kind, lean_library, tmp_path):
    query, plan, guarantee, _ = _planned(kind)
    checked = lean.check(plan, lean_root=LEAN, require=guarantee)
    assert checked.guarantees == (guarantee,) * 2
    run = checked.run(query)
    for result in run.results:
        np.testing.assert_array_equal(result.status, np.zeros_like(result.status))
    if guarantee is lean.Guarantee.BOUND:
        assert run.bound_established == ((True, True), (True,))
    evidence = tmp_path / "evidence.json"
    checked.save_evidence(evidence)
    stx.serialization.save_plan(plan, tmp_path / "plan.json")
    restored = stx.serialization.load_plan(tmp_path / "plan.json")
    again = lean.check(restored, lean_root=LEAN, require=guarantee, evidence=evidence)
    assert again.fingerprint == checked.fingerprint


@pytest.mark.slow
def test_lean_rejects_a_wrong_program_in_the_unified_check(lean_library):
    a, b, x = np.eye(3), np.eye(3), np.ones(3)
    plan = stx.plan((stx.apply(stx.dense(a), x), stx.apply(stx.dense(b), x)))
    program = replace(plan._program, results=plan._program.results[::-1])
    wrong = replace(plan, _assembled=replace(plan._assembled, program=program))
    with pytest.raises(ProofRejected, match="check program query outputs"):
        lean.check(wrong, lean_root=LEAN, require="exact")


@pytest.mark.slow
def test_unified_check_example(lean_library, monkeypatch):
    monkeypatch.chdir(LEAN.parent)
    page = LEAN.parent / "docs/concepts/lean-proofs.md"
    block = page.read_text().split("## Checking an existing plan", 1)[1]
    example = block.split("```py\n", 1)[1].split("```", 1)[0]
    scope = {}
    exec(compile(example, str(page), "exec"), scope)
    assert scope["run"].results[0].value[0, 0] == 3
    assert "tier IndependentlyChecked" in scope["agreed"].explain()


@pytest.mark.parametrize("with_product", [False, True])
def test_mutating_rhs_cannot_certify_a_different_solve(accepted, monkeypatch, with_product):
    queries = _diagonal_pair() if with_product else (_diagonal_solve(),)
    original = queries[0].vector.copy()
    checked = lean.check(stx.plan(queries), lean_root=LEAN)
    before = checked.run(queries)
    execute = _checked.run

    def overwrite(program, inputs, backend, **kwargs):
        rhs = inputs[before.bounds[0][0].rhs_slot]
        rhs[:, 0] = 0
        return execute(program, inputs, backend, **kwargs)

    monkeypatch.setattr(_checked, "run", overwrite)
    after = checked.run(queries)
    np.testing.assert_array_equal(queries[0].vector, original)
    assert after.bounds[0][0] is None
    assert after.results[0].status[0] == stx.Status.UNRESOLVED
    assert np.isnan(after.results[0].value[:, 0]).all()
    assert after.bounds[0][1:] == before.bounds[0][1:]
    assert after.bounds[1:] == before.bounds[1:]


@pytest.mark.slow
@pytest.mark.parametrize("product", ["matmul", "kronecker"])
def test_checked_scope_after_factoring_nonadjacent_summands(product, lean_library):
    from structax.generic.identities import factor_out_kronecker, factor_out_product
    from structax.interop.lean._templates import checked_imports

    def matrix(m, n):
        return np.arange(m * n, dtype=float).reshape(m, n)

    if product == "matmul":
        a, b, c, d = matrix(5, 2), matrix(2, 7), matrix(5, 7), matrix(2, 7)
        left = stx.dense(a)
        op = left @ stx.dense(b) + stx.dense(c) + left @ stx.dense(d)
        expected = factor_out_product
        dense = a @ b + c + a @ d
        statement = """
example (A : Matrix (Fin 5) (Fin 2) ℝ) (B D : Matrix (Fin 2) (Fin 7) ℝ)
    (C : Matrix (Fin 5) (Fin 7) ℝ) : A * B + C + A * D = A * (B + D) + C := by
"""
    else:
        a, b, c, d = matrix(4, 4), matrix(3, 3), matrix(12, 12), matrix(3, 3)
        left = stx.dense(a)
        op = stx.kron(left, stx.dense(b)) + stx.dense(c) + stx.kron(left, stx.dense(d))
        expected = factor_out_kronecker
        dense = np.kron(a, b) + c + np.kron(a, d)
        statement = """
open scoped Kronecker
example (A : Matrix (Fin 4) (Fin 4) ℝ) (B D : Matrix (Fin 3) (Fin 3) ℝ)
    (C : Matrix (Fin 4 × Fin 3) (Fin 4 × Fin 3) ℝ) :
    A ⊗ₖ B + C + A ⊗ₖ D = A ⊗ₖ (B + D) + C := by
"""
    x = np.ones(op.shape[1])
    query = stx.apply(op, x)
    plan = stx.plan(query)
    (step,) = plan.rewrite_steps
    assert step.rule is expected and step.rule.proof in lean.theorems()
    # Validate the selected rule even where the executable checker lacks this rewrite.
    source = (
        checked_imports("Algebra") + statement + f"  rw [{step.rule.proof}.1, add_right_comm]\n"
    )
    _checked._check(source + _checked._CONFIRM, _checked._environment(LEAN), 120)
    np.testing.assert_array_equal(plan(query), dense @ x)
    if product == "kronecker":
        with pytest.raises(Unsupported, match="No checked dense action for Kronecker"):
            lean.check(plan, require="exact", lean_root=LEAN)
    else:
        unfactored = stx.plan(query, rules=stx.api.default_rules.without(expected.name))
        checked = lean.check(unfactored, require="exact", lean_root=LEAN)
        np.testing.assert_array_equal(checked.results(query).value, dense @ x)


@pytest.mark.slow
def test_checked_singleton_solve_requires_a_nonzero_divisor(lean_library):
    d = np.array([3.0])
    query = stx.solve(stx.diag(d), np.ones((1, 1)))
    checked = lean.check(stx.plan(query), lean_root=LEAN)
    assert "theorem checked : Solves entry status" in checked.source
    assert "theorem kernel : Structax.IR.MBridge.Solve.Kernel entry" in checked.source
    run = checked.run(query)
    assert run.bound_established == ((True,),)
    np.testing.assert_array_equal(run.results[0].value, [[1 / 3]])
    d[0] = 0
    failed = checked.run(query)
    assert failed.bounds == ((None,),)
    np.testing.assert_array_equal(failed.results[0].status, [2])
    assert np.isnan(failed.results[0].value).all()


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["unused", "axiom", "definition"])
def test_checked_solve_audits_the_bound_theorem(kind, lean_library, monkeypatch):
    emit = _checked.solve_source

    def altered(layout, program):
        source = emit(layout, program)
        if kind == "unused":
            return source + "\ntheorem weakened (extra : False) : True := trivial\n"
        if kind == "axiom":
            return source.replace(
                "theorem bounded :", "axiom illicit : ∀ p : Prop, p\ntheorem bounded :"
            ).replace("bounds_of_solve checked", "illicit _")
        return source.replace("theorem bounded :", "def bounded :")

    monkeypatch.setattr(_checked, "solve_source", altered)
    reason = {
        "unused": "Variable name `extra` is not explicitly referenced",
        "axiom": "unexpected dependency illicit",
        "definition": "expected theorem bounded",
    }[kind]
    with pytest.raises(ProofRejected, match=reason):
        lean.check(stx.plan(_diagonal_solve()), lean_root=LEAN)
