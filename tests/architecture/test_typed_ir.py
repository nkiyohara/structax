"""Exercise scoped programs, independently lowered queries and column behavior."""

import subprocess
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import _actions, _checked, _dispatch
from structax.planner.verification import ProofRejected

ROOT = Path(__file__).resolve().parents[2] / "lean"


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def _compile(path, source):
    path.write_text(source)
    return subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", path],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
    )


def _alter(plan, program):
    return replace(plan, _assembled=replace(plan._assembled, program=program))


def _replace_operation(program, name, change):
    body = list(program.body)
    index = next(i for i, op in enumerate(body) if op.op == name)
    body[index] = change(body[index])
    return replace(program, body=tuple(body))


def _shared(a, b, x):
    left, right = stx.dense(a), stx.dense(b)
    return stx.apply(left @ right, x), stx.apply(right, x)


@pytest.mark.slow
def test_dense_action_example(lean_library, monkeypatch):
    monkeypatch.chdir(ROOT.parent)
    page = ROOT.parent / "docs/concepts/lean-proofs.md"
    block = page.read_text().split("## Checking dense actions before execution", 1)[1]
    example = block.split("```py\n", 1)[1].split("```", 1)[0]
    scope = {}
    exec(compile(example, str(page), "exec"), scope)
    assert isinstance(scope["checked"]._execution, _actions.CheckedActions)
    assert scope["checked"].source.count(".bind (.mul") == 2


@pytest.mark.slow
def test_reloaded_shared_program_preserves_column_failures(lean_library, tmp_path, monkeypatch):
    a = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
    b = np.array([[2.0, 1.0], [3.0, 4.0], [5.0, 7.0]])
    x = np.array([[1.0, 0.0, 2.0], [4.0, 3.0, 1.0]])
    plan = stx.plan(_shared(a, b, x))
    stx.serialization.save_plan(plan, tmp_path / "plan.json")
    restored = stx.serialization.load_plan(tmp_path / "plan.json")
    checked = lean.check(restored, lean_root=ROOT, require="exact")
    assert checked.source.count(".bind (.mul") == 2
    assert "sound program query outputs" in checked.source
    assert "sorry" not in checked.source and "native_decide" not in checked.source
    calls = []
    execute = _actions.run

    def observe(program, arrays, backend):
        calls.append(program)
        return execute(program, arrays, backend)

    monkeypatch.setattr(_actions, "run", observe)
    a[0, 0] = 4.0
    left, right = checked.results(_shared(a, b, x))
    assert isinstance(checked, _dispatch.Issued)
    assert len(calls) == 1 and calls[0] is checked._execution._program
    np.testing.assert_array_equal(left.value, (a @ b) @ x)
    np.testing.assert_array_equal(right.value, b @ x)
    np.testing.assert_array_equal(left.status, [0, 0, 0])
    x[0, 1] = np.inf
    with np.errstate(invalid="ignore"):
        left, right = checked.results(_shared(a, b, x))
    for record, op in ((left, a @ b), (right, b)):
        np.testing.assert_array_equal(record.status, [0, 2, 0])
        assert record.status_axes == ("column",)
        assert np.isnan(record.value[:, 1]).all()
        np.testing.assert_array_equal(record.value[:, ::2], op @ x[:, ::2])
    # Changing the RHS alias pattern would invalidate the shared computation.
    with pytest.raises(ValueError, match="query differs"):
        checked.results((_shared(a, b, x)[0], stx.apply(stx.dense(b), x.copy())))
    assert len(calls) == 2


@pytest.mark.slow
def test_complex_orientation_and_rounded_weight(lean_library):
    a = np.array([[1 + 1j, 3], [1j, -2j], [4, 5 - 1j]], dtype=np.complex64)
    b = np.array([[1, 2, 4j], [3j, 4, 1]], dtype=np.complex64)
    x = np.array([1 + 1j, 3, 2], dtype=np.complex64)
    q = stx.apply(0.1 * stx.dense(a).H + stx.dense(b), x)
    checked = lean.check(stx.plan(q), lean_root=ROOT, require="exact")
    assert "(13421773 / 134217728)" in checked.source
    result = checked.results(q)
    assert result.value.dtype == np.complex64 and result.status == 0
    np.testing.assert_array_equal(result.value, np.float32(0.1) * (a.conj().T @ x) + b @ x)


@pytest.mark.slow
def test_symbolic_size_needs_no_coordinate_expansion(lean_library):
    a = np.arange(400.0).reshape(20, 20)
    x = np.arange(20.0)
    query = stx.apply(stx.dense(a), x)
    checked = lean.check(stx.plan(query), lean_root=ROOT, require="exact")
    assert checked.source.count(".bind (.mul") == 1
    assert "Agrees program" in checked.source
    assert "fin_cases" not in checked.source
    result = checked.results(query)
    np.testing.assert_array_equal(result.value, a @ x)
    assert result.status == 0
    assert isinstance(checked, _dispatch.Issued)
    p = checked._execution._program
    object.__setattr__(p, "body", p.body[:-1])
    with pytest.raises(ValueError, match="changed|unbound"):
        checked.results(query)


def _two_roots():
    # All values agree on this sample. Their input identities are independent.
    a, b, x = np.eye(3), np.eye(3), np.ones(3)
    return stx.plan((stx.apply(stx.dense(a), x), stx.apply(stx.dense(b), x)))


def _mutations(program):
    first, second = program.results
    yield "order", replace(program, results=(second, first))
    yield "status", replace(program, results=(replace(first, status=second.status), second))
    yield (
        "operand",
        _replace_operation(
            program, "matmul", lambda ins: replace(ins, inputs=(program.inputs[2], ins.inputs[1]))
        ),
    )
    yield (
        "finite",
        _replace_operation(
            program, "isfinite", lambda ins: replace(ins, inputs=(program.inputs[1],))
        ),
    )
    yield (
        "failure",
        _replace_operation(program, "check", lambda ins: replace(ins, static=(("otherwise", 1),))),
    )

    for name in ("guard", "mask"):
        p = deepcopy(program)
        first, second = p.results
        mask = next(i for i in p.body if i.outputs == (second.value,))
        if name == "guard":
            op = next(i for i in p.body if i.outputs == (mask.inputs[1],))
            object.__setattr__(op.outputs[0], "guards", (first.status,))
            object.__setattr__(second.value, "guards", (first.status,))
            changed = replace(op, inputs=(op.inputs[0], first.status))
        else:
            op = next(i for i in p.body if i.outputs == mask.inputs[:1])
            changed = replace(op, inputs=(first.status, op.inputs[1]))
        yield name, replace(p, body=tuple(changed if i is op else i for i in p.body))
    p = deepcopy(program)
    product = next(i for i in p.body if i.op == "matmul")
    (v,) = product.outputs
    temp = replace(v)
    doubled = replace(product, op="add", inputs=(temp, temp))
    first_ops = list(p.body)
    location = first_ops.index(product)
    first_ops[location : location + 1] = [replace(product, outputs=(temp,)), doubled]
    yield "double", replace(p, body=tuple(first_ops))


@pytest.mark.slow
def test_lean_decides_false_on_modified_final_programs(lean_library, tmp_path):
    """The mutations must elaborate and reduce to false. A compiler failure cannot pass."""
    plan = _two_roots()
    program = plan._program
    cases = [("original", program, True), *((name, p, False) for name, p in _mutations(program))]
    chunks = ["import Structax.IR\nopen Structax.IR\n"]
    assert {name for name, _, _ in cases} == {
        "original",
        "order",
        "status",
        "operand",
        "finite",
        "failure",
        "guard",
        "mask",
        "double",
    }
    for name, candidate, expected in cases:
        _checked._bindings(candidate, _actions.CheckedActions._primitives)
        source = _actions._source(plan._layout, candidate)
        definitions = source.split("open Structax.IR\n", 1)[1].split("theorem checked", 1)[0]
        query = definitions.partition("def scope")[0]
        if name == "original":
            specification = query
        assert "def query" in query and query == specification
        chunks.append(f"namespace Case_{name}\n{definitions}")
        answer = str(expected).lower()
        chunks.append(f"example : check program query outputs = {answer} := by decide +kernel\n")
        chunks.append(f"end Case_{name}\n")
    result = _compile(tmp_path / "Decisions.lean", "".join(chunks))
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_wrong_output_order_cannot_issue_an_executable(lean_library):
    plan = _two_roots()
    swapped = replace(plan._program, results=plan._program.results[::-1])
    with pytest.raises(ProofRejected, match="check program query outputs"):
        lean.check(_alter(plan, swapped), lean_root=ROOT, require="exact")


@pytest.mark.parametrize("mutation", ["column", "nan", "guard", "constant", "dtype", "scope"])
def test_malformed_boundary_is_rejected_before_lean(mutation, monkeypatch):
    def unexpected(*args):
        pytest.fail("malformed SSA reached Lean")

    monkeypatch.setattr(_checked, "_check", unexpected)
    q = stx.apply(stx.dense(np.eye(2)), np.ones((2, 2)))
    plan = stx.plan(q)
    p = deepcopy(plan._program)
    if mutation == "column":
        p = _replace_operation(p, "all", lambda i: replace(i, static=(("axis", (1,)),)))
    elif mutation == "scope":
        object.__setattr__(p.results[0].status, "per_column", False)
    elif mutation == "nan":
        sentinel = next(i.inputs[2] for i in p.body if i.outputs == (p.results[0].value,))
        p = replace(
            p,
            body=tuple(
                replace(i, static=(("dtype", sentinel.dtype), ("value", 0.0)))
                if i.outputs == (sentinel,)
                else i
                for i in p.body
            ),
        )
    elif mutation == "guard":
        p = _replace_operation(p, "guard", lambda i: replace(i, inputs=i.inputs[:1]))
    elif mutation == "constant":
        p = _replace_operation(
            p,
            "constant",
            lambda i: replace(i, static=(("dtype", i.outputs[0].dtype), ("value", 1))),
        )
    else:
        op = next(i for i in p.body if i.op == "matmul")
        object.__setattr__(op.outputs[0], "dtype", np.dtype("float32"))
    with pytest.raises(Unsupported):
        lean.check(_alter(plan, p), lean_root=ROOT, require="exact")


def test_unsupported_input_contracts_have_no_fallback():
    x = np.ones(3)
    for q in (stx.apply(stx.diag(x), x), stx.apply(stx.dense(np.eye(3)), x.astype(np.float32))):
        with pytest.raises(Unsupported):
            lean.check(stx.plan(q), lean_root=ROOT, require="exact")


@pytest.mark.slow
def test_consume_agreement_as_matrix_and_column_equalities(lean_library, tmp_path):
    # Independently spell out the promised conclusion using ordinary matrices.
    a, b, x = np.ones((3, 4)), np.ones((4, 2)), np.ones((2, 2))
    plan = stx.plan(stx.apply(stx.dense(a) @ stx.dense(b), x))
    source = _actions._source(plan._layout, plan._program)
    witness = """

section
variable (a : Matrix (Fin 3) (Fin 4) ℝ) (b : Matrix (Fin 4) (Fin 2) ℝ)
  (x : Matrix (Fin 2) (Fin 2) ℝ) (finite : ℕ → Bool)

def data : Env (Val ℝ) inputs :=
  Env.bind (Env.bind (Env.bind (fun r => nomatch r) x) b) a

example : a * (b * x) = a * b * x :=
  (checked (data a b x) (fun _ _ => true)).1

example (j : Fin 2) :
    let code := if finite j.val then 0 else 2
    (⟨code, code, if code = 0 then some (fun i => (a * (b * x)) i j) else none⟩ : Column ℝ 3) =
      if finite j.val then ⟨0, 0, some (fun i => (a * b * x) i j)⟩ else ⟨2, 2, none⟩ :=
  (checked (data a b x) (fun _ i => finite i.val)).2.1 j
end
"""
    result = _compile(tmp_path / "Matrices.lean", source + witness)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_out_of_scope_and_wrong_rank_cannot_elaborate(lean_library, tmp_path):
    inputs = """import Structax.IR
open Structax.IR
def inputs : List Shape := [⟨2, some 2⟩, ⟨2, none⟩]
"""
    # A vector cannot be used as a one-column matrix. An out-of-range slot
    # cannot be silently reduced modulo the number of inputs.
    for name, declaration, reason in [
        ("Rank", "def bad : Ref inputs ⟨2, some 1⟩ := reg inputs 1", "Type mismatch"),
        ("Range", "def bad := reg inputs 2", "is false"),
    ]:
        result = _compile(tmp_path / f"{name}.lean", inputs + declaration + "\n")
        assert result.returncode != 0
        assert reason in result.stdout + result.stderr, result.stdout + result.stderr
