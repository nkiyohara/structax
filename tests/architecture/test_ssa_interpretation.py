"""Cross-check expanded and let-bound SSA entries against independent index equations."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from structax.errors import Unsupported
from structax.interop.lean import _ssa
from structax.interop.lean._ssa import _program_terms
from structax.interop.lean._tensor import _Scalar, _Tensor
from structax.ir import Instruction, Output, Program, Value
from structax.kernels.cost import Poly, Work

LEAN = Path(__file__).resolve().parents[2] / "lean"


def value(shape, dtype="float64"):
    return Value(tuple(map(Poly.constant, shape)), np.dtype(dtype))


def program(inputs, instructions):
    body = tuple(
        Instruction(name, args, tuple(attributes.items()), (out,), Work())
        for name, args, attributes, out in instructions
    )
    return Program(inputs, body, (Output(body[-1].outputs[0], value((), "int32")),))


def expanded(ir):
    def tensor(x):
        return _Tensor(
            tuple(map(int, x.shape)),
            lambda i: _Scalar(f"(x0 {' '.join(map(str, i))})"),
            x.dtype.kind == "c",
        )

    resolve, _ = _program_terms(ir.body, {x: lambda x=x: tensor(x) for x in ir.inputs})
    return resolve(ir.results[0].value)


class _FiniteSums(_ssa._Coordinates):
    """Leave sums to Lean so that reduction order is observable even over the reals."""

    def reduce(self, out, x, dimensions, axes, positions):
        def entry(index):
            source = {i: index[j] for i, j in positions.items()}
            source.update({i: f"j{i}" for i in axes})
            sums = "".join(f"∑ j{i} : Fin {dimensions[i]}, " for i in axes)
            return _Scalar(sums + x.at(tuple(source[i] for i in range(len(dimensions)))).text)

        return _Tensor(tuple(map(int, out.shape)), entry)


def let_bound(ir):
    """Materialize each live decoder result once as a small table of Lean entries."""
    definitions, inputs, names = [], set(), {}

    def reference(x, name):
        names[x] = name

        def entry(index):
            return _Scalar(" ".join([name, *map(str, index)]))

        return _Tensor(tuple(map(int, x.shape)), entry)

    def bind(x, name):
        inputs.add(x)
        return reference(x, name)

    def lower(ins, out, read, instructions):
        tensor = _ssa.interpret(_FiniteSums(), ins, out, read, instructions)

        def table(index):
            if len(index) == len(tensor.shape):
                return tensor.at(index).text
            entries = (table((*index, i)) for i in range(tensor.shape[len(index)]))
            return "![" + ", ".join(entries) + "]"

        name = f"v{len(definitions)}"
        field = " → ".join([*(f"Fin {n}" for n in tensor.shape), "𝕜"])
        definitions.append(f"    let {name} : {field} := {table(())}\n")
        return reference(out, name)

    bindings = {x: lambda x=x, i=i: bind(x, f"x{i}") for i, x in enumerate(ir.inputs)}
    resolve, instructions = _ssa._ssa_reader(ir.body, bindings, lower)
    result = _ssa._successful_value(ir.results[0], instructions)
    resolve(result)
    return inputs, definitions, names[result]


@pytest.mark.parametrize(
    "op,shapes,attrs,result,reason",
    [
        ("sum", [(2, 3)], {"axis": (-1, 1)}, (2,), "repeated axis"),
        ("sum", [(2, 3)], {"axis": -3}, (2,), "outside"),
        ("sum", [(2, 3)], {"axis": 0, "keepdims": True}, (3,), "reduction shape"),
        ("add", [(2, 3), (2,)], {}, (2, 3), "incompatible pointwise"),
        ("mul", [(2, 3), (3,)], {}, (3, 2), "mul shape"),
        ("matmul", [(2, 3), (2,)], {}, (2,), "incompatible exact matrix product"),
        ("transpose", [(2, 3)], {}, (2, 3), "transpose shape"),
        ("diagonal", [(2, 3)], {"offset": -1}, (2,), "diagonal shape"),
        ("broadcast_to", [(2, 3)], {"shape": (3,)}, (3,), "broadcast shape"),
        ("moveaxis", [(2, 3)], {"source": 2, "destination": 0}, (2, 3), "outside"),
        ("reshape", [(2, 3)], {"shape": (4,)}, (4,), "invalid exact reshape"),
        ("reshape", [(2, 3)], {"shape": (-1, 3)}, (3, 2), "reshape shape"),
        ("reshape", [(2, 3)], {"shape": (-1, -1)}, (3, 2), "ambiguous"),
        ("squeeze", [(2, 3)], {"axis": 0}, (6,), "singleton"),
        ("broadcast_to", [(1, 3)], {"shape": (4, 3)}, (3, 3), "broadcast_to shape"),
        ("expand_dims", [(2, 3)], {"axis": -1}, (1, 2, 3), "expand_dims shape"),
        ("eye", [], {"n": 2}, (3, 3), "eye shape"),
        ("sub", [(2, 3)], {}, (2, 3), "expected 2 value operands"),
    ],
)
def test_both_renderers_reject_invalid_dimensions(op, shapes, attrs, result, reason):
    inputs = tuple(map(value, shapes))
    ir = program(inputs, [(op, inputs, attrs, value(result))])
    for render in (expanded, let_bound):
        with pytest.raises(Unsupported, match=reason):
            render(ir)


@pytest.mark.parametrize(
    "op,src,dst,attrs,reason",
    [
        ("astype", "complex64", "float32", {}, "complex-to-real"),
        ("astype", "float32", "int32", {}, "discrete"),
        ("astype", "float32", "float64", {"dtype": "complex64"}, "declared dtype"),
        ("guard", "complex64", "float32", {}, "guard cannot change"),
        ("neg", "complex64", "float32", {}, "result field"),
        ("transpose", "float64", "float32", {}, "changes dtype"),
    ],
)
def test_both_renderers_reject_invalid_fields(op, src, dst, attrs, reason):
    x = value((2, 2), src)
    ir = program((x,), [(op, (x,), attrs, value((2, 2), dst))])
    for render in (expanded, let_bound):
        with pytest.raises(Unsupported, match=reason):
            render(ir)


def test_literal_uses_recorded_float32_bits_and_no_entries_of_like():
    x = value((7,))
    like = value((7,))
    ir = program(
        (x,),
        [
            ("log", (x,), {}, like),
            ("constant", (like,), {"value": 0.1, "dtype": "float32"}, value((), "float32")),
        ],
    )
    # IEEE binary32 encoding 0x3dcccccd.
    expected = "((13421773 : 𝕜) / 134217728)"
    assert expanded(ir).at(()).text == expected
    inputs, definitions, term = let_bound(ir)
    assert inputs == set()
    assert definitions == [f"    let {term} : 𝕜 := {expected}\n"]
    # The unsupported producer must be rejected as soon as its entries become live.
    live = program((x,), [("log", (x,), {}, like)])
    for render in (expanded, let_bound):
        with pytest.raises(Unsupported, match="kernel log"):
            render(live)


def test_shared_operand_has_one_definition_and_cannot_be_redefined():
    x, y, out = (value((2,)) for _ in range(3))
    negate = ("neg", (x,), {}, y)
    add = ("add", (y, y), {}, out)
    inputs, definitions, _ = let_bound(program((x,), [negate, add]))
    assert inputs == {x}
    assert len(definitions) == 2
    assert "(v0 1 + v0 1)" in definitions[1]
    for render in (expanded, let_bound):
        with pytest.raises(Unsupported, match="more than one definition"):
            render(program((x,), [negate, negate, add]))


def test_finite_literal_that_overflows_its_storage_is_rejected():
    ir = program((), [("constant", (), {"value": 1e60}, value((), "float32"))])
    for render in (expanded, let_bound):
        with pytest.raises(Unsupported, match="nonfinite"):
            render(ir)


@pytest.mark.slow
def test_compiled_renderings_agree_with_the_index_equation(lean_library, tmp_path):
    a, t = value((2, 3)), value((3, 2))
    d, column = value((2,)), value((2, 1))
    shifted, total = value((2, 3)), value((1, 3))
    rows, out = value((2, 3)), value((2, 3))
    ir = program(
        (a,),
        [
            ("transpose", (a,), {}, t),
            ("diagonal", (t,), {"offset": -1}, d),
            ("expand_dims", (d,), {"axis": -1}, column),
            ("add", (a, column), {}, shifted),
            ("sum", (shifted,), {"axis": -2, "keepdims": True}, total),
            ("broadcast_to", (total,), {"shape": (2, 3)}, rows),
            ("add", (rows, rows), {}, out),
        ],
    )
    inputs, definitions, result = let_bound(ir)
    assert inputs == {a}
    assert len(definitions) == len(ir.body)
    entries = expanded(ir)
    source = "import Structax\nopen scoped Matrix\n"
    matrix = "Matrix (Fin 2) (Fin 3) ℝ"
    for i, j in np.ndindex((2, 3)):
        expected = f"2 * ((x0 0 {j} + x0 0 1) + (x0 1 {j} + x0 1 2))"
        name = f"at_{i}_{j}"
        source += f"def {name} (x0 : {matrix}) : Prop :=\n"
        source += "".join(definitions).replace("𝕜", "ℝ")
        source += f"    {expected} = {result} {i} {j}\n"
        source += f"example (x0 : {matrix}) : {name} x0 := by\n"
        source += f"  simp [{name}, Fin.sum_univ_two]\n  ring\n"
        source += f"example (x0 : {matrix}) : {entries.at((i, j)).text} = {expected} := by ring\n"
    checked = check_lean(tmp_path / "Entries.lean", source)
    assert checked.returncode == 0, checked.stdout + checked.stderr


@pytest.mark.slow
def test_symbolic_ignored_axes_after_a_multiaxis_reduction(lean_library, tmp_path):
    a, moved = value((2, 3, 2)), value((3, 2, 2))
    total, ones, shifted = (value((1, 2, 1)) for _ in range(3))
    squeezed, out = value((1, 2)), value((3, 1, 2))
    ir = program(
        (a,),
        [
            ("moveaxis", (a,), {"source": (0, 2), "destination": (2, 1)}, moved),
            ("sum", (moved,), {"axis": (-3, -1), "keepdims": True}, total),
            ("ones", (), {"shape": (1, 2, 1)}, ones),
            ("add", (total, ones), {}, shifted),
            ("squeeze", (shifted,), {"axis": -1}, squeezed),
            ("broadcast_to", (squeezed,), {"shape": (3, 1, 2)}, out),
        ],
    )
    inputs, definitions, result = let_bound(ir)
    assert inputs == {a}
    assert len(definitions) == len(ir.body)
    expected = "(fun (_ : Fin 3) (_ : Fin 1) (k : Fin 2) ↦ (∑ j, ∑ i, x0 i j k) + 1)"

    def equation(lhs):
        source = "import Structax\nexample (x0 : Fin 2 → Fin 3 → Fin 2 → ℝ) :\n"
        source += "".join(definitions).replace("𝕜", "ℝ")
        source += f"    {lhs} = {result} := by\n"
        source += "  funext a b c\n  fin_cases a <;> fin_cases b <;> fin_cases c <;>\n"
        return source + "    simp only [Fin.sum_univ_three, Fin.sum_univ_two] <;> rfl\n"

    checked = check_lean(tmp_path / "Reductions.lean", equation(expected))
    assert checked.returncode == 0, checked.stdout + checked.stderr
    # The first and last dimensions have the same size. Types alone cannot catch a swap.
    swapped = equation(expected.replace("x0 i j k", "x0 k j i"))
    rejected = check_lean(tmp_path / "Swapped.lean", swapped)
    assert rejected.returncode != 0
    assert "Tactic `rfl` failed" in rejected.stdout + rejected.stderr


def check_lean(file, source):
    file.write_text(source)
    return subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", file],
        cwd=LEAN,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_renderers_use_shared_decoder(monkeypatch):
    from structax.interop.lean import _operations, _ssa

    assert _ssa.interpret is _operations.interpret
    x = value((2, 2))
    ir = program((x,), [("matmul", (x, x), {}, value((2, 2)))])
    for render in (expanded, let_bound):
        render(ir)

    def refuse(terms, instruction, *args):
        raise Unsupported(f"shared decoder refused {instruction.op}")

    monkeypatch.setattr(_ssa, "interpret", refuse)
    for render in (expanded, let_bound):
        with pytest.raises(Unsupported, match="shared decoder refused matmul"):
            render(ir)
