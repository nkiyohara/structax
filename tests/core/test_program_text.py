"""Display-only SSA for plans and compute functions."""

import inspect
import subprocess
from html import escape

import numpy as np
import pytest

import structax as stx
from structax import ir
from structax.api import plans
from structax.serialization import plan_summary

OMITTED = '// checks omitted: use checks="full"\n'


@stx.compute
def terms(d, *, rhs):
    matrix = stx.diag(d, stx.positive_definite)
    return {"x": stx.solve(matrix, rhs), "logdet": stx.logdet(matrix)}


@pytest.fixture
def plan():
    with stx.use_backend("numpy"):
        yield terms.plan(np.arange(3.0) + 1, rhs=np.ones(3))


def test_program_text_is_an_ir_export_only():
    assert "ProgramText" in ir.__all__
    assert len(stx.__all__) == 209
    assert "ProgramText" not in stx.__all__
    assert not hasattr(stx, "ProgramText")


def test_program_matches_diagram_options_and_pretty_printer(plan):
    options = dict(inspect.signature(plan.diagram).parameters)
    del options["format"]
    assert inspect.signature(plan.program).parameters == options
    text = plan.program()
    assert isinstance(text, ir.ProgramText)
    assert not hasattr(text, "_program")
    assert str(text) == text.source == plan.program(checks="summary").source
    assert text.source.startswith(OMITTED + "program(")
    assert "return (x=" in text.source and "logdet=" in text.source
    assert "status=" not in text.source
    labels = dict(input_names=["diagonal", "b"], output_names=["solution", "det"])
    assert plan.program(**labels).source == OMITTED + ir.format_program(plan._program, **labels)
    full = plan.program(checks="full", **labels)
    assert full.source == ir.format_program(plan._program, show_checks=True, **labels)
    assert "status=" in full.source and "backward_error=" in full.source


def test_program_returns_only_requested_outputs():
    with stx.use_backend("numpy"):
        plan = stx.plan(stx.solve(stx.dense(np.eye(3), stx.positive_definite), np.ones(3)))
        assert len(plan._program.results) > 1
        text = plan.program(checks="full", output_names=["solution"])
        assert "return (solution=output(" in text.source
        assert text.source.count("status=") == 1


@pytest.mark.parametrize(
    "mode,seed,result",
    [("forward", "tangent for K", "tangent x"), ("reverse", "seed for x", "∂L/∂K")],
)
def test_derivative_program(plan, mode, seed, result):
    source = plan.program(derivative=mode).source
    assert source.startswith(OMITTED)
    assert f"{mode}-mode derivative(region(" in source
    assert f"{seed}:" in source and f"{result}=" in source
    full = plan.program(
        derivative=mode,
        checks="full",
        input_names=["a", "b", "u", "v"],
        output_names=["first", "second"],
    )
    assert "u: f64" in full.source and "first=output(" in full.source
    assert "status=" in full.source


def test_notebook_and_utf8_exports(plan, tmp_path):
    text = plan.program(input_names=["<d>&", "b"], output_names=["解", "対数"])
    assert text._repr_html_() == f"<pre>{escape(text.source)}</pre>"
    assert text._repr_markdown_() == f"```text\n{text.source}\n```"
    fenced = plan.program(output_names=["x\n```\n", "det"])
    assert fenced._repr_markdown_() == f"````text\n{fenced.source}\n````"
    fingerprint = plan_summary(plan)["fingerprint"]
    header = f"// structax {stx.__version__}\n// plan fingerprint: {fingerprint}\n"
    for name, view in [
        ("summary", text),
        ("checks.anything", plan.program(checks="full")),
        ("derivative.ssa", plan.program(derivative="reverse")),
    ]:
        path = tmp_path / name
        assert view.save(path) == path
        assert path.read_text(encoding="utf-8") == header + view.source + "\n"


def test_opaque_cost_model_still_allows_display(tmp_path):
    class Model:
        name = "opaque"

        def price(self, cost):
            return cost.instructions

    with stx.use_backend("numpy"):
        query = stx.trace(stx.diag(np.ones(4)))
        plan = stx.plan(query, limits=stx.Limits(cost_model=Model()))
        path = plan.program().save(str(tmp_path / "opaque"))
        assert "// plan fingerprint: unavailable\n" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "key,value",
    [
        ("checks", "all"),
        ("checks", None),
        ("derivative", "backward"),
        ("input_names", "ab"),
        ("input_names", ["a"]),
        ("output_names", ["a", None]),
        ("output_names", []),
    ],
)
def test_program_rejects_invalid_options(plan, key, value):
    with pytest.raises(ValueError, match=key):
        plan.program(**{key: value})


def test_display_preserves_plan_without_search_execution_or_lean(plan, monkeypatch, tmp_path):
    def unexpected(*args, **kwargs):
        pytest.fail("Display attempted to plan, execute or start a subprocess")

    for name in ("search", "_build_plan", "run", "run_batch"):
        monkeypatch.setattr(plans, name, unexpected)
    monkeypatch.setattr(subprocess, "Popen", unexpected)
    original = plan._program
    objects = (plan, plan._forward, plan._reverse)
    before = [vars(obj).copy() for obj in objects]
    for mode in (None, "forward", "reverse"):
        plan.program(derivative=mode).save(tmp_path / str(mode))
    assert plan._program is original
    assert [vars(obj) for obj in objects] == before


def test_compute_program_forwards_builder_keywords_and_names_slots(monkeypatch):
    @stx.compute
    def solve(diagonal, *, checks):
        return stx.solve(stx.diag(diagonal), checks)

    def unexpected(*args, **kwargs):
        pytest.fail("Expected the cached plan without execution")

    with stx.use_backend("numpy"):
        d, b = np.ones(3), np.arange(3.0)
        plan = solve.plan(d, checks=b)
        monkeypatch.setattr(plans, "search", unexpected)
        monkeypatch.setattr(plans, "run", unexpected)
        text = solve.program(d, checks=b)
        assert text == plan.program(input_names=["diagonal", "checks"])
        assert "diagonal: f64[n], checks: f64[n]" in text.source
