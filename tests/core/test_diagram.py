"""Computation graph text, notebook representations and image exports."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax import ir


@stx.compute
def terms(d, y):
    matrix = stx.diag(d, stx.positive_definite)
    return {"x": stx.solve(matrix, y), "logdet": stx.logdet(matrix)}


def test_plan_diagram_preserves_labels_checks_and_edges():
    with stx.use_backend("numpy"):
        args = np.arange(3.0) + 1, np.ones(3)
        plan = terms.plan(*args)
        graph = terms.diagram(*args)
        assert isinstance(graph, ir.Diagram)
        node_count = sum('["' in line for line in graph.to_mermaid().splitlines())
        assert repr(graph) == f"Diagram(format='mermaid', nodes={node_count})"
        assert str(graph) == graph.source == graph.to_mermaid()
        assert "flowchart LR" in graph.source
        assert "d: f64[n]" in graph.source
        assert '"logdet"' in graph.source and '"x"' in graph.source
        assert "! positive_definite" in graph.source and "! finite" in graph.source
        assert "FLOPs" in graph.source
        assert graph == plan.diagram(input_names=["d", "y"])
        full = plan.diagram(show_checks=True).source
        assert "verify" in full and "guard" in full and "! positive_definite" not in full
        dot = plan.diagram(format="dot", output_names=["solution", "determinant"])
        assert str(dot) == dot.to_dot()
        assert "digraph" in dot.source and '"solution"' in dot.source
        assert "-->" in dot.to_mermaid()


@pytest.mark.parametrize("derivative", ["forward", "reverse"])
@pytest.mark.parametrize("network", [False, True])
def test_diagram_renders_derivative_programs(derivative, network):
    with stx.use_backend("numpy"):
        a = np.diag([1.0, 2.0, 3.0])
        query = (
            stx.einsum("ij,j->i", a, np.ones(3)) if network else terms.build_queries(a[0] + 1, a[1])
        )
        plan = stx.plan(query)
        graph = plan.diagram(derivative=derivative, format="dot")
        assert graph.source != plan.diagram(format="dot").source
        assert "subgraph cluster_" in graph.to_dot()
        assert "subgraph region" in graph.to_mermaid()
        if network:
            source = graph.to_mermaid()
            seed = "tangent seed" if derivative == "forward" else "cotangent seed"
            assert seed in source and "einsum" in source and "! finite" in source


def test_diagram_formats_match_pretty_input_and_output_names():
    with stx.use_backend("numpy"):
        a = stx.diag(np.ones(3))
        plan = stx.plan(stx.apply(a, np.ones(3)))
        program = plan._program
        labels = dict(input_names=["diagonal", "rhs"], output_names=["product"])
        pretty = ir.format_program(program, **labels)
        assert "rhs: f64[n]" in pretty and "product=" in pretty
        source = ir.format_diagram(program, **labels)
        assert "rhs: f64[n]" in source and '"product"' in source
        with pytest.raises(ValueError, match="output_names"):
            ir.format_program(program, output_names=[])
        with pytest.raises(ValueError, match="input_names"):
            ir.format_diagram(program, input_names=["single"])


def test_expensive_instruction_has_hotspot_styling():
    with stx.use_backend("numpy"):
        op = stx.dense(np.eye(32))
        graph = stx.plan(stx.apply(op, np.ones(32))).diagram()
        assert '"]:::hot' in graph.to_mermaid()
        assert "fillcolor=" in graph.to_dot()


def test_folded_woodbury_diagram_highlights_the_visible_gram_product():
    with stx.use_backend("numpy"):
        matrix = stx.diag(np.ones(10), stx.positive_definite) + stx.low_rank(np.ones((10, 3)))
        graph = stx.plan((stx.solve(matrix, np.ones(10)), stx.logdet(matrix))).diagram()
    assert '["matmul<br/>m²·n FLOPs"]:::hot' in graph.to_mermaid()


def test_text_and_image_exports_use_cached_graph(tmp_path, monkeypatch):
    with stx.use_backend("numpy"):
        graph = terms.diagram(np.ones(3), np.arange(3.0))
    for suffix in ("mmd", "mermaid", "gv", "dot"):
        path = tmp_path / f"graph.{suffix}"
        assert graph.save(path) == path
        assert path.read_text() == (
            graph.to_dot() if suffix in ("gv", "dot") else graph.to_mermaid()
        )
    monkeypatch.setattr(ir.diagram.shutil, "which", lambda _: "/bin/dot")
    rendered = []

    def run(command, *, input, capture_output):
        assert command[0] == "dot" and input.decode() == graph.to_dot() and capture_output
        fmt = command[1][2:]
        rendered.append(fmt)
        return subprocess.CompletedProcess(
            command, 0, b"<svg></svg>" if fmt == "svg" else fmt.encode()
        )

    monkeypatch.setattr(ir.diagram.subprocess, "run", run)
    assert graph._repr_mimebundle_(include={"text/vnd.mermaid"}) == {
        "text/vnd.mermaid": graph.to_mermaid()
    }
    assert not rendered
    bundle = graph._repr_mimebundle_()
    assert bundle["image/svg+xml"] == bundle["text/html"] == "<svg></svg>"
    assert bundle["text/plain"] == repr(graph)
    assert rendered == ["svg"]
    assert graph._repr_svg_() == graph._repr_html_() == graph.to_svg() == "<svg></svg>"
    assert graph.to_pdf() == b"pdf" and graph.to_png() == b"png"
    for fmt in ("svg", "pdf", "png"):
        path = graph.save(tmp_path / f"output.{fmt}")
        assert path.read_bytes() == (b"<svg></svg>" if fmt == "svg" else fmt.encode())
    data = graph.save(tmp_path / "without_suffix", format="png")
    assert isinstance(data, Path) and data.read_bytes() == b"png"
    with pytest.raises(ValueError, match="format"):
        graph.save(tmp_path / "diagram.other")
    with pytest.raises(ValueError, match="Add a file suffix or pass format="):
        graph.save(tmp_path / "diagram")


def test_notebook_falls_back_without_graphviz(monkeypatch):
    with stx.use_backend("numpy"):
        graph = terms.diagram(np.ones(3), np.arange(3.0))
    monkeypatch.setattr(ir.diagram.shutil, "which", lambda _: None)
    assert graph._repr_svg_() is None and '<pre class="mermaid">' in graph._repr_html_()
    bundle = graph._repr_mimebundle_()
    assert bundle["text/vnd.mermaid"] == graph.to_mermaid() and "image/svg+xml" not in bundle
    for export in (graph.to_svg, graph.to_png, graph.to_pdf):
        with pytest.raises(stx.Unsupported, match="Graphviz"):
            export()


def test_large_graph_retains_dot_export():
    from structax.kernels.cost import Work

    x = ir.Value((), np.dtype(float))
    y = x
    body = []
    for _ in range(201):
        out = ir.Value((), x.dtype)
        body.append(ir.Instruction("neg", (y,), (), (out,), Work(flops=1)))
        y = out
    code = ir.Value((), np.dtype(np.int32))
    body.append(ir.Instruction("constant", (), (("value", 0),), (code,), Work()))
    program = ir.Program((x,), tuple(body), (ir.Output(y, code),))
    with pytest.raises(ValueError, match='format="dot"'):
        ir.format_diagram(program)
    assert ir.render_diagram(program, format="dot").to_dot().count(" -> ") == 202


def test_builder_names_and_derivative_work_are_consistent():
    @stx.compute
    def fit(A, *, b):
        return stx.solve(stx.dense(A, stx.positive_definite), b)

    with stx.use_backend("numpy"):
        a, b = np.eye(3), np.ones(3)
        plan = fit.plan(a, b=b)
        assert fit.explain(a, b=b).startswith("solve(A, b)")
        assert "solve(A, b)" in fit.cost(a, b=b).queries
        assert "A: f64[n, n]" in fit.diagram(a, b=b).source
        reverse = plan.explain(brief=True, derivative="reverse")
        assert "Reverse mode (cost includes a 3× estimate for backend VJP work)" in reverse
        assert "apply_pullback  (K)" in reverse
        assert "Reused from the forward plan: Cholesky factor of K" in reverse
        assert "logical_and" not in reverse and "isfinite" not in reverse
        diagram = plan.diagram(derivative="reverse").source
        assert "seed for output 0" in diagram and "∂L/∂K" in diagram and "∂L/∂y" in diagram
        assert "1 FLOP<" in diagram or '1 FLOP"' in diagram
        assert "1 FLOPs" not in diagram and "n·n" not in diagram


def test_large_public_plan_allows_dot_export():
    with stx.use_backend("numpy"):
        queries = tuple(stx.diag(np.full(3, float(i))) @ np.ones(3) for i in range(220))
        plan = stx.plan(queries)
        assert plan.diagram(format="dot").to_dot().count(" -> ") >= len(queries)
