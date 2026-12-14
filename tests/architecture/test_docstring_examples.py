"""The `Examples:` sections of the public docstrings run as written.

The API reference renders the Google-style `Examples:` section of a docstring under
`src/structax` as console code. Each section is a doctest. It runs in a fresh namespace
holding `np` for NumPy and `stx` for Structax, as the reference assumes. JAX runs in
its default 32-bit mode, as in a new session, and the working directory is an empty
temporary directory. What an example prints must match the lines that follow each `>>>`
statement, with `...` matching any text and runs of whitespace compared as one space;
`True` does not match an expected `1`. An example skipped by a `# doctest: +SKIP`
directive counts as a failure. A docstring has `>>>` lines only in its `Examples:`
section, that section comes last, and it holds at least one statement.
"""

import ast
import doctest
import io
import re
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np
import pytest
from support.doc_blocks import ROOT

import structax as stx

SOURCE = ROOT / "src" / "structax"
HEADER = re.compile(r"^Examples:[ \t]*$", re.M)
SECTION = re.compile(r"^[A-Z][A-Za-z ]*:[ \t]*$", re.M)
PROMPT = re.compile(r"^[ \t]*>>>", re.M)
FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE | doctest.DONT_ACCEPT_TRUE_FOR_1

# The public names whose reference entries carry an example. Removing one is a
# documentation change that this set makes explicit.
REQUIRED = {
    "structax.api.entry.batch",
    "structax.api.entry.compute",
    "structax.api.entry.cost",
    "structax.api.entry.explain",
    "structax.api.entry.plan",
    "structax.api.entry.results",
    "structax.api.entry.to_dense",
    "structax.api.entry._ComputePolicy.program",
    "structax.api.factoring.factor",
    "structax.api.plans.Plan.cost",
    "structax.api.plans.Plan.diagram",
    "structax.api.plans.Plan.explain",
    "structax.api.plans.Plan.program",
    "structax.api.recording.record_plans",
    "structax.backends.use_backend",
    "structax.curvature.kfac",
    "structax.distributions.gaussian.Gaussian",
    "structax.distributions.student_t.StudentT",
    "structax.functions.matrix_functions.scalar.expm",
    "structax.functions.matrix_functions.scalar.sqrtm",
    "structax.functions.spectral.queries.eigenpairs",
    "structax.implicit.roots.find_root",
    "structax.interop.jax.pytree_coordinates",
    "structax.ir.pretty.ProgramText",
    "structax.limits.Limits",
    "structax.methods.CG",
    "structax.methods.GMRES",
    "structax.operators.builders.banded",
    "structax.operators.builders.block",
    "structax.operators.builders.block_diag",
    "structax.operators.builders.circulant",
    "structax.operators.builders.dense",
    "structax.operators.builders.diag",
    "structax.operators.builders.inv",
    "structax.operators.builders.kron",
    "structax.operators.builders.kron_sum",
    "structax.operators.builders.low_rank",
    "structax.operators.builders.mapped_direct_sum",
    "structax.operators.builders.orthonormal",
    "structax.operators.builders.sparse",
    "structax.operators.builders.toeplitz",
    "structax.operators.builders.triangular",
    "structax.queries.apply",
    "structax.queries.diagonal",
    "structax.queries.logdet",
    "structax.queries.lstsq",
    "structax.queries.quadratic_form",
    "structax.queries.solve",
    "structax.queries.trace",
    "structax.result.values",
    "structax.serialization.plans.save_plan",
    "structax.state_space.model.LinearGaussianStateSpace",
    "structax.structure_suggestion.suggest_structure",
}


@dataclass(frozen=True)
class Docstring:
    """One docstring: the dotted name of its owner, its file, line and cleaned text."""

    name: str
    path: Path
    line: int
    text: str


def docstrings_in(source: str, module: str, path: Path):
    """Each module, class and function docstring of `source`, including nested ones."""

    def walk(node, name):
        text = ast.get_docstring(node)
        if text is not None:
            yield Docstring(name, path, node.body[0].lineno, text)
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                yield from walk(child, f"{name}.{child.name}")

    yield from walk(ast.parse(source), module)


def docstrings(root: Path = SOURCE):
    """Each docstring of the package under `root`."""
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root.parent).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        yield from docstrings_in(path.read_text(encoding="utf-8"), module, path)


def problems(doc: Docstring) -> list[str]:
    """What keeps the `Examples:` section of `doc` from being a runnable last section."""
    header = HEADER.search(doc.text)
    if header is None:
        return ["`>>>` outside an Examples section"] if PROMPT.search(doc.text) else []
    found = []
    if PROMPT.search(doc.text, 0, header.start()):
        found.append("`>>>` before the Examples section")
    if SECTION.search(doc.text, header.end()):
        found.append("a section after Examples")
    if not PROMPT.search(doc.text, header.end()):
        found.append("an Examples section without `>>>`")
    return found


def examples(doc: Docstring) -> str:
    """The text of the `Examples:` section of `doc`."""
    return doc.text[HEADER.search(doc.text).end() :]


def run(doc: Docstring) -> tuple[doctest.TestResults, str]:
    """Run the examples of `doc` and return the doctest counts and report.

    A skipped example is counted as attempted and failed, so a section whose examples
    are all skipped does not pass.
    """
    test = doctest.DocTestParser().get_doctest(
        examples(doc), {"np": np, "stx": stx, "__name__": "__main__"}, doc.name, str(doc.path), 0
    )
    skipped = [e for e in test.examples if e.options.get(doctest.SKIP)]
    if skipped:
        lines = ", ".join(str(e.lineno + 1) for e in skipped)
        return doctest.TestResults(len(skipped), len(test.examples)), f"skipped example: {lines}"
    report = io.StringIO()
    x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", False)
    try:
        counts = doctest.DocTestRunner(optionflags=FLAGS).run(test, out=report.write)
    finally:
        jax.config.update("jax_enable_x64", x64)
    return counts, report.getvalue()


DOCSTRINGS = list(docstrings())
WITH_EXAMPLES = [d for d in DOCSTRINGS if HEADER.search(d.text)]


def test_examples_are_last_and_runnable():
    assert [(d.name, p) for d in DOCSTRINGS for p in problems(d)] == []


def test_the_documented_names_have_examples():
    assert REQUIRED - {d.name for d in WITH_EXAMPLES} == set()


@pytest.mark.parametrize("doc", WITH_EXAMPLES, ids=lambda d: d.name)
def test_docstring_examples(doc, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    counts, report = run(doc)
    assert counts.attempted > 0
    assert counts.failed == 0, report


SAMPLE = '''
"""A module."""


class Thing:
    """A thing."""

    def method(self):
        """Return one.

        Examples:
            >>> print(np.ones(2))
            [1. 1.]
        """


def broken():
    """Print the wrong value.

    Examples:
        >>> print(1 + 1)
        3
    """


def raises():
    """Raise.

    Examples:
        >>> stx.no_such_function()
    """


def unprinted():
    """Run a statement that prints what the docstring does not show.

    Examples:
        >>> print("extra")
    """


def skipped():
    """Skip the only example.

    Examples:
        >>> print(1 + 1)  # doctest: +SKIP
        3
    """


def partly_skipped():
    """Skip one example of two.

    Examples:
        >>> print(2)
        2
        >>> print(1 + 1)  # doctest: +SKIP
        3
    """


def boolean():
    """Expect 1 where the value is True.

    Examples:
        >>> 1 == 1
        1
    """


def misplaced():
    """Show a prompt in prose.

    >>> 1

    Examples:
        >>> 1
        1
    """


def trailing():
    """Put a section after the examples.

    Examples:
        >>> 1
        1

    Returns:
        One.
    """


def empty():
    """Give an Examples section with prose only.

    Examples:
        Call it.
    """
'''


@pytest.fixture
def sample():
    return {d.name: d for d in docstrings_in(SAMPLE, "sample", Path("sample.py"))}


def test_nested_docstrings_are_found(sample):
    assert set(sample) == {
        "sample",
        "sample.Thing",
        "sample.Thing.method",
        "sample.broken",
        "sample.raises",
        "sample.unprinted",
        "sample.skipped",
        "sample.partly_skipped",
        "sample.boolean",
        "sample.misplaced",
        "sample.trailing",
        "sample.empty",
    }


def test_a_correct_example_passes(sample):
    counts, report = run(sample["sample.Thing.method"])
    assert counts == (0, 1) and report == ""


@pytest.mark.parametrize(
    "name", ["sample.broken", "sample.raises", "sample.unprinted", "sample.boolean"]
)
def test_a_broken_example_fails(sample, name):
    counts, report = run(sample[name])
    assert counts.failed == 1
    assert "Failed example" in report


@pytest.mark.parametrize("name,attempted", [("sample.skipped", 1), ("sample.partly_skipped", 2)])
def test_a_skipped_example_fails(sample, name, attempted):
    counts, report = run(sample[name])
    assert counts == (1, attempted)
    assert report.startswith("skipped example: ")


@pytest.mark.parametrize(
    "name,problem",
    [
        ("sample.misplaced", "`>>>` before the Examples section"),
        ("sample.trailing", "a section after Examples"),
        ("sample.empty", "an Examples section without `>>>`"),
    ],
)
def test_a_malformed_section_is_reported(sample, name, problem):
    assert problems(sample[name]) == [problem]
    assert problems(sample["sample.Thing.method"]) == []
