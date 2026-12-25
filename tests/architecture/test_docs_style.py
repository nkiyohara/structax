"""The hand-written pages read as reference documentation.

The README and every page of the site that is not generated state what Structax
computes and under which conditions. They contain no em dashes, no stock promotional
phrases, no list items that open with bold text and no headings built on a `, not`
contrast. Prose outside fenced code is checked, and em dashes are checked everywhere. A
fence closes only at a line of the same character, at least as long as its opening. The
technical compound "just-in-time" is the one exception to the phrase list; a phrase
joined to a word by any other hyphen, as in "simply-constructed", is rejected. The
rules catalog and the example pages rendered from notebooks
are generated, and this module does not check them.
"""

import re

import pytest
from support.doc_blocks import ROOT

DOCS = ROOT / "docs"
GENERATED = "<!-- generated-from: notebooks/"
RULES_PAGE = DOCS / "concepts" / "rules-and-theorems.md"


def _handwritten(path):
    return path != RULES_PAGE and not path.read_text(encoding="utf-8").startswith(GENERATED)


PAGES = (
    ROOT / "README.md",
    DOCS / "llms.txt",
    *sorted(p for p in DOCS.rglob("*.md") if _handwritten(p)),
)
FRONT_PAGES = (ROOT / "README.md", DOCS / "index.md", DOCS / "getting-started.md")
OTHER_PAGES = tuple(p for p in PAGES if p not in FRONT_PAGES)

PHRASES = (
    "nothing else",
    "you mean",
    "simply",
    "seamless",
    "seamlessly",
    "whole story",
    "just",
    "any structure",
    "shown first",
    "silent dense fallback",
    "fail loudly",
    "out of the box",
    "under the hood",
    "effortless",
    "effortlessly",
)

EM_DASH = re.compile("\N{EM DASH}")
# Technical compounds that begin with a listed phrase and are not stock phrases.
COMPOUNDS = ("just-in-time",)

# The words of a phrase may be split by one line break but not by a blank line.
PHRASE = re.compile(
    r"\b(?!(?:"
    + "|".join(map(re.escape, COMPOUNDS))
    + r")\b)(?:"
    + "|".join(r"(?:[ \t]+|[ \t]*\n[ \t]*)".join(map(re.escape, p.split())) for p in PHRASES)
    + r")\b",
    re.I,
)
BOLD_LEAD = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+(?:\*\*|__)", re.M)
CONTRAST_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t].*,[ \t]*not\b", re.M | re.I)
OPENING = re.compile(r"^[ \t]*(`{3,}|~{3,})")


def _prose(text):
    """`text` with fenced code blanked, keeping line numbers.

    A fence opened by a run of backticks or tildes closes at a line holding only a run
    of the same character at least as long. An unclosed fence runs to the end.
    """
    lines = text.split("\n")
    fence = None
    for index, line in enumerate(lines):
        if fence is None:
            if match := OPENING.match(line):
                fence = match[1]
                lines[index] = ""
            continue
        run = line.strip()
        if run and set(run) == {fence[0]} and len(run) >= len(fence):
            fence = None
        lines[index] = ""
    return "\n".join(lines)


def findings(text):
    """Each `(rule, line, excerpt)` that the style rules reject in Markdown `text`."""
    prose = _prose(text)
    rules = (
        ("em dash", EM_DASH, text),
        ("stock phrase", PHRASE, prose),
        ("bold lead-in", BOLD_LEAD, prose),
        ("contrast heading", CONTRAST_HEADING, prose),
    )
    found = []
    for rule, pattern, source in rules:
        for match in pattern.finditer(source):
            line = source.count("\n", 0, match.start()) + 1
            found.append((rule, line, source.splitlines()[line - 1].strip()))
    return sorted(found, key=lambda f: f[1])


@pytest.mark.parametrize("path", FRONT_PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_front_page_style(path):
    text = path.read_text(encoding="utf-8")
    assert text.strip(), path
    assert findings(text) == []


@pytest.mark.parametrize("path", OTHER_PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_page_style(path):
    text = path.read_text(encoding="utf-8")
    assert text.strip(), path
    assert findings(text) == []


@pytest.mark.parametrize(
    ("allowed", "forbidden", "rule"),
    [
        ("Bures\N{EN DASH}Wasserstein", "A plan \N{EM DASH} the factors", "em dash"),
        ("```python\nx = 1  # one\n```", "```python\nx = 1  # one \N{EM DASH} two\n```", "em dash"),
        ("The mean of the draws.", "Write the matrix you mean.", "stock phrase"),
        ("Adjust the limits.", "Just pass the operator.", "stock phrase"),
        ("Compiled just-in-time by XLA.", "It just works.", "stock phrase"),
        ("A JIT (just-in-time) compiler.", "The plan is just\nthe factors.", "stock phrase"),
        ("Compiled Just-In-Time.", "A just-built plan.", "stock phrase"),
        ("A simple construction.", "A simply-constructed plan.", "stock phrase"),
        ("A smooth transition.", "A seamless-looking plan.", "stock phrase"),
        ("A simple pole.", "Structax simply plans it.", "stock phrase"),
        ("The factors and the checks.", "The factors and nothing else.", "stock phrase"),
        ("Each structure has a plan.", "One model, any structure.", "stock phrase"),
        ("The plan is refused.", "Never a silent dense fallback.", "stock phrase"),
        ("```python\nsimply = 1\n```", "simply = 1", "stock phrase"),
        ("- `plan.explain()` prints **the** rules.", "- **Bounded memory.** Text.", "bold lead-in"),
        ("- [Get started](x.md): a model.", "-   **[Get started](x.md)**", "bold lead-in"),
        ("Some **bold** text.", "1. **It solves the problem.** Text.", "bold lead-in"),
        ("## Structure and values", "## Structure, not values", "contrast heading"),
        ("An expression, not a computed inverse.", "### Planned, Not Computed", "contrast heading"),
        ("```python\n# solve, not invert\n```", "# Solve, not invert", "contrast heading"),
        ("- Some __bold__ text.", "- __Bounded memory.__ Text.", "bold lead-in"),
        ("Planned under\nthe limits.", "It runs under\nthe hood.", "stock phrase"),
        ("Nothing\n\nelse.", "Nothing\n  else.", "stock phrase"),
        ("  An expression, not a list.", "  ## Structure, not values", "contrast heading"),
        (
            "~~~\n## Structure, not values\n~~~",
            "~~~\n~~~\n## Structure, not values",
            "contrast heading",
        ),
    ],
)
def test_paired_controls(allowed, forbidden, rule):
    assert findings(allowed) == []
    assert [f[0] for f in findings(forbidden)] == [rule]


def test_every_handwritten_page_is_checked():
    assert set(FRONT_PAGES) <= set(PAGES)
    checked = {p.relative_to(ROOT).as_posix() for p in (*FRONT_PAGES, *OTHER_PAGES)}
    pages = {p.relative_to(ROOT).as_posix() for p in DOCS.rglob("*.md")}
    examples = {p.relative_to(ROOT).as_posix() for p in (DOCS / "examples").glob("*.md")}
    assert {"README.md", "docs/examples/index.md"} <= checked
    assert "docs/llms.txt" in checked
    assert len([p for p in checked if p.startswith("docs/reference/")]) == 17
    assert pages - checked == {RULES_PAGE.relative_to(ROOT).as_posix()} | (
        examples - {"docs/examples/index.md"}
    )


@pytest.mark.parametrize("phrase", PHRASES)
def test_each_phrase_is_rejected(phrase):
    assert [f[0] for f in findings(f"Prose with {phrase.title()} in it.")] == ["stock phrase"]


LONG_FENCE = "````markdown\n```python\nx = 1  # simply\n```\n- **Bold** lead-in\n````\n"


def test_a_longer_fence_holds_shorter_fences():
    assert findings(LONG_FENCE) == []
    assert findings(LONG_FENCE + "\nIt simply works.\n") == [
        ("stock phrase", 8, "It simply works.")
    ]
    # A shorter or different run inside does not close the fence, and an unclosed
    # fence covers the rest of the page.
    assert findings("````\n```\n~~~~\nIt simply works.\n") == []


def test_findings_name_the_line():
    text = "# Title\n\nFine.\n\n```text\nok\n```\n\nIt is seamless.\n"
    assert findings(text) == [("stock phrase", 9, "It is seamless.")]
