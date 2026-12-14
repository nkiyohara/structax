"""The front pages read as reference documentation.

The README, the home page and the getting-started page state what Structax computes
and under which conditions. They contain no em dashes, no stock promotional phrases,
no list items that open with bold text and no headings built on a `, not` contrast.
Prose outside fenced code is checked, and em dashes are checked everywhere.
"""

import re

import pytest
from support.doc_blocks import ROOT

PAGES = (ROOT / "README.md", ROOT / "docs" / "index.md", ROOT / "docs" / "getting-started.md")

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
PHRASE = re.compile(r"\b(?:" + "|".join(re.escape(p) for p in PHRASES) + r")\b", re.I)
BOLD_LEAD = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+\*\*", re.M)
CONTRAST_HEADING = re.compile(r"^#{1,6}[ \t].*,[ \t]*not\b", re.M | re.I)
FENCE = re.compile(r"^[ \t]*(```|~~~).*?^[ \t]*\1[ \t]*$", re.M | re.S)


def _prose(text):
    """`text` with fenced code blanked, keeping line numbers."""
    return FENCE.sub(lambda m: "\n" * m.group().count("\n"), text)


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


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_front_page_style(path):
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
    ],
)
def test_paired_controls(allowed, forbidden, rule):
    assert findings(allowed) == []
    assert [f[0] for f in findings(forbidden)] == [rule]


@pytest.mark.parametrize("phrase", PHRASES)
def test_each_phrase_is_rejected(phrase):
    assert [f[0] for f in findings(f"Prose with {phrase.title()} in it.")] == ["stock phrase"]


def test_findings_name_the_line():
    text = "# Title\n\nFine.\n\n```text\nok\n```\n\nIt is seamless.\n"
    assert findings(text) == [("stock phrase", 9, "It is seamless.")]
