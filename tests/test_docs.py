"""The documentation site: its pages run as written, and its generated pages are current.

Regenerate the rules page with `uv run python tests/test_docs.py`, and the figures with
`uv run python -m benchmarks.figure`.
"""

import re
import unicodedata
from collections import Counter, defaultdict

import pytest
from doc_blocks import ROOT, TAB_LABELS, blocks, run, tab_labels

DOCS = ROOT / "docs"
PAGES = sorted(p for p in DOCS.rglob("*.md") if p.relative_to(DOCS).parts[0] != "reference")
EXAMPLES = DOCS / "examples"
RULES_PAGE = DOCS / "concepts" / "rules-and-theorems.md"
LINK = re.compile(r"\]\((?!https?:|mailto:)([^)\s#]*)(?:#([^)\s]*))?\)")


@pytest.mark.parametrize(("path", "segments"), [b for p in PAGES for b in blocks(p)])
def test_page_block(path, segments, monkeypatch):
    run(path, segments, monkeypatch)


def test_every_page_is_in_the_nav():
    config = (ROOT / "zensical.toml").read_text(encoding="utf-8")
    pages = {p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md")}
    listed = set(re.findall(r'"([\w/.-]+\.md)"', config))
    assert pages == listed


def test_every_tab_label_is_canonical_and_in_order():
    for path in PAGES:
        for labels in tab_labels(path):
            assert set(labels) <= set(TAB_LABELS), (path.name, labels)
            assert labels == sorted(labels, key=TAB_LABELS.index), (path.name, labels)


def test_every_example_has_code_and_is_in_the_index():
    index = (EXAMPLES / "index.md").read_text(encoding="utf-8")
    for path in sorted(EXAMPLES.glob("*.md")):
        if path.name != "index.md":
            assert list(blocks(path)), path.name
            assert f"]({path.name})" in index, path.name


def _slug(heading):
    text = re.sub(r"`|\*|\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[-\s]+", "-", re.sub(r"[^\w\s-]", "", text).strip().lower())


def _anchors(path):
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    return {_slug(h) for h in re.findall(r"^#{1,6} (.+)$", text, re.M)}


def test_every_link_between_pages_resolves():
    broken = []
    for path in DOCS.rglob("*.md"):
        for target, anchor in LINK.findall(path.read_text(encoding="utf-8")):
            page = (path.parent / target).resolve() if target else path
            if not page.exists():
                broken.append((path.name, target))
            elif anchor and page.suffix == ".md" and page.parent.name != "reference":
                if anchor not in _anchors(page):
                    broken.append((path.name, f"{target}#{anchor}"))
    assert broken == []


def test_the_figures_are_current(monkeypatch):
    # The figures are drawn by the benchmarks, which live in the checkout.
    monkeypatch.syspath_prepend(str(ROOT))
    from benchmarks.figure import goal_graph, themed

    figures = DOCS / "figures"
    assert (figures / "goal-graph.svg").read_text(encoding="utf-8") == goal_graph()
    for name in ("goal-graph", "plan", "scaling"):
        source = (figures / f"{name}.svg").read_text(encoding="utf-8")
        for scheme in ("light", "dark"):
            variant = (figures / f"{name}-{scheme}.svg").read_text(encoding="utf-8")
            assert variant == themed(source, scheme), f"{name}-{scheme}.svg"


def test_the_rules_page_is_current():
    assert RULES_PAGE.read_text(encoding="utf-8") == rules_page()


def _first_sentence(text):
    text = " ".join(text.split())
    match = re.match(r"(.+?\.)(?:\s|$)", text)
    return (match[1] if match else text).replace("|", "\\|")


def rules_page():
    """The rules page, from the default rules and the Lean library."""
    import structax as sx
    from structax.interop import lean

    rules = list(sx.rules.default_rules)
    theorems = lean.theorems(ROOT / "lean")
    local = sum(rule.proof in theorems for rule in rules)
    mathlib = sum(bool(rule.proof) and not rule.proof.startswith("Structax.") for rule in rules)
    by_module = defaultdict(list)
    for rule in rules:
        by_module[rule.body.__module__].append(rule)
    kinds = Counter(rule.kind for rule in rules)
    lean_modules = Counter(name.split(".")[1] for name in theorems)

    lines = [
        "# Rules and theorems",
        "",
        f"Structax has {len(rules)} default rules, each one fact of numerical linear algebra,",
        "and the planner combines them. Every name in a plan tree printed by `sx.explain` is a",
        f"row of this page. Each rule cites a Lean 4 theorem: {local} cite one of the",
        f"{len(theorems)} theorems in the Structax library under `lean/`, and {mathlib} cite",
        "Mathlib directly. The library has no `sorry` and no new axioms; see",
        "[Lean proofs](lean-proofs.md).",
        "",
        "This page is generated from `structax.rules.default_rules` and the Lean library.",
        "",
        "| Kind | Rules | Meaning |",
        "|---|---|---|",
    ]
    meaning = {
        "rewrite": "Offers an equal expression to choose from",
        "factorization": "Computes an equal operator of a named form",
        "reduction": "Answers a query from smaller queries",
        "fact": "Infers a property",
        "derivative": "Gives the cotangent of a query",
        "tangent": "Gives the tangent of a query",
    }
    for kind in meaning:
        lines.append(f"| `{kind}` | {kinds[kind]} | {meaning[kind]} |")
    lines += ["", "## Lean modules", "", "| Module | Theorems |", "|---|---|"]
    for module, count in sorted(lean_modules.items()):
        lines.append(f"| `Structax.{module}` | {count} |")
    for module in sorted(by_module):
        lines += ["", f"## `{module}`", "", "| Rule | Kind | Statement | Lean theorem |"]
        lines.append("|---|---|---|---|")
        for rule in sorted(by_module[module], key=lambda r: (r.kind, r.name)):
            proof = f"`{rule.proof}`" if rule.proof else ""
            if rule.proof and rule.proof.startswith("Structax.") and rule.proof not in theorems:
                proof += " (not yet proved)"
            statement = _first_sentence(rule.statement or "")
            lines.append(f"| `{rule.name}` | {rule.kind} | {statement} | {proof} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    RULES_PAGE.write_text(rules_page(), encoding="utf-8")
