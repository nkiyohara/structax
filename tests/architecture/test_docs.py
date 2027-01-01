"""The documentation site: its pages run as written, and its generated pages are current.

Regenerate the rules page with `PYTHONPATH=tests uv run python tests/architecture/test_docs.py`.
Regenerate the figures with
`uv run python -m benchmarks.figure`, and the notebooks, their pages and their figures
with `uv run python scripts/render_notebooks.py`.
"""

import importlib.util
import inspect
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pytest
from support.doc_blocks import ROOT, TAB_LABELS, blocks, run, tab_labels

DOCS = ROOT / "docs"

PAGES = sorted(p for p in DOCS.rglob("*.md") if p.relative_to(DOCS).parts[0] != "reference")

EXAMPLES = DOCS / "examples"

RULES_PAGE = DOCS / "concepts" / "rules-and-theorems.md"

LINK = re.compile(r"\]\((?!https?:|mailto:)([^)\s#]*)(?:#([^)\s]*))?\)")


def _page_blocks():
    for path in PAGES:
        for block in blocks(path):
            if path.parent == EXAMPLES:
                block = pytest.param(*block.values, id=block.id, marks=pytest.mark.slow)
            yield block


@pytest.mark.parametrize(("path", "segments"), list(_page_blocks()))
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
    for name in ("goal-graph", "plan", "scaling", "stack"):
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
    import structax as stx
    from structax.interop import lean

    rules = list(stx.api.default_rules)
    theorems = lean.theorems(lean_root=ROOT / "lean")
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
        f"Structax has {len(rules)} default rules. The {kinds['preconditioner']} automatic",
        "preconditioner proposals are numerical heuristics. The remaining rules cite",
        f"Lean 4 theorems. Of these, {local} cite one of the",
        f"{len(theorems)} theorems in the Structax library under `lean/`, and {mathlib} cite",
        "Mathlib directly. These are reference counts. A lemma may assume the",
        "property the implementation needs. The library has no `sorry` and",
        "no new axioms. See",
        "[Lean proofs](lean-proofs.md).",
        "",
        "This page is generated from `structax.api.default_rules` and the Lean library.",
        "",
        "| Kind | Rules | Meaning |",
        "|---|---|---|",
    ]
    meaning = {
        "equivalence": "Equates two storage-preserving operator representations",
        "preconditioner": "Proposes an approximation whose inverse must have an exact plan",
        "rewrite": "Offers an equal expression to choose from",
        "factorization": "Computes an equal operator of a named form",
        "reduction": "Answers a query from smaller queries",
        "fact": "Infers a property",
        "pullback": "Gives the cotangent of a query",
        "tangent": "Gives the tangent of a query",
    }
    assert kinds.keys() == meaning.keys()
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
            # Adjacent bracketed factors otherwise parse as a Markdown reference.
            statement = statement.replace("] [", r"] \[")
            lines.append(f"| `{rule.name}` | {rule.kind} | {statement} | {proof} |")
    return "\n".join(lines) + "\n"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def test_notebooks_are_current():
    # Checks without executing: the page tests run the code and compare its output.
    notebooks = _script("render_notebooks")
    assert notebooks.sources(), "no notebooks found"
    assert notebooks.check() == []
    generated = {
        p.stem
        for p in EXAMPLES.glob("*.md")
        if p.read_text(encoding="utf-8").startswith("<!-- generated-from: notebooks/")
    }
    assert generated == {notebooks.parse(p).page for p in notebooks.sources()}


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "version_docs.py"


spec = importlib.util.spec_from_file_location("version_docs", SCRIPT)


version_docs = importlib.util.module_from_spec(spec)


spec.loader.exec_module(version_docs)


def build(tmp_path, text):
    site = tmp_path / "build"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(text)
    return site


def test_docs_main_only_updates_dev(tmp_path):
    output = tmp_path / "published"
    manifest = version_docs.assemble(build(tmp_path, "development"), output, ref="refs/heads/main")
    assert (output / "dev/index.html").read_text() == "development"
    assert not (output / "latest").exists()
    assert manifest["versions"][0]["version"] == "dev"
    assert "url=dev/" in (output / "index.html").read_text()
    with pytest.raises(ValueError, match="only"):
        version_docs.assemble(build(tmp_path, "invalid"), output, ref="main", version="0.2")


def test_docs_releases_backfill_preserve_and_freeze(tmp_path):
    output = tmp_path / "published"
    for ref, text in (
        ("v0.2.0", "release two"),
        ("main", "development"),
        ("v0.1.0", "release one"),
    ):
        version_docs.assemble(build(tmp_path, text), output, ref=ref)
    assert (output / "0.1/index.html").read_text() == "release one"
    assert (output / "0.2/index.html").read_text() == "release two"
    assert (output / "latest/index.html").read_text() == "release two"
    assert (output / "dev/index.html").read_text() == "development"
    assert "url=latest/" in (output / "index.html").read_text()
    manifest = json.loads((output / "versions.json").read_text())
    assert manifest["latest"] == "0.2"
    assert {v["version"] for v in manifest["versions"]} == {"0.1", "0.2", "dev"}
    version_docs.assemble(build(tmp_path, "patch"), output, ref="v0.2.1", version="0.2")
    assert (output / "latest/index.html").read_text() == "patch"
    with pytest.raises(ValueError, match="newer"):
        version_docs.assemble(build(tmp_path, "old"), output, ref="v0.2.0")


@pytest.mark.parametrize(
    "ref,version",
    [
        ("topic", None),
        ("refs/heads/v0.2.0", None),
        ("refs/tags/main", None),
        ("v0.2.0-rc1", None),
        ("v0.2.0", "../outside"),
        ("main", "latest"),
    ],
)
def test_docs_reject_invalid_destinations(ref, version):
    with pytest.raises(ValueError):
        version_docs.destination(ref, version)


def test_switcher_resolves_nested_pages_and_falls_back(tmp_path):
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to exercise the browser version selector")
    script = Path(__file__).resolve().parents[2] / "docs/javascripts/versions.js"
    harness = tmp_path / "switcher.cjs"
    harness.write_text(r"""
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
async function check(exists) {
  let change, selected, destination;
  const requested = [];
  const context = {
    URL, Option: function(title, value) { this.value = value; },
    document$: {subscribe: callback => callback()},
    document: {
      currentScript: {src: "https://example.org/project/0.2/javascripts/versions.js"},
      readyState: "complete", getElementById: () => selected || null,
      querySelector: () => ({append: x => {assert.equal(selected, undefined); selected = x;}}),
      createElement: () => ({add: () => {}, setAttribute: () => {},
                             addEventListener: (_, cb) => {change = cb;}}),
    },
    window: {location: {pathname: "/project/0.2/guide/nested/", hash: "#section",
                         assign: x => {destination = x;}}},
    fetch: async (url, options) => {
      requested.push(url.href);
      return options ? {ok: exists} : {ok: true, json: async () => ({latest: "0.2",
        versions: [{version: "0.1", title: "0.1"}, {version: "0.2", title: "0.2"}]})};
    },
  };
  vm.runInNewContext(fs.readFileSync(process.argv[2], "utf8"), context);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requested[0], "https://example.org/project/versions.json");
  selected.value = "0.1";
  await change();
  assert.equal(destination, exists
    ? "https://example.org/project/0.1/guide/nested/#section"
    : "https://example.org/project/0.1/");
}
check(true).then(() => check(false)).catch(error => {console.error(error); process.exit(1);});
""")
    subprocess.run([node, str(harness), str(script)], check=True, capture_output=True, text=True)


LLMS = DOCS / "llms.txt"

llms_txt = _script("llms_txt")

LLMS_REFERENCE = """
import numpy as np

dense = np.diag(np.asarray(d)) + np.asarray(U) @ np.asarray(U).T
inverse = np.linalg.inv(dense)
x = inverse @ np.asarray(y)
np.testing.assert_allclose(alpha, x, rtol=1e-10)
np.testing.assert_allclose(logdet, np.linalg.slogdet(dense)[1], rtol=1e-12)
np.testing.assert_allclose(precision_diag, np.diag(inverse), rtol=1e-10)
np.testing.assert_allclose(grad_d, 0.5 * (np.diag(inverse) - x**2), rtol=1e-9, atol=1e-12)
"""


@pytest.mark.parametrize(("path", "segments"), list(blocks(LLMS)))
def test_llms_txt_example_matches_numpy(path, segments, monkeypatch):
    run(path, (*segments, (LLMS_REFERENCE, None)), monkeypatch)


def test_llms_txt_has_one_example():
    assert len(list(blocks(LLMS))) == 1


def _missing_names(text):
    """The dotted `stx` names in `text` that the public API does not have."""
    import structax as stx

    missing = []
    for path in sorted(set(re.findall(r"\bstx((?:\.[A-Za-z_]\w*)+)", text))):
        value = stx
        for name in path[1:].split("."):
            public = getattr(value, "__all__", None) if inspect.ismodule(value) else None
            if not hasattr(value, name) or (public is not None and name not in public):
                missing.append(f"stx{path}")
                break
            value = getattr(value, name)
    return missing


def test_every_name_in_llms_txt_is_public():
    text = LLMS.read_text(encoding="utf-8")
    assert len(set(re.findall(r"\bstx\.\w+", text))) > 20
    assert _missing_names(text) == []


@pytest.mark.parametrize(
    "name",
    ["stx.CG", "stx.solver", "stx.methods.Jacobi", "stx.Status.FAILED", "stx.facade", "stx.api.np"],
)
def test_a_name_outside_the_public_api_is_reported(name):
    text = LLMS.read_text(encoding="utf-8")
    assert _missing_names(f"{text}\nCall `{name}(K)`.\n") == [name]


LLMS_SOURCE = f"""# Structax

Version: dev (unreleased main branch)

[Guide]({llms_txt.SITE}dev/guide/) and [compute]({llms_txt.SITE}dev/reference/#structax.compute).
See {llms_txt.SITE} and https://example.org/missing.
"""


def llms_site(tmp_path):
    site = build(tmp_path, "home")
    for page, body in (("guide", "text"), ("reference", '<h2 id="structax.compute">compute</h2>')):
        (site / page).mkdir(exist_ok=True)
        (site / page / "index.html").write_text(body)
    return site


@pytest.mark.parametrize("version", ["dev", "0.6", "1.10"])
def test_llms_txt_links_are_pinned_to_the_version(tmp_path, version):
    site = llms_site(tmp_path)
    source = tmp_path / "llms.txt"
    source.write_text(LLMS_SOURCE)
    assert llms_txt.write(source, site, version)
    text = (site / "llms.txt").read_text()
    assert f"{llms_txt.SITE}{version}/guide/" in text
    assert f"{llms_txt.SITE}{version}/reference/#structax.compute" in text
    assert f"/{version}/{version}/" not in text
    assert re.findall(r"^Version: (\S+)", text, re.M) == [version]
    assert ("/dev/" in text) == ("unreleased" in text) == (version == "dev")


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("dev/guide/", "dev/gone/", "no page"),
        ("dev/guide/", "dev/dev/guide/", "no page"),
        ("dev/guide/", "guide/", "not under"),
        ("dev/guide/", "latest/guide/", "not under"),
        ("structax/dev/guide/", "dev/guide/", "not under"),
        ("structax/dev/guide/", "0.6/guide/", "not under"),
        (f"{llms_txt.SITE}dev/guide/", "http://NKIYOHARA.github.io/dev/", "not under"),
        ("dev/guide/", "dev/../README.md", "outside"),
        ("dev/guide/", "dev/%2e%2e/README.md", "outside"),
        ("dev/guide/", "dev/guide/%2E%2E/../../README.md", "outside"),
        ("#structax.compute)", "#structax.compute.)", "no such anchor"),
        ("See", f"[ref]: {llms_txt.SITE}dev/reference/#structax.compute.", "no such anchor"),
        ("See", f"[ref]:\n  {llms_txt.SITE}dev/reference/#structax.compute.\n", "no such anchor"),
        ("See", f"<{llms_txt.SITE}dev/reference/#structax.compute.>", "no such anchor"),
        ("#structax.compute", "#structax.computed", "no such anchor"),
        (f"({llms_txt.SITE}dev/guide/)", "(guide/)", "relative link"),
        ("See", "::: structax.compute", "directive"),
        ("See", "<svg></svg>", "SVG"),
        ("See", "![plan](https://example.org/plan.png)", "embedded image"),
        ("See", "data:image/png;base64,AAAA", "embedded image"),
        ("See", '<div class="md-nav">menu</div>', "HTML markup"),
        ("See", "\u00e9" * (llms_txt.MAX_BYTES // 2), "over the limit"),
    ],
)
def test_unfit_llms_txt_is_rejected(tmp_path, old, new, problem):
    site = llms_site(tmp_path)
    source = tmp_path / "llms.txt"
    (tmp_path / "README.md").write_text("beside the site, never in it")
    assert old in LLMS_SOURCE
    source.write_text(LLMS_SOURCE.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        llms_txt.write(source, site, "0.6")
    assert not (site / "llms.txt").exists()


def test_a_bare_url_may_end_a_sentence(tmp_path):
    site = llms_site(tmp_path)
    text = f"{LLMS_SOURCE}\nRead {llms_txt.SITE}dev/reference/#structax.compute.\n"
    assert llms_txt.problems(text, site, "dev") == []


def test_delimited_links_without_extra_punctuation_are_accepted(tmp_path):
    site = llms_site(tmp_path)
    url = f"{llms_txt.SITE}dev/reference/#structax.compute"
    text = f"{LLMS_SOURCE}\n<{url}>.\n\n[one]: {url}\n[two]:\n  {url}\n"
    assert llms_txt.problems(text, site, "dev") == []


def test_the_formation_budget_in_llms_txt_is_the_implemented_one():
    import numpy as np

    import structax as stx

    text = " ".join(LLMS.read_text(encoding="utf-8").split())
    assert "An explicit limit replaces all of these allowances." in text
    d = stx.diag(np.ones(3))
    readout = stx.linalg.dense_entries(stx.kron(d, d))
    assert stx.compute(readout, limits=stx.Limits(max_dense_entries=None)).shape == (9, 9)
    for entries in (0, 80):
        with pytest.raises(stx.PlanningError):
            stx.compute(readout, limits=stx.Limits(max_dense_entries=entries))
    assert stx.Limits().dense_entry_limit([np.ones(3)], dimension=9) == 9
    assert stx.Limits().dense_entry_limit([np.ones((4, 5))], dimension=9) == 20


def test_llms_txt_needs_a_version_label_and_a_known_version(tmp_path):
    with pytest.raises(ValueError, match="exactly one line"):
        llms_txt.resolve(LLMS_SOURCE.replace("Version: dev", "Edition: dev"), "0.6")
    for version in ("latest", "0.6.0", "../0.6", ""):
        with pytest.raises(ValueError, match=r"dev or X\.Y"):
            llms_txt.resolve(LLMS_SOURCE, version)


def test_a_source_without_llms_txt_still_builds(tmp_path):
    site = llms_site(tmp_path)
    assert not llms_txt.write(tmp_path / "absent.txt", site, "0.5")
    assert not (site / "llms.txt").exists()


def test_the_docs_workflow_checks_llms_txt_between_build_and_upload():
    workflow = (ROOT / ".github/workflows/docs.yml").read_text(encoding="utf-8")
    steps = ("zensical build", "tooling/scripts/llms_txt.py", "actions/upload-artifact")
    positions = [workflow.index(step) for step in steps]
    assert positions == sorted(positions)
    assert [workflow.count(step) for step in steps] == [1, 1, 1]


def llms_build(tmp_path, text):
    """A built site whose llms.txt holds `text`, or has no llms.txt when it is None."""
    site = build(tmp_path, str(text))
    (site / "llms.txt").unlink(missing_ok=True)
    if text is not None:
        (site / "llms.txt").write_text(text)
    return site


def publish_llms(tmp_path, *builds):
    output = tmp_path / "published"
    for ref, text in builds:
        version_docs.assemble(llms_build(tmp_path, text), output, ref=ref)
    return output


def test_a_release_replaces_the_development_llms_txt_at_the_root(tmp_path):
    output = publish_llms(tmp_path, ("v0.5.0", None))
    assert not (output / "llms.txt").exists()
    publish_llms(tmp_path, ("main", "dev one"))
    assert (output / "llms.txt").read_text() == "dev one"
    publish_llms(tmp_path, ("main", "dev two"))
    assert (output / "llms.txt").read_text() == "dev two"
    publish_llms(tmp_path, ("v0.6.0", "release 0.6"))
    for path in ("llms.txt", "0.6/llms.txt", "latest/llms.txt"):
        assert (output / path).read_bytes() == b"release 0.6"
    assert (output / "dev/llms.txt").read_text() == "dev two"


def test_only_a_newer_release_replaces_the_root_llms_txt(tmp_path):
    output = publish_llms(tmp_path, ("v0.6.1", "0.6.1"), ("main", "dev"))
    assert (output / "llms.txt").read_text() == "0.6.1"
    assert (output / "dev/llms.txt").read_text() == "dev"
    publish_llms(tmp_path, ("v0.7.0", "0.7.0"), ("v0.6.2", "0.6.2"), ("v0.5.1", "0.5.1"))
    assert (output / "llms.txt").read_text() == "0.7.0"
    assert (output / "0.6/llms.txt").read_text() == "0.6.2"
    with pytest.raises(ValueError, match="newer"):
        publish_llms(tmp_path, ("v0.6.0", "0.6.0"))
    assert (output / "llms.txt").read_text() == "0.7.0"
    publish_llms(tmp_path, ("v0.7.1", "0.7.1"))
    assert (output / "llms.txt").read_text() == "0.7.1"


@pytest.mark.parametrize("ref", ["v0.6.0", "v0.6.1", "v0.7.0"])
def test_a_release_cannot_remove_a_published_llms_txt(tmp_path, ref):
    output = publish_llms(tmp_path, ("v0.5.0", None), ("v0.6.0", "0.6.0"))
    before = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="already has one"):
        publish_llms(tmp_path, (ref, None))
    assert {p: p.read_bytes() for p in output.rglob("*") if p.is_file()} == before
    publish_llms(tmp_path, ("main", "dev"), ("v0.5.1", None))
    for path in ("llms.txt", "0.6/llms.txt", "latest/llms.txt"):
        assert (output / path).read_text() == "0.6.0"


@pytest.mark.parametrize("root", ["main", "v0.6.0"])
def test_a_tag_without_llms_txt_leaves_the_root_and_other_versions(tmp_path, root):
    output = publish_llms(tmp_path, ("v0.4.0", None), (root, "kept"))
    before = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    publish_llms(tmp_path, ("v0.5.0", None))
    assert (output / "0.5/index.html").is_file()
    assert not (output / "0.5/llms.txt").exists()
    assert (output / "llms.txt").read_text() == "kept"
    frozen = {p for p in before if p.relative_to(output).parts[0] in ("0.4", "0.6", "dev")}
    assert frozen and all(p.read_bytes() == before[p] for p in frozen)


if __name__ == "__main__":
    RULES_PAGE.write_text(rules_page(), encoding="utf-8")
