"""Public theorem discovery for installed distributions and custom Lean trees."""

import json
import re
from functools import cache
from importlib.resources import files
from pathlib import Path

_source_tokens = re.compile(r'/-|--[^\n]*|"(?:\\[\s\S]|[^"\\])*"|@\[')
_attribute_tokens = re.compile(_source_tokens.pattern + r"|\[|\]")
_comment_tokens = re.compile(r"/-|-/")
_headers = re.compile(
    r"^[ \t]*(?:namespace\s+([\w'.]+)"
    # Look ahead for an optional end name without consuming the next command.
    r"|end(?=\s+([\w'.]+))"
    r"|((?:(?:private|public|protected|noncomputable)\s+)*)theorem\s+([\w'.]+))",
    re.MULTILINE,
)


def _header_source(source: str) -> str:
    """Replace comments and attributes with whitespace, keeping strings opaque."""
    parts = []
    comments = brackets = position = 0
    while True:
        tokens = _attribute_tokens if brackets else _source_tokens
        if comments:
            tokens = _comment_tokens
        match = tokens.search(source, position)
        if not match:
            if not comments and not brackets:
                parts.append(source[position:])
            return "".join(parts)

        token = match[0]
        if not comments and not brackets:
            parts.append(source[position : match.start()])
            parts.append('""' if token.startswith('"') else " ")
        position = match.end()
        if token == "/-":
            comments += 1
        elif token == "-/":
            comments -= 1
        elif token in ("@[", "["):
            brackets += 1
        elif token == "]":
            brackets -= 1


def _declared(source):
    namespaces: list[str] = []
    for opened, closed, modifiers, name in _headers.findall(_header_source(source)):
        if opened:
            namespaces.append(opened)
        elif closed:
            if namespaces and namespaces[-1] == closed:
                namespaces.pop()
        elif "private" not in modifiers.split():
            full = name if name.startswith("Structax.") else ".".join((*namespaces, name))
            if full.startswith("Structax."):
                yield full


def _read_index(data: bytes) -> frozenset[str]:
    document = json.loads(data)
    if (
        not isinstance(document, dict)
        or document.get("schema") != "structax.lean.theorems"
        or type(document.get("version")) is not int
        or document["version"] != 1
    ):
        raise ValueError("Unsupported Structax theorem index")
    names = document.get("theorems")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name.startswith("Structax.") for name in names)
        or names != sorted(set(names))
    ):
        raise ValueError("Invalid theorem inventory")
    return frozenset(names)


@cache
def _installed() -> frozenset[str]:
    return _read_index(files(__package__).joinpath("theorem_index.json").read_bytes())


def theorems(*, lean_root: str | Path | None = None) -> frozenset[str]:
    """List public Structax theorem contracts, excluding auxiliary lemmas.

    With no argument, use the index from the built Lean library. A custom
    root selects local source declarations, even when the index is installed.
    """
    if lean_root is None:
        return _installed()
    root = Path(lean_root)
    paths = (root / "Structax.lean", *(root / "Structax").rglob("*.lean"))
    return frozenset(name for path in paths for name in _declared(path.read_text(encoding="utf-8")))
