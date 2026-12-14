"""Public theorem discovery for installed distributions and custom Lean trees."""

import json
import re
from functools import cache
from importlib.resources import files
from pathlib import Path

_source_tokens = re.compile(
    r'/-|--[^\n]*|"(?:\\.|[^"\\])*"'
    r"|^[ \t]*namespace\s+([\w'.]+)"
    r"|^[ \t]*end\s+([\w'.]+)"
    r"|^[ \t]*"
    r"(?:@\[(?:(?!/-|--)[^\]\r\n])+\][ \t]*|(?:noncomputable|protected)[ \t]+)*"
    r"theorem\s+([\w'.]+)",
    re.MULTILINE,
)
_comment_tokens = re.compile(r"/-|-/")


def _declared(source):
    depth = position = 0
    namespaces: list[str] = []
    while match := (_comment_tokens if depth else _source_tokens).search(source, position):
        position = match.end()
        if match[0] == "/-":
            depth += 1
        elif match[0] == "-/":
            depth -= 1
        elif match[1]:
            namespaces.append(match[1])
        elif match[2]:
            if namespaces and namespaces[-1] == match[2]:
                namespaces.pop()
        elif match[3]:
            name = match[3]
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


def theorems(root: Path | None = None) -> frozenset[str]:
    """List public Structax theorem contracts, excluding auxiliary lemmas.

    With no argument, use the index from the built Lean library. A custom
    root selects local source declarations, even when the index is installed.
    """
    if root is None:
        return _installed()
    paths = (root / "Structax.lean", *(root / "Structax").rglob("*.lean"))
    return frozenset(name for path in paths for name in _declared(path.read_text(encoding="utf-8")))
