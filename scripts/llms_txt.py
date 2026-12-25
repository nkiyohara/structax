"""Pin docs/llms.txt to one documentation version and check it against the built site.

The source links to the development documentation. The published copy of a release links
to its own version, so a reader who saves the file keeps matching pages. No network.
"""

import argparse
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

SITE = "https://nkiyohara.github.io/structax/"
MAX_BYTES = 16 * 1024
# Addresses that stay the same for every version.
UNVERSIONED = ("", "llms.txt")

_VERSION = re.compile(r"dev|\d+\.\d+")
_LABEL = re.compile(r"^Version: dev\b.*$", re.M)
_URL = re.compile(r"https?://[^\s<>()\[\]\"'`]+")
_LINK = re.compile(r"\]\(\s*([^)\s]*)")
_LEAKS = {
    "mkdocstrings directive": re.compile(r":::"),
    "SVG": re.compile(r"<svg\b|\.svg\b|image/svg", re.I),
    "embedded image": re.compile(r"!\[|<img\b|data:image/", re.I),
    "HTML markup": re.compile(r"<!doctype|<!--|</?[a-z][\w-]*(?:\s[^<>]*)?/?>", re.I),
}


def resolve(text: str, version: str) -> str:
    """The text for one version, with its label and every development link replaced."""
    if _VERSION.fullmatch(version) is None:
        raise ValueError(f"version must be dev or X.Y, not {version!r}")
    if len(_LABEL.findall(text)) != 1:
        raise ValueError("the source must have exactly one line that starts with 'Version: dev'")
    if version == "dev":
        return text
    return _LABEL.sub(f"Version: {version}", text).replace(f"{SITE}dev/", f"{SITE}{version}/")


class _Anchors(HTMLParser):
    def __init__(self):
        super().__init__()
        self.found = set()

    def handle_starttag(self, tag, attrs):
        self.found.update(value for name, value in attrs if name == "id" and value)


def _anchors(page: Path) -> set[str]:
    parser = _Anchors()
    parser.feed(page.read_text(encoding="utf-8"))
    return parser.found


def problems(text: str, site: Path, version: str) -> list[str]:
    """Everything that makes the resolved text unfit to publish with this built site."""
    found = []
    if (size := len(text.encode("utf-8"))) > MAX_BYTES:
        found.append(f"{size} bytes is over the limit of {MAX_BYTES}")
    found += [f"contains {name}" for name, leak in _LEAKS.items() if leak.search(text)]
    label = rf"^Version: {re.escape(version)}(?!\S)"
    if len(re.findall(label, text, re.M)) != 1:
        found.append(f"is not labelled as version {version}")
    found += [
        f"relative link: {target}"
        for target in _LINK.findall(text)
        if not target.startswith(("https://", "http://"))
    ]
    base = f"{SITE}{version}/"
    pinned = 0
    anchors: dict[Path, set[str]] = {}
    for url in dict.fromkeys(match.rstrip(".,;:") for match in _URL.findall(text)):
        if not url.startswith(SITE):
            continue
        if not url.startswith(base):
            if url.removeprefix(SITE) not in UNVERSIONED:
                found.append(f"not under {base}: {url}")
            continue
        pinned += 1
        target, _, anchor = url.removeprefix(base).partition("#")
        page = site / unquote(target)
        if not target or target.endswith("/"):
            page /= "index.html"
        if not page.is_file():
            found.append(f"no page in the built site: {url}")
        elif anchor:
            if page not in anchors:
                anchors[page] = _anchors(page)
            if unquote(anchor) not in anchors[page]:
                found.append(f"no such anchor in the built site: {url}")
    if not pinned:
        found.append(f"has no link under {base}")
    return found


def write(source: Path, site: Path, version: str) -> bool:
    """Write site/llms.txt. Return False for a source tree that predates the file."""
    if not (site / "index.html").is_file():
        raise ValueError("site must contain a built index.html")
    if not source.exists():
        return False
    text = resolve(source.read_text(encoding="utf-8"), version)
    if found := problems(text, site, version):
        raise ValueError("llms.txt cannot be published:\n  " + "\n  ".join(found))
    (site / "llms.txt").write_text(text, encoding="utf-8")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--version", required=True, help="dev or X.Y")
    args = parser.parse_args()
    if write(args.source, args.site, args.version):
        print(f"{args.site / 'llms.txt'}: version {args.version}, every link resolves")
    else:
        print(f"{args.source} does not exist, so this version has no llms.txt")


if __name__ == "__main__":
    main()
