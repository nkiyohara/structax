"""Assemble a versioned documentation tree without changing frozen releases.

The output may be an existing gh-pages checkout. Only the requested version and,
on a newest release, the latest alias and the root llms.txt are replaced. Development
builds write the root llms.txt until a release has one. No network or git operations.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

_RELEASE = re.compile(r"v(\d+)\.(\d+)\.(\d+)")
_VERSION = re.compile(r"\d+\.\d+")


def destination(ref: str, version: str | None = None) -> tuple[str, tuple[int, ...] | None]:
    """Resolve an exact main branch or release tag; reject arbitrary path inputs."""
    if ref in ("main", "refs/heads/main"):
        if version not in (None, "dev"):
            raise ValueError("main builds publish only to dev")
        return "dev", None
    match = _RELEASE.fullmatch(ref.removeprefix("refs/tags/"))
    if match is None:
        raise ValueError("ref must be main or a stable vX.Y.Z release tag")
    release = tuple(map(int, match.groups()))
    expected = f"{release[0]}.{release[1]}"
    if version not in (None, expected):
        raise ValueError(f"{ref} must publish to {expected}")
    return expected, release


def _redirect(path: Path, target: str):
    path.mkdir(parents=True, exist_ok=True)
    (path / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        f'<meta http-equiv="refresh" content="0; url={target}">'
        f'<title>Structax documentation</title><a href="{target}">Documentation</a></html>\n',
        encoding="utf-8",
    )


def _publish_llms_txt(site: Path, output: Path, *, newest: bool, releases: list[str]):
    """Copy the build's llms.txt to the root if it is the newest release with one.

    A development build fills the root only while no release has the file. The copy is
    plain text, since a client that reads llms.txt does not follow an HTML redirect.
    """
    source = site / "llms.txt"
    if not source.is_file():  # The tag predates the file. Keep what is published.
        return
    released = any((output / version / "llms.txt").is_file() for version in releases)
    if newest or not released:
        shutil.copyfile(source, output / "llms.txt")


def assemble(site: Path, output: Path, *, ref: str, version: str | None = None) -> dict:
    """Copy one build and return the complete manifest, preserving all other versions."""
    site, output = Path(site).resolve(), Path(output).resolve()
    name, release = destination(ref, version)
    if not (site / "index.html").is_file():
        raise ValueError("site must contain a built index.html")
    if site == output or site in output.parents or output in site.parents:
        raise ValueError("site and output must be separate directory trees")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "versions.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {
            "versions": [],
            "latest": None,
        }
    )
    published = {entry["version"]: entry for entry in manifest["versions"]}
    # Older patches must not replace a newer build of the same minor release.
    old = published.get(name)
    if old and release is not None:
        _, old_release = destination(old["ref"])
        if old_release is not None and release < old_release:
            raise ValueError(f"{name} already contains a newer release than {ref}")
    target = output / name
    newest = release is not None and all(
        release[:2] >= tuple(map(int, v.split("."))) for v in published if _VERSION.fullmatch(v)
    )
    # Check before replacing a tree: a release must not remove an llms.txt already served.
    if release is not None and not (site / "llms.txt").is_file():
        replaced = [target, output / "latest"] if newest else [target]
        if lost := [tree.name for tree in replaced if (tree / "llms.txt").is_file()]:
            raise ValueError(f"{ref} has no llms.txt, but {' and '.join(lost)} already has one")
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(site, target)
    published[name] = {"version": name, "title": name, "ref": ref, "url": f"{name}/"}
    releases = [v for v in published if _VERSION.fullmatch(v)]
    latest = max(releases, key=lambda v: tuple(map(int, v.split("."))), default=None)
    if newest:
        alias = output / "latest"
        if alias.exists():
            shutil.rmtree(alias)
        shutil.copytree(site, alias)
    _publish_llms_txt(site, output, newest=newest, releases=releases)
    manifest = {
        "latest": latest,
        "versions": sorted(
            published.values(),
            key=lambda entry: (
                entry["version"] == "dev",
                tuple(-int(n) for n in entry["version"].split("."))
                if entry["version"] != "dev"
                else (),
            ),
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _redirect(output, "latest/" if latest is not None else "dev/")
    (output / ".nojekyll").touch()
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--version")
    args = parser.parse_args()
    assemble(args.site, args.output, ref=args.ref, version=args.version)


if __name__ == "__main__":
    main()
