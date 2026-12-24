"""Read the fields of a `package.blood` that a build needs. Blood does the validation."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass


def clean(manifest: str) -> str:
    """A manifest without comments or spaces before colons, as the other functions here expect."""
    for pattern in (r"//[^\n]*", r"\s+(?=:)"):
        manifest = re.sub(rf'("(?:[^"\\]|\\.)*")|{pattern}', lambda m: m[1] or "", manifest)
    return manifest


def field_text(manifest: str, name: str) -> str:
    """The text of a `name: [...]` field, or an empty string."""
    start = re.search(rf"\b{name}:\s*\[", manifest)
    return _enclosed(manifest, start.start(), "[]") if start else ""


def list_field(manifest: str, name: str) -> str:
    return field_text(manifest, name).partition("[")[2].removesuffix("]")


def strings(manifest: str, name: str) -> list[str]:
    return re.findall(r'"([^"]*)"', list_field(manifest, name))


def blocks(manifest: str, kinds: str) -> list[str]:
    """The text of each `Kind { ... }`. `kinds` is a regular expression."""
    starts = re.finditer(rf"\b(?:{kinds})\s*(?=\{{)", manifest)
    return [_enclosed(manifest, start.start(), "{}") for start in starts]


def around(manifest: str, field: str) -> list[str]:
    """The text inside each block with a matching field. `field` is a regular expression."""
    out = []
    for match in re.finditer(field, manifest):
        start, depth = match.start(), 1
        while start and depth:
            start -= 1
            depth += (manifest[start] == "}") - (manifest[start] == "{")
        out.append(_enclosed(manifest, start, "{}"))
    return out


def _enclosed(text: str, start: int, brackets: str) -> str:
    """The text from `start` to the end of the first pair of brackets."""
    depth = 0
    for at in range(text.index(brackets[0], start), len(text)):
        depth += (text[at] == brackets[0]) - (text[at] == brackets[1])
        if depth == 0:
            return text[start : at + 1]
    return ""


def dependencies(manifest: str) -> list[str]:
    """The text of each `Dep { ... }` in `deps`."""
    return blocks(list_field(manifest, "deps"), "Dep")


def dependency_names(manifest: str) -> set[str]:
    return set(re.findall(r'\bname:\s*"([^"]+)"', " ".join(dependencies(manifest))))


def native_paths(manifest: str) -> list[str]:
    """The C files, header folders and library folders that a package lists, for all platforms."""
    return [
        path
        for link in blocks(manifest, "Link")
        for name in ("c_sources", "include_dirs", "lib_dirs")
        for path in strings(link, name)
    ]


@dataclass(frozen=True)
class Native:
    """A package's C code on this platform, which Blood's static libraries don't include."""

    sources: list[str]
    compiler_flags: list[str]
    linker_flags: list[str]


def native(manifest: str, folder: str) -> Native:
    """Reads the `Link { ... }` blocks of the package in `folder`."""
    platform = "macos" if sys.platform == "darwin" else "linux"
    starts = re.finditer(rf"\b(?:common|{platform}):\s*(?=Link\b)", manifest)
    links = [blocks(manifest[start.end() :], "Link")[0] for start in starts]

    def all_of(name: str) -> list[str]:
        return [text for link in links for text in strings(link, name)]

    def placed(flag: str) -> str:
        """Makes `-Idir` and `-Ldir` relative to the package's folder, unless they are absolute."""
        return re.sub(r"^-[IL](?!/)", lambda option: f"{option[0]}{folder}/", flag)

    return Native(
        [f"{folder}/{path}" for path in all_of("c_sources")],
        [placed(flag) for flag in [f"-I{d}" for d in all_of("include_dirs")] + all_of("c_flags")],
        [placed(flag) for flag in [f"-L{d}" for d in all_of("lib_dirs")] + all_of("ld_flags")]
        + [f"-l{name}" for name in all_of("libs")]
        + [part for name in all_of("frameworks") for part in ("-framework", name)],
    )


def without_native(manifest: str) -> str:
    for link in blocks(manifest, "Link"):
        manifest = manifest.replace(link, "Link {}")
    return manifest
