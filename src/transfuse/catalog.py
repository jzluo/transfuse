"""Look up what the names in a Blood package mean."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace

from .look import Look, LookError, split_doc
from .signature import (
    Case,
    Definition,
    Function,
    Service,
    Type,
    doc_comment,
    parse_definition,
    parse_service,
    parse_trait,
)

INTS = ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64")
FLOATS = ("f16", "f32", "f64")
SCALARS = {*INTS, *FLOATS, "bool"}
_TYPES = ("struct", "enum", "refined")
_LAYER = re.compile(
    r"^[ \t]*pub[ \t]+(?:shareable[ \t]+)?layer\b[^{=\n]*?(?:\bneeds\s*\{([^}]*)\}|\{|$)",
    re.MULTILINE,
)
"""The start of a layer, with its `needs`."""
_EXTERN = re.compile(r"^\s*pub\s+(shareable\s+)?extern\s+service\s", re.MULTILINE)
_SHAPES = {"?", "[]", "[;]", "()", "->", "view", "move"}
_BUILT_IN = {*SCALARS, *_SHAPES, "str", "Vec", "Option", "Map", "Set"}
# These have special conversions, so their definitions are never needed.
_SPECIAL_PACKAGES = ("nd.", "python.", "exact.")
_SPECIAL = {
    "std.bytes.Bytes", "std.path.OsPath", "std.bigint.BigInt", "std.time.Date",
    "std.time.TimeOfDay", "std.time.DateTime", "std.time.Timestamp", "std.time.Duration",
    "std.Uuid", "std.sys.Ipv4Addr", "std.sys.Ipv6Addr",
}  # fmt: skip


class Catalog:
    """The definitions that a package can use, read from the compiler on demand."""

    def __init__(self, items: Iterable[dict], show: Callable[[list[str]], dict[str, str]]):
        self.items = {item["name"]: item for item in items}
        self._show = show
        self._packages = {name.partition(".")[0] for name in self.items}
        """The packages whose definitions are all in `items`."""
        self._known: dict[str, Definition | None] = {}
        self._docs: dict[str, str] = {}
        self._looks: dict[str, Look | None] = {}
        self.traits: dict[str, list[tuple[Function, str]]] = {}
        """The functions of each public trait here, and their doc comments."""
        self.services: dict[str, Service] = {}
        """The public services looked up so far."""
        self.externs: dict[str, bool] = {}
        """The public `extern` services looked up so far, and whether they are `shareable`."""
        self._resolved: dict[str, Definition] = {}
        self._layers: dict[tuple[str, str], tuple[str, list[str]] | None] = {}

    def load(self, paths: Iterable[str]) -> None:
        """Read several definitions at once, which is faster than one at a time."""
        wanted = sorted({p for p in paths if p not in self._known and not _is_special(p)})
        if wanted:
            possible = [p for p in wanted if self._can_exist(p)]
            texts = self._show(possible) if possible else {}
            for path in wanted:
                text, item = texts.get(path, ""), self.items.get(path)
                is_type = item is None or item["kind"] in _TYPES
                self._known[path] = _parse(text) if is_type else None
                if item and item["kind"] == "trait" and item["visibility"] == "pub":
                    self.traits[path] = parse_trait(text) if "<" not in item["sig"] else []
                if service := parse_service(text):
                    self.services[path] = service
                if extern := _EXTERN.search(text):
                    self.externs[path] = extern[1] is not None
                doc = doc_comment(text) if item and item.get("doc") else ""
                try:
                    self._docs[path], self._looks[path] = split_doc(doc)
                except LookError as error:
                    raise LookError(f"{path}: {error}") from None

    def _can_exist(self, path: str) -> bool:
        """Whether `path` could exist as a qualified item. Asking the compiler takes a while."""
        package, dot, _ = path.partition(".")
        return path in self.items or bool(dot) and package not in self._packages

    def load_all(self) -> None:
        """Read every type, trait and service here, and everything here with a doc comment."""
        kinds = (*_TYPES, "trait", "service")
        self.load(p for p, item in self.items.items() if item["kind"] in kinds or item.get("doc"))

    def implementations(self, package: str) -> Iterator[tuple[str, str]]:
        """Each trait of a package, with a type from any package that implements it."""
        for path, item in self.items.items():
            if path.partition(".")[0] != package:
                continue
            found = re.fullmatch(r"impl ([\w.#]+) for ([\w.#]+)", item["sig"])
            if item["kind"] == "impl" and found:
                namespace = path.rpartition(".")[0]
                trait, owner = (self.find(name, namespace) for name in found.groups())
                if trait in self.traits:
                    yield trait, owner

    def find(self, name: str, namespace: str) -> str:
        """The full path of a name used in `namespace`."""
        name = name.replace("r#", "")
        if _is_special(name):
            return name
        scopes = namespace.split(".")
        paths = [".".join([*scopes[:i], name]) for i in range(len(scopes), 0, -1)]
        for path in paths:
            if path in self.items:
                return path
        paths += [name, f"std.{name}"]
        if special := next(filter(_is_special, paths), None):
            return special
        self.load(paths)
        return next((path for path in paths if self._known.get(path)), name)

    def service(self, name: str, namespace: str) -> str:
        """The full path of a service named in `namespace`."""
        name = name.replace("r#", "")
        scopes = namespace.split(".")
        paths = [".".join([*scopes[:i], name]) for i in range(len(scopes), -1, -1)]
        self.load(paths)
        known = self.services.keys() | self.externs.keys()
        return next((path for path in paths if path in known), name)

    def layer(self, name: str, namespace: str) -> tuple[str, list[str]] | None:
        """The full path of a layer named in `namespace`, and the names in its `needs`. None if it
        is private or a list of other layers."""
        if (name, namespace) not in self._layers:
            self._layers[name, namespace] = self._find_layer(name, namespace)
        return self._layers[name, namespace]

    def _find_layer(self, name: str, namespace: str) -> tuple[str, list[str]] | None:
        name = name.replace("r#", "")
        scopes = namespace.split(".")
        paths = [".".join([*scopes[:i], name]) for i in range(len(scopes), -1, -1)]
        texts = {path: self.items[path]["sig"] for path in paths if path in self.items}
        for path, text in (texts or self._show(paths)).items():
            if found := _LAYER.search(text):
                return path, re.findall(r"[\w.#]+", found[1] or "")
        return None

    def resolve(self, ty: Type, namespace: str, generics: Iterable[str] = ()) -> Type:
        """`ty` with the full path of every name."""

        def rename(part: Type) -> Type:
            name = part.name.removeprefix("std.")
            if name in _BUILT_IN or part.name in generics:
                return replace(part, name=name)
            return replace(part, name=self.find(part.name, namespace))

        return ty.map(rename)

    def known(self, path: str) -> Definition:
        """The definition of a type that must have one."""
        definition = self.definition(path)
        assert definition is not None, path
        return definition

    def definition(self, path: str) -> Definition | None:
        """The definition of the type `path` with full names, or None if it isn't a type."""
        if path in _BUILT_IN or _is_special(path):
            return None
        if path not in self._resolved:
            self.load([path])
            found = self._known[path]
            if found is None:
                return None

            def full(ty: Type) -> Type:
                return self.resolve(ty, found.namespace, found.generics)

            cases = tuple(
                Case(c.name, tuple(replace(f, type=full(f.type)) for f in c.fields), c.positional)
                for c in found.cases
            )
            base = full(found.base) if found.base else None
            self._resolved[path] = replace(found, cases=cases, base=base)
        return self._resolved[path]

    def implements(self, path: str, trait: str) -> bool:
        """Whether a type implements `Eq`, `Ord`, `Hash` or `Show`."""
        namespace, _, name = path.rpartition(".")
        definition = self.definition(path)
        return f"{namespace}.{trait}_for_{name}" in self.items or (
            definition is not None and trait in definition.derives
        )

    def doc(self, path: str) -> str:
        """The doc comment of an item in the package."""
        return self._docs.get(path, "")

    def look(self, path: str) -> Look | None:
        """The `@python` line in the doc comment of an item in the package."""
        return self._looks.get(path)


def _parse(text: str) -> Definition | None:
    """A type's definition, or None for other items, such as functions and services."""
    try:
        return parse_definition(text)
    except ValueError:
        return None


def _is_special(path: str) -> bool:
    return path in _SPECIAL or path.startswith(_SPECIAL_PACKAGES)
