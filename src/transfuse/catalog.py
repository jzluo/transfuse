"""Look up what the names in a Blood package mean."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import replace
from functools import cached_property

from .look import Look, LookError, split_doc
from .signature import (
    Case,
    Definition,
    Function,
    Generics,
    Impl,
    Service,
    Type,
    doc_comment,
    parse_definition,
    parse_impl,
    parse_service,
    parse_trait,
)

INTS = ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64")
FLOATS = ("f16", "f32", "f64")
SCALARS = {*INTS, *FLOATS, "bool"}
TYPES = ("struct", "enum", "refined")
_LISTED = ("Eq", "Ord", "Hash", "Show")
"""Built-in Blood traits whose `impl`s appear in a package's item list."""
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
_COMPLEX = {"f32": Type("nd.Complex64"), "f64": Type("nd.Complex128")}
_SPECIAL = {
    "std.bytes.Bytes", "std.path.OsPath", "std.bigint.BigInt", "std.time.Date",
    "std.time.TimeOfDay", "std.time.DateTime", "std.time.Timestamp", "std.time.Duration",
    "std.Uuid", "std.sys.Ipv4Addr", "std.sys.Ipv6Addr",
}  # fmt: skip


class Catalog:
    """The definitions that a package can use, read from the compiler on demand."""

    def __init__(
        self,
        items: Iterable[dict],
        show: Callable[[list[str]], dict[str, str]],
        others: Callable[[], Iterable[dict]] = tuple,
    ):
        self.items = {item["name"]: item for item in items}
        self._show = show
        self._read_others = others
        self._impls: dict[str, list[Impl]] = {}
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
                is_type = item is None or item["kind"] in TYPES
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
        kinds = (*TYPES, "trait", "service")
        self.load(p for p, item in self.items.items() if item["kind"] in kinds or item.get("doc"))

    def implementations(self, package: str) -> Iterator[tuple[str, str]]:
        """Each non-generic public trait of `package` paired with each defined type that implements
        it (including generic types that implement it for at least one set of type arguments)."""
        found = {}
        for path, item in self.items.items():
            if item["kind"] == "impl" and path.partition(".")[0] == package:
                impl, namespace = parse_impl(item["sig"]), path.rpartition(".")[0]
                trait = self.find(impl.trait.name, namespace)
                names = [name for name, _ in impl.generics]
                owner = self.resolve(impl.owner, namespace, names).name
                if trait in self.traits and not impl.trait.args and self.definition(owner):
                    found[trait, owner] = None
        yield from found

    @cached_property
    def _everything(self) -> dict[str, dict]:
        """`items` merged with external dependencies loaded lazily via `_read_others`."""
        return self.items | {item["name"]: item for item in self._read_others()}

    def _trait(self, name: str, namespace: str, items: Mapping[str, dict]) -> str:
        """Full path of a trait referenced in `namespace`. Traits not in `items` (such as `Copy`)
        keep their name with any leading `std.` stripped."""
        name = name.replace("r#", "")
        paths = _paths(name, namespace)
        found = (path for path in paths if items.get(path, {}).get("kind") == "trait")
        return next(found, name.removeprefix("std."))

    def bounds(self, generics: Generics, namespace: str) -> Generics:
        """Returns `generics` with the full paths of all trait and type names."""
        names = [name for name, _ in generics]

        def full(ty: Type) -> Type:
            args = tuple(self.resolve(arg, namespace, names) for arg in ty.args)
            items = self._items_for(f"{namespace}.{ty.name}")
            return Type(self._trait(ty.name, namespace, items), args)

        return tuple((name, tuple(map(full, some))) for name, some in generics)

    def impls(self, trait: str) -> list[Impl]:
        """Every known `impl` of `trait` (including external dependencies for external traits),
        with resolved names."""
        if trait not in self._impls:
            items, name = self._items_for(trait), trait.rpartition(".")[2]
            self._impls[trait] = []
            for path, item in items.items():
                if item["kind"] != "impl" or name not in item["sig"]:
                    continue
                impl, namespace = parse_impl(item["sig"]), path.rpartition(".")[0]
                if self._trait(impl.trait.name, namespace, items) == trait:
                    self._impls[trait].append(self._full_impl(impl, trait, namespace))
        return self._impls[trait]

    def _items_for(self, trait: str) -> dict[str, dict]:
        """Returns `self.items` for local traits, or `self._everything` for external traits."""
        package, dot, _ = trait.partition(".")
        return self._everything if dot and package not in self._packages else self.items

    def _full_impl(self, impl: Impl, trait: str, namespace: str) -> Impl:
        names = [name for name, _ in impl.generics]
        args = tuple(self.resolve(arg, namespace, names) for arg in impl.trait.args)
        owner = self.resolve(impl.owner, namespace, names)
        generics = self.bounds(impl.generics, namespace)
        definition = self.definition(owner.name)
        if definition and trait in definition.derives:
            generics = tuple((name, (*some, Type(trait))) for name, some in generics)
        return Impl(Type(trait, args), owner, generics)

    def lists_impls(self, trait: str, ty: Type) -> bool:
        """Whether `impls(trait)` is complete for `ty` (so a missing `impl` means `ty` doesn't
        implement `trait`)."""
        if self._items_for(trait).get(trait, {}).get("kind") == "trait":
            return True
        return trait in _LISTED and ty.name.partition(".")[0] in self._packages

    def can_implement(self, ty: Type, trait: str) -> bool:
        """Whether `ty` might implement an unlisted trait. Returns True whenever the definition
        alone isn't enough to rule it out, leaving the final check to the Blood compiler."""
        definition = self.definition(ty.name)
        if trait != "Copy":
            return True
        if definition:
            return "Copy" in definition.derives
        return ty.name not in ("str", "Vec", "Map", "Set")

    def find(self, name: str, namespace: str) -> str:
        """The full path of a name used in `namespace`."""
        name = name.replace("r#", "")
        if _is_special(name):
            return name
        paths = _paths(name, namespace)
        for path in paths:
            if path in self.items:
                return path
        paths.append(f"std.{name}")
        if special := next(filter(_is_special, paths), None):
            return special
        self.load(paths)
        return next((path for path in paths if self._known.get(path)), name)

    def service(self, name: str, namespace: str) -> str:
        """The full path of a service named in `namespace`."""
        name = name.replace("r#", "")
        paths = _paths(name, namespace)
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
        paths = _paths(name, namespace)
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

    def number(self, ty: Type) -> Type:
        """`nd.Complex64` or `nd.Complex128` for a struct that has the same fields and layout, and
        otherwise `ty`."""
        definition = self.definition(ty.name)
        if definition is None or not definition.in_c_layout or self.is_private(ty):
            return ty
        look = self.look(ty.name)
        if definition.kind != "struct" or definition.linear or look:
            return ty
        values = dict(zip(definition.generics, ty.args, strict=False))
        fields = definition.cases[0].fields
        parts = {str(f.type.substitute(values)) for f in fields}
        names = [(f.name, f.private) for f in fields]
        if names != [("re", False), ("im", False)] or len(parts) != 1:
            return ty
        return _COMPLEX.get(parts.pop(), ty)

    def is_private(self, ty: Type) -> bool:
        """Whether a type or one of its arguments is private, so the bridge can't name it."""
        definition = self.definition(ty.name)
        private = definition is not None and definition.private
        return private or any(map(self.is_private, ty.args))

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


def _paths(name: str, namespace: str) -> list[str]:
    """Candidate full paths for `name` referenced in `namespace`, from innermost scope outward."""
    scopes = namespace.split(".")
    return [".".join([*scopes[:i], name]) for i in range(len(scopes), -1, -1)]


def _is_special(path: str) -> bool:
    return path in _SPECIAL or path.startswith(_SPECIAL_PACKAGES)
