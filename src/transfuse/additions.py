"""Blood code added to the user's packages.

Because the bridge is a separate package, it can only access public items. Some generated code
needs more than that: private fields can hold Python objects, and `requires` clauses or default
values can refer to private names. `Additions` collects that code to append to the declaring
file in the compiled copy of the package, in the same namespace, so it has the same visibility
and name resolution.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping
from typing import NamedTuple

from .catalog import Catalog
from .signature import Type, raw_path


class Home(NamedTuple):
    """Where code is added."""

    file: str
    """Relative to the workspace."""
    namespace: str


class Additions:
    def __init__(self, catalog: Catalog, packages: Mapping[str, Collection[str]]):
        self.catalog = catalog
        self.packages = packages
        """Maps each user package to the names of the packages it depends on."""
        self._names: dict[tuple[str, ...], str] = {}
        self._texts: dict[str, tuple[Home, str]] = {}

    def home(self, path: str, namespace: str, *types: Type) -> Home | None:
        """Where to add code for the function or type at `path` that mentions `types`, or None if
        its package isn't a user package or doesn't depend on a package used in `types`."""
        package = path.partition(".")[0]
        if package not in self.packages or self.missing(package, *types):
            return None
        return Home(self.catalog.items[path]["file"], namespace)

    def missing(self, package: str, *types: Type) -> list[str]:
        """Packages referenced in `types` that `package` doesn't depend on."""
        return sorted({*_packages(types)} - {package, "std", *self.packages[package]})

    def function(self, home: Home, key: tuple[str, ...], write: Callable[[str], str]) -> str:
        """Return the generated function name for `key`, creating it via `write(name)` if needed.
        `key[0]` prefixes the name. `write` may register helpers or recurse on `key`; if it raises,
        all functions added during the call are rolled back."""
        if key not in self._names:
            before = dict(self._names), dict(self._texts)
            name = self._names[key] = f"transfuse_{key[0]}_{len(self._names)}"
            try:
                self._texts[name] = home, write(name)
            except Exception:
                self._names, self._texts = before
                raise
        return self._names[key]

    def files(self) -> dict[str, str]:
        """The code to add to the end of each file."""
        homes: dict[Home, list[str]] = {}
        for home, text in self._texts.values():
            homes.setdefault(home, []).append(text)
        out: dict[str, str] = {}
        for home, texts in homes.items():
            parts = [f"namespace {raw_path(home.namespace)}", *texts]
            out[home.file] = out.get(home.file, "") + "\n\n" + "\n\n".join(parts) + "\n"
        return out


def _packages(types: Collection[Type]) -> Iterator[str]:
    """Package names referenced in `types`."""
    for ty in types:
        if "." in ty.name:
            yield ty.name.partition(".")[0]
        yield from _packages(ty.args)
