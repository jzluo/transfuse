"""Import `.blood` files as Python modules."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .build import Extension


def load_extension(extension: Extension, fullname: str, places: dict[str, str]) -> ModuleType:
    """Load a built extension without adding it to `sys.modules`. `places` maps paths in tracebacks
    to the source files."""
    loader = importlib.machinery.ExtensionFileLoader(fullname, str(extension.path))
    spec = importlib.machinery.ModuleSpec(fullname, loader, origin=str(extension.path))
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    vars(module)["__blood_source__"].update(places)
    return module


def fill(module: ModuleType, extension: ModuleType) -> None:
    """Copy what a built extension defines into `module`, dropping what an older build defined."""
    built = vars(extension)
    kept = ("__name__", "__spec__", "__loader__", "__package__", "__file__", "__path__")
    for name in [name for name in vars(module) if name not in kept]:
        delattr(module, name)
    vars(module).update({name: value for name, value in built.items() if name not in kept})


class BloodLoader(importlib.abc.Loader):
    """Builds a package each time its module is executed, so `importlib.reload` picks up edits."""

    def __init__(self, location: Path):
        self.location = location

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
        return None

    def exec_module(self, module: ModuleType) -> None:
        from .build import BuildError, Source, build

        try:
            source = Source.read(self.location)
            extension = build(source)
        except BuildError as error:
            error.name, error.path = module.__name__, str(self.location)
            raise error.with_traceback(None) from None
        fill(module, load_extension(extension, module.__name__, source.places))


class BloodFinder(importlib.abc.MetaPathFinder):
    """Finds `name.blood`, or a folder `name` with a `package.blood`, on the import path."""

    def __init__(self, projects: dict[str, Path] | None = None):
        self.projects = projects or {}
        """Modules whose package isn't on the import path."""

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        location = self.projects.get(fullname)
        if location is None:
            location = self._search(fullname, sys.path if path is None else path)
            if location is None or self._python_has(fullname, path):
                return None
        origin = location / "package.blood" if location.is_dir() else location
        return importlib.util.spec_from_file_location(
            fullname, origin, loader=BloodLoader(location)
        )

    @staticmethod
    def _search(fullname: str, path: Sequence[str]) -> Path | None:
        # Every import runs this, so it uses plain strings and checks each file only once.
        name = fullname.rpartition(".")[2]
        for entry in path:
            stem = os.path.join(entry or ".", name)
            if os.path.isfile(f"{stem}.blood"):
                return Path(f"{stem}.blood")
            if os.path.isfile(f"{stem}/package.blood"):
                return Path(stem)
        return None

    @staticmethod
    def _python_has(fullname: str, path: Sequence[str] | None) -> bool:
        """Whether Python finds a module here itself, not counting folders without `__init__.py`."""
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        return spec is not None and spec.loader is not None


_finder = BloodFinder()


def install() -> None:
    """Let `import` find Blood packages. Python modules of the same name take precedence."""
    if _finder not in sys.meta_path:
        # This goes first, or Python would import a package's folder as a namespace package.
        sys.meta_path.insert(0, _finder)


def uninstall() -> None:
    if _finder in sys.meta_path:
        sys.meta_path.remove(_finder)


def add_project(name: str, location: str) -> None:
    """Import `name` from a package that isn't on the import path."""
    _finder.projects[name] = Path(location)
    install()
