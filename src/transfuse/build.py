"""Turn a Blood package into a Python extension module."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import keyword
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from collections.abc import Generator, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType

from . import audit
from .bridge import Bridge
from .catalog import TYPES, Catalog
from .cpu import check_source, current, start_source
from .declare import epilogue, prelude, stub_files
from .look import LookError
from .manifest import (
    clean,
    dependencies,
    field_text,
    list_field,
    native,
    native_paths,
    strings,
    without_native,
)
from .signature import doc_comment

BLOOD_VERSION = "0.0.26"
"""The version of Blood that transfuse is tested with, and that builds use by default."""
BRIDGE = "transfuse_bridge"
BUNDLED = Path(__file__).parent / "packages"
"""The Blood packages that come with transfuse, which other packages can depend on."""


def _macos_target() -> str:
    target = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "")
    valid = re.fullmatch(r"\d+(\.\d+){0,2}", target)
    return target if valid and [*map(int, target.split("."))] >= [14, 4] else "15.0"


MACOS_TARGET = _macos_target()
"""The oldest macOS that an extension runs on. Blood reads `MACOSX_DEPLOYMENT_TARGET` and ignores
versions before 14.4."""

FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
ABI = "abi3" if not FREE_THREADED else "abi3t" if sys.version_info >= (3, 15) else ""
"""The stable ABI that extensions use, if this Python has one. A build for `abi3` runs on Python
3.11 and later, and one for `abi3t` on free-threaded Python 3.15 and later."""
_SKIPPED_FOLDERS = {"target", "dist", "build", "node_modules", "__pycache__", "venv"}
_PIN = re.compile(r'\btoolchain:\s*"([^"]*)"\s*,?')
_NAMESPACE = re.compile(r"^[ \t]*namespace[ \t]+([\w.#]+)", re.MULTILINE)
MAIN = "transfuse_main"
"""The name that a `main` that uses Python has in the compiled copy. Blood only gives a function
named `main` services with a default layer, and `python.Python` doesn't have one."""
_MAIN = re.compile(
    r"^([ \t]*pub[ \t]+fn[ \t]+)main(?=\s*\(\s*\)[^{]*\bneeds\s*\{[^}]*\bpython\.Python\b)",
    re.MULTILINE,
)
_KEPT_BUILDS = 5
LOCAL = ".local"
"""The folder in a source distribution for packages from other folders, with a manifest for the
workspace's settings."""
_CAPS = ".Fs, .Net, .Process, .Env, .Stdio, .Tty, .Clock, .Random, .Db, .Scheduler"
"""Every capability that the bridge can grant to a package, including to pass on. The package's
manifest still limits which ones it uses."""
RUNTIME = Path(__file__).parent / "runtime"
"""Blood runtime files compiled into every bridge."""

_C_FILES = ("runtime.c", "objects.h")
"""C runtime files compiled into every extension."""
_ATTEMPTS = 8
"""How many times to retry without the bindings that the compiler rejects."""


class BuildError(ImportError):
    """A Blood package couldn't be built. The message includes the compiler's report."""


@dataclass(frozen=True)
class Source:
    """The files of one Blood package."""

    name: str
    location: Path
    """The `.blood` file, or the folder that contains `package.blood`."""
    files: dict[str, bytes]
    module: str
    """The last part of its import name in Python."""
    local: dict[str, tuple[Path, dict[str, bytes]]] = field(default_factory=dict)
    """The packages in other local folders that it depends on, with their folders and files."""
    grants: str = ""
    """The workspace's `grants` field, which gives capabilities to indirect dependencies."""
    toolchain: str = ""
    """The version of Blood that the project pins, or an empty string."""

    @classmethod
    def read(cls, location: Path) -> Source:
        location = location.resolve()
        return cls._folder(location) if location.is_dir() else cls._file(location)

    @classmethod
    def _file(cls, path: Path) -> Source:
        return cls.from_text(path.stem, path, path.read_text(encoding="utf-8"))

    @classmethod
    def from_text(cls, name: str, location: Path, text: str) -> Source:
        """A package made of a single file."""
        check_name(name)
        declared = _NAMESPACE.search(text)
        if declared is None:
            raise BuildError(f"{location} needs the line `namespace {name}` before its code")
        if declared[1].replace("r#", "") != name:
            raise BuildError(f"{location}: expected `namespace {name}`, found `{declared[1]}`")
        used = [package for package in _bundled() if re.search(rf"\b{package}\.\w", text)]
        deps = f", deps: [{', '.join(map(_dependency, used))}]" if used else ""
        manifest = f'Package {{ name: "{name}"{deps} }}\n'
        files = {"package.blood": manifest.encode(), f"{name}.blood": text.encode()}
        return cls(name, location, files, name)

    @classmethod
    def _folder(cls, folder: Path) -> Source:
        files = _package_files(folder)
        if "package.blood" not in files:
            raise BuildError(f"{folder} has no package.blood")
        manifest = _manifest_of(files)
        name = re.search(r'\bname:\s*"([^"]+)"', manifest)
        if name is None:
            raise BuildError(f"{folder / 'package.blood'} has no `name`")
        module = settings(folder).get("module-name", name[1]).rpartition(".")[2]
        check_name(name[1])
        _check_module(module)
        places = (folder / LOCAL, *folder.parents)
        workspace = next((p for p in places if (p / "workspace.blood").is_file()), None)
        members, root = {}, manifest
        if workspace:
            members = _members(workspace)
            root = clean((workspace / "workspace.blood").read_text(encoding="utf-8"))
            if (lock := workspace / "package.lock").is_file():
                files.setdefault("package.lock", lock.read_bytes())
        local: dict[str, tuple[Path, dict[str, bytes]]] = {}
        _find_local(folder, folder, manifest, members, local)
        pin = _PIN.search(root)
        grants, toolchain = field_text(root, "grants"), pin[1] if pin else ""
        return cls(name[1], folder, files, module, local, grants, toolchain)

    @cached_property
    def manifests(self) -> dict[str, str]:
        """The manifests of this package and its `local` ones, as `clean` leaves them."""
        packages = {self.name: self.files, **{k: files for k, (_, files) in self.local.items()}}
        return {name: _manifest_of(files) for name, files in packages.items()}

    @property
    def bundled(self) -> list[str]:
        """The packages in `BUNDLED` that this one and its `local` ones depend on."""
        deps = "".join(list_field(text, "deps") for text in self.manifests.values())
        return [name for name in _bundled() if f'"{name}"' in deps and name not in self.local]

    @property
    def places(self) -> dict[str, str]:
        """The real path of each file or folder that the compiler's messages name."""
        if self.location.is_dir():
            own = {f"{self.name}/": f"{self.location}/"}
        else:
            own = {f"{self.name}/{self.name}.blood": str(self.location)}
        own |= {f"{name}/": f"{folder}/" for name, (folder, _) in self.local.items()}
        return own | {f"{name}/": f"{BUNDLED / name}/" for name in self.bundled}

    @cached_property
    def numpy(self) -> bool:
        """Whether users of this package have NumPy."""
        if "nd" in self.bundled:
            return True
        if project := _pyproject(self.location).get("project"):
            groups = project.get("optional-dependencies", {}).values()
            needs = [
                *project.get("dependencies", []),
                *(need for group in groups for need in group),
            ]
            return any(re.match(r"numpy\b", need.strip(), re.IGNORECASE) for need in needs)
        return importlib.util.find_spec("numpy") is not None


def _manifest_of(files: dict[str, bytes]) -> str:
    return clean(files["package.blood"].decode())


def _package_files(folder: Path) -> dict[str, bytes]:
    """The Blood and C files of a package, and everything in the folders that its manifest lists for
    C code."""
    manifest = folder / "package.blood"
    text = clean(manifest.read_text(encoding="utf-8")) if manifest.is_file() else ""
    named = [Path(os.path.normpath(folder / path)) for path in native_paths(text)]
    named = [place for place in named if place.is_relative_to(folder)]
    suffixes = (".blood", ".c", ".h", ".inc", ".m") if named else (".blood",)
    found = {p for p in _walk(folder) if p.suffix in suffixes or p.name == "package.lock"}
    found |= {path for place in named for path in (place, *_walk(place)) if path.is_file()}
    found.discard(folder / "workspace.blood")
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(found)}


def _walk(folder: Path) -> Iterator[Path]:
    """The files in `folder`, skipping hidden entries, `_SKIPPED_FOLDERS` and nested packages."""
    for parent, folders, names in os.walk(folder):
        folders[:] = [
            name
            for name in folders
            if name[0] != "."
            and name not in _SKIPPED_FOLDERS
            and not Path(parent, name, "package.blood").is_file()
        ]
        yield from (Path(parent, name) for name in names if name[0] != ".")


def _members(workspace: Path) -> dict[str, Path]:
    """The folder of each package in a workspace, by name."""
    manifest = clean((workspace / "workspace.blood").read_text(encoding="utf-8"))
    out = {}
    for pattern in strings(manifest, "members"):
        for path in sorted(workspace.glob(f"{pattern}/package.blood")):
            if name := re.search(r'\bname:\s*"([^"]+)"', clean(path.read_text(encoding="utf-8"))):
                out[name[1]] = path.parent
    return out


def _find_local(
    root: Path, folder: Path, manifest: str, members: dict[str, Path], found: dict
) -> None:
    """Adds the packages in other folders that the one in `folder` depends on to `found`."""
    for name, dependency in dependencies(manifest).items():
        path = re.search(r'\.Path\s*\{\s*path:\s*"([^"]+)"', dependency)
        if name in found or (not path and "source:" in dependency):
            continue
        # A source distribution has them in `LOCAL`.
        places = [folder / path[1]] if path else [members[name]] if name in members else []
        places.append(root / LOCAL / name)
        place = next((p.resolve() for p in places if (p / "package.blood").is_file()), None)
        if place:
            files = {k: v for k, v in _package_files(place).items() if k != "package.lock"}
            found[name] = place, files
            _find_local(root, place, _manifest_of(files), members, found)


def _by_name(manifest: str) -> str:
    """The manifest without paths to other packages, which are staged in one workspace."""
    return re.sub(r"\bsource:\s*\.Path\s*\{[^}]*\}\s*,?", "", manifest)


def settings(folder: Path) -> dict:
    """The `[tool.transfuse]` table of a project."""
    return _pyproject(folder).get("tool", {}).get("transfuse", {})


def _pyproject(folder: Path) -> dict:
    path = folder / "pyproject.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _bundled() -> list[str]:
    return sorted(folder.name for folder in BUNDLED.iterdir() if folder.is_dir())


def _dependency(name: str) -> str:
    ffi = ", allow_ffi: true" if name == "python" else ""
    return f'Dep {{ name: "{name}"{ffi} }}'


def check_name(name: str) -> None:
    """Raises BuildError unless `name` works for both a Blood package and a Python module."""
    _check_module(name)
    if name in ("std", *_bundled()):
        raise BuildError(f"`{name}` is a reserved package name")


def _check_module(name: str) -> None:
    if not re.fullmatch(r"[A-Za-z_]\w*", name, re.ASCII) or keyword.iskeyword(name):
        raise BuildError(f"`{name}` can't be a Python module name")


@dataclass(frozen=True)
class Extension:
    name: str
    path: Path
    stubs: dict[str, str]
    """The text of each type stub, by its path relative to the module."""
    skipped: dict[str, str]
    """What isn't available in Python, and why."""


def cache_folder() -> Path:
    if path := os.environ.get("TRANSFUSE_CACHE"):
        return Path(path)
    if sys.platform == "darwin":
        return Path.home() / "Library/Caches/transfuse"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "transfuse"


def extension_suffix() -> str:
    return f".{ABI}.so" if ABI else sysconfig.get_config_var("EXT_SUFFIX")


def find_blood() -> str:
    installed = Path.home() / ".blood/bin/blood"
    if found := shutil.which("blood") or (str(installed) if installed.exists() else None):
        return found
    raise BuildError(
        "the Blood compiler isn't installed. See https://github.com/anomalyco/blood#get-started"
    )


def _toolchain(source: Source) -> str:
    """The version of Blood that builds use. Blood downloads it if it isn't installed."""
    return os.environ.get("BLOOD_TOOLCHAIN") or source.toolchain or BLOOD_VERSION


def build(source: Source, cpu: str | None = None) -> Extension:
    """Build `source` for `cpu`, which defaults to `BLOOD_CPU`. Returns the cached build if its
    inputs haven't changed."""
    cpu = cpu or current()
    work = _work_folder(source)
    out = work / "out" / _fingerprint(source, cpu)
    path = out / f"{source.module}{extension_suffix()}"
    with _building(source, work):
        if not path.exists():
            _Build(source, work, cpu).run(out, path)
            _prune(work / "out")
        os.utime(out)  # for _prune, which removes the least recently used builds
    details = json.loads((out / "details.json").read_text(encoding="utf-8"))
    return Extension(source.name, path, details["stubs"], details["skipped"])


def run_tests(source: Source, arguments: list[str]) -> int:
    """Run the package's Blood tests, with the bundled packages available."""
    work = _work_folder(source)
    with _building(source, work):
        return _Build(source, work, current()).test(arguments)


def _blood_stores() -> dict[Path, list[Path]]:
    """Workspace stores in Blood's cache, grouped by each workspace's parent folder."""
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    folder = Path(os.environ.get("BLOOD_CACHE_DIR") or Path(cache, "blood"))
    stores: dict[Path, list[Path]] = {}
    for origin in folder.glob("v1/ws/*/origin"):
        workspace = Path(json.loads(origin.read_text(encoding="utf-8"))["physical_path"])
        stores.setdefault(workspace.parent, []).append(origin.parent)
    return stores


def clear_cache() -> None:
    """Delete every cached build."""
    import fcntl

    stores = _blood_stores()
    # Match only folders with the 16-character hex suffix added by `_work_folder`.
    for lock in cache_folder().glob(f"*-{'[0-9a-f]' * 16}/lock"):
        with lock.open() as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            # The lock itself stays, because another process may be about to wait for it.
            for path in lock.parent.iterdir():
                if path.is_dir():
                    shutil.rmtree(path)
                elif path != lock:
                    path.unlink()
            for store in stores.get(lock.parent.resolve(), []):
                shutil.rmtree(store)


def _work_folder(source: Source) -> Path:
    key = hashlib.sha256(str(source.location).encode()).hexdigest()[:16]
    work = cache_folder() / f"{source.name}-{key}"
    work.mkdir(parents=True, exist_ok=True)
    return work


def _fingerprint(source: Source, cpu: str) -> str:
    compiler = Path(find_blood()).resolve()
    digest = hashlib.sha256()
    parts = [
        extension_suffix(),
        source.module,
        str(source.numpy),
        source.grants,
        _toolchain(source),
        f"{compiler} {compiler.stat().st_mtime_ns}",
        cpu,
        MACOS_TARGET,
        os.environ.get("BLOOD_CC", ""),
        *(
            f"{f.name} {f.stat().st_mtime_ns}"
            for f in sorted(Path(__file__).parent.rglob("*"))
            if f.suffix in (".py", ".c", ".h", ".blood")
        ),
    ]
    for part in [
        *(p.encode() for p in parts),
        *(x for kv in source.files.items() for x in (kv[0].encode(), kv[1])),
        *(
            x
            for name, (_, files) in source.local.items()
            for path, data in files.items()
            for x in (f"{name}/{path}".encode(), data)
        ),
    ]:
        digest.update(len(part).to_bytes(8, "little") + part)
    return digest.hexdigest()[:16]


@contextlib.contextmanager
def _building(source: Source, work: Path) -> Generator[None]:
    """Locks the folder of a package, and notes in errors if the version of Blood is untested."""
    import fcntl

    path = work / "lock"
    with path.open("w") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        try:
            yield
        except Exception as error:
            if (used := _toolchain(source)) != BLOOD_VERSION:
                error.add_note(
                    f"note: this build used the Blood toolchain `{used}`, "
                    f"but transfuse is tested with {BLOOD_VERSION}"
                )
            raise


def _prune(folder: Path) -> None:
    builds = sorted(folder.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in builds[_KEPT_BUILDS:]:
        shutil.rmtree(old, ignore_errors=True)


class _Build:
    """One build. Two Blood workspaces persist between builds so that each is incremental:

    - `api` holds only the package, and is where its public functions are read from.
    - `link` adds the generated bridge, appends helper code to the package's files
      (see `additions.py`), and compiles everything.
    """

    def __init__(self, source: Source, work: Path, cpu: str):
        self.source = source
        self.cpu = cpu
        self.env = {name: value for name, value in os.environ.items() if name != "BLOOD_CPU"}
        if cpu != "default":
            self.env["BLOOD_CPU"] = cpu
        if not (os.environ.get("BLOOD_TOOLCHAIN") or source.toolchain):
            # A newer `blood` can refuse this version in a manifest, but not in the environment.
            self.env["BLOOD_TOOLCHAIN"] = BLOOD_VERSION
            self.env.setdefault("BLOOD_TOOLCHAIN_AUTO", "1")
        self.blood = find_blood()
        self.cc = os.environ.get("BLOOD_CC") or "clang"
        self.work = work
        self.api = work / "api"
        self.link = work / "link"
        self.added = self.link / "additions.json"
        """JSON file recording the code added to each file in the previous build."""
        self._staged: dict[Path, bytes] = {}
        """The files in `link` without the added code."""
        self._early: subprocess.Popen[str] | None = None
        """A build started with the previous bridge while the package's API is read. The bridge
        usually stays the same if only function bodies changed."""

    def run(self, out: Path, path: Path) -> None:
        self._stage(self.api, [])
        added = json.loads(self.added.read_text("utf-8")) if self.added.exists() else {}
        self._staged = self._stage(self.link, [BRIDGE], added)
        if (self.link / BRIDGE / f"{BRIDGE}.blood").exists():
            self._early = self._start_library()
        try:
            self._run(out, path)
        finally:
            self._stop_early()

    def _run(self, out: Path, path: Path) -> None:
        catalog = self._read_api()
        for name in [name for name in catalog.items if name.endswith(f".{MAIN}")]:
            del catalog.items[name]
        excluded: dict[str, str] = {}
        simple: set[str] = set()
        for _ in range(_ATTEMPTS):
            try:
                bridge = Bridge(
                    self.source.name,
                    self.source.module,
                    self._docs(),
                    catalog,
                    excluded,
                    simple,
                    self.source.numpy,
                    {k: dependencies(text) for k, text in self.source.manifests.items()},
                )
                python = prelude(bridge), epilogue(bridge) + audit.attribute(bridge, self.source)
            except LookError as error:
                raise BuildError(f"{self.source.location}: {error}") from None
            if not bridge.bindings and not bridge.constants:
                raise self._nothing(bridge)
            library, refused = self._compile_blood(bridge, *python)
            if library:
                break
            again = {name for name in refused if bridge.can_be_simple(name)}
            simple |= again
            excluded |= {name: why for name, why in refused.items() if name not in again}
        else:
            raise BuildError(f"{self.source.location}: the generated bridge doesn't compile")
        runtime = self._compile_c()
        out.mkdir(parents=True, exist_ok=True)
        details = {"stubs": stub_files(bridge), "skipped": bridge.skipped}
        (out / "details.json").write_text(json.dumps(details), encoding="utf-8")
        self._link(runtime, library, path)

    def test(self, arguments: list[str]) -> int:
        self._stage(self.api, [])
        done = subprocess.run(
            [self.blood, "test", self.source.name, *arguments],
            cwd=self.api, env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
        )  # fmt: skip
        print(self._own_paths(done.stdout), end="")
        return done.returncode

    def _stage(
        self, workspace: Path, more: list[str], added: Mapping[str, str] = MappingProxyType({})
    ) -> dict[Path, bytes]:
        """Stage the source files and manifests for `more` into `workspace`, appending `added` to
        matching files. Returns the staged file bytes without `added`."""
        source = self.source
        wanted = {
            workspace / source.name / name: _MAIN.sub(rf"\1{MAIN}", data.decode()).encode()
            if name.endswith(".blood")
            else data
            for name, data in source.files.items()
        }
        for package, (_, files) in source.local.items():
            wanted |= {workspace / package / name: data for name, data in files.items()}
        for package, manifest in source.manifests.items():
            if grants := field_text(manifest, "grants"):
                manifest = re.sub(rf"{re.escape(grants)}\s*,?", "", manifest)
            manifest = _PIN.sub("", manifest)
            if more:
                manifest = without_native(manifest)  # since `_native` compiles the C code
            wanted[workspace / package / "package.blood"] = _by_name(manifest).encode()
        for package in source.bundled:
            for path in (BUNDLED / package).glob("*.blood"):
                if not path.name.endswith("_tests.blood"):
                    wanted[workspace / package / path.name] = path.read_bytes()
        for package in more:
            wanted[workspace / package / "package.blood"] = self._manifest(package).encode()
        members = ", ".join(f'"{m}"' for m in [source.name, *source.local, *source.bundled, *more])
        wanted[workspace / "workspace.blood"] = (
            f"Workspace {{\n    members: [{members}]\n    {source.grants}\n"
            f'    toolchain: "{source.toolchain or BLOOD_VERSION}"\n}}\n'
        ).encode()
        if lock := source.files.get("package.lock"):
            wanted[workspace / "package.lock"] = lock
        for package in (source.name, *source.local, *_bundled()):
            for old in (workspace / package).rglob("*"):
                if old.is_file() and old not in wanted:
                    old.unlink()
        for path, data in _with_added(wanted, workspace, added).items():
            _write_if_changed(path, data)
        # If Blood has to download the toolchain, this lets it show progress or prompt.
        show = [self.blood, "--help"]
        done = subprocess.run(show, cwd=workspace, env=self.env, stdout=subprocess.DEVNULL)
        if done.returncode != 0:
            self._blood(workspace, "--help")  # captures stderr and raises BuildError
        if lock:
            self._blood(workspace, "pkg", "fetch")
        return wanted

    def _native(self) -> list[str]:
        """Compiles the C code of the package and its `local` ones, and returns what to link."""
        objects, flags = [], []
        packages = {self.source.name: self.source.files}
        packages |= {name: files for name, (_, files) in self.source.local.items()}
        for name, files in packages.items():
            half = native(self.source.manifests[name], str(self.api / name))
            flags += half.linker_flags
            texts = [data for path, data in files.items() if not path.endswith(".blood")]
            for source in half.sources:
                parts = [source, self.cc, MACOS_TARGET, *half.compiler_flags]
                key = hashlib.sha256(b"\0".join([*map(str.encode, parts), *texts]))
                out = self.work / "native" / f"{key.hexdigest()[:16]}.o"
                objects.append(str(out))
                if not out.exists():
                    out.parent.mkdir(exist_ok=True)
                    partial = out.with_suffix(".tmp")
                    self._cc(
                        "-c", "-O2", "-fPIC", "-fvisibility=hidden", *half.compiler_flags, source,
                        "-o", str(partial),
                    )  # fmt: skip
                    partial.replace(out)
        for old in (self.work / "native").glob("*.o"):
            if str(old) not in objects:
                old.unlink()
        return objects + flags

    def _read_api(self) -> Catalog:
        name = self.source.name
        # `check` records the package in the store, which the queries below read.
        self._blood(self.api, "check")

        def read(packages: Iterable[str]) -> list[dict]:
            items = []
            for package in packages:
                flags = ("--sig", "--docs", "--outline", "--limit", "100000", "--json")
                listing = json.loads(self._blood(self.api, "map", *flags, package))
                if "sigs" not in listing:
                    raise self._failure(listing)
                items += listing["sigs"]
                # `sigs` only has the public items. A public type can have fields with private
                # types, and a public function's bounds can be private traits.
                items += [
                    item
                    for item in listing["outline"]
                    if item["visibility"] == "priv" and item["kind"] in (*TYPES, "trait")
                ]
            return items

        here = (name, *self.source.local)
        needed = {dep for text in self.source.manifests.values() for dep in dependencies(text)}
        others = sorted(needed - {*here, "std", *_bundled()})

        def show(names: list[str]) -> dict[str, str]:
            shown = json.loads(self._blood(self.api, "show", "--json", *names))
            # The output is a single definition, or a list if there are several.
            items = shown.get("items", [shown] if "text" in shown else [])
            return {item["name"]: item["text"] for item in items}

        items, namespaces = read(here), self._namespaces()
        for item in items:
            home = (n for n in namespaces if item["name"].startswith(f"{n}."))
            item["namespace"] = next(home, "")
        return Catalog(items, show, lambda: read(others))

    def _namespaces(self) -> list[str]:
        """The namespaces of the source's package, longest first."""
        files = self.source.files.items()
        texts = [data.decode() for path, data in files if path.endswith(".blood")]
        names = {name.replace("r#", "") for text in texts for name in _NAMESPACE.findall(text)}
        return sorted(names, key=len, reverse=True)

    def _nothing(self, bridge: Bridge) -> BuildError:
        reasons = "".join(f"\n  {name}: {why}" for name, why in bridge.skipped.items())
        return BuildError(f"{self.source.location} has nothing that Python can use{reasons}")

    def _docs(self) -> dict[str, str]:
        """The doc comment above each `namespace` line."""
        docs = {}
        for path, data in self.source.files.items():
            text = data.decode() if path.endswith(".blood") else ""
            if (match := _NAMESPACE.search(text)) and (doc := doc_comment(text[: match.start()])):
                docs.setdefault(match[1].replace("r#", ""), doc)
        return docs

    def _manifest(self, name: str) -> str:
        """The package.blood of a generated package that depends on the source's package."""
        source = self.source
        deps = [
            f'Dep {{ name: "{source.name}", caps: [{_CAPS}] }}',
            *map(_dependency, source.bundled),
        ]
        # Generated code can also mention packages that `source` or its `local` ones depend on.
        others: dict[str, str] = {}
        for manifest in reversed(source.manifests.values()):
            others |= dependencies(manifest)
        deps += [_by_name(text) for other, text in others.items() if other not in source.bundled]
        symbols = '"tf_*", "Py*", "blood_*", "realloc", "strerror", "strnlen", "@indirect"'
        return (
            f'Package {{\n    name: "{name}"\n    deps: [{", ".join(deps)}]\n'
            f"    ffi: Ffi {{ symbols: [{symbols}] }}\n}}\n"
        )

    def _compile_blood(
        self, bridge: Bridge, prelude: str, epilogue: str
    ) -> tuple[Path | None, dict[str, str]]:
        """Returns the compiled library, or None and the bindings that the compiler rejected."""
        folder = self.link / BRIDGE
        code = bridge.blood_source(BRIDGE, prelude, epilogue)
        added = bridge.additions.files()
        wanted = {folder / f"{BRIDGE}.blood": code.encode(), self.added: json.dumps(added).encode()}
        wanted |= _with_added(self._staged, self.link, added)
        wanted |= {folder / path.name: path.read_bytes() for path in RUNTIME.glob("*.blood")}
        if any(not path.exists() or path.read_bytes() != data for path, data in wanted.items()):
            self._stop_early()
            for path, data in wanted.items():
                _write_if_changed(path, data)
        process, self._early = self._early or self._start_library(), None
        try:
            self._finish(process)
        except BuildError as error:
            generated = [(f"{BRIDGE}/{BRIDGE}.blood", 1, code)]
            for file, text in added.items():
                line = self._staged[self.link / file].count(b"\n") + 1
                generated.append((self._own_paths(file), line, text))
            refused = _refused(str(error), generated, bridge)
            if not refused:
                raise
            return None, refused
        return self.link / "bridge.a", {}

    def _start_library(self) -> subprocess.Popen[str]:
        """Start compiling the package and its bridge to `bridge.a` and `bridge.h`."""
        return self._start(
            self.link, "build", BRIDGE, "--emit", "staticlib",
            "--emit-header", str(self.link / "bridge.h"), "-o", str(self.link / "bridge.a"),
        )  # fmt: skip

    def _stop_early(self) -> None:
        if self._early:
            self._early.kill()
            self._early.communicate()
            self._early = None

    def _compile_c(self) -> Path:
        files = {name: (Path(__file__).parent / name).read_bytes() for name in _C_FILES}
        header = (self.link / "bridge.h").read_bytes()
        include = sysconfig.get_path("include")
        if not Path(include, "Python.h").exists():
            raise BuildError(f"Python's C headers aren't installed (no Python.h in {include})")
        macro = {"abi3": "-DPy_LIMITED_API=0x030B0000", "abi3t": "-DPy_TARGET_ABI3T=0x030F0000"}
        abi = [macro[ABI]] if ABI else []
        for name, data in files.items():
            _write_if_changed(self.link / name, data)
        return self._object(
            "runtime.c", [*files.values(), header],
            "-Wall", "-Wno-unused-function", *abi, f"-I{include}",
        )  # fmt: skip

    def _object(self, name: str, inputs: list[bytes], *flags: str) -> Path:
        """Compile a C file in `link`, or reuse the cached object file if `inputs` and `flags`
        haven't changed."""
        context = "\0".join([self.cc, MACOS_TARGET, *flags]).encode()
        key = hashlib.sha256(b"\0".join([*inputs, context])).hexdigest()[:16]
        stem = name.removesuffix(".c")
        path = self.work / f"{stem}-{key}.o"
        if not path.exists():
            for old in self.work.glob(f"{stem}-*.o"):
                old.unlink()
            partial = path.with_suffix(".tmp")
            self._cc(
                "-c", "-O2", "-fPIC", "-fvisibility=hidden", *flags, name, "-o", str(partial),
            )  # fmt: skip
            partial.replace(path)
        return path

    def _link(self, runtime: Path, library: Path, path: Path) -> None:
        partial = path.with_name(path.name + ".tmp")
        if sys.platform == "darwin":
            entry = "PyModExport" if ABI == "abi3t" else "PyInit"
            flags = [
                "-bundle", "-undefined", "dynamic_lookup", "-Wl,-dead_strip", "-Wl,-x",
                f"-Wl,-exported_symbol,_{entry}_{self.source.module}",
            ]  # fmt: skip
        else:
            flags = [
                "-shared", "-Wl,-s", "-Wl,--gc-sections", "-Wl,--exclude-libs,ALL",
                "-Wl,-Bsymbolic",
            ]  # fmt: skip
        libraries = self._native()
        if sys.platform != "darwin":
            libraries += ["-lm", "-lpthread", "-ldl"]
        code = f"{check_source(self.cpu)}\n{start_source(self.source.module, ABI)}".encode()
        _write_if_changed(self.link / "start.c", code)
        start = self._object("start.c", [code])
        self._cc(*flags, str(runtime), str(start), str(library), *libraries, "-o", str(partial))
        partial.replace(path)

    def _cc(self, *args: str) -> None:
        target = [f"-mmacosx-version-min={MACOS_TARGET}"] if sys.platform == "darwin" else []
        try:
            done = subprocess.run(
                [self.cc, *target, *args], cwd=self.link, capture_output=True, text=True
            )
        except FileNotFoundError:
            raise BuildError(
                f"`{self.cc}` isn't installed. Blood needs Clang 16 or newer"
            ) from None
        if done.returncode != 0:
            raise BuildError(f"{self.cc} failed\n{done.stderr.strip()}")

    def _blood(self, workspace: Path, *args: str) -> str:
        return self._finish(self._start(workspace, *args), "--json" in args)

    def _start(self, workspace: Path, *args: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [self.blood, *args], cwd=workspace, env=self.env, text=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )  # fmt: skip

    def _finish(self, process: subprocess.Popen[str], json: bool = False) -> str:
        """Wait for a compiler process and return its stdout. With `json`, JSON error output is
        returned instead of raising."""
        try:
            out, err = process.communicate()
        except BaseException:
            process.kill()
            process.communicate()
            raise
        if process.returncode != 0 and not (json and out.startswith("{")):
            raise self._failure(err.strip() or out.strip())
        return out

    def _failure(self, report: str | dict) -> BuildError:
        """An error with paths to the user's files instead of the staged copies."""
        if isinstance(report, dict):
            report = "\n".join(report.get("diagnostics") or [report.get("message", str(report))])
        return BuildError(
            f"{self.source.location.name} didn't compile\n\n{self._own_paths(report)}"
        )

    def _own_paths(self, report: str) -> str:
        name, location = self.source.name, self.source.location
        report = re.sub(rf"\b{MAIN}\b", "main", report)
        if not location.is_dir():
            return report.replace(f"{name}/{name}.blood", str(location))
        return re.sub(rf"(?<![\w/.]){name}/(?=[\w/]+\.blood)", f"{location}/", report)


def _refused(report: str, generated: list[tuple[str, int, str]], bridge: Bridge) -> dict[str, str]:
    """Bindings whose generated code the compiler rejected, mapped to the rejection reasons.
    Each entry in `generated` is `(file, start_line, text)`."""
    parts = []
    for file, line, text in generated:
        blocks = []
        for block in text.split("\n\n"):
            blocks.append((line, block))
            line += block.count("\n") + 2
        parts.append((file, blocks))
    everything = [block for _, blocks in parts for _, block in blocks]
    out: dict[str, str] = {}
    for file, blocks in parts:
        pattern = (
            r"(?:rejected|unsupported(?: link:)?) ([^\n]*?) "
            rf"\([^\n]*?(?:at|in) {re.escape(file)}:(\d+)"
        )
        for reason, number in re.findall(pattern, report):
            before = [block for line, block in blocks if line <= int(number)]
            for binding in bridge.using(before[-1], everything) if before else ():
                out.setdefault(bridge.key(binding), f"Blood can't bridge it: {reason}")
    return out


def _with_added(
    files: Mapping[Path, bytes], workspace: Path, added: Mapping[str, str]
) -> dict[Path, bytes]:
    return {
        path: data + added.get(path.relative_to(workspace).as_posix(), "").encode()
        for path, data in files.items()
    }


def _write_if_changed(path: Path, data: bytes) -> None:
    """Write a file only if its content changed, so that Blood and Clang can reuse earlier work."""
    try:
        if path.read_bytes() == data:
            return
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
