"""Programs: a Blood `main` that uses Python, as an executable that starts Python by itself."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import sysconfig
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

from .build import (
    _NAMESPACE,
    MAIN,
    BuildError,
    Source,
    _Build,
    _building,
    _fingerprint,
    _prune,
    _work_folder,
    _write_if_changed,
)
from .catalog import SCALARS, Catalog
from .cpu import check_source, current
from .crossing import Unsupported, indent
from .manifest import clean
from .services import HOST_SERVICES, TASKS, default_layers
from .signature import UNIT, Case, Function, Type, parse_function, raw, raw_path

PROGRAM = "transfuse_program"
VERSION = sysconfig.get_config_var("LDVERSION")
"""This Python's version as its library and folder names spell it: `3.14`, or `3.14t`."""
_MAIN = re.compile(r"^([ \t]*pub[ \t]+fn[ \t]+)main(?=\s*\()", re.MULTILINE)
_HALF = Path(__file__).with_name("program.c")
_OBJECTS = Path(__file__).with_name("objects.h")


def run(location: Path, arguments: list[str]) -> NoReturn:
    """Build the program if needed, and replace this process with it."""
    path = build_program(location, here=True)
    sys.stdout.flush()
    os.execv(path, [path, *arguments])


def build_binary(location: Path, folder: Path) -> Path:
    """Put the executable of a program in `folder`."""
    built = build_program(location)
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f".{built.name}.tmp"
    shutil.copy2(built, partial)
    return partial.replace(folder / built.name)


def build_program(location: Path, here: bool = False) -> Path:
    """Build a program's executable, unless it is cached. With `here`, it can also import Python
    modules from the folder of its source."""
    if not location.exists():
        raise BuildError(f"{location} doesn't exist")
    source, entry = _renamed(Source.read(location))
    settings = _settings(source, entry, here)
    library = libpython()
    work = _work_folder(source)
    parts = [_fingerprint(source, current()), settings, str(library), _HALF.read_text("utf-8")]
    key = hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]
    path = work / "programs" / key / source.name
    with _building(source, work):
        if not path.exists():
            _Program(source, work, entry, settings, library).build(path)
            _prune(work / "programs")
        os.utime(path.parent)
    return path


def _renamed(source: Source) -> tuple[Source, str]:
    """A copy of the source with its `main` renamed, because Blood doesn't let other packages call a
    function named `main`, and its new full name."""
    manifest = source.files["package.blood"]
    if not source.location.is_dir():
        # `std.os.print` calls C functions, which a package has to declare.
        manifest = manifest.replace(b"{", b"{ ffi: Ffi {},", 1)
    found = re.search(r'\bentry:\s*"([\w.#]+)\.main"', clean(manifest.decode()))
    namespace = found[1].replace("r#", "") if found else source.name
    for name, data in source.files.items():
        text = data.decode() if name.endswith(".blood") else ""
        if (match := _NAMESPACE.search(text)) and match[1].replace("r#", "") == namespace:
            renamed, count = _MAIN.subn(rf"\1{MAIN}", text, count=1)
            if count:
                files = source.files | {"package.blood": manifest, name: renamed.encode()}
                return replace(source, files=files), f"{namespace}.{MAIN}"
    raise BuildError(f"{source.location} has no `pub fn main()` in `namespace {namespace}`")


def libpython() -> Path:
    """This Python's shared library."""
    find = sysconfig.get_config_var
    file = f"libpython{VERSION}.{'dylib' if sys.platform == 'darwin' else 'so'}"
    base, folder = Path(sys.base_prefix), Path(find("LIBDIR") or "")
    places = [base / "Python"] if find("PYTHONFRAMEWORK") else []
    places += [p / file for p in (base / "lib", folder, folder / (find("MULTIARCH") or ""))]
    places.append(Path(find("LIBPL") or "") / file)
    if found := next((p for p in places if p.is_file()), None):
        return found
    raise BuildError(
        f"building a program needs {file}, which {sys.executable} doesn't include. "
        "On Debian and Ubuntu, install python3-dev. With pyenv, install Python with "
        "PYTHON_CONFIGURE_OPTS=--enable-shared"
    )


def _settings(source: Source, entry: str, here: bool) -> str:
    """The C macros with which program.c finds Python and names the source."""
    location = source.location
    if here:
        names = source.places
    elif location.is_dir():
        names = {f"{source.name}/": ""}
    else:
        names = {f"{source.name}/{source.name}.blood": location.name}
    names[entry] = _own_name(entry)
    values = {
        "TF_PYTHON": sys.executable,
        "TF_BASE_PYTHON": getattr(sys, "_base_executable", sys.executable),
        "TF_LIBRARY": Path(sysconfig.get_path("stdlib")).name,
    }
    if here:
        values["TF_FOLDER"] = str(location if location.is_dir() else location.parent)
    macros = {name: c_string(value) for name, value in values.items()}
    macros["TF_NAMES"] = ", ".join(
        f"{{{c_string(staged)}, {c_string(name)}}}" for staged, name in names.items()
    )
    return "".join(f"#define {name} {value}\n" for name, value in macros.items())


class _Program(_Build):
    """One build of a program: a library with the package and a wrapper around its `main`, and the C
    code that starts Python and calls it."""

    def __init__(self, source: Source, work: Path, entry: str, settings: str, python: Path):
        super().__init__(source, work, current())
        self.link = work / "program"
        self.entry = entry
        self.settings = settings
        self.python = python

    def build(self, path: Path) -> None:
        self._stage(self.api, [])
        self._stage(self.link, [PROGRAM])
        catalog = self._read_api()
        code = Wrapper(catalog, self.entry).source()
        _write_if_changed(self.link / PROGRAM / f"{PROGRAM}.blood", code.encode())
        self._blood(
            self.link, "build", PROGRAM, "--emit", "staticlib",
            "--emit-header", str(self.link / "blood.h"), "-o", str(self.link / "program.a"),
        )  # fmt: skip
        half = self._compile_half()
        _write_if_changed(self.link / "cpu.c", check_source(self.cpu).encode())
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.tmp")
        if sys.platform == "darwin":
            flags = ["-Wl,-dead_strip", "-Wl,-x", f"-Wl,-rpath,{self.python.parent}"]
        else:
            folder = self.python.resolve().parent
            flags = ["-Wl,-s", "-Wl,--gc-sections", f"-Wl,-rpath,{folder}"]
            flags += ["-lm", "-lpthread", "-ldl"]
        self._cc(
            "-O2",
            str(half),
            "cpu.c",
            "program.a",
            *self._native(),
            str(self.python),
            *flags,
            "-o",
            str(partial),
        )
        partial.replace(path)

    def _compile_half(self) -> Path:
        """Compile the C code, or reuse it if only the Blood code changed."""
        files = {
            "program.c": _HALF.read_bytes(),
            "objects.h": _OBJECTS.read_bytes(),
            "settings.h": self.settings.encode(),
        }
        include = sysconfig.get_path("include")
        header = (self.link / "blood.h").read_bytes()
        parts = [*files.values(), header, include.encode(), self.cc.encode()]
        key = hashlib.sha256(b"\0".join(parts)).hexdigest()[:16]
        half = self.work / f"program-{key}.o"
        if half.exists():
            return half
        if not Path(include, "Python.h").exists():
            raise BuildError(f"Python's C headers aren't installed (no Python.h in {include})")
        for old in self.work.glob("program-*.o"):
            old.unlink()
        for name, data in files.items():
            _write_if_changed(self.link / name, data)
        partial = half.with_suffix(".tmp")
        warnings = ["-Wall", "-Wno-deprecated-declarations"]
        self._cc("-c", "-O2", *warnings, f"-I{include}", "program.c", "-o", str(partial))
        partial.replace(half)
        return half


class Wrapper:
    """Blood code that calls a program's `main` with the services it needs, and reports an error
    that it fails with."""

    def __init__(self, catalog: Catalog, entry: str):
        self.catalog = catalog
        self.entry = entry
        self.name = _own_name(entry)
        self.namespace = entry.rpartition(".")[0]
        self._texts: dict[str, str] = {}
        """Blood functions that format the enums in errors, by type."""

    def source(self) -> str:
        main = parse_function(self.catalog.items[self.entry]["sig"])
        if main.params:
            raise BuildError(f"`{self.name}` can't have parameters. See `std.os.args()`")
        call = [f"{raw_path(self.entry)}(){'?' if main.fails else ''}"]
        if main.returns == UNIT:
            call.append("0")
        body = call
        if main.fails:
            body = ["try {", *indent(call), "} catch {", *indent(self._arms(main)), "}"]
        body = [f"provide {{ {', '.join(self._layers(main))} }} {{", *indent(body), "}"]
        lines = ['@export("tf_program")', "pub fn program() -> u8 {", *indent(body), "}"]
        return "\n\n".join([_SERVICE, *self._texts.values(), "\n".join(lines)]) + "\n"

    def _layers(self, main: Function) -> list[str]:
        """The layers for the services that `main` needs, the same ones that Blood would use."""
        return list(dict.fromkeys(["Program", *self._provide(main.needs, self.namespace)]))

    def _provide(self, needs: Iterable[str], namespace: str) -> Iterator[str]:
        for name in needs:
            service = self.catalog.service(name, namespace)
            if service in HOST_SERVICES:
                yield "std.sys.Host"
            elif service == TASKS:
                yield "std.tasks.PoolTasks"
            elif service in self.catalog.services:
                try:
                    layers, more = default_layers(self.catalog, service)
                except Unsupported as reason:
                    raise BuildError(f"`{self.name}` needs `{service}`: {reason}") from None
                if not layers:
                    raise BuildError(
                        f"`{self.name}` needs `{service}`, which has no default layer. "
                        f"Leave it out of `needs`, and `provide` a layer inside `main`"
                    )
                yield from self._provide(more, namespace)
                yield from map(raw_path, layers)
            else:
                # An `extern service` is its own layer.
                yield raw_path(self.catalog.find(name, namespace))

    def _arms(self, main: Function) -> Iterator[str]:
        """Match arms that report each error that `main` can fail with."""
        paths = [self.catalog.find(name, self.namespace) for name in main.fails]
        sealed = [path for path in paths if self._is_sealed(path)]
        if len(sealed) > 1:
            raise BuildError(
                f"`{self.name}` fails with `{sealed[0]}` and `{sealed[1]}`, which both have "
                "private fields, so Blood can't distinguish them here. "
                "Catch one of them inside `main`"
            )
        for path in paths:
            if path not in sealed:
                definition = self.catalog.definition(path)
                for case in definition.cases if definition else ():
                    pattern, text = self._case(path, case)
                    name = _short(path) + ("." if case.name else "")
                    pipe = "v0 is .BrokenPipe" if path == "std.sys.IoError" else "false"
                    yield f'{pattern} => Program.failed("{name}{text}", {pipe}),'
        if sealed == ["python.Error"]:
            yield "e => Program.uncaught(e.id()),"
        elif sealed:
            yield f'_ => Program.failed("{_short(sealed[0])}", false),'

    def _is_sealed(self, path: str) -> bool:
        """Whether other packages can't match on this type because it has private fields."""
        definition = self.catalog.definition(path)
        return path == "python.Error" or (
            definition is not None
            and definition.kind == "struct"
            and any(f.private for f in definition.cases[0].fields)
        )

    def _case(self, path: str, case: Case) -> tuple[str, str]:
        """A pattern that matches a struct or a variant, and string text that shows its fields."""
        pattern = raw_path(path) + (f".{raw(case.name)}" if case.name else "")
        texts = [self._text(f.type, f"v{k}") for k, f in enumerate(case.fields)]
        if case.positional:
            names = [f"v{k}" if text else "_" for k, text in enumerate(texts)]
            pattern += f"({', '.join(names)})"
            shown = [text or ".." for text in texts]
        else:
            names = [f"{raw(f.name)}: v{k}" for k, f in enumerate(case.fields) if texts[k]]
            names += [] if all(texts) and texts else [".."]
            pattern += f" {{ {', '.join(names)} }}" if case.fields or not case.name else ""
            shown = [
                f"{f.name}: {text or '..'}" for f, text in zip(case.fields, texts, strict=True)
            ]
        opening, closing = "()" if case.positional else (" { ", " }")
        return pattern, case.name + (opening + ", ".join(shown) + closing if shown else "")

    def _text(self, ty: Type, value: str) -> str:
        """String text that shows a value, or an empty string if its type can't be shown."""
        if ty.name in SCALARS or ty.name == "str" or self.catalog.implements(ty.name, "Show"):
            return f"${{{value}}}"
        definition = self.catalog.definition(ty.name)
        if definition is None or definition.kind != "enum" or ty.args:
            return ""
        if ty.name not in self._texts:
            function = f"text_{len(self._texts)}"
            self._texts[ty.name] = ""
            arms = [
                f'{pattern} => "{text}",'
                for pattern, text in (self._case(ty.name, case) for case in definition.cases)
            ]
            head = f"priv fn {function}(x: {raw_path(ty.name)}) -> str {{"
            lines = [head, "    match x {", *indent(arms, 2), "    }", "}"]
            self._texts[ty.name] = "\n".join(lines)
        at = list(self._texts).index(ty.name)
        return f"${{text_{at}({value})}}"


def _own_name(entry: str) -> str:
    return entry.removesuffix(MAIN) + "main"


def _short(path: str) -> str:
    return path.rpartition(".")[2]


def c_string(text: str) -> str:
    """Format `text` as a C string literal, using three-digit octal escapes for non-printable and
    non-ASCII bytes."""
    out = []
    for byte in text.encode():
        char = chr(byte)
        if char in '"\\?':
            out.append("\\" + char)
        elif char == "\n":
            out.append("\\n")
        elif 32 <= byte < 127:
            out.append(char)
        else:
            out.append(f"\\{byte:03o}")
    return f'"{"".join(out)}"'


_SERVICE = f"""\
namespace {PROGRAM}

extern service Program {{
    fn uncaught(id: u64) -> u8 = "tf_uncaught"
    fn failed(text: [u8], broken_pipe: bool) -> u8 = "tf_failed"
}}"""
