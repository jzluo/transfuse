"""A build backend, so that `pip` and `uv` can build and install Blood packages (PEP 517, 660)."""

from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import io
import re
import sys
import sysconfig
import tarfile
import tomllib
import zipfile
from pathlib import Path

from . import __version__, cpu, manylinux
from .build import (
    ABI,
    LOCAL,
    MACOS_TARGET,
    Source,
    build,
    extension_suffix,
    settings,
)

_INIT = """\
from . import {name} as _extension
from .{name} import *

__doc__ = _extension.__doc__


def __getattr__(name):
    return getattr(_extension, name)
"""
_VERSION = r"(\d+!)?\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?(\+[a-z\d.]+)?"
_LICENSES = ["LICEN[CS]E*", "COPYING*", "NOTICE*", "AUTHORS*"]
_DATE = 315619200
"""The date of every file in an archive, in 1980, so that equal inputs make equal archives."""


class _Project:
    def __init__(self, folder: Path):
        self.folder = folder
        pyproject = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))
        self.table = pyproject.get("project", {})
        for key in ("name", "version"):
            if key not in self.table:
                raise SystemExit(f"pyproject.toml needs `{key}` in its [project] table")
        if not re.fullmatch(_VERSION, self.table["version"]):
            raise SystemExit(
                f"invalid version {self.table['version']}; use a form like 1.2 or 1.2rc1"
            )
        self.distribution = re.sub(r"[-_.]+", "_", self.table["name"]).lower()
        self.stem = f"{self.distribution}-{self.table['version']}"
        self.options = options = settings(folder)
        self.module = options.get("module-name", "")
        """The import path for the extension, such as `pkg._core`, if the project sets one."""
        self.python = folder / options["python-source"] if "python-source" in options else None
        """The folder with the project's Python packages."""

    def python_files(self) -> dict[str, Path]:
        """The project's Python files, by their path in the wheel."""
        if self.python is None:
            return {}
        if not self.python.is_dir():
            raise SystemExit(f"python-source: {self.python} isn't a folder")
        return {
            path.relative_to(self.python).as_posix(): path
            for path in sorted(self.python.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        }

    def licenses(self) -> list[str]:
        """The project's license files."""
        license = self.table.get("license")
        named = [license["file"]] if isinstance(license, dict) and "file" in license else []
        patterns = self.table.get("license-files", named or _LICENSES)
        found = {path for pattern in patterns for path in self.folder.glob(pattern)}
        return sorted(p.relative_to(self.folder).as_posix() for p in found if p.is_file())

    def readme(self) -> tuple[Path | None, str, str]:
        """The long description's file, if there is one, its text, and its content type."""
        readme = self.table.get("readme", "")
        fields = readme if isinstance(readme, dict) else {"file": readme}
        name = fields.get("file", "")
        path = self.folder / name if name else None
        if path and not path.is_file():
            raise SystemExit(f"`readme` in pyproject.toml is `{name}`, which doesn't exist")
        kinds = {".md": "text/markdown", ".rst": "text/x-rst"}
        kind = kinds.get(Path(name).suffix.lower(), "text/plain")
        text = path.read_text(encoding="utf-8") if path else fields.get("text", "")
        return path, text, fields.get("content-type", kind)

    def metadata(self, extra_requires: tuple[str, ...] = ()) -> str:
        table = self.table
        lines = [
            "Metadata-Version: 2.4",
            f"Name: {table['name']}",
            f"Version: {table['version']}",
        ]
        if "description" in table:
            lines.append(f"Summary: {' '.join(table['description'].split())}")
        if "requires-python" in table:
            lines.append(f"Requires-Python: {table['requires-python']}")
        license = table.get("license")
        if isinstance(license, str):
            lines.append(f"License-Expression: {license}")
        elif license and "text" in license:
            lines.append("License: " + license["text"].strip().replace("\n", "\n        "))
        lines += [f"License-File: {name}" for name in self.licenses()]
        if table.get("keywords"):
            lines.append(f"Keywords: {','.join(table['keywords'])}")
        lines += [f"Classifier: {c}" for c in table.get("classifiers", [])]
        lines += [f"Project-URL: {k}, {v}" for k, v in table.get("urls", {}).items()]
        for role, label in (("authors", "Author"), ("maintainers", "Maintainer")):
            for person in table.get(role, []):
                name, email = person.get("name"), person.get("email")
                if email:
                    lines.append(f"{label}-email: {f'{name} <{email}>' if name else email}")
                elif name:
                    lines.append(f"{label}: {name}")
        lines += [f"Requires-Dist: {r}" for r in (*table.get("dependencies", []), *extra_requires)]
        for extra, requires in table.get("optional-dependencies", {}).items():
            lines.append(f"Provides-Extra: {extra}")
            for require in requires:
                spec, _, marker = map(str.strip, require.partition(";"))
                condition = f"({marker}) and " if marker else ""
                lines.append(f'Requires-Dist: {spec} ; {condition}extra == "{extra}"')
        _, text, kind = self.readme()
        if text:
            return "\n".join([*lines, f"Description-Content-Type: {kind}", "", text])
        return "\n".join([*lines, ""])

    def cpus(self) -> list[str]:
        """The CPU targets of the wheel: those that `cpu` lists for this machine, or `current()`."""
        wanted = self.options.get("cpu", cpu.current())
        if "cpu" not in self.options and wanted not in cpu.KNOWN:
            print(f"the wheel won't check that a CPU can run `{wanted}` code", file=sys.stderr)
            return [wanted]
        try:
            return cpu.levels([wanted] if isinstance(wanted, str) else wanted)
        except ValueError as error:
            raise SystemExit(f"[tool.transfuse] cpu: {error}") from None

    def entry_points(self) -> str:
        groups = {
            "console_scripts": self.table.get("scripts", {}),
            "gui_scripts": self.table.get("gui-scripts", {}),
            **self.table.get("entry-points", {}),
        }
        return "\n".join(
            f"[{group}]\n" + "".join(f"{name} = {place}\n" for name, place in entries.items())
            for group, entries in groups.items()
            if entries
        )


def _platform_tag(modules: list[bytes]) -> str:
    if sys.platform == "darwin":
        major, *rest = map(int, MACOS_TARGET.split("."))
        return f"macosx_{major + any(rest)}_0_arm64"  # a tag can only have a major version
    machine = sysconfig.get_platform().partition("-")[2]
    try:
        glibc, symbol = max(map(manylinux.needs, modules))
    except ValueError as error:
        print(f"the wheel can't be manylinux, so PyPI won't take it: {error}", file=sys.stderr)
        return f"linux_{machine}"
    else:
        if symbol:
            print(f"the wheel needs glibc {glibc[0]}.{glibc[1]}, for {symbol}", file=sys.stderr)
        return f"manylinux_{glibc[0]}_{glibc[1]}_{machine}"


def _tag(modules: list[bytes]) -> str:
    version = "cp{}{}".format(*sys.version_info)
    python = {"abi3": "cp311-abi3", "abi3t": "cp315-abi3t"}.get(ABI, f"{version}-{version}t")
    return f"{python}-{_platform_tag(modules)}"


def _write_wheel(
    project: _Project, folder: str, tag: str, files: dict[str, bytes], metadata: str
) -> str:
    info = f"{project.stem}.dist-info"
    files = {
        **files,
        f"{info}/METADATA": metadata.encode(),
        f"{info}/WHEEL": (
            f"Wheel-Version: 1.0\nGenerator: transfuse {__version__}\n"
            f"Root-Is-Purelib: false\nTag: {tag}\n"
        ).encode(),
    }
    if entry_points := project.entry_points():
        files[f"{info}/entry_points.txt"] = entry_points.encode()
    for name in project.licenses():
        files[f"{info}/licenses/{name}"] = (project.folder / name).read_bytes()
    record = io.StringIO()
    rows = csv.writer(record, lineterminator="\n")
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rows.writerow([name, f"sha256={digest}", len(data)])
    rows.writerow([f"{info}/RECORD", "", ""])
    files[f"{info}/RECORD"] = record.getvalue().encode()
    wheel = f"{project.stem}-{tag}.whl"
    Path(folder).mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(Path(folder, wheel), "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            entry = zipfile.ZipInfo(name)  # dated 1980, like `_DATE`
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, data)
    return wheel


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None) -> str:
    project = _Project(Path.cwd())
    source = Source.read(project.folder)
    cpus = project.cpus()
    extension = build(source, cpus[0])
    modules = [extension.path.read_bytes()]
    modules += [build(source, level).path.read_bytes() for level in cpus[1:]]
    files = {name: path.read_bytes() for name, path in project.python_files().items()}
    if project.module:
        parent = "".join(f"{part}/" for part in project.module.split(".")[:-1])
        files |= {parent + path: text.encode() for path, text in extension.stubs.items()}
    else:
        # The module becomes a package of the same name, since only a package can have a `py.typed`.
        name = extension.name
        parent = f"{name}/"
        files[f"{name}/__init__.py"] = _INIT.format(name=name).encode()
        files[f"{name}/py.typed"] = b""
        for path, text in extension.stubs.items():
            files[path if "/" in path else f"{name}/__init__.pyi"] = text.encode()
    if len(modules) == 1:
        files[parent + extension.path.name] = modules[0]
    else:
        suffix = extension_suffix()
        files[f"{parent}{source.module}.py"] = cpu.loader(source.module, cpus, suffix).encode()
        for level, module in zip(cpus, modules, strict=True):
            files[parent + cpu.file_name(source.module, level, suffix)] = module
    return _write_wheel(project, wheel_directory, _tag(modules), files, project.metadata())


def skipped() -> dict[str, str]:
    """What isn't available in the project's wheel, and why."""
    project = _Project(Path.cwd())
    return build(Source.read(project.folder), project.cpus()[0]).skipped


def build_editable(wheel_directory, config_settings=None, metadata_directory=None) -> str:
    """A wheel that imports the package from its source folder, rebuilding it after an edit."""
    project = _Project(Path.cwd())
    source = Source.read(project.folder)
    build(source)
    where = f"{(project.module or source.name)!r}, {str(project.folder)!r}"
    hook = f"import transfuse.hook; transfuse.hook.add_project({where})\n"
    if project.python:
        hook = f"{project.python}\n{hook}"
    files = {f"_transfuse_{project.distribution}.pth": hook.encode()}
    metadata = project.metadata(extra_requires=("transfuse",))
    return _write_wheel(project, wheel_directory, "py3-none-any", files, metadata)


def build_sdist(sdist_directory, config_settings=None) -> str:
    project = _Project(Path.cwd())
    source = Source.read(project.folder)
    others = {project.folder / name for name in ("pyproject.toml", *project.licenses())}
    others |= {*filter(None, project.readme()[:1]), *project.python_files().values()}
    files = {path.relative_to(project.folder).as_posix(): path.read_bytes() for path in others}
    pin = f'toolchain: "{source.toolchain}"' if source.toolchain else ""
    if fields := ", ".join(filter(None, [source.grants, pin])):
        text = f'Workspace {{ members: ["*"], {fields} }}\n'
        files[f"{LOCAL}/workspace.blood"] = text.encode()
    sdist = f"{project.stem}.tar.gz"
    Path(sdist_directory).mkdir(parents=True, exist_ok=True)
    contents = {"PKG-INFO": project.metadata().encode()}
    contents |= sorted((files | source.files).items())
    for package, (_, local) in source.local.items():
        contents |= {f"{LOCAL}/{package}/{name}": data for name, data in local.items()}
    with (
        gzip.GzipFile(Path(sdist_directory, sdist), "wb", mtime=_DATE) as packed,
        tarfile.open(fileobj=packed, mode="w", format=tarfile.PAX_FORMAT) as archive,
    ):
        for name, data in contents.items():
            info = tarfile.TarInfo(f"{project.stem}/{name}")
            info.size, info.mtime = len(data), _DATE
            archive.addfile(info, io.BytesIO(data))
    return sdist
