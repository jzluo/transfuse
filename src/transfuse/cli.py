"""The `transfuse` command."""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from . import __version__, audit, backend, program
from .build import BuildError, Source, build, cache_folder, check_name, clear_cache, run_tests

_PYPROJECT = """\
[project]
name = "{project}"
version = "0.1.0"
requires-python = ">=3.11"

[build-system]
requires = ["transfuse"]
build-backend = "transfuse.backend"
"""

_BLOOD = """\
namespace {name}

/// There was nothing to average.
pub struct Empty {{}}

/// The mean of `xs`, which can be a list or a buffer such as a NumPy array.
pub fn mean(xs: [f64]) -> f64 fails {{ Empty }} {{
    if xs.len == 0 {{ fail Empty {{}} }}
    let total = 0.0
    for x in xs {{ total += x }}
    total / xs.len.to_f64()
}}

test "mean of three" {{
    assert mean([1.0, 2.0, 6.0])? == 3.0
}}
"""

_HOOK = """\
import importlib.util; importlib.util.find_spec("transfuse") and __import__("transfuse")
"""
"""What Python runs each time it starts. Uninstalling transfuse leaves the file behind, so it does
nothing when transfuse is missing."""


def new(args: argparse.Namespace) -> None:
    folder = Path(args.path)
    if folder.exists():
        raise SystemExit(f"{folder} already exists")
    name = re.sub(r"\W+", "_", folder.name)
    check_name(name)
    folder.mkdir(parents=True)
    files = {
        "pyproject.toml": _PYPROJECT.format(project=folder.name),
        "package.blood": f'Package {{ name: "{name}" }}\n',
        f"{name}.blood": _BLOOD.format(name=name),
        ".gitignore": ".blood/\n.venv/\ndist/\n__pycache__/\n",
    }
    for file, text in files.items():
        (folder / file).write_text(text, encoding="utf-8")
    print(f"created {folder}\n\n  cd {folder}\n  transfuse develop")
    print(f"  python -c 'import {name}; print({name}.mean([1, 2, 6]))'")


def develop(args: argparse.Namespace) -> None:
    """Install the project in this environment, so that importing it rebuilds it after an edit."""
    if uv := shutil.which("uv"):
        command = [uv, "pip", "install", "--python", sys.executable]
    else:
        command = [sys.executable, "-m", "pip", "install"]
    done = subprocess.run([*command, "--no-build-isolation", "--no-deps", "--editable", args.path])
    raise SystemExit(done.returncode)


def build_wheel(args: argparse.Namespace) -> None:
    out = Path(args.out).resolve()
    if args.bin:
        print(program.build_binary(Path(args.path), out))
        return
    os.chdir(args.path)
    if args.sdist:
        print(out / backend.build_sdist(str(out)))
    print(out / backend.build_wheel(str(out)))
    for name, reason in backend.skipped().items():
        print(f"  left out `{name}`: {reason}", file=sys.stderr)


def ci(args: argparse.Namespace) -> None:
    """Add a GitHub workflow that builds the project's wheels and publishes them."""
    path = Path(args.path, ".github/workflows/wheels.yml")
    if path.exists():
        raise SystemExit(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(Path(__file__).with_name("wheels.yml").read_bytes())
    print(f"created {path}; the comment at its top explains how to set up publishing")


def hook(args: argparse.Namespace) -> None:
    """Show or change whether every program in this environment can import .blood files."""
    path = Path(sysconfig.get_path("purelib"), "transfuse-hook.pth")
    try:
        if args.switch == "on":
            path.write_text(_HOOK, encoding="utf-8")
        elif args.switch == "off":
            path.unlink(missing_ok=True)
    except PermissionError as error:
        raise SystemExit(f"error: {error}") from None
    if path.exists():
        print(f"on: every program in {sys.prefix} can import .blood files, through\n  {path}")
    else:
        print(f"off: programs in {sys.prefix} must import transfuse before a .blood file")


def clean(args: argparse.Namespace) -> None:
    clear_cache()
    print(f"deleted the builds in {cache_folder()}")


def stub(args: argparse.Namespace) -> None:
    stubs = build(Source.read(Path(args.path))).stubs
    for path, text in stubs.items():
        print(text if len(stubs) == 1 else f"# {path}\n\n{text}", end="")


def run(args: argparse.Namespace) -> None:
    program.run(Path(args.path), args.after)


def test(args: argparse.Namespace) -> None:
    raise SystemExit(run_tests(Source.read(Path(args.path)), args.after))


def check(args: argparse.Namespace) -> None:
    if importlib.util.find_spec("hypothesis") is None:
        raise SystemExit("error: this needs Hypothesis; try `pip install hypothesis`")
    from . import testing

    testing.run(args)


def main() -> None:
    parser = argparse.ArgumentParser(prog="transfuse", description="Call Blood from Python.")
    parser.add_argument("--version", action="version", version=f"transfuse {__version__}")
    commands = parser.add_subparsers(required=True, metavar="command")

    command = commands.add_parser("new", help="start a project")
    command.add_argument("path")
    command.set_defaults(run=new)

    command = commands.add_parser("develop", help="install the project, rebuilding it after edits")
    command.add_argument("path", nargs="?", default=".")
    command.set_defaults(run=develop)

    command = commands.add_parser("build", help="build a wheel")
    command.add_argument("path", nargs="?", default=".")
    command.add_argument("--out", default="dist", help="where to put the wheel (default: dist)")
    command.add_argument(
        "--bin", action="store_true", help="make a program that uses Python, not a wheel"
    )
    command.add_argument("--sdist", action="store_true", help="make a source distribution too")
    command.set_defaults(run=build_wheel)

    command = commands.add_parser("ci", help="add a GitHub workflow that publishes the wheels")
    command.add_argument("path", nargs="?", default=".")
    command.set_defaults(run=ci)

    command = commands.add_parser(
        "run",
        help="run a Blood program that uses Python",
        usage="transfuse run [-h] path [argument ...]",
        epilog="Arguments after the path are passed on to the program.",
    )
    command.add_argument("path", help="a .blood file with a `main`, or a project")
    command.set_defaults(run=run)

    command = commands.add_parser(
        "test",
        help="run the package's own Blood tests",
        epilog="Arguments after a `--` are passed on to `blood test`.",
    )
    command.add_argument("path", nargs="?", default=".")
    command.set_defaults(run=test)

    command = commands.add_parser(
        "hook",
        help="let every program in this environment import .blood files",
    )
    command.add_argument(
        "switch", nargs="?", choices=["on", "off"], help="leave it out to print the current state"
    )
    command.set_defaults(run=hook)

    command = commands.add_parser("clean", help="delete every cached build")
    command.set_defaults(run=clean)

    command = commands.add_parser("stub", help="print type stubs for a .blood file or a project")
    command.add_argument("path", nargs="?", default=".")
    command.set_defaults(run=stub)

    command = commands.add_parser("audit", help="list the outside effects of each function")
    command.add_argument("path", nargs="?", default=".", help="a project, .blood file or wheel")
    command.add_argument("--json", action="store_true", help="print JSON")
    command.add_argument(
        "--allow", nargs="*", choices=[*audit.WORDS], metavar="WORD",
        help="fail if a function has any other effect than these: " + ", ".join(audit.WORDS),
    )  # fmt: skip
    command.set_defaults(run=audit.run)

    command = commands.add_parser("check", help="look for calls that trap, with Hypothesis")
    command.add_argument("path", nargs="?", default=".")
    command.add_argument(
        "--examples", type=int, default=100, help="calls per function (default: 100)"
    )
    command.set_defaults(run=check)

    words, after = sys.argv[1:], []
    if words[:1] == ["run"]:
        words, after = words[:2], words[2:]
    elif words[:1] == ["test"] and "--" in words:
        at = words.index("--")
        words, after = words[:at], words[at + 1 :]
    args = parser.parse_args(words, argparse.Namespace(after=after))
    try:
        args.run(args)
    except BuildError as error:
        raise SystemExit("\n".join([f"error: {error}", *getattr(error, "__notes__", [])])) from None


if __name__ == "__main__":
    main()
