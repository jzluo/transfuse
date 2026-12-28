"""Report the outside effects of an extension's functions: files, the network, the clock.

A Blood function can only use the services that its signature lists in `needs`. The compiler checks
that, including for the functions it calls, so an extension can report what it is able to do. The
build stores the report in the module as `__blood__`, with the signatures that `transfuse.testing`
uses to generate arguments. `transfuse audit` reads it from the file, without running any of the
module's code.

This has two limits. A package with `ffi`, or a dependency with `allow_ffi`, can contain C code,
which Blood can't check. And the report in a finished extension was embedded by whoever built it, so
only a build from source is checked by the compiler.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .bridge import Binding, Bridge
from .crossing import field_name, is_layout, member_name, plain, python_name
from .manifest import around, strings
from .services import SERVICE, service_of
from .signature import Type

if TYPE_CHECKING:
    from .build import Source

EFFECTS = {
    "std.sys.Fs": "files",
    "std.sys.Net": "network",
    "std.sys.Dns": "network",
    "std.sys.Unix": "network",
    "std.sys.Poll": "network",
    "std.sys.TlsRoots": "network",
    "std.sys.Clock": "clock",
    "std.sys.Env": "environment",
    "std.sys.Process": "processes",
    "std.sys.Signals": "signals",
    "std.sys.Stdio": "console",
    "std.sys.Tty": "console",
    "std.sys.Random": "randomness",
    "std.Log": "logging",
    "python.Python": "python",
    "std.tasks.Tasks": "threads",
}
"""The word for each service's effect."""
FFI = "ffi"
"""The word for C code, which can do anything."""
WORDS = {
    "files": "files",
    "network": "the network",
    "clock": "the clock",
    "environment": "environment variables",
    "processes": "other processes",
    "signals": "signals",
    "console": "the console",
    "randomness": "the system's random numbers",
    "logging": "Python's logging",
    "python": "anything that Python can",
    FFI: "C code",
}
"""The outside effects, with their text in the summary."""
_MARK = b"_modules[0].__blood__ = "


# Writing the report into the module.


def attribute(bridge: Bridge, source: Source) -> str:
    """The line of the epilogue that sets the module's `__blood__` to JSON."""
    text = json.dumps(describe(bridge, source), separators=(",", ":"))
    return f"{_MARK.decode()}{ascii(text)}\n"


def describe(bridge: Bridge, source: Source) -> dict:
    """The functions and types of a module, with the effects of each function."""
    types: dict[str, dict] = {}
    functions = [
        _function(bridge, b, types) for b in bridge.bindings if not b.expression and not b.versions
    ]
    for path, cls in bridge.crossing.errors.items():
        types[path] = {"kind": "error", **_place(bridge, cls.namespace, cls.name)}
    for path in dict.fromkeys(path for path, _ in bridge.error_cases):
        if raises := bridge.crossing.raises(path):
            types[path] = {"kind": "error", "raises": raises}
    return {"ffi": sorted(ffi_rights(source)), "functions": functions, "types": types}


def ffi_rights(source: Source) -> set[str]:
    """The packages that can contain C code. `python` isn't listed, because functions need
    `python.Python` to use its C code."""
    texts = source.manifests
    out = {name for name, text in texts.items() if re.search(r"\bffi:", text)}
    for block in around("\n".join([*texts.values(), source.grants]), r"\ballow_ffi:\s*true\b"):
        via = strings(block, "via")
        out.add(via[-1] if via else re.findall(r'\bname:\s*"([^"]+)"', block)[0])
    return out - {"python"} if "python" in source.bundled else out


def _place(bridge: Bridge, namespace: str, name: str) -> dict:
    """The location of a class in Python: its submodule, or an empty string, and its name."""
    return {"module": namespace.removeprefix(bridge.package).removeprefix("."), "class": name}


def _function(bridge: Bridge, binding: Binding, types: dict[str, dict]) -> dict:
    function, crossing = binding.function, bridge.crossing
    owner = crossing.classes.get(binding.owner)
    params = _params(bridge, binding)
    for p, ty in params:
        if "service" not in p:
            _collect(bridge, ty, types)
    if owner:
        place = _place(bridge, owner.namespace, owner.name)
    else:
        place = _place(bridge, binding.namespace, "")
    out = {
        **place,
        "name": python_name(binding.name),
        "kind": binding.kind,
        # `needs` also includes what the default layers of the package's own services need.
        "effects": _ordered(
            {EFFECTS[need] for need in function.needs if need in EFFECTS}
            | {FFI for need in function.needs if need in bridge.catalog.externs}
        ),
        "calls": [
            p["name"] for p, ty in params if "service" in p or crossing.kind(ty) == "closure"
        ],
        "params": [p for p, _ in params],
        # Concrete type arguments for a generic function version, and the constructed type for
        # `__init__`.
        "types": [_named(bridge, ty) for ty in binding.types],
        "makes": _named(bridge, function.returns) if binding.kind == "init" else "",
        "fails": function.fails,
        "requires": function.requires,
    }
    return {key: value for key, value in out.items() if value}


def _named(bridge: Bridge, ty: Type) -> str:
    """A type as text, using `nd.Complex64` and `nd.Complex128` for compatible complex structs."""
    return str(ty.map(bridge.catalog.number))


def _params(bridge: Bridge, binding: Binding) -> list[tuple[dict, Type]]:
    """The parameters in Python, starting with `self`, and the Blood type of each."""
    params = binding.function.params
    shown = [(k, p) for k, p in enumerate(params) if not is_layout(params, k)]
    names = [python_name(p.name) for _, p in binding.python_params]
    ways = _ways(binding.arrange(names))
    if len(shown) > len(names):  # the object of a method
        names.insert(0, python_name(shown[0][1].name))
    out = []
    for (k, p), name in zip(shown, names, strict=True):
        ty = plain(p.type)
        described: dict[str, Any] = {
            "name": name,
            "way": ways.get(name, ""),
            "blood": p.name,
            "mode": p.mode,
        }
        if ty.name == SERVICE:
            described |= {"service": service_of(ty), "default": bool(p.default)}
        else:
            described["type"] = _named(bridge, ty)
        if k + 1 < len(params) and is_layout(params, k + 1):
            described["dims"] = int(plain(params[k + 1].type).name[-1])
        out.append(({key: value for key, value in described.items() if value}, ty))
    return out


def _ways(arranged: list[str]) -> dict[str, str]:
    """How a `def` accepts each parameter that isn't positional: `name`, `*` or `**`."""
    out, named = {}, False
    for item in arranged:
        stars = item[: len(item) - len(item.lstrip("*"))]
        if stars or named:
            out[item.lstrip("*")] = stars or "name"
        named |= stars == "*"
    return out


def _collect(bridge: Bridge, ty: Type, types: dict[str, dict]) -> None:
    """Adds descriptions of the package's types that appear in `ty`."""
    crossing = bridge.crossing
    key, kind = _named(bridge, ty), crossing.kind(ty)
    if key in types:
        return
    inside = [plain(arg) for arg in ty.args] if kind != "object" else []
    if kind in ("record", "union", "enum", "object"):
        cls = crossing.classes[ty.name]
        types[key] = {"kind": kind, **_place(bridge, cls.namespace, cls.name)}
    if kind in ("record", "union", "either"):
        cases = [
            (member_name(case.name), {field_name(f.name): plain(f.type) for f in case.fields})
            for case in crossing.cases(ty)
        ]
        shown = [
            [name, {f: _named(bridge, of) for f, of in fields.items()}] for name, fields in cases
        ]
        types[key] = {"kind": kind, **types.get(key, {}), "cases": shown}
        inside += [of for _, fields in cases for of in fields.values()]
    if kind == "refined":
        definition = bridge.catalog.known(ty.name)
        types[key] = {"kind": kind, "base": str(definition.base), "rule": definition.rule}
    for part in inside:
        _collect(bridge, part, types)


# Reading the report.


def read(path: Path) -> list[tuple[str, dict]]:
    """The report of each extension in a project, a wheel or a file, with its module name."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            files = {name: wheel.read(name) for name in wheel.namelist() if name.endswith(".so")}
        if not files:
            raise SystemExit(f"error: {path} has no extension modules")
    elif path.suffix == ".so":
        files = {path.name: path.read_bytes()}
    else:
        from .build import Source, build

        built = build(Source.read(path)).path
        files = {built.name: built.read_bytes()}
    found = [(name.partition(".")[0].replace("/", "."), _scan(files[name], name)) for name in files]
    # Builds of one module for several CPUs have the same report.
    return [module for i, module in enumerate(found) if module not in found[:i]]


def _scan(data: bytes, name: str) -> dict:
    """The `__blood__` in an extension file."""
    start = data.find(_MARK)
    if start < 0:
        raise SystemExit(f"error: {name} has no report, so transfuse didn't build it")
    line = data[start + len(_MARK) : data.index(b"\n", start)]
    return json.loads(ast.literal_eval(line.decode("ascii")))


def report(module: str, described: dict) -> dict:
    """The outside effects of a module and of each function."""
    functions: dict[str, dict] = {}
    for f in described["functions"]:  # a property's getter and setter have the same name
        entry = functions.setdefault(name_of(f), {"effects": [], "calls": []})
        entry["effects"] = _ordered({*entry["effects"], *f.get("effects", [])})
        entry["calls"] = list(dict.fromkeys([*entry["calls"], *f.get("calls", [])]))
    effects = {e for f in functions.values() for e in f["effects"]}
    return {
        "module": module,
        "effects": _ordered(effects),
        "ffi": described["ffi"],
        "functions": functions,
    }


def name_of(function: dict) -> str:
    """The name of a function in Python, inside its module."""
    name = "" if function["kind"] == "init" else function["name"]
    parts = [function.get("module"), function.get("class"), name]
    return ".".join(part for part in parts if part)


def _ordered(effects: set[str]) -> list[str]:
    return [word for word in dict.fromkeys([*WORDS, *EFFECTS.values()]) if word in effects]


def show(found: dict) -> str:
    """Formats a report as text."""
    module, functions = found["module"], found["functions"]
    outside = [WORDS[e] for e in found["effects"] if e in WORDS]
    if outside:
        free = sum(not WORDS.keys() & {*f["effects"]} for f in functions.values())
        lines = [f"{module} can use {listed(outside)}."]
        lines[0] += f" {free} of its {len(functions)} functions can't touch anything outside."
    else:
        claim = "declares no outside effects" if found["ffi"] else "can't touch anything outside"
        lines = [f"{module} {claim}."]
    if found["ffi"]:
        lines.append(f"{listed(found['ffi'])} can bring C code (`ffi`), which Blood can't check.")
    width = max(map(len, functions), default=0)
    lines.append("")
    for name, f in functions.items():
        said = ", ".join(f["effects"]) or "-"
        calls = f"  (calls the {listed(f['calls'])} it is given)" if f["calls"] else ""
        lines.append(f"  {name:{width}}  {said}{calls}")
    return "\n".join(lines) + "\n"


def listed(words: list[str]) -> str:
    return " and ".join(filter(None, [", ".join(words[:-1]), words[-1]]))


def beyond(found: dict, allowed: list[str]) -> list[str]:
    """A line for each function that uses something outside `allowed`."""
    out = []
    if found["ffi"] and FFI not in allowed:
        out.append(f"{found['module']} can bring C code from {listed(found['ffi'])}")
    for name, f in found["functions"].items():
        if more := [WORDS[e] for e in f["effects"] if e in WORDS and e not in allowed]:
            out.append(f"{found['module']}.{name} can use {listed(more)}")
    return out


def run(args: argparse.Namespace) -> None:
    """The `audit` command."""
    path = Path(args.path)
    found = [report(module, described) for module, described in read(path)]
    if args.json:
        print(json.dumps(found, indent=2))
    else:
        print("\n".join(map(show, found)), end="")
        if path.suffix in (".whl", ".so"):
            print(f"\nThis report was embedded when {path.name} was built.")
            print("To verify it, audit the source.")
    sys.stdout.flush()  # so that an error comes after the report in a log
    if args.allow is not None and (more := [line for f in found for line in beyond(f, args.allow)]):
        raise SystemExit(
            "\n".join(["error: disallowed effects found", *(f"  {line}" for line in more)])
        )
