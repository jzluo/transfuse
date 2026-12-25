"""Write the Python code for a module: its data classes, and its type stubs.

Records, enums and exceptions are ordinary Python classes. The extension runs the source from
`prelude` when it is first imported.
"""

from __future__ import annotations

import abc
import builtins
import collections.abc
import enum
import importlib
import json
import re
import typing
from dataclasses import replace

from .bridge import Binding, Bridge, literal
from .catalog import FLOATS, INTS
from .crossing import (
    ELEMENTS,
    PARTS,
    Class,
    element_of,
    error_field,
    field_name,
    member_name,
    plain,
    python_name,
)
from .look import Look, LookError
from .services import SERVICE, service_of
from .signature import Case, Field, Function, Param, Type

_BASES = (("_b", builtins), ("_c", collections.abc), ("_e", enum))
"""The modules to search for a base class, and their names in the generated Python."""

_DTYPES = {
    "i8": "int8", "i16": "int16", "i32": "int32", "i64": "int64",
    "u8": "uint8", "u16": "uint16", "u32": "uint32", "u64": "uint64",
    "f16": "float16", "f32": "float32", "f64": "float64", "bool": "bool_",
    "nd.Complex64": "complex64", "nd.Complex128": "complex128",
    "nd.DateTime64": "datetime64", "nd.TimeDelta64": "timedelta64",
}  # fmt: skip


def prelude(bridge: Bridge) -> str:
    """Python source that defines every non-object class, in class-index order."""
    parts, namespace = [], None
    names = _Names(bridge)
    for cls, case in bridge.class_rows():
        if case or cls.kind == "object":
            continue
        if cls.namespace != namespace:
            namespace = cls.namespace
            below = namespace.removeprefix(bridge.package)
            parts.append(f"__name__ = _root + {below!r}")
        parts += _class_source(bridge, cls, names)
    if not parts:
        return ""
    head = [
        "from __future__ import annotations",
        "import builtins as _b, dataclasses as _d, enum as _e",
        "def _late(i, **options): return _d.field(default_factory=lambda: _value(i), **options)",
        *([_TUPLES] if any(cls.is_tuple for cls in bridge.crossing.classes.values()) else []),
    ]
    return "\n".join([*head, *parts]) + "\n"


_TUPLES = """\
import functools as _f, typing as _t
def _fresh(cls, late):
    make = cls.__new__
    @_f.wraps(make)
    def __new__(cls, /, *args, **fields):
        for name in cls._fields[len(args):]:
            if name in late and name not in fields:
                fields[name] = _value(late[name])
        return make(cls, *args, **fields)
    cls.__new__ = staticmethod(__new__)"""
"""`_fresh` gives the fields in `late` a new default value for each instance."""


def epilogue(bridge: Bridge) -> str:
    """Python source that runs after all modules, listed in `_modules`, are complete."""
    namespaces = bridge.namespaces()
    lines = []
    for binding in bridge.bindings:
        if binding.look and binding.look.waits and binding.index not in bridge.versions:
            place = f"_modules[{namespaces.index(binding.namespace)}]"
            if binding.owner:
                place += f".{bridge.crossing.classes[binding.owner].name}"
            lines.append(f"_wait({place}, {python_name(binding.name)!r})")
    if lines:
        lines.insert(0, _WAIT)
    whole = [b for b in bridge.bindings if b.index not in bridge.versions]
    if arrays := [b for b in whole if _is_array(bridge, b)]:
        lines.append(_ARRAY)
        for binding in arrays:
            cls = bridge.crossing.classes[binding.owner]
            lines.append(f"_array(_modules[{namespaces.index(cls.namespace)}].{cls.name})")
    for cls in bridge.crossing.classes.values():
        if cls.look and cls.look.bases and cls.kind != "enum" and not cls.is_tuple:
            place = f"_modules[{namespaces.index(cls.namespace)}].{cls.name}"
            for base in cls.look.bases:
                _check_base(bridge, cls, base)
                lines.append(f"_mix({_base(cls, base)[0]}, {place})")
    names = _Names(bridge)
    if any(line.startswith("_mix") for line in lines):
        lines.insert(0, _MIX)
    for path, look in bridge.aliases():
        alias = names.alias(path, look)
        place = f"_modules[{namespaces.index(path.rpartition('.')[0])}]"
        if "np" not in (used := {name: line for name, line in _IMPORTS if _names_it(name, alias)}):
            # Importing the module shouldn't import NumPy.
            lines += used.values()
            texts = [c.rpartition(".")[0] for c in bridge.crossing.texts if _names_it(c, alias)]
            lines += [f"import {module}" for module in texts]
            lines.append(f"{place}.{look.name} = eval({alias!r}, {{**vars({place}), **globals()}})")
    for path in bridge.protocols():
        lines += _protocol(bridge, path, f"_modules[{namespaces.index(bridge.home(path))}]")
    if not lines:
        return ""
    head = [
        "import builtins as _b, collections.abc as _c, enum as _e, importlib as _i",
        "import typing as _t, abc as _a",
    ]
    return "\n".join([*head, *lines]) + "\n"


_WAIT = """\
import asyncio, functools
def _wait(owner, name):
    call = vars(owner)[name]
    @functools.wraps(call)
    async def wait(*args, **options):
        return await asyncio.to_thread(call, *args, **options)
    kinds = {'builtin_function_or_method': staticmethod, 'classmethod_descriptor': classmethod}
    kind = kinds.get(type(call).__name__) if isinstance(owner, type) else None
    setattr(owner, name, kind(wait) if kind else wait)"""


_ARRAY = """\
def _array(cls):
    give = cls.__array__
    def __array__(self, dtype=None, copy=None):
        import numpy
        return numpy.array(give(self), dtype, copy=copy)
    __array__.__doc__ = give.__doc__
    cls.__array__ = __array__"""


def _is_array(bridge: Bridge, binding: Binding) -> bool:
    """Whether a method is NumPy's `__array__`, which has to accept `dtype` and `copy`."""
    returns = bridge.crossing.kind(plain(binding.function.returns))
    plainly = binding.kind == "method" and len(binding.function.params) == 1
    return binding.name == "__array__" and plainly and returns in ("view", "array")


_MIX = """\
def _mix(base, cls):
    base.register(cls)
    for part in base.__mro__[:-1]:
        for name, value in vars(part).items():
            if type(value) is type(_mix) and not hasattr(value, '__isabstractmethod__'):
                if name not in vars(cls):
                    setattr(cls, name, value)"""


def _check_base(bridge: Bridge, cls: Class, name: str) -> None:
    """Raises LookError unless a class has the abstract methods of a base class."""
    alias, package = _base(cls, name)
    module = dict(_BASES).get(alias.partition(".")[0]) or importlib.import_module(package)
    base = getattr(module, alias.rpartition(".")[2])
    has = {b.name for b in bridge.members(cls.path)}
    has |= {"__iter__"} if "__next__" in has else set()
    if missing := sorted(getattr(base, "__abstractmethods__", set()) - has):
        raise LookError(f"{cls.path}: a `{name}` needs {', '.join(f'`{m}`' for m in missing)}")
    if not isinstance(base, abc.ABCMeta):
        raise LookError(f"{cls.path}: `{name}` isn't an abstract base class")


def _asks_for(bridge: Bridge, path: str) -> list[tuple[Function, str]]:
    """The functions of a trait or service, without the parameter that is `self` in Python."""
    if path in bridge.traits:
        functions = bridge.catalog.traits[path]
        return [(replace(f, params=f.params[1:]), doc) for f, doc in functions]
    return bridge.catalog.services[path].functions


def _protocol(bridge: Bridge, trait: str, module: str) -> list[str]:
    """A `Protocol` with the methods of a trait or service, for `isinstance` and type hints."""
    name = trait.rpartition(".")[2]
    doc = bridge.catalog.doc(trait)
    lines = ["@_t.runtime_checkable", f"class {name}(_t.Protocol):"]
    lines += [f"    {json.dumps(doc)}"] if doc else []
    lines.append("    __slots__ = ()")
    for function, text in _asks_for(bridge, trait):
        params = ", ".join(["self", *(python_name(p.name) for p in function.params)])
        lines += [
            "    @_a.abstractmethod",
            f"    def {python_name(function.name)}({params}):",
            f"        {json.dumps(text) if text else '...'}",
        ]
    return [*lines, f"{name}.__module__ = {module}.__name__", f"{module}.{name} = {name}"]


def _base(cls: Class, name: str) -> tuple[str, str]:
    """A base class as an expression in the generated Python, and its module for a type stub."""
    bare = name.partition("[")[0]
    for alias, module in _BASES:
        if isinstance(getattr(module, bare, None), type):
            return f"{alias}.{bare}", "" if alias == "_b" else module.__name__
    package, _, last = bare.rpartition(".")
    try:
        found = getattr(importlib.import_module(package), last, None) if package else None
    except ImportError:
        found = None
    if not isinstance(found, type):
        raise LookError(f"{cls.path}: Python has no class `{name}`")
    return f"_i.import_module({package!r}).{last}", package


def _error_bases(bridge: Bridge, cls: Class) -> list[tuple[str, str]]:
    """The base classes of an exception, as written in the generated Python and in a type stub."""
    out: list[tuple[str, str]] = []
    if not cls.look or not cls.look.bases:
        if _is_builtin_exception(cls.name):
            return [(f"_b.{cls.name}", f"builtins.{cls.name}")]
        return [("Exception", "Exception")]
    for base in cls.look.bases:
        path = bridge.catalog.find(base, cls.definition.namespace)
        other = bridge.crossing.errors.get(path)
        out.append((other.name, other.name) if other else (_base(cls, base)[0], base))
    return out


def _class_source(bridge: Bridge, cls: Class, names: _Names) -> list[str]:
    doc = [f"    {json.dumps(cls.doc)}"] if cls.doc else []
    name = cls.name
    match cls.kind:
        case "enum":
            base = _enum_base(cls)
            numbered = issubclass(getattr(enum, base), int)
            members = [
                f"    {_member(c)} = {i if numbered else repr(c.name)}"
                for i, c in enumerate(cls.definition.cases)
            ]
            lines = [f"class {name}(_e.{base}):", *doc, *members]
        case "error":
            bases = ", ".join(base for base, _ in _error_bases(bridge, cls))
            lines = [f"class {name}({bases}):", *(doc or [f"    {f'Blood error {cls.path}'!r}"])]
            if any(case.name or case.fields for case in cls.definition.cases):
                lines += _ERROR_INIT
        case "record" if cls.is_tuple:
            lines = _named_tuple(bridge, cls, names, doc)
        case "record":
            lines = _dataclass(bridge, cls, cls.definition.cases[0], names, doc)
        case _:
            variants = ", ".join(f"{name}.{_member(c)}" for c in cls.definition.cases)
            message = f"{name} can't be instantiated directly; use one of {variants}"
            lines = [f"class {name}:", *doc, "    __slots__ = ()"]
            lines += ["    def __init__(self):", f"        raise TypeError({message!r})"]
            lines.append(f"_made.append({name})")
            for case in cls.definition.cases:
                lines += _dataclass(bridge, cls, case, names, [])
                lines += [f"{name}.{_member(case)} = _v", "_made.append(_v)"]
            return lines
    return [*lines, f"_made.append({name})"]


_ERROR_INIT = """\
    def __init__(self, *args, **fields):
        text = fields.get('message') or ', '.join(f'{k}={v!r}' for k, v in fields.items())
        super().__init__(*(args or [text]))
        vars(self).update(fields)""".splitlines()


def _enum_base(cls: Class) -> str:
    bases = cls.look.bases if cls.look else ()
    if bases and bases not in (("Enum",), ("IntEnum",), ("StrEnum",)):
        raise LookError(f"{cls.path}: an enum can only be an `Enum`, `IntEnum` or `StrEnum`")
    return bases[0] if bases else "Enum"


def _dataclass(bridge: Bridge, cls: Class, case: Case, names: _Names, doc: list[str]) -> list[str]:
    options = ["slots=True", "weakref_slot=True"]
    implements = bridge.catalog.implements
    generic = cls.definition.generics
    if not generic and bridge.crossing.hashable(Type(cls.path)):
        options.append("unsafe_hash=True")
    if implements(cls.path, "Ord") and not case.name:
        options.append("order=True")
    if cls.look and cls.look.frozen:
        options.append("frozen=True")
    if case.name:
        head = f"class _v({cls.name}):"
        own = _member(case)
        doc = [f"    __qualname__ = {f'{cls.name}.{own}'!r}"]
    else:
        head = f"class {cls.name}:"
    lines = [f"@_d.dataclass({', '.join(options)})", head, *doc]
    seen = False
    for f, default in _defaults(bridge, cls, case):
        if default is None:
            # A dataclass field without a default must be keyword-only after one with a default.
            text = " = _d.field(kw_only=True)" if seen else ""
        else:
            text = f" = _late({default})" if isinstance(default, int) else f" = {default}"
        seen |= bool(f.default)
        lines.append(f"    {field_name(f.name)}: {names.hint(f.type)}{text}")
    if len(lines) == 2:
        lines.append("    pass")
    if case.name:
        lines.append(f"_v.__name__ = {_member(case)!r}")
    return lines


def _named_tuple(bridge: Bridge, cls: Class, names: _Names, doc: list[str]) -> list[str]:
    lines = [f"class {cls.name}(_t.NamedTuple):", *(doc or ["    pass"])]
    late, before = {}, ""
    for f, default in _defaults(bridge, cls, cls.definition.cases[0]):
        name, text = field_name(f.name), ""
        if name.startswith("_"):
            raise LookError(
                f"{cls.path}: a field of a `NamedTuple` can't start with `_`: `{f.name}`"
            )
        if default is not None:
            text, before = f" = {default}", f.name
        elif before:
            raise LookError(
                f"{cls.path}: in a `NamedTuple`, `{f.name}` has to come before `{before}`, "
                f"because only `{before}` has a default value in Python"
            )
        if isinstance(default, int):
            text, late[name] = " = ...", default
        lines.append(f"    {name}: {names.hint(f.type)}{text}")
    return [*lines, f"_fresh({cls.name}, {late})"] if late else lines


def _defaults(bridge: Bridge, cls: Class, case: Case) -> list[tuple[Field, str | int | None]]:
    """Pairs each field with its default: a Python literal, the index of a value in the extension,
    or None if no Python default can be provided."""
    out = []
    for f in case.fields:
        default = literal(f.default)
        if not default or default == "[]":
            default = None
            if f.default and not bridge.crossing.moves(f.type):
                namespace = cls.definition.namespace
                made = bridge.default(cls.path, namespace, f.name, f.type, f.default)
                default = bridge.value(f.type, made) if made else None
        out.append((f, default))
    return out


def _member(case: Case) -> str:
    return member_name(case.name)


def _is_builtin_exception(name: str) -> bool:
    known = getattr(builtins, name, None)
    return isinstance(known, type) and issubclass(known, Exception)


class _Names:
    """Spells Blood types as Python type hints."""

    def __init__(self, bridge: Bridge):
        self.bridge = bridge

    def hint(self, ty: Type) -> str:
        """The type hint for a value that Blood returns, or for one inside an argument."""
        ty = plain(ty)
        if ty.name == SERVICE:
            return service_of(ty).rpartition(".")[2]
        kind = self.bridge.crossing.kind(ty)
        args = [self.hint(arg) for arg in ty.args] if kind != "closure" else []
        match kind:
            case "scalar" if ty.name in INTS:
                return "int"
            case "scalar":
                return "float" if ty.name in FLOATS else "bool"
            case "str" | "bytes" | "complex":
                return kind
            case "parts":
                return PARTS[ty.name].hint
            case "text":
                return self.bridge.crossing.text_class(ty)
            case "moment":
                return f"np.{ELEMENTS[ty.name]}"
            case "bigint":
                return "int"
            case "path":
                return "Path"
            case "python" | "kept":
                return "Any"
            case "fixed" if ty.args[0].name == "u8":
                return "bytes"
            case "list" | "fixed":
                return f"list[{args[0]}]"
            case "option":
                return f"{args[0]} | None"
            case "tuple":
                return f"tuple[{', '.join(args)}]" if args else "None"
            case "map":
                return f"dict[{args[0]}, {args[1]}]"
            case "set":
                return f"set[{args[0]}]"
            case "view" | "array":
                return f"NDArray[{self._dtype(ty.args[0])}]"
            case "box":
                return args[0]
            case "either":
                cases = self.bridge.crossing.cases(ty)
                return " | ".join(
                    self.hint(c.fields[0].type) if c.fields else "None" for c in cases
                )
            case "closure":
                *takes, gives = ty.args
                return f"Callable[[{', '.join(map(self.hint, takes))}], {self.hint(gives)}]"
            case "refined":
                base = self.bridge.catalog.known(ty.name).base
                assert base is not None
                return self.hint(base)
        cls = self.bridge.crossing.classes.get(ty.name)
        return cls.name if cls else "Self" if ty.name == "Self" else "Any"  # a type parameter

    def alias(self, path: str, look: Look) -> str:
        """The types in a `type` line. Raises LookError unless they match the Blood type."""
        parts = self.hint(Type(path)).split(" | ")
        if sorted(parts) != sorted(look.alias):
            raise LookError(
                f"{path}: this should be `@python type {look.name} = {' | '.join(parts)}`"
            )
        return " | ".join(look.alias)

    def _dtype(self, element: Type) -> str:
        if element.name in _DTYPES:
            return f"np.{_DTYPES[element.name]}"
        return "np.floating | np.complexfloating"

    def accepts(self, param: Param) -> str:
        """The type hint for a parameter, which can accept more than `hint` does."""
        ty = plain(param.type)
        if ty.name == SERVICE:
            return self.hint(ty) + (" | None" if param.default else "")
        kind = self.bridge.crossing.kind(ty)
        if ty.name == "[]" and param.mode == "mut":
            return "Buffer"
        if kind == "bytes":
            return "Buffer"
        if element_of(ty) and param.mode != "mut":
            return f"Buffer | Sequence[{self.hint(ty.args[0])}]"
        if kind in ("view", "array", "fixed") and param.mode != "mut":
            return "ArrayLike"
        if kind == "list" and param.mode != "mut":
            return f"Sequence[{self.hint(ty.args[0])}]"
        if kind == "path":
            return "str | PathLike[str]"
        return self.hint(ty)


_IMPORTS = (
    ("builtins", "import builtins"),
    ("Callable", "from collections.abc import Callable"),
    ("Sequence", "from collections.abc import Sequence"),
    ("dataclass", "from dataclasses import dataclass"),
    ("field", "from dataclasses import field"),
    ("datetime", "import datetime"),
    ("IPv4Address", "from ipaddress import IPv4Address"),
    ("IPv6Address", "from ipaddress import IPv6Address"),
    ("UUID", "from uuid import UUID"),
    ("Enum", "from enum import Enum"),
    ("PathLike", "from os import PathLike"),
    ("Path", "from pathlib import Path"),
    ("Any", "from typing import Any"),
    ("ClassVar", "from typing import ClassVar"),
    ("Final", "from typing import Final"),
    ("Literal", "from typing import Literal"),
    ("Protocol", "from typing import Protocol"),
    ("Self", "from typing_extensions import Self"),
    ("TypeAlias", "from typing_extensions import TypeAlias"),
    ("runtime_checkable", "from typing import runtime_checkable"),
    ("overload", "from typing import overload"),
    ("Buffer", "from typing_extensions import Buffer"),
    ("np", "import numpy as np"),
    ("ArrayLike", "from numpy.typing import ArrayLike"),
    ("NDArray", "from numpy.typing import NDArray"),
)


def stub_files(bridge: Bridge) -> dict[str, str]:
    """Type stubs for the module, by their path relative to it."""
    namespaces = bridge.namespaces()
    if len(namespaces) == 1:
        return {f"{bridge.module}.pyi": _stub(bridge, bridge.package)}
    out = {}
    for namespace in namespaces:
        below = namespace.removeprefix(bridge.package).replace(".", "/")
        out[f"{bridge.module}{below}/__init__.pyi"] = _stub(bridge, namespace)
    return out


def _stub(bridge: Bridge, namespace: str) -> str:
    names = _Names(bridge)
    parts = []
    for constant in bridge.constants:
        owner, _, name = constant.path.rpartition(".")
        if owner == namespace and not constant.owner:
            parts.append(f"{name}: Final[{names.hint(constant.type)}]")
    for path, look in bridge.aliases():
        if path.rpartition(".")[0] == namespace:
            parts.append(f"{look.name}: TypeAlias = {names.alias(path, look)}")
    for path in bridge.protocols():
        if bridge.home(path) == namespace:
            parts.append(_protocol_stub(bridge, path, names))
    for cls, case in bridge.class_rows():
        if case is None and cls.namespace == namespace:
            parts.append("\n".join(_class_stub(bridge, cls, names)))
    for binding in bridge.exports(namespace):
        parts += _function_stub(binding, names)
    body = "\n\n".join(parts) + "\n"
    used = [line for name, line in _IMPORTS if _names_it(name, body)]
    used += [line for line in _look_imports(bridge, body) if line not in used]
    named = [(cls.namespace, cls.name) for cls, case in bridge.class_rows() if case is None]
    named += [(bridge.home(path), path.rpartition(".")[2]) for path in bridge.protocols()]
    elsewhere = sorted(
        {
            f"from {_relative(bridge, namespace, home)} import {name}"
            for home, name in named
            if home != namespace and _names_it(name, body)
        }
    )
    head = [*used, *elsewhere]
    return "\n".join(head) + ("\n\n" if head else "") + body


def _names_it(name: str, text: str) -> bool:
    return re.search(rf"(?<![\w.]){name}\b", text) is not None


def _look_imports(bridge: Bridge, body: str) -> list[str]:
    """The imports that a stub needs for names in `@python` lines."""
    looks = [b.look for b in bridge.bindings]
    looks += [cls.look for cls, _ in bridge.class_rows()]
    texts = [text for look in looks if look for text in (*look.bases, *look.hints.values())]
    texts += bridge.crossing.texts
    out = set()
    for name in {name for text in texts for name in re.findall(r"[A-Za-z_][\w.]*", text)}:
        if re.search(rf"(?<![\w.]){re.escape(name)}\b", body) is None or hasattr(builtins, name):
            continue
        if "." in name:
            out.add(f"import {name.rpartition('.')[0]}")
        for module in (collections.abc, enum, typing):
            if hasattr(module, name):
                out.add(f"from {module.__name__} import {name}")
                break
    return sorted(out)


def _relative(bridge: Bridge, here: str, there: str) -> str:
    """The relative import path from one module's stub to another module of the package."""
    up = here.count(".") - bridge.package.count(".") + 1
    return "." * up + there.removeprefix(bridge.package).removeprefix(".")


def _doc(text: str, levels: int = 1) -> list[str]:
    if not text:
        return []
    escaped = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    pad = "    " * levels
    if "\n" not in escaped:
        return [f'{pad}"""{escaped}"""']
    first, *rest = escaped.split("\n")
    return [f'{pad}"""{first}', *(f"{pad}{line}".rstrip() for line in rest), f'{pad}"""']


def _function_stub(binding: Binding, names: _Names) -> list[str]:
    name = python_name(binding.name)
    if not name.isidentifier():
        return []
    versions = binding.versions or (binding,)
    first = versions[0]
    ways = [_way(v, names, exact=bool(binding.versions)) for v in versions]
    if names.bridge.numpy and names.bridge.spreads(first):
        if binding.versions:
            ways += [_way(v, names, exact=True, arrays=True) for v in versions]
        ways.append(_way(first, names, arrays=True))
    elif binding.versions:
        ways.append(_way(first, names))
    ways = list(dict.fromkeys(ways))
    if len(ways) == 1:
        cls = names.bridge.crossing.classes.get(binding.owner)
        bases = cls.look.bases if cls and cls.look else ()
        # A `Sequence` also accepts a slice, and returns a sequence for it.
        loose = name == "__getitem__" and any("Sequence[" in base for base in bases)
        note = "  # type: ignore[override]" if loose else ""
        return [_signature(binding, name, *ways[0], note=note)]
    # The last overload accepts everything that the others do, since numbers and arrays of any dtype
    # are `ArrayLike`. Type checkers report the overloads that have a different result type.
    note = "  # type: ignore[overload-overlap]"
    return [
        _signature(binding, name, hints, returns, True, "" if returns == ways[-1][1] else note)
        for hints, returns in ways
    ]


def _way(
    binding: Binding, names: _Names, exact: bool = False, arrays: bool = False
) -> tuple[tuple[str, ...], str]:
    """The type hints of a function's parameters and result. With `exact`, arrays have specific
    dtypes. With `arrays`, the hints are for broadcasting: arrays replace the numbers."""

    def many(ty: Type) -> Type:
        return Type("nd.ArrayN", (ty,)) if plain(ty).name in ELEMENTS and arrays else ty

    params = [replace(p, type=many(p.type)) for _, p in binding.python_params]
    hints = [names.hint(p.type) if exact else names.accepts(p) for p in params]
    returns = names.hint(many(binding.function.returns))
    if binding.kind == "class" and plain(binding.function.returns).name == binding.owner:
        returns = "Self"
    if look := binding.look:
        ahead = int(binding.bound and binding.kind != "init")
        for at in (look.rest, look.extra):
            if at >= 0:  # `*args` is annotated with the type of one item
                k = binding.order[at] - ahead
                hints[k] = names.hint(plain(params[k].type).args[-1])
        for at, hint in {} if arrays else look.hints.items():
            if at == -1:
                returns = hint
            elif at >= ahead:
                hints[binding.order[at] - ahead] = hint
    return tuple(hints), returns


def _signature(
    binding: Binding,
    name: str,
    hints: tuple[str, ...],
    returns: str,
    overload: bool = False,
    note: str = "",
) -> str:
    pad = "    " if binding.owner else ""
    params = []
    for (_, p), hint in zip(binding.python_params, hints, strict=True):
        default = f" = {literal(p.default) or '...'}" if p.default else ""
        params.append(f"{python_name(p.name)}: {hint}{default}")
    params = binding.arrange(params)
    if binding.kind == "class":
        params.insert(0, "cls")
    if name == "__exit__":
        params = ["self", "*exception: object"]
    elif name == "__array__" and params == ["self"] and returns.startswith("NDArray"):
        params = ["self", "dtype: Any = None", "copy: bool | None = None"]
    elif name in ("__eq__", "__ne__"):
        params = ["self", "other: object"]
    if binding.kind == "init":
        returns = "None"
    if name == "__next__":
        returns = returns.removesuffix(" | None")
    waits = "async " if binding.look and binding.look.waits else ""
    head = f"{waits}def {name}({', '.join(params)}) -> {returns}:"
    doc = _doc(binding.doc, 2 if binding.owner else 1)
    lines = [f"{pad}@overload"] if overload else []
    if role := {"static": "staticmethod", "class": "classmethod"}.get(binding.kind):
        lines.append(f"{pad}@{role}")
    lines.append(f"{pad}{head}{note}" if doc else f"{pad}{head} ...{note}")
    return "\n".join([*lines, *doc])


def _protocol_stub(bridge: Bridge, trait: str, names: _Names) -> str:
    namespace, _, name = trait.rpartition(".")
    lines = ["@runtime_checkable", f"class {name}(Protocol):", *_doc(bridge.catalog.doc(trait))]
    for function, doc in _asks_for(bridge, trait):

        def full(ty: Type) -> Type:
            return bridge.catalog.resolve(ty, namespace, ["Self"])

        params = [replace(p, type=full(p.type)) for p in function.params]
        shown = [
            f"{python_name(p.name)}: "
            + (names.accepts(p) if trait in bridge.traits else names.hint(p.type))
            + (f" = {literal(p.default) or '...'}" if p.default else "")
            for p in params
        ]
        returns = names.hint(full(function.returns))
        head = f"    def {python_name(function.name)}({', '.join(['self', *shown])}) -> {returns}:"
        lines += [head, *_doc(doc, 2)] if doc else [f"{head} ..."]
    return "\n".join(lines)


def _class_stub(bridge: Bridge, cls: Class, names: _Names) -> list[str]:
    match cls.kind:
        case "error":
            base = ", ".join(base for _, base in _error_bases(bridge, cls))
            cases = cls.definition.cases
            variants = [case.name for case in cases if case.name]
            lines = [f"class {cls.name}({base}):", *_doc(cls.doc)]
            if variants:
                lines.append(f"    variant: Literal[{', '.join(map(json.dumps, variants))}]")
            shared = {
                error_field(f.name, case): f.type
                for case in cases
                for f in bridge.visible_fields(case)
            }
            fields = [f"{n}: {names.hint(ty)}" for n, ty in shared.items()]
            lines += [f"    {field}" for field in fields]
            if len(lines) > 1 + len(_doc(cls.doc)):
                given = [
                    *(["variant: str = ..."] if variants else []),
                    *(f"{f} = ..." for f in fields),
                ]
                given = ", ".join(["self", "*args: object", *given])
                lines.append(f"    def __init__({given}) -> None: ...")
            return lines if len(lines) > 1 else [f"{lines[0]} ..."]
        case "enum":
            base = _enum_base(cls)
            numbered = issubclass(getattr(enum, base), int)
            lines = [f"class {cls.name}({base}):", *_doc(cls.doc)]
            lines += [
                f"    {_member(c)} = {i if numbered else json.dumps(c.name)}"
                for i, c in enumerate(cls.definition.cases)
            ]
        case "record":
            lines = [*_record_stub(cls, cls.definition.cases[0], names, 0)]
            if cls.is_tuple and any(constant.owner is cls for constant in bridge.constants):
                # Type checkers count a `ClassVar` in a `NamedTuple` as a field.
                lines[0] = f"class _{cls.name}(NamedTuple):"
                lines += ["", f"class {cls.name}(_{cls.name}):", *_doc(cls.doc)]
        case "union":
            lines = [f"class {cls.name}:", *_doc(cls.doc)]
            for case in cls.definition.cases:
                lines += _record_stub(cls, case, names, 1)
        case _:
            bases = f"({', '.join(cls.look.bases)})" if cls.look and cls.look.bases else ""
            lines = [f"class {cls.name}{bases}:", *_doc(cls.doc)]
    for constant in bridge.constants:
        if constant.owner is cls:
            name = constant.path.rpartition(".")[2]
            lines.append(f"    {name}: ClassVar[{names.hint(constant.type)}]")
    members = bridge.members(cls.path)
    setters = {b.name for b in members if b.kind == "setter"}
    for binding in sorted(members, key=lambda b: _place_in_class(b, members)):
        name = python_name(binding.name)
        if binding.kind == "getter" and binding.expression and binding.name in setters:
            lines.append(f"    {name}: {names.hint(binding.function.returns)}")
        elif binding.kind in ("getter", "setter"):
            if not binding.expression or binding.kind == "getter":
                lines.append("    @property" if binding.kind == "getter" else f"    @{name}.setter")
                lines += _function_stub(binding, names)
        else:
            lines += _function_stub(binding, names)
    own = {b.name for b in members}
    if "__next__" in own and "__iter__" not in own:
        lines.append("    def __iter__(self) -> Self: ...")
    if "__exit__" in own and "__enter__" not in own:
        lines.append("    def __enter__(self) -> Self: ...")
    return lines if len(lines) > 1 else [f"{lines[0]} ..."]


def _place_in_class(binding: Binding, members: list[Binding]) -> tuple[int, bool]:
    """Moves a property's setter right after the property."""
    at = members.index(binding)
    if binding.kind == "setter":
        at = next(
            (i for i, b in enumerate(members) if b.kind == "getter" and b.name == binding.name), at
        )
    return at, binding.kind == "setter"


def _record_stub(cls: Class, case: Case, names: _Names, level: int) -> list[str]:
    pad = "    " * level
    look = cls.look
    if case.name:
        name, doc, bases = _member(case), "", (cls.name,)
    else:
        name, doc, bases = cls.name, cls.doc, look.bases if look else ()
    lines = [f"{pad}class {name}{f'({chr(44).join(bases)})' if bases else ''}:"]
    if not cls.is_tuple:
        lines.insert(0, f"{pad}@dataclass{'(frozen=True)' if look and look.frozen else ''}")
    lines += _doc(doc, level + 1)
    seen = False
    for f in case.fields:
        text = literal(f.default)
        if not f.default:
            default = " = field(kw_only=True)" if seen else ""
        else:
            default = f" = {text}" if text and text != "[]" else " = ..."
        seen |= bool(f.default)
        lines.append(f"{pad}    {field_name(f.name)}: {names.hint(f.type)}{default}")
    if not case.fields and not doc:
        lines.append(f"{pad}    ...")
    return lines
