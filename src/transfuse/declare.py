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
from collections.abc import Callable, Collection, Iterator
from dataclasses import replace
from functools import cached_property
from itertools import count

from .bridge import Binding, Bridge, literal
from .catalog import FLOATS, INTS
from .crossing import (
    ARRAYS,
    ELEMENTS,
    PARTS,
    VIEWS,
    Class,
    error_field,
    field_name,
    innermost,
    member_name,
    plain,
    python_name,
)
from .look import Look, LookError
from .overloads import ANYTHING, OPEN, Overload, overloads, single, unmarked
from .services import SERVICE, service_of
from .signature import Case, Field, Function, Param, Type
from .versions import bounded, deciders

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
    names = Names(bridge)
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
        "def _late(i): return lambda: _value(i)",
        *([_TUPLES] if any(cls.is_tuple for cls in bridge.crossing.classes.values()) else []),
        *(["import importlib as _i"] if any("_i.import_module(" in part for part in parts) else []),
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
                fields[name] = late[name]()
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
    names = Names(bridge)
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


def _class_source(bridge: Bridge, cls: Class, names: Names) -> list[str]:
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


def _dataclass(bridge: Bridge, cls: Class, case: Case, names: Names, doc: list[str]) -> list[str]:
    options = ["slots=True", "weakref_slot=True"]
    implements = bridge.catalog.implements
    generic = cls.definition.generics
    if not generic and bridge.crossing.hashable(Type(cls.path)):
        options.append("unsafe_hash=True")
    if implements(cls.path, "Ord") and not case.name:
        options.append("order=True")
    if cls.look and cls.look.frozen:
        options.append("frozen=True")
    name, base = ("_v", f"({cls.name})") if case.name else (cls.name, "")
    if case.name:
        doc = [f"    __qualname__ = {f'{cls.name}.{_member(case)}'!r}"]
    lines, values = [f"class {name}{base}:", *doc], []
    for f, default, late in _defaults(bridge, cls, case):
        lines.append(f"    {field_name(f.name)}: {names.hint(f.type)}")
        if default:
            values.append((f, f"_d.field(default_factory={default})" if late else default))
        elif values:
            # A dataclass field without a default must be keyword-only after one with a default.
            values.append((f, "_d.field(kw_only=True)"))
    if len(lines) == 1:
        lines.append("    pass")
    # Set outside the class, so that a field name can't shadow a name that a default uses.
    lines += [f"{name}.{field_name(f.name)} = {value}" for f, value in values]
    lines.append(f"{name} = _d.dataclass({', '.join(options)})({name})")
    if cls.kind == "record" and cls.definition.generics:
        lines.append(f"{name}.__class_getitem__ = _b.classmethod(_b.type(_b.list[_b.int]))")
    if case.name:
        lines.append(f"_v.__name__ = {_member(case)!r}")
    return lines


def _named_tuple(bridge: Bridge, cls: Class, names: Names, doc: list[str]) -> list[str]:
    lines = [f"class {cls.name}(_t.NamedTuple):", *(doc or ["    pass"])]
    made, before = [], ""
    for f, default, late in _defaults(bridge, cls, cls.definition.cases[0]):
        name, text = field_name(f.name), ""
        if name.startswith("_"):
            raise LookError(
                f"{cls.path}: a field of a `NamedTuple` can't start with `_`: `{f.name}`"
            )
        if default:
            text, before = f" = {default}", f.name
        elif before:
            raise LookError(
                f"{cls.path}: in a `NamedTuple`, `{f.name}` has to come before `{before}`, "
                f"because only `{before}` has a default value in Python"
            )
        if late:
            made.append(f"{name!r}: {default}")
        lines.append(f"    {name}: {names.hint(f.type)}{' = ...' if late else text}")
    return [*lines, f"_fresh({cls.name}, {{{', '.join(made)}}})"] if made else lines


def _defaults(bridge: Bridge, cls: Class, case: Case) -> Iterator[tuple[Field, str, bool]]:
    """Yields `(field, default, late)` for each field: a Python literal (`late=False`), a factory
    callable (`late=True`), or an empty string if no Python default can be provided."""
    for f in case.fields:
        text, made = literal(f.default), ""
        if text and text != "[]":
            yield f, text, False
            continue
        words = re.findall(r"\w+", f"{f.type} {f.default}")
        if text and bridge.crossing.kind(f.type) == "list":
            made = "_b.list"
        elif f.default and {*cls.definition.generics}.isdisjoint(words):
            if not bridge.crossing.moves(f.type):
                namespace = cls.definition.namespace
                value = bridge.default(cls.path, namespace, f.name, f.type, f.default)
                made = f"_late({bridge.value(f.type, value)})" if value else ""
        yield f, made, bool(made)


def _member(case: Case) -> str:
    return member_name(case.name)


def _is_builtin_exception(name: str) -> bool:
    known = getattr(builtins, name, None)
    return isinstance(known, type) and issubclass(known, Exception)


class Names:
    """Formats Blood types as Python type hints; when `stub` is true, includes generic class type
    arguments."""

    def __init__(self, bridge: Bridge, stub: bool = False):
        self.bridge = bridge
        self.stub = stub
        self.variables: dict[str, str] = {}
        """Maps each `TypeVar` name to its other arguments, such as constraints or a bound."""
        self._places: dict[tuple[str, int], set[str]] = {}
        self._arguments: dict[Type, str] = {}
        if stub:
            self._partners = self._find_partners()
            self._name_arguments()

    def hint(self, ty: Type, loose: bool = False) -> str:
        """Type hint for a return value or nested type. When `loose` is true, `Any` replaces open
        array dtypes and the type arguments of records that can be converted."""
        return self._spell(ty, lambda arg: self.hint(arg, loose), loose)

    def _spell(self, ty: Type, inner: Callable[[Type], str], loose: bool = False) -> str:
        """Formats `ty` as a type hint, calling `inner` to format nested types."""
        ty = plain(ty)
        if ty.name == OPEN:
            own = inner(ty.args[0]) if ty.args else ty.source
            return ty.source if own == unmarked(ty.source) else own
        if ty.name == SERVICE:
            return service_of(ty).rpartition(".")[2]
        closed = _closed(ty)
        kind = self.bridge.crossing.kind(closed)
        args = [inner(arg) for arg in ty.args] if kind != "closure" else []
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
            case "fixed" if closed.args[0].name == "u8":
                return "bytes"
            case "list" | "fixed":
                unknown = closed.args[0].name in (OPEN, "?")
                return "Any" if unknown and self._has_bytes else f"list[{args[0]}]"
            case "option":
                return f"{args[0]} | None"
            case "tuple":
                return f"tuple[{', '.join(args)}]" if args else "None"
            case "map":
                return f"dict[{args[0]}, {args[1]}]"
            case "set":
                return f"set[{args[0]}]"
            case "view" | "array":
                return f"NDArray[{self._dtype(ty.args[0], loose)}]"
            case "box":
                return args[0]
            case "either":
                cases = self.bridge.crossing.cases(ty)
                return " | ".join(inner(c.fields[0].type) if c.fields else "None" for c in cases)
            case "closure":
                *takes, gives = ty.args
                return f"Callable[[{', '.join(map(inner, takes))}], {inner(gives)}]"
            case "refined":
                base = self.bridge.catalog.known(ty.name).base
                assert base is not None
                return inner(base)
        cls = self.bridge.crossing.classes.get(ty.name)
        if cls is None:
            return "Self" if ty.name == "Self" else "Any"  # a type parameter
        return self.name(cls) + self._brackets(cls, ty, loose)

    @cached_property
    def _has_bytes(self) -> bool:
        """Whether any generic class is instantiated with `u8` (making `Vec<T>` cross as `bytes`,
        not `list`)."""
        classes = self.bridge.crossing.classes
        functions = [binding.function for binding in self.bridge.bindings]
        types = [ty for f in functions for ty in (f.returns, *(p.type for p in f.params))]
        types += [
            f.type for cls in classes.values() for case in cls.definition.cases for f in case.fields
        ]
        types += [constant.type for constant in self.bridge.constants]
        parts = (part for ty in types for part in ty.parts() if part.name in classes)
        return any(Type("u8") in part.args for part in parts)

    def name(self, cls: Class) -> str:
        """Class name in its module. In stubs, a dependency's class gets a `_` prefix if this
        package defines a class with the same name in the same module."""
        own = f"{self.bridge.package}."
        hidden = not cls.path.startswith(own) and any(
            (other.name, other.namespace) == (cls.name, cls.namespace)
            and other.path.startswith(own)
            for other in self.bridge.crossing.classes.values()
        )
        return f"_{cls.name}" if hidden and self.stub else cls.name

    def _dtype(self, element: Type, loose: bool) -> str:
        if element.name == OPEN:
            return "Any" if loose else element.source
        name = self.bridge.crossing.element(element)
        return f"np.{_DTYPES[name]}" if name else "Any"

    def accepts(self, param: Param, exact: bool = False) -> str:
        """Type hint for a parameter (often wider than `hint`). When `exact` is true, array and
        generic parameters require the version's dtype rather than any convertible type."""
        ty = plain(param.type)
        closed = _closed(ty)
        if ty.name == SERVICE:
            return self.hint(ty) + (" | None" if param.default else "")
        crossing = self.bridge.crossing
        kind = crossing.kind(closed)
        parts = closed.args if ty.name == OPEN else ty.args
        is_open = innermost(ty).name == OPEN != ty.name
        if exact and is_open and crossing.element(innermost(closed)):
            return f"NDArray[{innermost(ty).source}]"
        if ty.name == "[]" and param.mode == "mut":
            return "Buffer"
        if kind == "bytes":
            return "Buffer"
        if crossing.element_of(closed) and param.mode != "mut":
            return f"Buffer | Sequence[{self.hint(parts[0], loose=True)}]"
        if kind in ("view", "array", "fixed") and param.mode != "mut":
            return "ArrayLike"
        if kind == "list" and param.mode != "mut":
            return f"Sequence[{self.accepts(replace(param, type=parts[0]), exact)}]"
        if kind == "path":
            return "str | PathLike[str]"
        return self.hint(ty, loose=not exact)

    # Generic classes. In Python stubs, records and Blood-backed objects are generic.

    def _brackets(self, cls: Class, ty: Type, loose: bool = False) -> str:
        """Bracketed stub type arguments for `ty` (e.g. `[np.float32]`), or `""` if none apply."""
        if not self.stub or not ty.args or cls.kind not in ("record", "object"):
            return ""
        args = []
        for i, arg in enumerate(ty.args):
            places = self._places_in(cls.path, i)
            if loose and places & {"array", "value"}:
                args.append("Any")
            else:
                args.append(self.hint(arg) if places == {"value"} else self.argument(arg))
        return f"[{', '.join(args)}]"

    def places(self, ty: Type, name: str) -> set[str]:
        """Where `ty` uses type parameter `name`: as an `array` element, inside an `object`, or
        directly as a `value`."""
        ty = plain(ty)
        if ty.name == name:
            return {"value"}
        if name not in ty.names or ty.name == "->":
            return set()
        if ty.name in VIEWS or ty.name in ARRAYS:
            return {"array"}
        catalog, crossing = self.bridge.catalog, self.bridge.crossing
        kind = crossing.class_kind(ty.name) if catalog.definition(ty.name) else ""
        if kind == "object":
            return {"object"}
        out = set()
        for i, arg in enumerate(ty.args):
            if name in arg.names:
                is_class = kind in ("record", "union", "either")
                out |= self._places_in(ty.name, i) if is_class else self.places(arg, name)
        return out

    def _places_in(self, path: str, i: int) -> set[str]:
        """How class `path` uses its `i`-th type parameter (see `places`)."""
        if self.bridge.crossing.class_kind(path) == "object":
            return {"object"}
        if (path, i) not in self._places:
            self._places[path, i] = set()  # for a class that contains itself
            definition = self.bridge.catalog.known(path)
            self._places[path, i] = {
                place
                for case in definition.cases
                for f in case.fields
                for place in self.places(f.type, definition.generics[i])
            }
        return self._places[path, i]

    def argument(self, ty: Type) -> str:
        """Type argument for `ty` in a generic class (e.g. `Signal[np.float32]`): its paired NumPy
        scalar type when applicable, or its Python type hint, falling back to a `Literal` to keep
        distinct types separate."""
        if ty.name == OPEN:
            return ty.source
        return self._arguments.get(ty) or next(self._possible_arguments(ty))

    def _possible_arguments(self, ty: Type) -> Iterator[str]:
        crossing = self.bridge.crossing
        number = self.bridge.catalog.number(self._partners.get(ty, ty))
        if self.bridge.numpy and number.name in _DTYPES:
            yield f"np.{_DTYPES[number.name]}"
        kind = crossing.kind(ty)
        if kind in ("python", "kept"):
            yield "object"
        elif (
            kind
            and kind not in ("record", "enum", "union", "object")
            or ty.name in crossing.classes
        ):
            yield self._spell(ty, self.argument)
        yield f"Literal[{json.dumps(crossing.title(ty))}]"

    def _name_arguments(self) -> None:
        """Assigns distinct stub spellings to type arguments used by classes in `crossing.made`."""
        places: dict[Type, list[tuple[str, int]]] = {}
        for kind in self.bridge.crossing.made:
            for i, arg in enumerate(kind.args):
                places.setdefault(arg, []).append((kind.name, i))
        taken = set()
        for ty in sorted(places, key=lambda ty: not self.bridge.crossing.element(ty)):
            self._arguments[ty] = next(
                text
                for text in self._possible_arguments(ty)
                if taken.isdisjoint((*place, text) for place in places[ty])
            )
            taken |= {(*place, self._arguments[ty]) for place in places[ty]}

    def _find_partners(self) -> dict[Type, Type]:
        """Maps each type to the numeric type that trait bounds link it to, if there is only
        one."""
        found: dict[Type, set[Type]] = {}
        for binding in self.bridge.bindings:
            generics = self.bridge.catalog.bounds(binding.function.generics, binding.namespace)
            order = bounded(generics)
            linked = deciders(generics, order)
            for types in binding.choices:
                for name, ty in types.items():
                    links = [types[n] for i, n in enumerate(order) if linked[name] >> i & 1]
                    found.setdefault(ty, set()).update(links)
        return {ty: min(some, key=str) for ty, some in found.items() if len(some) == 1}

    def variable(self, name: str, of: str = "", others: Collection[str] = ()) -> str:
        """Returns a `TypeVar` name not in `others`, with `of` as its constraints or bound."""
        names = (f"_{name}{i if i > 1 else ''}" for i in count(1))
        return next(n for n in names if n not in others and self.variables.setdefault(n, of) == of)

    def class_variables(self, path: str) -> list[str]:
        """The type variables of a generic class."""
        return [
            self.variable(name, "bound=np.generic" if "array" in self._places_in(path, i) else "")
            for i, name in enumerate(self.bridge.catalog.known(path).generics)
        ]

    def this(self, cls: Class) -> str:
        """Class name parameterized with its `TypeVar`s, e.g. `Signal[_T]`."""
        if cls.kind not in ("record", "object") or not cls.definition.generics:
            return self.name(cls)
        return f"{self.name(cls)}[{', '.join(self.class_variables(cls.path))}]"

    def field(self, cls: Class, ty: Type) -> str:
        """The type hint for a field of a class."""
        values = dict.fromkeys(cls.definition.generics, ANYTHING)
        if cls.kind == "record":
            variables = self.class_variables(cls.path)
            for i, (name, variable) in enumerate(zip(values, variables, strict=True)):
                is_value = self._places_in(cls.path, i) == {"value"}
                values[name] = Type(OPEN, () if is_value else ANYTHING.args, variable)
        return self.hint(ty.substitute(values))

    def alias(self, path: str, look: Look) -> str:
        """Formats a `@python type` alias, raising `LookError` if its union arms don't match the
        Blood type."""
        parts = Names(self.bridge).hint(Type(path)).split(" | ")
        if sorted(parts) != sorted(look.alias):
            raise LookError(
                f"{path}: this should be `@python type {look.name} = {' | '.join(parts)}`"
            )
        return " | ".join(look.alias)


def _closed(ty: Type) -> Type:
    """Replaces `OPEN` type-parameter placeholders in `ty` with their concrete types."""
    return ty.map(lambda part: part.args[0] if part.name == OPEN and part.args else part)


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
    ("Generic", "from typing import Generic"),
    ("Literal", "from typing import Literal"),
    ("Never", "from typing import Never"),
    ("Protocol", "from typing import Protocol"),
    ("Self", "from typing_extensions import Self"),
    ("TypeAlias", "from typing_extensions import TypeAlias"),
    ("TypeVar", "from typing import TypeVar"),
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
    names = Names(bridge, stub=True)
    for cls, _ in bridge.class_rows():
        names.this(cls)  # first, so that classes get the plain names such as `_T`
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
    variables = [
        f"{name} = TypeVar({', '.join(filter(None, [json.dumps(name), of]))})"
        for name, of in names.variables.items()
        if _names_it(name, body)
    ]
    if variables:
        body = "\n".join(variables) + "\n\n" + body
    used = [line for name, line in _IMPORTS if _names_it(name, body)]
    used += [line for line in _look_imports(bridge, body) if line not in used]
    named = [(cls.namespace, names.name(cls)) for cls, case in bridge.class_rows() if case is None]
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


def _function_stub(binding: Binding, names: Names) -> list[str]:
    name = python_name(binding.name)
    if not name.isidentifier():
        return []
    if binding.kind in ("getter", "setter"):
        return [_signature(binding, names, single(binding, names))]
    ways = overloads(binding, names)
    if len(ways) == 1:
        cls = names.bridge.crossing.classes.get(binding.owner)
        bases = cls.look.bases if cls and cls.look else ()
        # A `Sequence` also accepts a slice, and returns a sequence for it.
        loose = name == "__getitem__" and any("Sequence[" in base for base in bases)
        return [
            _signature(binding, names, ways[0], note="  # type: ignore[override]" if loose else "")
        ]
    # Type checkers flag an overload when a later one overlaps with a different return type.
    note = "  # type: ignore[overload-overlap]"
    fits = [
        all(_fits(way.returns, later.returns) for later in ways[i:]) for i, way in enumerate(ways)
    ]
    return [
        _signature(binding, names, way, True, "" if fit else note)
        for way, fit in zip(ways, fits, strict=True)
    ]


def _fits(a: str, b: str) -> bool:
    """Whether `a` and `b` match when `Any` in either hint acts as a wildcard."""
    return any(re.fullmatch(re.escape(x).replace("Any", ".*"), y) for x, y in ((a, b), (b, a)))


def _signature(
    binding: Binding, names: Names, way: Overload, overload: bool = False, note: str = ""
) -> str:
    name, pad = python_name(binding.name), "    " if binding.owner else ""
    params = []
    for k, ((_, p), hint) in enumerate(zip(binding.python_params, way.hints, strict=True)):
        default = f" = {names.bridge.shown(p)}" if p.default and k not in way.given else ""
        params.append(f"{python_name(p.name)}: {hint}{default}")
    params, returns = binding.arrange(params, way.this), way.returns
    if binding.kind == "class":
        params.insert(0, "cls")
    if name == "__exit__":
        params = [way.this, "*exception: object"]
    elif name == "__array__" and params == [way.this] and returns.startswith("NDArray"):
        params += ["dtype: Any = None", "copy: bool | None = None"]
    elif name in ("__eq__", "__ne__"):
        params = [way.this, "other: object"]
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


def _protocol_stub(bridge: Bridge, trait: str, names: Names) -> str:
    namespace, _, name = trait.rpartition(".")
    lines = ["@runtime_checkable", f"class {name}(Protocol):", *_doc(bridge.catalog.doc(trait))]
    for function, doc in _asks_for(bridge, trait):

        def full(ty: Type) -> Type:
            return bridge.catalog.resolve(ty, namespace, ["Self"])

        params = [replace(p, type=full(p.type)) for p in function.params]
        shown = [
            f"{python_name(p.name)}: "
            + (names.accepts(p) if trait in bridge.traits else names.hint(p.type))
            + (f" = {bridge.shown(p)}" if p.default else "")
            for p in params
        ]
        returns = names.hint(full(function.returns))
        head = f"    def {python_name(function.name)}({', '.join(['self', *shown])}) -> {returns}:"
        lines += [head, *_doc(doc, 2)] if doc else [f"{head} ..."]
    return "\n".join(lines)


def _class_stub(bridge: Bridge, cls: Class, names: Names) -> list[str]:
    match cls.kind:
        case "error":
            base = ", ".join(base for _, base in _error_bases(bridge, cls))
            cases = cls.definition.cases
            variants = [case.name for case in cases if case.name]
            lines = [f"class {names.name(cls)}({base}):", *_doc(cls.doc)]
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
            lines = [f"class {names.name(cls)}({base}):", *_doc(cls.doc)]
            lines += [
                f"    {_member(c)} = {i if numbered else json.dumps(c.name)}"
                for i, c in enumerate(cls.definition.cases)
            ]
        case "record":
            lines = [*_record_stub(cls, cls.definition.cases[0], names, 0)]
            if cls.is_tuple and any(constant.owner is cls for constant in bridge.constants):
                # Type checkers count a `ClassVar` in a `NamedTuple` as a field.
                lines[0] = lines[0].replace("class ", "class _")
                lines += ["", f"class {names.name(cls)}(_{names.this(cls)}):", *_doc(cls.doc)]
        case "union":
            lines = [f"class {names.name(cls)}:", *_doc(cls.doc)]
            for case in cls.definition.cases:
                lines += _record_stub(cls, case, names, 1)
        case _:
            lines = [f"class {names.name(cls)}{_bases(cls, names)}:", *_doc(cls.doc)]
    for constant in bridge.constants:
        if constant.owner is cls:
            name = constant.path.rpartition(".")[2]
            lines.append(f"    {name}: ClassVar[{names.hint(constant.type)}]")
    members = bridge.members(cls.path)
    getters = {b.name for b in members if b.kind == "getter"}
    setters = {b.name for b in members if b.kind == "setter"}
    attributes = set()
    for binding in sorted(members, key=lambda b: _place_in_class(b, members)):
        name = python_name(binding.name)
        if binding.kind == "getter" and binding.expression and binding.name in setters:
            way = single(binding, names)
            if way.this == "self":
                lines.append(f"    {name}: {way.returns}")
                attributes.add(binding.name)
                continue
        if binding.kind in ("getter", "setter"):
            if binding.name in getters - attributes:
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


def _bases(cls: Class, names: Names) -> str:
    """Parenthesized base-class list for `cls` (including `Generic[...]`), or `""` if none."""
    bases = [*(cls.look.bases if cls.look else ())]
    if "[" in (this := names.this(cls)):
        bases.append(f"Generic{this.removeprefix(names.name(cls))}")
    return f"({', '.join(bases)})" if bases else ""


def _place_in_class(binding: Binding, members: list[Binding]) -> tuple[int, bool]:
    """Moves a property's setter right after the property."""
    at = members.index(binding)
    if binding.kind == "setter":
        at = next(
            (i for i, b in enumerate(members) if b.kind == "getter" and b.name == binding.name), at
        )
    return at, binding.kind == "setter"


def _record_stub(cls: Class, case: Case, names: Names, level: int) -> list[str]:
    pad = "    " * level
    look = cls.look
    if case.name:
        name, doc, bases = _member(case), "", f"({names.name(cls)})"
    else:
        name, doc, bases = names.name(cls), cls.doc, _bases(cls, names)
    lines = [f"{pad}class {name}{bases}:"]
    if not cls.is_tuple:
        lines.insert(0, f"{pad}@dataclass{'(frozen=True)' if look and look.frozen else ''}")
    lines += _doc(doc, level + 1)
    seen = False
    for f, default, late in _defaults(names.bridge, cls, case):
        if default:
            text = " = ..." if late else f" = {default}"
        else:
            text = " = field(kw_only=True)" if seen else ""
        seen |= bool(default)
        lines.append(f"{pad}    {field_name(f.name)}: {names.field(cls, f.type)}{text}")
    if not case.fields and not doc:
        lines.append(f"{pad}    ...")
    return lines
