"""How values cross between Python and Blood.

`Crossing` decides which types can cross in which direction, assigns a Python class to each struct
and enum that does, and writes the Blood functions that convert the values. In those, a Python
object is a u64 called `o`, and functions that read one fail with `Stop` when a Python exception is
set.
"""

from __future__ import annotations

import keyword
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain

from .additions import Additions
from .catalog import FLOATS, INTS, SCALARS, Catalog
from .look import Look, LookError
from .signature import UNIT, Case, Definition, Param, Type, raw, raw_path, raw_type

HOST_ERRORS = {
    "std.sys.IoError": ".Os",
    "std.Malformed": ".Malformed",
    "std.NotFound": ".NotFound",
    "std.Overflow": ".Overflow",
}
ELEMENTS = {
    **{name: name for name in (*INTS, *FLOATS, "bool")},
    "nd.Complex64": "complex64",
    "nd.Complex128": "complex128",
    "nd.DateTime64": "datetime64",
    "nd.TimeDelta64": "timedelta64",
}
"""Supported array element types and their bridge helper suffixes, in runtime index order."""

VIEWS = {"nd.View1": 1, "nd.View2": 2, "nd.ViewN": 0}
ARRAYS = {"nd.Array1": 1, "nd.Array2": 2, "nd.ArrayN": 0}
"""The number of dimensions of each array type, or 0 for any."""


@dataclass(frozen=True)
class Parts:
    """How a type crosses as a few integers, which convert.py turns into a Python object."""

    number: int
    """Its index in convert.py."""
    hint: str
    take: tuple[str, ...]
    """Blood expressions for the integers of a value `{v}`."""
    make: str
    """A Blood expression for the value with the integers `p[0]`, `p[1]`."""


_WIDE = ("{v}.hi.to_i64()", "{v}.lo.to_i64()")
PARTS = {
    "std.time.Date": Parts(
        0, "datetime.date", ("std.time.days_from_civil({v})",), "std.time.civil_from_days(p[0])"
    ),
    "std.time.TimeOfDay": Parts(1, "datetime.time", ("clock_ns({v})",), "clock_at(p[0])"),
    "std.time.DateTime": Parts(
        2,
        "datetime.datetime",
        ("std.time.days_from_civil({v}.date)", "clock_ns({v}.time)"),
        "std.time.DateTime { date: std.time.civil_from_days(p[0]), time: clock_at(p[1]) }",
    ),
    "std.time.Timestamp": Parts(
        3, "datetime.datetime", ("{v}.ns",), "std.time.Timestamp { ns: p[0] }"
    ),
    "std.time.Duration": Parts(
        4, "datetime.timedelta", ("{v}.ns",), "std.time.Duration { ns: p[0] }"
    ),
    "std.Uuid": Parts(5, "UUID", _WIDE, "std.Uuid { hi: p[0].to_u64(), lo: p[1].to_u64() }"),
    "std.sys.Ipv4Addr": Parts(
        6, "IPv4Address", ("{v}.addr.to_i64()",), "std.sys.Ipv4Addr { addr: p[0].to_u32() }"
    ),
    "std.sys.Ipv6Addr": Parts(
        7, "IPv6Address", _WIDE, "std.sys.Ipv6Addr { hi: p[0].to_u64(), lo: p[1].to_u64() }"
    ),
    "python.Slice": Parts(
        8, "slice", tuple(f"{{v}}.part({i})" for i in range(4)), "python.Slice.from_parts(p)"
    ),
}

TEXTS = {"exact.Fraction": "fractions.Fraction", "exact.Decimal": "decimal.Decimal"}
"""Types that cross as text, and the Python class for each."""

LARGE = 1 << 14
"""The size in bytes from which a returned array keeps its memory. Smaller ones are copied, which is
faster than tracking the memory."""

_STUCK = ("std.BTreeMap", "std.BTreeSet", "std.Box")
"""Containers whose elements are copied to Python, not moved."""

KEPT = "python.Kept"
_WALKED = {
    **{name: "for {e} in {v} {{" for name in ("Vec", "[]", "[;]")},
    "Option": "if {v} is .Some({e}) {{",
    "Set": "for {e} in {v}.items_view() {{",
    "std.Box": "for {e} in {v}.view_of() {{",
    "std.VecDeque": "for tf_i in 0..{v}.len() {{ if {v}.get(tf_i) is .Some({e}) {{",
    "std.BTreeSet": "{v}.for_each({{ {e} => ",
}
"""The start of a loop over a container's elements."""

_PAIRS = {
    "Map": ("for {e} in {v}.keys_view() {{", "for {e} in {v}.values_view() {{"),
    **dict.fromkeys(
        ("std.OrderedMap", "std.BTreeMap"),
        ("{v}.for_each({{ {e}, _ => ", "{v}.for_each({{ _, {e} => "),
    ),
}
"""The starts of loops over the keys and the values of a map."""

_FORMS = {
    "str": ".Str",
    "bytes": ".Bytes",
    "complex": ".Complex",
    "path": ".Path",
    "list": ".List",
    "fixed": ".List",
    "tuple": ".List",
    "map": ".Dict",
    "set": ".Set",
    "array": ".Array",
}

NEEDS = "Py, Grid"
"""Services required by generated bridge functions: runtime APIs and typed array helpers."""

RAW = f"{NEEDS}, std.Unsafe"
"""`NEEDS` plus `std.Unsafe`, for generated functions that pass arrays by address."""

LOOKS = "Py, std.Unsafe, Library"
"""Services required by generated helpers that inspect arguments to choose a generic version."""

MAX_NESTING = 8
MAX_VERSIONS = 64
"""Maximum versions for one generic function (tracked in a 64-bit mask at runtime)."""
_MAX_KINDS = 32
"""Maximum versions of one Blood-backed generic class."""
_MAX_WRAPPING = 4
"""Maximum type-argument nesting depth for a Blood-backed generic class; prevents a function
returning `Signal<Vec<N>>` for `Signal<N>` from generating versions without end."""


_GRIDS = {
    1: ("l.offset", "[l.len]", "[l.stride]"),
    2: ("l.offset", "[l.rows, l.cols]", "[l.row_stride, l.col_stride]"),
    0: ("v.offset()", "v.shape()", "v.strides()"),
}
"""Blood expressions for the offset, shape and strides of a view `v` with the layout `l`, by number
of dimensions."""


class Unsupported(Exception):
    """The reason a function can't be called from Python."""


USER = "\0"
"""Marker around the user's code. `Bridge` copies the code unchanged and strips the markers."""


def user(code: str) -> str:
    return f"{USER}{code}{USER}"


def member(name: str) -> str:
    """The `.name` suffix for accessing a field, marked as user code."""
    return user(f".{raw(name)}")


def python_name(name: str) -> str:
    return name + "_" if keyword.iskeyword(name) else name


def field_name(name: str, taken: tuple[str, ...] = ()) -> str:
    """The Python attribute for a field, avoiding names that its class already uses."""
    special = name.startswith("__") and name.endswith("__")
    return name + "_" if special or name in taken else python_name(name)


def error_field(name: str, case: Case) -> str:
    """The attribute of an exception for an error's field."""
    return field_name(name, ("args", "add_note", "with_traceback") + ("variant",) * bool(case.name))


def member_name(name: str) -> str:
    """The name of an enum member. Python reserves `mro` and names like `_this_`."""
    return name + "_" if name == "mro" or re.fullmatch("_.*_", name) else python_name(name)


def plain(ty: Type) -> Type:
    """The type without borrowing."""
    return plain(ty.args[0]) if ty.name in ("view", "move") else ty


def is_layout(params: Sequence[Param], k: int) -> bool:
    """Whether `params[k]` is a hidden `nd.Layout1`/`nd.Layout2` for the preceding slice."""
    ty = plain(params[k].type).name
    return ty in ("nd.Layout1", "nd.Layout2") and k > 0 and plain(params[k - 1].type).name == "[]"


def is_bytes(ty: Type) -> bool:
    return ty.name == "std.bytes.Bytes" or (
        ty.name in ("Vec", "[]") and plain(ty.args[0]).name == "u8"
    )


def _is_date(ty: Type) -> str:
    return "true" if ty.name == "nd.DateTime64" else "false"


@dataclass(frozen=True)
class Class:
    """A Blood type with a Python class."""

    path: str
    kind: str
    """`record` (a dataclass or a `NamedTuple`), `enum`, `union` (an enum whose variants hold
    values), `object` (a value that stays in Blood) or `error` (an exception class)."""
    definition: Definition
    index: int
    """Its index in the class table. Union variants follow immediately after."""
    namespace: str
    doc: str = ""
    look: Look | None = None

    @property
    def name(self) -> str:
        if self.look:
            return self.look.name
        parts = self.path.removeprefix(f"{self.definition.namespace}.").split(".")
        return "".join(part for part in parts if part[0].isupper()) or parts[-1]

    @property
    def is_tuple(self) -> bool:
        """Whether this class is a `NamedTuple`."""
        return self.look is not None and "NamedTuple" in self.look.bases

    @property
    def is_frozen(self) -> bool:
        """Whether instances are immutable (`NamedTuple` or frozen dataclass)."""
        return self.is_tuple or self.look is not None and self.look.frozen


class Crossing:
    def __init__(self, catalog: Catalog, package: str, additions: Additions):
        self.catalog = catalog
        self.package = package
        self.additions = additions
        self.classes: dict[str, Class] = {}
        self.python = False
        """Whether the function being checked holds the GIL, so that it can use Python objects."""
        self.errors: dict[str, Class] = {}
        self.texts: list[str] = []
        """Existing Python classes used for text conversions or `@python raise` errors."""
        self.rooms: list[Type] = []
        """The types of values that Blood stores for Python."""
        self.made: dict[Type, None] = {}
        """Reachable versions of Blood-backed generic classes, in discovery order."""
        self._kinds: dict[str, str] = {}
        self._slots = 0
        self._checking: set[tuple[str, str]] = set()
        self._helpers: dict[tuple[str, str], str] = {}
        self._texts: dict[str, str] = {}

    # Classifying types.

    def element(self, ty: Type) -> str:
        """The key in `ELEMENTS` for `ty` (including compatible complex structs), or an empty
        string."""
        name = self.catalog.number(plain(ty)).name
        return name if name in ELEMENTS else ""

    def element_of(self, ty: Type) -> str:
        """The element type of a list, if arrays can have it, or an empty string."""
        return self.element(ty.args[0]) if ty.name in ("Vec", "[]") else ""

    def kind(self, ty: Type) -> str:
        """How values of a type cross, or an empty string if they can't."""
        name = self.catalog.number(ty).name
        if name in SCALARS:
            return "scalar"
        if is_bytes(ty):
            return "bytes"
        known = {
            "str": "str",
            "Vec": "list",
            "[]": "list",
            "[;]": "fixed",
            "Option": "option",
            "()": "tuple",
            "Map": "map",
            "Set": "set",
            "->": "closure",
            "nd.Complex64": "complex",
            "nd.Complex128": "complex",
            "python.Object": "python",
            KEPT: "kept",
            "nd.DateTime64": "moment",
            "nd.TimeDelta64": "moment",
            "std.bigint.BigInt": "bigint",
            "std.sys.IpAddr": "either",
            **dict.fromkeys(PARTS, "parts"),
            **dict.fromkeys(TEXTS, "text"),
            "std.path.OsPath": "path",
            "std.OrderedMap": "map",
            "std.BTreeMap": "map",
            "std.BTreeSet": "set",
            "std.VecDeque": "list",
            "std.Box": "box",
            **dict.fromkeys(VIEWS, "view"),
            **dict.fromkeys(ARRAYS, "array"),
        }
        if name in known:
            return known[name]
        key = str(ty)
        if key not in self._kinds:
            settled = not self._checking
            found = self._defined_kind(ty)
            if not settled:
                return found
            self._kinds[key] = found
        return self._kinds[key]

    def _defined_kind(self, ty: Type) -> str:
        definition = self.catalog.definition(ty.name)
        if definition is None or len(definition.generics) != len(ty.args):
            return ""
        if self.catalog.is_private(ty):
            return ""
        look = self.catalog.look(ty.name)
        if look and look.kind == "type":
            return "either"
        if look and look.kind == "text":
            return "text"
        if look and look.kind == "raise":
            return ""
        if definition.kind == "type":
            return "refined" if definition.base and definition.base.name in SCALARS else ""
        if definition.kind == "enum":
            return "union" if any(c.fields for c in definition.cases) else "enum"
        return "record" if self._is_record(ty, definition) else "object"

    def _is_record(self, ty: Type, definition: Definition) -> bool:
        """Whether a struct is copied to Python: non-linear, with only public fields that can
        cross."""
        if definition.linear or any(f.private for f in definition.cases[0].fields):
            return False
        python, self.python = self.python, True
        made = dict(self.made)
        try:
            self._each_field(ty, "record", self.check_out)
        except Unsupported:
            return False
        finally:
            self.python, self.made = python, made
        return True

    def _each_field(self, ty: Type, direction: str, visit) -> None:
        """Visit the types of a type's fields. A recursive type is only visited once."""
        key = (direction, str(ty))
        if key in self._checking:
            return
        self._checking.add(key)
        try:
            for case in self.cases(ty):
                for field in case.fields:
                    visit(field.type)
        finally:
            self._checking.discard(key)

    def cases(self, ty: Type) -> tuple[Case, ...]:
        """The shapes of a struct or enum, with its type arguments filled in."""
        definition = self.catalog.definition(ty.name)
        assert definition is not None
        values = dict(zip(definition.generics, ty.args, strict=True))
        if not values:
            return definition.cases
        return tuple(
            replace(c, fields=tuple(replace(f, type=f.type.substitute(values)) for f in c.fields))
            for c in definition.cases
        )

    def text_class(self, ty: Type) -> str:
        """The full name of the Python class for a type that crosses as text."""
        if ty.name in TEXTS:
            return TEXTS[ty.name]
        look = self.catalog.look(ty.name)
        assert look is not None
        if not self.catalog.implements(ty.name, "Show") or f"{ty.name}.parse" not in (
            self.catalog.items
        ):
            raise LookError(
                f"{ty.name}: `@python {look.source}` needs an `impl Show`, and a function "
                "`parse` that makes a value from its text"
            )
        return look.name

    def _text(self, ty: Type) -> int:
        """Index of `ty`'s Python class in `self.texts`, registering it if needed."""
        return self.existing(self.text_class(ty))

    def existing(self, name: str) -> int:
        """Index of an existing Python class in `self.texts`, which is added if needed."""
        if name not in self.texts:
            self.texts.append(name)
        return self.texts.index(name)

    def raises(self, path: str) -> str:
        """The full name of the existing exception class that an error type raises, or an empty
        string."""
        look = self.catalog.look(path)
        return look.name if look and look.kind == "raise" else ""

    def class_kind(self, path: str) -> str:
        """Python class kind for a struct or enum (generic types share one class across all type
        arguments)."""
        definition = self.catalog.definition(path)
        generics = definition.generics if definition else ()
        return self.kind(Type(path, tuple(Type("f64") for _ in generics)))

    def register(self, ty: Type) -> Class:
        """Registers and returns the Python class for a struct or enum (`ty.args` may be empty)."""
        path = ty.name
        kind = self.classes[path].kind if path in self.classes else self.class_kind(path)
        if kind == "text":
            raise Unsupported(f"in Python a `{path}` is a `{self.text_class(ty)}`")
        if kind == "complex":
            raise Unsupported(f"in Python a `{path}` is a `complex`")
        if kind not in ("record", "enum", "union", "object"):
            raise Unsupported(f"`{path}` isn't a type that can cross to Python")
        if ty.args and self.kind(ty) != kind:
            raise Unsupported(f"`{ty}` can't share a Python class with other versions of `{path}`")
        if kind == "object" and self.keeps(ty):
            self._scanner(ty)  # raises if the type can't be scanned
        if path in self.classes:  # the checks above can register a type that contains itself
            return self.classes[path]
        definition = self.catalog.known(path)
        self.classes[path] = self._class(path, kind, definition)
        self._slots += 1 + (len(definition.cases) if kind == "union" else 0)
        return self.classes[path]

    def _make(self, ty: Type) -> None:
        """Records `ty` in `self.made`, enforcing nesting-depth and version-count limits."""
        if ty in self.made:
            return
        if _nesting(ty) > _MAX_WRAPPING:
            raise Unsupported(f"its type arguments nest more than {_MAX_WRAPPING} deep")
        if sum(other.name == ty.name for other in self.made) == _MAX_KINDS:
            raise Unsupported(f"`{ty.name}` already has {_MAX_KINDS} versions in Python")
        self.made[ty] = None

    def objects_in(
        self, ty: Type, seen: tuple[Type, ...] = (), always: bool = False
    ) -> Iterator[Type]:
        """Blood-backed object types appearing in `ty`. When `always` is true, skip types outside
        tuples and records (such as lists or `Option`) where an argument might contain no
        instance."""
        ty = plain(ty)
        if ty in seen or ty.name == "->":
            return
        parts: Iterable[Type] = ty.args
        if self.catalog.definition(ty.name):
            if self.class_kind(ty.name) == "object":
                yield ty
                return
            parts = [field.type for case in self.cases(ty) for field in case.fields]
        if always and self.kind(ty) not in ("tuple", "record"):
            return
        for part in parts:
            yield from self.objects_in(part, (*seen, ty), always)

    def by_address(self, ty: Type, seen: tuple[Type, ...] = ()) -> bool:
        """Whether `ty` contains arrays of a custom complex struct (outside `ELEMENTS`). Those
        slices cross by address using `std.Unsafe`."""
        ty = plain(ty)
        if ty in seen or self.kind(ty) == "object":
            return False
        if ty.name in ("Vec", "[]", "[;]", *VIEWS, *ARRAYS) and self.element(ty.args[0]):
            return plain(ty.args[0]).name not in ELEMENTS
        parts: Iterable[Type] = ty.args
        if self.catalog.definition(ty.name):
            parts = [field.type for case in self.cases(ty) for field in case.fields]
        return any(self.by_address(part, (*seen, ty)) for part in parts)

    def needs(self, *types: Type) -> str:
        """The services that a generated function needs to convert values of these types."""
        return RAW if any(map(self.by_address, types)) else NEEDS

    def title(self, ty: Type) -> str:
        """The name of a type in error messages, such as `Signal<f64>`."""

        def short(part: Type) -> Type:
            cls = self.classes.get(part.name)
            name = self.shown(cls) if cls else part.name.removeprefix(f"{self.package}.")
            return replace(part, name=name)

        return str(ty.map(short))

    def shown(self, cls: Class) -> str:
        """Class name used in error messages; uses the full path when another class shares the name
        and this one isn't in the package's root namespace."""
        others = (other for other in self.classes.values() if other is not cls)
        same = any(other.name == cls.name for other in others)
        return cls.path if same and cls.definition.namespace != self.package else cls.name

    def _class(self, path: str, kind: str, definition: Definition) -> Class:
        look = self.catalog.look(path)
        if look and look.kind == "skip":
            raise Unsupported(f"`{path}` is marked `@python skip`")
        if look and look.kind != "class":
            raise LookError(f"{path}: `@python {look.source}` can't describe this type")
        for case in definition.cases:
            names = [f.name for f in case.fields if not f.private]
            for name, other in zip(names, map(field_name, names), strict=True):
                if name != other and other in names:
                    raise Unsupported(f"Python would call both `{name}` and `{other}` `{other}`")
        named = look is not None and "NamedTuple" in look.bases
        if look and (look.frozen or named) and kind != "record":
            only = "only a struct with public fields that can all cross can be"
            why = "an error can't be" if kind == "error" else only
            raise LookError(f"{path}: {why} {'a `NamedTuple`' if named else 'frozen'}")
        if look and named and (look.frozen or len(look.bases) > 1):
            raise LookError(f"{path}: a `NamedTuple` can't be a dataclass or have other bases")
        own = definition.namespace.split(".")[0] == self.package
        namespace = definition.namespace if own else self.package
        return Class(path, kind, definition, self._slots, namespace, self.catalog.doc(path), look)

    def register_error(self, path: str) -> Class | None:
        """The exception class for an error type, or None if it raises an existing one."""
        if path in HOST_ERRORS:
            return None
        if path not in self.errors:
            definition = self.catalog.definition(path)
            if definition is None or definition.generics or definition.kind == "type":
                raise Unsupported(f"it fails with `{path}`, which can't become an exception")
            if name := self.raises(path):
                self.existing(name)
                return None
            look = self.catalog.look(path)
            for base in look.bases if look else ():  # base classes come first
                other = self.catalog.find(base, definition.namespace)
                if other != path and self.catalog.definition(other):
                    if name := self.raises(other).removeprefix("builtins."):
                        raise LookError(f"{path}: `{base}` raises `{name}`, so use that as a base")
                    self.register_error(other)
            self.errors[path] = self._class(path, "error", definition)
            self._slots += 1
        return self.errors[path]

    @property
    def slots(self) -> int:
        """Number of entries in the class table."""
        return self._slots

    def room(self, ty: Type) -> int:
        """The index in `rooms` of a type, which is added if needed."""
        if ty not in self.rooms:
            self.rooms.append(ty)
        return self.rooms.index(ty)

    def moves(self, ty: Type) -> bool:
        """Whether a value has to move to cross to Python."""
        ty = plain(ty)
        kind = self.kind(ty)
        if kind == "object":
            return True
        if kind in ("record", "union", "either"):
            found = []
            self._each_field(ty, "moves", lambda field: found.append(self.moves(field)))
            return any(found)
        return kind != "closure" and any(self.moves(arg) for arg in ty.args)

    def _gives(self, ty: Type) -> bool:
        """Whether a value contains an array, whose memory can move to Python."""
        ty = plain(ty)
        kind = self.kind(ty)
        if kind in ("record", "union", "either"):
            found = []
            self._each_field(ty, "gives", lambda field: found.append(self._gives(field)))
            return any(found)
        return kind == "array" or (kind != "closure" and any(self._gives(arg) for arg in ty.args))

    def keeps(self, ty: Type, around: tuple[Type, ...] = ()) -> bool:
        """Whether a value of this type can contain a Python object."""
        ty = plain(ty)
        if ty.name == KEPT or ty in around:
            return ty.name == KEPT
        around = (*around, ty)
        if ty.name in _WALKED or ty.name in _PAIRS or ty.name == "()":
            return any(self.keeps(arg, around) for arg in ty.args)
        if self._is_open(ty):
            return any(self.keeps(f.type, around) for case in self.cases(ty) for f in case.fields)
        if ty.name != "->" and any(self.keeps(arg, around) for arg in ty.args):
            raise Unsupported(f"Python objects can't be found in a `{ty}`")
        return False

    def _is_open(self, ty: Type) -> bool:
        """Whether to scan a value field by field."""
        if ty.name.startswith("std."):
            return False
        definition = self.catalog.definition(ty.name)
        return definition is not None and len(definition.generics) == len(ty.args)

    def scan(self, ty: Type, value: str) -> list[str]:
        """Blood statements for the bridge that report each Python object in a struct or enum."""
        return [
            "let found: Vec<u64> = []",
            f"let walked = {user(self._scanner(plain(ty)))}({value}, mut found)",
            "Py.found(tf, found, walked)",
        ]

    def _scanner(self, ty: Type, caller: str = "") -> str:
        """Add a scanner to `ty`'s package and return its name as called from `caller`. The scanner
        appends each held Python object's id to a list and returns how many elements it walked."""
        definition = self.catalog.known(ty.name)
        namespace = definition.namespace
        home = self.additions.home(ty.name, namespace, ty)
        if home is None:
            package = namespace.partition(".")[0]
            why = ""
            if package in self.additions.packages:
                missing = self.additions.missing(package, ty)
                why = f", because `{package}` doesn't depend on `{'` and `'.join(missing)}`"
            raise Unsupported(f"Python objects can't be found in the fields of a `{ty}`{why}")

        def short(part: Type) -> Type:
            # Blood only accepts the full name of a private type in the file that declares it.
            if part.name.startswith(f"{namespace}."):
                if self.catalog.known(part.name).namespace == namespace:
                    return replace(part, name=part.name.removeprefix(f"{namespace}."))
            return part

        def write(name: str) -> str:
            access = "priv" if definition.private else "pub"
            head = f"{access} fn {name}(tf_x: {raw_type(ty.map(short))}, mut tf_found: Vec<u64>)"
            body = ["let tf_walked: u64 = 0", *self._scan_cases(ty, "tf_x", namespace), "tf_walked"]
            return "\n".join([f"{head} -> u64 {{", *indent(body), "}"])

        name = self.additions.function(home, ("scan", str(ty)), write)
        return name if namespace == caller else f"{raw_path(namespace)}.{name}"

    def _scan(
        self, ty: Type, value: str, namespace: str, around: tuple[Type, ...]
    ) -> Iterator[str]:
        """Statements in a scanner that walk `value` (of type `ty`) for Python objects."""
        ty, e = plain(ty), f"tf_{len(around)}"
        if not self.keeps(ty):
            return

        def walk(opening: str, part: Type) -> Iterator[str]:
            if self.keeps(part):
                opening = opening.format(e=e, v=value)
                if ty.name not in ("Option", "[;]", "std.Box"):
                    yield f"tf_walked += {value}.len()"
                yield opening
                yield from indent(self._scan(part, e, namespace, (*around, ty)))
                yield "})" if opening.endswith("=> ") else "}" * (opening.count(" {") or 1)

        if ty.name == KEPT:
            yield f"tf_found.push({value}.id())"
        elif ty.name in _WALKED:
            yield from walk(_WALKED[ty.name], ty.args[0])
        elif ty.name in _PAIRS:
            for opening, part in zip(_PAIRS[ty.name], ty.args, strict=True):
                yield from walk(opening, part)
        elif ty.name == "()":
            for i, part in enumerate(ty.args):
                yield from self._scan(part, f"{value}.{i}", namespace, (*around, ty))
        elif self._is_elsewhere(ty) and ty not in around:
            yield from self._scan_cases(ty, value, namespace, around)
        else:
            yield f"tf_walked += {self._scanner(ty, namespace)}({value}, mut tf_found)"

    def _is_elsewhere(self, ty: Type) -> bool:
        """Whether `ty` has only public fields and can't get a scanner in its package, so the
        caller can scan its fields inline."""
        definition = self.catalog.known(ty.name)
        private = any(f.private for case in definition.cases for f in case.fields)
        return not private and not self.additions.home(ty.name, definition.namespace, ty)

    def _scan_cases(
        self, ty: Type, value: str, namespace: str, around: tuple[Type, ...] = ()
    ) -> Iterator[str]:
        """Statements that go through the fields of a struct or enum."""
        e, inside = f"tf_{len(around)}", (*around, ty)
        if not (cases := self.cases(ty))[0].name:
            for field in cases[0].fields:
                yield from self._scan(field.type, f"{value}.{raw(field.name)}", namespace, inside)
            return
        yield f"match {value} {{"
        for case in cases:
            found = [
                line
                for i, field in enumerate(case.fields)
                for line in self._scan(field.type, f"{e}_{i}", namespace, inside)
            ]
            yield f"    .{raw(case.name)}{_pattern(case, f'{e}_')} => {{"
            yield from indent(found, 2)
            yield "    },"
        yield "}"

    def _recursive(self, ty: Type) -> bool:
        """Whether a value of this type can contain another one."""
        seen: set[str] = set()

        def reaches(part: Type) -> bool:
            part = plain(part)
            if any(reaches(arg) for arg in part.args):
                return True
            if self.kind(part) not in ("record", "union", "either") or str(part) in seen:
                return part == ty and str(part) in seen
            seen.add(str(part))
            return any(reaches(f.type) for c in self.cases(part) for f in c.fields)

        return reaches(ty)

    # What can cross.

    def check_out(self, ty: Type, borrowed: bool = False, depth: int = 0) -> None:
        """Raise `Unsupported` unless a `ty` can cross from Blood to Python."""
        borrowed |= ty.name in ("view", "[]")
        whole, ty = ty, plain(ty)
        kind = self.kind(ty)
        if depth > MAX_NESTING:
            raise Unsupported(f"`{whole}` nests too deeply")
        match kind:
            case "" | "closure":
                raise Unsupported(f"a `{whole}` can't cross to Python")
            case "python":
                self._need_python()
            case "view" | "array" | "fixed":
                self._check_element(ty)
            case "list" | "option" | "tuple" | "map" | "set" | "box":
                for arg in ty.args:
                    self.check_out(arg, borrowed, depth + 1)
                if kind in ("map", "set"):
                    self._check_key(ty.args[0])
            case "object":
                definition = self.catalog.definition(ty.name)
                if borrowed and (definition is None or definition.linear):
                    raise Unsupported(f"it lends out a `{ty}`, which can't be copied")
                self.register(ty)
                if ty.args:
                    self._make(ty)
            case "either":
                self.forms(ty)
                self._each_field(ty, "out", lambda field: self.check_out(field, borrowed))
            case "record" | "union" | "enum":
                self._each_field(ty, "out", lambda field: self.check_out(field, borrowed))
                self.register(ty)

    def check_in(self, ty: Type) -> None:
        """Raise `Unsupported` unless a `ty` can cross from Python to Blood by value."""
        kind = self.kind(ty)
        match kind:
            case "" | "closure":
                raise Unsupported(f"Python can't pass a `{ty}`")
            case "view":
                raise Unsupported(f"a `{ty}` can be a parameter, but not part of another value")
            case "object":
                definition = self.catalog.definition(ty.name)
                if definition is None or definition.linear:
                    raise Unsupported(f"a `{ty}` can't be copied out of another value")
                self.register(ty)
            case "python":
                self._need_python()
            case "array" | "fixed":
                self._check_element(ty)
            case "list" if ty.name == "[]":
                raise Unsupported(f"a `{ty}` can be a parameter, but not part of another value")
            case "list" | "option" | "tuple" | "map" | "set" | "box":
                for arg in ty.args:
                    self.check_in(arg)
            case "either":
                self.forms(ty)
                self._each_field(ty, "in", self.check_in)
            case "record" | "union" | "enum":
                definition = self.catalog.definition(ty.name)
                if definition is None or definition.linear:
                    raise Unsupported(f"a `{ty}` can't be constructed from Python")
                self._each_field(ty, "in", self.check_in)
                self.register(ty)

    def forms(self, ty: Type) -> list[str]:
        """`Form` variants that distinguish each arm of an `either` enum, in order."""
        out = []
        for case in self.cases(ty):
            holds = plain(next((f.type for f in case.fields), UNIT))
            kind = self.kind(holds)
            if kind == "refined":
                holds = self.catalog.known(holds.name).base or holds
            if not case.fields:
                form = ".None"
            elif len(case.fields) > 1 or any(f.private for f in case.fields):
                raise LookError(f"{ty}: a variant can only have one field, which must be public")
            elif holds.name in SCALARS:
                form = ".Bool" if holds.name == "bool" else ".Int"
                if holds.name in FLOATS:
                    form = ".Float"
            elif kind == "bigint":
                form = ".Int"
            elif kind == "parts":
                form = f".Parts({PARTS[holds.name].number})"
            elif kind == "text":
                form = f".Text({self._text(holds)})"
            elif kind in ("record", "enum", "union", "object"):
                form = f".Class({self.register(holds).index})"
            else:
                form = _FORMS.get(kind, "")
            if not form or form in out:
                raise LookError(
                    f"{ty}: can't distinguish the variant with `{holds}` from the others in Python"
                )
            out.append(form)
        return out

    def _need_python(self) -> None:
        if not self.python:
            raise Unsupported("a function that uses `python.Object` needs `python.Python`")

    def _check_element(self, ty: Type) -> None:
        if ty.name == "[;]" and ty.args[0].name == "[;]":
            self._check_element(ty.args[0])
        elif not ty.args or not self.element(ty.args[0]):
            raise Unsupported(f"`{ty}` has an unsupported element type")

    def _check_key(self, ty: Type) -> None:
        if not self.hashable(ty):
            raise Unsupported(f"a `{ty}` isn't hashable in Python")

    def hashable(self, ty: Type) -> bool:
        """Whether values of a type are hashable in Python."""
        ty = plain(ty)
        kind = self.kind(ty)
        if kind in ("record", "union", "either"):
            return self.catalog.implements(ty.name, "Hash") and all(
                self.hashable(f.type) for case in self.cases(ty) for f in case.fields
            )
        if kind in ("option", "tuple"):
            return all(map(self.hashable, ty.args))
        return kind not in ("list", "fixed", "map", "set", "array", "view", "object")

    # Writing values to Python.

    def put(self, ty: Type, value: str, owned: bool = False, lender: str = "-1") -> str:
        """Blood expression producing a `Ref` for `value`, which may be moved if `owned` is true.
        `lender` is an expression for the index of the argument whose memory a returned array may
        borrow, or -1 to copy it."""
        copied = "to_owned" if ty.name == "view" else "clone"
        ty = plain(ty)
        moving = owned and self._can_move(ty)
        match self.kind(ty):
            case "scalar":
                return _put_scalar(ty.name, value)
            case "str":
                return f"put_str({value})"
            case "bytes":
                return f"put_bytes({value})"
            case "complex":
                wide = ".to_f64()" if self.element(ty) == "nd.Complex64" else ""
                return f"put_complex({value}.re{wide}, {value}.im{wide})"
            case "parts":
                parts = PARTS[ty.name]
                given = ", ".join(part.replace("{v}", value) for part in parts.take)
                return f"put_parts({parts.number}, [{given}])"
            case "moment":
                return f"put_moment({_is_date(ty)}, {value}.ns)"
            case "bigint":
                return f"put_big({value})"
            case "text":
                return f'put_text({self._text(ty)}, "${{{value}}}")'
            case "path":
                return f"put_path({value}.view_of())"
            case "python":
                return f"Ref {{ at: Py.held({value}.id()) }}"
            case "kept":
                return f"Ref {{ at: Py.kept_object({value}.id()) }}"
            case "fixed" if ty.args[0].name == "u8":
                return f"put_bytes({value})"
            case "object" if not moving:
                return f"{self._putter(ty, True)}(tf, {value}.{copied}())"
            case "view" | "array" if not moving:
                return f"{self._putter(ty, moving)}(tf, {lender}, {value})"
            case _:
                return f"{self._putter(ty, moving)}(tf, {'move ' if moving else ''}{value})"

    def _can_move(self, ty: Type) -> bool:
        """Whether `put` should move a `ty` value instead of borrowing it."""
        if ty.name == "std.VecDeque":
            return True
        return ty.name not in ("[]", *_STUCK) and (self.moves(ty) or self._gives(ty))

    def _helper(self, prefix: str, of: Type | str) -> tuple[str, bool]:
        """The name of a generated function, and whether it still has to be generated."""
        key = (prefix, str(of))
        new = key not in self._helpers
        name = self._helpers.setdefault(key, f"{prefix}_{len(self._helpers)}")
        return name, new

    def _putter(self, ty: Type, moving: bool) -> str:
        name, new = self._helper("take" if moving else "put", ty)
        if new:
            body = list(indent(self._put_body(ty, moving)))
            mode = "move " if moving else ""
            if self.kind(ty) in ("view", "array") and not moving:
                mode = "lender: i64, "
            needs = self.needs(ty)
            head = f"priv fn {name}(tf: u64, {mode}x: {raw_type(ty)}) -> Ref needs {{ {needs} }} {{"
            self._texts[name] = "\n".join([head, *body, "}"])
        return name

    def init(self, ty: Type, value: str) -> str:
        """Like `put`, but stores the constructed value into `self` inside `__init__`."""
        name, new = self._helper("init", ty)
        if new:
            scan = self.scan(ty, "x") if self.keeps(ty) else []
            index, room = self.register(ty).index, self.room(ty)
            body = indent([*scan, f"put_self(tf, {index}, {room}, move x)"])
            head = f"priv fn {name}(tf: u64, move x: {raw_type(ty)}) -> Ref needs {{ {NEEDS} }} {{"
            self._texts[name] = "\n".join([head, *body, "}"])
        return f"{name}(tf, move {value})"

    def _put_body(self, ty: Type, moving: bool) -> Iterator[str]:
        body = self._put_parts(ty, moving)
        if self.kind(ty) in ("record", "union", "either") and self._recursive(ty):
            yield "if !deeper(tf) { return Ref { at: 0 } }"
            *before, last = body
            yield from before
            yield f"let out = {last}"
            yield "Py.shallower(tf)"
            yield "out"
        else:
            yield from body

    def _put_parts(self, ty: Type, moving: bool) -> Iterator[str]:
        """Body statements for a helper that converts `x` into a Python `Ref`."""
        take, make = ("move ", "take") if moving else ("", "put")
        kind = self.kind(ty)

        def each(i: int = 0, take: str = take) -> str:
            """Closure that converts one element of a container. Each container uses a separate
            helper because Blood rejects some nested closures."""
            return f"{{ {take}e => {self.put(ty.args[i], 'e', bool(take))} }}"

        match kind:
            case "option":
                yield f"{make}_option({take}x, {each()})"
            case "list" if ty.name == "std.VecDeque":
                yield f"take_deque({'move x' if moving else 'x.clone()'}, {each(take='move ')})"
            case "list":
                yield f"{make}_list({take}x, {each()})"
            case "fixed":
                yield f"put_list(x[..], {each()})"
            case "map":
                kinds = {"Map": "map", "std.OrderedMap": "ordered", "std.BTreeMap": "btree"}
                yield f"{make}_{kinds[ty.name]}({take}x, {each(0)}, {each(1)})"
            case "set":
                yield f"{'put_set' if ty.name == 'Set' else 'put_btree_set'}(x, {each()})"
            case "view" | "array":
                yield from self._put_grid(ty, moving)
            case "refined":
                definition = self.catalog.definition(ty.name)
                assert definition and definition.base
                yield f"let base: {raw_type(definition.base)} = x"
                yield self.put(definition.base, "base")
            case "box":
                yield f"let own: {raw_type(ty.args[0])} = x.get()"
                yield self.put(ty.args[0], "own", True)
            case "tuple":
                parts = [f"x.{i}" for i in range(len(ty.args))]
                if moving:
                    parts = [f"v{i}" for i in range(len(ty.args))]
                    yield f"let ({', '.join(parts)}) = move x"
                yield f"let out = Items.tuple({len(ty.args)})"
                for part, arg in zip(parts, ty.args, strict=True):
                    yield f"out.add({self.put(arg, part, moving)})"
                yield "(move out).done()"
            case "object":
                if self.keeps(ty):
                    yield from self.scan(ty, "x")
                index, room = self.register(ty).index, self.room(ty)
                yield f"put_object(tf, {index}, {room}, move x)"
            case "enum":
                yield "let i: u64 = match x {"
                for i, case in enumerate(self.cases(ty)):
                    yield f"    .{raw(case.name)} => {i},"
                yield "}"
                yield f"put_member({self.register(ty).index}, i)"
            case "record":
                case, cls = self.cases(ty)[0], self.register(ty)
                if cls.is_tuple:
                    yield f"let kind = Py.maker(tf, {cls.index})"
                    yield f"let out = Items.tuple({len(case.fields)})"
                else:
                    yield f"let out = Record.new(tf, {cls.index})"
                if moving:
                    names = ", ".join(f"{raw(f.name)}: v{i}" for i, f in enumerate(case.fields))
                    yield f"let {raw_path(ty.name)} {{ {names} }} = move x"
                for i, field in enumerate(case.fields):
                    value = f"v{i}" if moving else f"x{member(field.name)}"
                    yield f"out.add({self.put(field.type, value, moving)})"
                done = "(move out).done()"
                yield f"named_tuple(kind, {done})" if cls.is_tuple else done
            case "either" if not self.cases(ty)[0].name:
                (field,) = self.cases(ty)[0].fields
                yield f"let {raw_path(ty.name)} {{ {raw(field.name)}: v0 }} = {take}x"
                yield self.put(field.type, "v0", moving)
            case "either":
                arms = [f"match {take}x {{"]
                for case in self.cases(ty):
                    value = (
                        self.put(case.fields[0].type, "v0", moving) if case.fields else "Ref.none()"
                    )
                    arms.append(f"    .{raw(case.name)}{_pattern(case)} => {value},")
                yield "\n".join([*arms, "}"])
            case "union":
                index = self.register(ty).index
                arms = [f"match {take}x {{"]
                for i, case in enumerate(self.cases(ty)):
                    arms.append(f"    .{raw(case.name)}{_pattern(case)} => {{")
                    arms.append(f"        let out = Record.new(tf, {index + 1 + i})")
                    for k, field in enumerate(case.fields):
                        arms.append(f"        out.add({self.put(field.type, f'v{k}', moving)})")
                    arms += ["        (move out).done()", "    },"]
                yield "\n".join([*arms, "}"])

    def _put_grid(self, ty: Type, moving: bool) -> Iterator[str]:
        """Writes an array to Python, moving its memory if it is large and `moving`."""
        item = plain(ty.args[0])
        element = ELEMENTS[self.element(item)]
        ndim = {**VIEWS, **ARRAYS}[ty.name]
        offset, shape, strides = _GRIDS[ndim]
        view = "v"
        if ty.name in ARRAYS:
            yield "let v = x.view()"
        else:
            view = "x"
            offset, shape, strides = (s.replace("v.", "x.") for s in (offset, shape, strides))
        if ndim:
            yield f"let l = {view}.layout()"
        code = [*ELEMENTS.values()].index(element)
        if moving:
            room = self.room(Type("Vec", (item,)))
            copy = "" if ndim else ".to_vec()"
            yield f"let n = {view}.len()"
            yield f"if n * std.mem.size_of<{raw_type(item)}>() >= {LARGE} {{"
            yield f"    let shape: Vec<u64> = {shape}{copy}"
            yield f"    let strides: Vec<i64> = {strides}{copy}"
            yield f"    let data = {self._grid('address', item)}({view}.data())"
            yield f"    let place = store({room}, (move x).into_vec())"
            yield f"    return put_owned(tf, {code}, {room}, place, data, n, shape, strides)"
            yield "}"
        lender = "-1" if moving else "lender"
        place = f"{view}.data(), {offset}, {shape}, {strides}"
        yield f"Ref {{ at: {self._grid('put', item)}(tf, {lender}, {code}, {place}) }}"

    def _grid(self, verb: str, item: Type) -> str:
        """The function that does `verb` for an array of `item`."""
        return f"Grid.{verb}_{ELEMENTS[item.name]}" if item.name in ELEMENTS else f"{verb}_slice"

    # Reading values from Python.

    def get(self, ty: Type, o: str) -> str:
        """A Blood expression that reads a `ty` from the object `o`, or fails with `Stop`."""
        kind = self.kind(ty)
        if kind in ("scalar", "str"):
            return f"get_{ty.name}(tf, {o})?"
        if kind == "bigint":
            return f"get_big(tf, {o})?"
        if kind == "moment":
            return f"{ty} {{ ns: get_moment(tf, {o}, {_is_date(ty)})? }}"
        return f"{self._getter(ty)}(tf, {o})?"

    def _getter(self, ty: Type) -> str:
        name, new = self._helper("get", ty)
        if new:
            body = list(indent(self._get_body(ty)))
            head = (
                f"priv fn {name}(tf: u64, o: u64) -> {raw_type(ty)} "
                f"needs {{ {self.needs(ty)} }} fails {{ Stop }} {{"
            )
            self._texts[name] = "\n".join([head, *body, "}"])
        return name

    def get_exact(self, ty: Type, o: str) -> str:
        """Like `get`, for an array that is written back, whose dtype has to match exactly."""
        name, new = self._helper("exact", ty)
        if new:
            body = list(indent(self._get_array(ty, exact=True)))
            head = (
                f"priv fn {name}(tf: u64, o: u64) -> {raw_type(ty)} "
                f"needs {{ {self.needs(ty)} }} fails {{ Stop }} {{"
            )
            self._texts[name] = "\n".join([head, *body, "}"])
        return f"{name}(tf, {o})?"

    def _get_body(self, ty: Type) -> Iterator[str]:
        match self.kind(ty):
            case "bytes" if ty.name != "Vec":
                yield f"std.bytes.Bytes.from_vec({self.get(Type('Vec', (Type('u8'),)), 'o')})"
            case "bytes" | "array":
                yield from self._get_array(ty)
            case "list" if self.element_of(ty):
                yield from self._get_array(ty)
            case "complex":
                yield "let (re, im) = get_complex(tf, o)?"
                part = "{}.to_f32()" if self.element(ty) == "nd.Complex64" else "{}"
                yield f"{raw_path(ty.name)} {{ re: {part.format('re')}, im: {part.format('im')} }}"
            case "fixed":
                inner = ty.args[0]
                if inner.name == "[;]":
                    yield "let given = get_items(tf, o)?"
                    yield "defer (move given).drop()"
                    item = self.get(inner, "given.item(i)")
                else:
                    yield f"let given = {self.get(Type('Vec', (inner,)), 'o')}"
                    item = "given[i]"
                yield f"check_length(tf, given.len(), {ty.source})?"
                yield f"let out: {raw_type(ty)} = {self._zero(ty)}"
                yield f"for i in 0..{ty.source} {{ out[i] = {item} }}"
                yield "out"
            case "parts":
                parts = PARTS[ty.name]
                count = len(parts.take)
                yield f"let p: [i64; {count}] = [0; {count}]"
                yield f"get_parts(tf, o, {parts.number}, mut p)?"
                yield parts.make
            case "text":
                parse = f"{raw_type(ty)}.parse(get_text(tf, o, {self._text(ty)})?)"
                item = self.catalog.items.get(f"{ty}.parse")
                if item and " fails " not in item["sig"]:
                    yield parse
                    return
                yield f"try {{ {parse}? }} catch {{"
                yield "    Stop { .. } => { fail Stop {} }"
                yield f"    _ => {{ fail unreadable(tf, o, {self._text(ty)}) }}"
                yield "}"
            case "path":
                yield "std.path.OsPath.from_bytes(get_path(tf, o)?)"
            case "python":
                yield "python.Object.from_id(Py.hold(o))"
            case "kept":
                yield "python.Kept.from_id(Py.keep_object(tf, o))"
            case "option":
                value = self.get(ty.args[0], "o")
                yield f"if o == Py.known(NONE) {{ .None }} else {{ .Some({value}) }}"
            case "tuple":
                yield f"let items = get_tuple(tf, o, {len(ty.args)})?"
                yield "defer (move items).drop()"
                for i, arg in enumerate(ty.args):
                    yield f"let v{i} = {self.get(arg, f'items.item({i})')}"
                yield f"({', '.join(f'move v{i}' for i in range(len(ty.args)))})"
            case "object":
                yield "let page: u64 = 0"
                yield "let at: u64 = 0"
                index, room = self.register(ty).index, self.room(ty)
                yield f"borrow_object(tf, o, {index}, {room}, mut page, mut at)?"
                yield f"let copy = with_ref(page, at, {{ x: {raw_type(ty)} => x.clone() }})"
                yield "Py.return_object(tf, o)"
                yield "copy"
            case "box":
                yield f"std.Box.new({self.get(ty.args[0], 'o')})"
            case "list":
                make, add = ("Vec", "push") if ty.name == "Vec" else (ty.name, "push_back")
                yield "let items = get_items(tf, o)?"
                yield "defer (move items).drop()"
                yield f"let out: {raw_type(ty)} = {make}.with_capacity(items.len())"
                yield "for i in 0..items.len() {"
                yield f"    out.{add}({self.get(ty.args[0], 'items.item(i)')})"
                yield "}"
                yield "out"
            case "set":
                yield "let items = get_members(tf, o)?"
                yield "defer (move items).drop()"
                yield f"let out: {raw_type(ty)} = {ty.name}.new()"
                yield "for i in 0..items.len() {"
                yield f"    let _ = out.insert({self.get(ty.args[0], 'items.item(i)')})"
                yield "}"
                yield "out"
            case "map":
                yield "let items = get_pairs(tf, o)?"
                yield "defer (move items).drop()"
                yield f"let out: {raw_type(ty)} = {ty.name}.new()"
                yield "for i in 0..items.len() {"
                yield f"    let k = {self.get(ty.args[0], 'Py.tuple_at(items.item(i), 0)')}"
                yield f"    let v = {self.get(ty.args[1], 'Py.tuple_at(items.item(i), 1)')}"
                yield "    out.insert(move k, move v)"
                yield "}"
                yield "out"
            case "refined":
                definition = self.catalog.definition(ty.name)
                assert definition and definition.base
                yield f"let base = {self.get(definition.base, 'o')}"
                yield f"let .Some(x) = {raw_type(ty)}.check(base) else {{"
                yield f"    fail broken_rule(tf, {blood_string(definition.rule)})"
                yield "}"
                yield "x"
            case "enum":
                yield f"match get_member(tf, o, {self.register(ty).index})? {{"
                for i, case in enumerate(self.cases(ty)):
                    yield f"    {i} => .{raw(case.name)},"
                yield "    _ => { fail Stop {} },"
                yield "}"
            case "record":
                case = self.cases(ty)[0]
                yield from self._get_fields(ty, case, self.register(ty).index)
                values = ", ".join(f"{raw(f.name)}: move v{i}" for i, f in enumerate(case.fields))
                name = raw_path(ty.name)
                yield f"{name} {{ {values} }}" if values else f"{name} {{}}"
            case "either" if not self.cases(ty)[0].name:
                case = self.cases(ty)[0]
                yield f"let v0 = {self.get(case.fields[0].type, 'o')}"
                yield f"{raw_path(ty.name)}{_construction(case)}"
            case "either":
                yield f"match which(tf, o, [{', '.join(self.forms(ty))}])? {{"
                for i, case in enumerate(self.cases(ty)):
                    value = _construction(case)
                    if case.fields:
                        yield f"    {i} => {{"
                        yield f"        let v0 = {self.get(case.fields[0].type, 'o')}"
                        yield f"        let made: {raw_type(ty)} = .{raw(case.name)}{value}"
                        yield "        made"
                        yield "    }"
                    else:
                        yield f"    {i} => {{ .{raw(case.name)} }}"
                yield "    _ => { fail Stop {} }"
                yield "}"
            case "union":
                index = self.register(ty).index
                yield f"match get_variant(tf, o, {index}, {len(self.cases(ty))})? {{"
                for i, case in enumerate(self.cases(ty)):
                    yield f"    {i} => {{"
                    yield from indent(self._get_fields(ty, case, index + 1 + i), 2)
                    made = f".{raw(case.name)}{_construction(case)}"
                    yield f"        let made: {raw_type(ty)} = {made}"
                    yield "        made"
                    yield "    }"
                yield "    _ => { fail Stop {} }"
                yield "}"

    def _get_fields(self, ty: Type, case: Case, index: int) -> Iterator[str]:
        """Reads the fields of a record or variant into `v0`, `v1` and so on."""
        guard = self._recursive(ty)
        if guard:
            yield "if !deeper(tf) { fail Stop {} }"
        if case.fields:
            yield f"let fields = get_fields(tf, o, {index})?"
            yield "defer (move fields).drop()"
        for i, field in enumerate(case.fields):
            yield f"let v{i} = {self.get(field.type, f'fields.item({i})')}"
        if guard:
            yield "Py.shallower(tf)"

    def _get_array(self, ty: Type, exact: bool = False) -> Iterator[str]:
        """Copies the elements of an array, or of anything that NumPy can convert to one."""
        element = ty.args[0]
        code = list(ELEMENTS).index(self.element(element))
        ndim = ARRAYS.get(ty.name, 1)
        exactly = "true" if exact else "false"
        room = "room" if ndim == 0 else "shape"
        yield f"let {room}: [u64; {ndim}] = [{', '.join('0' * ndim)}]"
        yield f"let from = some(Py.lend(tf, o, {code}, {exactly}, mut {room}))?"
        if ndim == 0:
            yield "let shape = shape_at(from)"
        filled = f"Vec.filled(count_of(shape), {self._zero(element)})"
        yield f"let out: Vec<{raw_type(element)}> = {filled}"
        yield f"if !{self._grid('copy', element)}(from, 1, mut out) {{ fail Stop {{}} }}"
        match ty.name:
            case "nd.Array1":
                yield "nd.Array1.from_vec(move out)"
            case "nd.Array2":
                yield "nd.Array2.from_vec(shape[0], shape[1], move out)"
            case "nd.ArrayN":
                yield "nd.ArrayN.from_vec(move shape, move out)"
            case _:
                yield "out"

    def _zero(self, ty: Type) -> str:
        if ty.name == "[;]":
            return f"[{self._zero(ty.args[0])}; {ty.source}]"
        if ty.name in FLOATS:
            return "0.0"
        if ty.name == "bool":
            return "false"
        match self.kind(ty):
            case "complex":
                return f"{raw_path(ty.name)} {{ re: 0.0, im: 0.0 }}"
            case "moment":
                return f"{ty.name} {{ ns: 0 }}"
        return "0"

    # Choosing a version of a generic function.

    def classes_of(self, types: Iterable[Type]) -> list[int]:
        """Unique class-table indices for `types`, preserving order."""
        return [*dict.fromkeys(self.register(ty).index for ty in types)]

    def telling(
        self, types: Sequence[Type], around: tuple[Type, ...] = ()
    ) -> list[tuple[Type, ...]]:
        """Parts of each type in `types` that `weigh` can inspect to distinguish versions. `around`
        tracks enclosing types to stop recursion on cyclic definitions."""
        types = [plain(ty) for ty in types]
        first, kind = types[0], self.kind(types[0])
        if all(ty == first for ty in types):
            return [()] * len(types)
        if all(self.element(innermost(ty)) for ty in types):
            return [(innermost(ty),) for ty in types]
        if all(self.kind(ty) == "object" for ty in types):
            return [(ty,) for ty in types]
        inside: Iterable[Sequence[Type]] = ()
        if first in around or len({(ty.name, len(ty.args)) for ty in types}) > 1:
            pass
        elif kind in ("record", "union", "either"):
            cases = zip(*map(self.cases, types), strict=True)
            fields = (zip(*(case.fields for case in same), strict=True) for same in cases)
            inside = ([f.type for f in same] for same in chain(*fields))
        elif kind in ("option", "box", "tuple", "map", "list", "set", "fixed"):
            inside = zip(*(ty.args for ty in types), strict=True)
        parts = [self.telling(some, (*around, first)) for some in inside]
        return [tuple(chain(*(part[i] for part in parts))) for i in range(len(types))]

    def weigh(
        self,
        types: Sequence[Type],
        o: str,
        by: Type,
        linked: Mapping[str, int],
        changes: bool = False,
        depth: int = 0,
    ) -> list[str]:
        """Blood statements that update `Choice` `c` for Python value `o`, whose concrete type per
        version is in `types`. `by` is the uninstantiated parameter type, `linked` maps type
        parameters to numeric bit masks, and `changes` is true for `mut` parameters."""
        types, by = [plain(ty) for ty in types], plain(by)
        first = types[0]
        if len({*self.telling(types)}) == 1:
            return []
        numbers = [self.element(innermost(ty)) for ty in types]
        if all(numbers):
            codes = ", ".join(str([*ELEMENTS].index(name)) for name in numbers)
            i, name = next((i, name) for i, name in enumerate(linked) if name in by.names)
            see = "pin" if changes else "see"
            return [f"c.{see}(mut known[{i}], {o}, [{codes}], {i}, {linked[name]})"]
        kind, items = self.kind(first), f"items{depth}"
        if kind == "object":
            rooms = [self.room(ty) for ty in types]
            return [f"c.peek({o}, {self.classes_of(types)}, {rooms})"]
        if kind in ("record", "union", "either"):
            return [f"{self._weigher(types, by, linked)}(mut c, mut known, {o})"]
        item = f"{items}.item(i{depth})"
        each = {
            "option": [o],
            "box": [o],
            "tuple": [f"{items}.item({i})" for i in range(len(first.args))],
            "map": [f"Py.tuple_at({item}, {i})" for i in range(2)],
            **dict.fromkeys(("list", "set", "fixed"), [item]),
        }.get(kind)
        if each is None:
            return []
        inside = []
        # A type parameter can stand for the whole container, not just its element.
        inner = by.args if by.name == first.name else [by] * len(first.args)
        for e, one, *parts in zip(each, inner, *(ty.args for ty in types), strict=True):
            inside += self.weigh(parts, e, one, linked, depth=depth + 1)
        match kind:
            case _ if not inside:
                return []
            case "option":
                return [f"if {o} != Py.known(NONE) {{", *indent(inside), "}"]
            case "box":
                return inside
            case "tuple":
                return _weigh_items(depth, f"items_in({o})", len(first.args), inside)
            case "map":
                return _weigh_items(depth, f"pairs_in({o})", -1, inside)
        return _weigh_items(depth, f"items_in({o})", -1, inside)

    def _weigher(self, types: Sequence[Type], by: Type, linked: Mapping[str, int]) -> str:
        """Generates a helper that runs `weigh` over a struct's or enum's fields, and returns its
        name."""
        bits = {(i, name): linked[name] for i, name in enumerate(linked) if name in by.names}
        name, new = self._helper("weigh", f"{', '.join(map(str, types))} by {by} {bits}")
        if new:
            first, body = types[0], []
            kind, whole = self.kind(first), by.name != first.name
            opened = self.cases(first if whole else by)
            for i, (one, *cases) in enumerate(zip(opened, *map(self.cases, types), strict=True)):
                inside = []
                for k, (f, *fields) in enumerate(
                    zip(one.fields, *(case.fields for case in cases), strict=True)
                ):
                    e = "o" if kind == "either" else f"items0.item({k})"
                    of = by if whole else f.type
                    inside += self.weigh([f.type for f in fields], e, of, linked, depth=1)
                if inside and kind != "either":
                    cls = self.register(first).index + (1 + i if kind == "union" else 0)
                    inside = _weigh_items(0, f"fields_in(o, {cls})", len(cases[0].fields), inside)
                body += inside
            takes = "mut c: Choice, mut known: [Known], o: u64"
            head = f"priv fn {name}({takes}) needs {{ {LOOKS} }} {{"
            self._texts[name] = "\n".join([head, *indent(body), "}"])
        return name

    def helpers(self) -> list[str]:
        """The generated functions, to call after everything that uses them has been generated."""
        return list(self._texts.values())


def _nesting(ty: Type) -> int:
    return max((1 + _nesting(arg) for arg in ty.args), default=0)


def innermost(ty: Type) -> Type:
    """Returns the element type of an array, slice, `Vec` or nested fixed-size array, or `ty`
    itself."""
    if ty.name == "[;]":
        return innermost(ty.args[0])
    return plain(ty.args[0]) if ty.name in ("Vec", "[]", *VIEWS, *ARRAYS) else ty


def _weigh_items(depth: int, source: str, count: int, inside: list[str]) -> list[str]:
    """Emits code running `inside` over each item of `source`, or once when `count >= 0` matches
    its length."""
    items, i = f"items{depth}", f"i{depth}"
    head = f"if {items}.len() == {count} {{" if count >= 0 else f"for {i} in 0..{items}.len() {{"
    drop = f"(move {items}).drop()"
    return [f"let {items} = {source}", head, *indent(inside), "}", drop]


def _put_scalar(ty: str, value: str) -> str:
    if ty == "bool":
        return f"put_bool({value})"
    wide = "f64" if ty in FLOATS else "i64" if ty[0] == "i" else "u64"
    put = {"f64": "put_float", "i64": "put_int", "u64": "put_unsigned"}[wide]
    return f"{put}({value if ty == wide else f'{value}.to_{wide}()'})"


def _pattern(case: Case, prefix: str = "v") -> str:
    """Matches a variant's fields as `v0`, `v1` and so on."""
    if not case.fields:
        return ""
    if case.positional:
        return f"({', '.join(f'{prefix}{i}' for i in range(len(case.fields)))})"
    names = (f"{raw(f.name)}: {prefix}{i}" for i, f in enumerate(case.fields))
    return f" {{ {', '.join(names)} }}"


def _construction(case: Case) -> str:
    if not case.fields:
        return ""
    if case.positional:
        return f"({', '.join(f'move v{i}' for i in range(len(case.fields)))})"
    return f" {{ {', '.join(f'{raw(f.name)}: move v{i}' for i, f in enumerate(case.fields))} }}"


def blood_string(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$")
    escaped = escaped.replace("\n", "\\n")
    return f'"{escaped}"'


def indent(lines: Iterable[str], levels: int = 1) -> Iterator[str]:
    return ("    " * levels + line for text in lines for line in text.split("\n"))
