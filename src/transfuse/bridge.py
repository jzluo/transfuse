"""Generate the code that joins a Blood package to Python.

`Bridge` reads a package's public items and turns each usable function, method, and property into
a `Binding`, and each constant into a `Constant`. In the generated code, Python calls a binding's
`entry_` (or `getter_`/`setter_`) function, which delegates to `enter_` to match arguments and
call the `@export` `call_` function that converts them and invokes the package function. `lane`
produces the `enter_` and `call_` code for one parameter; `runtime/` holds the shared runtime.
"""

from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from types import MappingProxyType

from .additions import Additions
from .catalog import INTS, SCALARS, Catalog
from .crossing import (
    ARRAYS,
    ELEMENTS,
    HOST_ERRORS,
    MAX_VERSIONS,
    RAW,
    USER,
    VIEWS,
    Class,
    Crossing,
    Unsupported,
    blood_string,
    error_field,
    field_name,
    indent,
    innermost,
    is_layout,
    member,
    plain,
    python_name,
    user,
)
from .look import Look, LookError
from .services import (
    HOST_SERVICES,
    LOG,
    PROVIDED,
    PYTHON,
    SERVICE,
    TASKS,
    Services,
    default_layers,
    service_of,
)
from .signature import (
    KEYWORDS,
    UNIT,
    Case,
    Field,
    Function,
    Param,
    Type,
    parse_constant,
    parse_function,
    raw,
    raw_path,
    raw_type,
)
from .versions import (
    MADE,
    Choice,
    Goal,
    TooManyVersions,
    deciders,
    default,
    find_versions,
    is_usual,
    numbers,
    size,
)

NO_IMPL = "trait_impl:"
"""Prefix in Blood compiler rejections when a type doesn't implement a trait bound."""
_ARITHMETIC = "add and divmod floordiv lshift matmul mod mul or pow rshift sub truediv xor"
OPERATORS = {f"__{prefix}{name}__" for prefix in ("", "r", "i") for name in _ARITHMETIC.split()} | {
    f"__{name}__" for name in ("eq", "ne", "lt", "le", "gt", "ge")
}
MAX_PARAMETERS = 64
_OWNERS = {
    "[]": ("Vec", ".to_vec()", ".view_of()"),
    **{f"nd.View{n}": (f"nd.Array{n}", ".to_array()", ".view()") for n in (1, 2, "N")},
}
"""For each type that borrows its elements, the type that owns them, and the calls that turn one
into the other and back."""


@dataclass(frozen=True)
class Rule:
    """A Blood function that checks a `requires` clause."""

    path: str
    params: tuple[int, ...]
    """Indices of the checked function's parameters that this rule takes."""
    generics: tuple[int, ...]
    """Indices of the checked function's type parameters that this rule also takes."""


@dataclass(frozen=True)
class Binding:
    """Something Python can call, and the Blood function that it runs."""

    function: Function
    """The Blood function, with the full name of every type."""
    index: int
    namespace: str
    doc: str = ""
    kind: str = "function"
    """`function`, `method`, `static`, `class`, `init`, `getter` or `setter`."""
    owner: str = ""
    """The path of the class this belongs to."""
    expression: str = ""
    """A Blood expression to use instead of a call, with `{0}` for the first argument."""
    trait: str = ""
    """The path of the trait that the function is part of, if any."""
    versions: tuple[Binding, ...] = ()
    """For a generic function, one binding for each choice of concrete types."""
    types: tuple[Type, ...] = ()
    """Concrete type arguments for one version of a generic function."""
    infers: bool = False
    """Whether Blood must infer type arguments because one of `types` is private."""
    look: Look | None = None
    """The `@python` line in its doc comment, if there is one."""
    order: tuple[int, ...] = ()
    """The index in Blood of each parameter that `look` names. Keyword-only parameters can have a
    different order there."""
    rule: Rule | None = None
    """What to check before the call."""
    bounds: tuple[tuple[Type, Type], ...] = ()
    """Extra `(owner, trait)` bounds for a generic function beyond those declared on its type
    parameters."""

    @property
    def source(self) -> str:
        """The path of the function, or of the trait that declares it."""
        return self.trait or f"{self.namespace}.{self.function.name}"

    @property
    def name(self) -> str:
        """The attribute's name in Python."""
        if self.look and self.kind != "init":
            return self.look.name
        name = self.function.name.rpartition(".")[2] if self.owner else self.function.name
        return "__init__" if self.kind == "init" else name

    @property
    def path(self) -> str:
        """Its name in Blood."""
        if self.trait:
            return f"{raw_path(self.trait)}.{raw(self.name)}"
        return f"{raw_path(self.namespace)}.{raw_path(self.function.name)}"

    @property
    def call(self) -> str:
        """The called function in Blood, with its type arguments, because Blood can't infer a type
        that is only in the result. They are left out if one is private, and for trait methods."""
        return user(self.path if self.trait else f"{self.path}{self.type_args}")

    @property
    def type_args(self) -> str:
        named = self.types and not self.infers
        return f"<{', '.join(map(raw_type, self.types))}>" if named else ""

    @property
    def bound(self) -> bool:
        """Whether Python passes `self`."""
        return self.kind in ("method", "init", "getter", "setter")

    @property
    def python_params(self) -> list[tuple[int, Param]]:
        """Parameters after `self` as seen from Python, each paired with its argument index."""
        params = self.function.params
        shown = [(self.place(k), p) for k, p in enumerate(params) if not is_layout(params, k)]
        if self.look:
            names = dict(zip(self.order, self.look.params, strict=True))
            shown = [(i, replace(p, name=names[at])) for at, (i, p) in enumerate(shown)]
        return [(i, p) for i, p in shown if i > 0 or not self.bound]

    @property
    def choices(self) -> list[Choice]:
        """Maps each type parameter to its concrete type, for each version."""
        names = [name for name, _ in self.function.generics]
        return [dict(zip(names, v.types, strict=True)) for v in self.versions]

    def arrange(self, params: list[str], first: str = "self") -> list[str]:
        """The parameters of a `def`, given the text of each one after `self`."""
        look = self.look
        whole = ([first] if self.bound else []) + params
        if look is None:
            return whole
        # A constructor's look doesn't include `self`, but `whole` does.
        ahead = int(self.kind == "init")
        out = whole[:ahead]
        for k, i in enumerate(self.order):
            if k == look.named and look.rest < 0 and k != look.extra:
                out.append("*")
            stars = "*" if k == look.rest else "**" if k == look.extra else ""
            out.append(stars + whole[ahead + i])
            if k == look.positional - 1:
                out.append("/")
        return out

    def place(self, k: int) -> int:
        """The index of the Python argument for parameter `k`. A layout shares its slice's index."""
        params = self.function.params
        hidden = sum(is_layout(params, i) for i in range(k + 1))
        return k - hidden + (self.kind == "init")


@dataclass(frozen=True)
class Constant:
    path: str
    type: Type
    value: int
    owner: Class | None = None
    """The class it belongs to, or None if it belongs to the module."""


_LEASES = {"": "READ", "mut": "CHANGE", "move": "CONSUME"}
"""Runtime lease mode for each Blood parameter mode."""

_TARGETS = {"list": "a list", "map": "a dict", "set": "a set"}
"""The mutable Python types that a `mut` argument is written back to, by kind."""


@dataclass
class Lane:
    """Code fragments for passing one parameter from Python to a Blood function."""

    argument: str
    """The Blood expression that is passed to the function."""
    wanted: str = ""
    """A `Wanted` entry, if the parameter lends memory directly to Blood."""
    passed: list[str] = field(default_factory=list)
    """Arguments passed to the `@export` matching `params` (slices split into ptr and len)."""
    params: list[str] = field(default_factory=list)
    before: list[str] = field(default_factory=list)
    """Blood statements run before the call, while the GIL is held."""
    taking: list[str] = field(default_factory=list)
    """Infallible statements run after all `before` checks, so moved objects aren't emptied if a
    later argument fails conversion."""
    within: str = ""
    """The start of a call that takes the rest of the wrapper as a closure."""
    after: list[str] = field(default_factory=list)
    """Blood statements run after the call (with the GIL held); fallible ones update `ok`."""
    undo: str = ""
    """A Blood statement that returns `{}` to its owner if the function isn't called."""
    provides: list[str] = field(default_factory=list)
    """The layers that a service parameter provides. It isn't passed to the function itself."""


class Bridge:
    def __init__(
        self,
        package: str,
        module: str,
        docs: dict[str, str],
        catalog: Catalog,
        excluded: Mapping[str, str] = MappingProxyType({}),
        simple: Collection[str] = (),
        numpy: bool = False,
        packages: Mapping[str, Collection[str]] = MappingProxyType({}),
    ):
        self.package = package
        self.module = module
        self.docs = docs
        """The doc comment of each namespace."""
        self.catalog = catalog
        self.additions = Additions(catalog, packages)
        self.crossing = Crossing(catalog, package, self.additions)
        self.services = Services(catalog, self.crossing)
        self.simple = simple
        """Functions bridged without broadcasting because Blood rejected the broadcast code."""
        self.numpy = numpy
        """Whether type stubs can mention NumPy."""
        self.skipped: dict[str, str] = dict(excluded)
        """What isn't available in Python, by its name inside the package, and why."""
        self.bindings: list[Binding] = []
        self.constants: list[Constant] = []
        self.values: list[tuple[Type, str]] = []
        """Blood expressions that Python evaluates by index, with their types."""
        self.traits: dict[str, list[Class]] = {}
        """The classes that implement each trait."""
        self._callbacks: dict[str, tuple[str, str]] = {}
        self._left_out: dict[str, dict[str, str]] = {}
        """Skipped versions for each generic function, mapped to the reason each was excluded."""
        self._read()

    # Choosing what Python can use.

    def _read(self) -> None:
        self.catalog.load_all()
        for path, item in self.catalog.items.items():
            name = path.removeprefix(f"{self.package}.")
            own = path.startswith(f"{self.package}.")
            if not own or item["visibility"] != "pub" or name in self.skipped:
                continue
            look = self.catalog.look(path)
            if look and look.kind == "skip":
                continue
            try:
                if item["kind"] == "fn":
                    self._read_function(path, item)
                elif item["kind"] == "const":
                    self._read_constant(path, item)
            except Unsupported as reason:
                self.skipped[name] = str(reason)
        self._read_other_types()
        self._read_traits()
        self._settle()

    def _settle(self) -> None:
        """Adds field/trait members to classes and resolves versions of generic functions,
        repeating until no new classes or generic object types are discovered."""
        done: set[str] = set()
        reasons: dict[str, str] = {}
        before, now = (-1, -1), (0, 0)
        while before != now:
            before = now
            while left := [c for path, c in self.crossing.classes.items() if path not in done]:
                for cls in left:  # the fields can add more classes
                    self._read_class(cls)
                    done.add(cls.path)
            for error in self.crossing.errors.values():
                for case in error.definition.cases:
                    self.visible_fields(case)
            for i, binding in enumerate(self.bindings):
                if binding.function.generics:
                    versions, key = (), self.key(binding)
                    try:
                        versions = self._find_versions(binding)
                    except Unsupported as reason:
                        reasons[key] = str(reason)
                    self.bindings[i] = replace(binding, versions=versions)
            now = len(self.crossing.classes), len(self.crossing.made)
        found, self.bindings = self.bindings, []
        quiet = set()
        for binding in found:
            key, first = self.key(binding), len(self.bindings)
            from_trait = binding.expression and binding.bounds
            if from_trait:  # versions that lack a built-in trait aren't worth a mention
                quiet.add(key)
            if binding.function.generics and not binding.versions:
                self.skipped |= {} if from_trait else {key: reasons[key]}
                continue
            binding = replace(binding, rule=self._rule(binding))
            versions = tuple(
                replace(v, index=first + i, rule=binding.rule)
                for i, v in enumerate(binding.versions)
            )
            self.bindings += versions
            self.bindings.append(replace(binding, index=len(self.bindings), versions=versions))
        for key, left_out in self._left_out.items():
            others = {k: v for k, v in self.skipped.items() if k not in left_out}
            self.skipped = others | ({} if key in quiet or key in others else left_out)

    def _read_other_types(self) -> None:
        """Adds public data types that aren't used here, since another package's functions might."""
        for path, item in self.catalog.items.items():
            definition = (
                self.catalog.definition(path) if item["kind"] in ("struct", "enum") else None
            )
            if (
                definition is None
                or definition.generics
                or item["visibility"] != "pub"
                or not path.startswith(f"{self.package}.")
                or path in self.crossing.errors
                or self.crossing.kind(Type(path)) not in ("record", "enum", "union")
            ):
                continue
            self.crossing.python = False
            try:
                self.crossing.check_out(Type(path))
            except Unsupported:
                continue

    def _read_traits(self) -> None:
        """Adds trait functions to the classes that implement the traits."""
        for trait, owner in self.catalog.implementations(self.package):
            namespace = trait.rpartition(".")[0]
            try:
                cls = self.crossing.register(Type(owner))
            except Unsupported:
                continue
            generics = cls.definition.generics
            if generics and cls.kind != "object":
                continue
            this = Type(owner, tuple(map(Type, generics)))
            self.traits.setdefault(trait, []).append(cls)
            has = {b.name for b in self.bindings if b.owner == owner}
            for function, doc in self.catalog.traits[trait]:

                def full(ty: Type, namespace=namespace, this=this) -> Type:
                    ty = self.catalog.resolve(ty, namespace, ["Self"])
                    return ty.substitute({"Self": this})

                name = f"{owner.removeprefix(f'{cls.definition.namespace}.')}.{function.name}"
                if function.name in has or name in self.skipped or function.generics:
                    continue
                params = tuple(replace(p, type=full(p.type)) for p in function.params)
                function = replace(
                    function,
                    name=name,
                    params=params,
                    returns=full(function.returns),
                    fails=tuple(self.catalog.find(e, namespace) for e in function.fails),
                    generics=tuple((name, ()) for name in generics),
                )
                bound = bool(params) and plain(params[0].type).name == owner
                kind = "method" if bound else "static"
                bounds = ((this, Type(trait)),) if generics else ()
                binding = Binding(function, 0, cls.namespace, doc, kind, owner, "", trait)
                try:
                    self._bind(replace(binding, bounds=bounds))
                except Unsupported as reason:
                    self.skipped[name] = str(reason)

    def _read_function(self, path: str, item: dict) -> None:
        namespace = item["namespace"]
        # The signature has the full name, or only the last part if that needs an `r#`.
        name = path.removeprefix(f"{namespace}.")
        function = parse_function(item["sig"].replace(f"fn {path}", f"fn {name}", 1))
        owner_name, _, short = function.name.rpartition(".")
        generics = [name for name, _ in function.generics]

        def full(ty: Type) -> Type:
            return self.catalog.resolve(ty, namespace, generics)

        function = replace(
            function,
            params=tuple(replace(p, type=full(p.type)) for p in function.params),
            returns=full(function.returns),
            fails=tuple(self.catalog.find(name, namespace) for name in function.fails),
            needs=tuple(
                name if name in PROVIDED else self.catalog.service(name, namespace)
                for name in function.needs
            ),
        )
        needs = [
            need
            for service in function.needs
            if service in self.catalog.services
            for need in default_layers(self.catalog, service)[1]
        ]
        function = replace(
            function,
            params=(*function.params, *self.services.params(function)),
            needs=tuple(dict.fromkeys((*function.needs, *needs))),
        )
        kind, owner = "function", ""
        if owner_name:
            owner = f"{namespace}.{owner_name}"
            cls = self.crossing.register(Type(owner))
            is_method = bool(function.params) and plain(function.params[0].type).name == owner
            kind = "method" if is_method else "static"
            look = self.catalog.look(path)
            if short == "new" and cls.kind == "object" and _makes(look):
                if plain(function.returns).name != owner or is_method:
                    raise Unsupported("a constructor has to return its own type")
                kind = "init"
        binding = Binding(function, 0, namespace, self.catalog.doc(path), kind, owner)
        self._bind(self._dress(binding, path))

    def _dress(self, binding: Binding, path: str) -> Binding:
        """Applies the `@python` line in a function's doc comment to its binding."""
        look, function = self.catalog.look(path), binding.function
        if look is None:
            return self._look_with_services(binding)
        kind = binding.kind

        source = look.source

        def wrong(why: str) -> LookError:
            return LookError(f"{path}: `@python {source}`: {why}")

        if look.kind != "def":
            raise wrong("a function needs a `def`")
        if look.role in ("classmethod", "staticmethod"):
            if kind != "static":
                raise wrong(f"`@{look.role}` is for a `T.name` that doesn't take a `T` first")
            if look.role == "classmethod":
                kind, look = "class", look.without_first()
        elif look.role:
            if kind != "method":
                raise wrong("a property takes its object first")
            kind = "getter" if look.role == "property" else "setter"
        elif kind == "init" and look.name == "__init__":
            look = look.without_first()
        shown = [p for k, p in enumerate(function.params) if not is_layout(function.params, k)]
        if len(look.params) != len(shown):
            s = "" if len(shown) == 1 else "s"
            raise wrong(f"the function has {len(shown)} parameter{s}, not {len(look.params)}")
        order = tuple(range(len(shown)))
        if sorted(look.params) == sorted(names := [p.name for p in shown]):
            order = tuple(map(names.index, look.params))
            if order[: look.named] != tuple(range(look.named)):
                raise wrong("positional parameters must have the same order as in Blood")
        if kind in ("getter", "setter") and len(shown) != (1 if kind == "getter" else 2):
            raise wrong(f"a {look.role} can't have {len(shown)} parameters")
        for at, wanted, name in ((look.rest, "list", "Vec"), (look.extra, "map", "Map")):
            if at >= 0 and self.crossing.kind(plain(shown[order[at]].type)) != wanted:
                raise wrong(f"`{look.params[at]}` must have the type `{name}`")
        return replace(binding, kind=kind, look=look, order=order)

    def _look_with_services(self, binding: Binding) -> Binding:
        """Makes the parameters for services keyword-only."""
        params = binding.function.params
        names = [p.name for k, p in enumerate(params) if not is_layout(params, k)]
        extra = sum(p.type.name == SERVICE for p in params)
        if not extra:
            return binding
        look = Look("", "def", binding.name, tuple(names), 0, len(names) - extra)
        return replace(binding, look=look, order=tuple(range(len(names))))

    def _bind(self, binding: Binding) -> None:
        """Records a binding, checking it now unless its versions depend on discovered object
        types. `_settle` attaches the concrete versions of generic bindings."""
        if not binding.function.generics:
            self._check(binding)
        elif not self._objects(binding):
            self._find_versions(binding)  # raises if there are none
        self.bindings.append(binding)

    def _objects(self, binding: Binding) -> list[Type]:
        """Blood-backed object types that appear in `binding`'s parameters and use its type
        parameters."""
        names = {name for name, _ in binding.function.generics}
        params = (p.type for p in binding.function.params)
        objects = [ty for param in params for ty in self.crossing.objects_in(param)]
        return [ty for ty in objects if ty.names & names]

    def _find_versions(self, binding: Binding) -> tuple[Binding, ...]:
        """The versions of a generic function that can cross to Python."""
        function, made = binding.function, self.crossing.made
        objects = self._objects(binding)
        for ty in objects:
            if all(ty.name != other.name for other in made):
                raise Unsupported(f"nothing here gives Python a `{ty.name}`")
        generics = self.catalog.bounds(function.generics, binding.namespace)
        goals = [Goal(ty, MADE) for ty in objects] + [Goal(*bound) for bound in binding.bounds]
        try:
            choices = find_versions(self.catalog, generics, goals, made, MAX_VERSIONS)
        except TooManyVersions:
            raise Unsupported(f"it has more than {MAX_VERSIONS} versions") from None
        if choices is None:
            raise Unsupported("it is generic, without the bound `nd.Real` or `nd.Scalar`")
        found: list[tuple[Choice, Binding]] = []
        left_out: dict[str, str] = {}
        refused: list[tuple[Binding, str]] = []
        for choice in choices:
            params = tuple(replace(p, type=p.type.substitute(choice)) for p in function.params)
            returns = function.returns.substitute(choice)
            version = replace(function, params=params, returns=returns, generics=())
            types = tuple(choice.values())
            infers = any(map(self.catalog.is_private, types))
            version = replace(binding, function=version, types=types, infers=infers, versions=())
            key = self.key(version)
            why = self.skipped.get(key, "")
            try:
                if not why:
                    self._check(version)
            except Unsupported as reason:
                why = str(reason)
            if why:
                left_out[key] = why
                refused += [(version, why)] if NO_IMPL not in why else []
                continue
            found.append((choice, version))
        self._left_out[self.key(binding)] = left_out
        if not found:
            raise Unsupported(
                next(iter(left_out.values()), "no supported type satisfies its bounds")
            )
        wanted = [[p.type for p in version.function.params] for _, version in found]
        telling = map(self.crossing.telling, zip(*wanted, strict=True))
        alike: dict[tuple[tuple[Type, ...], ...], list[tuple[Choice, Binding]]] = {}
        for one, *told in zip(found, *telling, strict=True):
            alike.setdefault(tuple(told), []).append(one)
        versions = [self._default_of(function, some) for some in alike.values()]
        # If a version is missing, calls meant for it could silently convert to another version.
        others = [self._given_objects(version) for version in versions]
        for version, why in refused:
            if self._given_objects(version) in others:
                raise Unsupported(why)
        return tuple(versions)

    def _default_of(self, function: Function, found: list[tuple[Choice, Binding]]) -> Binding:
        """Picks one of several versions that take the same arguments. This is the default version
        if only callbacks use the type parameters that differ. Raises `Unsupported` otherwise."""
        names = [name for name in found[0][0] if len({choice[name] for choice, _ in found}) > 1]
        used = [name for param in function.params for name in _open_names(param.type)]
        called = {name for param in function.params for name in param.type.names}.difference(used)
        unknown = [name for name in names if name in used or called.isdisjoint(names)]
        if unknown:
            raise Unsupported(f"its type parameter `{unknown[0]}` can't be inferred")
        choices = [choice for choice, _ in found]
        usual = default(self.catalog, choices, numbers(self.catalog, function.generics, choices))
        return next(version for choice, version in found if choice is usual)

    def _given_objects(self, version: Binding) -> list[Type]:
        """Required Blood-backed object types for this version (objects are never converted across
        versions)."""
        params = (p.type for p in version.function.params if not p.default)
        return [ty for param in params for ty in self.crossing.objects_in(param, always=True)]

    def numbers(self, binding: Binding) -> list[str]:
        """Type parameters that resolve to an array element type in every version."""
        return numbers(self.catalog, binding.function.generics, binding.choices)

    def ranked(self, binding: Binding) -> list[Binding]:
        """The versions of a generic function, from the smallest number types to the largest."""
        names = self.numbers(binding)
        sizes = [size(self.catalog, choice, names) for choice in binding.choices]
        pairs = zip(sizes, binding.versions, strict=True)
        return [version for _, version in sorted(pairs, key=lambda pair: pair[0])]

    def key(self, binding: Binding) -> str:
        """The name of a binding in `skipped`."""
        below = binding.namespace.removeprefix(self.package).removeprefix(".")
        name = ".".join(filter(None, [below, binding.function.name]))
        name += f"<{', '.join(map(str, binding.types))}>" if binding.types else ""
        return f"{name} (set)" if binding.kind == "setter" and binding.expression else name

    def using(self, block: str, blocks: list[str], seen: tuple[str, ...] = ()) -> list[Binding]:
        """The bindings that use a block of the generated code, directly or through other blocks."""
        found = re.search(r"\bfn (\w+)", block)
        name = found[1] if found else ""
        if m := re.fullmatch(
            r"(?:enter|entry|getter|setter|spread|pick|run|call|loop|each)_(\d+)", name
        ):
            return [b for b in self.bindings if b.index == int(m[1])]
        if m := re.fullmatch(r"drop_(\d+)", name):
            room = str(self.crossing.rooms[int(m[1])])
            return [
                b for b in self.bindings
                if b.owner == room or room in str(b.function.returns)
                or any(room in str(p.type) for p in b.function.params)
            ]  # fmt: skip
        seen = (*seen, block)
        users = [b for b in blocks if b not in seen and name and re.search(rf"\b{name}[(<]", b)]
        return [binding for user in users for binding in self.using(user, blocks, seen)]

    def _check(self, binding: Binding) -> None:
        """Raises `Unsupported` if a concrete binding can't cross to Python, and then restores
        `crossing.made`."""
        made = dict(self.crossing.made)
        try:
            self._check_types(binding.function)
        except Unsupported:
            self.crossing.made = made
            raise

    def _check_types(self, function: Function) -> None:
        self.crossing.python = PYTHON in function.needs
        if len(function.params) >= MAX_PARAMETERS:
            raise Unsupported(f"it has more than {MAX_PARAMETERS - 1} parameters")
        for i, param in enumerate(function.params):
            try:
                self._param_kind(function.params, i)
            except Unsupported as reason:
                mode = f"{param.mode} " if param.mode else ""
                raise Unsupported(
                    f"parameter `{mode}{param.name}: {param.type}`: {reason}"
                ) from None
        try:
            self.crossing.check_out(function.returns)
        except Unsupported as reason:
            raise Unsupported(f"result `{function.returns}`: {reason}") from None
        for service in function.needs:
            if service in self.catalog.services:
                self.services.check(service)
            elif service not in PROVIDED and service not in self.catalog.externs:
                raise Unsupported(f"it needs `{service}`, which only Blood code can provide")
        sealed = []
        for path in function.fails:
            sealed += [path] if self._is_sealed(path) else []
            if path != "python.Error":
                self.crossing.register_error(path)
            elif not self.crossing.python:
                raise Unsupported("a function that fails with `python.Error` needs `python.Python`")
        if len(sealed) > 1:
            raise Unsupported(
                f"`{sealed[0]}` and `{sealed[1]}` both have private fields, "
                "so Blood can't distinguish them here"
            )

    def _param_kind(self, params: tuple[Param, ...], i: int) -> str:
        """The kind of a parameter, for `lane`."""
        param, ty = params[i], plain(params[i].type)
        if ty.name == SERVICE:
            return "service"
        crossing = self.crossing
        kind = crossing.kind(ty)
        if ty.name in ("nd.Layout1", "nd.Layout2"):
            if not is_layout(params, i) or not crossing.element_of(plain(params[i - 1].type)):
                raise Unsupported("a layout must come right after the slice that it describes")
            return "layout"
        if param.mode == "mut":
            if ty.name == "[]" and crossing.element_of(ty):
                return "slice"
            if kind == "object":
                return kind
            frozen = kind == "record" and crossing.register(ty).is_frozen
            if kind not in ("list", "map", "set", "record", "array") or ty.name == "[]" or frozen:
                raise Unsupported("Python can't see a change to it; return the new value instead")
            crossing.check_in(ty)
            crossing.check_out(ty)
            return "value"
        if kind == "object":
            crossing.register(ty)
            return kind
        if kind in ("scalar", "str"):
            return kind
        if kind == "bytes" or (kind == "list" and crossing.element_of(ty)):
            return "slice"
        if kind in ("view", "array"):
            crossing.check_out(ty)
            return "view"
        if kind == "closure":
            *takes, gives = ty.args
            for arg in takes:
                crossing.check_out(arg, borrowed=arg.name != "move")
            crossing.check_in(gives)
            return kind
        # A `Vec<T>` can be passed as a `[T]` that is only read.
        crossing.check_in(_owned(ty))
        return "value"

    def _is_sealed(self, path: str) -> bool:
        """Whether other packages can't match on this type because it has private fields."""
        definition = self.catalog.definition(path)
        return path == "python.Error" or (
            definition is not None
            and definition.kind == "struct"
            and any(f.private for f in definition.cases[0].fields)
        )

    def _read_constant(self, path: str, item: dict) -> None:
        namespace = path.rpartition(".")[0]
        is_type = self.catalog.definition(namespace) is not None
        owner = self.crossing.register(Type(namespace)) if is_type else None
        if owner:
            namespace = namespace.rpartition(".")[0]
        ty = self.catalog.resolve(parse_constant(item["sig"]), namespace)
        self.crossing.python = False
        self.crossing.check_out(ty, borrowed=True)
        self.constants.append(Constant(path, ty, self.value(ty, user(raw_path(path))), owner))

    def value(self, ty: Type, expression: str) -> int:
        """The index in `values` of a Blood expression, which is added if needed."""
        if (ty, expression) not in self.values:
            self.values.append((ty, expression))
        return self.values.index((ty, expression))

    def _read_class(self, cls: Class) -> None:
        """Adds the methods and properties that a class gets from its fields and its traits."""
        names = cls.definition.generics
        if names and cls.kind != "object":
            return
        has = {b.name for b in self.bindings if b.owner == cls.path}
        ty = Type(cls.path, tuple(map(Type, names)))
        generics = tuple((name, ()) for name in names)

        def add(name: str, others: list[Param], returns: Type, expression: str, kind="method",
                trait: str = "") -> None:  # fmt: skip
            if name in has and kind == "method":
                return
            this = Param("self", ty, "mut" if kind == "setter" else "")
            owner = cls.path.removeprefix(f"{cls.definition.namespace}.")
            function = Function(f"{owner}.{name}", (this, *others), returns, generics=generics)
            binding = Binding(function, 0, cls.namespace, "", kind, cls.path, expression)
            if self.key(binding) in self.skipped:
                return
            try:
                self._bind(replace(binding, bounds=((ty, Type(trait)),) if trait and names else ()))
            except Unsupported:
                pass

        def implements(trait: str) -> bool:
            if names:
                return any(impl.owner.name == cls.path for impl in self.catalog.impls(trait))
            return self.catalog.implements(cls.path, trait)

        other = [Param("other", ty)]
        if cls.kind == "object":
            for f in cls.definition.cases[0].fields:
                if not f.private and field_name(f.name) in (f.name, python_name(f.name)):
                    add(f.name, [], Type("view", (f.type,)), f"{{0}}{member(f.name)}", "getter")
                    add(f.name, [Param("value", f.type, "move")], UNIT,
                        f"{{0}}{member(f.name)} = {{1}}", "setter")  # fmt: skip
            if implements("Eq"):
                add("__eq__", other, Type("bool"), "{0} == {1}", trait="Eq")
            if implements("Hash"):
                add("__hash__", [], Type("i64"), "std.Hash.hash({0}).to_i64()", trait="Hash")
        if cls.kind != "record" and implements("Ord"):
            for name, sign in (("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">=")):
                add(f"__{name}__", other, Type("bool"), f"{{0}} {sign} {{1}}", trait="Ord")
        if cls.kind != "enum" and implements("Show"):
            for name in ("__str__", "__repr__") if cls.kind == "object" else ("__str__",):
                add(name, [], Type("str"), '"${{{0}}}"', trait="Show")

    # Writing Blood code.

    def default(self, path: str, namespace: str, name: str, ty: Type, text: str) -> str:
        """Blood expression for the default value of parameter or field `name` on the item at
        `path`. Non-literal defaults run in a helper added to `path`'s package, returning the
        owning type in `_OWNERS` when `ty` borrows. Returns an empty string if a helper is needed
        but can't be added."""
        if literal(text):
            return user(text)
        home = self.additions.home(path, namespace, ty)
        if home is None:
            return ""
        returns, body = ty, [text]
        if ty.name in _OWNERS:
            owner, own, _ = _OWNERS[ty.name]
            returns = replace(ty, name=owner)
            body = [f"let tf_it: {raw_type(ty)} = {text}", f"tf_it{own}"]

        def write(function: str) -> str:
            return "\n".join([f"pub fn {function}() -> {raw_type(returns)} {{", *indent(body), "}"])

        function = self.additions.function(home, ("default", path, name, str(ty)), write)
        return user(f"{raw_path(namespace)}.{function}()")

    def _default(self, binding: Binding, param: Param) -> str:
        if not param.default:
            return ""
        namespace = binding.trait.rpartition(".")[0] or binding.namespace
        ty = plain(param.type)
        return self.default(binding.source, namespace, param.name, ty, param.default)

    def _rule(self, binding: Binding) -> Rule | None:
        """Add a helper function for `binding`'s `requires` clause, if it has one."""
        function = binding.function
        if not function.requires:
            return None
        home = self.additions.home(binding.source, binding.namespace)
        assert home  # only the package's own functions become bindings
        words = set(re.findall(r"\w+", function.requires))
        used = tuple(k for k, p in enumerate(function.params) if p.name in words)
        # Keep only type parameters used by the rule, since Blood can't infer unused ones.
        needed = words.union(*(function.params[k].type.names for k in used))
        for _ in function.generics:  # expand transitively through trait bounds
            bounds = [some for name, some in function.generics if name in needed]
            needed.update(*(trait.names for some in bounds for trait in some))
        kept = tuple(i for i, (name, _) in enumerate(function.generics) if name in needed)
        generics = ", ".join(
            f"{name}: {' + '.join(map(str, some))}" if some else name
            for name, some in (function.generics[i] for i in kept)
        )
        params = (function.params[k] for k in used)
        params = ", ".join(f"{raw(p.name)}: {raw_type(plain(p.type))}" for p in params)

        def write(name: str) -> str:
            head = f"pub fn {name}{f'<{generics}>' if generics else ''}({params}) -> bool {{"
            return "\n".join([head, *indent([function.requires]), "}"])

        name = self.additions.function(home, ("rule", binding.source), write)
        return Rule(f"{raw_path(binding.namespace)}.{name}", used, kept)

    def lane(self, binding: Binding, k: int, arrays: int) -> Lane:
        """Build the `Lane` for parameter `k`, given how many `Wanted` array slots precede it."""
        params = binding.function.params
        param, ty = params[k], plain(params[k].type)
        i = binding.place(k)
        name, given = f"a{i}", f"given[{i}]"
        kind = self._param_kind(params, k)
        moving = "move " if param.mode == "move" else ""
        default = self._default(binding, param)
        lane = Lane(f"{moving}v{i}")

        def choose(value: str, of: Type = ty) -> None:
            """Binds the parameter to the argument, or to its default if it was left out."""
            if default:
                lane.passed.append(f"{given} != 0")
                lane.params.append(f"{name}_given: bool")
                if of.name in _OWNERS and not literal(param.default):
                    owner, _, borrow = _OWNERS[of.name]
                    lane.before.append(  # an empty list if the default isn't needed
                        f"let d{i}: Vec<{raw_type(replace(of, name=owner))}> = "
                        f"if {name}_given {{ [] }} else {{ [{default}] }}"
                    )
                    other = f"d{i}[0]{borrow}"
                else:
                    other = default
                value = f"if {name}_given {{ {value} }} else {{ {other} }}"
            lane.before.append(f"let v{i}: {raw_type(of)} = {value}")

        match kind:
            case "str":
                lane.wanted = _wanted(i, "TEXT", 0)
                lane.passed, lane.params = _range(arrays), [f"{name}: [u8]"]
                choose(f"std.text.from_utf8_lossy({name})")
            case "slice":
                self._slice_lane(lane, params, k, i, arrays, choose)
            case "layout":
                self._layout_lane(lane, params, k, i, arrays - 1)
            case "view":
                self._view_lane(lane, ty, i, arrays, choose)
            case "object":
                self._object_lane(lane, ty, param.mode, i, default)
            case "closure":
                lane.before = [f"if !take_callable(tf, {i}) {{ return 0 }}"]
                lane.argument = self._closure(ty, i)
            case "scalar" | "value":
                self._value_lane(lane, ty, param.mode, i, default)
            case "service":
                self._service_lane(lane, service_of(ty), i)
        return lane

    def _slice_lane(self, lane: Lane, params, k: int, i: int, slot: int, choose) -> None:
        param, ty, name = params[k], plain(params[k].type), f"a{i}"
        blood_element = Type("u8") if ty.name == "std.bytes.Bytes" else plain(ty.args[0])
        ndim = _slice_axes(params, k)
        strided = k + 1 < len(params) and is_layout(params, k + 1)
        mut = param.mode == "mut"
        lane.wanted = _wanted(i, self._code(blood_element), ndim, mut, not strided)
        lane.passed = _range(slot)
        lane.params, lane.before, lane.within = self._slice(name, blood_element, mut)
        if mut:
            lane.argument = f"mut {name}"
        elif ty.name == "[]":
            if param.default:
                choose(name)
            else:
                lane.argument = name
        elif ty.name == "std.bytes.Bytes":
            choose(f"std.bytes.Bytes.from_vec({name}.to_vec())")
        else:
            choose(f"{name}.to_vec()")

    def _slice(self, name: str, item: Type, mut: bool = False) -> tuple[list[str], list[str], str]:
        """Parameters and setup `(params, before, within)` for passing a slice of `item` to an
        `@export`. Types outside `ELEMENTS` are passed as an address and length."""
        if item.name in ELEMENTS:
            return [f"{'mut ' if mut else ''}{name}: [{item}]"], [], ""
        params, at = [f"{name}_data: u64", f"{name}_len: u64"], f"({name}_data, {name}_len"
        of = raw_type(item)
        if mut:
            return params, [], f"with_slice{at}, {{ mut {name}: [{of}] => "
        return params, [f"let {name}: [{of}] = slice_at{at})"], ""

    def _layout_lane(self, lane: Lane, params, k: int, i: int, slot: int) -> None:
        name = f"a{i}"
        lane.passed, lane.params = _grid(name, slot)
        fields = _layout_fields(plain(params[k].type).name, name)
        lane.argument = fields

    def _view_lane(self, lane: Lane, ty: Type, i: int, slot: int, choose) -> None:
        name = f"a{i}"
        ndim = VIEWS.get(ty.name, ARRAYS.get(ty.name))
        lane.wanted = _wanted(i, self._code(ty.args[0]), ndim or -1)
        passed, params = _grid(name, slot)
        lane.passed = [*_range(slot), *passed]
        lane.params, lane.before, _ = self._slice(name, ty.args[0])
        lane.params += params
        if ndim:
            layout = _layout_fields(f"nd.Layout{ndim}", name)
            view = f"nd.View{ndim}.strided({name}, {layout})"
        else:
            view = f"nd.ViewN.from_slices({name}, {name}_offset, {name}_shape, {name}_strides)"
        choose(view if ty.name in VIEWS else f"{view}.to_array()")

    def _code(self, element: Type) -> str:
        """Runtime element-type index for `element`."""
        return str([*ELEMENTS].index(self.crossing.element(element)))

    def _object_lane(self, lane: Lane, ty: Type, mode: str, i: int, default: str) -> None:
        name, of = f"a{i}", raw_type(ty)
        index, room = self.crossing.register(ty).index, self.crossing.room(ty)
        given = f"Py.arg(tf, {i}) != 0 && " if default else ""
        lane.before = [
            f"let {name}: u64 = 0",
            f"let {name}_at: u64 = 0",
            f"if {given}!take_object(tf, {i}, {index}, {room}, {_LEASES[mode]}, mut {name}, "
            f"mut {name}_at) {{ return 0 }}",
        ]
        if mode == "move":
            value, undo = f"take<{of}>({name}, {name}_at)", f"put_back({name}, {name}_at, {{}})"
            if default:
                value = f"if {name} != 0 {{ {value} }} else {{ {default} }}"
                undo = f"if {name} != 0 {{{{ {undo} }}}}"
            lane.taking = [f"let v{i}: {of} = {value}"]
            lane.undo = undo
        elif mode == "mut":
            lane.within = f"with_mut({name}, {name}_at, {{ mut v{i}: {of} => "
            lane.argument = f"mut v{i}"
            if self.crossing.keeps(ty):
                scan = indent(self.crossing.scan(ty, f"v{i}"))
                lane.after = [
                    f"if Py.has_to_scan(tf, {i}) {{", *scan, f"    Py.end_scan(tf, {i})", "}",
                ]  # fmt: skip
        else:
            lane.within = f"with_ref({name}, {name}_at, {{ v{i}: {of} => "
            if default:
                lane.before.append(
                    f"let d{i}: Vec<{of}> = if {name} != 0 {{ [] }} else {{ [{default}] }}"
                )
                lane.within = f"with_either({name}, {name}_at, d{i}, {{ v{i}: {of} => "

    def _service_lane(self, lane: Lane, path: str, i: int) -> None:
        service = self.catalog.services[path]
        methods = ", ".join(f'c"{python_name(f.name)}"' for f, _ in service.functions)
        optional = "true" if service.default else "false"
        lane.before = [f"if !take_stand_in(tf, {i}, {optional}, [{methods}]) {{ return 0 }}"]
        layer = f"{self.services.layer(path)}(tf, {i}"
        if service.default:
            lane.provides = [raw_path(name) for name in default_layers(self.catalog, path)[0]]
            lane.before.append(f"let a{i}_given = Py.arg(tf, {i}) != 0")
            layer += f", a{i}_given"
        lane.provides.append(f"{layer})")

    def _value_lane(self, lane: Lane, ty: Type, mode: str, i: int, default: str) -> None:
        crossing = self.crossing
        owned = _owned(ty)
        read = (
            crossing.get_exact if mode == "mut" and crossing.kind(ty) == "array" else crossing.get
        )
        value = f"try {{ {read(owned, f'Py.arg(tf, {i})')} }} catch {{ Stop {{ .. }} => return 0 }}"
        if default:
            value = f"if Py.arg(tf, {i}) == 0 {{ {default} }} else {{ {value} }}"
        lane.before = [f"let v{i}: {raw_type(owned)} = {value}"]
        if mode == "mut":
            if what := _TARGETS.get(crossing.kind(ty)):
                lane.before.insert(
                    0, f"if !take_target(tf, {i}, {blood_string(what)}) {{ return 0 }}"
                )
            lane.argument = f"mut v{i}"
            given = f"Py.arg(tf, {i})"
            put = f"ok = write_back({given}, {crossing.put(owned, f'v{i}')}) && ok"
            lane.after = [f"if {given} != 0 {{ {put} }}" if default else put]

    def _closure(self, ty: Type, i: int) -> str:
        """A closure that calls argument `i` in Python."""
        *takes, gives = ty.args
        key = str(ty)
        if key not in self._callbacks:
            name = f"back_{len(self._callbacks)}"
            self._callbacks[key] = name, self._callback(name, takes, gives, ty.fails)
        name, _ = self._callbacks[key]
        binders = ", ".join(
            f"{'move ' if t.name == 'move' else ''}x{k}" for k, t in enumerate(takes)
        )
        passed = "".join(
            f", {'move ' if t.name == 'move' else ''}x{k}" for k, t in enumerate(takes)
        )
        return f"{{ {binders} => {name}(tf, {i}{passed}){'?' if ty.fails else ''} }}"

    def _callback(self, name: str, takes: list[Type], gives: Type, fails: bool) -> str:
        crossing = self.crossing
        params = "".join(
            f", {'move ' if t.name == 'move' else ''}x{k}: "
            f"{raw_type(t.args[0] if t.name == 'move' else t)}"
            for k, t in enumerate(takes)
        )
        given = [Param("", t.args[0], "move") if t.name == "move" else Param("", t) for t in takes]
        body = ["let tf = Py.callback(caller, i)", *self.services.answer(given)]
        if gives == UNIT:
            body += ["let ok = o.ok()", "(move o).drop()", "Py.end_callback(tf, ok)"]
            body += ["if !ok { " + ("fail Stop {}" if fails else "never()") + " }"]
        else:
            read = crossing.get(gives, "some(o.at)?")
            body += [
                f"let r: Option<{raw_type(gives)}> = "
                f"try {{ .Some({read}) }} catch {{ Stop {{ .. }} => .None }}",
                "(move o).drop()",
                "Py.end_callback(tf, r.is_some())",
                "let .Some(value) = r else { "
                + ("fail Stop {}" if fails else "return never()")
                + " }",
                "value",
            ]
        returns = "" if gives == UNIT else f" -> {raw_type(gives)}"
        failing = " fails { Stop }" if fails else ""
        head = (
            f"priv fn {name}(caller: u64, i: u64{params}){returns} "
            f"needs {{ {crossing.needs(*takes, gives)} }}{failing} {{"
        )
        return "\n".join([head, *indent(body), "}"])

    def lanes(self, binding: Binding) -> list[Lane]:
        self.crossing.python = PYTHON in binding.function.needs
        lanes: list[Lane] = []
        for k in range(len(binding.function.params)):
            lanes.append(self.lane(binding, k, sum(bool(lane.wanted) for lane in lanes)))
        return lanes

    def _wrapper(self, binding: Binding) -> str:
        function, lanes = binding.function, self.lanes(binding)
        within = any(lane.within for lane in lanes)
        arguments = [lane.argument for lane in lanes if not lane.provides]
        before = [line for lane in lanes for line in lane.before]
        before += [line for lane in lanes for line in lane.taking]
        for i, argument in enumerate(arguments):
            if within and argument.startswith("move "):
                # A closure can't move a captured value, but it can take one out of an Option.
                value = argument.removeprefix("move ")
                ty = _owned(function.params[i].type)
                before.append(f"let o{i}: Option<{raw_type(ty)}> = .Some(move {value})")
                arguments[i] = f"move taken(mut o{i})"
        if binding.expression:
            call = binding.expression.format(*(a.removeprefix("mut ") for a in arguments))
        else:
            call = f"{binding.call}({', '.join(arguments)})"
        after = [line for lane in lanes for line in lane.after]
        if binding.kind == "getter" and binding.expression:
            # The type is a `view` because the field is borrowed, but the field itself isn't a view.
            field = plain(function.returns)
            result = self.crossing.put(field, call, lender=self._lender(binding))
            body = ["Py.lock(tf)"]
        else:
            result = self._result(binding, function.returns, "r")
            body = [
                *self._contract(binding, arguments, lanes),
                *self._call(binding, call),
                "Py.lock(tf)",
            ]
        if after:
            body += [
                f"let out = {result}",
                "let ok = true",
                *after,
                "finished((move out).give(), ok).give()",
            ]
        else:
            body.append(f"{result}.give()")
        for lane in reversed(lanes):
            if lane.within:
                body = [lane.within, *indent(body), "})"]
        # A service's default layer comes with the default layers of the services that it needs.
        # Shorter lists go first, so a Python object for one of those takes precedence.
        provides = sorted((lane.provides for lane in lanes), key=len)
        layers = [
            *(["std.sys.Host"] if HOST_SERVICES & set(function.needs) else []),
            *(["std.tasks.PoolTasks"] if TASKS in function.needs else []),
            *([PYTHON] if PYTHON in function.needs else []),
            *(raw_path(need) for need in function.needs if need in self.catalog.externs),
            *(["Crew"] if any("Crew." in line for line in body) else []),
            *(["Logged(tf)"] if LOG in function.needs else []),
            *(layer for some in provides for layer in some),
        ]
        body = ["Py.start(tf)", *body]
        if layers:
            body = [f"provide {{ {', '.join(dict.fromkeys(layers))} }} {{", *indent(body), "}"]
        params = ["tf: u64", *(p for lane in lanes for p in lane.params)]
        return "\n".join([
            f'@export("tf_call_{binding.index}")',
            f"priv fn call_{binding.index}({', '.join(params)}) -> u64 {{",
            f"    provide {{ {RAW} }} {{",
            *indent([*before, *body], 2),
            "    }",
            "}",
        ])  # fmt: skip

    def _result(self, binding: Binding, ty: Type, value: str) -> str:
        """Blood expression producing a `Ref` for the call's return value."""
        if ty == UNIT:
            return "Ref.none()"
        if binding.kind == "init":
            return self.crossing.init(ty, value)
        owned = ty.name != "view"
        return self.crossing.put(ty, value, owned, lender=self._lender(binding))

    def _lender(self, binding: Binding) -> str:
        """The argument whose memory a returned array can share, or -1 if the array must be copied.

        Python can use the array after the call, so no function may change or consume the argument's
        type."""
        function = binding.function
        kinds = [self._param_kind(function.params, k) for k in range(len(function.params))]
        returned = self.crossing.kind(plain(function.returns))
        lent = returned == "view" or returned == "array" and function.returns.name == "view"
        if not lent or kinds.count("object") != 1 or not {*kinds} <= {"object", "scalar"}:
            return "-1"
        k = kinds.index("object")
        i, param = binding.place(k), function.params[k]
        if plain(param.type).name in self._changing:
            return "-1"
        # A default value is dropped after the call.
        return f"if a{i} != 0 {{ {i} }} else {{ -1 }}" if param.default else str(i)

    @cached_property
    def _changing(self) -> set[str]:
        """The types that a function takes as `mut` or `move`."""
        return {
            plain(p.type).name for b in self.bindings for p in b.function.params if p.mode
        }  # fmt: skip

    def _contract(
        self,
        binding: Binding,
        arguments: list[str],
        lanes: Sequence[Lane] = (),
        result: str = " 0",
    ) -> list[str]:
        """Checks the function's `requires` before the call. The function checks it too, but it
        traps, which loses the objects and leaks the memory of the call."""
        if binding.rule is None:
            return []
        given = [
            re.sub(r"^move taken\(mut (o\d+)\)$", r"held(\1)", arguments[k])
            .removeprefix("mut ")
            .removeprefix("move ")
            for k in binding.rule.params
        ]
        undo = [lane.undo.format(a) for lane, a in zip(lanes, arguments, strict=False) if lane.undo]
        broken = ["Crew.broken_contract(tf)", *undo, f"return{result}"]
        types = tuple(binding.types[i] for i in binding.rule.generics)
        rule = user(f"{binding.rule.path}{replace(binding, types=types).type_args}")
        return [f"if !{rule}({', '.join(given)}) {{", *indent(broken), "}"]

    def can_be_simple(self, key: str) -> bool:
        """Whether adding this key to `simple` would change its binding."""
        return any(self.spreads(b) for b in self.bindings if self.key(b) == key and not b.versions)

    def spreads(self, binding: Binding) -> bool:
        """Whether the function broadcasts over arrays. It then runs on all cores, so the only
        services that it can need are C functions marked `shareable`."""
        function = binding.function
        kinds = {self._number_or_object(p) for p in function.params}
        return (
            binding.kind in ("function", "method", "static", "class")
            and not binding.name.startswith("__")
            and not binding.expression
            and all(self.catalog.externs.get(need) for need in function.needs)
            and self.crossing.element(function.returns) != ""
            and "number" in kinds
            and "" not in kinds
            and self.key(binding) not in self.simple
        )

    def _number_or_object(self, param: Param) -> str:
        if self.crossing.element(param.type) and param.mode != "mut":
            return "number"
        is_object = self.crossing.kind(param.type) == "object"
        return "object" if is_object and not param.mode else ""

    def _spread(self, binding: Binding) -> list[str]:
        """The Blood code that broadcasts a function: `loop_N` handles a range of elements, and
        `each_N` splits all of them between threads."""
        function, index = binding.function, binding.index
        element = plain(function.returns)
        takes, gives, opened, read, gather = [], [], [], [], []
        arguments, passed, defaults, withins = [], ["tf"], [], []
        for k, param in enumerate(function.params):
            i, ty = binding.place(k), plain(param.type)
            if self._number_or_object(param) == "object":
                of, within = raw_type(ty), f"with_ref(a{i}, a{i}_at, "
                if param.default:
                    default = self._default(binding, param)
                    kept = f"if a{i} != 0 {{ [] }} else {{ [{default}] }}"
                    defaults.append(f"let d{i}: Vec<{of}> = {kept}")
                    within = f"with_either(a{i}, a{i}_at, d{i}, "
                takes += [f"a{i}: u64", f"a{i}_at: u64"]
                withins.append(f"{within}{{ v{i}: {of} => ")
                gives.append(f"v{i}: {of}")
                arguments.append(f"v{i}")
                passed.append(f"v{i}")
                continue
            params = [f"a{i}_at: u64", f"a{i}_steps: [i64]"]
            zero = f"a{i}[0]"
            fill = f"gather(a{i}, a{i}_at, a{i}_steps, index, n, mut x{i})"
            if param.default:
                params.append(f"a{i}_given: bool")
                default = self._default(binding, param)
                zero = f"if a{i}_given {{ {zero} }} else {{ {default} }}"
                fill = f"if a{i}_given {{ {fill} }}"
            slice_params, lines, _ = self._slice(f"a{i}", ty)
            opened += lines
            takes += [*slice_params, *params]
            gives += [f"a{i}: [{raw_type(ty)}]", *params]
            passed += [f"a{i}", *(p.partition(":")[0] for p in params)]
            read.append(f"let x{i}: Vec<{raw_type(ty)}> = Vec.filled(room, {zero})")
            gather.append(fill)
            arguments.append(f"x{i}[i]")
        fails = ", ".join(map(raw_path, function.fails))
        failing = f" fails {{ {fails} }}" if function.fails else ""
        call = f"{binding.call}({', '.join(arguments)})"
        check = self._contract(binding, arguments, result="")
        services = [*(["Crew"] if check else []), *map(raw_path, function.needs)]
        needs = f" needs {{ {', '.join(services)} }}" if services else ""
        loop = [
            f"priv fn loop_{index}(tf: u64, {', '.join(gives)}, shape: [u64], from: u64, "
            f"mut out: [{raw_type(element)}]){needs}{failing} {{",
            "    let room = std.num.min(out.len, BLOCK)",
            *indent(read),
            "    let index = index_of(from, shape)",
            "    let done: u64 = 0",
            "    while done < out.len {",
            "        let n = stretch(index, shape, out.len - done)",
            *indent(gather, 2),
            "        for i in 0..n {",
            *indent(check, 3),
            f"            out[done + i] = {call}{'?' if function.fails else ''}",
            "        }",
            "        advance(mut index, shape, n)",
            "        done += n",
            "    }",
            "}",
        ]
        given = f"{', '.join(passed)}, shape"
        out_params, _, within = self._slice("out", element, mut=True)
        withins += [within] if within else []
        if function.fails:  # the exception must come from the first element that fails
            whole = replace(binding, function=replace(function, returns=UNIT))
            body = self._call(whole, f"loop_{index}({given}, 0, mut out)")
        else:
            rest = f"loop_{index}({given}, from + piece * grain, mut part)"
            body = [
                "let pace = Pace.new(tf)",
                "while pace.step(tf, out.len) {",
                f"    loop_{index}({given}, pace.done, mut out[pace.done..pace.done + pace.next])",
                "}",
                "let from = pace.done",
                "let grain = pace.grain",
                "if from < out.len {",
                "    std.tasks.par_for_chunks_mut(mut out[from..], grain, "
                f"{{ piece, mut part => {rest} }})",
                "}",
            ]
        body.append("1")
        for within in reversed(withins):
            body = [within, *indent(body), "})"]
        body = [*opened, *defaults, *body]
        layers = [RAW, "Crew", *map(raw_path, function.needs)]
        if not function.fails:
            layers.insert(0, "std.tasks.PoolTasks")
        each = [
            f'@export("tf_each_{index}")',
            f"priv fn each_{index}(tf: u64, {', '.join([*takes, 'shape: [u64]', *out_params])})"
            " -> u64 {",
            f"    provide {{ {', '.join(layers)} }} {{",
            "        Py.start(tf)",
            *indent(body, 2),
            "    }",
            "}",
        ]
        return ["\n".join(loop), "\n".join(each)]

    def _start_spread(self, binding: Binding) -> str:
        """Generate the `spread_N` helper that broadcasts over arrays via `each_N`."""
        function, index = binding.function, binding.index
        objects, checks, passed, wanted = [], [], ["tf"], []
        for k, param in enumerate(function.params):
            i = binding.place(k)
            if self._number_or_object(param) == "object":
                ty = plain(param.type)
                place = f"{self.crossing.register(ty).index}, {self.crossing.room(ty)}"
                objects += [f"let a{i}: u64 = 0", f"let a{i}_at: u64 = 0"]
                use = f"use_object(tf, {i}, {place}, mut a{i}, mut a{i}_at)"
                checks.append(f" && (given[{i}] == 0 || {use})" if param.default else f" && {use}")
                passed += [f"a{i}", f"a{i}_at"]
                continue
            slot = len(wanted)
            steps = f"spread[0].steps + {slot} * 8 * spread[0].width"
            passed += [*_range(slot), f"arrays[{slot}].offset", steps, "spread[0].ndim"]
            passed += [f"given[{i}] != 0"] if param.default else []
            wanted.append(_wanted(i, self._code(param.type), -1))
        passed += ["spread[0].shape", "spread[0].ndim", "spread[0].into", "spread[0].count"]
        code = self._code(function.returns)
        return "\n".join([
            _constant(f"SPREAD_{index}", "Wanted", wanted),
            f"priv fn spread_{index}(tf: u64, given: [u64]) -> u64 needs {{ {_ENTERS} }} {{",
            f"    let arrays: [Array; {len(wanted)}] = [NO_ARRAY; {len(wanted)}]",
            "    let spread: [Spread; 1] = [NO_SPREAD]",
            *indent(objects),
            f"    let ok = spread_out(tf, mut arrays, SPREAD_{index}, {code}, mut spread)"
            f"{''.join(checks)}",
            "    if ok && spread[0].count > 0 {",
            f"        ok = Inner.each_{index}({', '.join(passed)}) != 0",
            "        while Frame.spread_again(tf) {",
            f"            ok = Inner.each_{index}({', '.join(passed)}) != 0",
            "        }",
            "        ok = left(tf, ok)",
            "    }",
            "    Slow.end_spread(mut arrays, mut spread, ok)",
            "}",
        ])  # fmt: skip

    def _enter(self, binding: Binding) -> list[str]:
        """Generate `enter_N`, which matches Python arguments and dispatches the binding. For a
        generic function, `narrow` and `pick_N` select one version, whose `run_N` makes the call."""
        index, versions, out = binding.index, self.ranked(binding), []
        size = max(len(binding.python_params) + binding.bound, 1)
        loans = max(self._kinds(b).count("object") for b in versions or [binding])
        if versions:
            for version in versions:
                before, run = self._run(version)
                head = f"priv fn run_{version.index}(tf: u64, given: [u64]) -> u64"
                body = [*before, "let out: u64 = 0", *run, "Frame.end(tf, out)"]
                head = f"{head} needs {{ {_ENTERS} }} {{"
                out.append("\n".join([*self._wants(version), head, *indent(body), "}"]))
            before, run = [], self._choose(binding)
            out += [self._picker(binding)] if any("Inner.pick_" in line for line in run) else []
        else:
            before, run = self._run(binding)
        body = [
            "let call = NEW_CALL",
            f"let given: [u64; {size}] = [0; {size}]",
            *([f"let loans: [Loan; {loans}] = [NO_LOAN; {loans}]"] * bool(loans)),
            *before,
            f"let tf = open(mut call, {index}, mut given)",
            "let out: u64 = 0",
            f"if matched(tf, {index}, mut given, o, args, keywords) {{",
            *indent([*(["Frame.use_loans(tf, mut loans)"] * bool(loans)), *run]),
            "}",
            "Frame.end(tf, out)",
        ]
        head = (
            f"priv fn enter_{index}(o: u64, args: [u64], keywords: u64) -> u64 "
            f"needs {{ {_ENTERS} }} {{"
        )
        wants = [] if versions else self._wants(binding)
        return [*out, "\n".join([*wants, head, *indent(body), "}"])]

    def _kinds(self, binding: Binding) -> list[str]:
        params = binding.function.params
        self.crossing.python = PYTHON in binding.function.needs
        return [self._param_kind(params, k) for k in range(len(params))]

    def _wants(self, binding: Binding) -> list[str]:
        """Generates the `WANTED_N` table of borrowed arrays and strings, if any."""
        wanted = [lane.wanted for lane in self.lanes(binding) if lane.wanted]
        return [_constant(f"WANTED_{binding.index}", "Wanted", wanted)] if wanted else []

    def _run(self, binding: Binding) -> tuple[list[str], list[str]]:
        """Returns `(declarations, statements)` to invoke `call_N` (and `spread_N` if broadcasting)
        and store the result in `out`."""
        function, index = binding.function, binding.index
        lanes = self.lanes(binding)
        shown = binding.python_params
        wanted = sum(bool(lane.wanted) for lane in lanes)
        passed = ", ".join(["tf", *(p for lane in lanes for p in lane.passed)])
        run = f"out = result(tf, Inner.call_{index}({passed}))"
        before = [f"let arrays: [Array; {wanted}] = [NO_ARRAY; {wanted}]"] if wanted else []
        inside = [
            *(["Frame.use_python(tf)"] if PYTHON in function.needs else []),
            f"if lend(tf, given, mut arrays, WANTED_{index}) {{ {run} }}" if wanted else run,
        ]
        if self.spreads(binding):
            count = len(shown) + binding.bound
            numbers = sum(1 << i for i, p in shown if self._number_or_object(p) == "number")
            inside += [
                f"if out == 0 && !Py.has_entered(tf) && Slow.has_arrays(tf, {count}, {numbers}) {{",
                f"    out = spread_{index}(tf, given)",
                "}",
            ]
        return before, inside

    def _choose(self, binding: Binding) -> list[str]:
        """Blood statements that select a version of a generic function and return its result.

        Object arguments narrow the candidates first because objects are never converted. Holding
        their leases prevents another thread from replacing them with a different version via
        `__init__`. Broadcasting releases those leases and raises `TypeError` if an object's
        version changed before it is reacquired."""
        versions, tests = self.ranked(binding), []
        decided: list[tuple[int, ...]] = [()] * len(versions)
        for k in self._deciding(binding):
            param, i = binding.function.params[k], binding.place(k)
            types = [plain(v.function.params[k].type) for v in versions]
            classes, rooms = self.crossing.classes_of(types), [*map(self.crossing.room, types)]
            test = f"narrow(tf, {i}, {classes}, {_LEASES[param.mode]}, {rooms}, mut left)"
            tests.append(f"(given[{i}] == 0 || {test})" if param.default else test)
            if not param.default:  # an optional parameter may be omitted and decide nothing
                decided = [(*before, room) for before, room in zip(decided, rooms, strict=True)]
        run = [
            "match left {",
            *(
                f"    {1 << i} => {{ return run_{version.index}(tf, given) }}"
                for i, version in enumerate(versions)
            ),
            "    _ => {}",
            "}",
        ]
        if len(set(decided)) < len(versions):
            pick = f"picked(tf, Inner.pick_{binding.index}(tf, left))"
            run.insert(0, f"if !is_single(left) {{ left = {pick} }}")
        run = [f"if {' && '.join(tests)} {{", *indent(run), "}"] if tests else run
        return [f"let left: u64 = {(1 << len(versions)) - 1}", *run]

    def _deciding(self, binding: Binding) -> list[int]:
        """Indices of parameters that take a Blood-backed object whose type varies across
        versions."""
        kinds = [self._kinds(version) for version in binding.versions]
        params = [version.function.params for version in binding.versions]
        return [
            k
            for k in range(len(binding.function.params))
            if all(some[k] == "object" for some in kinds)
            and len({plain(some[k].type) for some in params}) > 1
        ]

    def _picker(self, binding: Binding) -> str:
        """Generate `pick_N`, which selects one version from the candidate bit mask `left`."""
        versions, index = self.ranked(binding), binding.index
        generics = self.catalog.bounds(binding.function.generics, binding.namespace)
        order = self.numbers(binding)
        linked = deciders(generics, order)
        weighs = []
        done = self._deciding(binding)
        params = [(k, p) for k, p in enumerate(binding.function.params) if k not in done]
        for k, param in sorted(params, key=lambda kp: kp[1].mode != "mut"):
            o = f"Py.arg(tf, {binding.place(k)})"
            types = [plain(v.function.params[k].type) for v in versions]
            some = self.crossing.weigh(types, o, param.type, linked, param.mode == "mut")
            if some and (opened := self._opened(binding, k)):
                # `pin` reads the array even if only one version is left.
                needed = "" if param.mode == "mut" else "!is_single(c.left) && "
                some.insert(0, f"if {needed}!{opened} {{ return 0 }}")
            weighs += [f"if {o} != 0 {{", *indent(some), "}"] if some and param.default else some
        places = [[name for name, _ in generics].index(name) for name in order]
        usual = [
            str(sum(is_usual(self.catalog, v.types[k]) << i for i, v in enumerate(versions)))
            for k in places
        ]
        body = [
            "let c = Choice { left, typed: 0 }",
            f"let known: [Known; {len(linked)}] = [Known.among(left); {len(linked)}]",
            *weighs,
            f"c.best(known, [{', '.join(usual)}])",
        ]
        return "\n".join([
            f'@export("tf_pick_{index}")',
            f"priv fn pick_{index}(tf: u64, left: u64) -> u64 {{",
            "    provide { Py, std.Unsafe } {",
            "        provide { Library } {",
            *indent(body, 3),
            "        }",
            "    }",
            "}",
        ])  # fmt: skip

    def _opened(self, binding: Binding, k: int) -> str:
        """Blood call to convert parameter `k`, or the items of a list or tuple of arrays, if they
        come from another array library or define `__array__`. Returns an empty string if the
        parameter can't take arrays."""
        types = [plain(version.function.params[k].type) for version in self.ranked(binding)]
        spreads, at = any(map(self.spreads, binding.versions)), binding.place(k)
        changes = binding.function.params[k].mode == "mut"
        if changes and types[0].name not in ("[]", *ARRAYS):
            return ""
        if self.crossing.kind(types[0]) == "option":
            types, spreads = [plain(ty.args[0]) for ty in types], False
        kind = self.crossing.kind(types[0])
        nested = kind in ("list", "tuple") and not self.crossing.element(innermost(types[0]))
        if nested:
            if any(len({*ty.args}) != 1 for ty in types):
                return ""
            types, spreads = [plain(ty.args[0]) for ty in types], False
        items = [innermost(ty) for ty in types]
        if not all(map(self.crossing.element, items)):
            return ""
        code = self._code(next((item for item in items if item.name == "f64"), items[-1]))
        if any(item == ty for item, ty in zip(items, types, strict=True)):
            return f"open_operand(tf, {at}, {code})" if spreads else ""
        axes = _slice_axes(binding.function.params, k)
        ndim = {**VIEWS, **ARRAYS}.get(types[0].name, axes) or -1
        if nested:
            return f"open_items(tf, {at}, {code}, {ndim})"
        return f"open_array(tf, {at}, {code}, {ndim}, {str(changes).lower()})"

    def _entry(self, binding: Binding) -> str:
        """Generate the `@c_fn` entry point registered directly with Python."""
        kind, takes, gives = _ENTRIES.get(binding.kind, _ENTRIES[""])
        enter = f"enter_{binding.index}"
        body = {
            "entry": f"{enter}(o, args, keywords)",
            "getter": f"{enter}(o, [], 0)",
            "setter": "if value == 0 { cannot_delete() } "
            f"else {{ set_property({enter}(o, [value], 0)) }}",
        }[kind]
        return "\n".join([
            f'@c_fn("tf_{kind}_{binding.index}", signal_safe: true)',
            f"pub fn {kind}_{binding.index}({takes}) -> {gives} needs {{ {_ENTERS} }} {{",
            f"    {body}",
            "}",
        ])  # fmt: skip

    def _call(self, binding: Binding, call: str) -> list[str]:
        """Blood statements that bind `r` to the result, or report the error and return."""
        function = binding.function
        arms = [arm for path in self._sealed_last(function.fails) for arm in self._arms(path)]
        if any(plain(p.type).name == "->" and plain(p.type).fails for p in function.params):
            arms.append("Stop { .. } => { return 0 }")
        if not arms:
            return [call if function.returns == UNIT else f"let r = {call}"]
        start = "" if function.returns == UNIT else "let r = "
        return [f"{start}try {{ {call}? }} catch {{", *indent(arms), "}"]

    def _sealed_last(self, fails: tuple[str, ...]) -> list[str]:
        return sorted(fails, key=self._is_sealed)

    @cached_property
    def error_cases(self) -> list[tuple[str, Case]]:
        """All error variants that bindings can fail with, in `error_case` index order."""
        paths = {p for b in self.bindings for p in b.function.fails if p != "python.Error"}
        paths |= self.services.fails
        return [(p, case) for p in sorted(paths) for case in self.catalog.known(p).cases]

    def visible_fields(self, case: Case) -> list[Field]:
        """The public fields that can cross to Python, which become attributes of the exception."""
        out = []
        self.crossing.python = False
        for f in case.fields:
            try:
                self.crossing.check_out(f.type, borrowed=True)
            except Unsupported:
                continue
            out += [] if f.private else [f]
        return out

    def _arms(self, path: str) -> Iterator[str]:
        """Match arms that report each variant of an error type."""
        if path == "python.Error":
            yield "e => { Py.lock(tf); Py.reraise(tf, e.id()); return 0 }"
            return
        for case in self.catalog.known(path).cases:
            index = self.error_cases.index((path, case))
            if path == "std.sys.IoError":
                yield "\n".join([
                    f"{path} {{ kind, path }} => {{",
                    "    Py.lock(tf)",
                    "    raise_os(kind, path)",
                    "    return 0",
                    "}",
                ])  # fmt: skip
                continue
            visible = self.visible_fields(case)
            if self._is_sealed(path):
                pattern, values = "e", [f"e{member(f.name)}" for f in visible]
            else:
                values = [f"v{k}" for k, f in enumerate(case.fields) if f in visible]
                pattern = raw_path(path) + (f".{raw(case.name)}" if case.name else "")
                if case.positional:
                    names = [f"v{k}" if f in visible else "_" for k, f in enumerate(case.fields)]
                    pattern += f"({', '.join(names)})"
                elif case.fields or not case.name:
                    names = [
                        f"{raw(f.name)}: v{k}" for k, f in enumerate(case.fields) if f in visible
                    ]
                    rest = [] if len(visible) == len(case.fields) and visible else [".."]
                    pattern += f" {{ {', '.join([*names, *rest])} }}"
            adds = [
                f"values.add({self.crossing.put(f.type, value)})"
                for f, value in zip(visible, values, strict=True)
            ]
            yield "\n".join([
                f"{pattern} => {{",
                "    Py.lock(tf)",
                f"    let values = Items.tuple({len(visible)})",
                *indent(adds),
                f"    raise_error(tf, {index}, (move values).done())",
                "    return 0",
                "}",
            ])  # fmt: skip

    def blood_source(self, namespace: str, prelude: str, epilogue: str) -> str:
        """Generate the package-specific Blood source for the bridge (excluding `runtime/`)."""
        wrappers = []
        for b in self.bindings:
            if not b.versions:
                wrappers.append(self._wrapper(b))
                wrappers += [*self._spread(b), self._start_spread(b)] if self.spreads(b) else []
            wrappers += self._enter(b) if b.index not in self.versions else []
            wrappers += [self._entry(b)] if b.index not in self.versions else []
        body = ["match i {"]
        for i, (ty, text) in enumerate(self.values):
            body += [f"    {i} => {{", f"        let r: {raw_type(_owned(ty))} = {text}"]
            body += [f"        {self.crossing.put(ty, 'r')}.give()", "    }"]
        body = [f"provide {{ {RAW} }} {{", *indent([*body, "    _ => 0", "}"]), "}"]
        head = "pub fn values(tf: u64, i: u64) -> u64 {"
        drops = ["\n".join(['@export("tf_values")', head, *indent(body), "}"])]
        served = self.services.source(self.error_cases)
        helpers = self.crossing.helpers()
        # Building the tables can add to `crossing.rooms`, so do it before the `drop_` loop.
        tables = self._tables(prelude, epilogue)
        drops += [
            f'@export("tf_drop_{i}")\n'
            f"pub fn drop_{i}(page: u64, at: u64) {{ drop_place<{raw_type(ty)}>(page, at) }}"
            for i, ty in enumerate(self.crossing.rooms)
        ]
        code = [
            *served,
            *helpers,
            *(source for _, source in self._callbacks.values()),
            *wrappers,
            *drops,
        ]
        text = "\n".join(code)
        # The complex element types are in the `nd` package, which might not be a dependency.
        elements = [e for e in ELEMENTS if not e.startswith("nd.") or f"_{ELEMENTS[e]}(" in text]
        parts = [f"namespace {namespace}", _grid_service(elements)]
        parts += [*tables, *self._services(wrappers), *code]
        source = "\n\n".join("\n".join(line.rstrip() for line in p.split("\n")) for p in parts)
        return _renamed(source, self.catalog.items) + "\n"

    def _tables(self, prelude: str, epilogue: str) -> list[str]:
        """Generate the package metadata constants and lookup tables used by the runtime."""
        namespaces = self.namespaces()
        texts = [name.rpartition(".") for name in self.crossing.texts]
        modules, constants = [], []
        for namespace in namespaces:
            above, _, _ = namespace.rpartition(".")
            below = blood_string(namespace.removeprefix(self.package).removeprefix("."))
            parent = namespaces.index(above) if above else -1
            doc = blood_string(self.docs.get(namespace) or "")
            modules.append(f"ModuleDef {{ name: {below}, parent: {parent}, doc: {doc} }}")
        for constant in self.constants:
            namespace, _, name = constant.path.rpartition(".")
            cls = constant.owner.index if constant.owner else -1
            module = -1 if constant.owner else namespaces.index(namespace)
            place = f"module: {module}, cls: {cls}, name: {blood_string(name)}"
            constants.append(f"ConstantDef {{ {place}, value: {constant.value} }}")
        classes = [self._class_def(cls, case, namespaces) for cls, case in self.class_rows()]
        rooms = [
            f"RoomDef {{ name: {blood_string(self.crossing.title(ty))}, "
            f"keeps: {_bool(self.crossing.keeps(ty))} }}"
            for ty in self.crossing.rooms
        ]
        skipped = {blood_string(k): blood_string(v) for k, v in self.skipped.items()}
        sources = {
            "PRELUDE": prelude,
            "EPILOGUE": epilogue,
            "CONVERTERS": (_HERE / "convert.py").read_text(encoding="utf-8"),
            "FRAMER": (_HERE / "frame.py").read_text(encoding="utf-8"),
        }
        counts = {
            "MODULES": len(modules),
            "CLASSES": len(classes),
            "CONSTANTS": len(constants),
            "ROOMS": len(self.crossing.rooms),
            "TEXTS": len(texts),
            "IMPORT": len(self.bindings),
            "VALUE": len(self.bindings) + 1,
        }
        names = {"NAME": self.module, "DOC": self.docs.get(self.package) or ""}
        return [
            *(f"priv const {k}: u32 = {v}" for k, v in counts.items()),
            *(
                f"priv const {k}: std.ffi.CStr = c{blood_string(v)}"
                for k, v in {**names, **sources}.items()
            ),
            *self._functions(),
            *self._members(namespaces),
            _lookup("module_def(i: u32) -> ModuleDef", modules),
            _lookup("class_def(i: u32) -> ClassDef", classes),
            _lookup("room_def(i: u32) -> RoomDef", rooms),
            _lookup("constant_def(i: u32) -> ConstantDef", constants),
            _lookup("error_case(i: u64) -> Case", self._cases()),
            _lookup(
                "text_class(i: u32) -> (std.ffi.CStr, std.ffi.CStr)",
                (f'(c"{module}", c"{name}")' for module, _, name in texts),
            ),
            _lookup("skipped(i: str) -> str", skipped.values(), skipped, '""'),
        ]

    def _class_def(self, cls: Class, case: Case | None, namespaces: list[str]) -> str:
        shape = case or (cls.definition.cases[0] if cls.kind == "record" else None)
        fields = ", ".join(blood_string(field_name(f.name)) for f in shape.fields) if shape else ""
        members = {b.name for b in self.members(cls.path)} if not case else set()
        stays, title = cls.kind == "object", self.crossing.shown(cls)
        rooms = [ty for ty in self.crossing.rooms if ty.name == cls.path]
        parts = {
            "kind": f".{'Variant' if case else cls.kind.capitalize()}",
            "module": namespaces.index(cls.namespace),
            "name": blood_string(f"{cls.name}.{case.name}" if case else cls.name),
            "title": blood_string(f"{title}.{case.name}" if case else title),
            "fields": f"[{fields}]",
            "key": blood_string(self._shared_as(cls, case)),
            "own": _bool(cls.path.startswith(f"{self.package}.")),
            "hashable": _bool("__hash__" in members or "__eq__" not in members),
            "doc": f"c{blood_string(cls.doc if stays else '')}",
            "constructible": _bool("__init__" in members),
            "keeps": _bool(stays and any(map(self.crossing.keeps, rooms))),
        }
        return f"ClassDef {{ {', '.join(f'{k}: {v}' for k, v in parts.items())} }}"

    def _cases(self) -> Iterator[str]:
        """Yield runtime `Case` descriptors for every error variant bindings can fail with."""
        for path, case in self.error_cases:
            shown = self.visible_fields(case) if path not in HOST_ERRORS else ()
            names = ", ".join(blood_string(error_field(f.name, case)) for f in shown)
            message = case.name
            if error := self.crossing.errors.get(path):
                kind = f".Class({error.index})"
            elif raises := self.crossing.raises(path):
                kind = f".Existing({self.crossing.existing(raises)})"
                message = case.name or path.rpartition(".")[2]
            else:
                kind = HOST_ERRORS[path]
            variant, message = blood_string(case.name), blood_string(message)
            yield (
                f"Case {{ kind: {kind}, variant: {variant}, message: {message}, "
                f"fields: [{names}] }}"
            )

    def _functions(self) -> Iterator[str]:
        """Generate the `FUNCTIONS` table (indexed by binding) and the flat `PARAMS` table."""
        rows, params = [], []
        for binding in self.bindings:
            function, shown = binding.function, binding.python_params
            names = ["self"] * binding.bound + [python_name(p.name) for _, p in shown]
            # A trap message names a function by its package, then its full path.
            where = f"requires_violation in {self.package}:{binding.namespace}.{function.name} at"
            parts = {
                "name": self._label(binding),
                "flags": " | ".join(self._flags(binding)) or "0",
                "first": len(params),
                "count": len(names),
                "method": _bool(binding.bound),
                "optional": sum(1 << i for i, p in shown if p.default),
                "contract": where if function.requires else "",
                "rule": function.requires or "",
                **self._shape(binding),
            }
            rows.append(_function(parts))
            params += [f"c{blood_string(name)}" for name in names]
        rows += [_function({"name": "import"}), _function({"name": "value", "flags": "HOLDS_GIL"})]
        yield _constant("FUNCTIONS", "Function", rows)
        yield _constant("PARAMS", "std.ffi.CStr", params or ['c""'])

    def _members(self, namespaces: list[str]) -> Iterator[str]:
        """Generate module and class member tables plus address lookups (`method_of`, `getter_of`,
        `setter_of`, `drop_of`). Classes with `__next__` or `__exit__` automatically receive a
        self-returning `__iter__` or `__enter__` unless they already define one. Generic object
        classes also get `__class_getitem__` so annotations like `Signal[np.float32]` work at
        runtime."""
        methods, properties, entries, getters, setters = [], [], [], [], []

        def add(module: int, cls: int, name: str, entry: str, how: str, doc: str = "") -> None:
            place = f"module: {module}, cls: {cls}, name: c{blood_string(name)}"
            methods.append(f"MethodDef {{ {place}, how: {how}, doc: c{blood_string(doc)} }}")
            entries.append(_address(entry))

        def add_all(module: int, cls: int, bindings: list[Binding]) -> None:
            for b in bindings:
                how = f"ARGUMENTS{_METHODS.get(b.kind, '')}"
                add(module, cls, python_name(b.name), f"entry_{b.index}", how, self._docstring(b))

        add(0, -1, "__getattr__", "no_attribute", "ONE_ARGUMENT")
        for i, namespace in enumerate(namespaces):
            add_all(i, -1, self.exports(namespace))
        for i, (cls, case) in enumerate(self.class_rows()):
            members = [] if case or cls.kind == "error" else self.members(cls.path)
            names = {b.name for b in members if b.kind not in ("getter", "setter")}
            for cause, name in (("__next__", "__iter__"), ("__exit__", "__enter__")):
                if cause in names and name not in names:
                    add(-1, i, name, "itself", "NO_ARGUMENTS")
            if cls.kind == "object" and cls.definition.generics:
                add(-1, i, "__class_getitem__", "alias", "ONE_ARGUMENT | OF_ITS_CLASS")
            add_all(-1, i, [b for b in members if b.kind not in ("getter", "setter")])
            sets = {b.name: b.index for b in members if b.kind == "setter"}
            for b in members:
                if b.kind == "getter":
                    name, doc = blood_string(python_name(b.name)), blood_string(b.doc)
                    properties.append(f"PropertyDef {{ cls: {i}, name: c{name}, doc: c{doc} }}")
                    getters.append(_address(f"getter_{b.index}"))
                    setters.append(_address(f"setter_{sets[b.name]}") if b.name in sets else "0")
        drops = [_address(f"drop_{i}") for i in range(len(self.crossing.rooms))]
        yield _constant("METHODS", "MethodDef", methods)
        yield _constant("PROPERTIES", "PropertyDef", properties)
        yield _lookup("method_of(i: u64) -> u64 needs { Entries }", entries)
        yield _lookup("getter_of(i: u64) -> u64 needs { Entries }", getters)
        yield _lookup("setter_of(i: u64) -> u64 needs { Entries }", setters)
        yield _lookup("drop_of(i: u32) -> u64 needs { Entries }", drops)

    def _services(self, wrappers: list[str]) -> Iterator[str]:
        """Generate `extern service` declarations for the bridge's own symbols: `Entries` for the
        C-ABI entry points registered with Python, and `Inner` for the `@export` functions they
        call."""
        types = {kind: _signature(takes, gives) for kind, takes, gives in _ENTRIES.values()}
        entries = {
            "itself": _signature("o: u64, ignored: u64", "u64"),
            "value": _signature("ignored: u64, i: u64", "u64"),
            "no_attribute": _signature("module: u64, name: u64", "u64"),
            "exec": _signature("root: u64", "i32"),
        }
        entries |= {f"drop_{i}": "fn(u64, u64) -> ()" for i in range(len(self.crossing.rooms))}
        inner = []
        for text in wrappers:
            if m := re.search(r"\bpub fn ((entry|getter|setter)_\d+)\(", text):
                entries[m[1]] = types[m[2]]
            elif m := re.search(r"\bpriv fn ((?:pick|call|each)_\d+)\((.*)\) -> u64 {", text):
                inner.append(f'{m[1]}({_flat(m[2])}) -> u64 = "tf_{m[1]}"')
        lines = [
            f'@c_symbol("tf_{name}") fn {name}() -> std.ffi.CFn<{ty}>'
            for name, ty in entries.items()
        ]
        lines.append('@c_symbol("Py_GenericAlias") fn alias() -> std.ffi.CFn<fn(u64, u64) -> u64>')
        yield "\n".join(["extern service Entries {", *indent(lines), "}"])
        yield "\n".join(["extern service Inner {", *(f"    fn {line}" for line in inner), "}"])

    def _shape(self, binding: Binding) -> dict[str, int]:
        """Return the `SHAPED` parameter-layout fields of `Function` (positional-only,
        keyword-only, `*args`, and `**kwargs`)."""
        look = binding.look
        if look is None:
            return {}
        ahead = int(binding.kind == "init")
        places = [binding.order[k] + ahead if k >= 0 else k for k in (look.rest, look.extra)]
        names = ("positional", "named", "rest", "extra")
        values = (look.positional + ahead, look.named + ahead, *places)
        return dict(zip(names, values, strict=True))

    def _label(self, binding: Binding) -> str:
        """The function's name in error messages."""
        if not binding.owner:
            return binding.name
        cls = self.crossing.classes[binding.owner].name
        return cls if binding.kind == "init" else f"{cls}.{binding.name}"

    def _flags(self, binding: Binding) -> Iterator[str]:
        name, function = binding.name, binding.function
        if binding.kind == "method":
            if name in OPERATORS:
                yield "OPERATOR"
            if name in ("__eq__", "__ne__") or name in OPERATORS and name.startswith("__i"):
                yield "REPLACEABLE"
            if name == "__next__" and function.returns.name == "Option":
                yield "NEXT"
            if name == "__exit__" and len(function.params) == 1:
                yield "NO_ARGS"
            if name in ("__getitem__", "__setitem__", "__delitem__") and len(function.params) > 1:
                key = plain(function.params[1].type)
                kinds = [key]
                if self.crossing.kind(key) == "either":
                    kinds = [f.type for case in self.crossing.cases(key) for f in case.fields]
                by_index = any(plain(ty).name in INTS for ty in kinds)
                yield "BY_INDEX" if by_index else "BY_KEY"
            if name in ("__getattr__", "__delattr__"):
                yield "BY_NAME"
        if binding.kind == "class":
            yield "OF_CLASS"
        if binding.look:
            yield "SHAPED"
        if PYTHON in function.needs:
            yield "HOLDS_GIL"
        if any(need in self.catalog.externs for need in function.needs):
            yield "CALLS_C"

    def _docstring(self, binding: Binding) -> str:
        shown = binding.arrange(
            [
                python_name(p.name) + (f"={self.shown(p)}" if p.default else "")
                for _, p in binding.python_params
            ],
            "$self",
        )
        signature = f"{binding.name}({', '.join(shown)})\n--\n\n"
        return signature + "\n\n".join(filter(None, [binding.doc, binding.function.text]))

    def shown(self, param: Param) -> str:
        """A default value in Python syntax, or `...`."""
        return self._constant(plain(param.type), param.default) or "..."

    def _constant(self, ty: Type, default: str) -> str:
        """Returns the Python literal for a Blood default of type `ty`, or `""` if there is none."""
        variant = re.fullmatch(r"(\w*)\.(\w+)(?:\((.*)\))?", default)
        if not variant or variant[1] not in ("", ty.name.rpartition(".")[2]):
            return literal(default)
        kind, given = self.crossing.kind(ty), (variant[3] or "").strip()
        if kind == "option":
            if variant[2] == "None":
                return "None"
            text = self._constant(plain(ty.args[0]), given)
            return "" if text == "None" else text  # `None` would become `.None`, not `.Some(.None)`
        if kind == "either":
            for case, form in zip(self.crossing.cases(ty), self.crossing.forms(ty), strict=True):
                if case.name == variant[2]:
                    field = next((plain(f.type) for f in case.fields), None)
                    text = self._constant(field, given) if field else "None"
                    # The literal must match the variant's own type. For `int | float`, Python's `3`
                    # would become the int variant.
                    return text if text and _FORMS[type(ast.literal_eval(text))] == form else ""
        return ""

    def aliases(self) -> list[tuple[str, Look]]:
        """The enums that cross as a union of Python types."""
        own = [path for path in self.catalog.items if path.startswith(f"{self.package}.")]
        looks = [(path, self.catalog.look(path)) for path in own]
        return [(path, look) for path, look in looks if look and look.kind == "type"]

    def protocols(self) -> list[str]:
        """The traits and services that become a `Protocol` in Python."""
        return [*self.traits, *self.services.used]

    def home(self, path: str) -> str:
        """The namespace of an item, or the root namespace if it's from another package."""
        namespace = path.rpartition(".")[0]
        return namespace if namespace.split(".")[0] == self.package else self.package

    def namespaces(self) -> list[str]:
        """The namespaces of the Python modules, parents first, starting with the package's own."""
        used = {b.namespace for b in self.bindings if not b.owner}
        used |= {c.path.rpartition(".")[0] for c in self.constants if not c.owner}
        used |= {
            c.namespace for c in (*self.crossing.classes.values(), *self.crossing.errors.values())
        }
        used |= {self.home(path) for path in self.protocols()}
        parts = {".".join(n.split(".")[:i]) for n in used for i in range(1, n.count(".") + 2)}
        return sorted(parts | {self.package})

    @property
    def versions(self) -> set[int]:
        """The indexes of the versions of generic functions, which aren't visible in Python."""
        return {v.index for b in self.bindings for v in b.versions}

    def exports(self, namespace: str) -> list[Binding]:
        """The functions of one module, without the versions of generic ones."""
        hidden = self.versions
        return [
            b for b in self.bindings
            if b.namespace == namespace and not b.owner and b.index not in hidden
        ]  # fmt: skip

    def members(self, path: str) -> list[Binding]:
        """The bindings of one class."""
        hidden = self.versions
        return [b for b in self.bindings if b.owner == path and b.index not in hidden]

    def class_rows(self) -> list[tuple[Class, Case | None]]:
        """All classes in index order, with each union followed by a row per variant."""
        rows = []
        everything = [*self.crossing.classes.values(), *self.crossing.errors.values()]
        for cls in sorted(everything, key=lambda c: c.index):
            rows.append((cls, None))
            if cls.kind == "union":
                rows += [(cls, case) for case in cls.definition.cases]
        return rows

    def _shared_as(self, cls: Class, case: Case | None) -> str:
        """The key that extensions use to share this class with each other. Objects that stay in
        Blood can't be shared, since other extensions can't read them."""
        if cls.kind == "object":
            return ""
        definition = cls.definition
        shape = repr(
            (cls.kind, definition.cases, definition.generics, definition.derives, cls.look)
        )
        digest = hashlib.sha256(shape.encode()).hexdigest()[:16]
        return f"{cls.path}{f'.{case.name}' if case else ''} {digest}"


def _constant(name: str, of: str, values: list[str]) -> str:
    """Emit a `priv const` array table in Blood."""
    rows = [f"    {value}," for value in values]
    return "\n".join([f"priv const {name}: [{of}; {len(values)}] = [", *rows, "]"])


def _lookup(
    head: str, values: Iterable[str], keys: Iterable[object] | None = None, other: str = "never()"
) -> str:
    """Emit a `priv fn` lookup matching `i` against `keys` (or sequential indexes by default)."""
    rows = enumerate(values) if keys is None else zip(keys, values, strict=True)
    arms = [f"        {key} => {value}," for key, value in rows]
    return "\n".join([f"priv fn {head} {{", "    match i {", *arms,
                      f"        _ => {other},", "    }", "}"])  # fmt: skip


def _bool(value: bool) -> str:
    return "true" if value else "false"


_METHODS = {"static": " | STATIC", "class": " | OF_ITS_CLASS"}
_ENTERS = "Py, Frame, Slow, Inner"
"""Services needed by the entry-point functions Python calls."""
_ENTRIES = {
    "": ("entry", "o: u64, args: [u64], keywords: u64", "u64"),
    "getter": ("getter", "o: u64, closure: u64", "u64"),
    "setter": ("setter", "o: u64, value: u64, closure: u64", "i32"),
}
"""Entry-point metadata by binding kind: `(prefix, params, return_type)`."""


def _signature(takes: str, gives: str) -> str:
    """Format a Blood `fn(...) -> ...` signature from parameter declarations and a return type."""
    return f"fn({', '.join(p.partition(': ')[2] for p in takes.split(', '))}) -> {gives}"


def _flat(params: str) -> str:
    """Expand slice parameters into raw `(ptr, len)` `u64` pairs for `@export` callers."""
    out = []
    for param in params.split(", "):
        name, _, ty = param.removeprefix("mut ").partition(": ")
        out += [f"{name}: u64", f"{name}_len: u64"] if ty.startswith("[") else [param]
    return ", ".join(out)


def _address(name: str) -> str:
    return f"Entries.{name}().raw()"


def _function(parts: Mapping[str, object]) -> str:
    """Format a `Function` struct literal, overriding defaults with `parts`."""
    fields = {
        "name": "", "flags": 0, "first": 0, "count": 0, "method": "false", "optional": 0,
        "contract": "", "rule": "", "positional": 0, "named": 0, "rest": -1, "extra": -1, **parts,
    }  # fmt: skip
    fields |= {k: f"c{blood_string(str(fields[k]))}" for k in ("name", "contract", "rule")}
    return f"Function {{ {', '.join(f'{k}: {v}' for k, v in fields.items())} }}"


def _wanted(arg: int, code: str, ndim: int, writable: bool = False, dense: bool = False) -> str:
    return (
        f"Wanted {{ arg: {arg}, code: {code}, ndim: {ndim}, writable: {_bool(writable)}, "
        f"dense: {_bool(dense)} }}"
    )


def _grid_service(elements: list[str]) -> str:
    """Generate the `Grid` extern service binding typed wrappers to the runtime's array exports."""
    ops = []
    for ty in elements:
        name = ELEMENTS[ty]
        ops += [
            f"put_{name}(tf: u64, lender: i64, code: u32, xs: [{ty}], offset: u64, shape: [u64], "
            'strides: [i64]) -> u64 = "tf_put_grid"',
            f'address_{name}(xs: [{ty}]) -> u64 = "tf_address"',
            f'copy_{name}(from: u64, count: u64, mut into: [{ty}]) -> bool = "tf_copy_array"',
        ]
    # A layer for a `shareable` service must be usable from any thread.
    return "\n".join(["shareable extern service Grid {", *(f"    fn {op}" for op in ops), "}"])


def _makes(look: Look | None) -> bool:
    """Whether `new` is the constructor, and not renamed by an `@python` line."""
    return look is None or look.name in ("new", "__init__")


def _open_names(ty: Type) -> Iterator[str]:
    """Yields type names in `ty`, skipping closure (`->`) types."""
    if ty.name != "->":
        yield ty.name
        for arg in ty.args:
            yield from _open_names(arg)


def _slice_axes(params: tuple[Param, ...], i: int) -> int:
    """Returns 2 if slice parameter `i` is followed by `nd.Layout2`, otherwise 1."""
    after = plain(params[i + 1].type).name if i + 1 < len(params) else ""
    return 2 if after == "nd.Layout2" else 1


def _range(slot: int) -> list[str]:
    """Address and length expressions for an array slot's elements."""
    return [f"arrays[{slot}].data", f"arrays[{slot}].length"]


def _grid(name: str, slot: int) -> tuple[list[str], list[str]]:
    """Call arguments and `@export` parameters for an array slot's offset, shape, and strides."""
    at = f"arrays[{slot}]"
    dims = f"{at}.ndim"
    passed = [f"{at}.offset", f"{at}.shape", dims, f"{at}.strides", dims]
    return passed, [f"{name}_offset: u64", f"{name}_shape: [u64]", f"{name}_strides: [i64]"]


def _layout_fields(layout: str, name: str) -> str:
    if layout == "nd.Layout1":
        return (
            f"{layout} {{ offset: {name}_offset, len: {name}_shape[0], stride: {name}_strides[0] }}"
        )
    return (
        f"{layout} {{ offset: {name}_offset, rows: {name}_shape[0], cols: {name}_shape[1], "
        f"row_stride: {name}_strides[0], col_stride: {name}_strides[1] }}"
    )


def _owned(ty: Type) -> Type:
    """The owned type that can be borrowed as a `ty`."""
    ty = plain(ty)
    return replace(ty, name="Vec") if ty.name == "[]" else ty


_TOKEN = re.compile(
    r'\0[^\0]*\0|(?:c"|"(?!\$\{))(?:\\.|[^"\\])*"|"\$\{|}"|[][(){}]|(?<=\w)<|(?<=[\w>)\]])>|'
    r"(?P<returns>->\s*)?(?<!\w)(?P<raw>r#)?(?P<name>[A-Za-z_]\w*)(?P<rest>(?:\.(?:r#)?\w+)*)"
    r"(?=\s*(?P<next>[:,}])|(?P<function>[(<])|)"
)
_WORDS = {*KEYWORDS, *SCALARS, "str", "signal_safe"}


def _renamed(source: str, items: Mapping[str, dict]) -> str:
    """Add one or more `_` to bridge variables that share a name with a package in `items`.

    A variable hides a package with the same name, and Blood has no other way to refer to it.
    Code inside `USER` markers is copied unchanged, with the markers removed."""
    packages = {path.partition(".")[0] for path in items if not path[0].isupper()}
    types = {path for path, item in items.items() if item["kind"] not in ("fn", "const")}
    # More trailing underscores than any package has, so renamed variables can't hide one either.
    suffix = "_" * (1 + max((len(p) - len(p.rstrip("_")) for p in packages), default=0))
    out: list[str] = []
    end = 0
    after_type = False
    brackets: list[tuple[bool, bool]] = []
    """For each open bracket, whether it encloses struct fields, and whether it is a `<...>` type
    argument list that struct fields can follow."""
    for token in _TOKEN.finditer(source):
        space, text = source[end : token.start()], token[0]
        before, name, rest = space.rstrip(), token["name"], token["rest"]
        is_type = False
        if text in ("(", "[", "{", "<", '"${'):
            brackets.append((text == "{" and after_type and not before, text == "<" and after_type))
        elif text in (")", "]", "}", ">", '}"'):
            is_type = brackets.pop()[1]
        elif text[0] == USER:
            text = text[1:-1]
        elif name:
            parts = [name, *rest.replace("r#", "").split(".")[1:]]
            paths = {".".join(parts[:i]) for i in range(2, len(parts) + 1)}
            in_struct = bool(brackets) and brackets[-1][0]
            is_path = bool(paths & types)
            is_field = before[-1:] == "." and before[-2:] != ".."
            is_label = in_struct and token["next"] == ":"
            is_word = token["raw"] or name in _WORDS or token["function"] and not rest
            if name in packages and not (is_path or is_field or is_label or is_word):
                is_both = in_struct and token["next"] and (before[-1:] == "," or out[-1] == "{")
                text = f"{name}: {name}{suffix}" if is_both else f"{name}{suffix}{rest}"
            is_case = before[-2:] == " ."
            is_type = is_path or is_case or re.search(r"\b[A-Z]", name + rest) is not None
            is_type = is_type and not token["returns"]
        after_type = is_type
        out += [space, text]
        end = token.end()
    return "".join(out) + source[end:]


def literal(default: str) -> str:
    """A Blood literal in Python syntax, or an empty string for any other expression."""
    fixed = {"true": "True", "false": "False", ".None": "None", "[]": "[]"}
    if default in fixed:
        return fixed[default]
    if m := re.fullmatch(r"(-?)\s*(\d[\d_]*(?:\.\d+)?(?:[eE][-+]?\d+)?)(?:[iuf]\d+)?", default):
        return m[1] + m[2]
    if re.fullmatch(r'"[^"\\$]*"', default):
        return default
    return ""


_FORMS = {
    type(None): ".None",
    bool: ".Bool",
    int: ".Int",
    float: ".Float",
    str: ".Str",
    list: ".List",
}
"""Runtime `Form` variant for each Python literal type supported by `literal`."""

_HERE = Path(__file__).parent
