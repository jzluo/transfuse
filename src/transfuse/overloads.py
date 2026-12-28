"""Choose the overloads that describe a function in a type stub.

Versions of a generic function that differ only by a type share an overload using a `TypeVar`. When
all array arguments match a single version's dtype, the overload gives an exact return type; for
lists, mixed dtypes, or other inputs, a fallback overload has `Any` in its return type.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING

from .bridge import Binding
from .crossing import innermost, plain
from .signature import Param, Type
from .versions import Choice, deciders, default, is_usual

if TYPE_CHECKING:
    from .declare import Names

OPEN = "$"
"""Placeholder `Type` name for a type parameter; `args[0]` holds its concrete type (when single),
and `source` holds its spelling in type hints, such as a `TypeVar`."""
ANYTHING = Type(OPEN, (Type("?"),), "Any")
"""Placeholder for a type parameter that can represent multiple types."""

_MARK = re.compile("\1([^\1\2]*)\2([^\1]*)\1")
"""Matches a part of a hint that depends on a type parameter. The groups are the parameter's name
and the text of that part."""
_NUMBERS = ("np.float64", "np.float32", "np.complex128", "np.complex64")
_FAMILIAR = {
    _NUMBERS: "Scalar",
    _NUMBERS[:2]: "Real",
    _NUMBERS[2:]: "Complex",
    _NUMBERS[::2]: "Double",
    _NUMBERS[1::2]: "Single",
}
"""Names for type variables with these constraints. Others are named after the type parameter."""
_SCALARS = {"float": ("np.float32",), "complex": ("np.float32", "np.complex64")}
"""NumPy scalar types that don't widen float32/complex64 arrays and don't subclass
`float`/`complex`."""
_ANY_SCALARS = {
    "float": ("np.floating[Any]", "np.integer[Any]", "np.bool_"),
    "complex": ("np.number[Any]", "np.bool_"),
    "int": ("np.integer[Any]",),
}
"""All NumPy scalar types accepted for `Any`-returning overloads (some, like `np.float64` or
`np.int64`, widen a float32 array)."""
_INHERITED = ("__eq__", "__ne__", "__hash__", "__str__", "__repr__")
"""Methods inherited from `object`, whose `self` annotation can't be narrowed."""


@dataclass(frozen=True)
class Overload:
    hints: tuple[str, ...]
    """The type hints of the parameters after `self`."""
    returns: str
    this: str = "self"
    """The `self` parameter text (plain `self` or a narrowed `self: ...`)."""
    given: tuple[int, ...] = ()
    """Indices of parameters that are required in this overload although they have a default."""


@dataclass(frozen=True)
class _Argument:
    param: Param
    kind: str = ""
    """How this parameter participates in version selection:

    - `object`: required, and narrows versions first, because objects are never converted
    - `array`: its dtype participates in `result_type`
    - `number`: participates too, though plain Python numbers don't widen array dtypes
    - `mixed`: contains numbers whose dtypes aren't visible in the parameter hint
    - empty: doesn't affect the version, except through optional objects and objects in containers
    """
    hint: str = ""
    """The hint in the `@python` line."""
    each: bool = False
    """Whether this parameter is `*args` or `**kwargs`. Its hint is then for a single item."""


@dataclass(frozen=True)
class _Row:
    """Type hints for one version. `_MARK` matches the parts that depend on a type parameter."""

    hints: tuple[str, ...]
    returns: str
    choice: Choice

    @property
    def marks(self) -> dict[str, str]:
        """Maps each marked type parameter to its text in the hints. Parameter hints come before the
        return hint."""
        return dict(_MARK.findall("\n".join([*self.hints, self.returns])))

    def open(self, variables: dict[str, str]) -> tuple[str, ...]:
        """Returns the parameter hints and the return hint with `variables` in place of type
        parameters, and without the other marks."""

        def spell(mark: re.Match) -> str:
            return f"\1{variables[mark[1]]}\1" if mark[1] in variables else mark[2]

        return tuple(_MARK.sub(spell, text) for text in (*self.hints, self.returns))


def overloads(binding: Binding, names: Names) -> list[Overload]:
    """The overloads of a function, in the order in which type checkers try them."""
    versions = binding.versions or (binding,)
    spread = tuple(filter(names.bridge.spreads, versions)) if names.bridge.numpy else ()
    found = []
    for arrays in (False, True) if spread else (False,):
        if arrays and binding.versions:
            binding = replace(binding, versions=spread)
        hints = _Hints(binding, names, arrays)
        i = hints.optional
        if i >= 0 and not any(argument.param.default for argument in hints.arguments[:i]):
            found += _Hints(binding, names, arrays, needed=i).overloads()
        found += hints.overloads()
    return found


def single(binding: Binding, names: Names) -> Overload:
    """Combines all versions into one overload, because a property can't have several."""
    hints = _Hints(binding, names)
    found = hints.overloads()
    if len(found) == 1:
        return found[0]
    returns = {overload.returns for overload in found}
    params = tuple(map(union, zip(*(overload.hints for overload in found), strict=True)))
    return Overload(params, min(returns) if len(returns) == 1 else hints.result({}))


def unmarked(hint: str) -> str:
    return _MARK.sub(r"\2", hint)


def union(hints: Iterable[str]) -> str:
    """Joins `hints` into a deduplicated `|` union, with `None` last."""
    parts: dict[str, None] = {}
    for hint in hints:
        depth, part = 0, ""
        for piece in re.split(r"( \| |[\[\]])", f"{hint} | "):
            depth += (piece == "[") - (piece == "]")
            if piece == " | " and depth == 0:
                parts[part], part = None, ""
            else:
                part += piece
    return " | ".join(sorted(parts, key=lambda part: part == "None"))


class _Hints:
    """Builds stub overloads for a binding.

    When `arrays` is true, numeric parameters and return types become arrays for broadcasting.
    When `needed >= 0`, that optional object parameter is treated as required to produce overloads
    for calls that pass it."""

    def __init__(self, binding: Binding, names: Names, arrays: bool = False, needed: int = -1):
        self.binding = binding
        self.names = names
        crossing, self.catalog = names.bridge.crossing, names.bridge.catalog
        generics = self.catalog.bounds(binding.function.generics, binding.namespace)
        self.numbers = names.bridge.numbers(binding)
        self.linked = deciders(generics, self.numbers)
        self.choices = binding.choices or [{}]

        def many(ty: Type) -> Type:
            numbers = all(crossing.element(ty.substitute(c)) for c in self.choices)
            return Type("nd.ArrayN", (ty,)) if arrays and numbers else ty

        self.returns = many(plain(binding.function.returns))
        self.given = ""
        """The hint for the result in the `@python` line."""
        given = [_Argument(replace(p, type=many(p.type))) for _, p in binding.python_params]
        self.is_method = binding.bound and binding.kind != "init"
        if look := binding.look:
            ahead = int(self.is_method)
            for at in (look.rest, look.extra):
                if at >= 0:
                    k = binding.order[at] - ahead
                    given[k] = replace(given[k], each=True)
            for at, hint in {} if arrays else look.hints.items():
                if at == -1:
                    self.given = hint
                elif at >= ahead:
                    k = binding.order[at] - ahead
                    given[k] = replace(given[k], hint=hint)
        if self.is_method:
            given.insert(0, _Argument(binding.function.params[0]))
        if needed >= 0:
            given[needed] = _needed(given[needed])
        self.needed = needed
        self.arguments = [replace(argument, kind=self._kind(argument)) for argument in given]
        self.objects = [
            name
            for argument in self.arguments
            if argument.kind == "object"
            for name in self._parameters(argument.param.type)
        ]
        """Type parameters fixed by required object arguments."""
        self.known = [
            *self.objects,
            *(
                name
                for argument in self.arguments
                if argument.kind == "array" and argument.param.mode == "mut"
                for name in self._parameters(argument.param.type)
            ),
        ]
        """Type parameters fixed by objects or `mut` arrays."""
        self.deciding = [
            argument
            for argument in self.arguments
            if argument.kind in ("array", "number", "mixed")
            and self._links(argument.param.type) & self._links(self.returns)
            and (argument.param.mode == "mut" or not self._decide(self.known, argument.param.type))
        ]
        """Numeric arguments that can still affect the return type."""
        self.has_one_result = len({unmarked(self.result(choice)) for choice in self.choices}) == 1
        sure = [
            name
            for argument in self.arguments
            if argument.kind in ("object", "array")
            for name in self._parameters(argument.param.type)
        ]
        self.optional = -1
        """Index of an optional object parameter that affects the return type, or -1."""
        for i, argument in enumerate(self.arguments):
            if (
                not (argument.kind or self.has_one_result)
                and self._kind(_needed(argument)) == "object"
                and not self._decide(sure, argument.param.type)
                and self._links(argument.param.type) & self._links(self.returns)
            ):
                self.optional = i
                break

    def _parameters(self, ty: Type) -> list[str]:
        """Type parameters of this binding that appear in `ty`."""
        return [name for name in self.linked if name in ty.names]

    def _links(self, ty: Type) -> int:
        """Bit mask of numeric type parameters linked to any type parameter in `ty`."""
        links = 0
        for name in self._parameters(ty):
            links |= self.linked[name]
        return links

    def _decide(self, names: list[str], ty: Type) -> bool:
        """Whether the values of `names` uniquely determine `ty` across all versions."""
        found = {(tuple(c[name] for name in names), ty.substitute(c)) for c in self.choices}
        return len(found) == len({types for types, _ in found})

    def _kind(self, argument: _Argument) -> str:
        ty = plain(argument.param.type)
        if (plain(ty.args[0]) if ty.name == "Option" else ty).name in self.linked:
            return "number"
        inner = innermost(ty)
        while inner.name in ("Vec", "[]"):
            inner = innermost(inner)
        if inner.name in self.linked:
            return "mixed" if argument.each else "array"
        places = {place for name in self.linked for place in self.names.places(ty, name)}
        if "value" in places:
            return "mixed"
        if "array" in places:
            return "array"
        kind = self.names.bridge.crossing.kind(ty.substitute(self.choices[0]))
        return "object" if places and kind == "object" and not argument.param.default else ""

    def overloads(self) -> list[Overload]:
        kinds = {argument.kind for argument in self.deciding}
        rows = [self._row(choice) for choice in self.choices]
        plain: list[Overload] = []  # overloads accepting only plain Python numbers
        if self.optional >= 0:
            found = self._wide()
        elif not kinds:
            found = self._with_unknown(self._merge(rows))
        elif kinds == {"number"}:
            usual = {row.hints: self._usual(row) for row in rows}
            found = self._with_unknown(self._merge([*usual.values()], exact=True))
            if any(row.returns != usual[row.hints].returns for row in rows):
                plain, found = found, self._wide()
        else:
            found = self._wide()
            if self.has_one_result:
                returns = unmarked(rows[0].returns)
                found = [replace(overload, returns=returns) for overload in found]
            elif "mixed" not in kinds:
                found = [*self._exact(), *found]
        out: dict[tuple[str, ...], Overload] = {}
        for overload in (*plain, *map(self._with_scalars, found)):
            same = out.setdefault(overload.hints, overload)
            if overload.returns != same.returns:
                out[overload.hints] = replace(same, returns=self.result({}))
        given = (self.needed,) if self.needed >= 0 else ()
        return [
            self._with_self(replace(overload, given=(*overload.given, *given)))
            for overload in out.values()
        ]

    def _wide(self) -> list[Overload]:
        """Fallback overloads accepting any convertible numeric or array input."""
        return self._merge([self._row(choice, wide=True) for choice in self.choices])

    def _usual(self, row: _Row) -> _Row:
        """Returns `row` with the return type chosen for plain Python numbers among compatible
        versions taking the same objects."""
        fixed, names = set(), set()
        for argument in self.arguments:
            found = self._parameters(argument.param.type)
            (names if argument.kind == "number" else fixed).update(found)
        left = [
            choice
            for choice in self.choices
            if all(self._holds(choice[name], row.choice[name]) for name in names)
            and all(choice[name] == row.choice[name] for name in fixed)
        ]
        usual = default(self.catalog, left, self.numbers)
        return replace(row, returns=self.result(usual), choice=usual)

    def _holds(self, ty: Type, other: Type) -> bool:
        """Whether `ty` can hold `other`'s kind of number. A `complex` can hold a `float`."""
        kinds = self.names.hint(other), self.names.hint(ty)
        return kinds[0] == kinds[1] or kinds == ("float", "complex")

    def _with_scalars(self, overload: Overload) -> Overload:
        """Adds NumPy scalars to the scalar hints in `overload`: `_ANY_SCALARS` if they can't change
        the return type, and otherwise only `_SCALARS`."""
        if not self.names.bridge.numpy:
            return overload
        is_sure = self.has_one_result or overload.returns == self.result({})

        def widen(hint: str, argument: _Argument) -> str:
            is_number = argument.kind == "number" or argument.kind and argument.each
            if argument.hint or not is_number:
                return hint
            some = _ANY_SCALARS if is_sure or argument not in self.deciding else _SCALARS
            parts = hint.split(" | ")
            kinds = [kind for kind in ("complex", "float", "int") if kind in parts]
            known = some.get(kinds[0], ()) if kinds else ()
            return union([*parts, *known])

        hints = map(widen, overload.hints, self.arguments)
        return replace(overload, hints=tuple(hints))

    def _with_self(self, overload: Overload) -> Overload:
        """Extracts the `self` annotation (using the constructed type for `__init__`, returning
        `None`)."""
        this, others, returns = overload.returns, overload.hints, "None"
        if self.is_method:
            (this, *others), returns = others, overload.returns
        elif self.binding.kind != "init":
            return overload
        cls = self.names.bridge.crossing.classes[self.binding.owner]
        known = this in (self.names.name(cls), self.names.this(cls))
        # Keep `self: Cls[Any]` on `__init__`, so that type checkers know what it constructs.
        known |= self.is_method and re.fullmatch(r"\w+\[Any(, Any)*\]", this) is not None
        plain = known or self.binding.name in _INHERITED
        given = tuple(k - int(self.is_method) for k in overload.given)
        return Overload(tuple(others), returns, "self" if plain else f"self: {this}", given)

    def _row(self, choice: Choice, wide: bool = False) -> _Row:
        """Builds the hints for the version `choice`. When `wide` is true, numbers and arrays can
        have the types of any version, and return dtypes that aren't fixed become `Any`."""
        hints = []
        if wide:
            choice = {n: ty for n, ty in choice.items() if self._decide(self.objects, Type(n))}
        for argument in self.arguments:
            if argument.kind in ("", "object"):
                hint = self._hint(argument, choice)
            elif argument in self.deciding and not wide:
                hint = self._hint(argument, choice, exact=True)
            elif not wide and self._decide(self.known, argument.param.type):
                hint = self._hint(argument, choice)
            else:
                hint = union(unmarked(self._hint(argument, other)) for other in self.choices)
            hints.append(hint)
        return _Row(tuple(hints), self.result(choice), choice)

    def _hint(self, argument: _Argument, choice: Choice, exact: bool = False) -> str:
        """Formats `argument`'s type hint for `choice`. When `exact` is true, array parameters
        require `choice`'s exact dtype."""
        if argument.hint:
            return argument.hint
        ty = self._opened(argument.param.type, choice)
        if argument.each:
            ty = plain(ty).args[-1]
        return self.names.accepts(replace(argument.param, type=ty), exact)

    def result(self, choice: Choice) -> str:
        if self.given:
            return self.given
        if self.binding.kind == "class" and self.returns == Type(self.binding.owner):
            return "Self"
        return self.names.hint(self._opened(self.returns, choice))

    def _opened(self, ty: Type, choice: Choice) -> Type:
        """Returns `ty` with the types in `choice` for its type parameters, marked for `_MARK`. Type
        parameters that aren't in `choice` become `ANYTHING`."""
        types = dict.fromkeys(self.linked, ANYTHING)
        for name, of in choice.items():
            types[name] = Type(OPEN, (of,), f"\1{name}\2{self.names.argument(of)}\1")
        return ty.substitute(types)

    def _exact(self) -> list[Overload]:
        """Overloads for arrays whose dtype matches a supported version.

        Type checkers treat `np.float64` as `float`, even though it promotes a float32 array to
        float64, so wider-scalar overloads come first. If an earlier parameter has a default,
        Python syntax forbids making the scalar parameter required, so smaller-dtype exact
        overloads are omitted."""
        found, unsaid = [], []
        for i, argument in enumerate(self.arguments):
            if argument not in self.deciding or argument.kind != "number":
                continue
            [name], rows = self._parameters(argument.param.type), []
            for choice in self.choices:
                same = [c for c in self.choices if all(c[n] == choice[n] for n in self.known)]
                large = [c for c in same if is_usual(self.catalog, c[name])]
                if choice in large or not any(self._holds(c[name], choice[name]) for c in large):
                    continue
                exact, wide = self._row(choice).hints, self._row(choice, wide=True).hints
                numbers = [argument.kind == "number" for argument in self.arguments]
                hints = [b if n else a for a, b, n in zip(exact, wide, numbers, strict=True)]
                hints[i] = union(["np.float64", *(self.names.argument(c[name]) for c in large)])
                results = {unmarked(self.result(c)) for c in large}
                # Another argument's number can be too wide for the large versions, such as a
                # complex number.
                sure = sum(numbers) == 1 or all(
                    any(self._holds(c[name], other[name]) for c in large) for other in same
                )
                returns = min(results) if len(results) == 1 and sure else self.result({})
                rows.append(_Row(tuple(hints), returns, choice))
            if any(argument.param.default for argument in self.arguments[:i]):
                unsaid += [row.choice for row in rows]
            else:
                found += [replace(o, given=(i,)) for o in self._merge(rows, exact=True)]
        rows = [self._row(choice) for choice in self.choices if choice not in unsaid]
        return self._with_unknown(self._merge(rows, exact=True), found)

    def _with_unknown(
        self, found: list[Overload], ahead: Iterable[Overload] = ()
    ) -> list[Overload]:
        """Prepends an overload using `Never` (e.g. `NDArray[Never]`) when later overloads have
        differing return types, so `Any`-typed arguments don't match the first concrete
        overload."""

        def close(text: str) -> str:
            return re.sub(r"\w+", lambda m: "Any" if m[0] in self.names.variables else m[0], text)

        def spell(mark: re.Match) -> str:
            return "Never" if self.linked[mark[1]] & links or mark[1] in used else "Any"

        links, used = self._links(self.returns), self._parameters(self.returns)
        exact, wide = self._row(self.choices[0]).hints, self._row(self.choices[0], wide=True).hints
        hints = [
            _MARK.sub(spell, a) if _MARK.search(a) else b for a, b in zip(exact, wide, strict=True)
        ]
        found = [*ahead, *found]
        if len({close(overload.returns) for overload in found}) > 1 and "Never" in str(hints):
            found.insert(0, Overload(tuple(hints), self.result({})))
        return found

    # Merging versions.

    def _merge(self, rows: list[_Row], exact: bool = False) -> list[Overload]:
        """Merges `rows` into as few overloads as possible. When `exact` is true, no overload may
        accept a combination of types absent from `rows`."""
        found, left = {}, rows
        while left:
            groups: dict[tuple, list[_Row]] = {}
            for row in left:
                for variables in _variables(row):
                    key = (tuple(variables.items()), row.open(variables))
                    groups.setdefault(key, []).append(row)
            (variables, _), group = max(
                (kv for kv in groups.items() if not exact or _is_complete(dict(kv[0][0]), kv[1])),
                key=lambda kv: len(kv[1]),
            )
            found[rows.index(group[0])] = self._share(group, dict(variables))
            left = [row for row in left if row not in group]
        return [overload for _, overload in sorted(found.items())]

    def _share(self, group: list[_Row], variables: dict[str, str]) -> Overload:
        """Combines `group` into one overload by replacing the type parameters in `variables` with
        shared `TypeVar`s or unions."""
        texts, own = group[0].open(variables), self._class_variables(group, variables)
        spelled = {}
        for name in dict.fromkeys(variables.values()):
            uses = "".join(texts).count(f"\1{name}\1")
            types = tuple(sorted({row.marks[name]: None for row in group}, key=_place))
            if len(types) == 1:
                spelled[name] = types[0]
            elif name in own:
                spelled[name] = own[name] if uses > 1 else "Any"
            elif uses == 1 and f"NDArray[\1{name}\1]" in "".join(texts):
                spelled[name] = " | ".join(types)
            else:
                own_name, of = _FAMILIAR.get(types, name), ", ".join(types)
                spelled[name] = self.names.variable(own_name, of, spelled.values())
        *hints, returns = (re.sub("\1(.*?)\1", lambda m: spelled[m[1]], text) for text in texts)
        return Overload(tuple(hints), returns)

    def _class_variables(self, group: list[_Row], variables: dict[str, str]) -> dict[str, str]:
        """Maps type parameters to an argument class's `TypeVar`s when `group` covers every
        reachable version of that class and none of the parameters appear in arrays."""
        crossing, spelled = self.names.bridge.crossing, {}
        types = [self.returns, *(argument.param.type for argument in self.arguments)]
        for ty in (ty for argument in types[1:] for ty in crossing.objects_in(argument)):
            names = [arg.name for arg in ty.args]
            every = {kind for kind in crossing.made if kind.name == ty.name}
            if (
                all(variables.get(name) == name for name in names)
                and {ty.substitute(row.choice) for row in group} == every
                and not any("array" in self.names.places(t, name) for t in types for name in names)
            ):
                spelled |= zip(names, self.names.class_variables(ty.name), strict=True)
        return spelled


def _needed(argument: _Argument) -> _Argument:
    """Returns `argument` made required, unwrapping `Option` and clearing its default."""
    ty = plain(argument.param.type)
    ty = ty.args[0] if ty.name == "Option" else ty
    return replace(argument, param=replace(argument.param, type=ty, default=""))


def _place(ty: str) -> int:
    """Sort key that puts the types in `_NUMBERS` first, in that order."""
    return _NUMBERS.index(ty) if ty in _NUMBERS else len(_NUMBERS)


def _variables(row: _Row) -> Iterable[dict[str, str]]:
    """Candidate `TypeVar` groupings for `row`: one variable per input type parameter, one for a
    single input parameter, or one shared by all type parameters with the same concrete type."""
    given = _Row(row.hints, "", row.choice).marks
    ways = [{name: name for name in given}, *({name: name} for name in given)]
    for of in given.values():
        same = [name for name, other in row.marks.items() if other == of]
        ways.append(dict.fromkeys(same, same[0]))
    return {tuple(way.items()): way for way in ways}.values()


def _is_complete(variables: dict[str, str], group: list[_Row]) -> bool:
    """Whether `group` contains every combination of concrete types taken by `variables`."""
    names = [*dict.fromkeys(variables.values())]
    found = {tuple(row.marks[name] for name in names) for row in group}
    return len(found) == prod(len(set(types)) for types in zip(*found, strict=True))
