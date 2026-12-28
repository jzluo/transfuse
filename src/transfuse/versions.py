"""Find the versions of a generic function (the concrete types for its type parameters).

A parameter bounded by `nd.Real` or `nd.Scalar` ranges over the matching float and complex types. A
parameter inside a Blood-backed object type ranges over the versions reachable from Python. Other
parameters follow from trait bounds: given `impl Native<Wide> for f64`, the bound `T: Native<N>`
binds `N` to `Wide` when `T` is `f64`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import count

from .catalog import Catalog
from .signature import Generics, Type

GENERIC_OVER = {
    "nd.Real": ("f64", "f32"),
    "nd.Scalar": ("f64", "f32", "nd.Complex128", "nd.Complex64"),
}
"""The numeric trait bounds and the types that each one covers. The default type comes first."""
USUAL = ("f64", "nd.Complex128")
"""Default numeric types when no argument carries an explicit dtype."""
RANKED = (
    *("bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "f16", "f32", "f64"),
    *("nd.Complex64", "nd.Complex128", "nd.DateTime64", "nd.TimeDelta64"),
)
"""Array element types in ranking order, from narrowest to widest."""
_MAX_DEPTH = 32
"""Maximum recursion depth when following transitive trait bounds."""

Choice = Mapping[str, Type]
"""Mapping from type parameter name to its concrete `Type`."""


class TooManyVersions(Exception):
    pass


@dataclass(frozen=True)
class Goal:
    """A trait bound to satisfy: `owner` must implement `trait`."""

    owner: Type
    trait: Type
    depth: int = 0


MADE = Type("made")
"""Sentinel `Goal.trait` matching `owner` against reachable Blood-backed object types."""


@dataclass
class _Search:
    catalog: Catalog
    made: Iterable[Type]
    names: set[str]
    """All type-parameter names in scope, including fresh names introduced from `impl`s."""
    fresh: Iterator[int] = field(default_factory=count)

    def solve(self, goals: Sequence[Goal], chosen: Choice) -> Iterator[Choice]:
        """Yields type assignments satisfying all `goals`. A goal whose types are all unknown waits
        for other goals to constrain them."""
        goals = [Goal(fill(g.owner, chosen), fill(g.trait, chosen), g.depth) for g in goals]
        first = [g for g in goals if g.trait == MADE or g.trait.name in GENERIC_OVER]
        ready = first or [g for g in goals if not self._is_open(g)]
        if not ready:
            yield chosen
            return
        goal = ready[0]
        rest = [g for g in goals if g is not goal]
        for more, found in self._ways(goal, chosen):
            yield from self.solve([*rest, *more], found)

    def _is_open(self, goal: Goal) -> bool:
        """Whether `goal.owner` and all `goal.trait.args` are still unbound type parameters."""
        return all(ty.name in self.names for ty in (goal.owner, *goal.trait.args))

    def _ways(self, goal: Goal, chosen: Choice) -> Iterator[tuple[list[Goal], Choice]]:
        """Yields `(subgoals, chosen)` pairs for every way to satisfy `goal`."""
        if goal.trait == MADE or goal.trait.name in GENERIC_OVER:
            numbers = map(Type, GENERIC_OVER.get(goal.trait.name, ()))
            for ty in self.made if goal.trait == MADE else numbers:
                if (found := self._match(goal.owner, ty, chosen)) is not None:
                    yield [], found
            return
        if not self.catalog.lists_impls(goal.trait.name, goal.owner):
            if self.catalog.can_implement(goal.owner, goal.trait.name):
                yield [], chosen
            return
        impls = self.catalog.impls(goal.trait.name)
        for impl in impls if goal.depth < _MAX_DEPTH else ():
            own = {name: Type(f"{name}'{next(self.fresh)}") for name, _ in impl.generics}
            self.names |= {ty.name for ty in own.values()}
            pairs = zip((goal.owner, *goal.trait.args), (impl.owner, *impl.trait.args), strict=True)
            found = self._match_all(((ty, given.substitute(own)) for ty, given in pairs), chosen)
            if found is not None:
                yield bounds(impl.generics, own, goal.depth + 1), found

    def _match(self, a: Type, b: Type, chosen: Choice) -> Choice | None:
        """Unifies `a` and `b` under `chosen`, or returns `None` on conflict."""
        a, b = fill(a, chosen), fill(b, chosen)
        if a == b:
            return chosen
        for name, ty in ((a.name, b), (b.name, a)):
            if name in self.names:  # a type can't contain itself
                return None if name in ty.names else {**chosen, name: ty}
        if (a.name, len(a.args), a.source) != (b.name, len(b.args), b.source):
            return None
        return self._match_all(zip(a.args, b.args, strict=True), chosen)

    def _match_all(self, pairs: Iterable[tuple[Type, Type]], chosen: Choice) -> Choice | None:
        for a, b in pairs:
            found = self._match(a, b, chosen)
            if found is None:
                return None
            chosen = found
        return chosen


def bounds(generics: Generics, names: Choice, depth: int = 0) -> list[Goal]:
    """Builds `Goal`s for `generics`, substituting `names` for its type parameters."""
    return [
        Goal(names[name], trait.substitute(names), depth)
        for name, some in generics
        for trait in some
    ]


def fill(ty: Type, chosen: Choice) -> Type:
    """Recursively substitutes type parameters in `ty` using `chosen`."""

    def value(part: Type) -> Type:
        return fill(chosen[part.name], chosen) if part.name in chosen else part

    return ty.map(value)


def find_versions(
    catalog: Catalog, generics: Generics, more: Iterable[Goal], made: Iterable[Type], most: int
) -> list[Choice] | None:
    """Returns all type assignments for `generics` satisfying its bounds and `more`, or None if any
    type parameter remains unconstrained. `made` lists reachable Blood-backed generic object types.
    Raises `TooManyVersions` if more than `most` versions exist."""
    names = [name for name, _ in generics]
    search = _Search(catalog, made, set(names))
    out: list[Choice] = []
    goals = [*bounds(generics, {name: Type(name) for name in names}), *more]
    for chosen in search.solve(goals, {}):
        version = {name: fill(Type(name), chosen) for name in names}
        if any(ty.names & search.names for ty in version.values()):
            return None
        if version not in out:
            out.append(version)
        if len(out) > most:
            raise TooManyVersions
    return out


def bounded(generics: Generics) -> list[str]:
    """Type parameters bounded by `nd.Real` or `nd.Scalar`."""
    return [name for name, some in generics if any(trait.name in GENERIC_OVER for trait in some)]


def numbers(catalog: Catalog, generics: Generics, choices: Sequence[Choice]) -> list[str]:
    """Type parameters that resolve to an array element type in every choice, `bounded` first."""
    first = bounded(generics)
    rest = [name for name, _ in generics if name not in first]
    is_number = {n: all(catalog.number(c[n]).name in RANKED for c in choices) for n in rest}
    return [*first, *(name for name in rest if is_number[name])]


def size(catalog: Catalog, choice: Choice, names: Iterable[str]) -> list[int]:
    """A sort key that puts choices with smaller types for `names` first."""
    return [RANKED.index(catalog.number(choice[name]).name) for name in names]


def is_usual(catalog: Catalog, ty: Type) -> bool:
    return catalog.number(ty).name in USUAL


def default(catalog: Catalog, choices: Sequence[Choice], names: Sequence[str]) -> Choice:
    """Returns the default version in `choices`. It has `USUAL` types for as many of `names` as
    possible, and then the smallest types."""
    for name in names:
        choices = [c for c in choices if is_usual(catalog, c[name])] or choices
    return min(choices, key=lambda choice: size(catalog, choice, names))


def deciders(generics: Generics, order: Sequence[str]) -> dict[str, int]:
    """Maps each type parameter to a bit mask of parameters in `order` transitively linked to it by
    trait bounds. Parameters in `order` appear first in the returned dict."""
    out = {name: 1 << i for i, name in enumerate(order)}
    out |= {name: 0 for name, _ in generics if name not in out}
    links = []
    for name, some in generics:
        links += [(name, other) for trait in some for other in trait.names if other in out]
    for _ in links:
        for a, b in links:
            out[a] = out[b] = out[a] | out[b]
    return out
