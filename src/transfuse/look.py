"""Read `@python` lines, which say in a doc comment how something looks from Python.

Each is a Python declaration without its body, the word `skip`, the word `text` and a class that can
be made from a value's text, or the word `raise` and an exception class:

    /// How far apart two places are.
    /// @python def distance(a, b, /, *, unit)
    pub fn between(a: Point, b: Point, unit: str = "m") -> f64
"""

from __future__ import annotations

import ast
import builtins
import re
from dataclasses import dataclass, field

_MARK = "@python"


class LookError(Exception):
    """An `@python` line isn't valid."""


@dataclass(frozen=True)
class Look:
    """What an `@python` line says about a function or a type."""

    source: str
    kind: str
    """`def`, `class`, `type`, `text`, `raise` or `skip`."""
    name: str = ""
    params: tuple[str, ...] = ()
    positional: int = 0
    """How many of the parameters are positional-only."""
    named: int = 0
    """How many come before the keyword-only ones."""
    rest: int = -1
    """The index of `*args`, or -1."""
    extra: int = -1
    """The index of `**kwargs`, or -1."""
    hints: dict[int, str] = field(default_factory=dict)
    """The type hints written for parameters, and for the result at -1."""
    role: str = ""
    """`property`, `setter`, `classmethod`, `staticmethod`, or empty."""
    waits: bool = False
    """Whether it is an `async def`."""
    bases: tuple[str, ...] = ()
    frozen: bool = False
    alias: tuple[str, ...] = ()
    """The types in a `type` line."""

    def without_first(self) -> Look:
        """A copy without the first parameter, such as the `cls` that Blood doesn't get."""
        return Look(
            self.source, self.kind, self.name, self.params[1:], max(self.positional - 1, 0),
            self.named - 1, max(self.rest - 1, -1), max(self.extra - 1, -1),
            {k - (k > 0): hint for k, hint in self.hints.items() if k != 0},
            self.role, self.waits,
        )  # fmt: skip


def split_doc(doc: str) -> tuple[str, Look | None]:
    """A doc comment without its `@python` lines, and what they say."""
    lines = doc.split("\n")
    said = [line.strip().removeprefix(_MARK) for line in lines if _is_mark(line)]
    text = "\n".join(line for line in lines if not _is_mark(line)).strip()
    return text, parse_look("\n".join(said)) if said else None


def _is_mark(line: str) -> bool:
    return re.match(rf"\s*{_MARK}\b", line) is not None


def parse_look(source: str) -> Look:
    source = "\n".join(line.strip() for line in source.strip().split("\n"))
    if source == "skip":
        return Look(source, "skip")
    if match := re.fullmatch(r"text\s+(\w+(?:\.\w+)+)", source):
        return Look(source, "text", match[1])
    if match := re.fullmatch(r"raise\s+(\w+(?:\.\w+)*)", source):
        return Look(source, "raise", _exception(source, match[1]))
    if match := re.fullmatch(r"type\s+(\w+)\s*=\s*(.+)", source):
        return Look(source, "type", match[1], alias=_parts(source, match[2]))
    # In Python, a decorator needs a separate line.
    text = re.sub(r"(?<!async)[ \t]+(?=(?:async|def|class)[ \t])", "\n", source)
    try:
        [found] = ast.parse(f"{text}: ...").body
    except (SyntaxError, ValueError):
        found = None
    if isinstance(found, ast.ClassDef):
        return Look(
            source, "class", found.name, bases=tuple(map(ast.unparse, found.bases)),
            frozen=_is_frozen(source, found),
        )  # fmt: skip
    if isinstance(found, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return _function(source, found)
    raise LookError(
        f"`{_MARK} {source}` must be a Python `def`, `class` or `type` line, `skip`, "
        "`text module.Class` or `raise module.Class`"
    )


def _exception(source: str, name: str) -> str:
    """The full name of an exception class, which only needs a module if it isn't a built-in."""
    if "." in name:
        return name
    found = getattr(builtins, name, None)
    if not isinstance(found, type) or not issubclass(found, BaseException):
        raise LookError(f"`{_MARK} {source}`: Python has no built-in exception `{name}`")
    return f"builtins.{name}"


def _parts(source: str, alias: str) -> tuple[str, ...]:
    try:
        node = ast.parse(alias, mode="eval").body
    except SyntaxError:
        raise LookError(f"`{_MARK} {source}` isn't valid Python syntax") from None
    parts = []
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        parts.append(ast.unparse(node.right))
        node = node.left
    return (ast.unparse(node), *reversed(parts))


def _is_frozen(source: str, found: ast.ClassDef) -> bool:
    for decorator in map(ast.unparse, found.decorator_list):
        if decorator != "dataclass(frozen=True)":
            raise LookError(f"`{_MARK} {source}`: the only decorator is `@dataclass(frozen=True)`")
    return bool(found.decorator_list)


def _function(source: str, found: ast.FunctionDef | ast.AsyncFunctionDef) -> Look:
    given = found.args
    if given.defaults or any(given.kw_defaults):
        raise LookError(f"`{_MARK} {source}`: default values go in the Blood signature")
    ordered = [
        *given.posonlyargs, *given.args, *filter(None, [given.vararg]), *given.kwonlyargs,
        *filter(None, [given.kwarg]),
    ]  # fmt: skip
    by_place = len(given.posonlyargs) + len(given.args)
    hints = {i: ast.unparse(arg.annotation) for i, arg in enumerate(ordered) if arg.annotation}
    if found.returns:
        hints[-1] = ast.unparse(found.returns)
    role = ""
    for decorator in map(ast.unparse, found.decorator_list):
        role = "setter" if decorator == f"{found.name}.setter" else decorator
        if role not in ("property", "setter", "classmethod", "staticmethod"):
            raise LookError(f"`{_MARK} {source}`: unsupported decorator `@{decorator}`")
    return Look(
        source,
        "def",
        found.name,
        tuple(arg.arg for arg in ordered),
        len(given.posonlyargs),
        by_place,
        by_place if given.vararg else -1,
        len(ordered) - 1 if given.kwarg else -1,
        hints,
        role,
        isinstance(found, ast.AsyncFunctionDef),
    )
