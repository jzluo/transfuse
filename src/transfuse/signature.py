"""Parse the signatures and definitions that `blood map` and `blood show` print."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from itertools import takewhile

_TOKEN = re.compile(
    r"""
    (?P<skip>[ \t\r]+|//[^\n]*)
  | (?P<text>"(?:\\.|[^"\\])*"|->|=>|\n|(?:r\#)?[A-Za-z_]\w*(?:\.(?:r\#)?[A-Za-z_]\w*)*|\d\w*|.)
    """,
    re.VERBOSE,
)
_CLOSERS = {"(": ")", "[": "]", "{": "}", "<": ">"}


@dataclass(frozen=True)
class Type:
    """A Blood type.

    `name` is a type's name, or one of these: `[]` (a slice), `[;]` (a fixed array, whose length is
    in `source`), `()` (a tuple), `view`, `->` (a closure, whose last argument is what it returns),
    `move` (how a closure takes a parameter), or `?` for anything else, which `source` spells.
    """

    name: str
    args: tuple[Type, ...] = ()
    source: str = ""
    fails: bool = False
    """Whether a closure can fail."""

    def __str__(self) -> str:
        inner = ", ".join(map(str, self.args))
        match self.name:
            case "?":
                return self.source
            case "[]":
                return f"[{inner}]"
            case "[;]":
                return f"[{inner}; {self.source}]"
            case "()":
                return f"({inner})"
            case "view" | "move":
                return f"{self.name} {inner}"
            case "->":
                params = ", ".join(map(str, self.args[:-1]))
                return f"({params}) -> {self.args[-1]}{' fails E' if self.fails else ''}"
        return f"{self.name}<{inner}>" if self.args else self.name

    def map(self, rename: Callable[[Type], Type]) -> Type:
        """This type with `rename` applied to it and its arguments, innermost first."""
        return rename(replace(self, args=tuple(arg.map(rename) for arg in self.args)))

    def parts(self) -> Iterator[Type]:
        """This type, and every type inside it."""
        yield self
        for arg in self.args:
            yield from arg.parts()

    @property
    def names(self) -> set[str]:
        """The names of this type and of every type inside it."""
        return {part.name for part in self.parts()}

    def substitute(self, values: Mapping[str, Type]) -> Type:
        return self.map(lambda ty: values.get(ty.name, ty)) if values else self


UNIT = Type("()")
KEYWORDS = set(
    "all as assert break buf bundle catch const continue copy default defer dyn else ensures enum "
    "errdefer extern fail fails false fn for fork from if impl in is layer let linear loop match "
    "move mut namespace needs priv prop provide pub quote race recur region requires return scope "
    "self service shareable simd struct test trait true try type view where while".split()
)


def raw(name: str) -> str:
    """`name`, escaped if it is a Blood keyword."""
    return f"r#{name}" if name in KEYWORDS else name


def raw_path(name: str) -> str:
    """`name`, with any Blood keyword segments escaped."""
    return ".".join(map(raw, name.split(".")))


def raw_type(ty: Type) -> str:
    """`ty` in Blood syntax, with any keyword path segments escaped."""
    return str(
        ty.map(lambda part: replace(part, name=raw_path(part.name)) if "." in part.name else part)
    )


@dataclass(frozen=True)
class Param:
    name: str
    type: Type
    mode: str = ""
    """`mut`, `move`, or empty for a read borrow."""
    default: str = ""
    """The source text of the default value, or empty."""


Generics = tuple[tuple[str, tuple[Type, ...]], ...]
"""Type parameters, each with its bounds."""


@dataclass(frozen=True)
class Function:
    name: str
    """The name within its namespace, such as `mean` or `Counter.add`."""
    params: tuple[Param, ...]
    returns: Type
    needs: tuple[str, ...] = ()
    fails: tuple[str, ...] = ()
    requires: str = ""
    generics: Generics = ()
    text: str = ""


@dataclass(frozen=True)
class Field:
    name: str
    type: Type
    private: bool = False
    default: str = ""


@dataclass(frozen=True)
class Case:
    """An enum variant, or a struct's fields (with an empty `name`)."""

    name: str
    fields: tuple[Field, ...]
    positional: bool = False


@dataclass(frozen=True)
class Definition:
    kind: str
    """`struct`, `enum` or `type`."""
    namespace: str
    cases: tuple[Case, ...] = ()
    generics: tuple[str, ...] = ()
    derives: tuple[str, ...] = ()
    linear: bool = False
    private: bool = False
    """Whether the type is private to its namespace."""
    in_c_layout: bool = False
    """Whether it is `@repr(C)`, with the usual alignment."""
    base: Type | None = None
    """The underlying type of a refined type."""
    rule: str = ""
    """The condition on a refined type's values."""


class _Tokens:
    def __init__(self, text: str, newlines: bool = False):
        self.text = text
        self.items: list[str] = []
        self.spans: list[tuple[int, int]] = []
        for m in _TOKEN.finditer(text):
            if m["text"] and (newlines or m["text"] != "\n"):
                self.items.append(m["text"])
                self.spans.append(m.span())
        self.at = 0

    def peek(self) -> str:
        return self.items[self.at] if self.at < len(self.items) else ""

    def next(self) -> str:
        token = self.peek()
        self.at += 1
        return token

    def take(self, token: str) -> bool:
        if self.peek() == token:
            self.at += 1
            return True
        return False

    def expect(self, token: str) -> None:
        if not self.take(token):
            raise ValueError(f"expected `{token}`, found `{self.peek()}`")

    def skip_newlines(self) -> None:
        while self.take("\n"):
            pass

    def source(self, start: int) -> str:
        """The text from token `start` to here."""
        if start == self.at:
            return ""
        return " ".join(self.text[self.spans[start][0] : self.spans[self.at - 1][1]].split())

    def group(self) -> list[str]:
        """The tokens inside the bracket that opens here, which this consumes."""
        opener = self.next()
        closer, depth, out = _CLOSERS[opener], 1, []
        while True:
            token = self.next()
            if not token:
                raise ValueError(f"unclosed `{opener}`")
            depth += (token == opener) - (token == closer)
            if depth == 0:
                return out
            out.append(token)

    def until(self, *stops: str) -> str:
        """The text up to one of `stops` outside any bracket."""
        start = self.at
        while self.peek() and self.peek() not in stops:
            self.group() if self.peek() in ("(", "[", "{") else self.next()
        return self.source(start)


def _type(tokens: _Tokens) -> Type:
    start = tokens.at
    # Closures also accept `|A, B| -> R` and `|A, B|` (unit return).
    piped = tokens.take("|")
    if piped or tokens.take("("):
        # `(A, B) -> R` takes two parameters, and `((A, B)) -> R` takes a tuple.
        params = tuple(_list(tokens, "|" if piped else ")", _type))
        parsed = params[0] if len(params) == 1 else Type("()", params)
    else:
        parsed = _type_atom(tokens)
        params = (parsed,)
    arrow = tokens.take("->")
    if arrow or piped:
        result = _type(tokens) if arrow else UNIT
        if tokens.take("from"):
            tokens.group()
        fails = tokens.take("fails")
        if fails:
            tokens.group() if tokens.peek() == "{" else tokens.next()
        parsed = Type("->", (*params, result), fails=fails)
        if any(p.name == "?" for p in parsed.args):
            parsed = Type("?")
    if parsed.name == "?":
        return Type("?", source=tokens.source(start))
    return parsed


def _type_atom(tokens: _Tokens) -> Type:
    if tokens.peek() in ("view", "move"):
        return Type(tokens.next(), (_type_atom(tokens),))
    if tokens.take("["):
        element = _type(tokens)
        if tokens.take("]"):
            return Type("[]", (element,))
        if tokens.take(";"):
            length = tokens.next()
            tokens.expect("]")
            return Type("[;]", (element,), length)
        raise ValueError(f"not a type: {tokens.source(0)}")
    if tokens.take("("):
        items = _list(tokens, ")", _type)
        return items[0] if len(items) == 1 else Type("()", tuple(items))
    if tokens.peek() in ("mut", "dyn", "fn") or not re.match(r"[A-Za-z_]", tokens.peek()):
        tokens.next()
        _type_atom(tokens) if tokens.peek() not in (")", "]", ">", ",", "") else None
        return Type("?")
    name = tokens.next()
    args = _list(tokens, ">", _type) if tokens.take("<") else []
    return Type(name, tuple(args))


def _list(tokens: _Tokens, closer: str, item) -> list:
    out = []
    tokens.skip_newlines()
    while not tokens.take(closer):
        out.append(item(tokens))
        tokens.skip_newlines()
        if not tokens.take(","):
            tokens.expect(closer)
            break
        tokens.skip_newlines()
    return out


def _param(tokens: _Tokens) -> Param:
    mode = tokens.next() if tokens.peek() in ("mut", "move") else ""
    name = tokens.next()
    tokens.expect(":")
    ty = _type(tokens)
    default = tokens.until(",", ")") if tokens.take("=") else ""
    return Param(name.removeprefix("r#"), ty, mode, default)


def _bounded(tokens: _Tokens) -> tuple[str, tuple[Type, ...]]:
    name = tokens.next()
    bounds = []
    while tokens.take("+" if bounds else ":"):
        tokens.skip_newlines()
        tokens.take("?")
        bounds.append(_type_atom(tokens))
        tokens.skip_newlines()
    return name, tuple(bounds)


def _names(tokens: _Tokens) -> tuple[str, ...]:
    if tokens.peek() != "{":
        return (tokens.next(),)
    return tuple(t for t in tokens.group() if t != ",")


def parse_function(text: str) -> Function:
    """Parse a signature such as `pub fn mean(xs: [f64]) -> f64 fails { Empty }`."""
    tokens = _Tokens(text)
    while tokens.next() != "fn":
        if not tokens.peek():
            raise ValueError(f"not a function signature: {text}")
    name = tokens.next()
    generics = tuple(_list(tokens, ">", _bounded)) if tokens.take("<") else ()
    tokens.expect("(")
    params = tuple(_list(tokens, ")", _param))
    returns = _type(tokens) if tokens.take("->") else UNIT
    if tokens.take("from"):
        tokens.group()
    needs = _names(tokens) if tokens.take("needs") else ()
    fails = _names(tokens) if tokens.take("fails") else ()
    requires = re.findall(r"\brequires\s+(.*?)(?=\s+(?:requires|ensures)\b|$)", text, re.DOTALL)
    requires = [" ".join(rule.split()) for rule in requires]
    return Function(
        name=name.replace("r#", ""),
        params=params,
        returns=returns,
        needs=needs,
        # If a parameter is a closure that can fail, `E` is the error of the closure.
        fails=tuple(n for n in fails if n != "E" or not any(p.type.fails for p in params)),
        requires=requires[0] if len(requires) == 1 else " && ".join(f"({r})" for r in requires),
        generics=generics,
        text=" ".join(text.split()),
    )


@dataclass(frozen=True)
class Service:
    functions: list[tuple[Function, str]]
    """Its functions, with their doc comments."""
    default: str = ""
    """The name of its default layer, or empty."""
    shareable: bool = False
    """Whether several threads can call it at once."""


def parse_service(text: str) -> Service | None:
    """Parse a `service`, or return None if the text isn't one."""
    found = re.search(
        r"^\s*pub\s+(shareable\s+)?service\s+[\w.#]+(?:\s+default\s+([\w.#]+))?", text, re.M
    )
    return Service(parse_trait(text), found[2] or "", bool(found[1])) if found else None


def parse_trait(text: str) -> list[tuple[Function, str]]:
    """The functions that a trait or service declares, with their doc comments."""
    out = []
    lines = text.splitlines()
    opening = r"\s*(pub\s+)?(shareable\s+)?(trait|service)\b"
    start = next(i for i, line in enumerate(lines) if re.match(opening, line))
    body = "\n".join(lines[start:]).partition("{")[2]
    for found in re.finditer(r"((?:^[ \t]*///.*\n)*)^[ \t]*fn\b", body, re.MULTILINE):
        at, depth = found.end(), 0
        while at < len(body) and (depth or body[at] not in "{}\n;"):
            depth += (body[at] in "([") - (body[at] in ")]")
            at += 1
            if re.search(r"\b(needs|fails|from)\s+$", body[found.end() : at]) and body[at] == "{":
                at = body.index("}", at) + 1
        out.append((parse_function(f"fn{body[found.end() : at]}"), doc_comment(found[1])))
    return out


@dataclass(frozen=True)
class Impl:
    """An `impl<T: Bound> Trait<A> for Owner`."""

    trait: Type
    owner: Type
    generics: Generics = ()


def parse_impl(text: str) -> Impl:
    tokens = _Tokens(text)
    tokens.expect("impl")
    generics = tuple(_list(tokens, ">", _bounded)) if tokens.take("<") else ()
    trait = _type_atom(tokens)
    tokens.expect("for")
    return Impl(trait, _type(tokens), generics)


def parse_constant(text: str) -> Type:
    """The type of `pub const LIMIT: i64`."""
    tokens = _Tokens(text)
    while tokens.next() != ":":
        if not tokens.peek():
            raise ValueError(f"not a constant: {text}")
    return _type(tokens)


def _attributes(tokens: _Tokens) -> dict[str, list[str]]:
    """Reads attributes, mapping each name to its arguments."""
    found: dict[str, list[str]] = {}
    tokens.skip_newlines()
    while tokens.take("@"):
        name = tokens.next()
        inner = tokens.group() if tokens.peek() == "(" else []
        found.setdefault(name, []).extend(t for t in inner if t != ",")
        tokens.skip_newlines()
    return found


def _fields(tokens: _Tokens) -> tuple[Field, ...]:
    out = []
    while True:
        _attributes(tokens)
        if tokens.take("}"):
            return tuple(out)
        visibility = tokens.next() if tokens.peek() in ("pub", "priv") else ""
        name = tokens.next().removeprefix("r#")
        tokens.expect(":")
        ty = _type(tokens)
        default = tokens.until(",", "\n", "}") if tokens.take("=") else ""
        out.append(Field(name, ty, visibility == "priv", default))
        tokens.until(",", "\n", "}")
        tokens.take(",")


def doc_comment(text: str) -> str:
    """The first run of `///` lines in some source."""
    lines = [line.strip() for line in text.splitlines()]
    start = next((i for i, line in enumerate(lines) if line.startswith("///")), len(lines))
    run = takewhile(lambda line: line.startswith("///"), lines[start:])
    return "\n".join(line[3:].removeprefix(" ") for line in run).strip()


def parse_definition(text: str) -> Definition:
    """Parse a `struct`, `enum` or refined `type`, with the `namespace` line above it."""
    tokens = _Tokens(text, newlines=True)
    namespace, linear, private = "", False, False
    attributes: dict[str, list[str]] = {}
    while tokens.peek() not in ("struct", "enum", "type"):
        if tokens.take("namespace"):
            namespace = tokens.next().replace("r#", "")
        elif tokens.peek() == "@":
            attributes |= _attributes(tokens)
        else:
            linear |= tokens.peek() == "linear"
            private |= tokens.peek() == "priv"
            if not tokens.next():
                raise ValueError(f"not a type definition: {text}")
    kind = tokens.next()
    tokens.next()
    generics = tuple(n for n, _ in _list(tokens, ">", _bounded)) if tokens.take("<") else ()
    if kind == "type":
        tokens.expect("=")
        base = _type(tokens)
        tokens.expect("where")
        return Definition(kind, namespace, base=base, rule=tokens.until("\n", ";"))
    tokens.skip_newlines()
    tokens.expect("{")
    cases = (Case("", _fields(tokens)),) if kind == "struct" else _variants(tokens)
    derives = tuple(trait.rsplit(".", 1)[-1] for trait in attributes.get("derive", ()))
    in_c_layout = attributes.get("repr") == ["C"] and "align" not in attributes
    return Definition(kind, namespace, cases, generics, derives, linear, private, in_c_layout)


def _variants(tokens: _Tokens) -> tuple[Case, ...]:
    out = []
    while True:
        _attributes(tokens)
        if tokens.take("}"):
            return tuple(out)
        tokens.take("priv")
        name = tokens.next().removeprefix("r#")
        if tokens.take("{"):
            out.append(Case(name, _fields(tokens)))
        elif tokens.take("("):
            types = _list(tokens, ")", _type)
            names = ["value"] if len(types) == 1 else [f"value{i}" for i in range(len(types))]
            fields = tuple(Field(n, t) for n, t in zip(names, types, strict=True))
            out.append(Case(name, fields, positional=True))
        else:
            out.append(Case(name, ()))
        tokens.until(",", "\n", "}")
        tokens.take(",")
