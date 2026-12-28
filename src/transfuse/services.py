"""Let Python objects provide the services that Blood functions need.

A function that `needs { Prices }` gets a parameter `prices` in Python, for an object with a method
for each of the service's functions. This module writes the Blood layers that provide the services
by calling those objects.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import replace

from .catalog import Catalog
from .crossing import (
    HOST_ERRORS,
    Crossing,
    Unsupported,
    blood_string,
    indent,
    plain,
    python_name,
)
from .signature import UNIT, Case, Function, Param, Type, raw, raw_path, raw_type

SERVICE = "$service"
"""The type of a service parameter. Its type argument is the service's path."""

HOST_SERVICES = {
    f"std.sys.{name}"
    for name in ("Fs Clock Process Net Unix Dns Poll Signals Env Stdio Tty Random TlsRoots".split())
}
TASKS = "std.tasks.Tasks"
PYTHON = "python.Python"
LOG = "std.Log"
PROVIDED = {*HOST_SERVICES, TASKS, PYTHON, LOG}
"""The services that don't need an argument from Python."""


def default_layers(
    catalog: Catalog, path: str, around: tuple[str, ...] = ()
) -> tuple[list[str], list[str]]:
    """The default layer of a service, after the layers that it needs itself, and the services from
    `PROVIDED` and C services that they need. Both are empty if the service has no default."""
    if path in around:
        raise Unsupported(f"the default layer of `{path}` needs `{path}` itself")
    namespace = path.rpartition(".")[0]
    default = catalog.services[path].default
    if not default:
        return [], []
    found = catalog.layer(default, namespace)
    if found is None:
        raise Unsupported(f"`{default}`, the default layer of `{path}`, can't be used from outside")
    layer, names = found
    layers, needs = [], []
    for name in names:
        need = name if name in PROVIDED else catalog.service(name, namespace)
        if need in PROVIDED or need in catalog.externs:
            needs.append(need)
            continue
        known = need in catalog.services
        inner = default_layers(catalog, need, (*around, path)) if known else ([], [])
        if not inner[0]:
            raise Unsupported(f"`{layer}` needs `{need}`, which has no default layer")
        layers += inner[0]
        needs += inner[1]
    return list(dict.fromkeys([*layers, layer])), list(dict.fromkeys(needs))


class Services:
    def __init__(self, catalog: Catalog, crossing: Crossing):
        self.catalog = catalog
        self.crossing = crossing
        self.used: list[str] = []
        """The services that a function takes a Python object for."""
        self._texts: dict[str, str] = {}

    def params(self, function: Function) -> tuple[Param, ...]:
        """A parameter for each service that the function needs and that isn't in `PROVIDED`."""
        out = []
        taken = {p.name for p in function.params}
        for path in function.needs:
            if service := self.catalog.services.get(path):
                name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", path.rpartition(".")[2]).lower()
                while name in taken:
                    name += "_"
                taken.add(name)
                default = ".None" if service.default else ""
                out.append(Param(name, Type(SERVICE, (Type(path),)), "", default))
        return tuple(out)

    def check(self, path: str) -> None:
        """Raises `Unsupported` unless a Python object can provide a service."""
        if path in self.used:
            return
        shareable = self.catalog.services[path].shareable
        for function in self.functions(path):
            try:
                if function.generics:
                    raise Unsupported("it is generic")
                if shareable and any(map(self.crossing.by_address, self._types(function))):
                    # Blood doesn't let a `shareable` service's layer use `std.Unsafe`.
                    raise Unsupported(
                        "a `shareable` service can't use arrays of a custom complex type; "
                        "use `nd.Complex64` or `nd.Complex128`"
                    )
                for param in function.params:
                    if param.mode == "mut":
                        raise Unsupported("Python can't change an argument")
                    self.crossing.check_out(param.type, borrowed=not param.mode)
                self.crossing.check_in(function.returns)
                for error in function.fails:
                    self.crossing.register_error(error)
            except Unsupported as reason:
                raise Unsupported(f"it needs `{path}`, whose `{function.name}`: {reason}") from None
        self.used.append(path)

    def functions(self, path: str) -> list[Function]:
        """A service's functions, with the full names of types."""
        namespace = path.rpartition(".")[0]

        def full(ty: Type) -> Type:
            return self.catalog.resolve(ty, namespace)

        return [
            replace(
                function,
                params=tuple(replace(p, type=full(p.type)) for p in function.params),
                returns=full(function.returns),
                fails=tuple(self.catalog.find(e, namespace) for e in function.fails),
            )
            for function, _ in self.catalog.services[path].functions
        ]

    def _types(self, function: Function) -> list[Type]:
        """The types of everything that passes between a layer and Python."""
        errors = map(self.catalog.definition, function.fails)
        fields = [f.type for error in errors if error for case in error.cases for f in case.fields]
        return [*(p.type for p in function.params), function.returns, *fields]

    @property
    def fails(self) -> set[str]:
        """Every error that a service can fail with."""
        return {error for path in self.used for f in self.functions(path) for error in f.fails}

    def source(self, error_cases: list[tuple[str, Case]]) -> list[str]:
        """Blood code for the layers, and for the functions that call Python for them."""
        out = [self._layer(path, error_cases) for path in self.used]
        return [*self._texts.values(), *out]

    def layer(self, path: str) -> str:
        return f"Served_{self.used.index(path)}"

    def _layer(self, path: str, error_cases: list[tuple[str, Case]]) -> str:
        default = self.catalog.services[path].default
        lines = []
        for i, function in enumerate(self.functions(path)):
            name = f"serve_{self.used.index(path)}_{i}"
            self._texts[name] = self._serve(name, function, error_cases)
            params = ", ".join(
                f"{_mode(p)}x{k}: {raw_type(p.type)}" for k, p in enumerate(function.params)
            )
            passed = "".join(f", {_mode(p)}x{k}" for k, p in enumerate(function.params))
            question = "?" if function.fails else ""
            body = f"{name}(tf, i{passed}){question}"
            if default:
                args = passed.removeprefix(", ")
                own = f"{raw_path(path)}.{raw(function.name)}({args}){question}"
                body = f"if given {{ {body} }} else {{ {own} }}"
            lines.append(f"    fn {raw(function.name)}({params}){_ending(function)} {{ {body} }}")
        given = ", given: bool" if default else ""
        needs = self.crossing.needs(*(ty for f in self.functions(path) for ty in self._types(f)))
        needs += f", {raw_path(path)}" if default else ""
        head = (
            f"priv layer {self.layer(path)}(tf: u64, i: u64{given}): {raw_path(path)} "
            f"needs {{ {needs} }} {{"
        )
        return "\n".join([head, *lines, "}"])

    def _serve(self, name: str, function: Function, error_cases: list[tuple[str, Case]]) -> str:
        """A function that calls a method of argument `i`."""
        crossing = self.crossing
        method = blood_string(python_name(function.name))
        body = [f"let tf = Py.method(caller, i, {method})", "if tf == 0 { return never() }"]
        body += self.answer(function.params)
        body.append("if !o.ok() {")
        body.append("    (move o).drop()")
        known = [
            (i, path, case)
            for i, (path, case) in enumerate(error_cases)
            if path in function.fails and (path in HOST_ERRORS or self._can_make(path, case))
        ]
        if known:
            numbers = ", ".join(str(i) for i, _, _ in known)
            body.append(f"    let (which, raised) = raised_as(tf, [{numbers}])")
            body.append("    match which {")
            for at, (i, path, case) in enumerate(known):
                body += [
                    f"        {at} => {{",
                    f"            let e: Option<{raw_path(path)}> = "
                    f"try {{ .Some({self._made(i, path, case)}(tf, raised)?) }} "
                    "catch { Stop { .. } => .None }",
                    "            Py.end_callback(tf, e.is_some())",
                    "            if e is .Some(error) { fail error }",
                    "            return never()",
                    "        }",
                ]
            body += ["        _ => {}", "    }"]
        body += ["    Py.end_callback(tf, false)", "    return never()", "}"]
        if function.returns == UNIT:
            body += ["(move o).drop()", "Py.end_callback(tf, true)"]
        else:
            read = crossing.get(function.returns, "o.at")
            body += [
                f"let r: Option<{raw_type(function.returns)}> = "
                f"try {{ .Some({read}) }} catch {{ Stop {{ .. }} => .None }}",
                "(move o).drop()",
                "Py.end_callback(tf, r.is_some())",
                "let .Some(value) = r else { return never() }",
                "value",
            ]
        params = "".join(
            f", {_mode(p)}x{k}: {raw_type(p.type)}" for k, p in enumerate(function.params)
        )
        needs = crossing.needs(*self._types(function))
        head = f"priv fn {name}(caller: u64, i: u64{params}){_ending(function, needs)} {{"
        return "\n".join([head, *indent(body), "}"])

    def answer(self, params: Sequence[Param]) -> list[str]:
        """Blood statements that call callback `tf` with `x0`, `x1`, ..., binding the result to
        `o`."""
        puts = [
            self.crossing.put(p.type, f"x{k}", owned=p.mode == "move") for k, p in enumerate(params)
        ]
        return [
            f"let args = Items.tuple({len(params)})",
            *(f"args.add({put})" for put in puts),
            "let o = call(Py.callee(tf), (move args).done())",
        ]

    def _can_make(self, path: str, case: Case) -> bool:
        """Whether an exception can become this error."""
        if case.fields and self.crossing.raises(path):
            return False  # an existing class doesn't have these attributes
        try:
            for f in case.fields:
                if f.private:
                    return False
                self.crossing.check_in(f.type)
        except Unsupported:
            return False
        return True

    def _made(self, i: int, path: str, case: Case) -> str:
        """The function that converts a Python exception to the service's error."""
        name = f"error_{i}"
        if name not in self._texts:
            body = list(self._make(i, path, case))
            needs = self.crossing.needs(*(f.type for f in case.fields))
            rights = f"needs {{ {needs} }} fails {{ Stop }}"
            head = f"priv fn {name}(tf: u64, raised: u64) -> {raw_path(path)} {rights} {{"
            self._texts[name] = "\n".join([head, *indent(body), "}"])
        return name

    def _make(self, i: int, path: str, case: Case) -> Iterator[str]:
        if path == "std.Malformed":
            yield f"{path} {{ at: 0 }}"
            return
        if path == "std.sys.IoError":
            yield "raised_os(tf, raised)?"
            return
        yield f"let fields = raised_fields({i}, raised).hold(tf)?"
        yield "defer (move fields).drop()"
        values = []
        for k, f in enumerate(case.fields):
            yield f"let v{k} = {self.crossing.get(f.type, f'fields.item({k})')}"
            values.append(f"move v{k}" if case.positional else f"{raw(f.name)}: move v{k}")
        opening, closing = "()" if case.positional else ("{ ", " }")
        shape = f"{opening}{', '.join(values)}{closing}" if values or not case.name else ""
        target = f".{raw(case.name)}" if case.name else raw_path(path)
        yield f"let made: {raw_path(path)} = {target} {shape}".rstrip()
        yield "made"


def _mode(param: Param) -> str:
    return "move " if param.mode == "move" else ""


def _ending(function: Function, needs: str = "") -> str:
    returns = "" if function.returns == UNIT else f" -> {raw_type(function.returns)}"
    services = f" needs {{ {needs} }}" if needs else ""
    fails = f" fails {{ {', '.join(map(raw_path, function.fails))} }}" if function.fails else ""
    return returns + services + fails


def service_of(ty: Type) -> str:
    """The path of the service for a parameter."""
    return plain(ty).args[0].name
