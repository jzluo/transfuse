"""Make arguments for Blood functions with Hypothesis, and look for calls that trap.

`arguments` returns a Hypothesis strategy for each parameter of a function, inferred from its
signature:

    @given(**arguments(shapes.clamp))
    def test_clamp(x, low, high):
        assert low <= shapes.clamp(x, low, high) <= high

`check` calls every function of a module that has no outside effects. It does so in a separate
process, so a call that hangs or uses too much memory can be stopped.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import importlib.util
import inspect
import json
import math
import operator
import os
import pkgutil
import re
import resource
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any

import hypothesis
from hypothesis import strategies as st
from hypothesis.reporting import with_reporter

from .audit import WORDS, listed, name_of
from .catalog import INTS
from .crossing import ARRAYS, ELEMENTS, VIEWS, is_bytes, plain
from .signature import Type, parse_function

Strategy = st.SearchStrategy[Any]

_FEW = 1000
"""The largest number to try when larger ones take too much time or memory."""
_MEMORY = 1 << 30
"""How much memory the calls can have, in bytes."""
_LEVELS = 3
"""How many levels deep a type can contain itself."""
_STUCK = 86
"""The exit status of a process that gave up on a call."""

_ANYTHING = st.none() | st.booleans() | st.integers() | st.floats() | st.text()
_PLAIN = {
    "f16": st.floats(width=16),
    "f32": st.floats(width=32),
    "f64": st.floats(width=64),
    "bool": st.booleans(),
    "str": st.text(),
    "nd.Complex64": st.complex_numbers(width=64),
    "nd.Complex128": st.complex_numbers(width=128),
    "std.bigint.BigInt": st.integers(),
    "exact.Fraction": st.fractions(),
    "exact.Decimal": st.decimals(allow_nan=False, allow_infinity=False),
    "std.time.Date": st.dates(),
    "std.time.TimeOfDay": st.times(),
    "std.time.DateTime": st.datetimes(),
    "std.time.Timestamp": st.datetimes(
        datetime.datetime(1678, 1, 1),
        datetime.datetime(2262, 1, 1),
        timezones=st.just(datetime.UTC),
    ),
    "std.time.Duration": st.timedeltas(
        datetime.timedelta(days=-100_000), datetime.timedelta(days=100_000)
    ),
    "std.Uuid": st.uuids(),
    "std.sys.Ipv4Addr": st.ip_addresses(v=4),
    "std.sys.Ipv6Addr": st.ip_addresses(v=6),
    "std.path.OsPath": st.text(st.characters(codec="utf-8", exclude_characters="\0"), min_size=1),
    "python.Slice": st.slices(10),
    "python.Object": _ANYTHING,
    "python.Kept": _ANYTHING,
}
_LISTS = ("Vec", "[]", "[;]", "std.VecDeque")
_SETS = ("Set", "std.BTreeSet")
_MAPS = ("Map", "std.OrderedMap", "std.BTreeMap")
_DECLARED = {
    "std.sys.IoError": (OSError,),
    "std.Malformed": (ValueError,),
    "std.NotFound": (LookupError, AttributeError),
    "std.Overflow": (OverflowError,),
}
"""The exceptions that standard library errors become."""


def arguments(function: Callable) -> dict[str, Strategy]:
    """A Hypothesis strategy for each parameter of a Blood function, by name.

    A method's object comes first, under its parameter name in Blood. Objects that stay in Blood are
    made with their constructor. Service parameters are left out, so pass your own object for them.
    """
    for module in list(sys.modules.values()):
        if "__blood__" in getattr(module, "__dict__", {}):
            blood = _Blood(module)
            for entry in blood.functions:
                with contextlib.suppress(AttributeError):
                    if blood.attribute(entry) == function:
                        return blood.arguments(name_of(entry))
    raise TypeError(f"{function!r} isn't a function from a Blood module")


class _Blood:
    """A module's embedded description, and strategies built from it."""

    def __init__(
        self,
        module: ModuleType,
        largest: int | None = None,
        calling: Callable[[str], contextlib.AbstractContextManager] = contextlib.nullcontext,
    ):
        self.module = module
        described = json.loads(module.__blood__)
        self.functions: list[dict] = described["functions"]
        self.types: dict[str, dict] = described["types"]
        self.largest = largest
        self.calling = calling
        """A context manager to wrap each constructor call in."""
        self._made: dict[tuple[str, int], Strategy] = {}
        self._around: list[str] = []
        """The enclosing types of the one being made, for `_LEVELS`."""
        self._typed = False
        """Whether generated scalars and lists need an explicit dtype to select a generic
        version."""

    # Finding things in the module.

    def place(self, described: dict) -> Any:
        """The module or class that contains a function, or the class for a type."""
        if raises := described.get("raises"):
            return pkgutil.resolve_name(raises)
        names = [*described.get("module", "").split("."), described.get("class", "")]
        found = self.module
        for name in filter(None, names):
            found = getattr(found, name)
        return found

    def attribute(self, function: dict) -> Any:
        place = self.place(function)
        return place if function["kind"] == "init" else getattr(place, function["name"])

    def named(self, name: str) -> list[dict]:
        """Function entries named `name` (one per concrete version for a generic function)."""
        return [f for f in self.functions if name_of(f) == name]

    def call(self, function: dict, values: dict[str, Any]) -> Any:
        given, named = [], {}
        for p in function.get("params", []):
            if p["name"] in values:
                value = values[p["name"]]
                match p.get("way"):
                    case "*":
                        given.extend(value)
                    case "**":
                        named |= value
                    case "name":
                        named[p["name"]] = value
                    case _:
                        given.append(value)
        if function["kind"] == "getter":
            return getattr(given[0], function["name"])
        if function["kind"] == "setter":
            return setattr(given[0], function["name"], given[1])
        return inspect.unwrap(self.attribute(function))(*given, **named)

    def declared(self, function: dict) -> tuple[type[BaseException], ...]:
        """The exceptions for the errors in a function's `fails`."""
        known = _DECLARED | {"python.Error": (Exception,)}
        paths = function.get("fails", [])
        own = [self.place(self.types[path]) for path in paths if path not in known]
        return tuple(own + [error for path in paths for error in known.get(path, ())])

    # Making strategies.

    def arguments(self, name: str) -> dict[str, Strategy]:
        return self._any_of(self.named(name))

    def _any_of(self, versions: list[dict]) -> dict[str, Strategy]:
        """A strategy for each parameter, combining all versions whose arguments can be
        generated."""
        found, reasons = [], []
        for function in versions:
            try:
                found.append(self._one(function))
            except TypeError as error:
                reasons.append(str(error))
        if not found:
            raise TypeError(reasons[0])
        if len(found) == 1 and not found[0][1]:
            return found[0][0]
        # What one parameter can be depends on the others, so they are drawn together.
        whole = [
            st.fixed_dictionaries(each).filter(rule) if rule else st.fixed_dictionaries(each)
            for each, rule in found
        ]
        together = st.shared(st.one_of(whole), key=object())
        return {key: _item(together, key) for key in found[0][0]}

    def _one(self, function: dict) -> tuple[dict[str, Strategy], Callable | None]:
        """A strategy for each parameter, and a test for all of them together, if there is one."""
        params = [p for p in function.get("params", []) if "type" in p]
        typed, self._typed = self._typed, "types" in function
        try:
            strategies = {p["blood"]: self._parameter(p) for p in params}
        finally:
            self._typed = typed
        rest = _limit(strategies, function.get("requires", ""), vars(self.module))
        names = {p["name"]: p["blood"] for p in params}

        def rule(values: dict[str, Any]) -> bool:
            blood = {names[name]: value for name, value in values.items()}
            return all(_holds(part, blood, vars(self.module)) for part in rest)

        return {name: strategies[blood] for name, blood in names.items()}, rule if rest else None

    def _parameter(self, param: dict) -> Strategy:
        """Values for a parameter. A list parameter also accepts arrays."""
        ty = _type(param["type"])
        element = plain(ty.args[0]).name if ty.name in ("Vec", "[]") else ""
        if element not in ELEMENTS:
            return self.make(ty)
        if ty.name == "[]" and param.get("mode") == "mut":
            dims = param.get("dims", 0)
            return _arrays(element, dims or 1, strided=dims > 0)
        if param.get("mode") == "mut" or not _has_numpy():
            return self.make(ty)
        arrays = _arrays(element, 1, strided=False)
        # An empty list has the default dtype, f64.
        listed = not self._typed or element not in ("f32", "nd.Complex64", "nd.Complex128")
        return self.make(ty) | arrays if listed else arrays

    def make(self, ty: Type) -> Strategy:
        """Values of a type. Raises a `TypeError` if they can't be generated."""
        ty = plain(ty)
        name, args = ty.name, ty.args
        if name in INTS:
            bits, signed = int(name[1:]), name[0] == "i"
            low, high = -(1 << bits - 1) if signed else 0, (1 << bits - signed) - 1
            if self.largest is not None:
                low, high = max(low, -self.largest), min(high, self.largest)
            # Small numbers work as sizes and indices, and the extremes find overflows.
            small = st.integers(max(low, -10), min(high, 10))
            return small | st.integers(low, high) | st.sampled_from([high, low])
        if name in _PLAIN:
            if self._typed and name in ("f32", "nd.Complex64") and _has_numpy():
                return _PLAIN[name].map(_dtype(name).type)
            return _PLAIN[name]
        if name in ("nd.DateTime64", "nd.TimeDelta64"):
            return _arrays(name, 1, strided=False).filter(len).map(lambda times: times[0])
        if name in VIEWS or name in ARRAYS:
            return _arrays(plain(args[0]).name, VIEWS.get(name, ARRAYS.get(name, 0)), strided=True)
        if name in _LISTS:
            exact = {"min_size": int(ty.source), "max_size": int(ty.source)} if ty.source else {}
            if is_bytes(ty) or exact and args[0].name == "u8":
                return st.binary(**exact)
            return self._several(st.lists, args, **exact)
        if name in _SETS:
            return self._several(st.sets, args)
        if name in _MAPS:
            return self._several(st.dictionaries, args)
        if name == "Option":
            return st.none() | self.make(args[0])
        if name == "std.Box":
            return self.make(args[0])
        if name == "()":
            return st.tuples(*map(self.make, args)) if args else st.none()
        if name == "->":
            return st.functions(like=lambda *_: None, returns=self.make(args[-1]))
        if name == "std.bytes.Bytes":
            return st.binary()
        key = str(ty)
        if key not in self.types:
            raise TypeError(f"can't generate a `{ty}`")
        level = self._around.count(key)
        if level == _LEVELS:
            return st.nothing()  # so lists are empty, and enums use their other variants
        if (key, level) not in self._made:
            self._around.append(key)
            try:
                self._made[key, level] = self._own(key, self.types[key])
            finally:
                self._around.pop()
        return self._made[key, level]

    def _several(self, container: Callable, args: tuple[Type, ...], **size: int) -> Strategy:
        inside = [self.make(arg) for arg in args]
        if self._around:  # keeps nested values small
            size.setdefault("max_size", 0 if any(each.is_empty for each in inside) else 3)
        return container(*inside, **size)

    def _own(self, key: str, described: dict) -> Strategy:
        """Values of one of the package's types."""
        match described["kind"]:
            case "refined":
                strategies = {"self": self.make(Type(described["base"]))}
                rest = _limit(strategies, described["rule"], vars(self.module))
                return strategies["self"].filter(
                    lambda value: all(_holds(p, {"self": value}, vars(self.module)) for p in rest)
                )
            case "enum":
                return st.sampled_from(self.place(described))
            case "object":
                return self._object(key, described)
        cases = [
            {f: self.make(_type(ty)) for f, ty in fields.items()}
            for _, fields in described["cases"]
        ]
        if described["kind"] == "either":
            return st.one_of([next(iter(fields.values()), st.none()) for fields in cases])
        cls = self.place(described)
        makers = [getattr(cls, name) if name else cls for name, _ in described["cases"]]
        return st.one_of([st.builds(m, **f) for m, f in zip(makers, cases, strict=True)])

    def _object(self, key: str, described: dict) -> Strategy:
        """Objects made with a class's constructor, skipping arguments that it rejects."""
        cls = self.place(described)
        found = [
            f for f in self.functions
            if f["kind"] == "init" and self.place(f) is cls and f["makes"] == key
        ]  # fmt: skip
        if not found:
            raise TypeError(f"a `{key}` has no constructor")
        if why := _outside(found[0]):
            raise TypeError(f"the constructor of `{key}` {why}")

        def construct(**values: Any) -> Any:
            text = ", ".join(f"{name}={value!r}" for name, value in values.items())
            try:
                with self.calling(f"{construct.__name__}({text})"):
                    return self.call(found[0], values)
            except Exception:
                hypothesis.reject()

        construct.__name__ = construct.__qualname__ = cls.__name__
        return st.builds(construct, **self._any_of(found))


def _type(text: str) -> Type:
    return parse_function(f"fn f(x: {text})").params[0].type


@st.composite
def _item(draw, together: Strategy, key: str) -> Any:
    return draw(together)[key]


def _outside(function: dict) -> str:
    """Why `check` shouldn't call a function, or an empty string."""
    effects = [WORDS[e] for e in function.get("effects", []) if e in WORDS]
    needs = [p["name"] for p in function.get("params", []) if "service" in p and "default" not in p]
    if effects:
        return f"can use {listed(effects)}"
    return f"needs an object for `{'` and `'.join(needs)}`" if needs else ""


# Arrays.


def laid_out(values: Any, steps: int) -> Any:
    """A NumPy array with the same elements and a stride of `steps` elements along every axis. A
    negative stride stores them in reverse."""
    import numpy as np

    every = (slice(None, None, steps),) * values.ndim
    base = np.zeros([size * abs(steps) for size in values.shape], values.dtype)
    base[every] = values
    return base[every]


def _has_numpy() -> bool:
    try:
        import numpy  # noqa: F401
    except ImportError:
        return False
    return True


def _dtype(element: str) -> Any:
    import numpy as np

    name = ELEMENTS[element]
    kinds = {"i": "int", "u": "uint", "f": "float"}
    unit = "[ns]" if name in ("datetime64", "timedelta64") else ""
    return np.dtype(re.sub(r"^([iuf])(?=\d)", lambda kind: kinds[kind[1]], name) + unit)


def _arrays(element: str, dims: int, strided: bool) -> Strategy:
    """Strategy for NumPy arrays with `dims` dimensions (1 to 3 dimensions when `dims` is 0)."""
    import numpy as np
    from hypothesis.extra import numpy as npst

    shapes = npst.array_shapes(min_dims=dims or 1, max_dims=dims or 3, min_side=0, max_side=5)
    arrays = npst.arrays(_dtype(element), shapes)
    if not strided:
        return arrays
    apart = st.builds(laid_out, arrays, st.sampled_from([-1, 2, -2]))
    return arrays | arrays.map(np.asfortranarray) | apart


# Rules, which are Blood expressions.

_METHODS = {
    "len": "_len({})",
    "is_empty": "(_len({}) == 0)",
    "is_nan": "_isnan({})",
    "is_finite": "_isfinite({})",
    "abs": "_abs({})",
    "rows": "{}.shape[0]",
    "cols": "{}.shape[1]",
}
_KNOWN = {
    "__builtins__": {},
    "_len": lambda value: len(value.encode() if isinstance(value, str) else value),
    "_isnan": math.isnan,
    "_isfinite": math.isfinite,
    "_abs": abs,
}
_BOUNDS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.LtE: operator.ge,
    ast.Lt: operator.gt,
    ast.GtE: operator.le,
    ast.Gt: operator.lt,
}


def _parts(rule: str) -> list[ast.expr]:
    """The conditions of a rule in Python, or none if it can't be written in Python."""
    text = re.sub(r"\b(\d[\w.]*?)[iuf]\d+\b", r"\1", rule)
    for blood, python in (("&&", " and "), ("||", " or "), ("true", "True"), ("false", "False")):
        text = text.replace(blood, python)
    text = re.sub(r"!(?!=)", " not ", text)
    names = "|".join(_METHODS)
    text = re.sub(rf"([\w.]+?)\.({names})\b(?:\(\))?", lambda m: _METHODS[m[2]].format(m[1]), text)
    try:
        body = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return []
    return body.values if isinstance(body, ast.BoolOp) and isinstance(body.op, ast.And) else [body]


def _holds(part: ast.expr, values: dict[str, Any], names: dict[str, Any]) -> bool:
    """Whether a condition holds, or True if Python can't evaluate it. Blood still checks it."""
    try:
        return bool(eval(compile(ast.Expression(part), "<rule>", "eval"), names | _KNOWN | values))
    except Exception:
        return True


def _limit(strategies: dict[str, Strategy], rule: str, names: dict[str, Any]) -> list[ast.expr]:
    """Applies conditions on a single value to its strategy, and returns the others."""
    rest = []
    for part in _parts(rule) if rule else []:
        about = {n.id for n in ast.walk(part) if isinstance(n, ast.Name)} & strategies.keys()
        if len(about) != 1:
            rest.append(part)
            continue
        [name] = about
        strategies[name] = strategies[name].filter(_test(part, name, names))
    return rest


def _test(part: ast.expr, name: str, names: dict[str, Any]) -> Callable[[Any], bool]:
    match part:
        case ast.Compare(left=ast.Name(), ops=[op], comparators=[bound]) if type(op) in _BOUNDS:
            with contextlib.suppress(ValueError):
                # Hypothesis turns a condition of this form into a smaller range.
                return partial(_BOUNDS[type(op)], ast.literal_eval(bound))
    return lambda value: _holds(part, {name: value}, names)


# Looking for traps.


@dataclass
class Problem:
    function: str
    example: str
    """The call, with the simplest arguments that Hypothesis found."""
    error: str
    """What went wrong, and where."""

    def __str__(self) -> str:
        return f"{self.example}\n    {self.error}"


@dataclass
class Report:
    """What `check` found."""

    module: str
    problems: list[Problem] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)
    limited: dict[str, str] = field(default_factory=dict)
    """The functions that were only tried with small numbers, and a call that took too much time or
    memory."""
    skipped: dict[str, str] = field(default_factory=dict)
    """The functions that weren't called, and why."""

    def __str__(self) -> str:
        count = len({p.function for p in self.problems})
        lines = [f"{self.module}: {count} of {len(self.checked)} functions can go wrong"]
        lines += [f"\n  {str(p).replace(chr(10), chr(10) + '  ')}" for p in self.problems]
        for title, functions in (
            (
                f"Called only with numbers up to {_FEW} (larger ones hit the time or memory limit)",
                self.limited,
            ),
            ("Not called", self.skipped),
        ):
            if functions:
                lines += [f"\n{title}:", *(f"  {name}: {why}" for name, why in functions.items())]
        return "\n".join(lines)


def check(module: ModuleType, examples: int = 100, seconds: float = 2) -> Report:
    """Calls each function without outside effects with `examples` generated inputs, and reports
    traps, calls that take longer than `seconds` or use more than 1 GB of memory, and crashes."""
    from .build import Source, build
    from .hook import BloodLoader

    spec = module.__spec__
    assert spec is not None
    loader = spec.loader
    # A wheel can hold a package around the extension, which names it `_extension`.
    path = (
        build(Source.read(loader.location)).path
        if isinstance(loader, BloodLoader)
        else vars(module).get("_extension", module).__file__
    )
    job = {
        "path": str(path), "name": module.__name__, "places": module.__blood_source__,
        "examples": examples, "seconds": seconds,
    }  # fmt: skip
    report = Report(module.__name__)
    blood = _Blood(module)
    todo: list[tuple[str, int | None]] = []
    for name in dict.fromkeys(map(name_of, blood.functions)):
        why = next(filter(None, map(_outside, blood.named(name))), "")
        try:
            blood.arguments(name)
        except TypeError as error:
            why = why or str(error)
        if why:
            report.skipped[name] = why
        else:
            todo.append((name, None))
    while todo:
        results, last = _run(job | {"functions": todo})
        for result in results:
            name, _ = todo.pop(0)
            if why := result.get("refused"):
                report.skipped[name] = why
                continue
            report.checked.append(name)
            if error := result.get("error"):
                report.problems.append(Problem(name, result["example"], error))
        if last:
            name, largest = todo.pop(0)
            if last["slow"] and largest is None:
                report.limited[name] = last["example"]
                todo.insert(0, (name, _FEW))
                continue
            report.limited.pop(name, None)
            report.checked.append(name)
            report.problems.append(Problem(name, last["example"], last["error"]))
    return report


def run(args: argparse.Namespace) -> None:
    """The `check` command."""
    from .build import Source
    from .hook import add_project

    source = Source.read(Path(args.path))
    add_project(source.module, str(source.location))
    report = check(importlib.import_module(source.module), args.examples)
    print(report)
    raise SystemExit(bool(report.problems))


def _run(job: dict) -> tuple[list[dict], dict | None]:
    """Checks functions in a new process. Returns the results, and the call that crashed it."""
    done = subprocess.run(
        [sys.executable, "-P", "-m", __name__],
        input=json.dumps(job),
        stdout=subprocess.PIPE,
        text=True,
        env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)},
    )
    lines = [json.loads(line) for line in done.stdout.splitlines()]
    results = [line for line in lines if "name" in line]
    if done.returncode == 0:
        return results, None
    calls = [line["call"] for line in lines if "call" in line]
    if done.returncode == _STUCK:
        return results, {"slow": True, "example": calls[-1], "error": lines[-1]["stuck"]}
    if done.returncode > 0:
        raise RuntimeError("the process that runs the checks failed")
    name = signal.Signals(-done.returncode).name
    return results, {"slow": False, "example": calls[-1], "error": f"ended the process ({name})"}


# The process that runs the checks.


class _Watch(threading.Thread):
    """Reports which call is running, and ends the process if it takes too long."""

    def __init__(self, seconds: float):
        super().__init__(daemon=True)
        self.seconds = seconds
        self.since: float | None = None
        self.start()

    def run(self) -> None:
        while True:
            time.sleep(0.02)
            since = self.since
            if since and time.monotonic() - since > self.seconds:
                self.give_up(f"didn't return within {self.seconds:g} s")

    def give_up(self, why: str) -> None:
        self.say(stuck=why)
        os._exit(_STUCK)

    def say(self, **line: Any) -> None:
        print(json.dumps(line), flush=True)

    @contextlib.contextmanager
    def calling(self, text: str = "") -> Generator[None]:
        if text:
            self.say(call=text)
        self.since = time.monotonic()
        try:
            yield
        except Exception as error:
            if isinstance(error, MemoryError) or "out_of_memory" in str(error):
                self.give_up(f"exceeded the {_MEMORY >> 30} GB memory limit")
            raise
        finally:
            self.since = None


def _limit_memory(more: int) -> None:
    """Limits this process's memory to `more` bytes above what it uses now."""
    _, most = resource.getrlimit(resource.RLIMIT_AS)
    if sys.platform == "darwin":
        used = 0
        while True:  # macOS refuses a limit below what is in use
            used += more >> 6
            with contextlib.suppress(ValueError):
                resource.setrlimit(resource.RLIMIT_AS, (used, most))
                break
    else:
        used = int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
    resource.setrlimit(resource.RLIMIT_AS, (used + more, most))


def _work(job: dict) -> None:
    from .build import Extension
    from .hook import load_extension

    watch = _Watch(job["seconds"])
    extension = Extension(job["name"], Path(job["path"]), {}, {})
    sys.modules[job["name"]] = ModuleType(job["name"])  # data classes look for their module there
    sys.modules[job["name"]] = module = load_extension(extension, job["name"], job["places"])
    settings = hypothesis.settings(
        max_examples=job["examples"],
        database=None,
        deadline=None,
        derandomize=True,
        phases=[hypothesis.Phase.generate, hypothesis.Phase.shrink],
        report_multiple_bugs=False,
        suppress_health_check=[
            hypothesis.HealthCheck.data_too_large,
            hypothesis.HealthCheck.filter_too_much,
            hypothesis.HealthCheck.too_slow,
        ],
        verbosity=hypothesis.Verbosity.verbose,
    )
    if importlib.util.find_spec("numpy"):
        import numpy  # noqa: F401  before the limit, which its threads could go beyond
    _limit_memory(_MEMORY)
    for name, largest in job["functions"]:
        blood = _Blood(module, largest, watch.calling)
        watch.say(name=name, **_search(blood, name, settings, watch))


def _search(blood: _Blood, name: str, settings: hypothesis.settings, watch: _Watch) -> dict:
    """Searches for a failing call, and returns the simplest one found."""
    function = blood.named(name)[0]
    fine = (*blood.declared(function), StopIteration)
    example = ""

    def hear(text: object) -> None:
        nonlocal example
        # Such as "Trying example: attempt(x=0)". The wording depends on Hypothesis's version.
        if found := re.match(r"[\w ]+: attempt(\(.*)", str(text), re.DOTALL):
            example = f"{blood.module.__name__}.{name}{_on_one_line(found[1])}"
            watch.say(call=example)

    def attempt(**values: Any) -> None:
        try:
            with watch.calling():
                blood.call(function, values)
        except Exception as error:
            if _line_of(error) or not isinstance(error, (*fine, ValueError)):
                raise
            if not isinstance(error, fine):
                if re.search(r"\) requires |must satisfy ", str(error)):
                    hypothesis.reject()
                raise

    strategies = blood.arguments(name)
    test = settings(hypothesis.given(**strategies)(attempt)) if strategies else attempt
    try:
        with with_reporter(hear):
            hear("Trying example: attempt()")
            test()
    except hypothesis.errors.Unsatisfiable:
        return {"refused": "rejected all generated arguments"}
    except Exception as error:
        for note in getattr(error, "__notes__", []):
            hear(note)
        said = str(error).partition("\n")[0]
        at = f", at {line}" if (line := _line_of(error)) else ""
        return {"example": example, "error": f"{type(error).__name__}: {said}{at}"}
    return {}


def _on_one_line(call: str) -> str:
    """Joins a call that Hypothesis wrote with one argument per line."""
    out, *lines = call.split("\n")
    for line in map(str.strip, lines):
        if line[:1] in (")", "]", "}"):
            out = out.removesuffix(",") + line
        else:
            out += line if out[-1] in "([{" else f" {line}"
    return out


def _line_of(error: BaseException) -> str:
    """The line of Blood code that raised an exception, if it is a trap."""
    frames = traceback.extract_tb(error.__traceback__)
    blood = [f for f in frames if f.filename.endswith(".blood")]
    return f"{Path(blood[-1].filename).name}:{blood[-1].lineno}" if blood else ""


if __name__ == "__main__":
    _work(json.load(sys.stdin))
