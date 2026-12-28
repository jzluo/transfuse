"""`@python` lines in doc comments. The Blood side is in packages/looks.blood."""

import asyncio
import collections.abc
import dataclasses
import enum
import inspect
import pickle
import statistics

import looks
import pytest
from looks import LooksError, Rejected, Spot, Stack

import transfuse.build


def test_signatures():
    assert looks.join("-", "a", "b", "c") == "a-b-c" and looks.join("-") == ""
    assert looks.tally(1, 2, 3, times=2, a=4, b=5) == 30 and looks.tally(1) == 1
    assert looks.area(2.0) == 2.0 and looks.area(2, height=3, scale=2) == 12.0
    assert str(inspect.signature(looks.area)) == "(width, /, height=1.0, *, scale=1.0)"
    assert str(inspect.signature(looks.tally)) == "(first, *rest, times=1, **named)"
    # Python's `None` for `other` would be `.None`, so its default isn't shown as `None`.
    assert str(inspect.signature(looks.labelled)) == "(k='it', digits=2, other=Ellipsis)"
    assert looks.labelled() == looks.labelled("it", 2) == "name it, 2 digits, nothing"
    assert looks.join.__doc__.startswith("Joins the parts.\n\npub fn join_all(")
    assert not hasattr(looks, "join_all") and "hidden" not in dir(looks)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: looks.area(width=1), r"unexpected keyword argument 'width'"),
        (lambda: looks.area(1, 2, 3), r"takes 2 positional arguments but 3 were given"),
        (lambda: looks.area(1, 2, height=3), r"multiple values for argument 'height'"),
        (lambda: looks.area(), r"missing required argument 'width'"),
        (lambda: looks.join("a", 1), r"argument 'parts'.*expected a str, got int"),
        (lambda: looks.tally(1, x="a"), r"argument 'named'.*expected an int, got str"),
        (lambda: looks.tally(1, first=2), r"multiple values for argument 'first'"),
    ],
)
def test_arguments_that_do_not_fit(call, message):
    with pytest.raises(TypeError, match=message):
        call()


def test_async_functions_run_beside_the_event_loop():
    async def main():
        assert inspect.iscoroutinefunction(looks.slow_sum)
        first, second = await asyncio.gather(looks.slow_sum([1, 2]), Stack(3, 4).total(scale=2))
        with pytest.raises(Rejected) as raised:
            await looks.slow_sum([-1])
        return first, second, raised.value.at

    assert asyncio.run(main()) == (3, 14, -1)
    assert asyncio.run(Stack.largest([1, 4, 2])) == 4
    assert str(inspect.signature(looks.slow_sum)) == "(xs)"


def test_exceptions_have_the_bases_they_ask_for():
    assert Rejected.__bases__ == (LooksError,) and LooksError.__bases__ == (ValueError,)
    with pytest.raises(ValueError, match="no") as raised:
        looks.fail_plainly()
    assert type(raised.value) is LooksError


def test_an_error_can_raise_an_existing_exception():
    assert looks.most_common([3, 3]) == 3
    with pytest.raises(statistics.StatisticsError, match=r"^Empty$") as raised:
        looks.most_common([])
    assert type(raised.value) is statistics.StatisticsError and raised.value.variant == "Empty"
    with pytest.raises(statistics.StatisticsError, match=r"^Tied\(other=5\)$") as raised:
        looks.most_common([3, 5])
    assert raised.value.variant == "Tied" and raised.value.other == 5
    with pytest.raises(TimeoutError, match=r"^Late$"):
        looks.wait()
    assert not hasattr(looks, "Late") and not hasattr(looks, "Unclear")

    class Bell:
        def ring(self, times):
            if times > 3:
                raise TimeoutError("still ringing")
            return times

    assert looks.ring(2, bell=Bell()) == 2 and looks.ring(9, bell=Bell()) == -1


def test_properties():
    s = Stack(1, 2)
    assert s.top == 2 and Stack().top is None
    s.top = 5
    assert s[1] == 5 and Stack.top.__doc__ == "The last one in."
    with pytest.raises(AttributeError):
        del s.top


def test_class_methods_make_their_own_class():
    class Tall(Stack):
        pass

    class Far(Spot):
        pass

    assert type(Tall.upto(3)) is Tall and len(Tall.upto(3)) == 3
    assert type(Stack.upto(1)) is Stack
    assert type(Far.origin()) is Far and Far.origin().x == 0


def test_abstract_bases_and_traits():
    s = Stack(7)
    assert isinstance(s, collections.abc.Sequence)
    assert list(s) == [7] and 7 in s and s.index(7) == 0 and s.count(8) == 0
    assert s.size() == 1 and s.grown(2).size() == 3 and Spot(1).grown() == Spot(2, 1)
    assert isinstance(s, looks.Sized2) and isinstance(Spot(1), looks.Sized2)
    assert not isinstance(3, looks.Sized2)

    class Half(looks.Sized2):
        def size(self):
            return 1

    with pytest.raises(TypeError, match="grown"):
        Half()


def test_a_base_class_has_to_get_what_it_needs(tmp_path):
    file = tmp_path / "odd.blood"
    code = "pub struct Odd { priv n: i64 }\npub fn Odd.new() -> Odd { Odd { n: 1 } }"
    file.write_text(f"namespace odd\n\n/// @python class Odd(Sequence[int])\n{code}\n")
    with pytest.raises(transfuse.build.BuildError, match="needs `__getitem__`, `__len__`"):
        transfuse.build.build(transfuse.build.Source.read(file))


@pytest.mark.parametrize("role", ["staticmethod", "classmethod"])
def test_a_method_cannot_be_made_static(tmp_path, role):
    file = tmp_path / "odd.blood"
    code = "pub struct Odd { priv n: i64 }\npub fn Odd.new() -> Odd { Odd { n: 1 } }"
    method = f"/// @python @{role} def get(o)\npub fn Odd.get(o: Odd) -> i64 {{ o.n }}"
    file.write_text(f"namespace odd\n\n{code}\n{method}\n")
    with pytest.raises(transfuse.build.BuildError, match=f"`@{role}` is for a `T.name`"):
        transfuse.build.build(transfuse.build.Source.read(file))


def test_frozen_records_and_numbered_enums():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Spot(1).x = 2
    assert issubclass(looks.Level, enum.IntEnum) and looks.other(looks.Level.Low) == 1


def test_named_tuple_struct():
    low, high = found = looks.span([3, 1, 2])
    assert (low, high) == (1.0, 3.0) == found and found.high == 3.0
    assert repr(found) == "Range(low=1.0, high=3.0)" and "Span" in str(found)
    assert looks.Range.__doc__ == "The lowest and the highest value."
    assert found.width == 2.0 and looks.Range.UNIT == looks.Range(0) == (0, 1)
    assert looks.numbered([found, (again := looks.Range(1, 5))]) == {found: 0, again: 1}
    assert pickle.loads(pickle.dumps(found)) == found < again
    with pytest.raises(TypeError, match="expected a Range, got tuple"):
        looks.numbered([(1.0, 2.0)])

    class Wide(looks.Range):
        pass

    assert type(Wide.upto(2)) is Wide and Wide.upto(2).width == 2


@pytest.mark.parametrize("name", ["shift", "widen"])
def test_mut_parameter_rejects_frozen_dataclass_and_named_tuple(name):
    with pytest.raises(AttributeError, match="can't see a change to it; return the new value"):
        getattr(looks, name)


def test_named_tuple_defaults_and_nesting():
    assert [*inspect.signature(looks.Part).parameters] == ["class_", "within", "parts"]
    first, second = looks.Part("a"), looks.Part(class_="b")
    first.parts.append(second)
    assert second == ("b", (-1.0, 1.0), []) and type(second.within) is looks.Range
    assert looks.Part("a", looks.Range(0), [second]).within.low == 0
    assert looks.Part("a", parts=[second])._replace(class_="c").parts == [second]
    with pytest.raises(TypeError, match="takes from 2 to 4 positional arguments but 5 were given"):
        looks.Part("a", looks.Range(0), [], 1)
    assert looks.count(first) == 2 and looks.sections(1).parts == [looks.Part("leaf")]
    first.parts.append(first)
    with pytest.raises(RecursionError, match="nests too deeply"):
        looks.count(first)


@pytest.mark.parametrize(
    ("bases", "code", "message"),
    [
        ("NamedTuple", "struct Odd { priv n: i64 }", "only a struct with public fields"),
        ("NamedTuple", "enum Odd { A, B(i64) }", "only a struct with public fields"),
        ("NamedTuple", "struct Odd { pub at: i64 }", "an error can't be a `NamedTuple`"),
        ("NamedTuple, Sized", "struct Odd { pub n: i64 }", "or have other bases"),
        ("NamedTuple", "struct Odd { pub _n: i64 }", "can't start with `_`: `_n`"),
        (
            "NamedTuple",
            "struct Odd { pub a: i64, pub b: Vec<i64> = [], pub c: i64 }",
            "`c` has to come before `b`",
        ),
    ],
)
def test_invalid_named_tuple_directives_fail_build(tmp_path, bases, code, message):
    file = tmp_path / "odd.blood"
    use = "fails { Odd } { fail Odd { at: 1 } }" if "at:" in code else "-> Option<Odd> { .None }"
    line = f"/// @python class T({bases})"
    file.write_text(f"namespace odd\n\n{line}\npub {code}\npub fn f() {use}\n")
    with pytest.raises(transfuse.build.BuildError) as raised:
        transfuse.build.build(transfuse.build.Source.read(file))
    assert message in str(raised.value) and "odd.Odd" in str(raised.value)


def test_choices_of_types():
    given = [1, "a", None, True.__index__()]
    assert looks.swapped(given) == {"number 1": 1, "name a": "a", "nothing": None}
    assert looks.Key == int | str | None
    with pytest.raises(TypeError, match=r"expected int \| str \| None, got float"):
        looks.describe(1.5)
    assert looks.sum(2) == looks.sum(2.0) == looks.sum([0.5, 1.5]) == looks.sum(b"ab") == 2.0
    assert looks.sum(Spot(3, 4)) == 7.0
    assert looks.twice(1.5) == 3.0
    assert [*map(looks.kind_of, ([1.0], (1.0, 2.0), 1))] == ["list", "list", "number"]
    assert [*map(looks.kind_of, (looks.Range(1), looks.Level.High))] == ["range", "level"]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("def f(a, b)", "the function has 1 parameter, not 2"),
        ("def f(x=1)", "default values go in the Blood signature"),
        ("def f(*x)", "`x` must have the type `Vec`"),
        ("@property def f(x)", "a property takes its object first"),
        (
            "rename f",
            "must be a Python `def`, `class` or `type` line, `skip`, `text module.Class` or "
            "`raise module.Class`",
        ),
        ("class F", "a function needs a `def`"),
        ("raise Mistake", "Python has no built-in exception `Mistake`"),
        ("@staticmethod def f(x)", "is for a `T.name` that doesn't take a `T` first"),
    ],
)
def test_a_line_that_cannot_be_followed_is_an_error(tmp_path, line, message):
    file = tmp_path / "odd.blood"
    file.write_text(f"namespace odd\n\n/// @python {line}\npub fn g(x: i64) -> i64 {{ x }}\n")
    with pytest.raises(transfuse.build.BuildError) as raised:
        transfuse.build.build(transfuse.build.Source.read(file))
    assert message in str(raised.value) and "odd.g" in str(raised.value)
