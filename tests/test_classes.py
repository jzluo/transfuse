"""Structs, enums and containers. The Blood side is in packages/shapes.blood."""

import copy
import dataclasses
import enum
import gc
import inspect
import pickle
import threading
import weakref
from collections import Counter as Tally
from datetime import timedelta
from pathlib import Path

import pytest
import shapes
from shapes import Bag, Counter, Join, Node, Point, Shape


def test_a_struct_with_only_public_fields_is_a_dataclass():
    p = Point(3, 4)
    assert dataclasses.is_dataclass(Point)
    assert repr(p) == "Point(x=3, y=4, tag=None, near=[])"
    assert Point.__module__ == "shapes" and Point.__doc__ == "A place on the plane."
    assert p.length() == 5.0
    assert Point.unit() == Point(1.0)
    assert p + Point(1, 1) == Point(4.0, 5.0)
    assert Point(1.0) < Point(2.0)
    assert pickle.loads(pickle.dumps(p)) == p
    match p:
        case Point(x, y):
            assert (x, y) == (3, 4)


def test_a_change_to_a_record_is_written_back():
    p = Point(1.0, tag="a", near=[1, 2])
    p.shift()
    assert p == Point(2.0, tag="a", near=[1, 2])
    p.shift(by=0.5)
    assert p.x == 2.5


def test_records_nest():
    tree = Node("root", [Node("a"), Node("b", [Node("c")])])
    assert shapes.count(tree) == 4
    assert shapes.chain(2) == Node("n1", [Node("n0", [Node("leaf")])])
    tree.children.append(tree)
    with pytest.raises(RecursionError, match="nests too deeply"):
        shapes.count(tree)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: shapes.count(Node("a", ["b"])), "argument 'n': expected a Node, got str"),
        (lambda: shapes.count(Node(1)), "argument 'n': expected a str, got int"),
        (lambda: shapes.next_join("Round"), "argument 'j': expected a Join, got str"),
        (lambda: Shape.Rect(1.0, "x").area(), "argument 'self': expected a float, got str"),
        (lambda: shapes.tally("abc"), "argument 'words': expected a list, got str"),
        (lambda: shapes.invert([]), "argument 'm': expected a dict, got list"),
        (lambda: shapes.evens([2]), "argument 'xs': expected a set, got list"),
        (lambda: shapes.later(5, 1), "argument 'd': expected a timedelta, got int"),
        (lambda: shapes.sum(Counter(), 5), "argument 'b': expected a Counter, got int"),
        (lambda: Point(1.0) + 5, "unsupported operand"),
        (lambda: Shape(), "use one of Shape.Circle, Shape.Rect"),
    ],
)
def test_wrong_values_are_named(make, message):
    with pytest.raises(TypeError, match=message):
        make()


def test_a_plain_enum_is_an_enum():
    assert issubclass(Join, enum.Enum) and list(Join) == [Join.Miter, Join.Round, Join.Bevel]
    assert shapes.next_join() is Join.Round
    assert shapes.next_join(Join.Bevel) is Join.Miter
    assert Join.Miter.sharp() and not Join.Round.sharp()
    assert Join.Miter < Join.Bevel


def test_an_enum_with_values_has_a_class_for_each_variant():
    circle = Shape.Circle(Point(0.0))
    assert circle.radius == 1.0 and isinstance(circle, Shape)
    group = Shape.Group([circle, Shape.Rect(2.0, 3.0), Shape.Nothing()])
    assert group.area() == 9.0
    assert shapes.doubled(group) == Shape.Group(
        [Shape.Circle(Point(0.0), 2.0), Shape.Rect(4.0, 6.0), Shape.Nothing()]
    )
    assert repr(Shape.Rect(1.0, 2.0)) == "Shape.Rect(value0=1.0, value1=2.0)"
    assert pickle.loads(pickle.dumps(group)) == group


def test_generic_structs_and_refined_types():
    assert shapes.swap_floats(shapes.Pair(1.0, 2.0)) == shapes.Pair(2.0, 1.0)
    assert shapes.swap_words(shapes.Pair("a", "b")) == shapes.Pair("b", "a")
    pair = shapes.Pair("a", "b")
    pair.more.append("c")
    assert pair == shapes.Pair("a", "b", ["c"]) and shapes.Pair("a", "b").more == []
    assert shapes.tagged(1) == shapes.Tagged[float](1.0, "plain", True, 1)
    assert shapes.remaining(30) == 70
    with pytest.raises(ValueError, match="argument 'p': must satisfy self <= 100"):
        shapes.remaining(101)


def test_containers():
    words = "a b a c a".split()
    assert shapes.tally(words) == Tally(words)
    assert shapes.invert({"x": [1, 2], "y": []}) == {1: "x", 2: "x"}
    assert shapes.evens({1, 2, 3, 4}) == {2, 4}
    cell = shapes.Cell(1, 2)
    assert shapes.numbered({cell: Join.Round}) == {shapes.Cell(1, 2): (Join.Round, 0)}
    into, seen, kinds = ["z"], {"z": 0}, set()
    shapes.add_all(into, seen, kinds, [("a", 1), ("b", 2)])
    assert (into, seen, kinds) == (["z", "a", "b"], {"z": 0, "a": 1, "b": 2}, {"a", "b"})
    assert shapes.later(timedelta(days=1, microseconds=1), -3) == timedelta(
        days=-3, microseconds=-3
    )
    assert shapes.sibling(Path("/a"), "b") == Path("/a/b") == shapes.sibling("/a", "b")


def test_defaults_and_constants():
    assert shapes.describe(1) == "x=1*2.5 0 0 1000"
    assert shapes.describe(1, limit=4, flags=[True], name="y", most=5) == "y=1*2.5 1 4 5"
    shown = str(inspect.signature(shapes.describe))
    assert shown == "(x, scale=2.5, name='x', flags=[], limit=None, most=Ellipsis)"
    assert (shapes.LIMIT, shapes.NAME, shapes.ORIGIN) == (1000, "shapes", Point(0.0, 0.0))
    assert Point.UP == Point(0.0, 1.0)


def test_blood_object_parameter_defaults():
    counter = shapes.Counter(7)
    assert shapes.sum(counter) == 12 and shapes.sum(counter, counter) == 14
    assert shapes.finish_at(5) == "at:5"
    for given in (), (counter,):
        with pytest.raises(ValueError, match="requires c.n >= least"):
            shapes.finish_at(8, *given)
    assert shapes.finish_at(5, counter) == ":7"


def test_a_struct_with_a_private_field_stays_in_blood():
    c = Counter(5, step=2)
    assert (c.bump(), c.bump()) == (7, 9)
    assert c.step == 2 and type(c).step.__doc__ is None
    c.step = 10
    assert c.bump() == 19
    assert c.label == ""
    c.label = "mine"
    assert c.name() == "mine"
    assert Counter.at(3).label == "at"
    assert shapes.sum(c, c) == 38
    assert not hasattr(c, "n")
    with pytest.raises(shapes.Exhausted) as caught:
        Counter(-1)
    assert caught.value.at == -1
    with pytest.raises(shapes.Exhausted):
        c.bump_to(5)
    assert c.bump() == 29


def test_traits_become_protocols():
    a, b = Counter.at(3), Counter.at(3)
    assert a == b and hash(a) == hash(b) and a != Counter.at(4) and a != 3
    assert str(a) == repr(a) and "3" in str(a)
    assert {a, b, Counter.at(4)} == {Counter.at(4), a}


def test_a_consumed_or_broken_object_cannot_be_used_again():
    c = Counter.at(3)
    assert c.finish() == "at:3"
    with pytest.raises(RuntimeError, match="an earlier call consumed this Counter"):
        c.bump()
    c = Counter.at(3)
    with pytest.raises(IndexError):
        c.look_down()
    assert shapes.sum(c, c) == 6
    with pytest.raises(RuntimeError, match="this Counter can't change since a call"):
        c.bump()
    c.__init__(5)
    assert c.bump() == 6
    c = Counter.at(3)
    with pytest.raises(IndexError):
        c.break_down()
    with pytest.raises(RuntimeError, match="this Counter was lost"):
        c.bump()
    c = Counter.at(3)
    with pytest.raises(RuntimeError, match="this Counter is in use"):
        c.absorb(c)
    assert c.bump() == 4
    with pytest.raises(TypeError, match="expected a Counter, got int"):
        c.joined(1)
    assert c.joined(Counter.at(1)).bump() == 6


def test_a_blood_class_can_be_subclassed():
    class Loud(Counter):
        def __init__(self, start):
            super().__init__(start * 10)
            self.calls = 0

        def bump(self):
            self.calls += 1
            return super().bump()

    c = Loud(2)
    assert c.bump() == 21 and c.calls == 1 and shapes.sum(c, c) == 42

    class Forgetful(Counter):
        def __init__(self):
            pass

    with pytest.raises(RuntimeError, match=r"Counter.__init__\(\) was never called"):
        Forgetful().bump()


def test_objects_inside_other_values():
    made = shapes.counters(3)
    assert [c.label for c in made] == ["c0", "c1", "c2"]
    name, c = shapes.labelled(4)
    assert name == "n" and c.bump() == 5
    assert shapes.labelled(0) is None
    report = shapes.report(7)
    assert report.counter.bump() == 8 and report.note == "done"
    assert shapes.Report(c).note == "done"


def test_objects_used_only_as_parameters_or_fields(folder):
    (folder / "unmade.blood").write_text(
        "namespace unmade\n\n"
        "pub struct Gauge { priv n: i64 }\n"
        "pub fn Gauge.read(g: Gauge) -> i64 { g.n }\n"
        "pub struct Four { pub x: simd<f32, 4> }\n"
        "pub struct Pair { pub a: Four, pub b: Four }\n"
    )
    import unmade

    assert unmade.Gauge.read and unmade.Four
    assert [f.name for f in dataclasses.fields(unmade.Pair)] == ["a", "b"]


def test_objects_cannot_be_copied_by_accident():
    with pytest.raises(TypeError):
        copy.copy(Counter())
    with pytest.raises(TypeError):
        pickle.dumps(Counter())


def test_python_protocols():
    bag = Bag([5, 6, 7])
    assert len(bag) == 3 and bag[1] == 6 and 7 in bag and 8 not in bag
    with pytest.raises(IndexError, match="index 3 is out of range"):
        bag[3]
    assert bag.size == 3 and not hasattr(bag, "colour")
    with pytest.raises(AttributeError, match="'Bag' object has no attribute 'colour'"):
        bag.colour  # noqa: B018
    assert list(bag + Bag([8])) == [5, 6, 7, 8]
    assert bag(10) == 30
    with pytest.raises(TypeError, match="unsupported operand"):
        bag + 5
    with bag as same:
        assert same is bag
    assert len(bag) == 0


def test_objects_are_freed():
    def live():
        many = [Counter.at(i) for i in range(60_000)]
        return len(many)

    assert live() == 60_000
    gc.collect()
    assert live() == 60_000


def test_threads_share_an_object():
    c = Counter.at(0)
    trouble = []

    def read():
        try:
            for _ in range(3000):
                assert shapes.sum(c, c) == 0
        except Exception as error:
            trouble.append(error)

    threads = [threading.Thread(target=read) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not trouble and c.bump() == 1


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("apply", "Python can't pass a"),
        ("by_place", "isn't hashable in Python"),
        ("set_scalar", "return the new value instead"),
        ("kind", "Python would call both `class` and `class_` `class_`"),
        ("in_order", "without the bound `nd.Real` or `nd.Scalar`"),
    ],
)
def test_what_cannot_cross_says_why(name, reason):
    with pytest.raises(AttributeError, match=reason):
        getattr(shapes, name)


def test_an_object_that_blood_lends_is_copied():
    c = Counter(5)
    copy = shapes.borrow_out(c)
    copy.bump()
    assert (copy.bump(), c.bump()) == (7, 6)


def test_there_is_room_for_many_objects():
    class Loop(Counter):
        def __init__(self):
            super().__init__(0)
            self.me = self

    for _ in range(2):
        alive = [Counter(i) for i in range(100_000)]
        assert all(c.bump() == i + 1 for i, c in enumerate(alive))
        alive[::2] = [Loop() for _ in alive[::2]]
        assert sum(c.bump() for c in alive) == 50_000 + sum(range(3, 100_003, 2))


def test_weak_references():
    c = Counter(1)
    seen = weakref.ref(c)
    assert seen() is c
    point = Point(1, 2)
    assert weakref.ref(point)() is point
    del c
    gc.collect()
    assert seen() is None
