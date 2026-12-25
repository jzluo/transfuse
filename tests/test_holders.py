"""Values inside other values. The Blood side is in packages/holders.blood."""

import gc
import weakref
from collections.abc import Sequence

import holders
import pytest
from holders import Row


def numbers(row):
    return [row[i] for i in range(len(row))]


@pytest.mark.parametrize("length", [0, 1, 7])
def test_slices(length):
    row, plain = Row(list(range(length))), list(range(length))
    ends = (None, -9, -7, -1, 0, 1, 3, 7, 9, 2**70, -(2**70))
    for start in ends:
        for stop in ends:
            for step in (None, -9, -2, -1, 1, 2, 9, 2**70):
                at = slice(start, stop, step)
                assert numbers(row[at]) == plain[at], at


def test_a_row_is_a_sequence():
    row = Row([1, 2, 3])
    assert isinstance(row, Sequence)
    assert (row[0], row[-1], list(row), 2 in row, row.index(3)) == (1, 3, [1, 2, 3], True, 2)
    with pytest.raises(IndexError, match="index 3 is out of range"):
        row[3]
    with pytest.raises(TypeError, match=r"expected int \| slice, got str"):
        row["a"]
    with pytest.raises(ValueError, match="step"):
        row[::0]
    assert holders.same(slice(None, 5)) == slice(None, 5)


def test_objects_inside_arguments_are_copied():
    a, b = Row([1, 2]), Row([3])
    out = holders.joined([a, b, a], b)
    assert numbers(out) == [1, 2, 3, 1, 2, 3]
    a.add(9)
    assert numbers(out) == [1, 2, 3, 1, 2, 3]
    table = holders.Table("t", [b, a])
    longest = holders.longest(table)
    assert numbers(longest) == [1, 2, 9] and longest is not a
    assert holders.longest(holders.Table("t", [])) is None
    with pytest.raises(TypeError, match="'rows': expected a Row, got int"):
        holders.joined([a, 5])
    a.add(1)  # it isn't in use any more


def test_containers_of_objects_are_copied_out():
    shelf = holders.Shelf([holders.Table("a", [Row([1]), Row([2, 3])]), holders.Table("b", [])])
    shelf.first.add(9)
    shelf.tables["a"][0].rows[0].add(9)
    assert numbers(shelf.first) == numbers(shelf.tables["a"][0].rows[0]) == [1]
    assert numbers(shelf.best) == [2, 3] and shelf.tables["b"][0].rows == []
    shelf.tables = {name: shelf.tables["a"] for name in "xy"}
    assert [numbers(one.first) for one in shelf.split()] == [[1], [1]]
    assert holders.queues(2) == [[0], [1]]


def test_objects_that_blood_lends_are_copied():
    seen = {}

    def pick(name, row):
        seen[name] = row
        return name == "x"

    assert holders.named({"x": Row([1]), "y": Row([])}, pick) == ["x"]
    seen["x"].add(2)
    assert numbers(seen["x"]) == [1, 2]


def test_a_copy_holds_the_same_python_object():
    class Thing:
        pass

    thing = Thing()
    ref = weakref.ref(thing)
    label = holders.last([holders.Label(1), holders.Label(thing)])
    del thing
    gc.collect()
    assert label.on() is ref()
    del label
    assert ref() is None


def test_other_containers():
    assert list(holders.ordered({"b": 1, "a": 2}).items()) == [("b", [1]), ("a", [2])]
    assert [numbers(r) for r in holders.rows(3).values()] == [[0], [1], [2]]
    assert list(holders.sorted_map({3: "c", 1: "a", 2: "b"})) == [1, 2, 3]
    assert holders.sorted_set({"b", "a"}) == {"a", "b"}
    assert holders.turned([1, -2, 3]) == [3, None, 1]
    assert holders.boxed([1, 2]) == [1, 2]


@pytest.mark.parametrize("place", ["slot", "nested slot", "box", "row", "drawer"])
def test_objects_behind_private_types_and_in_containers(place):
    class Thing:
        pass

    thing = Thing()
    ref = weakref.ref(thing)
    drawer = holders.Drawer()
    drawer.put(place, thing)
    del thing
    gc.collect()
    assert gc.get_referents(drawer).count(ref()) >= 1
    drawer.clear()
    gc.collect()
    assert ref() is None
