"""Operations on Python objects, other than calls. The Blood side is in packages/objects.blood."""

import array
import sys

import numpy as np
import objects
import pytest


class Convertible:
    def __array__(self, dtype=None, copy=None):
        return np.array([1.0, 7.0])


def test_numbers_cross_all_at_once():
    grid = np.arange(6, dtype=np.int16).reshape(2, 3)
    assert objects.floats(grid[:, ::-1]) == [2, 1, 0, 5, 4, 3]
    assert objects.floats(np.array([1.5, 2], dtype=">f8")) == [1.5, 2]
    for dtype in np.float16, ">f8", np.longdouble:
        assert objects.floats(np.array([[1.5, 2], [3, 4]], dtype=dtype)) == [1.5, 2, 3, 4]
    assert objects.floats(np.array([1, 2.5], dtype=object)) == [1, 2.5]
    assert objects.floats(array.array("f", [3.25])) == [3.25]
    assert objects.floats(x / 2 for x in range(3)) == [0, 0.5, 1]
    assert objects.floats(Convertible()) == [1, 7]
    assert objects.floats([]) == objects.floats(np.array([])) == []
    assert objects.ints(np.array([[1], [255]], dtype=np.uint8)) == [1, 255]
    assert objects.ints([True, -(2**63)]) == [1, -(2**63)]
    assert objects.texts(iter(["a", "", "é"])) == ["a", "", "é"]
    made = objects.array([1, 2, 3, 4, 5, 6], [2, 3])
    assert made.dtype == np.float64 and made.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert objects.array([], [0, 3]).shape == (0, 3)
    with pytest.raises(ValueError, match="2 numbers don't fill an array"):
        objects.array([1, 2], [3, 4])


@pytest.mark.parametrize(
    "function, value, error",
    [
        ("floats", ["a"], TypeError),
        ("floats", 5, TypeError),
        ("floats", [[1.0, 2.0]], TypeError),
        ("floats", np.array([1j]), TypeError),
        ("floats", np.array([1j], dtype=">c16"), TypeError),
        ("floats", [np.complex64(1j)], TypeError),
        ("floats", [np.array(np.complex64(1j), dtype=object)], TypeError),
        ("ints", [1.5], TypeError),
        ("ints", np.array([1.0]), TypeError),
        ("ints", [2**63], OverflowError),
        ("ints", np.array([2**63], dtype=np.uint64), OverflowError),
        ("texts", ["a", 3], TypeError),
    ],
)
def test_numbers_that_would_change_are_refused(function, value, error):
    with pytest.raises(error):
        getattr(objects, function)(value)


class Manager:
    def __enter__(self):
        return "inside"

    def __exit__(self, *error):
        self.error = error
        return True


def test_a_context_manager_hears_of_every_failure():
    manager = Manager()
    assert objects.enter(manager, 0) == "inside" and manager.error == (None, None, None)
    with pytest.raises(objects.Odd):
        objects.enter(manager, 1)
    assert manager.error[0] is RuntimeError
    with pytest.raises(AttributeError) as raised:
        objects.enter(manager, 2)
    assert manager.error[1] is raised.value


class Counted:
    alive = most = 0

    def __init__(self):
        Counted.alive += 1
        Counted.most = max(Counted.most, Counted.alive)

    def __del__(self):
        Counted.alive -= 1

    def __str__(self):
        return "ab"


def test_long_loops_let_go_of_their_objects():
    assert objects.total(Counted() for _ in range(1000)) == 2000
    assert Counted.alive == 0 and Counted.most <= 2
    with pytest.raises(objects.Odd):
        objects.total([1, None])
    with pytest.raises(RuntimeError, match=r"after the python\.tidy it came from"):
        objects.stale()
    assert objects.around("a") == "abcdbe"
    assert "KeyError: 'k'" in objects.report({})
    thing = object()
    before = sys.getrefcount(thing)
    kept = objects.kept(thing)
    assert kept[0] is thing
    del kept
    assert sys.getrefcount(thing) == before


def test_get_only_forgives_a_missing_key():
    assert objects.get({"a": 1}, "a") == 1
    assert objects.get({}, "a") is None and objects.get([1], 5) is None
    with pytest.raises(TypeError):
        objects.get({}, [])
