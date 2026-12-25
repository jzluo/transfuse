"""Python objects that stay in Blood after a call. The Blood side is in packages/keepers.blood."""

import gc
import sys
import weakref

import keepers
import pytest


class Thing:
    """An object with weak references, to check when it is released."""


def thing():
    made = Thing()
    return made, weakref.ref(made)


def test_objects_come_back_as_they_were():
    q = keepers.Queue()
    items = [Thing() for _ in range(300)]
    for i, item in enumerate(items):
        q.push(i % 7, item)
    del item
    gc.collect()
    assert len({sys.getrefcount(x) for x in items}) == 1
    out = [q.pop() for _ in range(300)]
    assert {id(x) for x in out} == {id(x) for x in items}
    assert [items.index(x) % 7 for x in out] == sorted((i % 7 for i in range(300)), reverse=True)
    assert q.pop() is None


def test_what_a_value_lets_go_of_is_gone():
    q = keepers.Queue()
    a, ref_a = thing()
    b, ref_b = thing()
    q.push(1, a)
    q.push(2, b)
    del a, b
    assert q.pop() is ref_b()
    assert ref_b() is None and ref_a() is not None
    q.clear()
    assert ref_a() is None
    c, ref_c = thing()
    q.push(1, c)
    del c, q
    assert ref_c() is None


def test_a_call_that_fails_keeps_what_it_changed():
    q = keepers.Queue()
    a, ref = thing()
    with pytest.raises(OverflowError):
        q.push_twice(a, 1)
    del a
    assert ref() is not None
    assert q.pop() is ref()
    assert ref() is None


def test_objects_move_between_values():
    q, other = keepers.Queue(), keepers.Queue()
    a, ref = thing()
    other.push(1, a)
    del a
    q.steal(other)
    del other
    assert ref() is not None and len(q) == 1
    b, ref_b = thing()
    more = keepers.Queue()
    more.push(2, b)
    del b
    both = q.merge(more)
    del more, q
    assert both.pop() is ref_b() and both.pop() is ref()
    assert ref() is None and ref_b() is None


@pytest.mark.parametrize("move", [lambda a, b: a.pour(b), lambda a, b: b.steal(a)])
def test_objects_move_between_two_values_that_change(move):
    source, target = keepers.Queue(), keepers.Queue()
    kept, ref = thing()
    source.push(1, kept)
    del kept
    move(source, target)
    gc.collect()
    assert len(source) == 0 and target.pop() is ref()
    assert ref() is None


def test_handlers():
    seen = []
    s = keepers.Signal()
    assert s.last is None
    s.connect("a", seen.append)
    s.connect("b", lambda x: seen.append(-x))
    assert s.emit(5) == 2 and seen == [5, -5] and s.last == 5
    s.connect("a", lambda x: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        s.emit(5)
    s.last = "other"
    assert s.last == "other"


def test_the_garbage_collector_sees_through_blood():
    class Owner(Thing):
        def __init__(self):
            self.signal = keepers.Signal()
            self.signal.connect("me", self.handle)
            self.tree = keepers.Tree([1, self, 2])
            self.tree.remember(self)

        def handle(self, x):
            pass

    owner = Owner()
    ref = weakref.ref(owner)
    assert owner in gc.get_referents(owner.tree)
    del owner
    gc.collect()
    assert ref() is None


def test_object_that_stores_its_own_array_is_freed():
    class Recording(keepers.Recording):
        pass

    note, seen = thing()
    recording = Recording([1.0, 2.0], [note])
    del note
    recording.cached = recording.samples()
    gone = weakref.ref(recording)
    del recording
    gc.collect()
    assert gone() is None and seen() is None

    notes = [thing()[0]]
    recording, seen = Recording([1.0, 2.0], notes), weakref.ref(notes[0])
    notes += [recording.samples(), recording]
    gone, samples = weakref.ref(recording), recording.samples()
    del recording, notes
    gc.collect()
    assert gone() is None and seen() is None
    assert samples.tolist() == [1.0, 2.0]


def test_large_values_are_gone_through_now_and_then():
    q = keepers.Queue()
    for i in range(20_000):
        q.push(-i, i + 1_000_000)
    a, ref = thing()
    q.push(1, a)
    del a
    assert q.pop() is ref()
    for _ in range(20_000):
        q.push(1, None)
        q.pop()
    assert ref() is None


def test_same_objects_are_equal():
    a = [1]
    assert keepers.is_same(a, a) and not keepers.is_same(a, [1])


def test_an_id_that_python_did_not_give():
    with pytest.raises(RuntimeError, match="this python.Kept doesn't hold an object"):
        keepers.made_up()
