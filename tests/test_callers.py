"""Callbacks and Python objects in Blood. The Blood side is in packages/callers.blood."""

import math
import signal
import threading
import time
from fractions import Fraction

import arrays
import callers
import numpy as np
import pytest


def test_blood_calls_back():
    assert callers.integrate(math.sin, 0.0, math.pi) == pytest.approx(2.0, abs=1e-5)
    assert callers.integrate(lambda x: 1, 0, 2, n=3) == pytest.approx(2.0)
    assert callers.sorted_by([3, 1, 2], lambda a, b: a > b) == [3, 2, 1]
    assert callers.kept(["a", "bb", ""], bool) == ["a", "bb"]


def test_callback_arguments_and_results():
    seen = []
    callers.each(3, lambda i, word: seen.append((i, word)))
    assert seen == [(0, "even"), (1, None), (2, "even")]
    assert callers.kept(["a", "bb", "c"], lambda w: len(w) == 1) == ["a", "c"]
    y = np.array([1.0, 0.0])
    for _ in range(100):
        y = callers.rk2(lambda t, y: np.array([y[1], -y[0]]), 0.0, y, 0.01)
    np.testing.assert_allclose(y, [math.cos(1), -math.sin(1)], atol=1e-4)
    # A callback can return anything that converts.
    assert callers.rk2(lambda t, y: [1, 1], 0.0, [0, 0], 1.0).tolist() == [1.0, 1.0]


def test_an_exception_in_a_callback_comes_out():
    def fail(x):
        raise KeyError("mine")

    for call in (
        lambda: callers.integrate(fail, 0.0, 1.0),
        lambda: callers.kept(["a"], fail),
        lambda: callers.each(1, lambda i, w: fail(i)),
    ):
        with pytest.raises(KeyError, match="mine") as caught:
            call()
        assert caught.traceback[-1].name == "fail"
    with pytest.raises(
        TypeError, match=r"integrate\(\) callback 'f' returned: expected a float, got str"
    ):
        callers.integrate(str, 0.0, 1.0)
    with pytest.raises(
        TypeError, match=r"kept\(\) callback 'keep' returned: expected a bool, got int"
    ):
        callers.kept(["a"], len)
    with pytest.raises(TypeError, match="argument 'f': expected a callable, got int"):
        callers.integrate(5, 0.0, 1.0)


def test_a_callback_can_call_blood():
    def inner(x):
        return callers.integrate(lambda y: x * y, 0.0, 1.0, n=10)

    assert callers.integrate(inner, 0.0, 1.0, n=10) == pytest.approx(0.25)


def test_an_array_in_use_is_protected():
    a = np.zeros((4, 6))

    def fill(part, use):
        callers.fill(part, lambda i: use() or 1.0)

    # `arrays` is a separate extension.
    for use in (lambda: arrays.at2(a, 0, 0) * 0, lambda: callers.fill(a[1], float)):
        with pytest.raises(RuntimeError, match="'a': another call is changing this array"):
            fill(a[:, 1], use)
    with pytest.raises(RuntimeError, match="'a': another call is reading this array"):
        callers.rk2(lambda t, y: callers.fill(a[0], float) or y, 0.0, a[0], 0.1)
    apart = [a[:, 2], a[:, 0], a[::-1, 5], a[:0, 1], a.T[4, ::2]]
    for part in apart:
        fill(a[:, 1], lambda part=part: callers.fill(part, float))
    fill(a[1::2, 3], lambda: callers.fill(a[::2, 3], float))
    assert a[:, 1].tolist() == [1.0] * 4
    fill(a[0], float)  # claims are released after a call


def test_other_threads_run_between_callbacks():
    ticks = []
    done = threading.Event()

    def tick():
        while not done.is_set():
            ticks.append(1)
            time.sleep(0.001)

    thread = threading.Thread(target=tick)
    thread.start()
    callers.integrate(lambda x: time.sleep(0.001) or 1.0, 0.0, 1.0, n=30)
    done.set()
    thread.join()
    assert len(ticks) > 5


def test_a_method_with_a_callback():
    s = callers.Solver()
    assert s.bisect(lambda x: x * x - 2, (0.0, 2.0)) == pytest.approx(math.sqrt(2))
    assert s.steps() > 20
    used = []

    def nosy(x):
        with pytest.raises(RuntimeError, match="in use by another call"):
            s.steps()
        used.append(x)
        return x - 1

    s.bisect(nosy, (0.0, 2.0), tol=0.5)
    assert used
    with pytest.raises(ZeroDivisionError):
        s.bisect(lambda x: 1 / 0, (0.0, 1.0))
    with pytest.raises(RuntimeError, match="this Solver was lost"):
        s.steps()


def test_python_objects_in_blood():
    assert callers.real_part(3 + 4j) == 3.0
    assert callers.title([1, 2]) == "list [1, 2] 2"
    assert callers.title(5) == "int 5 0"
    assert callers.total(range(5)) == 10
    assert callers.build(7) == {"numbers": [7, 0.5, None, True], "pair": ("é", b"\0\xff")}
    assert callers.dumps({"a": [1]}, 1) == '{\n "a": [\n  1\n ]\n}'
    assert callers.lookup({"a": Fraction(1, 2)}, "a") == Fraction(1, 2)
    assert callers.lookup({}, "a") is None
    assert callers.double(4) == 8
    assert callers.all_equal([1, 1.0, True]) and not callers.all_equal([1, 2])

    class Thing:
        pass

    thing = Thing()
    callers.rename(thing, "new")
    assert thing.name == "new"


def test_python_errors_pass_through_blood():
    with pytest.raises(AttributeError, match="'str' object has no attribute 'real'"):
        callers.real_part("x")
    with pytest.raises(TypeError, match="unhashable"):
        callers.lookup({}, [])
    with pytest.raises(ValueError, match="^n is negative$"):
        callers.double(-1)

    class Odd:
        @property
        def real(self):
            raise OSError(5, "odd")

    with pytest.raises(OSError, match="odd") as caught:
        callers.real_part(Odd())
    assert caught.traceback[-1].name == "real"


def test_an_object_kept_past_its_call_is_refused():
    keeper = callers.Keeper([1])
    with pytest.raises(RuntimeError, match="used after its call returned"):
        keeper.get()


def test_blood_can_be_interrupted():
    signal.signal(signal.SIGALRM, lambda *_: 1 / 0)
    signal.setitimer(signal.ITIMER_REAL, 0.05)
    with pytest.raises(ZeroDivisionError):
        callers.wait()


def test_what_needs_the_gil_has_to_say_so():
    with pytest.raises(AttributeError, match="needs `python.Python`"):
        callers.unmarked  # noqa: B018
