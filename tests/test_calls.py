"""Values that cross between Python and Blood. The Blood side is in packages/kitchen.blood."""

import array
import inspect
import resource
import sys
import threading
import time
import traceback

import kitchen
import numpy as np
import pytest


@pytest.mark.parametrize("bits", [8, 16, 32, 64])
@pytest.mark.parametrize("sign", ["i", "u"])
def test_integers_keep_their_whole_range_and_refuse_the_rest(sign, bits):
    if (sign, bits) == ("i", 8):
        same = lambda x: kitchen.add_i8(x, 0)  # noqa: E731
    else:
        same = getattr(kitchen, f"same_{sign}{bits}")
    low, high = (0, 2**bits - 1) if sign == "u" else (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    assert (same(low), same(high)) == (low, high)
    for outside in (low - 1, high + 1, 2**70):
        with pytest.raises(OverflowError, match=f": {outside} is out of range for {sign}{bits}"):
            same(outside)


def test_other_scalars():
    assert kitchen.same_f64(1) == 1.0
    assert kitchen.same_f32(0.1) == pytest.approx(0.1, abs=1e-7)
    assert kitchen.same_i64(np.int32(7)) == 7
    assert kitchen.flip(True) is False
    assert kitchen.taken(3) == 3
    assert kitchen.nothing() is None
    assert (kitchen.or_zero(None), kitchen.or_zero(-4)) == (0, -4)


def test_text():
    assert kitchen.shout("né🩸", 2) == "né🩸né🩸"
    assert kitchen.own_text("a\0b") == "a\0b!"
    assert (kitchen.greet(None), kitchen.greet("Ada")) == ("hi you", "hi Ada")
    assert kitchen.lengths(["a", "", "née"]) == [1, 0, 4]
    assert kitchen.lengths([]) == []
    assert kitchen.first_word("one two") == "one"
    with pytest.raises(UnicodeEncodeError):
        kitchen.own_text("\ud800")


def test_buffers_and_lists_are_both_accepted():
    for xs in ([1, 2.5], (1, 2.5), array.array("d", [1, 2.5]), np.array([1, 2.5])):
        assert kitchen.total(xs) == 3.5
    assert kitchen.total([]) == kitchen.total(np.array([])) == 0
    assert kitchen.total_f32(np.array([1, 2.5], "f4")) == 3.5
    assert kitchen.total_i32(np.array([-1, 5], "i4")) == 4
    for data in (b"\x01\xff", bytearray(b"\x01\xff"), memoryview(b"\x01\xff"), [1, 255]):
        assert kitchen.checksum(data) == 256
    assert kitchen.with_end([1, 2], 3) == [1, 2, 3]
    assert kitchen.reversed_bytes(b"abc") == b"cba"
    assert kitchen.halves([1, 3]) == [0.5, 1.5]


def test_mut_slices_write_to_the_callers_memory():
    xs = np.array([1.0, 2.0, 3.0])
    kitchen.scale(xs, 2)
    kitchen.scale(xs[1:], by=10)
    assert xs.tolist() == [2, 40, 60]
    target = bytearray(4)
    kitchen.copy_into(b"abc", target)
    assert target == b"abc\0"


def test_other_buffers_are_converted_when_nothing_is_lost():
    assert kitchen.total(np.arange(4.0)[::2]) == 2.0
    assert kitchen.total(np.arange(4)) == 6.0
    assert kitchen.total(np.arange(4.0, dtype=">f8")) == 6.0
    unaligned = np.frombuffer(b"\0" * 25, np.uint8)[1:].view(np.float64)
    assert kitchen.total(unaligned) == 0.0
    assert kitchen.total(array.array("f", [1, 2])) == 3.0


@pytest.mark.parametrize(
    ("xs", "error", "message"),
    [
        (np.ones((2, 2)), ValueError, "expected 1 dimension, got 2"),
        (np.ones(3, complex), TypeError, "expected an array or list of float64, got an array of"),
        ("12", TypeError, "expected an array or list of float64, got str"),
        (None, TypeError, "got NoneType"),
        ([1.0, "2"], TypeError, "expected a float, got str"),
    ],
)
def test_unsuitable_buffers_are_refused(xs, error, message):
    with pytest.raises(error, match=r"total\(\) argument 'xs': .*" + message):
        kitchen.total(xs)


def test_memory_that_cannot_be_written_is_refused():
    with pytest.raises(ValueError, match="the array is read-only"):
        kitchen.copy_into(b"abc", b"xyz")
    with pytest.raises(TypeError, match="expected an array or list of float64, got list"):
        kitchen.scale([1.0], 2)
    with pytest.raises(ValueError, match="array elements must be contiguous"):
        kitchen.scale(np.ones(4)[::2], 2)
    with pytest.raises(TypeError, match="got an array of float32"):
        kitchen.scale(np.ones(4, np.float32), 2)


def test_one_buffer_cannot_be_both_read_and_written():
    data = bytearray(b"abcdef")
    with pytest.raises(ValueError, match="changes 'to', which shares memory with 'from_'"):
        kitchen.copy_into(data, data)
    half = memoryview(data)
    kitchen.copy_into(half[:3], half[3:])
    assert data == b"abcabc"


def test_nested_results():
    assert kitchen.summary([5, -1]) == (2, 5, [("5", True), ("-1", False)])
    assert kitchen.summary([]) == (0, None, [])
    assert kitchen.grid(2) == [[0, 1], [2, 3]]


def test_arguments_follow_python_rules():
    assert kitchen.shout(times=2, s="a") == kitchen.shout("a", times=2) == "aa"
    for call in (
        lambda: kitchen.shout("a"),
        lambda: kitchen.shout("a", 1, 2),
        lambda: kitchen.shout("a", s="b"),
        lambda: kitchen.shout("a", 1, loud=True),
        lambda: kitchen.flip(1),
        lambda: kitchen.same_i64(1.5),
        lambda: kitchen.lengths("abc"),
    ):
        with pytest.raises(TypeError):
            call()


def test_failures_become_exceptions():
    assert kitchen.order(1) == "ok"
    with pytest.raises(kitchen.Bad, match=r"^Negative\(at=3, name='tea'\)$") as caught:
        kitchen.order(-1)
    assert (caught.value.variant, caught.value.at, caught.value.name) == ("Negative", 3, "tea")
    with pytest.raises(kitchen.Bad, match=r"^Code\(value=418\)$"):
        kitchen.order(-2)
    with pytest.raises(kitchen.Bad, match="^Empty$"):
        kitchen.order(-3)
    with pytest.raises(kitchen.Refused, match="^why='busy'$"):
        kitchen.order(-4)


def test_std_failures_become_pythons_own_exceptions(tmp_path):
    file = tmp_path / "note"
    file.write_text("hello")
    assert kitchen.read(str(file)) == "hello"
    with pytest.raises(FileNotFoundError) as caught:
        kitchen.read(str(tmp_path / "missing"))
    assert caught.value.filename == str(tmp_path / "missing")
    with pytest.raises(IsADirectoryError):
        kitchen.read(str(tmp_path))
    with pytest.raises(ValueError, match="malformed input at byte 1"):
        kitchen.parse("1x")
    with pytest.raises(OverflowError):
        kitchen.parse("9" * 30)
    with pytest.raises(LookupError):
        kitchen.find("abc", "z")


def test_traps_become_exceptions_and_leave_python_running():
    with pytest.raises(IndexError, match="^index 9 out of bounds for len 2$") as raised:
        kitchen.at([1, 2], 9)
    with pytest.raises(OverflowError, match="^integer overflow$"):
        kitchen.add_i8(100, 100)
    with pytest.raises(ZeroDivisionError, match="^division by zero$"):
        kitchen.ratio(1, 0)
    assert kitchen.at([1, 2], 1) == 2
    line = traceback.extract_tb(raised.value.__traceback__)[-1]
    assert (line.filename, line.name) == (kitchen.__file__, "kitchen.at")
    assert line.line == "pub fn at(xs: [i64], i: u64) -> i64 { xs[i] }"


def test_a_contract_blames_whoever_broke_it(capfd):
    assert kitchen.root(9) == 3
    with pytest.raises(ValueError, match=r"root\(\) requires x >= 0.0"):
        kitchen.root(-1)
    with pytest.raises(RuntimeError, match="violated a requires precondition"):
        kitchen.root_of_minus_one()
    assert capfd.readouterr().err == ""


def test_calls_run_without_the_gil():
    """Python code can run during a Blood call on another thread."""
    call = threading.Thread(target=kitchen.spin, args=(300_000_000,))
    call.start()
    turns = 0
    while call.is_alive():
        time.sleep(0.001)
        turns += 1
    assert turns > 20


def test_a_thread_leaves_no_memory_behind():
    def use(threads):
        for _ in range(threads):
            thread = threading.Thread(target=kitchen.lengths, args=(["a"],))
            thread.start()
            thread.join()
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    unit = 1 if sys.platform == "darwin" else 1024
    assert (-use(200) + use(2000)) * unit < 20_000_000


def test_blood_tasks():
    assert kitchen.squares_in_parallel(range_list := list(range(100))) == [
        x * x for x in range_list
    ]


def test_functions_python_cannot_call_say_why():
    with pytest.raises(AttributeError, match="kitchen.length can't be called.*it is generic"):
        kitchen.length  # noqa: B018
    assert not hasattr(kitchen, "hidden")


def test_functions_describe_themselves():
    assert str(inspect.signature(kitchen.shout)) == "(s, times)"
    assert inspect.getdoc(kitchen.shout) == (
        "Says it louder. The more `times`, the louder.\n\n"
        '    shout("hi", 2)\n\n'
        "pub fn shout(s: str, times: u32) -> str"
    )
    assert kitchen.__doc__ == "One function for each thing that can cross."
    assert kitchen.Bad.__doc__ == "Something was wrong with the order."
    assert kitchen.Bad.__module__ == "kitchen"
