"""Arrays of other libraries, lent through DLPack or the Arrow C data interface.

The Blood side is in packages/tensors.blood. The producers here are made with ctypes, and count the
releases.
"""

import ctypes
import re
import subprocess
import sys
from ctypes import POINTER, c_char_p, c_int, c_int64, c_uint32, c_uint64, c_void_p
from pathlib import Path

import numpy as np
import pytest
import tensors

# A ctypes callback can't propagate an exception, so fail the test if one is raised.
pytestmark = pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")

DTYPES = "i1 i2 i4 i8 u1 u2 u4 u8 f2 f4 f8 ? F D".split()
COPIES = "i8s i16s i32s i64s u8s u16s u32s u64s f16s f32s f64s bools c64s c128s".split()

_capsule = ctypes.PYFUNCTYPE(ctypes.py_object, c_void_p, c_char_p, c_void_p)(
    ("PyCapsule_New", ctypes.pythonapi)
)
_is_valid = ctypes.PYFUNCTYPE(c_int, c_void_p, c_char_p)(("PyCapsule_IsValid", ctypes.pythonapi))
_Destructor = ctypes.PYFUNCTYPE(None, c_void_p)


class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", c_void_p),
        ("device", c_int),
        ("device_id", c_int),
        ("ndim", c_int),
        ("kind", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
        ("shape", POINTER(c_int64)),
        ("strides", POINTER(c_int64)),
        ("byte_offset", c_uint64),
    ]


class Managed(ctypes.Structure):
    _fields_ = [("tensor", DLTensor), ("context", c_void_p), ("deleter", c_void_p)]


class Versioned(ctypes.Structure):
    _fields_ = [
        ("major", c_uint32),
        ("minor", c_uint32),
        ("context", c_void_p),
        ("deleter", c_void_p),
        ("flags", c_uint64),
        ("tensor", DLTensor),
    ]


class Tensor:
    """Lends a NumPy array through DLPack, with any field of the tensor changed."""

    def __init__(self, array, *, flags=0, major=1, **changed):
        self.array, self.flags, self.major, self.changed = array, flags, major, changed
        self.lent = 0
        self.kept = []  # one for each loan, since several can be active

    def _lend(self, name, wrap):
        a = self.array
        kind = {"i": 0, "u": 1, "f": 2, "c": 5, "b": 6}[a.dtype.kind]
        fields = {
            "data": a.ctypes.data,
            "device": 1,
            "ndim": a.ndim,
            "kind": kind,
            "bits": a.itemsize * 8,
            "lanes": 1,
            "shape": (c_int64 * a.ndim)(*a.shape),
            "strides": (c_int64 * a.ndim)(*(s // a.itemsize for s in a.strides)),
        }
        managed = wrap(DLTensor(**fields | self.changed))

        def free(capsule):
            """The consumer of the tensor renames its capsule, and calls `delete` when done."""
            if not _is_valid(capsule, b"used_" + name):
                assert _is_valid(capsule, name)
                self.lent -= 1

        def delete(at):
            assert at == ctypes.addressof(managed)
            self.lent -= 1

        callbacks = _Destructor(free), _Destructor(delete)
        self.kept.append((managed, *callbacks))
        managed.deleter = ctypes.cast(callbacks[1], c_void_p)
        self.lent += 1
        return _capsule(ctypes.addressof(managed), name, ctypes.cast(callbacks[0], c_void_p))

    def __dlpack__(self, *, max_version):
        assert max_version[0] == 1
        return self._lend(
            b"dltensor_versioned",
            lambda tensor: Versioned(major=self.major, flags=self.flags, tensor=tensor),
        )


class OldTensor(Tensor):
    """The same, through DLPack from before 1.0."""

    def __dlpack__(self):
        return self._lend(b"dltensor", lambda tensor: Managed(tensor=tensor))


class Lent:
    """An array that only has `__dlpack__`."""

    def __init__(self, array):
        self.array = array

    def __dlpack__(self, **options):
        return self.array.__dlpack__(**options)


class Read:
    """Wrapper exposing only `__array__`; counts calls and raises `error` if set."""

    def __init__(self, array, error=None):
        self.array, self.error, self.count = array, error, 0

    def __array__(self, dtype=None, copy=None):
        self.count += 1
        if self.error:
            raise self.error
        return self.array


class ArrowSchema(ctypes.Structure):
    _fields_ = [
        ("format", c_char_p),
        ("name", c_char_p),
        ("metadata", c_char_p),
        ("flags", c_int64),
        ("n_children", c_int64),
        ("children", c_void_p),
        ("dictionary", c_void_p),
        ("release", c_void_p),
        ("private_data", c_void_p),
    ]


class ArrowArray(ctypes.Structure):
    _fields_ = [
        ("length", c_int64),
        ("null_count", c_int64),
        ("offset", c_int64),
        ("n_buffers", c_int64),
        ("n_children", c_int64),
        ("buffers", POINTER(c_void_p)),
        ("children", c_void_p),
        ("dictionary", c_void_p),
        ("release", c_void_p),
        ("private_data", c_void_p),
    ]


class ArrowArrayStream(ctypes.Structure):
    _fields_ = [
        ("get_schema", c_void_p),
        ("get_next", c_void_p),
        ("get_last_error", c_void_p),
        ("release", c_void_p),
        ("private_data", c_void_p),
    ]


_Release = ctypes.CFUNCTYPE(None, c_void_p)
_Get = ctypes.CFUNCTYPE(c_int, c_void_p, c_void_p)
_Text = ctypes.CFUNCTYPE(c_void_p, c_void_p)


class Arrow:
    """Lends numbers through the Arrow C data interface, with None for a missing one."""

    def __init__(self, format, *chunks, offset=0, null_count=None, fails=None):
        self.format, self.chunks, self.fails = format, chunks, fails
        self.offset, self.null_count = offset, null_count
        self.lent, self.kept, self.structs = 0, [], {}

    def _callback(self, kind, function):
        self.kept.append(kind(function))
        return ctypes.cast(self.kept[-1], c_void_p).value

    def _lend(self, struct, type):
        """Set `release`, which must run once, on the struct's final location."""

        def release(address):
            moved = type.from_address(address)
            assert moved.release
            moved.release = None
            self.lent -= 1

        struct.release = self._callback(_Release, release)
        self.lent += 1
        return struct

    def _schema(self):
        return self._lend(ArrowSchema(format=self.format.encode()), ArrowSchema)

    def _array(self, chunk):
        if isinstance(chunk, np.ndarray):
            buffers = (c_void_p * 2)(None, chunk.ctypes.data)
            self.kept.append(buffers)
            return self._lend(
                ArrowArray(length=len(chunk), n_buffers=2, buffers=buffers), ArrowArray
            )
        padded = [None] * self.offset + list(chunk)
        present = np.array([x is not None for x in padded], bool)
        bits = np.packbits(present, bitorder="little")
        dtype = dict(zip("csilCSILefgb", DTYPES, strict=False)).get(self.format, "f8")
        data = np.array([0 if x is None else x for x in padded], dtype)
        if self.format == "b":
            data = np.packbits(data, bitorder="little")
        missing = chunk.count(None) if self.null_count is None else self.null_count
        buffers = (c_void_p * 2)(bits.ctypes.data if None in padded else None, data.ctypes.data)
        self.kept += [bits, data, buffers]
        array = ArrowArray(
            length=len(chunk), null_count=missing, offset=self.offset, n_buffers=2, buffers=buffers
        )
        return self._lend(array, ArrowArray)

    def _wrap(self, struct, name):
        def free(_):
            if struct.release:
                _Release(struct.release)(ctypes.addressof(struct))

        self.kept += [struct, _Destructor(free)]
        destructor = ctypes.cast(self.kept[-1], c_void_p)
        return _capsule(ctypes.addressof(struct), name, destructor)


class ArrowOne(Arrow):
    def __arrow_c_array__(self, requested_schema=None):
        array = self._array(self.chunks[0])
        return self._wrap(self._schema(), b"arrow_schema"), self._wrap(array, b"arrow_array")


class ArrowMany(Arrow):
    def __arrow_c_stream__(self, requested_schema=None):
        left = list(self.chunks)

        def get_schema(_, out):
            if self.fails == "schema":
                return 5
            ctypes.memmove(out, ctypes.byref(self._schema()), ctypes.sizeof(ArrowSchema))
            return 0

        def get_next(_, out):
            if self.fails == "next" and len(left) == 1:
                return 5
            array = self._array(left.pop(0)) if left else ArrowArray()
            ctypes.memmove(out, ctypes.byref(array), ctypes.sizeof(ArrowArray))
            return 0

        why = ctypes.create_string_buffer(b"the file is gone")
        self.kept.append(why)
        stream = ArrowArrayStream(
            get_schema=self._callback(_Get, get_schema),
            get_next=self._callback(_Get, get_next),
            get_last_error=self._callback(_Text, lambda _: ctypes.addressof(why)),
        )
        return self._wrap(self._lend(stream, ArrowArrayStream), b"arrow_array_stream")


# DLPack.


@pytest.mark.parametrize(("dtype", "copy"), list(zip(DTYPES, COPIES, strict=True)))
@pytest.mark.parametrize("make", [Lent, Tensor, OldTensor])
def test_dlpack_has_every_kind_of_element(dtype, copy, make):
    a = np.arange(24).reshape(2, 3, 4).astype(dtype)[:, ::-1, ::2]
    got = getattr(tensors, copy)(make(a))
    assert got.dtype == a.dtype
    np.testing.assert_array_equal(got, a)


def test_dlpack_places_elements_by_its_strides_and_offset():
    a = np.arange(12.0).reshape(3, 4)
    np.testing.assert_array_equal(tensors.f64s(Tensor(a, strides=None)), a)
    np.testing.assert_array_equal(tensors.f64s(Tensor(a, ndim=1, byte_offset=16)), a[:, 2])
    np.testing.assert_array_equal(tensors.f64s(Tensor(a.T)), a.T)
    assert tensors.f64s(Tensor(np.array(3.0))).shape == ()
    none = Tensor(np.empty((0, 3)), data=None)
    assert tensors.f64s(none).shape == (0, 3) and tensors.shape(none) == [0, 3]


def test_dlpack_is_read_and_changed_in_place():
    a = np.arange(6.0).reshape(2, 3)
    given = Tensor(a[:, ::-2])
    tensors.add_to(given, 10.0)
    assert a.tolist() == [[10.0, 1.0, 12.0], [13.0, 4.0, 15.0]]
    tensors.clear_row(given, 1)
    assert a.tolist() == [[10.0, 1.0, 12.0], [0.0, 4.0, 0.0]]
    with pytest.raises(ValueError, match="changes 'into', which shares memory with 'from_'"):
        tensors.accumulate(Tensor(a[0]), Tensor(a[0, ::-1]))
    with pytest.raises(ValueError, match="changes 'into', which shares memory with 'from_'"):
        tensors.accumulate(a[0], Tensor(a[0]))
    tensors.accumulate(Tensor(a[0]), Tensor(a[1]))
    assert a[0].tolist() == [10.0, 5.0, 12.0]
    assert given.lent == 0


def test_dlpack_works_wherever_an_array_does():
    x = np.arange(5.0)
    assert tensors.mean(Tensor(x[::2])) == 2.0
    assert tensors.listed(Tensor(np.array([1, 2]))) == [1, 2]
    assert tensors.sizes([Tensor(x), [1.0], x[:2]]) == [5, 1, 2]
    np.testing.assert_array_equal(tensors.wave(Tensor(x), k=x), tensors.wave(x, k=x))
    np.testing.assert_array_equal(tensors.doubled(Tensor(x)), 2 * x)
    for dtype in ("f4", "f8", "F", "D"):
        assert tensors.total(Tensor(x.astype(dtype))) == 10
    single = Tensor(np.array([0.1], "f4"))
    assert tensors.total(single) == np.float32(0.1)
    # Other dtypes are converted by the same rules as NumPy arrays.
    assert tensors.total1(Tensor(np.arange(5))) == 10.0 == tensors.total1(Tensor(x.astype("f4")))
    assert tensors.u8s(Tensor(np.array([1, 200]))).tolist() == [1, 200]


A = np.ones(3)


@pytest.mark.parametrize(
    ("call", "given", "error", "message"),
    [
        (tensors.total1, Tensor(A, device=2, device_id=1), ValueError,
         "'a': the array is on cuda:1; copy it to the CPU first"),
        (tensors.total1, Tensor(A, device=8), ValueError, "the array is on metal:0; copy it"),
        (tensors.total1, Tensor(A, device=99), ValueError, "is on DLPack device 99:0; copy it"),
        (tensors.total1, Tensor(A, kind=4, bits=16), TypeError,
         "expected an array or list of float64, got an array of bfloat16"),
        (tensors.total1, Tensor(A, lanes=4), TypeError, "got an array of float64x4"),
        (tensors.total1, Tensor(A, kind=10, bits=8), TypeError, "got an array of float8"),
        (tensors.total1, Tensor(A, major=2), BufferError, "unsupported DLPack version 2"),
        (tensors.total1, Tensor(np.ones((2, 2))), ValueError, "expected 1 dimension, got 2"),
        (tensors.total1, Tensor(A + 1j), TypeError, "float64, got an array of complex128"),
        (tensors.f32s, Tensor(A), TypeError, "of float32, got an array of float64"),
        (tensors.u8s, Tensor(np.array([300])), OverflowError, "out of range for uint8"),
        (lambda a: tensors.scale(a, 2.0), Tensor(A), TypeError, "float32, got an array of float64"),
        (lambda a: tensors.add_to(a, 2.0), Tensor(np.ones((2, 2)), flags=1), ValueError,
         "'a': the array is read-only"),
        (lambda a: tensors.add_to(a, 2.0), Tensor(np.ones((2, 2)), flags=2), ValueError,
         "'a': the array is read-only"),
        (lambda a: tensors.add_to(a, 2.0), OldTensor(np.ones((2, 2))), ValueError,
         "library doesn't report whether it is writable; pass a NumPy array"),
        (lambda a: tensors.clear_row(a, 9), Tensor(np.ones((2, 2))), RuntimeError, "requires"),
    ],
)  # fmt: skip
def test_a_tensor_that_is_refused_is_given_back(call, given, error, message):
    with pytest.raises(error, match=message):
        call(given)
    assert given.lent == 0


B = np.ones(2, "f4")


@pytest.mark.parametrize(
    ("call", "argument"),
    [
        (tensors.total1, "total1() argument 'a'"),
        (tensors.total, "total() argument 'a'"),
        (lambda given: tensors.weighted(B, given), "weighted() argument 'b'"),
        (lambda given: tensors.preferred(B, given), "preferred() argument 'b'"),
        (lambda given: tensors.larger(B, given), "larger() argument 'y'"),
    ],
)
def test_dlpack_error_includes_argument_name(call, argument):
    class Bound:
        count = 0

        def __dlpack__(self, **options):
            self.count += 1
            raise BufferError("call detach() first")

        def __array__(self, dtype=None, copy=None):
            return B

    given = Bound()
    with pytest.raises(BufferError, match=re.escape(f"{argument}: call detach() first")):
        call(given)
    assert given.count == 1


# Arrow.


@pytest.mark.parametrize("make", [ArrowOne, ArrowMany])
@pytest.mark.parametrize(
    ("format", "copy", "dtype"), list(zip("csilCSILefgb", COPIES, DTYPES, strict=False))
)
def test_arrow_has_every_kind_of_number(format, copy, dtype, make):
    values = [1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1]
    for offset in (0, 3, 9):
        given = make(format, values, offset=offset)
        got = getattr(tensors, copy)(given)
        assert got.dtype == np.dtype(dtype) and got.tolist() == values
        assert given.lent == 0


@pytest.mark.parametrize("make", [ArrowOne, ArrowMany])
def test_arrow_is_read_in_place(make):
    memory = np.array([1.0, 2.0, 4.0])
    given = make("g", memory)
    with pytest.raises(ValueError, match="changes 'into', which shares memory with 'from_'"):
        tensors.accumulate(memory, given)
    assert given.lent == 0
    # The schema and the stream are released before Blood runs, but not the array.
    assert tensors.summed(given, lambda x: x * given.lent) == 7.0
    assert given.lent == 0


def test_missing_elements_become_nan():
    nan = float("nan")
    for given in (
        ArrowOne("g", [None, 1.0, None, 3.0], offset=2),
        ArrowOne("g", [None, 1.0, None, 3.0], null_count=-1),
        ArrowMany("g", [None, 1.0], [], [None], [3.0]),
        ArrowOne("l", [None, 1, None, 3]),
        ArrowMany("l", [None], [1, None, 3], offset=9),
    ):
        np.testing.assert_array_equal(tensors.f64s(given), [nan, 1.0, nan, 3.0])
        np.testing.assert_allclose(tensors.wave(given), np.sin([nan, 1.0, nan, 3.0]))
        assert given.lent == 0
    np.testing.assert_array_equal(tensors.f16s(ArrowOne("e", [None, 0.5])), [nan, 0.5])
    np.testing.assert_array_equal(tensors.f32s(ArrowOne("f", [None, 0.5])), [nan, 0.5])


def test_arrow_chunks_are_joined():
    big = 2**62 + 1  # which a float64 can't represent
    given = ArrowMany("l", [big, 2], [], [3], null_count=-1, offset=1)
    assert tensors.listed(given) == [big, 2, 3]
    assert tensors.bools(ArrowMany("b", [True, False], [True])).tolist() == [True, False, True]
    assert tensors.f64s(ArrowMany("g")).tolist() == []
    assert tensors.total(ArrowMany("f", [0.1], [0.0])) == np.float32(0.1)
    assert given.lent == 0


@pytest.mark.parametrize(
    ("call", "given", "error", "message"),
    [
        (tensors.listed, ArrowOne("l", [1, None]), ValueError,
         "'xs': element 1 is missing, and int64 can't represent NaN"),
        (tensors.listed, ArrowMany("l", [1], [2, None]), ValueError, "element 2 is missing"),
        (tensors.bools, ArrowOne("b", [None, True]), ValueError, "element 0 is missing, and bool"),
        (tensors.total2, ArrowOne("f", [1.0]), ValueError, "expected 2 dimensions, got 1"),
        (tensors.f32s, ArrowMany("g", [1.0], [2.0]), TypeError, "got an array of float64"),
        (lambda a: tensors.scale(a, 2.0), ArrowOne("f", [1.0]), ValueError, "array is read-only"),
        (tensors.total1, ArrowOne("u", [0]), TypeError, "expected an array or list of float64"),
        (tensors.total1, ArrowMany("g", [1.0], [2.0], fails="schema"), ValueError,
         "'a': reading the array failed: the file is gone"),
        (tensors.total1, ArrowMany("g", [1.0], [2.0], fails="next"), ValueError,
         "'a': reading the array failed: the file is gone"),
    ],
)  # fmt: skip
def test_an_arrow_array_that_is_refused_is_given_back(call, given, error, message):
    with pytest.raises(error, match=message):
        call(given)
    assert given.lent == 0


def test_arrow_is_tried_when_dlpack_refuses():
    class Both(ArrowOne):
        def __dlpack__(self, **options):
            raise TypeError("no bools")

    assert tensors.bools(Both("b", [True, False])).tolist() == [True, False]


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_an_array_is_opened_once(dtype):
    """Generic dispatch opens each array once, since opening it can be expensive or stateful."""
    a = np.ones(2, dtype)
    calls = [
        tensors.total,
        lambda given: tensors.weighted(given, B),
        lambda given: tensors.weighted(B, given),
        lambda given: tensors.preferred(B, given).sum(),
    ]
    for call in calls:
        tensor, read = Tensor(a), Read(a)
        assert call(tensor) == call(read) == 2
        assert (len(tensor.kept), tensor.lent, read.count) == (1, 0, 1)
    tensor = Tensor(a)
    assert tensors.larger(B, tensor).dtype == dtype and len(tensor.kept) == 1
    for call in calls:
        with pytest.raises(ValueError, match="^not ready$"):
            call(Read(a, ValueError("not ready")))


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_mut_array_is_opened_once(dtype):
    pen = tensors.Pen(np.dtype(dtype).type(0))
    for change in tensors.clear, lambda given: tensors.fill(given, 0.0), pen.fill:
        a = np.ones(2, dtype)
        tensor = Tensor(a)
        change(tensor)
        assert a.tolist() == [0, 0] and (len(tensor.kept), tensor.lent) == (1, 0)
        for given, error, message in [
            (Tensor(a, flags=1), ValueError, "the array is read-only"),
            (OldTensor(a), ValueError, "library doesn't report whether it is writable"),
            (Tensor(a, device=2), ValueError, "the array is on cuda:0"),
            (Read(a), TypeError, f"expected an array or list of {a.dtype}, got Read"),
        ]:
            with pytest.raises(error, match=message):
                change(given)


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("function, kind", [("last", list), ("last", tuple), ("second", list)])
def test_nested_arrays_in_sequence_are_opened_once(function, kind, dtype):
    call, a = getattr(tensors, function), np.ones(2, dtype)
    given = Tensor(a), Read(a)
    arrays = kind(given)
    assert call(arrays).dtype == dtype
    assert tuple(arrays) == given
    assert (len(given[0].kept), given[0].lent, given[1].count) == (1, 0, 1)
    with pytest.raises(ValueError, match="the array is on cuda:0"):
        call(kind([Tensor(a, device=2), a]))


def test_a_byte_swapped_numpy_array_is_still_converted():
    assert tensors.total1(np.array([1.5, 2.5], ">f8")) == 4.0


def test_numpy_is_not_needed_to_read():
    """In a process where NumPy can't be imported."""
    code = f"""
import array, ctypes, fractions, sys
sys.modules["numpy"] = None
sys.path.insert(0, {str(Path(__file__).parent / "packages")!r})
import transfuse, tensors

class Shape(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int64)]

class T(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", ctypes.c_int32 * 2), ("ndim", ctypes.c_int32),
                ("dtype", ctypes.c_uint8 * 4), ("shape", ctypes.POINTER(Shape)),
                ("rest", ctypes.c_uint64 * 4)]

new = ctypes.pythonapi.PyCapsule_New
new.restype, new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
data, shape = (ctypes.c_double * 3)(1, 2, 6), Shape(3)
t = T(ctypes.addressof(data), (1, 0), 1, (2, 64, 1, 0), ctypes.pointer(shape))

class Producer:
    def __dlpack__(self):
        return new(ctypes.addressof(t), b"dltensor", None)

assert tensors.mean(Producer()) == 3.0
assert tensors.total(Producer()) == 9.0 == tensors.total([1, 2.0, 6])
assert tensors.total(array.array("f", [0.1])) != 0.1 == tensors.total([0.1])
assert tensors.total([1, 2j]) == 1 + 2j
assert tensors.weighted(array.array("f", [1, 2]), [3.0, 4]) == 11.0
two = array.array("f", [2])
assert tensors.first(two, [3.0]) == tensors.first([3.0], two) == 6
assert tensors.wave(fractions.Fraction(0)) == 0.0
try:
    tensors.total2(Producer())
except TypeError as error:
    assert "expected a 2-D array of float32, got an array of float64" in str(error), error
else:
    raise AssertionError
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# The libraries themselves.


def test_torch():
    torch = pytest.importorskip("torch", minversion="2.10")
    a = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    np.testing.assert_array_equal(tensors.f64s(a.T), a.numpy().T)
    assert tensors.total2(a.float()) == 15.0
    assert tensors.wave(torch.tensor(0.0)) == 0.0
    assert tensors.total(torch.ones(2, dtype=torch.complex64)) == 2
    assert tensors.total1(torch.empty(0, dtype=torch.float64)) == 0.0
    with pytest.raises(BufferError, match=r"argument 'a': .*detach\(\)"):
        tensors.total1(torch.ones(2, requires_grad=True))
    tensors.add_to(a[:, ::2], 1.0)
    assert a.tolist() == [[1, 1, 3], [4, 4, 6]]
    tensors.clear_row(a, 0)
    assert a.tolist() == [[0, 0, 0], [4, 4, 6]]
    with pytest.raises(ValueError, match="shares memory"):
        tensors.accumulate(a[0], a.numpy()[0, ::-1])


def test_jax():
    jnp = pytest.importorskip("jax.numpy")
    a = jnp.arange(6.0).reshape(2, 3).astype("float32")
    assert tensors.total2(a) == 15.0 and tensors.total2(a.T) == 15.0
    np.testing.assert_allclose(tensors.wave(a), np.sin(np.asarray(a, "f8")))
    with pytest.raises(ValueError, match="read-only"):
        tensors.scale(a[0], 2.0)


def test_pyarrow():
    pa = pytest.importorskip("pyarrow")
    a = pa.array([1.0, None, 3.0, 4.0])
    np.testing.assert_array_equal(tensors.doubled(a), [2.0, np.nan, 6.0, 8.0])
    assert tensors.mean(a[2:]) == 3.5
    assert tensors.total(pa.array([1.0, 2.0], pa.float32())) == 3.0
    assert tensors.bools(pa.array([True, False, True])[1:]).tolist() == [False, True]
    assert tensors.listed(pa.chunked_array([[1, 2], [3]])) == [1, 2, 3]
    assert tensors.f64s(pa.array([1.0, 2.0, 1.0]).dictionary_encode()).tolist() == [1.0, 2.0, 1.0]
    np.testing.assert_allclose(tensors.wave(a[2:]), np.sin([3.0, 4.0]))
    with pytest.raises(ValueError, match="element 1 is missing"):
        tensors.listed(pa.array([1, None]))
    with pytest.raises(ValueError, match="read-only|doesn't report"):
        tensors.scale(pa.array([1.0], pa.float32()), 2.0)
    with pytest.raises(TypeError, match="of float64"):
        tensors.total1(pa.array(["a"]))


def test_polars():
    pl = pytest.importorskip("polars")
    a = pl.Series([1.0, None, 3.0])
    np.testing.assert_array_equal(tensors.doubled(a), [2.0, np.nan, 6.0])
    np.testing.assert_allclose(tensors.wave(a), np.sin([1.0, np.nan, 3.0]))
    joined = pl.concat([pl.Series([1, 2]), pl.Series([3])], rechunk=False)
    assert joined.n_chunks() == 2 and tensors.listed(joined) == [1, 2, 3]
    assert tensors.bools(pl.Series([True, False])).tolist() == [True, False]


def test_pandas():
    pd = pytest.importorskip("pandas")
    a = pd.Series([1.0, np.nan, 3.0])
    np.testing.assert_array_equal(tensors.doubled(a), [2.0, np.nan, 6.0])
    assert tensors.total(pd.Series([0.1], dtype="float32")) == np.float32(0.1)
    with pytest.raises(ValueError, match="shares memory"):
        memory = np.arange(3.0)
        tensors.accumulate(memory, pd.Series(memory, copy=False))
    pytest.importorskip("pyarrow")
    for dtype in ("double[pyarrow]", "Float64"):
        np.testing.assert_array_equal(tensors.doubled(a.astype(dtype)), [2.0, np.nan, 6.0])
    with pytest.raises(ValueError, match="element 1 is missing"):
        tensors.listed(pd.Series([1, None], dtype="Int64"))
