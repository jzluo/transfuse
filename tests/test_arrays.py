"""NumPy arrays. The Blood side is in packages/arrays.blood."""

import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import arrays
import numpy as np
import pytest


@pytest.fixture
def grid():
    return np.arange(12.0).reshape(3, 4)


@pytest.mark.parametrize(
    "view",
    [
        lambda a: a,
        lambda a: a.T,
        lambda a: a[::-1],
        lambda a: a[::2, ::-2],
        lambda a: a[1:, 1:3],
        lambda a: np.asfortranarray(a),
        lambda a: np.broadcast_to(a[0], (5, 4)),
        lambda a: a[:0],
        lambda a: a[1:2, 2:3],
    ],
)
def test_a_view_has_the_elements_of_the_array(grid, view):
    a = view(grid)
    got = [[arrays.at2(a, i, j) for j in range(a.shape[1])] for i in range(a.shape[0])]
    np.testing.assert_array_equal(np.array(got).reshape(a.shape), a)
    for by_columns in (False, True):
        copied = arrays.copy2(a, by_columns)
        np.testing.assert_array_equal(copied, a)
        assert copied.flags.owndata and copied.flags.writeable
        assert copied.flags.f_contiguous if by_columns else copied.flags.c_contiguous
    np.testing.assert_array_equal([arrays.at1(a[:, -1], i) for i in range(a.shape[0])], a[:, -1])


def test_arrays_of_any_number_of_dimensions():
    a = np.arange(120.0).reshape(2, 3, 4, 5).transpose(2, 0, 3, 1)[:, ::-1]
    assert arrays.shape(a) == list(a.shape)
    assert arrays.at3(a, [3, 1, 4, 2]) == a[3, 1, 4, 2]
    assert arrays.shape(np.float64(3)) == [] and arrays.at3(np.array(3.0), []) == 3.0
    small = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    np.testing.assert_array_equal(arrays.copy3(small[:, ::-1, ::2]), small[:, ::-1, ::2])
    seven = np.zeros((1, 2, 1, 2, 1, 2, 1))
    assert arrays.shape(seven) == [1, 2, 1, 2, 1, 2, 1]


def test_element_types():
    z = np.array([[1 + 2j, 3], [4, 5 - 1j]])
    assert arrays.trace(z) == 6 + 1j
    assert arrays.times(1 + 2j, 3 - 1j) == (1 + 2j) * (3 - 1j)
    assert arrays.times(2, 1.5) == 3 + 0j
    flipped = arrays.flipped(z.astype(np.complex64))
    assert flipped.dtype == np.complex64
    np.testing.assert_array_equal(flipped, z.T)
    assert arrays.norm(np.array([3j, 4])) == 5.0 == arrays.norm([3j, 4])
    np.testing.assert_array_equal(arrays.mask([1.0, 3.0], 2.0), [False, True])
    assert arrays.count_true(np.eye(3, dtype=bool)) == 3
    assert arrays.copy1(np.array([1, 2], np.int32)).dtype == np.int32


def test_what_converts_without_loss_is_converted():
    assert arrays.at2([[1, 2], [3, 4]], 1, 0) == 3.0
    assert arrays.at1(np.array([1, 2]), 1) == 2.0
    assert arrays.at1(np.array([1, 2], np.float32), 1) == 2.0
    assert arrays.at1(np.array([1.5, 2.5], ">f8"), 1) == 2.5
    assert arrays.copy1([1, 2]).tolist() == [1, 2]
    assert arrays.shape([]) == [0]


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (lambda: arrays.copy1(np.ones(2)), TypeError, "of int32, got an array of float64"),
        (lambda: arrays.copy1([1.5]), TypeError, "expected an int, got float"),
        (lambda: arrays.copy1([2**40]), OverflowError, "out of range"),
        (lambda: arrays.copy3([[300]]), OverflowError, "300"),
        (lambda: arrays.at2(np.ones(3), 0, 0), ValueError, "expected 2 dimensions, got 1"),
        (lambda: arrays.at2("ab", 0, 0), TypeError, "expected a 2-D array of float64, got str"),
        (lambda: arrays.at2(np.ones((2, 2), "D"), 0, 0), TypeError, "got an array of complex128"),
        (lambda: arrays.at2(np.ones((2, 2)), 2, 0), RuntimeError, "violated a requires"),
        (lambda: arrays.clear_row(np.ones((2, 2), "f"), 0), TypeError, "an array of float32"),
        (lambda: arrays.clear_row([[1.0]], 0), TypeError, "got list"),
        (lambda: arrays.add_to(np.broadcast_to(1.0, (2, 2)), 1.0), ValueError, "read-only"),
    ],
)  # fmt: skip
def test_unsuitable_arrays_are_refused(call, error, message):
    with pytest.raises(error, match=message):
        call()


def test_arrays_are_changed_in_place(grid):
    before = grid.copy()
    arrays.add_to(grid[::2, ::-1], 10.0)
    before[::2] += 10.0
    np.testing.assert_array_equal(grid, before)
    arrays.accumulate(grid[:, 1], [1.0, 2.0, 3.0])
    before[:, 1] += [1.0, 2.0, 3.0]
    np.testing.assert_array_equal(grid, before)
    arrays.clear_row(grid.T, 1)
    before[:, 1] = 0.0
    np.testing.assert_array_equal(grid, before)
    halved = arrays.halve(np.array([[2, 4]], np.float32))
    assert halved.dtype == np.float32 and halved.tolist() == [[1.0, 2.0]]


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_arrays_can_lie_between_each_others_elements(grid, dtype):
    grid = grid.astype(dtype)
    swapped = grid.copy()
    swapped[:, [0, 2]] = swapped[:, [2, 0]]
    arrays.swap(grid[:, 0], grid[:, 2])
    np.testing.assert_array_equal(grid, swapped)


def test_an_array_can_be_added_to_its_neighbour(grid):
    swapped = grid.copy()
    arrays.accumulate(grid[:, 1], grid[::-1, 0])
    swapped[:, 1] += swapped[::-1, 0]
    np.testing.assert_array_equal(grid, swapped)


def test_memory_that_is_changed_cannot_be_read_too(grid):
    with pytest.raises(ValueError, match="changes 'into', which shares memory with 'from_'"):
        arrays.accumulate(grid[0], grid[0, ::-1])
    arrays.accumulate(grid[0], grid[1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_a_generic_function_keeps_the_dtype(dtype):
    a = np.arange(6).reshape(2, 3).astype(dtype)
    if a.dtype.kind == "c":
        a *= 1 + 1j
    assert arrays.total(a) == a.sum()


def test_a_generic_function_picks_a_version():
    assert arrays.scaled(2.0, np.ones(2, np.float32)).dtype == np.float32
    assert arrays.scaled(a=np.ones(2, np.float64), by=2).dtype == np.float64
    assert arrays.scaled(2, [1, 2]).tolist() == [2.0, 4.0]
    assert arrays.total([[1, 2j]]) == 1 + 2j
    assert arrays.total(np.ones((2, 2), int)) == 4.0
    with pytest.raises(TypeError, match="got an array of complex128"):
        arrays.scaled(1.0, np.ones(2, complex))


DTYPES = "? b h i q B H I Q e f d F D".split()


def chosen(*given):
    """Returns the expected dtype for a generic `nd.Scalar` function called with `given`."""
    plain = (bool, int, float, complex)
    typed = {np.result_type(x).char for x in given if type(x) not in plain}
    return np.result_type(*given, *([] if typed & {*"fdFD"} else [np.float64]))


@pytest.mark.parametrize("first", DTYPES)
def test_generic_dtype_follows_result_type(first):
    a = np.ones(2, first)
    for second in DTYPES:
        one = np.dtype(second).type(1)
        for b in (one, np.array(one)):
            assert arrays.raised(a, b).dtype == chosen(first, second), second
        assert arrays.raised([a[0], a[1]], one).dtype == chosen(first, second), second
        for third in "h", "f", "D":
            made = arrays.raised(a, one, np.dtype(third).type(1))
            assert made.dtype == chosen(first, second, third), (second, third)
        for number in (True, 2, 2.0, 2j):
            made = arrays.raised(a, number, c=one)
            assert made.dtype == chosen(first, number, second), (number, second)
            np.testing.assert_array_equal(made, [number + 2] * 2)
    for number in (True, 2, 2.0, 2j):
        assert arrays.raised(a, number).dtype == chosen(first, number), number
    assert arrays.raised(a, 1, None).dtype == chosen(first)
    assert arrays.raised(a.astype(a.dtype.newbyteorder()), 1).dtype == chosen(first)


def test_list_argument_uses_asarray_dtype():
    small = np.float32(1)
    for a in [1.0, 2.0], [1, 2], (True,), [], [small, small], [small, 2.0], [1, 2j], [1e300]:
        for b in 1, 2j, small, np.complex64(1), np.float64(1):
            assert arrays.raised(a, b).dtype == chosen(np.asarray(a), b), (a, b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_mut_array_fixes_generic_dtype(dtype):
    a = np.ones(3, dtype)
    arrays.raise_all(a, np.ones(3, np.float32))
    arrays.raise_all(a[:2], [1, 2])
    np.testing.assert_array_equal(a, np.array([3, 4, 2], dtype))
    if dtype != np.complex128:
        with pytest.raises(TypeError, match=f"expected .* of {dtype.__name__}, got .*complex128"):
            arrays.raise_all(a, np.ones(3, complex))
    with pytest.raises(TypeError, match="got an array of int64"):
        arrays.raise_all(np.ones(3, int), a)
    # Pinning `T` via mut `a` overrides the float64 list without narrowing independent `U`.
    large = 1 + 2**-30
    for other in [large], np.array([large]):
        assert arrays.raise_apart(a, [1, 2, 3.0], other).tolist() == [large]


def test_generic_dtype_selected_from_nested_values():
    def lowest(row=1.0, named=1, low=1, high=1.0, level=1):
        lists = [[np.float32(2)], [np.float32(row)]] if row == 1.0 else [[np.float32(2)], [row]]
        band = arrays.Band("some", (low, high))
        return arrays.lowest(lists, {"a": 1, "b": named}, band, arrays.Level.At(level))

    large = np.float64(3)
    made = lowest()
    assert made.dtype == np.float32 and made.tolist() == [2, 1, 1, 1, 1, 1]
    assert lowest(row=large).tolist() == [2, 3, 1, 1, 1, 1]
    for part in "row", "named", "low", "high", "level":
        assert lowest(**{part: large}).dtype == np.float64, part
    assert arrays.lowest([], {}, None, arrays.Level.Off()).dtype == np.float64
    between = arrays.Level.Between(1, np.float32(2))
    assert arrays.lowest([], {}, None, between).dtype == np.float32


def test_type_parameter_inferred_from_trait_bounds():
    a = np.array([3 + 4j, -1])
    for dtype in "FD":
        made = arrays.magnitudes(a.astype(dtype))
        assert made.tolist() == [5, 1] and made.dtype.char == dtype.lower()
        assert arrays.magnitudes(a.real.astype(dtype.lower())).dtype.char == dtype.lower()
        assert arrays.louder(a.astype(dtype), 2).tolist() == [True, False]
    # As a float32, the number would be 1.
    assert arrays.louder(np.ones(1, "F"), np.float64(1 - 2**-30)).tolist() == [True]
    with pytest.raises(ValueError, match=r"requires a.len\(\) <= most"):
        arrays.louder(a, 2, most=1)
    with pytest.raises(TypeError, match="expected a float, got complex"):
        arrays.louder(a, 2j)
    assert arrays.called(lambda x: x / 3).tolist() == [1 / 3]
    assert arrays.rarely(lambda x: x / 3).dtype == arrays.rare(1).dtype == np.complex128
    for name, unknown in ("unsaid", "T"), ("unsaid_title", "T"), ("unsaid_call", "N"):
        with pytest.raises(AttributeError, match=f"type parameter `{unknown}` can't be inferred"):
            getattr(arrays, name)


def test_private_type_argument_in_a_trait_bound():
    exact = [1 + 2**-30]
    assert arrays.remade(exact).tolist() == exact == arrays.remade(np.array(exact)).tolist()
    assert arrays.remade(np.ones(1, "f")).dtype == np.float32
    with pytest.raises(ValueError, match="requires times > 0"):
        arrays.remade(exact, 0)
    # Skipped entirely because keeping only the float32 version would silently narrow float64.
    with pytest.raises(AttributeError, match=r"a `arrays.Large` can't cross to Python"):
        arrays.parts(exact)


def test_types_are_chosen_independently():
    small, large = np.float32(1), 1 + 2**-30
    for pair in (small, large), (large, small), (small, small), (large, large):
        made = arrays.apart(pair)
        assert [x.tolist() for x in made] == [[x] for x in pair]
        assert [x.dtype for x in made] == [np.asarray(x).dtype for x in pair]


def test_unsupported_dtype_widens_to_matching_impl():
    for dtype, wide in ("f", "d"), ("d", "d"), ("F", "D"), ("D", "D"), ("l", "d"):
        made = arrays.cumulative(np.arange(4, dtype=dtype))
        assert made.tolist() == [0, 1, 3, 6] and made.dtype.char == wide


def test_arrays_inside_other_values():
    parts = arrays.split(np.array([1.0, 5.0, 2.0]), 3.0)
    assert (parts.low.tolist(), parts.high.tolist(), parts.at) == ([1.0, 2.0], [5.0], 3.0)
    assert arrays.joined(parts).tolist() == [1.0, 2.0, 5.0]
    assert arrays.sizes([np.ones((2, 3)), [[1, 2]]]) == [(2, 3), (1, 2)]
    small, large = np.ones((2, 3)), np.broadcast_to(np.ones(1), (10**7, 10**7))
    users = sys.getrefcount(small)
    with pytest.raises(MemoryError):
        arrays.sizes([small, large])
    assert sys.getrefcount(small) == users
    assert arrays.sizes([np.ones((2, 3))]) == [(2, 3)]


def test_dataclass_repr_formats_arrays_in_fresh_process():
    """Checks a dataclass's `repr()` in a process where NumPy hasn't formatted an array before."""
    path = str(Path(__file__).parent / "packages")
    code = f"import sys; sys.path.insert(0, {path!r}); import transfuse, arrays; "
    code += "print(arrays.split([1.0, 2.0], at=2.0))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout == "Split(low=array([1.]), high=array([2.]), at=2.0)\n", done.stderr


def test_error_can_subclass_external_exception():
    with pytest.raises(np.exceptions.AxisError, match="there is no axis 2") as caught:
        arrays.length(np.ones((2, 3)), 2)
    assert type(caught.value) is arrays.NoAxis


def test_arrays_inside_a_named_tuple():
    for size in (3, 100_000):
        samples, count = batch = arrays.batch(np.arange(size, dtype=np.float32))
        assert (samples.dtype, count, batch.count) == (np.float32, size, size)
        assert samples[-1] == size - 1 and batch.samples is samples
    assert not samples.flags.owndata  # backed by Blood's buffer, not copied
    assert arrays.last(arrays.batch([1.0, 2.0])) == 2.0 == arrays.last(arrays.Batch([2, 3], 1))


def test_arrays_that_stay_in_blood():
    points = np.array([[0.0, 1.0], [1.0, 3.0], [4.0, 0.0]])
    curve = arrays.Curve(points)
    xs = np.linspace(0, 4, 50)
    np.testing.assert_allclose(curve.at(xs), np.interp(xs, *points.T))
    np.testing.assert_array_equal(curve.points(), points)
    with pytest.raises(ValueError, match="^row 1 isn't to the right of the last$"):
        arrays.Curve(points[::-1])
    with pytest.raises(ValueError, match=r"requires c.points.rows\(\) >= 2"):
        arrays.Curve(points[:1]).at(xs)


def test_parallel_work_on_an_array():
    a = np.random.default_rng(0).random((123, 45))
    np.testing.assert_array_equal(arrays.squares(a.T), a.T**2)
    assert arrays.squares(a[:0]).shape == (0, 45)


def test_fixed_arrays():
    body = arrays.moved(arrays.Body([1, 2, 3], b"ab"), np.ones(3))
    assert body == arrays.Body([2.0, 3.0, 4.0], b"ab")
    assert arrays.swapped(np.arange(4, dtype="i4").reshape(2, 2)) == [[0, 2], [1, 3]]
    with pytest.raises(ValueError, match="'by': expected 3 items, got 2"):
        arrays.moved(body, [1, 2])
    with pytest.raises(ValueError, match="'m': expected 2 items, got 1"):
        arrays.swapped([[1, 2], [3]])


@pytest.mark.parametrize("shape", [(3, 4), (300, 400)])
def test_a_returned_array_belongs_to_python(shape):
    a = np.arange(float(np.prod(shape))).reshape(shape)
    for by_columns in (False, True):
        b = arrays.copy2(a, by_columns)
        assert b.flags.writeable and b.flags.aligned
        b[0, 0] = -1.0
        part = b[1:]
        del b
        np.testing.assert_array_equal(part, a[1:])
    n = np.zeros((20, 30, 40), np.uint8)
    np.testing.assert_array_equal(arrays.copy3(n), n)


@pytest.mark.parametrize("shape", [(), (3,), (0, 3), (3, 4), (2, 0, 4), (2, 3, 4), (30, 40, 5)])
def test_a_returned_array_in_column_major_order(shape):
    expected = np.arange(float(np.prod(shape))).reshape(shape, order="F")
    a = arrays.counted(shape)
    np.testing.assert_array_equal(a, expected, strict=True)
    assert a.flags.f_contiguous and a.flags.owndata == (a.size < 1000)  # a large one isn't copied
    changed = np.zeros(shape)
    arrays.recount(changed)
    np.testing.assert_array_equal(changed, expected)


@pytest.mark.parametrize("shape", [(2, 3, 4), (20, 30, 40), (3, 0, 2)])
def test_a_returned_array_with_swapped_axes(shape):
    count, rows, cols = shape
    a = arrays.tables(count, rows, cols)
    whole = np.arange(count * rows * cols, dtype=float).reshape(count, cols, rows)
    np.testing.assert_array_equal(a, whole.swapaxes(1, 2), strict=True)
    if a.size > 10_000:  # a large one isn't copied
        assert a.strides == (rows * cols * 8, 8, rows * 8) and not a.flags.owndata


def test_a_returned_array_is_freed():
    a = np.ones((1000, 1000))
    unit = 1 if sys.platform == "darwin" else 1024
    arrays.copy2(a)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    for _ in range(100):
        arrays.copy2(a)
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit - before < 10 * a.nbytes


def test_an_array_inside_an_object_that_never_changes_is_seen_in_place():
    curve = arrays.Curve([[0.0, 1.0], [1.0, 3.0]])
    points = curve.points()
    assert np.shares_memory(points, curve.points())
    with pytest.raises(ValueError, match="read-only"):
        points[0, 0] = 5.0
    with pytest.raises(ValueError, match="WRITEABLE"):
        points.flags.writeable = True
    assert np.shares_memory(points, arrays.points_of(curve))
    del curve
    assert points.tolist() == [[0.0, 1.0], [1.0, 3.0]]


def test_an_array_inside_a_default_value_is_copied():
    made = [arrays.points_of() for _ in range(20)]
    assert all(points.shape == (5000, 2) and (points == 1).all() for points in made)


def test_an_array_inside_an_object_that_changes_is_copied():
    seen = arrays.Histogram(3)
    before = seen.counts()
    seen.add(1)
    assert before.tolist() == [0, 0, 0] and seen.counts().tolist() == [0, 1, 0]


def test_an_object_outlives_a_broken_contract():
    seen = arrays.Histogram(2)
    with pytest.raises(ValueError, match=r"add\(\) requires value < h.counts.len\(\)"):
        seen.add(2)
    seen.add(1)
    assert seen.counts().tolist() == [0, 1]


def test_a_function_of_numbers_takes_arrays():
    x = np.linspace(-3, 3, 2001)
    np.testing.assert_allclose(arrays.wave(x), np.sin(x))
    np.testing.assert_allclose(arrays.wave(x, shift=x[::-1], k=2), np.sin(2 * x + x[::-1]))
    for n in range(1, 50):
        np.testing.assert_array_equal(arrays.is_even(np.arange(n)), np.arange(n) % 2 == 0)
    turned = arrays.turned(np.array([1, 2j], np.complex64))
    assert turned.dtype == np.complex64 and turned.tolist() == [1j, -2]
    assert isinstance(arrays.wave(np.float64(1.0)), float)
    assert arrays.wave(np.ones(1)).shape == (1,)


@pytest.mark.parametrize(
    "shapes",
    [
        [(3, 4), (4,)],
        [(3, 1), (1, 4)],
        [(2, 3, 4), (3, 1), (2, 1, 1)],
        [(1, 1), (1,)],
        [(0, 4), (4,)],
        [(300, 200), (300, 1)],
        [(5, 1, 6, 1, 2), (7, 1, 3, 1)],
    ],
)
@pytest.mark.parametrize("view", [np.asarray, np.asfortranarray, lambda a: a[::-1]])
def test_arrays_broadcast(shapes, view):
    rng = np.random.default_rng(0)
    given = [view(rng.random(shape)) for shape in shapes]
    x, k, shift = (*given, 0.25)[:3] if len(given) < 3 else given
    got = arrays.wave(x, k, shift)
    want = np.sin(x * k + shift)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want)


def test_a_function_of_numbers_for_several_dtypes():
    x = np.arange(4, dtype=np.float32)
    assert arrays.clamped(x, 2.0).dtype == np.float32
    assert arrays.clamped(x.astype(float), x[::-1]).tolist() == [0, 1, 1, 0]
    assert arrays.clamped(3.0, 2.0) == 2.0


def test_a_method_takes_arrays():
    curve = arrays.Curve([[0.0, 0.0], [1.0, 2.0]])
    x = np.linspace(0, 1, 5000).reshape(50, 100)
    np.testing.assert_allclose(curve.height(x), 2 * x)
    assert curve.height(0.5) == 1.0


def test_a_function_with_an_optional_object_takes_arrays():
    x = np.linspace(0, 1, 5)
    curve = arrays.Curve([[0.0, 0.0], [1.0, 2.0]])
    np.testing.assert_allclose(arrays.eased(x), x)
    np.testing.assert_allclose(arrays.eased(x, curve), 2 * x)
    assert (arrays.eased(0.5), arrays.eased(0.5, curve)) == (0.5, 1.0)
    with pytest.raises(TypeError, match="'c': expected a Curve, got int"):
        arrays.eased(x, 1)


def test_elements_that_a_function_refuses():
    x = np.ones(2_000_000)
    with pytest.raises(ValueError, match=r"root\(\) requires x >= 0.0"):
        arrays.root(np.where(np.arange(x.size) == x.size - 1, -1.0, x))
    x[[70, 90]] = 0.0
    with pytest.raises(arrays.ValueError, match="1 / 0"):
        arrays.reciprocal(x)
    i = np.zeros(2_000_000, np.uint64)
    assert set(arrays.picked(i)) == {10}
    i[-5] = 3
    with pytest.raises(IndexError, match="index 3 out of bounds for len 3"):
        arrays.picked(i)


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (lambda: arrays.wave(np.ones(3), np.ones(4)), ValueError, r"'k': shape \(4,\) doesn't"),
        (lambda: arrays.wave([1.0]), TypeError, "'x': expected a float, got list"),
        (lambda: arrays.wave(np.array(["a"])), TypeError, "got an array of <U1"),
        (lambda: arrays.wave(np.ones(3), "a"), TypeError, "'k': expected a float, got str"),
        (lambda: arrays.wave(np.ones(3), 1, 2, 3), TypeError, "takes 3 arguments but 4 were"),
        (lambda: arrays.wave(np.ones(3), by=2), TypeError, "unexpected keyword argument 'by'"),
        (lambda: arrays.is_even(np.array([2, -1])), OverflowError, "out of range for uint32"),
        (lambda: arrays.is_even(np.ones(2)), TypeError, "expected an array of uint32"),
    ],
)
def test_arrays_that_do_not_fit(call, error, message):
    with pytest.raises(error, match=message):
        call()


@pytest.mark.parametrize(
    "z",
    [1 + 2j, np.complex64(1 + 2j), np.complex128(1 + 2j), np.array(np.complex64(1 + 2j), object)],
    ids=["complex", "complex64", "complex128", "object"],
)
def test_a_complex_number_is_not_a_float(z):
    for call in (
        lambda: arrays.wave(z),
        lambda: arrays.wave(np.array(z)),
        lambda: arrays.wave(np.ones(3), z),
        lambda: arrays.clamped(1.0, z),
        lambda: arrays.scaled(z, np.ones(3, np.float32)),
        lambda: arrays.at1([1.0, z], 1),
        lambda: arrays.moved(arrays.Body([1, 2, z], b"ab"), [1, 2, 3]),
        lambda: arrays.joined(arrays.Split([], [], z)),
    ):
        with pytest.raises(TypeError, match="expected a float, got"):
            call()
    assert arrays.negated(z) == arrays.negated(np.array(z)) == -1 - 2j
    assert arrays.negated(np.float32(1)) == arrays.negated(np.array(1.0)) == -1.0


class NoItem(np.ndarray):
    def item(self):
        raise TypeError("it has a unit")


class NoDtype(np.ndarray):
    @property
    def dtype(self):
        raise ValueError("it has a unit")


class NamedDtype(np.ndarray):
    dtype = "float64"


@pytest.mark.parametrize("dtype", [float, object])
@pytest.mark.parametrize("cls", [NoItem, NoDtype, NamedDtype])
def test_0d_ndarray_subclass_with_custom_dtype_or_item_converts(cls, dtype):
    a = np.array(0.0, dtype).view(cls)
    assert arrays.wave(a) == 0.0
    assert arrays.raised(np.ones(1, np.float32), a).tolist() == [1.0]


def test_costly_functions_use_every_core():
    x = np.random.default_rng(0).random(400)
    one = [arrays.steps(v, 20_000) for v in x.tolist()]
    before = time.thread_time(), time.process_time()
    all_at_once = arrays.steps(x, 20_000)
    here, everywhere = time.thread_time() - before[0], time.process_time() - before[1]
    assert here < 0.9 * everywhere or os.cpu_count() == 1
    np.testing.assert_array_equal(one, all_at_once)
