"""Generic classes whose values stay in Blood. The Blood side is in packages/signals.blood."""

import gc
import re
import threading
import time
import weakref
from pathlib import Path

import numpy as np
import pytest
import signals
from signals import Pile, Shelf, Signal, Spectrum

from transfuse.build import Source, build

DTYPES = ["f4", "f8", "c8", "c16"]
REAL = {"f4": "f4", "f8": "f8", "c8": "f4", "c16": "f8"}


def signal(dtype, *samples):
    return Signal(np.array(samples or (1, 2, 3), dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_single_generic_class_supports_all_scalar_dtypes(dtype):
    s = signal(dtype, 1, -2, 3)
    assert type(s) is Signal and s.values().dtype == dtype
    assert len(s) == 3 and s.length == 3 and s.loudness() == 3
    s.push(4)
    s.push(np.array(5, "f4"))
    assert s.values().tolist() == [1, -2, 3, 4, 5]
    assert (s + s).values().tolist() == [2, -4, 6, 8, 10]
    assert s.plus([1, 1, 1, 1, 1]).dtype == dtype
    assert s.mapped(lambda x: x * 2).values().tolist() == [2, -4, 6, 8, 10]
    assert Signal.one(np.array(2, dtype)[()]).values().dtype == dtype
    louder = s.louder(np.array([[1, 2]], "f4"))
    assert (louder.dtype, louder.tolist()) == (dtype, [[1, 2]])


def test_untyped_and_integer_inputs_use_default_dtype():
    assert Signal([1, 2]).values().dtype == "f8"
    assert Signal([1j]).values().dtype == "c16"
    assert Signal.one(1).values().dtype == "f8"
    assert Signal(np.ones(2, "i4")).values().dtype == "f8"


def test_fields_and_properties():
    s = signal("c8")
    assert (s.gain, s.rate) == (1, 1)
    s.gain, s.rate = 2j, 6
    assert (s.gain, s.length) == (2j, 0.5)
    s.length = 1
    assert s.rate == 3
    w = signals.words()
    w.gain += "!"
    assert (w.gain, len(w), w.length) == ("c!", 2, 1)
    with pytest.raises(TypeError, match="'value': expected a str, got int"):
        w.gain = 1
    with pytest.raises(TypeError, match="'value': expected a float, got complex"):
        signal("f4").gain = 1j


def test_an_object_is_never_converted():
    small, large = signal("f4"), signal("f8")
    for call in (lambda: small + large, lambda: small.joined(large)):
        with pytest.raises(TypeError, match=r"'b': expected Signal<f32>, got Signal<f64>"):
            call()
    with pytest.raises(TypeError, match="'by': expected an array or list of float32, got an array"):
        small.plus(np.ones(3))
    assert large.plus(np.ones(3, "f4")).dtype == "f8"
    assert len(small.joined(small.mapped(abs))) == 6


def test_an_in_place_operator_falls_back_when_types_differ():
    a, more = signal("f4", 1), signal("f4", 2, 3)
    a |= more
    assert a.values().tolist() == [1, 2, 3]
    a |= signal("f8", 1)  # no `__ior__` version matches, so Python falls back to `a = a | ...`
    assert a == 4


def test_optional_generic_object_argument_dispatch():
    for dtype in "f4", "f8":
        a, more = np.ones(1, dtype), Spectrum(np.array([3], dtype))
        for made in signals.extended(a), signals.extended(xs=a):
            assert (made.dtype, made.tolist()) == (dtype, [1])
        for made in signals.extended(a, more), signals.extended(s=more, xs=[1]):
            assert (made.dtype, made.tolist()) == (dtype, [1, 3])
        assert signals.scaled(2, more).tolist() == [6] and signals.scaled(2, more).dtype == dtype
        assert signals.scaled(a[0]).dtype == dtype
    assert signals.extended([1]).dtype == signals.scaled(1).dtype == "f8"
    exact = 1 + 2**-30  # a float32 can't hold it
    small, large = signals.marks()
    for made, dtype, x in [
        (signals.marked(exact), "f8", exact),
        (signals.marked(np.float32(1)), "f4", 1),
        (signals.marked(exact, small), "f4", 1),
        (signals.marked(np.float32(1), large), "f8", 1),
    ]:
        assert (made.dtype, made[0]) == (dtype, x)


def test_dtype_selection_ignores_argument_order():
    small, z = np.ones(1, "f4"), np.ones(1, "c8")
    for a in [1.0], [1], small:
        for pair in (a, z), (z, a):
            assert signals.chain(*pair).dtype == "c8"
            assert signals.chain(*pair, [Spectrum(small)]).dtype == "c8"


def test_trait_bound_dispatches_across_object_classes():
    assert signals.numbers(signal("f4")).dtype == "f4"
    assert signals.numbers(Spectrum([1, 2])).dtype == "f8"
    assert signals.all_numbers([signal("f4", 1), signal("f4", 2)]).tolist() == [1, 2]
    for other in signal("f8"), Spectrum(np.ones(2, "f4")):
        with pytest.raises(TypeError, match=r"expected Signal<f32> or Spectrum<f64>, got"):
            signals.numbers(other)
    with pytest.raises(TypeError, match="expected a Signal or Spectrum, got int"):
        signals.numbers(1)


def test_method_rejects_unsupported_type_argument():
    with pytest.raises(TypeError, match=r"expected Signal<nd.Complex64>, got Signal<f64>"):
        signal("f8").first()
    assert Spectrum([3]).__pow__() == Spectrum([9])
    assert Spectrum(np.ones(2, "f4")).__pow__() is NotImplemented
    assert signal("c8").first() == 1
    message = "Signal.values() argument 'self': expected Signal<f32> or Signal<f64> or "
    with pytest.raises(TypeError, match=re.escape(message) + ".*, got Signal<str>"):
        signals.words().values()
    with pytest.raises(TypeError, match=r"or 2 others, got Signal<nd.Complex128>"):
        hash(signal("c16"))


def test_generic_class_traits_and_protocols():
    a, b = signal("f4"), signal("f4")
    assert a == b and hash(a) == hash(b) and a != signal("f4", 1) and a != signal("f8")
    assert signal("c8") == signal("c8") and signal("c8") != signal("c16")
    assert str(a) == repr(a) == "Signal { xs: [1.0, 2.0, 3.0], rate: 1.0, gain: 1.0 }"
    assert isinstance(a, signals.Loud) and isinstance(signals.words(), signals.Loud)
    assert not isinstance([1.0], signals.Loud)  # `[f64]` implements Loud, not Python `list`
    with pytest.raises(TypeError, match=r"got Signal<str>"):
        signals.words().loudness()
    low, high = Spectrum([1, 2]), Spectrum([1j, 3])
    assert low < high and high >= low and not low > high
    with pytest.raises(TypeError, match=r"expected Spectrum<f64>, got Spectrum<f32>"):
        assert low < Spectrum(np.ones(2, "f4"))


def test_generic_instantiations_created_by_methods():
    loud = signal("c16", 1, -2, 3).is_loud(2)
    assert type(loud) is Signal and (len(loud), loud.count(), loud.gain) == (3, 2, True)
    pile = Pile.of(signal("f8"))
    deeper = pile.deeper().deeper()
    assert [s.values().tolist() for (s,) in deeper.top()] == [[1, 2, 3]]
    with pytest.raises(TypeError, match=r"got Pile<Vec<Vec<Signal<f64>>>>"):
        Pile.of(signal("f8")).deeper().deeper().deeper()


def test_objects_inside_other_values():
    for dtype in DTYPES:
        a, b = signal(dtype, 1), signal(dtype, 1, 2)
        longest = signals.longest([a, b, a])
        assert longest == b and longest is not b and longest.values().dtype == dtype
        total = signals.total(np.ones(2, "f4"), b, a)
        assert (total, type(total)) == (6, type(a.gain))
        both = signals.swapped(signals.Stereo(a, b))
        assert both.left == b and both.right == a
        assert signals.stereo(b.values()).left == b
        assert b.split() == [a, signal(dtype, 2)]
    assert signals.longest([]) is None
    with pytest.raises(TypeError, match=r"expected Signal<f32>, got Signal<f64>"):
        signals.longest([signal("f4"), signal("f8")])
    with pytest.raises(TypeError, match=r"expected Signal<f32>, got Signal<f64>"):
        signals.total(np.ones(2, "f4"), signal("f4"), signal("f8"))


def test_object_partially_constrains_generic_dispatch():
    for dtype in DTYPES:
        s = Spectrum(np.array([3, -4], dtype))
        assert s.sizes().dtype == REAL[dtype] and s.sizes().tolist() == [3, 4]
        real, other = s.weighted([1.0, 1.0]), s.weighted([1j, 1])
        assert (real.dtype, real.tolist()) == (REAL[dtype], [3, 4])
        assert (other.dtype, other.tolist()) == (np.result_type(real, 1j), [3j, 4])
        assert s.of(signal(dtype, 3, 5)) and s.of(signal(REAL[dtype], 3, 5))
    with pytest.raises(TypeError, match="expected an array or list of float32"):
        Spectrum(np.ones(2, "f4")).weighted(np.ones(2))
    with pytest.raises(TypeError, match=r"got Signal<f64>"):
        Spectrum(np.ones(2, "f4")).of(signal("f8"))


def test_lent_views_outlive_object_reinit_and_deletion():
    s = Spectrum(np.arange(3.0))
    sizes = s.sizes()
    assert not sizes.flags.owndata and not sizes.flags.writeable
    s.__init__(np.ones(2, "f4"))
    new = s.sizes()
    del s
    gc.collect()
    assert sizes.tolist() == [0, 1, 2]
    assert new.dtype == "f4" and new.tolist() == [1, 1]


def test_reinit_can_change_the_type_argument():
    s = signal("f4")
    s.__init__(np.ones(2, "c16"))
    assert s.values().dtype == "c16" and len(s) == 2
    assert signals.SILENCE.values().dtype == "f4"

    class Named(Signal):
        def __init__(self, name, samples):
            super().__init__(np.array(samples, "f4"))
            self.name = name

    a = Named("a", [1, 2])
    assert a.name == "a" and a.values().dtype == "f4" and a == signal("f4", 1, 2)
    assert type(a + a) is Signal and type(Named.one(1j)) is Named


@pytest.mark.parametrize(
    ("kind", "values", "dtypes"),
    [(Signal, Signal.values, DTYPES), (Spectrum, Spectrum.sizes, ["f4", "f8"])],
)
def test_threads_see_one_type_at_a_time(kind, values, dtypes):
    samples = {dtype: [i] * (i + 1) for i, dtype in enumerate(dtypes)}
    s, arrays, done, trouble = kind(np.zeros(1, "f4")), [], [], []

    def change(i):
        dtype = dtypes[i % len(dtypes)]
        s.__init__(np.array(samples[dtype], dtype))

    def read(i):
        array = values(s)
        arrays.append(array)
        check(array)

    def check(array):
        assert array.tolist() == samples[f"{array.dtype.kind}{array.dtype.itemsize}"]

    def repeat(call):
        i = 0
        for _ in range(100_000):
            try:
                call(i)
                i += 1
            except Exception as error:
                if "in use" not in str(error):
                    trouble.append(error)
                time.sleep(0)  # yield to other threads
            if i == 1000:
                done.append(call)
                break

    threads = [threading.Thread(target=repeat, args=[f]) for f in (change, read, change, read)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not trouble and len(done) == 4
    for array in arrays:
        check(array)


@pytest.mark.parametrize("dtype", DTYPES)
def test_kept_objects(dtype):
    class Thing:
        pass

    thing = Thing()
    seen = weakref.ref(thing)
    shelf = Shelf(np.ones(2, dtype), thing)
    assert shelf.last() is thing
    del thing
    assert seen() is not None
    shelf.clear()
    assert seen() is None
    # A cycle through Blood.
    thing = Thing()
    seen = weakref.ref(thing)
    thing.shelf = Shelf(np.ones(1, dtype), thing)
    del thing
    gc.collect()
    assert seen() is None


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("find", "nothing here gives Python a `signals.Lost`"),
        ("mixed", "it is generic, without the bound `nd.Real` or `nd.Scalar`"),
        ("parts", "a `signals.Large` can't cross to Python"),
        ("stamped", "its type parameter `T` can't be inferred"),
    ],
)
def test_skipped_generic_items_report_reason(name, reason):
    with pytest.raises(AttributeError, match=reason):
        getattr(signals, name)


def test_skipped_items_recorded_once_in_build_result():
    skipped = build(Source.read(Path(__file__).parent / "packages/signals.blood")).skipped
    assert skipped.pop("Shelf.rows").endswith("a `Vec<i64>` isn't hashable in Python")
    assert skipped.pop("Pile.deeper<Vec<Vec<signals.Signal<f64>>>>").endswith(
        "nest more than 4 deep"
    )
    assert skipped.keys() == {"find", "mixed", "parts", "stamped"}
