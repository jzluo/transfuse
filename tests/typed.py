"""Type-checking assertions for the test packages. `test_stubs.py` checks this file with Pyrefly
(expecting errors only on lines marked `# error`) and also executes it at runtime."""

from typing import Any, assert_type

import arrays
import numpy as np
import pytest
import radio
import shapes
import signals
from arrays import Batch, batch, clamped, cumulative, magnitudes, raised, scaled
from numpy.typing import NDArray
from signals import Pile, Shelf, Signal, Spectrum, Stereo

f4, f8 = np.ones(3, np.float32), np.ones(3, np.float64)
c8, c16 = np.ones(3, np.complex64), np.ones(3, np.complex128)
large = np.float64(1)

# Generic Blood-backed classes preserve their element dtype in stubs.

s: Signal[np.float32] = Signal(f4)
assert_type(s, Signal[np.float32])
assert_type(s.values(), NDArray[np.float32])
assert_type((s + s).joined(s).values(), NDArray[np.float32])
assert_type(s.plus([1, 2, 3]), NDArray[np.float32])
assert_type(s.mapped(lambda x: x * 2).values(), NDArray[np.float32])
assert_type(Signal(c8).mapped(lambda x: x * 2j).values(), NDArray[np.complex64])
assert_type((s.louder(2), Signal(c8).louder(2)), tuple[float, complex])
assert_type(s.louder(f4), NDArray[np.float32])
assert_type((s.louder(np.int64(2)), Signal(c8).louder(np.bool_(1))), tuple[float, complex])
assert_type((s.length, s.loudness(), Signal(c8).first(), len(s)), tuple[float, float, float, int])
assert_type(s.gain, Any)
assert_type(s.is_loud(1), Signal[np.bool_])
assert_type((Signal([1j]).values(), Signal([1j]).louder(2)), tuple[NDArray[Any], Any])
assert_type((Signal.one(1), Signal.one(1j)), tuple[Signal[np.float64], Signal[np.complex128]])
assert_type(Signal.one(np.float32(1)), Signal[Any])
assert_type(signals.SILENCE.values(), NDArray[np.float32])
assert_type(signals.words(), Signal[str])
assert_type((s.at(0), signals.words().at(0)), tuple[float, str])
assert_type(s.at(np.arange(2)), NDArray[np.float32])
with pytest.raises(TypeError):
    signals.words().at(np.arange(2))  # error
assert_type(signals.total([1.0], Signal(f8), Signal(f8)), float)
longest = signals.longest([s, s])
assert longest is not None
assert_type(longest, Signal[np.float32])
assert_type(Shelf(c16, "key"), Shelf[np.complex128])
with pytest.raises(TypeError):
    s + Signal(f8)  # error
with pytest.raises(TypeError):
    s.push(1j)  # error
with pytest.raises(TypeError):
    signals.words().values()  # error

# Non-numeric type arguments, and multiple array dtypes mapping to one type argument.

pile = Pile.of(Signal(f8))
assert_type(pile.deeper().deeper().top(), list[list[Signal[np.float64]]])
pile = Pile.of(Signal(f8)).deeper()
pile.put([Signal(f8)])
with pytest.raises(TypeError):
    pile.put(Signal(f8))  # error
assert_type((Spectrum(f4), Spectrum(c8)), tuple[Spectrum[np.float32], Spectrum[np.float32]])
assert_type(Spectrum(c16).sizes(), NDArray[np.float64])
assert_type(Spectrum(f4).weighted(c8), NDArray[np.complex64])
assert_type(Spectrum(f8).weighted(c8), NDArray[Any])
assert_type(signals.numbers(s), NDArray[np.float32])
assert_type(signals.all_numbers([Spectrum(f8)]), NDArray[np.float64])
with pytest.raises(TypeError):
    signals.all_numbers(f8)  # error
assert_type(signals.extended(f8), NDArray[np.float64])
assert_type(signals.scaled(2, Spectrum(f4)), NDArray[np.float32])
assert_type(signals.scaled(np.int64(2), Spectrum(f4)), NDArray[np.float32])
assert_type((signals.scaled(2), signals.marked(1)), tuple[NDArray[Any], NDArray[Any]])
assert_type(radio.Signal(c16).plus([1, 1, 1]).sum().values(), NDArray[np.complex128])
assert_type(radio.Signal(c16), radio.Signal[np.complex128])
assert_type(radio.Signal.words("a b"), radio.Signal[str])
assert_type(radio.size(radio.Signal(f4).raw()), int)

# Records with a type parameter.

samples, count = batch(f4)
assert_type((samples, count), tuple[NDArray[np.float32], int])
assert_type(batch(c8).samples, NDArray[np.complex64])
assert_type(Batch(f8, 3), Batch[np.float64])
assert_type(arrays.last(batch([1])), float)
assert_type(Stereo(s, s), Stereo[np.float32])
assert_type(signals.swapped(signals.stereo(f4)).left.values(), NDArray[np.float32])
assert_type(arrays.Band("low", (1.0, 2.0)).edges, tuple[float, float])
assert_type(arrays.HEADER.items, Any)
assert_type((shapes.Pair("a", "b").first, shapes.bytes().more), tuple[str, Any])
assert_type(shapes.Report(shapes.Counter(1)).note, str)
with pytest.raises(TypeError):
    shapes.Report()  # error

# Plain Python numbers don't widen array dtypes, while NumPy scalars can.

assert_type((raised(f4, 1), raised(c8, 1.0, 2j)), tuple[NDArray[np.float32], NDArray[np.complex64]])
assert_type((raised(f8, large), scaled(large, f4)), tuple[NDArray[np.float64], NDArray[np.float64]])
assert_type((raised(f4, large), raised(f4, 1, large)), tuple[NDArray[Any], NDArray[Any]])
assert_type((raised(f4, 1j), raised([1, 2], 1)), tuple[NDArray[Any], NDArray[Any]])
assert_type((clamped(f4, f4), clamped(1, 2)), tuple[NDArray[np.float32], float])
assert_type((clamped(f4, f8), clamped(f4, 2)), tuple[NDArray[Any], NDArray[Any]])
assert_type(raised(f4, np.float32(1)), NDArray[np.float32])
assert_type((raised(f4, np.int64(1)), raised(c8, np.bool_(1))), tuple[NDArray[Any], NDArray[Any]])
assert_type((clamped(np.float32(1), 2), clamped(np.int64(1), 2)), tuple[float, float])
both = arrays.rare(1), arrays.rarer(f4, large)
assert_type(both, tuple[NDArray[np.complex128], NDArray[np.complex128]])
assert_type(arrays.rarer(f4, 1), NDArray[np.float32])
assert_type(arrays.remade(f8), NDArray[np.float64])
assert_type((arrays.eased(0.5), arrays.eased(f8)), tuple[float, NDArray[np.float64]])
assert_type((magnitudes(c8), magnitudes(c16)), tuple[NDArray[np.float32], NDArray[np.float64]])
assert_type((cumulative(f4), cumulative(c8)), tuple[NDArray[np.float64], NDArray[Any]])
assert_type((arrays.total([f4]), arrays.total([[1j]])), tuple[Any, Any])
assert_type(arrays.sizes([np.ones((2, 3)), [[1.0]]]), list[tuple[int, int]])
no_axis: np.exceptions.AxisError = arrays.NoAxis(message="there is no axis 2")
assert_type(arrays.lengths([1.0], (1, 2), more=(1.0,)), list[int])
assert_type(arrays.lowest([[1.0]], {"a": 1.0}, None, arrays.Level.Off()), NDArray[Any])
