# Arrays

The `nd` package comes with transfuse. Its types are NumPy arrays in Python.

```blood
namespace waves

/// The sum of each row.
pub fn row_sums(a: nd.View2<f64>) -> nd.Array1<f64> {
    let sums = nd.Array1.filled<f64>(a.rows(), 0.0)
    for i in 0..a.rows() {
        for j in 0..a.cols() { sums.set(i, sums.at(i) + a.at(i, j)) }
    }
    sums
}

/// Multiplies every element of `a` by `by`, in place.
pub fn scale(mut a: [f64], layout: nd.Layout2, by: f64) {
    for i in 0..layout.rows {
        for j in 0..layout.cols { a[layout.at(i, j)] = a[layout.at(i, j)] * by }
    }
}
```

```python
import numpy as np
import transfuse
import waves

a = np.ones((4, 6))
waves.row_sums(a[::2, ::-1].T).tolist()  # [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
waves.scale(a[1:, 1:], 2.0)
a[1].tolist()  # [1.0, 2.0, 2.0, 2.0, 2.0, 2.0]
waves.row_sums([[1, 2], [3, 4]]).tolist()  # [3.0, 7.0]
```

| Parameter | What it takes | Copies |
|---|---|---|
| `nd.View1`, `View2`, `ViewN` | an array with any strides | no |
| `[T]` | a 1-D array, or a list | only if the array isn't contiguous |
| `mut [T]` with an `nd.Layout1` or `nd.Layout2` after it | a writable array with any strides, which Blood changes in place. Python only passes the array | never |
| `mut [T]` | a writable contiguous 1-D array | never |
| `nd.Array1`, `Array2`, `ArrayN`, `Vec<T>` | an array, for Blood to own | yes |

Parameters that aren't `mut` also accept lists, and arrays with another dtype if NumPy considers the
cast safe. A `float64` array won't silently become `float32`. Integer arrays can be converted to any
other integer dtype, and a value that is out of range raises an `OverflowError`.

The elements can be `i8` to `i64`, `u8` to `u64`, `f16`, `f32`, `f64`, `bool`, `nd.Complex64`,
`nd.Complex128`, `nd.DateTime64` and `nd.TimeDelta64`. The last two are `datetime64[ns]` and
`timedelta64[ns]`. `nd` works without NumPy too, as long as arrays aren't passed or returned.

## PyTorch, JAX, Arrow and polars

Arrays from other libraries work wherever a NumPy array does, without copying their data. This
covers everything with a `__dlpack__`, `__arrow_c_array__` or `__arrow_c_stream__` method. Results
are NumPy arrays.

```py
waves.row_sums(torch.ones(3, 4, dtype=torch.float64))
waves.scale(tensor[1:], 2.0)  # changes the tensor
stats.mean(polars_series)
```

- A tensor has to be in the CPU's memory. One from PyTorch that tracks gradients needs `detach()`.
- Blood can only change an array if its library marks it as writable. PyTorch does so from version
  2.12 on. JAX and Arrow arrays are read-only.
- Missing values become NaN where floats are expected, and are an error elsewhere.
- A column in several chunks, or one of bools, is copied.

## Results

Returning an `nd.Array1`, `Array2` or `ArrayN` gives a NumPy array in the same memory order. A large
one isn't copied: NumPy uses Blood's memory directly, and frees it when the array is gone. A small
one is copied, since that is quicker.

Use `ArrayN` if the number of dimensions varies or is more than two. Its elements are in row-major
order, or in column-major order if it was made with `ArrayN.from_columns`. `ArrayN.swap_axes` gives
other orders without moving the elements. For example, this returns images that are each stored
column by column:

```blood
pub fn images(count: u64, height: u64, width: u64) -> nd.ArrayN<f32> {
    let pixels: Vec<f32> = Vec.filled(count * height * width, 0.5)
    nd.ArrayN.from_vec([count, width, height], pixels).swap_axes(1, 2)
}
```

```python
waves.images(10, 480, 640).shape  # (10, 480, 640)
```

A small array that isn't row-major or column-major is copied into row-major order.

A method that returns a view into its object gives a read-only array backed directly by the object's
memory. This only happens if no function takes that type as `mut` or `move`. Otherwise the array is
a copy.

```blood
/// Samples that don't change any more.
pub struct Recording { priv samples: nd.Array1<f32> }
pub fn Recording.new(samples: nd.Array1<f32>) -> Recording { Recording { samples: samples.clone() } }
pub fn Recording.samples(r: Recording) -> nd.View1<f32> { r.samples.view() }
pub fn Recording.__array__(r: Recording) -> nd.View1<f32> { r.samples.view() }
```

```python
r = waves.Recording(np.arange(3, dtype="f4"))
r.samples().flags.writeable  # False
np.asarray(r).base is None  # False
np.add(r, 1.5).tolist()  # [1.5, 2.5, 3.5]
np.array(r, dtype="f8").dtype.name  # 'float64'
```

With a method called `__array__`, the object counts as an array for NumPy's own functions.

## Numeric functions

A function that takes numbers and returns one also accepts arrays. They broadcast like NumPy's own
functions, and a long loop runs on every core.

```blood
/// A damped wave.
pub fn wave(t: f64, decay: f64 = 0.0) -> f64 { (-decay * t).exp() * t.sin() }
```

```python
waves.wave(0.0)  # 0.0
waves.wave(np.zeros((2, 3)), decay=np.ones(3)).shape  # (2, 3)
```

This works for functions and methods whose parameters are all numbers, other array elements such as
`bool`, or Blood objects that they only read. They can't need a service, unless it is a
[`shareable extern service`](packaging.md#c-code). If the function can fail, the loop runs on one
core, and the first element that fails raises the exception.

## Several dtypes

A function with a type parameter bounded by `nd.Real` or `nd.Scalar` is compiled for each matching
dtype, and each call uses the one that fits. `nd.Real` covers `f32` and `f64`, and `nd.Scalar` adds
`nd.Complex64` and `nd.Complex128`.

```blood
/// Adds `by` times `b` to `a`.
pub fn mix<T: nd.Scalar + std.Copy>(a: nd.View1<T>, b: nd.View1<T>, by: T) -> nd.Array1<T> {
    nd.Array1.from_vec([a.at(i).add(b.at(i).mul(by)) for i in 0..a.len()])
}

/// A number with a size of type `R`.
pub trait HasSize<R> { fn size(z: Self) -> R }
impl HasSize<f32> for nd.Complex64 { fn size(z: nd.Complex64) -> f32 { nd.Scalar.abs(z).to_f32() } }
impl HasSize<f64> for nd.Complex128 { fn size(z: nd.Complex128) -> f64 { nd.Scalar.abs(z) } }

/// The size of each number.
pub fn sizes<T: nd.Scalar + HasSize<R> + std.Copy, R>(zs: nd.View1<T>) -> nd.Array1<R> {
    nd.Array1.from_vec([zs.at(i).size() for i in 0..zs.len()])
}
```

```python
f4, f8 = np.ones(2, "f4"), np.ones(2, "f8")
waves.mix(f4, f4, 0.5).dtype.name  # 'float32'
waves.mix(f4, f8, 0.5).dtype.name  # 'float64'
waves.mix(f4, f4, 2j).dtype.name  # 'complex64'
waves.sizes(f4 * 1j).dtype.name  # 'float32'
```

The dtype is chosen from all arguments that use the type parameter, following `np.result_type`:

- Plain Python scalars don't change the dtype, except that a `complex` widens a real dtype to
  complex (for example, `float32` becomes `complex64`).
- A list uses the dtype `np.asarray` gives it, so a list of floats is `float64`.
- If the arguments contain only integers, bools, or `float16`, the dtype defaults to `float64` (or
  `complex128` for complex-only functions).
- A `mut` array fixes the dtype, since it can't be converted in place.

Other type parameters, such as `R`, are inferred from the trait bounds. If a dtype has no matching
`impl`, arguments are converted to the smallest supported dtype that can hold them without loss, so
`sizes` also accepts real arrays.

In the type stubs, a returned array usually has an exact dtype when all array arguments share one
supported dtype and no scalar widens it. For lists, mixed dtypes, or other inputs, the stub falls
back to `Any`.

### Complex numbers from other libraries

A struct is a `complex` in Python if it is `@repr(C)` and its only fields are `re` and `im` (in
that order), both public and both `f32` or both `f64`. Views, slices and arrays of it work like
those of `nd.Complex64` and `nd.Complex128`. With an `@python class` line, the struct becomes a
class instead.

```blood
/// A complex number from another library.
@repr(C)
@derive(Copy)
pub struct Phasor<R> { pub re: R, pub im: R }

/// Turns each number by 90 degrees, in place.
pub fn turn(mut zs: [Phasor<f64>], layout: nd.Layout1) {
    for i in 0..layout.len {
        let z = zs[layout.at(i)]
        zs[layout.at(i)] = Phasor { re: -z.im, im: z.re }
    }
}
```

```python
z = np.array([1 + 2j, 3j])
waves.turn(z)
z.tolist()  # [(-2+1j), (-3+0j)]
```

To compile a function for several dtypes, use a trait to map each dtype to the library's type:

```blood
/// Maps a dtype to the number type `N`.
pub trait Dtype<N> {}
impl Dtype<f64> for f64 {}
impl Dtype<Phasor<f64>> for nd.Complex128 {}

pub fn last<T: nd.Scalar + Dtype<N>, N: std.Copy>(xs: nd.View1<N>) -> N { xs.at(xs.len() - 1) }
```

```python
waves.last(z)  # (-3+0j)
waves.last([1.5, 2.5])  # 2.5
```

## Arrays in use

Blood assumes that an array isn't modified while it is being read. So a call claims its arrays, and
another call that would conflict with it raises a `RuntimeError`, on any thread and in any extension
that transfuse built. Two calls can read the same array at once.

Passing the same memory twice to one call is an error too, if Blood would change it:

```blood
/// Adds `xs` to `into`.
pub fn add_to(mut into: [f64], xs: [f64]) { for i in 0..xs.len { into[i] = into[i] + xs[i] } }
```

```python
b = np.arange(6.0)
waves.add_to(b[:3], b[3:])
b[:3].tolist()  # [3.0, 5.0, 7.0]
waves.add_to(b[:3], b[1:4])  # raises ValueError
```

Two columns of one array don't share any elements, so they can be changed in the same call. Blood
needs separate memory ranges, though, so it works on a copy of one of them, which is written back at
the end of the call.

transfuse can't check Python code and other libraries for this. While a call runs, don't write to an
array that it reads, and don't touch one that it writes.
