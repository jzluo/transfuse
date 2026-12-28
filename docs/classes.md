# Classes

A struct whose fields are all public becomes a dataclass, and is copied from one side to the other.
A struct with a private field stays in Blood, and Python holds a handle to it.

```blood
namespace shapes

@derive(Eq, Show)
pub struct Point { pub x: f64, pub y: f64 = 0.0 }
pub fn Point.length(p: Point) -> f64 { (p.x * p.x + p.y * p.y).sqrt() }

pub enum Shape { Circle { radius: f64 }, Square { side: f64 } }
pub fn unit() -> Shape { .Circle { radius: 1.0 } }

/// Draws numbers that look random.
pub struct Dice { priv state: u64, pub sides: u64 }
pub fn Dice.new(seed: u64, sides: u64 = 6) -> Dice { Dice { state: seed, sides } }
pub fn Dice.roll(mut d: Dice) -> u64 {
    d.state = (d.state * 48271) % 2147483647
    d.state % d.sides + 1
}
pub fn Dice.__len__(d: Dice) -> u64 { d.sides }
```

```python
import transfuse
from shapes import Dice, Point, Shape, unit

Point(3, 4).length()  # 5.0
match unit():
    case Shape.Circle(radius=r):
        print(r)
dice = Dice(seed=1)
dice.roll()  # 2
(dice.sides, len(dice))  # (6, 6)
```

- `T.new` is the constructor. A function whose first parameter is a `T` is a method, any other
  `T.name` is a static method, and `pub const T.NAME` is a class attribute.
- `Eq`, `Ord`, `Hash` and `Show` give `==`, `<`, `hash()` and `str()`.
- Special methods such as `__getitem__`, `__next__`, `__add__`, `__call__`, and `__exit__`
  implement Python's protocols. An operator returns `NotImplemented` for an operand of the wrong
  type. If both operands have the same generic class but their type arguments don't match, it raises
  a `TypeError`. The exceptions are `==`, `!=` and the in-place operators.
- An enum without values is an `enum.Enum`.
- Python classes can inherit from a class that stays in Blood.
- A child namespace, such as `shapes.solid`, becomes a submodule.

An object that stays in Blood can be used from several threads: calls that only read it can overlap,
and one that would conflict with a change raises a `RuntimeError`. A function that takes it with
`move` consumes it.

Inside another value, such as a list, a dataclass or a dict, these objects are copied, and so are
the ones that Blood lends out with `-> view T`.

## Generic structs

A generic struct with a private field becomes a single Python class. Each instance keeps its
concrete type argument, which doesn't have to be a number.

```blood
/// Values in order.
pub struct Track<T> { priv xs: Vec<T> }
pub fn Track.new<T: nd.Scalar + std.Copy>(xs: nd.View1<T>) -> Track<T> { Track { xs: xs.to_vec() } }
pub fn Track.scaled<T: nd.Scalar + std.Copy>(t: Track<T>, by: T) -> nd.Array1<T> {
    nd.Array1.from_vec([x.mul(by) for x in t.xs])
}
pub fn Track.add<T: std.Copy>(mut t: Track<T>, other: Track<T>) {
    for x in other.xs { t.xs.push(x.clone()) }
}
pub fn Track.__len__<T>(t: Track<T>) -> u64 { t.xs.len() }
pub fn labels() -> Track<str> { Track { xs: ["start", "end"] } }
```

```python
import numpy as np
from shapes import Track, labels

small, large = Track(np.ones(2, "f4")), Track(np.ones(2, "f8"))
small.scaled(2).dtype.name  # 'float32'
small.add(large)  # raises TypeError
len(labels())  # 2
```

An instance is never converted to a different type argument; the remaining arguments in a call are
converted to match it, or rejected. In type hints, array element types become NumPy scalar types
(such as `Track[np.float32]`), and other types use their Python type (such as `Track[str]`).

## Saying how something looks

Names, properties and argument lists come from the Blood code. An `@python` line in a doc comment
changes how something looks from Python. It is a Python declaration without its body.

```blood
/// Some readings, in order.
/// @python class Series(Sequence[float])
pub struct Readings { priv xs: Vec<f64> }

/// @python def __init__(self, *values)
pub fn Readings.new(values: Vec<f64>) -> Readings { Readings { xs: values.clone() } }
pub fn Readings.__len__(r: Readings) -> u64 { r.xs.len() }

/// @python type Index = int | slice
pub enum Index { One(i64), Many(python.Slice) }
/// @python type Found = float | list[float]
pub enum Found { One(f64), Many(Vec<f64>) }

pub fn Readings.__getitem__(r: Readings, at: Index) -> Found fails { std.NotFound } {
    let n = r.xs.len()
    match at {
        .One(i) => .One(r.xs.get((if i < 0 { i + n.to_i64() } else { i }).to_u64())?),
        .Many(s) => .Many([r.xs[i] for i in s.over(n)]),
    }
}

/// The last reading.
/// @python @property def last(self)
pub fn Readings.last(r: Readings) -> Option<f64> {
    if r.xs.is_empty() { .None } else { .Some(r.xs[r.xs.len() - 1]) }
}

/// @python @last.setter def last(self, value)
pub fn Readings.set_last(mut r: Readings, value: f64) {
    let at = r.xs.len() - 1
    r.xs[at] = value
}

/// @python @classmethod def zeros(cls, count, /)
pub fn Readings.blank(n: u64) -> Readings { Readings { xs: Vec.filled(n, 0.0) } }

/// Waits without holding up the event loop.
/// @python async def total(self, *, scale)
pub fn Readings.total(r: Readings, scale: f64 = 1.0) -> f64 {
    let sum = 0.0
    for x in r.xs { sum += x }
    sum * scale
}
```

```python
import asyncio
from shapes import Series

s = Series(1, 2, 4)
(s[-1], s[::2], 2 in s, s.last)  # (4.0, [1.0, 4.0], True, 4.0)
s.last = 5
asyncio.run(s.total(scale=2))  # 16.0
len(Series.zeros(3))  # 3
s[3]  # raises IndexError
```

| Line | For | What it does |
|---|---|---|
| `def name(a, /, b, *, c)` | a function | renames the function and its parameters, and marks positional-only and keyword-only parameters |
| `def name(*args, **kwargs)` | a function | collects extra positional arguments into a `Vec` and extra keyword arguments into a `Map` |
| `async def name(...)` | a function | makes an async function that runs on a thread |
| `@property`, `@name.setter` before a `def` | a method | makes a property or its setter |
| `@classmethod`, `@staticmethod` before a `def` | a static method | makes a class method or static method |
| `class Name(Base)` | a struct or enum | renames it and registers it with an abstract base class, adding its mixin methods |
| `class Name(ValueError)` | an error | its base classes, which can be other errors in the package |
| `class Name(IntEnum)` | an enum without values | `IntEnum` or `StrEnum` in place of `Enum` |
| `@dataclass(frozen=True) class Name` | a struct with only public fields | makes it immutable |
| `class Name(NamedTuple)` | a struct with only public fields | makes it a tuple with named fields instead of a dataclass |
| `type Name = A \| B` | an enum with at most one value per variant | maps directly to those Python types instead of creating a class |
| `text module.Class` | a type with a `parse` function and an `impl Show` | crosses as text to and from that Python class |
| `raise module.Class` | an error | raises that [existing exception class](errors.md#existing-exceptions) |
| `skip` | anything | leaves it out |

A parameter's or result's type hint goes into the stubs, as in
`def pick(way: Literal["up", "down"])`. Without one, the stub uses the Python type for the Blood
type.

A `NamedTuple` works well for returning multiple values, since Python callers can unpack it:

```blood
/// The lowest and the highest reading.
/// @python class Range(NamedTuple)
pub struct Span { pub low: f64, pub high: f64 }
pub fn Readings.range(r: Readings) -> Span {
    let span = Span { low: r.xs[0], high: r.xs[0] }
    for x in r.xs { span = Span { low: std.num.min(span.low, x), high: std.num.max(span.high, x) } }
    span
}
```

```python
low, high = s.range()
high - low  # 4.0
s.range().high  # 5.0
```

In a `NamedTuple`, fields with defaults must come last and field names can't start with `_`. A
function can't take a `NamedTuple` or a frozen dataclass as `mut`, since neither is mutable.

## Traits

A public trait without type parameters becomes a `typing.Protocol`, and its functions become
methods on the types that implement it.

```blood
/// Something with a surface.
pub trait Solid {
    fn surface(s: Self) -> f64
}
impl Solid for Point { fn surface(p: Point) -> f64 { 0.0 } }
```

```python
from shapes import Solid

Point(1).surface()  # 0.0
isinstance(Point(1), Solid)  # True
```
