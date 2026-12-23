# Python from Blood

## Callbacks

A closure parameter takes any Python callable. If it raises, the exception comes out of the call.
Unless the closure can fail, Blood can't clean up in that case, and the memory allocated for the
call leaks. If you expect exceptions, declare them, as in
`pub fn find(f: f64 -> f64 fails E) fails E`.

```blood
namespace calls

/// Where `f` changes sign.
pub fn bisect(f: f64 -> f64, move low: f64, move high: f64) -> f64 {
    for _ in 0..60 {
        let middle = (low + high) / 2.0
        if f(middle) < 0.0 { low = middle } else { high = middle }
    }
    low
}
```

```python
import transfuse
import calls

round(calls.bisect(lambda x: x * x - 2, 0, 2), 6)  # 1.414214
calls.bisect(lambda x: x / 0, 0, 2)  # raises ZeroDivisionError
```

## Objects

The `python` package comes with transfuse. With it a Blood function can use any Python object.

```blood
/// `obj` as JSON.
pub fn to_json(obj: python.Object) -> str needs { python.Python } fails { python.Error } {
    python.import_module("json")?.method("dumps", [obj])?.to_str()?
}
```

```python
calls.to_json({"a": [1, None]})  # '{"a": [1, null]}'
calls.to_json(object())  # raises TypeError
```

A function that needs `python.Python` holds the GIL, except inside `python.release`. Every other
function releases it for as long as it runs.

Blood worker threads can't log or call Python service objects while the function that started them
holds the GIL. Such a call raises a `RuntimeError`, so put the parallel part inside
`python.release`.

## Objects that Blood holds on to

A `python.Object` is valid until the call that it came from returns. A `python.Kept` can stay: put
one in a struct, and the struct's Python object holds on to it. A function can take, store and
return a `Kept` without needing `python.Python`, so a container of Python objects is ordinary Blood
code.

```blood
/// Hands out the most urgent thing first.
pub struct Queue { priv items: Vec<(f64, python.Kept)> }
pub fn Queue.new() -> Queue { Queue { items: [] } }
pub fn Queue.push(mut q: Queue, urgency: f64, item: python.Kept) {
    q.items.push((urgency, item))
    q.items.sort_by { a, b => std.Ord.cmp(a.0, b.0) }
}
pub fn Queue.pop(mut q: Queue) -> python.Kept fails { std.NotFound } { q.items.pop()?.1 }
```

```python
q = calls.Queue()
q.push(1, "later")
q.push(9, q)  # a cycle, which the garbage collector finds
q.pop() is q  # True
q.pop()  # 'later'
q.pop()  # raises LookupError
```

transfuse tracks the Python objects that a value holds by scanning its fields after a change, so you
don't need to write anything for the garbage collector. A container with thousands of elements isn't
scanned after every change, so it can take some more calls until a dropped object is freed.

## Services

A Blood function lists the services that it uses in `needs`. For a custom service, Python passes an
object that implements it as a keyword argument:

```blood
/// Where exchange rates come from.
pub service Rates {
    /// How much one euro is.
    fn of(currency: str) -> f64 fails { std.NotFound }
}

pub fn convert(euros: f64, currency: str) -> f64 needs { Rates } fails { std.NotFound } {
    euros * Rates.of(currency)?
}
```

```python
class Fixed:
    def of(self, currency):
        return {"USD": 1.25}[currency]


calls.convert(10, "USD", rates=Fixed())  # 12.5
calls.convert(10, "XYZ", rates=Fixed())  # raises LookupError
```

The service is a `typing.Protocol` in Python, so type checkers know what the object needs. An
exception that matches one of the errors in `fails` becomes that error in Blood, which can handle
it. Any other exception ends the call, and the memory allocated for the call leaks. If the service
has a `default` layer, the argument can be left out.

A service that Blood uses from several threads at once has to be a `pub shareable service`. The
methods of your object can then be called from any of those threads.

transfuse provides the services in `std.sys`, such as files and the clock, and `std.tasks.Tasks`, a
pool of threads.

## Logging

What Blood logs through `std.Log` goes to Python's `logging`, from any thread.

```blood
pub fn load(n: i64) -> i64 needs { std.Log } {
    std.Log.info("loading", [.Int("rows", n)])
    n
}
```

```python
import logging

logging.basicConfig(level=logging.INFO)
calls.load(3)  # 3
```

This prints `INFO:calls:loading rows=3`. The logger uses the log target's name, or the module name
if no target is given.
