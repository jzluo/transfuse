# Testing

A Blood signature says a lot: which numbers fit, what a function requires, how it can fail and which
services it uses. transfuse uses that to look for mistakes, and to report what an extension is able
to do.

```blood
namespace stock

/// `x`, or the nearest number from `low` to `high`.
pub fn clamp(x: i64, low: i64, high: i64) -> i64 requires low <= high {
    if x < low { low } else { if x > high { high } else { x } }
}

/// What is left of a price.
pub fn discounted(cents: u32, percent: u64) -> u64 { cents.to_u64() * (100 - percent) / 100 }

/// The last of some days.
pub fn newest(days: Vec<i64>) -> i64 { days[days.len() - 1] }

/// A list of prices.
pub fn load(path: str) -> str needs { std.sys.Fs } fails { std.sys.IoError, std.Malformed } {
    std.sys.Fs.read_text(path)?
}
```

## Calls that go wrong

`transfuse check` calls the functions of a package with arguments that fit their signatures, and
shows the ones that trap. It needs [Hypothesis](https://hypothesis.readthedocs.io):
`pip install hypothesis`.

```console
$ transfuse check stock.blood
stock: 2 of 3 functions can go wrong

  stock.discounted(cents=0, percent=101)
      OverflowError: integer overflow, at stock.blood:9

  stock.newest(days=[])
      OverflowError: integer overflow, at stock.blood:12

Not called:
  load: can use files
```

Both calls satisfy the function signatures, which means the signatures are too permissive. If
`percent` had the type `Percent`, with `pub type Percent = u64 where self <= 100`, the first call
couldn't happen. `newest` could have `requires days.len() > 0`, or `fails { std.NotFound }`. Errors
from `fails` and violated `requires` preconditions don't count as mistakes.

The command exits with 1 if it finds something. In Python, `check` does the same:

```python
import transfuse
import stock
from transfuse.testing import check

report = check(stock)
[problem.example for problem in report.problems][1]  # 'stock.newest(days=[])'


def test_stock():
    report = check(stock)
    assert not report.problems, report
```

- Only functions without outside effects are called. Skipped functions, and the reasons for skipping
  them, are listed at the end.
- Checks run in a separate process, so even a stack overflow is reported cleanly. Each call has a
  limit of 2 seconds and 1 GB of memory. A function that exceeds either is retried with numbers
  capped at 1000, and the report says so.
- The arguments are the same every time, so a test doesn't start to fail before the code changes.
  `--examples 1000`, or `check(stock, examples=1000)`, looks further than the usual 100 calls.

## Your own tests

`arguments` returns a Hypothesis strategy for each parameter of a function, by name. Use them to
test what a function should do for any input:

```python
from hypothesis import given
from transfuse.testing import arguments


@given(**arguments(stock.clamp))
def test_clamp(x, low, high):
    assert low <= stock.clamp(x, low, high) <= high


test_clamp()
```

`low` is never above `high` here, since `clamp` requires that. This is what else a strategy knows:

| Type | What it makes |
|---|---|
| integers | small values, large values, and the type's minimum and maximum |
| floats | any value of the right width, including NaN and the infinities |
| `[T]`, `nd` views and arrays | arrays with the right dtype and dimensions, some of them empty. Those for `nd` are in C or Fortran order, backwards, or with gaps |
| `type T = u64 where self <= 100` | values that satisfy the constraint |
| structs and enums | dataclasses and their variants, from strategies for the fields |
| a struct that stays in Blood | objects from its constructor, `T.new` |
| a closure | a callable that returns values of the right type |

A method's object is the first parameter, under its name in Blood. Service parameters don't have a
strategy, so pass your own object. The same goes for a type that crosses as `text`, and for a struct
without a constructor. If a `requires` is about something that Python can't see, such as a private
field, the call can still raise a `ValueError`.

## Outside effects

A Blood function can only use files, the network or the clock if its signature `needs` them. The
compiler makes sure of that, through every function that it calls. `transfuse audit` puts it in a
list:

```console
$ transfuse audit stock.blood
stock can use files. 3 of its 4 functions can't touch anything outside.

  clamp       -
  discounted  -
  load        files
  newest      -
```

The words are `files`, `network`, `clock`, `environment`, `processes`, `signals`, `console`,
`randomness`, `logging`, `python` and `ffi`. A function with `python` can do anything that Python
can, and one with `ffi` calls C code, which can do anything at all. `threads` marks functions that
run across multiple cores. It doesn't count as an outside effect.

With `--allow`, the command fails if a function uses anything that you don't list, so a CI job can
check for it:

```console
$ transfuse audit stock.blood --allow clock
stock can use files. 3 of its 4 functions can't touch anything outside.

  clamp       -
  discounted  -
  load        files
  newest      -
error: disallowed effects found
  stock.load can use files
```

`--allow` with no arguments disallows all outside effects. `--json` prints the report as JSON.

The list is part of the extension, so `transfuse audit` also reads a wheel. It doesn't need the
source for that, and doesn't run any of the wheel's code.

The list has limits:

- **C code.** A package with `ffi` in its `package.blood`, or a dependency with `allow_ffi: true`,
  can bring C code. Blood can't check what that does, so the report names the package, and `--allow`
  fails unless you add `ffi`.
- **Somebody else's wheel.** Its report was embedded by whoever built it, and it doesn't cover
  Python files in the wheel. To be sure, audit the source.
- **`std.perf`.** Any function can use it to read a timer, the CPU's counters and the memory use of
  the process. Blood doesn't require `needs` for that.
- **What you pass in.** Callbacks and service objects can do anything. The list shows which
  functions call one.
- **Time and memory.** A function without outside effects can still use a lot of both.
