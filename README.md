# transfuse

transfuse builds Python C extensions from [Blood](https://github.com/anomalyco/blood), a compiled
systems language, and lets Blood code use Python libraries. It provides an import hook for `.blood`
files, a PEP 517 build backend for wheels, and a CLI for running Blood programs that embed Python.
Blood is pre-alpha without backward compatibility before 1.0.

## Install

Requires Python 3.11+, [Blood](https://github.com/anomalyco/blood#get-started), and Clang. Part of
transfuse is Blood code compiled into every extension, so builds default to a
[tested version](docs/packaging.md#blood-version) (0.0.23), which Blood downloads on the first build
if another version is installed. You can override that per project or with `BLOOD_TOOLCHAIN`.

Supported platforms are macOS 15+ on Apple silicon, and Linux on x86-64 and arm64. On Linux systems
with an older GNU `ld` (such as Ubuntu 24.04), `transfuse test` also requires `lld`.

```sh
pip install transfuse
```

## Using Blood from Python

```blood
// fractal.blood
namespace fractal

/// Mandelbrot escape time for (x, y), up to `limit`.
pub fn escape(x: f64, y: f64, limit: i64 = 200) -> i64 {
    let (a, b) = (x, y)
    for step in 1..limit {
        if a * a + b * b > 4.0 { return step }
        let next = a * a - b * b + x
        b = 2.0 * a * b + y
        a = next
    }
    limit
}
```

```python
import numpy as np
import transfuse
import fractal

fractal.escape(1.0, 1.0)  # 2

x, y = np.linspace(-2, 0.5, 1200), np.linspace(-1.2, 1.2, 1000)
image = fractal.escape(x, y[:, None])  # a 1000 × 1200 array
```

`escape` is written for a single point, without extra code for arrays or threads. Because it takes
and returns numbers, it also accepts arrays: transfuse broadcasts them by NumPy's rules and splits
long loops across CPU cores, with the GIL released. The same applies to other
[numeric functions](docs/arrays.md#numeric-functions).

Importing `fractal` exposes every `pub fn`, `pub const`, and referenced type in `fractal.blood`,
along with docstrings (`.pyi` type stubs are included in built wheels or printed with
`transfuse stub`). Blood errors declared with `fails` become Python [exceptions](docs/errors.md).
Contiguous NumPy arrays are passed without copying, and calls release the GIL unless the function
needs `python.Python`. Editing `fractal.blood` triggers a rebuild the next time Python starts, or on
`importlib.reload(fractal)`.

For a standalone `.blood` file, `import transfuse` must run first to register the import hook (watch
out for import sorters reordering it). Run `transfuse hook on` to install a `.pth` file so every
Python process in the environment loads the hook automatically; installed [packages](#packages) do
not need it. If a `fractal.py` exists alongside `fractal.blood`, Python imports `fractal.py`
instead.

## Using Python from Blood

Blood code can import and call Python modules through the `python` package, which comes with
transfuse. A Blood program can embed Python:

```blood
// hello.blood
namespace hello

pub fn main() needs { python.Python } fails { python.Error } {
    let now = python.import_module("datetime")?.attr("datetime")?.method("now", [])?
    let _ = python.builtin("print")?.call([now])?
}
```

```sh
transfuse run hello.blood          # run using transfuse's Python environment
transfuse build --bin hello.blood  # build dist/hello
```

The executable requires the same Python version at runtime, not Blood or transfuse. See
[Programs](docs/programs.md) for details, including a [table](docs/programs.md#python-in-blood) of
Python syntax and the Blood equivalents.

Blood functions imported into Python can also use the `python` package and take any Python object:

```blood
// convert.blood
namespace convert

/// `obj` as JSON.
pub fn to_json(obj: python.Object) -> str needs { python.Python } fails { python.Error } {
    python.import_module("json")?.method("dumps", [obj])?.to_str()?
}
```

```python
import convert

convert.to_json({"a": [1, None]})  # '{"a": [1, null]}'
convert.to_json(object())  # raises TypeError
```

See [Python from Blood](docs/python.md) for callbacks and keeping Python objects in Blood structs.

## How it works

transfuse queries the Blood compiler for a package's public signatures, then generates a Blood
bridge package of wrapper functions that convert arguments and results for Python. Code that needs
private fields or names, such as `requires` checks, is added to a cached copy of your package.
Blood compiles both packages into a static library, and Clang links it with a small C runtime into a
single extension module.

Builds are cached in `~/Library/Caches/transfuse` on macOS and `~/.cache/transfuse` on Linux. Run
`transfuse clean` to delete them, or set `TRANSFUSE_CACHE` to change the cache directory.

## Documentation

- **[Arrays](docs/arrays.md):** zero-copy NumPy views and strided in-place writes via `nd` (plus
  DLPack and Arrow inputs), ownership transfer for large returned arrays, broadcasting for eligible
  numeric functions, and runtime aliasing checks.
- **[Classes](docs/classes.md):** dataclasses for all-public structs, classes whose data stays in
  Blood for private-field structs, enums, traits as `typing.Protocol`, special methods, and
  `@python` doc-comment directives.
- **[Python from Blood](docs/python.md):** callbacks, `python.Object` and `python.Kept` (with GC
  cycle tracking), `needs` services passed as keyword arguments, and `std.Log` forwarding to
  `logging`.
- **[Errors](docs/errors.md):** mapping `fails` types and `requires` preconditions to Python
  exceptions, plus tracebacks pointing to the Blood source line on traps.
- **[Testing](docs/testing.md):** Hypothesis-based property testing for traps (`transfuse check`)
  and effect/FFI auditing (`transfuse audit`).
- **[Types](docs/types.md):** conversion rules for numbers, buffers, collections, refined types,
  `datetime`, `Decimal`, `Fraction`, `UUID`, paths, and closures.
- **[Programs](docs/programs.md):** running standalone Blood programs that call Python and building
  executables.
- **[Packaging](docs/packaging.md):** project layout, Blood and C dependencies, `abi3` and
  free-threaded wheels, CPU targets, and PyPI publishing.

## Notebooks

Load the IPython extension and use the `%%blood` cell magic to compile a cell and bind its public
definitions in the notebook namespace:

```
%load_ext transfuse
```

```
%%blood

pub fn collatz(n: u64) -> u64 {
    let at = n
    let steps: u64 = 0
    while at != 1 {
        at = if at % 2 == 0 { at / 2 } else { 3 * at + 1 }
        steps += 1
    }
    steps
}
```

## Packages

```sh
transfuse new fast-stats
cd fast-stats
transfuse develop    # editable install; importing rebuilds after edits
transfuse test       # run Blood tests
transfuse check      # run Hypothesis property tests against public signatures
transfuse audit      # report declared effects and FFI usage per function
transfuse build      # build a wheel in dist/
```

Wheels contain the compiled extension and `.pyi` type stubs, target the Stable ABI (`abi3`, Python
3.11+), and do not require Blood or transfuse at runtime (free-threaded Python builds require
separate wheels). `transfuse ci` generates a GitHub Actions workflow
(`.github/workflows/wheels.yml`) for building platform wheels and publishing to PyPI. Packages can
also compile C sources or link C libraries; see [Packaging](docs/packaging.md).

## Relation to PyO3 and maturin

[PyO3](https://pyo3.rs) and [maturin](https://www.maturin.rs) fill the same role for Rust, and much
of transfuse's design comes from them. Because transfuse generates wrappers from Blood's compiler
metadata instead of binding macros, it exposes `pub` items without per-symbol annotations and
handles `.pyi` stubs, GC cycle tracking, and default GIL release automatically. The trade-off is
tighter coupling to Blood's compiler and less per-symbol control (for instance, Python built-ins
such as `dict` cannot be subclassed). PyO3 and maturin also support far more platforms and
interpreters (older CPython, PyPy, GraalPy), alongside Rust's much larger ecosystem.

## Limits

- A trap leaks the memory allocated for that call; use `fails` for expected errors.
- Infinite recursion overflows the stack and ends the process.
- An extension works in one Python interpreter per process.
- Blood is pre-alpha: its ownership checker has
  [known gaps](https://github.com/anomalyco/blood/blob/HEAD/.github/SECURITY.md).
- Windows, Intel Macs, PyPy, musl Linux (such as Alpine), and cross-compilation are not supported.

## Development

```sh
pip install --group dev --editable .
pytest -n auto
ruff check . && ruff format --check .   # lint Python and check formatting
pyrefly check                           # type-check Python
python tools/lint.py                    # run blood lint on the Blood code
```

`bench/run.py` compares calls and rebuilds with the same functions written in PyO3.

## License

[MIT](LICENSE).
