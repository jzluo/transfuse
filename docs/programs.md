# Programs that use Python

## Run one

A Blood program can use any Python library. Say `needs { python.Python }` on its `main`:

```blood
/// Prints how many days there are between two dates.
///
///     transfuse run days.blood 2026-03-01 2026-12-24
namespace days

fn date(text: str) -> python.Object needs { python.Python } fails { python.Error } {
    python.import_module("datetime")?.attr("date")?.method("fromisoformat", [python.str(text)?])?
}

pub fn main() -> u8
    needs { python.Python, std.sys.Env, std.sys.Stdio }
    fails { python.Error, std.sys.IoError }
{
    let args = std.os.args()
    if args.len() != 2 {
        std.sys.Stdio.eprintln("usage: days FROM TO")
        return 2
    }
    let days = date(args[1])?.op("-", date(args[0])?)?.attr("days")?.to_i64()?
    std.sys.Stdio.write_out("$days days\n")?
    0
}
```

```console
$ transfuse run days.blood 2026-03-01 2026-12-24
298 days
$ transfuse run days.blood
usage: days FROM TO
```

`transfuse run` compiles the program the first time and after each edit, and then runs it with the
Python environment that transfuse is in. Arguments after the name of the program are passed on to
it. The program can import the packages in that environment, and Python files in its own folder.

Instead of a file you can name a folder with a `package.blood`. Its `main` is the one in the
namespace of the package, or the one that `entry` names, such as `entry: "tool.cli.main"`.
List `python` in its `deps`: `Dep { name: "python", allow_ffi: true }`.

[weather.blood](../examples/weather.blood) is a longer example. It reads a CSV file with Python's
`csv` module and prints a small chart for each weather station.

## How it ends

| What happens | Exit status | What it prints |
|---|---|---|
| `main` returns | the `u8` that it returns, or 0 | |
| an uncaught Python exception | 1 | the exception and Python traceback |
| `sys.exit()` in Python | as in Python | as in Python |
| `main` fails with a Blood error | 1 | the error and its fields |
| a trap, which is a bug in the Blood code | 101 | what went wrong, and the file and line |

```console
$ transfuse run days.blood 2026-03-01 tomorrow
ValueError: Invalid isoformat string: 'tomorrow'
```

Ctrl-C ends the program at once, like other compiled programs, without a `KeyboardInterrupt`. On any
other exit except a trap, Python shuts down normally: open files are flushed, threads finish, and
`atexit` handlers run.

Output from Blood and Python appears in the order it was written. To ensure that, Python's output
isn't buffered, so printing many short lines from Python is slow. Join them first, or print them
from Blood.

## Python in Blood

| Python | Blood |
|---|---|
| `import csv` | `python.import_module("csv")?` |
| `open` | `python.builtin("open")?` |
| `f(a)`, `f(a, sep=b)` | `f.call([a])?`, `f.call_named([a], [("sep", b)])?` |
| `x.name`, `x.name(a)` | `x.attr("name")?`, `x.method("name", [a])?` |
| `x[3]`, `x["key"]`, `x[a]` | `x.at(3)?`, `x.key("key")?`, `x.item(a)?` |
| `x[a]`, if it is there | `x.get(a)?`, which is an `Option` |
| `a + b`, `a < b` | `a.op("+", b)?`, `a.op("<", b)?` |
| `a == b`, `a in x`, `len(x)` | `a.equals(b)?`, `x.contains(a)?`, `x.len()?` |
| `for x in xs: ...` | `xs.each() { x => ... }?` |
| `with f as x: ...` | `f.with() { x => ... }?` |
| `x[1:]`, or any other expression | `python.eval("x[1:]", [("x", x)])?` |

`python.str`, `python.int`, `python.f64_list` and others make Python objects, and `to_str`, `to_i64`,
`to_f64s` and others read them. All of this works just as well in a function that Python calls.

Get numbers across all at once rather than one by one. `to_f64s` and `to_i64s` read an array, a list
or anything else that Python can iterate over. `python.f64_array` and `python.i64_array` make NumPy
arrays, and `python.f64_list` and `python.i64_list` make lists.

```blood
namespace series

/// The change from each number to the next, as an array.
pub fn steps(numbers: python.Object) -> python.Object needs { python.Python } fails { python.Error } {
    let xs = numbers.to_f64s()?
    let out: Vec<f64> = [xs[i] - xs[i - 1] for i in 1..std.num.max(xs.len(), 1)]
    python.f64_array(out)?
}
```

```python
import transfuse
import numpy as np
import series

series.steps([1, 2, 4])  # np.array([1.0, 2.0])
series.steps(np.array([[5, 3], [3, 3]])).tolist()  # [-2.0, 0.0, 0.0]
series.steps(["a"])  # raises TypeError
```

`python.run` runs a piece of Python code as a module, and gives you what it defines:

```blood
/// The words of a text and how often each comes up, the most common ones first.
pub fn common(text: str, n: i64) -> Vec<(str, i64)> needs { python.Python } fails { python.Error } {
    let helpers = python.run("""
        import collections, re

        def common(text, n):
            return collections.Counter(re.findall(r"\\w+", text.lower())).most_common(n)
    """)?
    let out: Vec<(str, i64)> = []
    helpers.method("common", [python.str(text)?, python.int(n)?])?.each() { pair =>
        out.push((pair.at(0)?.to_str()?, pair.at(1)?.to_i64()?))
    }?
    out
}
```

```python
series.common("To be, or not to be, that is", 2)  # [('to', 2), ('be', 2)]
```

## Long loops

Python objects stay alive until the call that they came from returns, and in a program that call is
`main`. A loop that creates many objects would fill up the memory, so put its body in `python.tidy`,
which releases them after each iteration:

```blood
/// The longest of the lines that `next_line` gives, up to an empty one.
pub fn longest(next_line: python.Object) -> u64 needs { python.Python } fails { python.Error } {
    let most: u64 = 0
    let more = true
    while more {
        python.tidy() {
            let length = next_line.call([])?.len()?
            most = std.num.max(most, length)
            more = length > 0
        }?
    }
    most
}
```

```python
import io

series.longest(io.StringIO("one\nthree\n").readline)  # 6
```

`each` does this automatically. Objects created before the `tidy` remain valid after it, and using
one that was created inside it raises a `RuntimeError`.

## Make an executable

```sh
transfuse build --bin days.blood
dist/days 2026-03-01 2026-12-24
```

The executable contains the compiled Blood code, but not Python or the Python packages. Whoever runs
it doesn't need Blood or transfuse. They do need:

- the same minor version of Python that it was built with, such as 3.14, with its shared library in
  the same place;
- the Python packages that the program uses.

So it is for your own computer, or for others that are set up in the same way, such as a container
image. To give a program to anyone else, make a [wheel](packaging.md) with a function that does the
work, and start it from `[project.scripts]`.

The executable uses the environment that it was built in, even if another virtual environment is
active. If that environment no longer exists, it falls back to the active virtual environment (if it
matches the Python version) and then to the base Python installation. Unlike `transfuse run`, it
doesn't look for Python files in its folder.

`transfuse run` and `--bin` need a Python with a shared library. The ones from python.org, Homebrew
and uv have it. Debian and Ubuntu have it in `python3-dev`, and pyenv makes it if you set
`PYTHON_CONFIGURE_OPTS=--enable-shared` before `pyenv install`.

## What to know

- The `blood` command refuses a `main` that needs `python.Python`. Use `transfuse run` and
  `transfuse test`.
- `main` holds the GIL, so Python threads run only while it is in Python code or in
  `python.release`.
- A service that `main` needs has to be one from `std.sys` or `std.tasks`, or have a `default` layer.
  Give it any other one with `provide` inside `main`.
- Anything that the program logs through `std.Log` is discarded, unless `main` provides a layer for
  it.
- A `python.Kept` keeps its object alive until the program ends.
