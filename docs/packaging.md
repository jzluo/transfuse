# Packaging

## A project

`transfuse new fast-stats` makes a folder that you can build and install:

| | |
|---|---|
| `pyproject.toml` | the name, version and other metadata, as for any Python project |
| `package.blood` | the name of the Blood package, and the packages that it depends on |
| `fast_stats.blood` | the code, with a test in Blood |

`transfuse develop` installs it in your environment, and importing it rebuilds it after an edit.
`transfuse.backend` is a standard build backend, so `pip install .` and `uv build` work as well.

To put Blood inside a Python package, say where each part goes:

```toml
[tool.transfuse]
python-source = "python"          # holds the folder `fast_stats`
module-name = "fast_stats._core"  # what Python imports the Blood code as
```

`python/fast_stats/__init__.py` can then say `from ._core import mean`.

## Dependencies

Blood packages go in `deps` in `package.blood`.

```
Package {
    name: "fast_stats"
    deps: [
        Dep { name: "nd" },
        Dep { name: "shapes", source: .Path { path: "../shapes" } },
    ]
}
```

- `nd`, `exact` and `python` come with transfuse, so their name is enough. The `blood` command can't
  find them by itself, so check your code with `transfuse test`.
- A package in a folder nearby can be named by its path, or by name if both are in one Blood
  workspace. A source distribution has a copy of it.
- A package from Git or the registry has to be in `package.lock`, which `blood pkg lock` writes.
  That command refuses `nd`, `exact` and `python`, so take them out of `deps` while you run it.

Python packages go in `dependencies` in `pyproject.toml`. If the Blood code takes or returns `nd`
types, list `numpy` there.

## C code

A Blood package can bring C code or use a C library. Its manifest says what to compile and link, and
an `extern service` says which functions there are:

```
Package {
    name: "checksums"
    ffi: Ffi {
        symbols: ["adler32", "mix_*"]
        common: Link { c_sources: ["c/mix.c"], include_dirs: ["c"], libs: ["z"] }
    }
}
```

```
namespace checksums

pub shareable extern service C {
    fn adler32(start: u64, @ptr data: [u8], len: u32) -> u64 = "adler32"
    fn mix(x: f64, y: f64) -> f64 = "mix_two"
}

pub fn adler32(data: [u8]) -> u64 needs { C } { C.adler32(1, data, data.len.to_u32()) }
pub fn mix(x: f64, y: f64) -> f64 needs { C } { C.mix(x, y) }
```

Python can call both functions, and transfuse supplies the service. Blood can't check what C code
does, so keep three things in mind:

- Two Python threads can be in the C code at the same time.
- `shareable` promises that the C functions allow that. It also lets `mix` take arrays, which are
  processed on every core.
- `transfuse audit` reports `ffi` for these functions, and `transfuse check` doesn't call them.

`common` applies to every platform, and `macos` and `linux` to one.
[Blood's guide](https://github.com/anomalyco/blood/blob/HEAD/docs/guide/ffi.md) has the other
fields. A static library in one of the package's `lib_dirs` becomes part of the extension. With a
shared library, users of the wheel need that library too.

## Blood version

By default, transfuse builds with Blood 0.0.25, the version that it is tested with. If you have
another version, Blood downloads this one on the first build, and keeps your default version. To
stop it from downloading anything, set `BLOOD_TOOLCHAIN_AUTO=0`.

To build with a different one, add `toolchain: "X.Y.Z"` to `workspace.blood`, or to `package.blood`
if there is no workspace. The `BLOOD_TOOLCHAIN` environment variable overrides that. Set it to a
version, or to `local` for the `blood` on your `PATH`.

If the version you choose isn't installed, Blood asks before downloading it. When Blood can't
prompt, such as in CI, run `blood toolchain install X.Y.Z` first or set `BLOOD_TOOLCHAIN_AUTO=1`.

## Which wheels to make

`transfuse build` makes a wheel in `dist`, and `--sdist` adds a source distribution. A wheel holds
compiled code and type stubs, so users don't need Blood or transfuse to install it. To install from
the source distribution, they need Blood and Clang.

A source distribution includes the package's Blood files and everything in the folders its manifest
lists for C code, along with the same files from each nearby package it depends on. Other packages
in subfolders, hidden files and build folders such as `target` and `dist` are left out.
`.gitignore` isn't read, since Blood compiles ignored `.blood` files too.

The Python that runs `transfuse build` decides who the wheel is for:

| Built with | The wheel is for |
|---|---|
| Python 3.11 or later | Python 3.11 and every later version |
| free-threaded Python 3.15 or later | free-threaded Python 3.15 and every later version |
| free-threaded Python 3.14 | that version only |

You need one of each for every platform: macOS on Apple silicon, and Linux on x86-64 and on arm64.

**Linux.** PyPI takes a wheel with a `manylinux` tag. transfuse looks up which version of glibc the
compiled code needs and puts it in the tag, so `manylinux_2_28` runs on systems with glibc 2.28 or
newer. That depends on the system that you build on. For a wheel that runs on older systems, build
it in one of the [manylinux images](https://github.com/pypa/manylinux), as the workflow below does.

**macOS.** A wheel runs on macOS 15 and later.

## Older and newer processors

On x86-64, Blood compiles for processors with AVX2, and on Linux arm64 for those with dot product
instructions. Importing the module on an older one raises an `ImportError` that says what is
missing. To support more processors, or to use what newer ones have, list what to compile for:

```toml
[tool.transfuse]
cpu = ["default", "generic"]
```

The wheel then contains a build for each, and importing it picks the fastest one that the processor
can run. It is larger, and takes longer to build.

| | Runs on |
|---|---|
| `default` | what Blood chooses by itself |
| `generic` | every processor |
| `x86-64-v2`, `x86-64-v3`, `x86-64-v4` | x86-64 with SSE4.2, with AVX2, and with AVX-512 |

A name for another kind of processor is skipped, so one list works on x86-64 and on arm64.
Everywhere else, including `transfuse develop`, the environment variable `BLOOD_CPU` says what to
compile for.

## Publishing

`transfuse ci` adds a GitHub workflow, `.github/workflows/wheels.yml`. It makes all of the wheels
above, and a source distribution, for each push to `main` and each pull request. When you push a tag
such as `v1.0`, it also publishes them to PyPI.

PyPI recognizes the workflow by [trusted publishing](https://docs.pypi.org/trusted-publishers/), so
there is no token to keep. Before the first release, tell PyPI the name of your repository, the
workflow `wheels.yml` and the environment `pypi`.

The version comes from `pyproject.toml`. Change it there before you push the tag. Files named like
`LICENSE` or `NOTICE` go into the wheel, or the ones that `license-files` lists. The compiled code
includes parts of transfuse and of Blood's standard library. Both have the MIT license, so include
[transfuse's](../LICENSE) and [Blood's](https://github.com/anomalyco/blood/blob/HEAD/LICENSE).

## What isn't supported

- **Windows.** Blood's support for it is experimental.
- **Cross-compilation.** Each wheel must be built on its target platform.
- **PyPy, and Linux with musl**, such as Alpine.
