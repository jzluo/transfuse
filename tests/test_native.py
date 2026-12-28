"""Packages with C code, and packages that use a C library."""

import subprocess
import sys

import numpy as np
import pytest

from transfuse import BuildError, backend
from transfuse.build import Source

FILES = {
    "package.blood": """Package {
    name: "gauge"
    ffi: Ffi {
        symbols: ["gauge_*", "scale_*"]
        common: Link {
            c_sources: ["c/gauge.c"], include_dirs: ["c/include"], c_flags: ["-DSTEP=3"]
        }
        // common: Link { c_sources: ["c/gone.c"] }
        macos: Link { lib_dirs: ["build/lib"], libs: ["scale"] }
        linux: Link { lib_dirs: ["build/lib"], libs: ["scale"] }
        windows: Link { c_sources: ["c/other.c"], libs: ["user32"] }
    }
}
""",
    "gauge.blood": """namespace gauge

pub shareable extern service Dial {
    fn steps(x: f64) -> f64 = "gauge_steps"
    fn sum(xs: [i32]) -> i64 = "gauge_sum"
    fn count() -> i64 = "gauge_count"
}
pub extern service Scale {
    fn kept(x: i64) -> i64 = "scale_keep"
}

/// How many steps it takes.
pub fn steps(x: f64) -> f64 needs { Dial } { Dial.steps(x) }
pub struct Low {}
pub fn checked(x: f64) -> f64 needs { Dial } fails { Low } {
    if x < 0.0 { fail Low {} }
    Dial.steps(x)
}
pub fn count() -> i64 needs { Dial } { Dial.count() }
pub fn counted(x: i64) -> i64 needs { Dial } { 100 / (Dial.count() * 0 + x) }
pub fn sum(xs: [i32]) -> i64 needs { Dial } { Dial.sum(xs) }

pub service Memory default Memory.Scales { fn keep(x: i64) -> i64 }
pub layer Memory.Scales: Memory needs { Scale } { fn keep(x: i64) -> i64 { Scale.kept(x) } }
pub fn keep(x: i64) -> i64 needs { Memory } { Memory.keep(x) }

test "six is two steps" { provide { Dial } { assert steps(6.0) == 2.0 } }
""",
    "c/include/gauge.h": "#include <stddef.h>\n#include <stdint.h>\n#define SIZE (double)STEP\n",
    "c/gauge.c": """#include "gauge.h"
double gauge_steps(double x) { return x / SIZE; }
int64_t gauge_count(void)
{
    static _Atomic int64_t count;
    return count++;
}
int64_t gauge_sum(const int32_t *xs, size_t count)
{
    int64_t sum = 0;
    for (size_t i = 0; i < count; i++) sum += xs[i];
    return sum;
}
""",
    "c/other.c": "#error only for Windows\n",
}


@pytest.fixture
def gauge(folder):
    """A package with a C file and a prebuilt static library."""
    package = folder / "gauge"
    for name, text in FILES.items():
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        (package / name).write_text(text)
    (package / "build/lib").mkdir(parents=True)
    (folder / "scale.c").write_text("long long kept; long long scale_keep(long long x) "
                                    "{ long long old = kept; kept = x; return old; }")  # fmt: skip
    for command in (
        ["clang", "-c", "-fPIC", "scale.c", "-o", "scale.o"],
        ["ar", "rc", "gauge/build/lib/libscale.a", "scale.o"],
    ):
        subprocess.run(command, cwd=folder, check=True)
    return package


def test_c_functions_and_libraries(gauge):
    import gauge as module

    assert module.steps(6.0) == 2.0
    np.testing.assert_array_equal(module.steps(np.arange(1e5) * 3), np.arange(1e5))
    np.testing.assert_array_equal(module.checked(np.array([0.0, 3.0])), [0, 1])
    with pytest.raises(module.Low):
        module.checked(np.array([3.0, -3.0]))
    assert module.sum(np.arange(5, dtype=np.int32)) == 10
    assert [module.keep(x) for x in (4, 5, 6)] == [0, 4, 5]


def test_c_functions_are_not_called_again_to_find_a_mistake(gauge):
    import gauge as module

    xs = np.ones(100_000, dtype=np.int64)
    xs[70_000] = 0
    before = module.count()
    with pytest.raises(ZeroDivisionError):
        module.counted(xs)
    assert module.count() - before <= len(xs) + 1


def test_the_command_line_and_an_sdist(gauge, folder, monkeypatch):
    command = [sys.executable, "-m", "transfuse.cli"]
    tested = subprocess.run([*command, "test"], cwd=gauge, capture_output=True, text=True)
    assert "passed=1" in tested.stdout, tested.stdout
    audited = subprocess.run([*command, "audit"], cwd=gauge, capture_output=True, text=True)
    assert audited.stdout.startswith("gauge can use C code.")

    (gauge / "pyproject.toml").write_text('[project]\nname = "gauge"\nversion = "1"\n')
    monkeypatch.chdir(gauge)
    sdist = folder / backend.build_sdist(str(folder))
    subprocess.run(["tar", "xzf", sdist.name], cwd=folder, check=True)
    monkeypatch.chdir(folder / "gauge-1")
    assert backend.build_wheel(str(folder)).startswith("gauge-1-")


def test_mistakes_in_c_are_explained(gauge):
    (gauge / "c/gauge.c").write_text('#include "gauge.h"\nint broken(void) { return nothing; }\n')
    with pytest.raises(BuildError, match=r"gauge/c/gauge\.c:2:\d+: error: .*nothing"):
        import gauge  # noqa: F401


def test_files_that_do_not_belong_to_a_package_are_left_out(folder):
    others = [".env", ".keys/token", "notes/package.blood", "notes/draft.h", "dist/old.h"]
    for name in ["mix.blood", "mix.c", "mix.h", "tables/sizes.def", *others]:
        (folder / "mix" / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / "mix" / name).touch()
    link = 'Link { c_sources: ["mix.c"], include_dirs: ["."] }'
    manifest = f'Package {{ name: "mix", ffi: Ffi {{ symbols: ["mix"], common: {link} }} }}'
    (folder / "mix/package.blood").write_text(manifest)
    files = Source.read(folder / "mix").files
    assert [*files] == ["mix.blood", "mix.c", "mix.h", "package.blood", "tables/sizes.def"]
