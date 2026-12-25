"""Generated arguments, and the search for calls that trap. The Blood side is in
packages/tried.blood."""

import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import tried

pytest.importorskip("hypothesis")

from hypothesis import find, given, settings
from hypothesis import strategies as st

from transfuse import backend
from transfuse.testing import arguments, check, laid_out

PACKAGES = Path(__file__).parent / "packages"


@pytest.fixture(scope="module")
def report():
    return check(tried, seconds=1)


def test_every_mistake_is_found_with_a_simple_example(report):
    found = {p.function: (p.example, p.error) for p in report.problems}
    line = 1 + (PACKAGES / "tried.blood").read_text().splitlines().index(
        "pub fn third(xs: Vec<i64>) -> i64 { xs[2] }"
    )
    assert found.pop("third") == (
        "tried.third(xs=[])",
        f"IndexError: index 2 out of bounds for len 0, at tried.blood:{line}",
    )
    assert found.pop("steps") == ("tried.steps(n=0)", "didn't return within 1 s")
    example, error = found.pop("Meter.add")
    assert example == "tried.Meter.add(m=Meter(limit=2), by=2)" and "AssertionError" in error
    example, error = found.pop("depth")
    assert example.startswith("tried.depth(n=") and "ended the process" in error
    assert found == {}  # in particular, no function rejects its generated arguments
    assert {"Pile.size", "Pile.plus", "Pile.flags"} <= {*report.checked}
    assert "tried.third(xs=[])\n      IndexError" in str(report)


def test_what_could_touch_something_outside_is_not_called(report):
    assert report.skipped == {
        "sample": "can use the clock",
        "size": "can use files",
        "price": "needs an object for `prices`",
        "Pile.trues": "a `tried.Pile<bool>` has no constructor",
    }
    assert "squares" in report.checked
    # Functions whose arguments set how much time or memory they use are retried with small ones.
    assert {*report.limited} == {"blank", "repeat"} <= {*report.checked}


@settings(max_examples=50)
@given(**arguments(tried.between))
def test_arguments_keep_to_what_a_function_requires(x, low, high):
    assert low >= -10
    assert low <= tried.between(x, low, high) <= high


@settings(max_examples=50)
@given(st.fixed_dictionaries(arguments(tried.at)), st.fixed_dictionaries(arguments(tried.own)))
def test_arguments_fit_their_types(at, own):
    assert tried.at(**at) == at["xs"][at["i"]]
    assert 0 <= own["a"] <= 100
    tried.own(**own)


@settings(max_examples=50)
@given(**arguments(tried.Meter.add))
def test_a_method_gets_an_object_from_its_constructor(m, by):
    assert m.limit > 0 and m.limit % 2 == 0
    if by != m.limit:
        assert m.add(by) == by


def test_arrays_come_in_several_layouts_and_dtypes():
    def one(wanted):
        return find(st.fixed_dictionaries(arguments(tried.changed)), lambda v: wanted(v["a"]))["a"]

    big = lambda a: min(a.shape) > 1  # noqa: E731
    assert one(lambda a: big(a) and not a.flags.f_contiguous and a.flags.c_contiguous).ndim == 2
    assert one(lambda a: big(a) and a.flags.f_contiguous).dtype == np.float64
    assert one(lambda a: big(a) and a.strides[0] < 0 and a.strides[1] < 0).flags.writeable
    assert one(lambda a: big(a) and a.strides[1] == 16 and not a.flags.f_contiguous).ndim == 2
    spread_out = laid_out(np.arange(6).reshape(2, 3), -2)
    assert spread_out.tolist() == [[0, 1, 2], [3, 4, 5]] and spread_out.strides == (-96, -16)

    values = st.fixed_dictionaries(arguments(tried.smallest))
    for dtype in (np.float32, np.float64):
        found = find(values, lambda v, dtype=dtype: v["a"].dtype == dtype)
        assert len(found["a"]) == 1 and tried.smallest(**found) == 0


def test_what_arguments_leaves_out():
    with pytest.raises(TypeError, match="isn't a function from a Blood module"):
        arguments(len)
    assert list(arguments(tried.price)) == ["name"]


def test_an_installed_wheel(folder, monkeypatch):
    project = folder / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "fragile"\nversion = "1"\n')
    (project / "package.blood").write_text('Package { name: "fragile" }\n')
    code = "namespace fragile\npub fn share(x: u64, by: u64) -> u64 { x / by }\n"
    (project / "fragile.blood").write_text(code)
    monkeypatch.chdir(project)
    zipfile.ZipFile(folder / backend.build_wheel(str(folder))).extractall(folder)
    import fragile

    assert fragile.__file__ == str(folder / "fragile/__init__.py")
    [problem] = check(fragile, examples=50).problems
    assert problem.example == "fragile.share(x=0, by=0)"


def test_the_command_fails_when_something_can_go_wrong(folder):
    (folder / "fine.blood").write_text(
        "namespace fine\npub fn half(x: u64) -> u64 { x / 2 }\n"
        "pub fn next(x: u64) -> u64 requires x < 1000 { x + 1 }\n"
    )
    command = [sys.executable, "-m", "transfuse.cli", "check", "--examples", "30", "fine.blood"]
    done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
    assert (done.returncode, done.stdout) == (0, "fine: 0 of 2 functions can go wrong\n")
    text = (folder / "fine.blood").read_text().replace(" requires x < 1000", "")
    (folder / "fine.blood").write_text(text)
    done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
    assert done.returncode == 1
    assert "fine.next(x=18_446_744_073_709_551_615)" in done.stdout
