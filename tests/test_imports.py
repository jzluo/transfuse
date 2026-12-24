"""Finding, building and rebuilding packages on import."""

import importlib
import subprocess
import sys

import numpy as np
import pytest

import transfuse

TWICE = "namespace {name}\n\npub fn f(x: i64) -> i64 {{ x * {by} }}\n"


def test_reload_picks_up_edits_and_recovers_from_mistakes(folder):
    file = folder / "edited.blood"
    file.write_text(TWICE.format(name="edited", by=2) + "pub fn gone() {}\n")
    import edited

    assert edited.f(5) == 10

    file.write_text(TWICE.format(name="edited", by=3))
    importlib.reload(edited)
    assert edited.f(5) == 15
    assert not hasattr(edited, "gone")

    file.write_text(TWICE.format(name="edited", by="true"))
    with pytest.raises(transfuse.BuildError) as caught:
        importlib.reload(edited)
    assert f"{file.resolve()}:3:" in str(caught.value)
    assert edited.f(5) == 15

    file.write_text(TWICE.format(name="edited", by=4))
    assert importlib.reload(edited).f(5) == 20


@pytest.mark.parametrize("name", ["given", "i", "o1", "room", "v0", "x"])
def test_a_package_can_share_a_bridge_variable_name(folder, name):
    (folder / f"{name}.blood").write_text(
        f"namespace {name}\n\n"
        "pub const BASE: f64 = 2.0\n"
        "pub struct Low { pub x: f64 }\n"
        "pub struct Point { pub x: f64 }\n"
        "pub struct Box { priv by: f64 }\n"
        "pub service Rates default Rates.Usual { fn rate(x: f64) -> f64 }\n"
        "pub layer Rates.Usual: Rates { fn rate(x: f64) -> f64 { x + 1.0 } }\n"
        "pub fn Box.new(by: f64) -> Box { Box { by } }\n"
        "pub fn Box.join(mut a: Box, move b: Box) { a.by = a.by + b.by }\n"
        "pub fn Box.times(b: Box, x: f64) -> f64 { b.by * x }\n"
        "pub fn add(x: f64, by: f64 = BASE) -> f64 { x + by }\n"
        "pub fn half(x: f64) -> f64 fails { Low } {\n"
        "    if x < 0.0 { fail Low { x } } else { x / 2.0 }\n"
        "}\n"
        "pub fn rated(x: f64) -> f64 needs { Rates } { Rates.rate(x) }\n"
        "pub fn across(p: Point = Point { x: 4.0 }) -> f64 { p.x }\n"
    )
    module = importlib.import_module(name)
    xs = np.array([1.0, 2.0])
    box = module.Box(1.0)
    box.join(module.Box(2.0))
    assert box.times(xs).tolist() == [3.0, 6.0]
    assert module.BASE == 2.0
    assert module.add(xs).tolist() == [3.0, 4.0]
    assert module.half(xs).tolist() == [0.5, 1.0]
    assert module.rated(1.0) == 2.0
    assert module.across() == 4.0
    with pytest.raises(module.Low) as caught:
        module.half(-xs)
    assert caught.value.x == -1.0


def test_an_unchanged_package_is_not_rebuilt(folder, monkeypatch):
    (folder / "steady.blood").write_text(TWICE.format(name="steady", by=2))
    import steady

    monkeypatch.setattr("transfuse.build._Build.run", lambda *_: pytest.fail("rebuilt"))
    assert importlib.reload(steady).f(1) == 2


def test_clean_deletes_only_cached_builds(folder, monkeypatch):
    cache = folder / "cache"
    monkeypatch.setenv("TRANSFUSE_CACHE", str(cache))
    (folder / "fresh.blood").write_text(TWICE.format(name="fresh", by=2))
    import fresh

    (cache / "other").mkdir()
    (cache / "other/lock").touch()
    (cache / "other/notes").touch()
    subprocess.run([sys.executable, "-m", "transfuse.cli", "clean"], check=True)

    assert [path.name for path in next(cache.glob("fresh-*")).iterdir()] == ["lock"]
    assert (cache / "other/notes").exists()
    assert importlib.reload(fresh).f(1) == 2


def test_a_folder_with_a_manifest_is_a_package(folder):
    package = folder / "forms"
    package.mkdir()
    (package / "package.blood").write_text('Package { name: "forms" }\n')
    (package / "forms.blood").write_text(
        "namespace forms\n\npub fn area(w: f64, h: f64) -> f64 { forms.math.times(w, h) }\n"
    )
    (package / "math.blood").write_text(
        "namespace forms.math\n\npub fn times(a: f64, b: f64) -> f64 { a * b }\n"
    )
    import forms

    assert forms.area(2, 3) == 6
    assert not hasattr(forms, "times")
    assert forms.math.times(2, 3) == 6


def test_namespaces_are_submodules():
    import deep.measure.scale
    from deep.measure.scale import Scale, TooLight

    assert deep.size([[1, -3.0]]) == deep.measure.size([[1, -3.0]], deep.Size.Total) == 4.0
    assert deep.measure.TINY == 1e-12
    assert Scale([[2.0]]).kind() is deep.Size.Most
    assert Scale([[2.0]]).read() == deep.measure.scale.Reading(2.0, deep.Size.Total)
    assert deep.measure.scale.__doc__ == "Scales to weigh things on."
    assert (Scale.__module__, TooLight.__module__) == ("deep.measure.scale",) * 2
    with pytest.raises(TooLight):
        Scale([[0.0]])
    importlib.reload(deep)
    assert deep.measure.scale.Scale is Scale


def test_what_blood_refuses_to_bridge_is_left_out(folder):
    # A signature doesn't show that a value can't be shared between threads.
    (folder / "partial.blood").write_text(
        "namespace partial\n\n"
        "pub struct Pinned { priv x: std.cell.Cell<i64> }\n"
        "pub fn Pinned.new() -> Pinned { Pinned { x: std.cell.Cell.new(1) } }\n"
        "pub fn fine() -> i64 { 1 }\n"
    )
    import partial

    assert partial.fine() == 1
    assert not hasattr(partial, "Pinned") or not hasattr(partial.Pinned, "new")


def test_python_packages_can_hold_blood_files(folder):
    package = folder / "mixed"
    package.mkdir()
    (package / "__init__.py").write_text("from .fast import f\n")
    (package / "fast.blood").write_text(TWICE.format(name="fast", by=2))
    import mixed

    assert mixed.f(4) == 8
    assert mixed.fast.f.__module__ == "mixed.fast"


def test_python_modules_come_first(folder):
    (folder / "both.py").write_text("which = 'python'\n")
    (folder / "both.blood").write_text(TWICE.format(name="both", by=2))
    import both

    assert both.which == "python"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("pub fn f() {}\n", "needs the line `namespace wrong`"),
        ("namespace other\npub fn f() {}\n", "expected `namespace wrong`, found `other`"),
        ("namespace wrong\npriv fn f() {}\n", "has nothing that Python can use"),
    ],
)
def test_mistakes_in_a_file_are_explained(folder, text, message):
    (folder / "wrong.blood").write_text(text)
    with pytest.raises(transfuse.BuildError, match=message):
        importlib.import_module("wrong")


def test_notebook_cells(folder, monkeypatch, capsys):
    from IPython.core.interactiveshell import InteractiveShell

    monkeypatch.chdir(folder)
    shell = InteractiveShell.instance()
    shell.run_line_magic("load_ext", "transfuse")
    shell.run_cell("%%blood\n\npub fn triple(x: i64) -> i64 { x * 3 }")
    assert shell.user_ns["triple"](4) == 12
    shell.run_cell("triple(2**62)")
    output = capsys.readouterr().out
    assert "<%%blood cell 1>:3" in output and "pub fn triple(x: i64)" in output
    shell.run_cell("%%blood\n\npub fn triple(x: i64) -> i64 { x * true }")
    assert "%%blood:3:" in capsys.readouterr().err
    assert shell.user_ns["triple"](4) == 12
