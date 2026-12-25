"""Packages that depend on others in nearby folders, and the classes that they share."""

import gc
import importlib
import subprocess
import sys
import tarfile

import pytest

from transfuse import backend
from transfuse.build import BLOOD_VERSION, BuildError, Source, build, find_blood


def _package(folder, name, code, deps=""):
    folder.mkdir(parents=True)
    (folder / "package.blood").write_text(f'Package {{ name: "{name}"{deps} }}\n')
    (folder / f"{name}.blood").write_text(f"namespace {name}\n\n{code}\n")


PLACE = """\
/// @python class Spot
pub struct Place { pub x: f64, pub tags: Vec<str> = [] }
pub enum Side { Left, Right }
pub struct Lost { pub at: f64 }
pub fn Place.moved(p: Place, by: f64) -> Place { Place { x: p.x + by, tags: p.tags.clone() } }
pub fn find(x: f64) -> Place fails { Lost } {
    if x < 0.0 { fail Lost { at: x } }
    Place { x }
}
"""


def test_packages_that_depend_on_a_neighbour(folder):
    _package(folder / "work/lib/place", "place", PLACE)
    path = ', deps: [Dep { name: "place", source: .Path { path: "../work/lib/place" } }]'
    walk = (
        "pub fn step(p: place.Place) -> place.Place fails { place.Lost } { place.find(p.x + 1.0)? }"
    )
    _package(folder / "walk", "walk", walk, path)
    turn = (
        "pub fn turn(s: place.Side) -> place.Side { match s { .Left => .Right, .Right => .Left } }"
    )
    _package(folder / "work/lib/turn", "turn", turn, ', deps: [Dep { name: "place" }]')
    (folder / "work/workspace.blood").write_text('Workspace { members: ["lib/*"] }\n')
    sys.path.insert(0, str(folder / "work/lib"))
    try:
        import turn
        import walk

        early = walk.Spot(1)
        import place

        # Both extensions use the same class, with the methods from the package that defines it.
        assert walk.Spot is place.Spot and early.moved(2) == place.Spot(3)
        assert walk.step(place.find(1)) == place.Spot(2)
        with pytest.raises(place.Lost):
            walk.step(place.Spot(-9))
        assert turn.turn(place.Side.Left) is place.Side.Right
        assert place.Spot.__module__ == "place"
    finally:
        sys.path.remove(str(folder / "work/lib"))


def test_python_objects_in_the_private_fields_of_a_neighbour(folder):
    deps = ', deps: [Dep { name: "python", allow_ffi: true }%s]'
    stack = (
        "pub struct Stack<T> { priv items: Vec<T> }\n"
        "pub fn Stack.of<T>(move item: T) -> Stack<T> { Stack { items: [move item] } }"
    )
    _package(folder / "lib/stack", "stack", stack, deps % "")
    _package(folder / "lib/plain", "plain", stack)
    more = ', Dep { name: "stack" }, Dep { name: "plain" }'
    code = (
        "pub struct Good { priv kept: stack.Stack<python.Kept> }\n"
        "pub fn Good.new(x: python.Kept) -> Good { Good { kept: stack.Stack.of(x) } }\n"
        "pub struct Bad { priv kept: plain.Stack<python.Kept> }\n"
        "pub fn Bad.new(x: python.Kept) -> Bad { Bad { kept: plain.Stack.of(x) } }"
    )
    _package(folder / "lib/holder", "holder", code, deps % more)
    (folder / "workspace.blood").write_text('Workspace { members: ["lib/*"] }\n')
    sys.path.insert(0, str(folder / "lib"))
    try:
        import holder

        thing = object()
        assert thing in gc.get_referents(holder.Good(thing))
        skipped = build(Source.read(folder / "lib/holder")).skipped
        assert "because `plain` doesn't depend on `python`" in skipped["Bad.new"]
    finally:
        sys.path.remove(str(folder / "lib"))


def test_a_source_distribution_has_the_neighbours_too(folder, monkeypatch):
    _package(folder / "lib/place", "place", PLACE)
    path = ', deps: [Dep { name: "place", source: .Path { path: "../lib/place" } }]'
    _package(folder / "walk", "walk", "pub fn back(p: place.Place) -> f64 { -p.x }", path)
    (folder / "walk/pyproject.toml").write_text('[project]\nname = "walk"\nversion = "1"\n')
    monkeypatch.chdir(folder / "walk")
    with tarfile.open(folder / backend.build_sdist(str(folder))) as archive:
        archive.extractall(folder / "out", filter="data")
    monkeypatch.syspath_prepend(str(folder / "out"))
    (folder / "out/walk-1").rename(folder / "out/walk")
    import walk

    assert walk.__file__.startswith(str(folder / "out"))
    assert walk.back(walk.Spot(2)) == -2


def test_packages_from_git_can_use_what_they_are_given(folder, monkeypatch):
    monkeypatch.setenv("BLOOD_CACHE_DIR", str(folder / "cache"))
    monkeypatch.setenv("BLOOD_PKG_ALLOW_LOCAL", "1")

    def run(*command, cwd):
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout.strip()

    def from_git(name):
        who = ("-c", "user.name=x", "-c", "user.email=x@example.org", "-c", "commit.gpgsign=false")
        for words in ("init", "-q"), ("add", "."), (*who, "commit", "-q", "-m", "x"):
            run("git", *words, cwd=folder / name)
        commit = run("git", "rev-parse", "HEAD", cwd=folder / name)
        place = f'.Git {{ url: "file://{folder}/{name}", rev: "{commit}" }}'
        return f', deps: [Dep {{ name: "{name}", source: {place}, caps: [.Fs] }}]'

    there = "pub fn there(path: str) -> bool needs { std.sys.Fs }"
    _package(
        folder / "disk", "disk", f"{there} {{ std.sys.Fs.exists(path) ?? false }}", ", caps: [.Fs]"
    )
    disk = from_git("disk")
    _package(folder / "look", "look", f"{there} {{ disk.there(path) }}", f", caps: [.Fs]{disk}")
    look = from_git("look")
    seek = (
        f"{there} {{ look.there(path) }}\n"
        "pub fn now() -> u64 needs { std.sys.Clock } { std.sys.Clock.now() }"
    )
    _package(folder / "work/seek", "seek", seek, f", caps: [.Clock, .Fs]{look}")
    (folder / "work/seek/pyproject.toml").write_text('[project]\nname = "seek"\nversion = "1"\n')
    (folder / "work/workspace.blood").write_text(
        'Workspace { members: ["seek"], grants: [Grant { via: ["look", "disk"], caps: [.Fs] }] }\n'
    )
    run(find_blood(), "pkg", "lock", cwd=folder / "work")
    monkeypatch.chdir(folder / "work/seek")
    with tarfile.open(folder / backend.build_sdist(str(folder))) as archive:
        archive.extractall(folder / "out", filter="data")
    # A source distribution includes the workspace's settings.
    (folder / "out/seek-1").rename(folder / "out/seek")
    for place in "work", "out":
        monkeypatch.setenv("BLOOD_CACHE_DIR", str(folder / f"{place}-cache"))
        monkeypatch.syspath_prepend(str(folder / place))
        sys.modules.pop("seek", None)
        module = importlib.import_module("seek")
        assert module.__file__.startswith(str(folder / place))
        assert module.there(str(folder)) and not module.there(str(folder / "nothing"))
        assert module.now() > 0


@pytest.mark.parametrize("place", ["pinned/package.blood", "workspace.blood"])
def test_a_project_can_pin_its_version_of_blood(folder, monkeypatch, place):
    _package(folder / "pinned", "pinned", "pub fn one() -> i64 { 1 }")
    (folder / "pinned/pyproject.toml").write_text('[project]\nname = "pinned"\nversion = "1"\n')
    if place == "workspace.blood":
        (folder / place).write_text('Workspace { members: ["pinned"] }\n')
    manifest = (folder / place).read_text()
    (folder / place).write_text(manifest.replace("{ ", '{ toolchain: "9.9.9", ', 1))
    monkeypatch.chdir(folder / "pinned")
    with tarfile.open(folder / backend.build_sdist(str(folder))) as archive:
        archive.extractall(folder, filter="data")
    monkeypatch.setenv("BLOOD_TOOLCHAIN_AUTO", "0")
    for location in folder / "pinned", folder / "pinned-1":
        with pytest.raises(BuildError, match=r"toolchain 9\.9\.9 is not installed") as raised:
            build(Source.read(location))
        assert f"tested with {BLOOD_VERSION}" in raised.value.__notes__[0]
    monkeypatch.setenv("BLOOD_TOOLCHAIN", BLOOD_VERSION)
    assert build(Source.read(folder / "pinned")).path.exists()
